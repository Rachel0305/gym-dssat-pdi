import json
from pathlib import Path
import sys

import numpy as np
import torch
from sb3_contrib import MaskablePPO

import audit_111_112_sy_lc_rolling7d_counterfactual as audit
import forecast_engineered_observation_056_057 as forecast
import ppo_safe_rendering
from run_111_112_sy_lc_rolling7d_perfect_forecast_smoke2k import patch_contract

def main():
    torch.set_num_threads(1)
    root = audit.ROOT
    run = root / "benchmark_results/140F_sya_originIC_paired_forecast_paired2k"
    checkpoint, = run.glob("models/SYA/*ckpt2000.zip")
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "results/sya_140f_2k_rain_response_20261115"
    out.mkdir()
    cfg = forecast.read_json(root / "configs/140F_sya_originIC_paired_forecast.json")
    patch_contract()
    cfg_engine = forecast.engine
    cfg_engine.BASE_OUT = out
    cfg_engine.LOWIC_INPUT_ROOT = forecast.INPUT_PROFILES["originIC"]
    cfg_engine.STATION, cfg_engine.SITES = "SYA", ["SYA"]
    cfg_engine.BINARY_IRRIGATION_LEVELS = cfg["actions"]["irrigation_levels_mm"]
    cfg_engine.BINARY_NITROGEN_LEVELS = cfg["actions"]["nitrogen_levels_kg_ha"]
    cfg_engine.base03222.SITE_NAMES["SYA"] = "SY"
    ppo_safe_rendering.MULTISITE_INPUT_ROOT = cfg_engine.LOWIC_INPUT_ROOT
    runtime = cfg_engine.load_config()
    selection = cfg_engine.base03222.build_selection(cfg_engine.base03222.load_split())
    env_cfg = forecast.direct_ppo.build_env_config(runtime, selection)
    factory = forecast.make_forecast_env_factory(cfg_engine.base03222.base.make_env, cfg)
    model = MaskablePPO.load(checkpoint, device="cpu")
    audit.YEARS = [2014]
    grid = {}
    def make_env(*args, **kwargs):
        env = factory(*args, **kwargs)
        grid.update(audit.action_map(env))
        return env

    states = audit.collect_states(model, make_env, runtime, env_cfg, "SYA", 0)
    rain_indices = [list(forecast.FORECAST_FEATURE_NAMES).index(f"rain_d{d}_norm") for d in range(1, 8)]
    irrigated = np.array([grid[i][0] > 0 for i in range(len(grid))])
    states["irrigation_legal"] = [bool(np.any(np.asarray(mask, bool) & irrigated)) for mask in states["mask"]]
    base = np.asarray(states["base_obs"].tolist(), dtype=np.float32)
    observed = np.asarray(states["real_forecast"].tolist(), dtype=np.float32)
    masks = np.asarray(states["mask"].tolist(), dtype=bool)
    dry = observed.copy()
    dry[:, rain_indices] = 0
    wet = dry.copy()
    wet[:, rain_indices[0]] = 1
    for name, features in (("historical", observed), ("dry", dry), ("rain30", wet)):
        observations = np.concatenate([base, features], axis=1)
        with torch.inference_mode():
            tensor, _ = model.policy.obs_to_tensor(observations)
            probs = model.policy.get_distribution(tensor, action_masks=masks).distribution.probs.cpu().numpy()
        actions = probs.argmax(axis=1)
        assert masks[np.arange(len(actions)), actions].all()
        if name == "historical":
            assert np.array_equal(actions, states["actual_action"])
        states[name + "_p_irrigate"] = probs[:, irrigated].sum(axis=1)
        states[name + "_irrigation_mm"] = [grid[index][0] for index in actions]

    states["delta_probability_wet_minus_dry"] = states.rain30_p_irrigate - states.dry_p_irrigate
    eligible = states[states.irrigation_legal]
    delta = eligible.delta_probability_wet_minus_dry
    summary = dict(checkpoint=str(checkpoint.relative_to(root)), states=len(states),
                   eligible=len(eligible), probability_down=int((delta < -1e-6).sum()),
                   probability_up=int((delta > 1e-6).sum()), average_delta=float(delta.mean()),
                   max_abs_delta=float(delta.abs().max()),
                   irrigation_changes=int((eligible.rain30_irrigation_mm != eligible.dry_irrigation_mm).sum()))
    states.to_csv(out / "decisions.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()

