"""Run a single YC/YCA MaskablePPO rollout with literature reward."""
import csv
import hashlib
import os
import random

import numpy as np
import json
import math
from numbers import Real
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

import run_sya_lowIC_binary_timing_maskableppo_042_10 as engine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmark_results" / "yc_literature_reward_integrated_smoke"
STATION, YEAR, SEED = "YCA", 2004, 0
batch = engine.base03222


class LoggedPPO(MaskablePPO):
    def train(self):
        super().train()
        metrics = {key: float(value) for key, value in self.logger.name_to_value.items()
                   if key.startswith("train/") and isinstance(value, Real)}
        metrics["step"] = self.num_timesteps
        if not {"train/approx_kl", "train/entropy_loss"} <= metrics.keys():
            raise RuntimeError("Missing PPO update diagnostics")
        with (OUT / "updates.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")


class ActionLog(BaseCallback):
    def _on_step(self):
        mask = self.locals["action_masks"]
        with torch.no_grad():
            observation, _ = self.model.policy.obs_to_tensor(self.model._last_obs)
            policy = self.model.policy.get_distribution(observation, action_masks=mask)
            probabilities = policy.distribution.probs[0].cpu().tolist()
        action = int(self.locals["actions"].item())
        sampled = float(self.locals["log_probs"].exp().item())
        if not math.isclose(probabilities[action], sampled, rel_tol=1e-5):
            raise RuntimeError("Logged probability disagrees with sampled probability")
        self.stream.write(json.dumps(dict(step=self.num_timesteps, action=action,
                                         mask=mask[0].tolist(), probabilities=probabilities,
                                         selected_probability=sampled)) + "\n")
        return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    engine.BINARY_IRRIGATION_LEVELS = [0, 15, 30, 45]
    engine.BINARY_NITROGEN_LEVELS = [0, 40, 80, 120]
    engine.SITES = [STATION]
    batch.SITE_NAMES[STATION] = "YC"
    engine.LOWIC_INPUT_ROOT = ROOT / "DSSAT_auto_validation" / "multisite_new_cultivar_inputs_013_lowIC_manual"
    engine.patch_base_module(OUT, OUT / "record.md", 0, [])
    engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT = engine.LOWIC_INPUT_ROOT
    config = engine.load_config()
    split = batch.load_split()
    split = split.loc[split.station_code.eq(STATION) & split.year.eq(YEAR) & split.split.eq("train")]
    if len(split) != 1:
        raise RuntimeError("Expected one YC training input for 2004")
    env_config = batch.direct_ppo.build_env_config(config, batch.build_selection(split))
    wrapper = batch.base.StressAwareDiscreteWrapper
    resume = os.environ.get("YC_RESUME") == "1"
    phase = "after" if resume else "before"
    checkpoint = OUT / "checkpoint.zip"
    manifest = OUT / "committed.json"
    if resume:
        committed = json.loads(manifest.read_text(encoding="utf-8"))
        for name, digest in committed["files"].items():
            if hashlib.sha256((OUT / name).read_bytes()[:committed["sizes"][name]]).hexdigest() != digest:
                raise RuntimeError(f"Committed file changed: {name}")
    seasons = []
    kwargs = batch.base.ppo_kwargs(config)
    rollout_steps = kwargs.get("n_steps", 2048)
    with (OUT / f"daily_{phase}.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode", "yield_credit_kg_ha", "irrigation_mm", "nitrogen_kg_ha", "reward", "terminated", "srad", "tmax"])
        season = []

        class EconomicReward(wrapper):
            def step(self, action):
                obs, _, terminated, truncated, info = super().step(action)
                if truncated:
                    raise RuntimeError("DSSAT season truncated")
                applied = self.last_action_info
                irrigation = float(applied["safe_action_amir"])
                nitrogen = float(applied["safe_action_anfer"])
                grain = float(self.last_obs_dict["grnwt"]) if terminated else 0.0
                if not all(math.isfinite(x) and x >= 0 for x in (grain, irrigation, nitrogen)):
                    raise RuntimeError("Invalid DSSAT yield or applied dose")
                reward = 0.158 * grain - 0.79 * nitrogen - 1.10 * irrigation
                writer.writerow([len(seasons) + 1, grain, irrigation, nitrogen, reward, terminated,
                                 self.last_obs_dict.get("srad"), self.last_obs_dict.get("tmax")])
                season.append(reward)
                if terminated:
                    total_i = float(self.safety_state.cumulative_irrigation)
                    total_n = float(self.safety_state.cumulative_n)
                    expected = 0.158 * grain - 0.79 * total_n - 1.10 * total_i
                    total = math.fsum(season)
                    if not math.isclose(total, expected, rel_tol=0, abs_tol=1e-8):
                        raise RuntimeError(f"Reward mismatch: {total} vs {expected}")
                    seasons.append(dict(steps=len(season), yield_kg_ha=grain, irrigation_mm=total_i,
                                        nitrogen_kg_ha=total_n, reward=total, expected=expected))
                    season.clear()
                    stream.flush()
                return obs, reward, terminated, truncated, info

        batch.base.StressAwareDiscreteWrapper = EconomicReward
        env = batch.base.make_env(config, env_config, STATION, YEAR, SEED, "yc_literature_reward_smoke")
        try:
            if resume:
                model = LoggedPPO.load(checkpoint, env=env, device="cpu")
                state = torch.load(OUT / "rng.pt", weights_only=False)
                if model.num_timesteps != rollout_steps or not model.policy.optimizer.state:
                    raise RuntimeError("Checkpoint did not restore step count and optimizer")
                random.setstate(state["python"])
                np.random.set_state(state["numpy"])
                torch.set_rng_state(state["torch"])
            else:
                model = LoggedPPO("MlpPolicy", env, seed=SEED, device="cpu", **kwargs)
            with (OUT / f"actions_{phase}.jsonl").open("x", encoding="utf-8") as action_stream:
                callback = ActionLog()
                callback.stream = action_stream
                model.learn(total_timesteps=rollout_steps, callback=callback, reset_num_timesteps=not resume)
            if not resume:
                model.save(OUT / "checkpoint_pending.zip")
                torch.save(dict(python=random.getstate(), numpy=np.random.get_state(),
                                torch=torch.get_rng_state()), OUT / "rng.pt")
                (OUT / "checkpoint_pending.zip").replace(checkpoint)
        finally:
            env.close()
    if not seasons:
        raise RuntimeError("No complete season in the rollout")
    result = dict(station=STATION, year=YEAR, seed=SEED, steps=model.num_timesteps, seasons=seasons)
    (OUT / f"result_{phase}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not resume:
        weather_file, = (OUT / "rendered_inputs").rglob("*.WTH")
        files = [checkpoint, OUT / "rng.pt", OUT / "daily_before.csv",
                 OUT / "actions_before.jsonl", OUT / "updates.jsonl", weather_file]
        contents = {file.relative_to(OUT).as_posix(): file.read_bytes() for file in files}
        pending = OUT / "committed_pending.json"
        pending.write_text(json.dumps({
            "step": model.num_timesteps,
            "files": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
            "sizes": {name: len(data) for name, data in contents.items()},
        }, indent=2), encoding="utf-8")
        pending.replace(manifest)
    print(json.dumps(result))


if __name__ == "__main__":
    main()






