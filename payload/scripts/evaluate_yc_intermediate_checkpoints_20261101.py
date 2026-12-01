"""Evaluate YC seeds 8-15 at 25K/50K/75K using the frozen 10-year protocol."""
from pathlib import Path
import sys, json, time, traceback
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_yc_additional_seeds_8_15_20261101 import pilot, OUT as BATCH

OUT = BATCH / "intermediate_checkpoint_evaluations_20261101"
OUT.mkdir(exist_ok=True)
summary = OUT / "checkpoint_mean_metrics.csv"
rows = []
if summary.exists():
    rows = pd.read_csv(summary).to_dict("records")
done = {(int(r["seed"]), int(r["checkpoint"])) for r in rows if r.get("status") == "complete"}

for seed in range(8, 16):
    for checkpoint in (25000, 50000, 75000):
        if (seed, checkpoint) in done:
            continue
        model = BATCH / "training" / "historical" / f"ppo_seed_{seed}" / "models" / f"checkpoint_{checkpoint}.zip"
        if not model.exists():
            rows.append(dict(seed=seed, checkpoint=checkpoint, status="missing"))
            continue
        run_root = OUT / f"seed_{seed}_ckpt_{checkpoint}_retry"
        m = pilot()
        m.TASK_ROOT = run_root
        m.EVAL_ROOT = run_root
        m.EVAL_RUN_ROOT = run_root / "evaluation"
        m.EVAL_RUN_ROOT.mkdir(parents=True, exist_ok=True)
        try:
            m.evaluate_one(model, "HISTORICAL_WEATHER", seed, "observed_weather")
            metrics = pd.read_csv(m.EVAL_RUN_ROOT / "observed_weather" / "historical" / f"ppo_seed_{seed}" / "annual_resource_metrics.csv")
            assert len(metrics) == 10 and metrics.year.nunique() == 10
            rows.append(dict(seed=seed, checkpoint=checkpoint, years=10, status="complete",
                             grain_yield_kg_ha=metrics.grain_yield_kg_ha.mean(),
                             total_irrigation_mm=metrics.total_irrigation_mm.mean(),
                             total_n_kg_ha=metrics.total_n_kg_ha.mean(),
                             WP_ET_kg_m3=metrics.WP_ET_kg_m3.mean(),
                             PFP_N=metrics.PFP_N.mean()))
            pd.DataFrame(rows).to_csv(summary, index=False)
            print(f"[complete] seed={seed} checkpoint={checkpoint}", flush=True)
        except Exception:
            rows.append(dict(seed=seed, checkpoint=checkpoint, status="error", error=traceback.format_exc()))
            pd.DataFrame(rows).to_csv(summary, index=False)
            raise

pd.DataFrame(rows).to_csv(summary, index=False)
(OUT / "status.json").write_text(json.dumps({"status":"completed","n":len(rows)}, indent=2), encoding="utf-8")
