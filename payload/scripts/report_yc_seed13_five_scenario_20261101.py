"""Generate the established YC five-scenario figures for historical PPO seed 13."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "scripts" / "report_yc_seed08_five_scenario_20261101.py"
code = source.read_text(encoding="utf-8")
for old, new in {
    "seed8": "seed13", "seed_8": "seed_13", "seed_08": "seed_13",
    "seed08": "seed13", "Seed 8": "Seed 13", "seed=8": "seed=13",
}.items():
    code = code.replace(old, new)
namespace = {"__file__": str(ROOT / "scripts" / "report_yc_seed13_five_scenario_20261101.py"), "__name__": "__main__"}
exec(compile(code, str(source), "exec"), namespace)
