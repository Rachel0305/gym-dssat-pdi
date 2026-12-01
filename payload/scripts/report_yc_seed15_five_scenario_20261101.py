"""Generate the established YC five-scenario figures for historical PPO seed 15."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "scripts" / "report_yc_seed08_five_scenario_20261101.py"
code = source.read_text(encoding="utf-8")
for old, new in {
    "seed8": "seed15", "seed_8": "seed_15", "seed_08": "seed_15",
    "seed08": "seed15", "Seed 8": "Seed 15", "seed=8": "seed=15",
}.items():
    code = code.replace(old, new)
namespace = {"__file__": str(ROOT / "scripts" / "report_yc_seed15_five_scenario_20261101.py"), "__name__": "__main__"}
exec(compile(code, str(source), "exec"), namespace)
