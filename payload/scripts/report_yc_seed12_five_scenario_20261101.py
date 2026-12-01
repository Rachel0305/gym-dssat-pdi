"""Generate the established YC five-scenario figures for historical PPO seed 12."""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "scripts" / "report_yc_seed08_five_scenario_20261101.py"
code = source.read_text(encoding="utf-8")
replacements = {
    "seed8": "seed12",
    "seed_8": "seed_12",
    "seed_08": "seed_12",
    "seed08": "seed12",
    "Seed 8": "Seed 12",
    "seed=8": "seed=12",
}
for old, new in replacements.items():
    code = code.replace(old, new)
namespace = {"__file__": str(ROOT / "scripts" / "report_yc_seed12_five_scenario_20261101.py"), "__name__": "__main__"}
exec(compile(code, str(source), "exec"), namespace)
