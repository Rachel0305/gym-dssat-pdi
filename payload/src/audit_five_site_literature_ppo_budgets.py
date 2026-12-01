"""Record inherited station inputs and nominal versus grid-reachable budgets."""
import json
from pathlib import Path

import run_sya_lowIC_binary_timing_maskableppo_042_10 as engine

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "YC": "055_00_yca_lowIC_expanded_action_maskableppo",
    "LC": "053_00_lca_lowIC_expanded_action_maskableppo",
    "FQ": "051_00_fqa_originIC_expanded_action_maskableppo",
    "SY": "046_10_sya_originIC_expanded_action_maskableppo",
    "HL": "054_00_hla_lowIC_expanded_action_maskableppo",
}

def main():
    records = []
    for site, name in CONFIGS.items():
        source = ROOT / "configs" / f"{name}.json"
        config = json.loads(source.read_text(encoding="utf-8"))
        actions = config["actions"]
        engine.BINARY_IRRIGATION_LEVELS = actions["irrigation_levels_mm"]
        engine.BINARY_NITROGEN_LEVELS = actions["nitrogen_levels_kg_ha"]
        safety = engine.load_config()["action_safety"]
        budgets = {}
        for key, limit, levels in (
            ("irrigation_mm", "season_irrigation_soft_limit", engine.BINARY_IRRIGATION_LEVELS),
            ("nitrogen_kg_ha", "season_n_soft_limit", engine.BINARY_NITROGEN_LEVELS),
        ):
            cap = int(safety[limit])
            reachable = {0}
            for total in range(cap + 1):
                if total in reachable:
                    reachable.update(total + int(level) for level in levels if total + level <= cap)
            budgets[key] = {"nominal": cap, "grid_ceiling": max(reachable), "levels": levels}
        records.append({"site": site, "input_profile": config["input_profile"],
                        "source": source.relative_to(ROOT).as_posix(), "budgets": budgets})
    print(json.dumps(records, indent=2))

if __name__ == "__main__":
    main()
