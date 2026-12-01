"""Audit annual nitrogen-action variability for the 40 historical 100K seeds."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv"
SCREEN = ROOT / "results/section31_revision_20261102/all_40_policy_screen_audit.csv"
OUT = ROOT / "results/section31_revision_20261102/nitrogen_schedule_audit_all_40.csv"
STATION = {"SY": "SYA", "HL": "HLA", "LC": "LCA", "YC": "YCA", "FQ": "FQA"}
YEARS = list(range(2014, 2024))


def signature(events: pd.DataFrame, value_col: str) -> tuple[tuple[int, float], ...]:
    return tuple(
        (int(row.dap), round(float(getattr(row, value_col)), 3))
        for row in events.itertuples(index=False)
    )


def main() -> None:
    registry = pd.read_csv(REGISTRY)
    registry = registry[(registry.regime == "historical")].copy()
    screen = pd.read_csv(SCREEN)
    screen["seed"] = pd.to_numeric(screen["seed"], errors="raise").astype(int)
    screen["candidate"] = screen.yield_gain.astype(bool) | screen.N3.astype(bool)
    rows: list[dict] = []

    for _, policy in registry.sort_values(["site", "seed"]).iterrows():
        site, seed = str(policy.site), int(policy.seed)
        checkpoint = Path(str(policy.model_candidates).split(";")[0].strip())
        folder = checkpoint.parents[2] / "daily_outputs" / STATION[site]
        paths = sorted(folder.glob(f"{STATION[site]}_*_seed{seed}_ckpt100000_daily.csv"))
        screen_row = screen[(screen.site == site) & (screen.seed == seed)]
        candidate = bool(screen_row.iloc[0].candidate) if len(screen_row) == 1 else False
        if len(paths) != 10:
            rows.append({
                "site": site, "seed": seed, "checkpoint_step": 100000,
                "daily_log_status": f"missing_or_incomplete_{len(paths)}_of_10_years",
                "candidate_class": ("yield_gain" if bool(screen_row.iloc[0].yield_gain) else "N3") if candidate else "none",
                "yield_kg_ha_registry": float(policy.grain_yield_kg_ha),
            })
            continue

        irrigation_schedules: list[tuple] = []
        nitrogen_schedules: list[tuple] = []
        joint_schedules: list[tuple] = []
        nitrogen_counts: list[int] = []
        irrigation_events_total = 0
        small_irrigations = 0
        nitrogen_events_total = 0
        nitrogen_early_events = 0
        nitrogen_daps: list[int] = []
        sequence_by_year: dict[str, list[dict]] = {}

        for path in paths:
            frame = pd.read_csv(path)
            i = pd.to_numeric(frame.safe_action_amir, errors="coerce").fillna(0.0)
            n = pd.to_numeric(frame.safe_action_anfer, errors="coerce").fillna(0.0)
            dap = pd.to_numeric(frame.dap, errors="coerce").fillna(0).astype(int)
            irrig_events = frame.loc[i.gt(0), ["dap"]].copy()
            irrig_events["irrig"] = i[i.gt(0)].to_numpy()
            n_events = frame.loc[n.gt(0), ["dap"]].copy()
            n_events["nitrogen"] = n[n.gt(0)].to_numpy()
            irrigation_schedules.append(signature(irrig_events, "irrig"))
            nitrogen_schedules.append(signature(n_events, "nitrogen"))
            joint = frame.loc[i.gt(0) | n.gt(0), ["dap"]].copy()
            joint["irrig"] = i[i.gt(0) | n.gt(0)].to_numpy()
            joint["nitrogen"] = n[i.gt(0) | n.gt(0)].to_numpy()
            joint_schedules.append(tuple(
                (int(row.dap), round(float(row.irrig), 3), round(float(row.nitrogen), 3))
                for row in joint.itertuples(index=False)
            ))
            nitrogen_counts.append(len(n_events))
            irrigation_events_total += int(i.gt(0).sum())
            small_irrigations += int((i.gt(0) & i.le(15)).sum())
            nitrogen_events_total += len(n_events)
            nitrogen_early_events += int((n.gt(0) & dap.le(30)).sum())
            nitrogen_daps.extend(int(v) for v in n_events.dap)
            sequence_by_year[str(int(path.name.split("_")[1]))] = [
                {"dap": int(row.dap), "dose_kg_ha": round(float(row.nitrogen), 3)}
                for row in n_events.itertuples(index=False)
            ]

        rows.append({
            "site": site,
            "seed": seed,
            "checkpoint_step": 100000,
            "daily_log_status": "complete_2014_2023",
            "candidate_class": ("yield_gain" if bool(screen_row.iloc[0].yield_gain) else "N3") if candidate else "none",
            "yield_kg_ha_registry": float(policy.grain_yield_kg_ha),
            "irrigation_mm_registry": float(screen_row.iloc[0].irrigation_mm),
            "nitrogen_kg_ha_registry": float(screen_row.iloc[0].nitrogen_kg_ha),
            "irrigation_events_per_year": irrigation_events_total / 10,
            "small_irrigation_fraction_le15mm": small_irrigations / irrigation_events_total if irrigation_events_total else 0,
            "distinct_annual_irrigation_schedules": len(set(irrigation_schedules)),
            "nitrogen_events_per_year": nitrogen_events_total / 10,
            "distinct_annual_nitrogen_schedules": len(set(nitrogen_schedules)),
            "distinct_joint_annual_action_schedules": len(set(joint_schedules)),
            "nitrogen_action_fraction_DAP_le30": nitrogen_early_events / nitrogen_events_total if nitrogen_events_total else 0,
            "mean_nitrogen_action_DAP": sum(nitrogen_daps) / len(nitrogen_daps) if nitrogen_daps else None,
            "nitrogen_action_counts_by_year": json.dumps(nitrogen_counts),
            "nitrogen_sequence_by_year": json.dumps(sequence_by_year, ensure_ascii=False, separators=(",", ":")),
        })

    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"Wrote {len(rows)} site-seed audit rows to {OUT.relative_to(ROOT)}")
    print("No model was loaded; no PPO training or DSSAT simulation was run.")


if __name__ == "__main__":
    main()
