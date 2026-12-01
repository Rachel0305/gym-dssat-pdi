"""Rebuild Figure 1 from archived daily logs using operationally reviewed seeds.

Figure contract
---------------
Claim: some screened 100K policies have less problematic irrigation schedules
than the previously illustrated median-yield examples, but these examples do
not represent the full seed distribution.
Archetype: quantitative grid (annual action calendars by site and input).
All source records are existing evaluation logs; no replay or simulation runs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/section31_revision_20261102"
REGISTRY = ROOT / "results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv"
SCREEN = OUT / "all_40_policy_screen_audit.csv"
YEARS = list(range(2014, 2024))
SITE_ORDER = ["SY", "HL", "LC", "FQ", "YC"]
STATION = {"SY": "SYA", "HL": "HLA", "LC": "LCA", "FQ": "FQA"}

# Selected only for the action-calendar illustration, not as representative
# seeds and not as replacements for the fixed-100K full-seed analyses.
SELECTED = {"SY": 6, "HL": 5, "LC": 7, "FQ": 4}
SELECTION_RULE = (
    "Illustrative policy selected from the existing exploratory candidate set: "
    "require <=1/3 irrigation events <=15 mm and irrigation-event frequency <=1.5 "
    "times the site reference; exclude a schedule that is exactly identical in all "
    "ten years; prefer more distinct annual schedules; then consider yield. This "
    "is a display-only choice, not a new performance gate."
)


def action_signature(frame: pd.DataFrame) -> tuple[tuple[float, float, float], ...]:
    i = pd.to_numeric(frame["safe_action_amir"], errors="coerce").fillna(0.0)
    n = pd.to_numeric(frame["safe_action_anfer"], errors="coerce").fillna(0.0)
    mask = i.gt(0) | n.gt(0)
    return tuple(
        (round(float(dap), 3), round(float(irrig), 3), round(float(nitrogen), 3))
        for dap, irrig, nitrogen in zip(
            pd.to_numeric(frame.loc[mask, "dap"], errors="coerce"),
            i.loc[mask],
            n.loc[mask],
        )
    )


def load_policy_logs(site: str, seed: int, model_relative: str) -> tuple[pd.DataFrame, list[Path]]:
    model = ROOT / model_relative.split(";")[0].strip()
    if not model.is_file():
        raise FileNotFoundError(f"Registered checkpoint missing: {model_relative}")
    # Registered models are stored as <experiment>/models/<station>/<file>.
    experiment = model.parents[2]
    folder = experiment / "daily_outputs" / STATION[site]
    paths = sorted(folder.glob(f"{STATION[site]}_*_seed{seed}_ckpt100000_daily.csv"))
    found_years = sorted(int(p.name.split("_")[1]) for p in paths)
    if found_years != YEARS:
        raise ValueError(f"{site} seed {seed}: expected years {YEARS}, found {found_years} in {folder}")
    frames = [pd.read_csv(p) for p in paths]
    for frame, path in zip(frames, paths):
        if set(pd.to_numeric(frame["year"], errors="coerce").dropna().astype(int)) != {int(path.name.split("_")[1])}:
            raise ValueError(f"Year/file mismatch in {path}")
        if set(pd.to_numeric(frame["seed"], errors="coerce").dropna().astype(int)) != {seed}:
            raise ValueError(f"Seed/file mismatch in {path}")
        if set(pd.to_numeric(frame["checkpoint_step"], errors="coerce").dropna().astype(int)) != {100000}:
            raise ValueError(f"Checkpoint/file mismatch in {path}")
    return pd.concat(frames, ignore_index=True), paths


def main() -> None:
    registry = pd.read_csv(REGISTRY)
    registry = registry[(registry["regime"] == "historical")].copy()
    screen = pd.read_csv(SCREEN)
    screen["site"] = screen["site"].astype(str)
    screen["seed"] = pd.to_numeric(screen["seed"], errors="raise").astype(int)
    screen["candidate"] = screen["yield_gain"].astype(bool) | screen["N3"].astype(bool)
    candidate_rows = screen[screen["candidate"]].copy()

    selected_frames: dict[str, pd.DataFrame] = {}
    selected_paths: dict[str, list[Path]] = {}
    all_policy_metrics: list[dict] = []
    selected_metrics: list[dict] = []
    annual_rows: list[dict] = []
    audit_rows: list[dict] = []

    for _, c in candidate_rows.iterrows():
        site, seed = str(c["site"]), int(c["seed"])
        record = registry[(registry["site"] == site) & (pd.to_numeric(registry["seed"], errors="coerce") == seed)]
        if len(record) != 1:
            raise ValueError(f"Expected one historical registry row for {site} seed {seed}; found {len(record)}")
        model_rel = str(record.iloc[0]["model_candidates"])
        frame, paths = load_policy_logs(site, seed, model_rel)
        frame["site"] = site
        frame["event_id"] = [f"{site}-seed{seed}-{int(y)}-{ix + 1:03d}" for ix, y in enumerate(frame["year"])]

        irrig = pd.to_numeric(frame["safe_action_amir"], errors="coerce").fillna(0.0)
        nitrogen = pd.to_numeric(frame["safe_action_anfer"], errors="coerce").fillna(0.0)
        irrig_event = irrig.gt(0)
        n_event = nitrogen.gt(0)
        small_count = int((irrig_event & irrig.le(15)).sum())
        sequence_by_year = {
            int(year): action_signature(group)
            for year, group in frame.groupby("year", sort=True)
        }
        unique_schedules = len(set(sequence_by_year.values()))
        daily_yield = frame.sort_values(["year", "dap"]).groupby("year", sort=True)["grnwt"].last()
        yield_registry = float(c["yield_kg_ha"])
        mean_daily_yield = float(pd.to_numeric(daily_yield, errors="coerce").mean())
        expert_frequency = {"SY": 8.0, "HL": 8.0, "LC": 5.0, "FQ": 5.6}[site]
        selected = SELECTED.get(site) == seed
        row = {
            "site": site,
            "seed": seed,
            "checkpoint_step": 100000,
            "source_experiment": str(paths[0].parents[2].relative_to(ROOT)),
            "model_checkpoint": model_rel,
            "candidate_class": "yield_gain" if bool(c["yield_gain"]) else "N3",
            "yield_kg_ha_registry": yield_registry,
            "irrigation_mm_registry": float(c["irrigation_mm"]),
            "nitrogen_kg_ha_registry": float(c["nitrogen_kg_ha"]),
            "irrigation_events_10y": int(irrig_event.sum()),
            "irrigation_events_per_year": float(irrig_event.sum() / 10),
            "nitrogen_events_10y": int(n_event.sum()),
            "nitrogen_events_per_year": float(n_event.sum() / 10),
            "small_irrigation_events_le15mm": small_count,
            "small_irrigation_fraction": float(small_count / irrig_event.sum()) if irrig_event.sum() else 0.0,
            "reference_irrigation_events_per_year": expert_frequency,
            "irrigation_frequency_ratio_reference": float(irrig_event.sum() / 10 / expert_frequency),
            "distinct_annual_action_schedules": unique_schedules,
            "annual_action_schedule_identical_all_10y": unique_schedules == 1,
            "yield_kg_ha_daily_log_mean": mean_daily_yield,
            "yield_log_closure_abs_difference_kg_ha": abs(yield_registry - mean_daily_yield),
            "irrigation_mm_daily_log_mean": float(irrig.sum() / 10),
            "nitrogen_kg_ha_daily_log_mean": float(nitrogen.sum() / 10),
            "years_complete": len(paths),
            "existing_exploratory_candidate": True,
            "selected_for_figure1": selected,
            "figure_selection_rule": SELECTION_RULE if selected else "not selected for Figure 1; full candidate retained in audit",
        }
        all_policy_metrics.append(row)
        if selected:
            selected_frames[site] = frame
            selected_paths[site] = paths
            selected_metrics.append(row.copy())

        for year, group in frame.groupby("year", sort=True):
            gi = pd.to_numeric(group["safe_action_amir"], errors="coerce").fillna(0.0)
            gn = pd.to_numeric(group["safe_action_anfer"], errors="coerce").fillna(0.0)
            gei, gen = gi.gt(0), gn.gt(0)
            annual_rows.append({
                "site": site, "seed": seed, "year": int(year), "checkpoint_step": 100000,
                "yield_kg_ha_daily_log": float(pd.to_numeric(group["grnwt"], errors="coerce").iloc[-1]),
                "irrigation_mm": float(gi.sum()), "nitrogen_kg_ha": float(gn.sum()),
                "irrigation_event_count": int(gei.sum()), "nitrogen_event_count": int(gen.sum()),
                "irrigation_events_le15mm": int((gei & gi.le(15)).sum()),
                "annual_action_signature": json.dumps(sequence_by_year[int(year)]),
                "selected_for_figure1": selected,
            })

        for path in paths:
            year = int(path.name.split("_")[1])
            d = pd.read_csv(path)
            audit_rows.append({
                "site": site, "seed": seed, "checkpoint_step": 100000,
                "year": year, "daily_log": str(path.relative_to(ROOT)),
                "log_rows": len(d), "registry_yield_mean_kg_ha": yield_registry,
                "daily_log_yield_kg_ha": float(pd.to_numeric(d["grnwt"], errors="coerce").iloc[-1]),
                "daily_log_irrigation_mm": float(pd.to_numeric(d["safe_action_amir"], errors="coerce").fillna(0).sum()),
                "daily_log_nitrogen_kg_ha": float(pd.to_numeric(d["safe_action_anfer"], errors="coerce").fillna(0).sum()),
                "allowed_use": "action calendar; daily yield interpretation only if closure is valid",
            })

    if set(selected_frames) != set(SELECTED):
        raise ValueError(f"Selected sites {sorted(selected_frames)} do not match required {sorted(SELECTED)}")
    metrics = pd.DataFrame(all_policy_metrics).sort_values(["site", "seed"])
    for site, seed in SELECTED.items():
        selected_row = metrics[(metrics["site"] == site) & (metrics["seed"] == seed)].iloc[0]
        if not bool(selected_row["existing_exploratory_candidate"]):
            raise ValueError(f"Selected {site} seed {seed} does not pass existing exploratory screen")
        if float(selected_row["small_irrigation_fraction"]) > 1 / 3:
            raise ValueError(f"Selected {site} seed {seed} has >1/3 small irrigation events")
        if float(selected_row["irrigation_frequency_ratio_reference"]) > 1.5:
            raise ValueError(f"Selected {site} seed {seed} has >1.5x reference irrigation-event frequency")
        if bool(selected_row["annual_action_schedule_identical_all_10y"]):
            raise ValueError(f"Selected {site} seed {seed} repeats the exact same action schedule all ten years")

    # Preserve complete candidate traceability while identifying the four plotted examples.
    metrics.to_csv(OUT / "figure1_candidate_policy_selection_audit.csv", index=False)
    pd.concat([selected_frames[s] for s in ["SY", "HL", "LC", "FQ"]], ignore_index=True).to_csv(
        OUT / "representative_management_events.csv", index=False
    )
    pd.DataFrame(annual_rows).to_csv(OUT / "representative_management_annual_summary.csv", index=False)
    pd.DataFrame(selected_metrics).to_csv(OUT / "representative_management_behavior_summary.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(OUT / "management_log_source_audit.csv", index=False)

    # Figure: five aligned site columns; missing YC action evidence remains explicit.
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.linewidth": 0.8,
    })
    fig, axes = plt.subplots(2, 5, figsize=(16.0, 8.0), sharex="col", sharey="row")
    fig.subplots_adjust(left=.095, right=.99, top=.87, bottom=.16, hspace=.22, wspace=.18)
    candidate_classes = {row["site"]: row["candidate_class"] for row in selected_metrics}
    for col, site in enumerate(SITE_ORDER):
        for row_idx in range(2):
            ax = axes[row_idx, col]
            if site == "YC":
                ax.set_facecolor("#f3f4f6")
                if row_idx == 0:
                    ax.text(.5, .55, "No matched ten-year\naction log in this review", ha="center", va="center",
                            transform=ax.transAxes, fontsize=8.7, weight="bold", color="#56636d")
                ax.set_xlim(0, 120)
                ax.set_xticks([1, 30, 60, 90, 120])
                ax.grid(axis="x", alpha=.18)
            else:
                d = selected_frames[site]
                field = "safe_action_amir" if row_idx == 0 else "safe_action_anfer"
                d[field] = pd.to_numeric(d[field], errors="coerce").fillna(0.0)
                ev = d[d[field].gt(0)]
                year = pd.to_numeric(ev["year"], errors="coerce").astype(int).to_numpy()
                color = "#2878a4" if row_idx == 0 else "#c77a25"
                if site == "FQ":
                    ax.axhspan(2017.5, 2018.5, facecolor="#fff1d6", edgecolor="#c8892c", hatch="///", alpha=.35, linewidth=0, zorder=0)
                sizes = 18 + ev[field].to_numpy(float) * .9
                ax.scatter(pd.to_numeric(ev["dap"], errors="coerce"), year, s=sizes, color=color, alpha=.82,
                           edgecolor="white", linewidth=.5, zorder=3)
                ax.set_xlim(0, 120)
                ax.set_xticks([1, 30, 60, 90, 120])
                ax.grid(axis="x", alpha=.18, zorder=0)
            ax.set_yticks(YEARS)
            ax.set_ylim(2013.5, 2023.5)
            ax.invert_yaxis()
            if col == 0:
                ax.tick_params(axis="y", labelsize=8.5)
            else:
                ax.tick_params(axis="y", labelleft=False)
            if row_idx == 0:
                if site == "YC":
                    title = "YC | action record unavailable"
                else:
                    title = f"{site} | seed {SELECTED[site]} ({candidate_classes[site]})"
                ax.set_title(title, fontsize=10.2, weight="bold", pad=8)
            if row_idx == 1:
                ax.tick_params(axis="x", labelsize=8.2)

    fig.suptitle("Selected screened policies: annual irrigation and nitrogen actions", fontsize=15, weight="bold", y=.985)
    fig.text(.5, .925, "Illustrative policies only; selected for operational balance, not as median or typical seed outcomes",
             ha="center", fontsize=9.2, color="#444444")
    fig.text(.022, .705, "Irrigation amount (mm)", rotation=90, ha="center", va="center", fontsize=9.5, weight="bold")
    fig.text(.022, .285, r"Nitrogen application (kg N ha$^{-1}$)", rotation=90, ha="center", va="center", fontsize=9.5, weight="bold")
    fig.supxlabel("Days after planting (DAP)", fontsize=10.5, y=.105)
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2878a4", markersize=7, label="Irrigation event"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c77a25", markersize=7, label="Nitrogen application"),
    ], loc="lower center", bbox_to_anchor=(.52, .045), ncol=2, frameon=False, fontsize=9.5)
    fig.text(.5, .012,
             "Hatched FQ 2018 action timing is shown, but the archived daily grain-weight record is invalid for yield interpretation.",
             ha="center", fontsize=8.0)
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(OUT / f"figure1_management_calendar.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Selected policies:", SELECTED)
    print(metrics[metrics["selected_for_figure1"]][[
        "site", "seed", "candidate_class", "yield_kg_ha_registry", "irrigation_events_per_year",
        "nitrogen_events_per_year", "small_irrigation_fraction", "distinct_annual_action_schedules",
    ]].to_string(index=False))
    print("No training or DSSAT simulation was run.")


if __name__ == "__main__":
    main()
