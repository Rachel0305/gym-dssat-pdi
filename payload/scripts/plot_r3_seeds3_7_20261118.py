from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/r3_baseline_comparison_20261115"
RUNS = ROOT / "experiments/five_site_masked_r3/runs/r3"
REFERENCE = ROOT / "results/joint_ppo_daily_five_scenario_seed0-3_20261106"
FIELDS = {
    "soil_water_mm": "Soil water (mm)",
    "water_stress_index_wspd": "Water stress",
    "nitrogen_stress_index_nstd": "Nitrogen stress",
    "irrigation_executed_mm": "Irrigation (mm)",
    "nitrogen_executed_kg_ha": "Nitrogen (kg/ha)",
    "grain_yield_kg_ha": "Grain (kg/ha)",
    "unified_cumulative_reward": "Cumulative economic score",
}
MAP = {
    "swfac": "water_stress_index_wspd", "nstres": "nitrogen_stress_index_nstd",
    "safe_action_amir": "irrigation_executed_mm", "safe_action_anfer": "nitrogen_executed_kg_ha",
    "grnwt": "grain_yield_kg_ha", "rain": "rainfall_mm",
}
LABELS = dict(null="Null", recorded_farmer_template="Recorded template",
              dssat_auto_external_n="DSSAT auto + external N",
              official_extension_expert="Official expert", rl_candidate="R3")
COLORS = ["#555555", "#C44E52", "#AD7900", "#7E63B6", "#21844F"]


def draw(data, site, seed, year, source):
    fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex=True)
    weather, *panels = axes.flat
    baseline = data[data.scenario.eq("null")]
    weather.bar(baseline.dap, baseline.rainfall_mm, color="#80A9C7")
    weather.set_ylabel("Rain (mm)")
    for color, (scenario, label) in zip(COLORS, LABELS.items()):
        season = data[data.scenario.eq(scenario)]
        for ax, (field, title) in zip(panels, FIELDS.items()):
            ax.set_ylabel(title)
            if field in ("irrigation_executed_mm", "nitrogen_executed_kg_ha"):
                events = season[season[field].gt(0)]
                ax.vlines(events.dap, 0, events[field], color=color, alpha=.75)
                ax.scatter(events.dap, events[field], color=color, s=7)
            else:
                ax.plot(season.dap, season[field], color=color, lw=1, label=label)
            ax.grid(alpha=.18)
    panels[0].text(.02, .95, "R3 soil water unavailable", transform=panels[0].transAxes, va="top", fontsize=8)
    panels[1].text(.02, .95, "R3 SWFAC | baselines WSPD", transform=panels[1].transAxes, va="top", fontsize=8)
    panels[2].text(.02, .95, "R3 NSTRES | baselines NSTD", transform=panels[2].transAxes, va="top", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Days from baseline planting")
    fig.suptitle(f"{site} | {year} | R3 seed {seed}")
    fig.legend(*panels[1].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .955), ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, .92))
    path = OUT / "R3" / site / f"seed_{seed:02d}" / f"{site}_{year}_R3_seed{seed}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return dict(site=site, seed=seed, year=year, source=str(source.relative_to(ROOT)), figure=str(path.relative_to(OUT)))


def main(station_filter=None):
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    outcomes = []
    for station in sorted(RUNS.iterdir()):
        if station_filter and station.name != station_filter:
            continue
        site = station.name + "A"
        ref = REFERENCE / station.name / "seed_00/tables" / f"{station.name}_five_scenario_daily.csv"
        if not ref.exists():
            continue
        baselines = pd.read_csv(ref, keep_default_na=False)
        baselines = baselines[baselines.scenario.isin(list(LABELS)[:-1])]
        for latest in sorted(station.glob("*/latest.json")):
            if int(latest.parent.name) not in range(3, 8):
                continue
            checkpoint = json.loads(latest.read_text(encoding="utf-8-sig"))
            if checkpoint["step"] != 100080:
                continue
            folder = latest.parent / checkpoint["folder"]
            for source in sorted(folder.glob("daily_outputs/*/*_ckpt100080_daily.csv")):
                daily = pd.read_csv(source, usecols=["year", "seed", "date", *MAP]).rename(columns=MAP)
                year, seed = int(daily.year.iloc[0]), int(daily.seed.iloc[0])
                baseline = baselines[baselines.year.eq(year)]
                if set(baseline.scenario) != set(list(LABELS)[:-1]):
                    continue
                raw_rows = len(daily)
                # Initialization can log a decision and crop state on the same date.
                # Retain all applied inputs and the last reported state for each date.
                inputs = ["irrigation_executed_mm", "nitrogen_executed_kg_ha"]
                by_date = daily.groupby("date", sort=False)
                assert by_date.rainfall_mm.nunique().le(1).all()
                applied = by_date[inputs].sum()
                daily = by_date.last()
                daily[inputs] = applied
                daily = daily.reset_index()
                daily["scenario"] = "rl_candidate"
                data = pd.concat([baseline, daily], ignore_index=True)
                for field in [*FIELDS, "rainfall_mm"]:
                    data[field] = pd.to_numeric(data[field], errors="coerce")
                data["date"] = pd.to_datetime(data.date, format="mixed")
                null = data[data.scenario.eq("null")]
                origin = (null.date - pd.to_timedelta(null.dap, unit="D")).iloc[0]
                data["dap"] = (data.date - origin).dt.days
                data = data.sort_values("date")
                for scenario, part in data.groupby("scenario"):
                    irrigation = part.irrigation_executed_mm
                    nitrogen = part.nitrogen_executed_kg_ha
                    grain = part.grain_yield_kg_ha.iloc[-1]
                    score = -1.1 * irrigation - .79 * nitrogen
                    score.iloc[-1] += .158 * grain
                    data.loc[part.index, "unified_cumulative_reward"] = score.cumsum()
                    outcomes.append(dict(method="R3", site=site, seed=seed, year=year,
                        scenario=scenario, yield_kg_ha=grain, irrigation_mm=irrigation.sum(),
                        nitrogen_kg_ha=nitrogen.sum(), score=score.sum(),
                        PFP_N=grain / nitrogen.sum() if nitrogen.sum() else float("nan")))
                index.append(draw(data, site, seed, year, source) | {"raw_rows": raw_rows, "unique_dates": len(daily)})
    for rows, filename in [(index, "r3_seeds3_7_figure_index.csv"), (outcomes, "r3_seeds3_7_seasons.csv")]:
        data = pd.DataFrame(rows)
        assert not data.empty
        path = OUT / filename
        if station_filter and path.exists():
            existing = pd.read_csv(path, keep_default_na=False)
            data = pd.concat([existing[existing.site.ne(station_filter + "A")], data], ignore_index=True)
        data.to_csv(path, index=False)

if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) == 2 else None)





