import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_r3_baseline_comparison_20261115 import COLORS, LABELS, OUT

METRICS = {
    "yield_kg_ha": "Grain yield (kg/ha)",
    "irrigation_mm": "Irrigation (mm)",
    "nitrogen_kg_ha": "Nitrogen applied (kg/ha)",
    "WP_ET_kg_m3": "WP_ET (kg/m³)",
    "PFP_N_kg_kg": "PFP_N (kg/kg)",
}


def main(site):

    data = pd.concat([pd.read_csv(OUT / name, keep_default_na=False) for name in ("r3_seasons.csv", "r3_seeds3_7_seasons.csv")], ignore_index=True)
    data = data[data.site.eq(site)].copy()
    key = ["seed", "year", "scenario"]
    assert not data.duplicated(key).any()
    assert set(map(tuple, data[key].to_numpy())) == {
        (seed, year, scenario)
        for seed in range(8) for year in range(2014, 2024) for scenario in LABELS
    }
    station = site[:-1]
    reference = OUT.parent / "joint_ppo_daily_five_scenario_seed0-3_20261106"
    reference = reference / station / "seed_00/tables" / f"{station}_five_scenario_season_summary.csv"
    baseline = pd.read_csv(reference, keep_default_na=False)
    baseline = baseline[baseline.scenario.ne("rl_candidate")]
    data = data.merge(baseline[["year", "scenario", "etcp_mm"]],
                      on=["year", "scenario"], how="left", validate="many_to_one")
    data["ETCP_mm"] = pd.to_numeric(data.pop("etcp_mm"), errors="raise")
    assert data.loc[data.scenario.ne("rl_candidate"), "ETCP_mm"].gt(0).all()
    replay = OUT / "etcp_replay_20261118/replays" / station / "R3"
    exact = pd.concat([pd.read_csv(replay / f"100080_{seed}/seasons.csv") for seed in range(8)])
    assert len(exact) == 80 and not exact.duplicated(["seed", "year"]).any()
    metrics = ["yield_kg_ha", "irrigation_mm", "nitrogen_kg_ha", "ETCP_mm"]
    data = data.set_index(key)
    exact = exact.assign(scenario="rl_candidate").set_index(key)
    data.loc[exact.index, metrics] = exact[metrics]
    if station == "FQ":
        base = OUT.parents[1] / "benchmark_results/088_00_fq2018_input_quality_correction_run_corrected2018/evaluation/051_02_baseline_summary.csv"
        corrected = pd.read_csv(base, keep_default_na=False).rename(columns={"grain_yield_kg_ha": "yield_kg_ha",
            "actual_irrigation_mm": "irrigation_mm", "actual_nitrogen_kg_ha": "nitrogen_kg_ha", "etcp_mm": "ETCP_mm"})
        corrected = corrected.set_index("scenario")
        auto = pd.read_csv(OUT.parent / "five_site_selected_policy_comparison/fq2018_corrected/auto_baseline/evaluation/051_01_external_auto_n_summary.csv").iloc[0]
        corrected.loc["dssat_auto_external_n", metrics] = [
            auto.grain_yield_kg_ha, auto.actual_irrigation_mm, auto.actual_nitrogen_kg_ha,
            corrected.loc["dssat_auto", "ETCP_mm"]]
        assert abs(auto.grain_yield_kg_ha / (10 * corrected.loc["dssat_auto_external_n", "ETCP_mm"]) - auto.WP_ET_kg_m3) < .001
        for scenario in list(LABELS)[:-1]:
            for seed in range(8):
                data.loc[(seed, 2018, scenario), metrics] = corrected.loc[scenario, metrics].to_numpy()
    data = data.reset_index()
    assert data[metrics].notna().all().all() and data.ETCP_mm.gt(0).all()
    if station == "FQ":
        assert data.loc[data.year.eq(2018), "yield_kg_ha"].gt(0).all()
    data["WP_ET_kg_m3"] = data.yield_kg_ha / (10 * data.ETCP_mm)
    data["score"] = .158 * data.yield_kg_ha - 1.1 * data.irrigation_mm - .79 * data.nitrogen_kg_ha
    data["PFP_N_kg_kg"] = data.pop("PFP_N")
    data["PFP_N_kg_kg"] = data.yield_kg_ha / data.nitrogen_kg_ha.where(data.nitrogen_kg_ha.gt(0))
    folder = OUT / "R3" / site
    data.sort_values(key).to_csv(folder / f"{site}_annual_five_scenario_metrics_corrected.csv", index=False)
    for seed, subset in data.groupby("seed"):
        fig, axes = plt.subplots(5, 1, figsize=(13, 12), sharex=True)
        years = sorted(subset.year.unique())
        x = np.arange(len(years))
        for ax, (metric, ylabel) in zip(axes, METRICS.items()):
            for offset, ((scenario, label), color) in enumerate(zip(LABELS.items(), COLORS), start=-2):
                values = subset[subset.scenario.eq(scenario)].set_index("year").loc[years, metric]
                pos = x + .16 * offset
                ax.bar(pos, values.fillna(0), width=.15, color=color, label=label)
                missing = values.isna().to_numpy()
                if missing.any():
                    ax.plot(pos[missing], np.full(missing.sum(), .03),
                            transform=ax.get_xaxis_transform(), ls="none", marker="x",
                            color=color, markersize=5)
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
        axes[-1].set_xticks(x, years)
        fig.suptitle(f"{site} annual five-scenario comparison | R3 seed {seed}")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(.5, .95), ncol=5, frameon=False)
        fig.text(.5, .015, "× = PFP_N undefined at zero nitrogen input",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .035, 1, .925))
        path = folder / f"seed_{seed:02d}" / f"{site}_seed{seed}_annual_five_scenario.png"
        temporary = path.with_suffix(".tmp")
        fig.savefig(temporary, format="png", dpi=150)
        temporary.replace(path)
        plt.close(fig)


if __name__ == "__main__":
    for site in sys.argv[1:] or sorted(pd.read_csv(OUT / "r3_seasons.csv").site.unique()):
        main(site)






