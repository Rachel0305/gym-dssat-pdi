"""Pool 100K historical PPO seeds 0-7 to show N-event frequency by timing/dose.

Uses only saved action/evaluation records. No model loading or DSSAT replay.
The figure is descriptive: color is the percentage of positive N events in a bin.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm


ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "results/section31_revision_20261102"
OUT = REV / "figureS2_nitrogen_application_density_20261102"
OUT.mkdir(parents=True, exist_ok=True)

REGISTRY = ROOT / "results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv"
BASELINE_REGISTRY = REV / "supplementary_full_baseline_metrics.csv"
FROZEN_ANNUAL = ROOT / "results/three_route_results_126_20261027/reference_annual_50.csv"
YC_STEP_LEVEL = ROOT / "results/yc_random_weather_ppo/004_05/evaluation_step_level_all_models.csv"
YC_MODEL_MANIFEST = ROOT / "results/yc_random_weather_ppo/004_05/all_model_manifest_0_7.csv"

SITES = ["SY", "HL", "LC", "YC", "FQ"]
SITE_CODE = {"SY": "SYA", "HL": "HLA", "LC": "LCA", "YC": "YCA", "FQ": "FQA"}
REFERENCE_SCENARIO = {
    "SY": "official_extension_expert",
    "HL": "official_extension_expert",
    "LC": "recorded_farmer_template",
    "YC": "official_extension_expert",
    "FQ": "official_extension_expert",
}
YEARS = list(range(2014, 2024))
FQ_EXCLUDED_YEAR = -1  # archived event sources do not match the frozen FQ annual record
DAP_BINS = np.arange(0, 151, 10)
DOSE_BINS = np.arange(0, 241, 20)


def canonical_path(p: str | Path) -> Path:
    p = Path(str(p).replace("\\", "/"))
    return p if p.is_absolute() else ROOT / p


def experiment_root_from_model(model_path: str) -> Path:
    model = canonical_path(model_path.split(";")[0].strip())
    parts = model.parts
    try:
        idx = parts.index("models")
    except ValueError as exc:
        raise ValueError(f"Cannot locate models directory in registered model path: {model}") from exc
    return Path(*parts[:idx])


def load_ppo_events(registry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries, event_frames = [], []
    for site in SITES:
        group = registry.loc[(registry.site == site) & (registry.regime == "historical")].copy()
        expected_seeds = set(range(8))
        if set(group.seed.astype(int)) != expected_seeds:
            raise ValueError(f"{site}: historical registry seeds are not exactly 0-7")

        if site == "YC":
            # The YC step-level table preserves saved observed-weather actions for
            # the original eight-seed cohort; use it instead of missing daily CSVs.
            models = pd.read_csv(YC_MODEL_MANIFEST)
            models = models.loc[models.training_regime == "HISTORICAL_WEATHER"].set_index("ppo_seed")
            step = pd.read_csv(
                YC_STEP_LEVEL,
                usecols=["training_regime", "ppo_seed", "model_id", "evaluation_weather_type",
                         "evaluation_weather_year", "episode_key", "dap", "fertilizer_action_kgN_ha"],
                low_memory=False,
            )
            step = step.loc[(step.training_regime == "HISTORICAL_WEATHER") &
                            (step.evaluation_weather_type == "observed_weather")].copy()
            step["ppo_seed"] = step.ppo_seed.astype(int)
            step["evaluation_weather_year"] = step.evaluation_weather_year.astype(int)
            for seed in range(8):
                part = step.loc[step.ppo_seed == seed].copy()
                years = set(part.evaluation_weather_year.unique())
                episodes = part.groupby("evaluation_weather_year").episode_key.nunique()
                if years != set(YEARS) or not (episodes == 1).all():
                    raise ValueError(f"YC seed {seed}: incomplete observed-weather episode coverage")
                registered_model = str(group.loc[group.seed.astype(int) == seed, "model_candidates"].iloc[0]).replace("\\", "/")
                evaluated_model = str(models.loc[seed, "model_path"]).replace("\\", "/")
                if registered_model not in evaluated_model and evaluated_model not in registered_model:
                    raise ValueError(f"YC seed {seed}: model manifest mismatch: {registered_model} vs {evaluated_model}")
                part = part.loc[part.fertilizer_action_kgN_ha.fillna(0).astype(float) > 0,
                                ["ppo_seed", "evaluation_weather_year", "episode_key", "dap", "fertilizer_action_kgN_ha"]]
                part = part.rename(columns={"ppo_seed": "seed", "evaluation_weather_year": "year",
                                            "fertilizer_action_kgN_ha": "dose_kg_ha"})
                part["source"] = "PPO"
                part["site"] = site
                event_frames.append(part)
                annual = step.loc[step.ppo_seed == seed].groupby("evaluation_weather_year")["fertilizer_action_kgN_ha"].sum()
                summaries.append({"site": site, "seed": seed, "complete_years": len(years),
                                  "first_year": min(years), "last_year": max(years),
                                  "mean_annual_N_kg_ha_action_log": float(annual.mean()),
                                  "registry_mean_N_kg_ha": float(group.loc[group.seed.astype(int) == seed, "total_n_kg_ha"].iloc[0]),
                                  "annual_N_matches_registry": bool(np.isclose(annual.mean(), float(group.loc[group.seed.astype(int) == seed, "total_n_kg_ha"].iloc[0]), atol=1e-6))})
            continue

        for _, row in group.iterrows():
            seed = int(row.seed)
            exp_root = experiment_root_from_model(row.model_candidates)
            annual_sums = {}
            for year in YEARS:
                p = exp_root / "daily_outputs" / SITE_CODE[site] / f"{SITE_CODE[site]}_{year}_seed{seed}_ckpt100000_daily.csv"
                if not p.exists():
                    raise FileNotFoundError(f"{site} seed {seed}: missing {year} daily action log: {p}")
                if site == "FQ" and year == 2018:
                    p = ROOT / (f"results/hl_fq_8seed_cross_site/055_03_native_auto_corrected2018/replays/FQ/seed{seed}/corrected2018_ppo_daily.csv" if seed < 7 else "results/version2_fq_seed7_corrected2018_063/seed7/corrected2018_ppo_daily.csv")
                    day = pd.read_csv(p, usecols=["dap", "nitrogen_executed_kg_ha"]).rename(columns={"nitrogen_executed_kg_ha": "safe_action_anfer"})
                else:
                    day = pd.read_csv(p, usecols=["dap", "safe_action_anfer"])
                n_action = pd.to_numeric(day.safe_action_anfer, errors="raise").fillna(0)
                annual_sums[year] = float(n_action.sum())
                positive = day.loc[n_action > 0, ["dap"]].copy()
                positive["dose_kg_ha"] = n_action.loc[n_action > 0].to_numpy()
                positive["year"] = year
                positive["seed"] = seed
                positive["source"] = "PPO"
                positive["site"] = site
                event_frames.append(positive)
            included_years = [y for y in YEARS if not (site == "FQ" and y == FQ_EXCLUDED_YEAR)]
            observed_mean_full = float(np.mean(list(annual_sums.values())))
            registry_mean = float(row.total_n_kg_ha)
            matches = bool(np.isclose(observed_mean_full, registry_mean, atol=1e-6))
            # The pre-existing FQ seed-7 action log differs from the registry
            # only in 2018; that year is omitted from every FQ panel.
            if not matches and not (site == "FQ" and seed == 7):
                raise ValueError(f"{site} seed {seed}: full-period action-log mean N differs from registry ({observed_mean_full} vs {registry_mean})")
            summaries.append({"site": site, "seed": seed, "complete_years": len(included_years),
                              "first_year": min(included_years), "last_year": max(included_years),
                              "full_10y_mean_annual_N_kg_ha_action_log": observed_mean_full,
                              "registry_mean_N_kg_ha": registry_mean,
                              "annual_N_matches_registry": matches})

    events = pd.concat(event_frames, ignore_index=True)
    events["dap"] = pd.to_numeric(events.dap, errors="raise")
    events["dose_kg_ha"] = pd.to_numeric(events.dose_kg_ha, errors="raise")
    events = events.loc[~((events.site == "FQ") & (events.year.astype(int) == FQ_EXCLUDED_YEAR))].copy()
    return events, pd.DataFrame(summaries)


def load_reference_events(baselines: pd.DataFrame, frozen: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, audit = [], []
    for site in SITES:
        scenario = REFERENCE_SCENARIO[site]
        row = baselines.loc[(baselines.site == site) & (baselines.scenario == scenario)]
        if len(row) != 1:
            raise ValueError(f"Expected one reference source for {site}/{scenario}, got {len(row)}")
        summary_path = canonical_path(row.iloc[0].source_file)
        event_path = Path(str(summary_path).replace("_season_summary.csv", "_management_events.csv"))
        if not event_path.exists():
            raise FileNotFoundError(event_path)
        d = pd.read_csv(event_path, usecols=["year", "scenario", "dap", "nitrogen_executed_kg_ha"])
        d = d.loc[(d.scenario == scenario) & (pd.to_numeric(d.nitrogen_executed_kg_ha, errors="coerce").fillna(0) > 0)].copy()
        d = d.rename(columns={"nitrogen_executed_kg_ha": "dose_kg_ha"})
        if site == "FQ":
            import re
            mgmt = (ROOT / "benchmark_results/088_00_fq2018_input_quality_correction_run_corrected2018/snapshots/FQA/2018/official_extension_expert/MgmtEvent.OUT").read_text()
            pairs = list(dict.fromkeys((float(a), float(b)) for a, b in re.findall(r"\s(\d+)\s+MZ\s+Fertilizer\s+([\d.]+)", mgmt)))
            corrected = pd.DataFrame(pairs, columns=["dap", "dose_kg_ha"])
            corrected["year"] = 2018
            corrected["scenario"] = scenario
            d = pd.concat([d.loc[d.year != 2018], corrected], ignore_index=True)
        d["site"] = site
        d["seed"] = np.nan
        d["episode_key"] = "reference_" + d.year.astype(str)
        d["source"] = "Reference"
        if site == "FQ":
            d = d.loc[d.year != FQ_EXCLUDED_YEAR].copy()
        actual = d.groupby("year").dose_kg_ha.sum()
        expected = frozen.loc[(frozen.site == site) & (frozen.scenario == scenario)].set_index("year").total_n_kg_ha
        differences = actual - expected.reindex(actual.index)
        ok = bool(np.allclose(differences.to_numpy(), 0, atol=1e-6))
        if not ok:
            raise ValueError(f"{site} reference annual N does not match frozen reference after exclusions: {differences.to_dict()}")
        audit.append({"site": site, "reference_scenario": scenario, "complete_years": d.year.nunique(),
                      "n_positive_events": len(d), "annual_N_matches_frozen_reference": ok,
                      "source_event_file": str(event_path.relative_to(ROOT))})
        frames.append(d[["site", "seed", "episode_key", "year", "dap", "dose_kg_ha", "source"]])
    return pd.concat(frames, ignore_index=True), pd.DataFrame(audit)


def plot_density(ax, df: pd.DataFrame, vmax: float):
    hist, xedges, yedges = np.histogram2d(df.dap, df.dose_kg_ha, bins=[DAP_BINS, DOSE_BINS])
    share = hist.T / hist.sum() * 100.0
    mesh = ax.pcolormesh(xedges, yedges, share, cmap="Blues",
                         norm=PowerNorm(gamma=0.6, vmin=0, vmax=vmax), shading="flat")
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 240)
    ax.set_xticks([0, 30, 60, 90, 120, 150])
    ax.set_yticks([0, 40, 80, 120, 160, 200, 240])
    ax.grid(color="white", linewidth=0.45, alpha=0.75)
    return mesh


def main() -> None:
    registry = pd.read_csv(REGISTRY)
    baselines = pd.read_csv(BASELINE_REGISTRY)
    frozen = pd.read_csv(FROZEN_ANNUAL)
    ppo, seed_audit = load_ppo_events(registry)
    reference, reference_audit = load_reference_events(baselines, frozen)
    events = pd.concat([reference, ppo], ignore_index=True)
    events.to_csv(OUT / "nitrogen_application_events_all_primary_seeds.csv", index=False)
    seed_audit.to_csv(OUT / "all_seed_action_log_coverage_audit.csv", index=False)
    reference_audit.to_csv(OUT / "reference_event_source_audit.csv", index=False)
    if set(seed_audit.groupby("site").seed.nunique().to_dict().values()) != {8}:
        raise ValueError("The figure must include exactly eight historical PPO seeds per site")

    # Per-event share gives the same color meaning despite the eightfold
    # difference in number of PPO versus reference seasons.
    vmax = 100.0
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.titlesize": 9.3, "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "svg.fonttype": "none",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(5, 2, figsize=(9.8, 12.0), sharex=True, sharey=True)
    mesh = None
    for i, site in enumerate(SITES):
        base = reference.loc[reference.site == site]
        policy = ppo.loc[ppo.site == site]
        site_seed_audit = seed_audit.loc[seed_audit.site == site]
        for col, frame in enumerate([base, policy]):
            ax = axes[i, col]
            mesh = plot_density(ax, frame, vmax)
            ax.set_title(f"n={len(frame)} positive N events", pad=3, fontsize=8.4)
            ax.set_ylabel("")
            if i == len(SITES) - 1:
                ax.set_xlabel("Day after planting (DAP)")
    fig.suptitle("Frequency distribution of nitrogen-application timing and dose", fontsize=13.2, y=0.992)
    fig.text(0.5, 0.958, "All eight primary 100K historical seeds are pooled within each site; bins are 10 DAP × 20 kg N ha⁻¹",
             ha="center", fontsize=8.4)
    fig.subplots_adjust(left=0.15, right=0.88, top=0.90, bottom=0.055, hspace=0.43, wspace=0.13)
    fig.text(0.35, 0.918, "Site reference", ha="center", va="bottom", fontsize=9.4, fontweight="bold")
    fig.text(0.69, 0.918, "PPO, all primary seeds 0–7", ha="center", va="bottom", fontsize=9.4, fontweight="bold")
    ref_labels = {"SY": "SY\nExpert", "HL": "HL\nExpert", "LC": "LC\nFarmer", "YC": "YC\nExpert", "FQ": "FQ\nExpert"}
    for i, site in enumerate(SITES):
        pos = axes[i, 0].get_position()
        fig.text(0.012, pos.y0 + pos.height / 2, ref_labels[site], ha="left", va="center", fontsize=8.6, fontweight="bold")
    fig.text(0.065, 0.5, "N per event (kg N ha$^{-1}$)", rotation=90, va="center", ha="center", fontsize=8.8)
    cax = fig.add_axes([0.91, 0.18, 0.018, 0.65])
    cb = fig.colorbar(mesh, cax=cax, ticks=[0, 10, 25, 50, 75, 100])
    cb.set_label("Share of positive N events in bin (%)", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.7)

    stem = "figureS2_nitrogen_application_density_all_seeds_0_7"
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)

    summary = events.groupby(["site", "source"], dropna=False).agg(
        positive_N_events=("dap", "size"), years=("year", "nunique"),
        mean_event_dose_kg_ha=("dose_kg_ha", "mean"), median_DAP=("dap", "median"),
    ).reset_index()
    per_seed_counts = ppo.groupby(["site", "seed"]).size().rename("positive_N_events").reset_index()
    full_seed_grid = pd.MultiIndex.from_product([SITES, range(8)], names=["site", "seed"]).to_frame(index=False)
    per_seed_counts = full_seed_grid.merge(per_seed_counts, on=["site", "seed"], how="left").fillna({"positive_N_events": 0})
    per_seed_counts["positive_N_events"] = per_seed_counts.positive_N_events.astype(int)
    per_seed_counts = per_seed_counts.merge(seed_audit[["site", "seed", "complete_years", "annual_N_matches_registry"]], on=["site", "seed"], how="left")
    per_seed_counts.to_csv(OUT / "all_seed_N_event_counts.csv", index=False)
    summary.to_csv(OUT / "all_seed_density_summary.csv", index=False)
    (OUT / "figureS2_all_seeds_caption_zh.md").write_text(
        "# 图S2. 五站全部主分析seed的施氮时间与单次剂量频率\n\n"
        "每个站点左侧为本站参照管理，右侧汇总历史天气训练组的全部8个主分析seed（seed 0–7，100K）在2014–2023年的施氮记录。横轴为播种后天数（DAP），纵轴为单次施氮量。网格为10天×20 kg N ha⁻¹；颜色表示该管理组全部正施氮事件中落入该网格的百分比，所有面板共用同一色标，因此颜色表示频率，不表示产量或管理收益。PPO组每站最多80个seed–year评价情景；参照组为10个评价年份。SY、HL、YC和FQ使用专家管理参照，LC使用农户记录模板。FQ的2018年使用此前完成的修正版8个PPO策略逐日动作记录及修正版专家基线记录替换旧版，完整纳入2014–2023年10年评价。该图汇总事件频率，不能显示具体seed差异；YC的额外seed 8–15补充批次未并入主分析seed 0–7比较。\n",
        encoding="utf-8",
    )
    print("Figure files:", *(str(OUT / f"{stem}.{x}") for x in ("png", "svg", "pdf")), sep="\n")
    print("\nSeed coverage:\n", seed_audit.groupby("site").agg(seeds=("seed", "nunique"), years=("complete_years", "min")).to_string())
    print("\nEvent summary:\n", summary.to_string(index=False))
    print("\nSeed N-log mismatches:\n", seed_audit.loc[~seed_audit.annual_N_matches_registry].to_string(index=False))


if __name__ == "__main__":
    main()
