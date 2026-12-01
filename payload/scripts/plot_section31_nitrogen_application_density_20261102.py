"""Plot N application timing-dose distributions for selected PPO candidates.

This is a descriptive figure based on saved daily evaluation logs only; it does
not run DSSAT or load policy models.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/section31_revision_20261102"
OUT = RESULTS / "figureS2_nitrogen_application_density_20261102"
OUT.mkdir(parents=True, exist_ok=True)

SELECTED = RESULTS / "figure1_candidate_policy_selection_audit.csv"
BASELINES = RESULTS / "supplementary_full_baseline_metrics.csv"
FROZEN_ANNUAL = ROOT / "results/three_route_results_126_20261027/reference_annual_50.csv"

SITE_META = {
    "SY": {"code": "SYA", "baseline": "official_extension_expert", "baseline_label": "Expert"},
    "HL": {"code": "HLA", "baseline": "official_extension_expert", "baseline_label": "Expert"},
    "LC": {"code": "LCA", "baseline": "recorded_farmer_template", "baseline_label": "Farmer template"},
    "FQ": {"code": "FQA", "baseline": "official_extension_expert", "baseline_label": "Expert"},
}
FQ_EXCLUDE_YEAR = 2018  # archived baseline event log differs from the frozen reference in this year
YEARS = set(range(2014, 2024))
DAP_BINS = np.arange(0, 151, 10)
DOSE_BINS = np.arange(0, 221, 20)


def read_positive_ppo_events(row: pd.Series, site: str) -> pd.DataFrame:
    code = SITE_META[site]["code"]
    root = ROOT / str(row["source_experiment"])
    parts = []
    for year in sorted(YEARS):
        p = root / "daily_outputs" / code / f"{code}_{year}_seed{int(row['seed'])}_ckpt100000_daily.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing PPO daily evaluation log: {p}")
        day = pd.read_csv(p, usecols=["dap", "safe_action_anfer"])
        day = day.loc[day["safe_action_anfer"].fillna(0).astype(float) > 0, ["dap", "safe_action_anfer"]]
        day = day.rename(columns={"safe_action_anfer": "dose_kg_ha"})
        day["year"] = year
        day["source"] = "PPO"
        day["site"] = site
        day["seed"] = int(row["seed"])
        parts.append(day)
    result = pd.concat(parts, ignore_index=True)
    result["dap"] = pd.to_numeric(result["dap"], errors="raise")
    result["dose_kg_ha"] = pd.to_numeric(result["dose_kg_ha"], errors="raise")
    return result


def read_baseline_events(site: str, baseline_rows: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    scenario = SITE_META[site]["baseline"]
    row = baseline_rows.loc[(baseline_rows["site"] == site) & (baseline_rows["scenario"] == scenario)]
    if len(row) != 1:
        raise ValueError(f"Expected one baseline row for {site}/{scenario}, got {len(row)}")
    summary = ROOT / str(row.iloc[0]["source_file"])
    events_path = Path(str(summary).replace("_season_summary.csv", "_management_events.csv"))
    if not events_path.exists():
        raise FileNotFoundError(events_path)
    d = pd.read_csv(events_path, usecols=["year", "scenario", "dap", "nitrogen_executed_kg_ha"])
    d = d.loc[(d["scenario"] == scenario) & (d["nitrogen_executed_kg_ha"].fillna(0) > 0)].copy()
    d = d.rename(columns={"nitrogen_executed_kg_ha": "dose_kg_ha"})
    d["site"] = site
    d["source"] = "Reference"
    d["seed"] = np.nan
    if site == "FQ":
        d = d.loc[d["year"] != FQ_EXCLUDE_YEAR].copy()
    d["dap"] = pd.to_numeric(d["dap"], errors="raise")
    d["dose_kg_ha"] = pd.to_numeric(d["dose_kg_ha"], errors="raise")
    return d, events_path


def validate_baseline_n(site: str, events: pd.DataFrame, frozen: pd.DataFrame) -> None:
    # For the years included in this figure, the event-log seasonal N total must
    # match the frozen site-reference record. FQ 2018 is excluded from both arms.
    actual = events.groupby("year")["dose_kg_ha"].sum()
    expected = frozen.loc[(frozen["site"] == site) & (frozen["scenario"] == SITE_META[site]["baseline"])].set_index("year")["total_n_kg_ha"]
    years = set(actual.index.astype(int))
    if site == "FQ":
        years.discard(FQ_EXCLUDE_YEAR)
    if years != set(expected.index.astype(int)) - ({FQ_EXCLUDE_YEAR} if site == "FQ" else set()):
        raise ValueError(f"Baseline coverage mismatch for {site}: {sorted(years)}")
    diffs = actual - expected.reindex(actual.index)
    if not np.allclose(diffs.to_numpy(), 0, atol=1e-6):
        raise ValueError(f"Baseline N-event totals do not match frozen reference for {site}: {diffs.to_dict()}")


def draw_density(ax, frame: pd.DataFrame, vmax: float):
    hist, xedges, yedges = np.histogram2d(
        frame["dap"], frame["dose_kg_ha"], bins=[DAP_BINS, DOSE_BINS]
    )
    if hist.sum() == 0:
        raise ValueError("No positive N events to plot")
    share = hist.T / hist.sum() * 100.0
    mesh = ax.pcolormesh(
        xedges, yedges, share, cmap="Blues",
        norm=PowerNorm(gamma=0.6, vmin=0, vmax=vmax), shading="flat"
    )
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 220)
    ax.set_xticks([0, 30, 60, 90, 120, 150])
    ax.set_yticks([0, 40, 80, 120, 160, 200])
    ax.grid(color="white", linewidth=0.55, alpha=0.75)
    ax.set_axisbelow(False)
    return mesh


def main() -> None:
    selected = pd.read_csv(SELECTED)
    selected = selected.loc[selected["selected_for_figure1"].astype(bool)].set_index("site")
    baselines = pd.read_csv(BASELINES)
    frozen = pd.read_csv(FROZEN_ANNUAL)
    records = []
    site_frames = {}

    for site, meta in SITE_META.items():
        if site not in selected.index:
            raise ValueError(f"No selected candidate seed recorded for {site}")
        ppo = read_positive_ppo_events(selected.loc[site], site)
        ref, source = read_baseline_events(site, baselines)
        validate_baseline_n(site, ref, frozen)
        if site == "FQ":
            ppo = ppo.loc[ppo["year"] != FQ_EXCLUDE_YEAR].copy()
        ppo["baseline_label"] = meta["baseline_label"]
        ref["baseline_label"] = meta["baseline_label"]
        site_frames[site] = (ppo, ref, source, int(selected.loc[site, "seed"]))
        records.extend([ppo, ref])

    event_data = pd.concat(records, ignore_index=True)
    event_data.to_csv(OUT / "nitrogen_application_events_used.csv", index=False)

    # Each cell is the percentage of that strategy's positive N applications
    # falling in a 10-day by 20-kg/ha bin. Shared scale enables direct comparison.
    # Keep one readable, interpretable scale across panels; PowerNorm expands
    # the lower end while the colorbar still reports the original percentages.
    vmax = 100.0

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(4, 2, figsize=(9.2, 10.4), sharex=True, sharey=True, constrained_layout=False)
    meshes = []
    for r, site in enumerate(["SY", "HL", "LC", "FQ"]):
        ppo, ref, _, seed = site_frames[site]
        for c, data in enumerate((ref, ppo)):
            ax = axes[r, c]
            meshes.append(draw_density(ax, data, vmax))
            panel_name = f"{site} reference ({SITE_META[site]['baseline_label']})" if c == 0 else f"{site} PPO candidate (seed {seed})"
            ax.set_title(f"{panel_name} · n={len(data)} applications", pad=6)
            ax.set_ylabel("")
            if r == 3:
                ax.set_xlabel("Day after planting (DAP)")
            ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Timing and dose distribution of nitrogen applications", fontsize=14, y=0.985)
    fig.text(0.5, 0.955, "Each cell shows the share of positive N applications in a 10-day × 20-kg N ha⁻¹ bin", ha="center", fontsize=9)
    fig.text(0.025, 0.5, "N per application (kg N ha$^{-1}$)", rotation=90, va="center", ha="center", fontsize=9.5)
    fig.subplots_adjust(left=0.09, right=0.89, top=0.925, bottom=0.065, hspace=0.34, wspace=0.16)
    cax = fig.add_axes([0.915, 0.18, 0.018, 0.65])
    cb = fig.colorbar(meshes[-1], cax=cax, ticks=[0, 10, 25, 50, 75, 100])
    cb.set_label("Applications in bin (%)", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"figureS2_nitrogen_application_density.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    counts = event_data.groupby(["site", "source", "baseline_label"], dropna=False).agg(
        event_count=("dap", "size"), years=("year", "nunique"),
        mean_application_dose_kg_ha=("dose_kg_ha", "mean"),
        median_dap=("dap", "median"),
    ).reset_index()
    counts.to_csv(OUT / "density_plot_sample_summary.csv", index=False)
    caption = """# Figure S2. Nitrogen application timing and dose distributions\n\n"""
    caption += (
        "For each site, the two panels compare the selected PPO candidate shown in Figure 1 with the site's reference management. "
        "The x-axis is day after planting (DAP), the y-axis is nitrogen applied per event, and each 10-day by 20-kg N ha−1 cell "
        "shows the percentage of that strategy's positive nitrogen-application events in the cell. Thus, colors encode event frequency "
        "within each strategy, not yield or management benefit. SY and HL use the expert reference, LC uses the recorded farmer template, "
        "and FQ uses the expert reference. The archived FQ expert event log differs from the frozen annual nitrogen total in 2018; therefore, "
        "2018 was omitted from both FQ panels and the remaining nine matched years are shown. PPO candidates are SY seed 6, HL seed 5, LC seed 7, "
        "and FQ seed 4, each at 100,000 training steps. These are descriptive schedules for the selected policies, not a population-level "
        "estimate across all PPO seeds. No selected candidate is shown for YC because the current Figure 1 selection audit contains none."
    )
    (OUT / "figureS2_caption_zh.md").write_text(
        "# 图S2. 氮肥施用时期与单次施用量分布\n\n"
        "每个站点并列展示图1所选PPO候选策略与本站参照管理。横轴为播种后天数（DAP），纵轴为单次施氮量；每个10天×20 kg N ha⁻¹网格中的颜色表示该策略全部正施氮事件中落入该网格的比例。颜色仅表示施氮事件分布，不表示产量或管理收益。SY和HL使用专家参照，LC使用农户记录模板，FQ使用专家参照。FQ存档的专家管理事件日志与冻结年施氮量在2018年不一致，因此FQ两组均剔除2018年，仅展示其余9个可匹配年份。PPO候选分别为SY seed 6、HL seed 5、LC seed 7和FQ seed 4，均为100,000训练步。该图描述所选策略，不代表全部PPO随机种子的总体分布。当前图1筛选审计中没有YC候选策略，因此未绘制YC面板。\n",
        encoding="utf-8",
    )
    (OUT / "figureS2_caption_en.md").write_text(caption, encoding="utf-8")
    print(f"Saved figure and audit tables under {OUT}")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
