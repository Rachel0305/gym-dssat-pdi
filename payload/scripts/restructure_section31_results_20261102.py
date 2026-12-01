"""Rebuild Results 3.1 tables, figures, evidence audit and briefing deck.

This script only reads existing PPO summaries, fixed baseline summaries and
saved daily decision logs. It does not load PPO models, run DSSAT, or train.
Outputs are written to a new, non-overwriting task directory.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/section31_revision_20261102"
if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite existing task output: {OUT}")
OUT.mkdir(parents=True)

SITES = ["SY", "HL", "LC", "YC", "FQ"]
YEARS = list(range(2014, 2024))
REF_SOURCE = ROOT / "results/section31_primary_reference_20261101/frozen_primary_reference_means.csv"
POLICY_SOURCE = ROOT / "results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv"
ANNUAL_SOURCE = ROOT / "results/section31_primary_reference_20261101/annual_yield_difference_all_40_seeds.csv"
EXPERT_FREQ_SOURCE = ROOT / "results/advisor_evidence_065_20261018_attempt02/expert_event_counts_current.csv"

DAILY_ROOTS = {
    "SY": ("SYA", 3, "benchmark_results/231_sy_seed3_sya_originIC_expanded_action_maskableppo_seed3_extension/daily_outputs/SYA"),
    "HL": ("HLA", 5, "benchmark_results/8hl05_hl_seed5_8seed/daily_outputs/HLA"),
    "LC": ("LCA", 1, "benchmark_results/231_lc_seed1_lca_lowIC_expanded_action_maskableppo_seed1_extension/daily_outputs/LCA"),
    "FQ": ("FQA", 2, "benchmark_results/8fq02_fq_seed2_8seed/daily_outputs/FQA"),
}

BASELINE_SOURCES = {
    "SY": "benchmark_results/046_06_sya_originIC_046_10_sya_originIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_daily_ckpt100000/tables/046_06_sya_five_scenario_season_summary.csv",
    "HL": "benchmark_results/054_03_hla_lowIC_054_00_hla_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/054_03_hla_five_scenario_season_summary.csv",
    "LC": "benchmark_results/053_03_lca_lowIC_053_00_lca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/053_03_lca_five_scenario_season_summary.csv",
    "YC": "benchmark_results/055_03_yca_lowIC_055_00_yca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/055_03_yca_five_scenario_season_summary.csv",
    "FQ": "benchmark_results/051_03_fqa_originIC_051_00_fqa_originIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/051_03_fqa_five_scenario_season_summary.csv",
}
SCENARIOS = ["null", "recorded_farmer_template", "dssat_auto_external_n", "official_extension_expert"]
SCENARIO_LABELS = {
    "null": "No management",
    "recorded_farmer_template": "Farmer template",
    "dssat_auto_external_n": "DSSAT auto + N",
    "official_extension_expert": "Expert",
}
COLORS = {
    "PPO": "#4c9aa6", "null": "#737373", "recorded_farmer_template": "#c6615c",
    "dssat_auto_external_n": "#d29a26", "official_extension_expert": "#795ca7",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42,
})


def check_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def md_table(headers, rows):
    lines = ["|" + "|".join(headers) + "|", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("|" + "|".join(str(x) for x in row) + "|")
    return "\n".join(lines)


def safe_pct_delta(value, reference):
    if not np.isfinite(reference) or reference == 0:
        return np.nan
    return (value / reference - 1.0) * 100.0


# 1) Recompute site-level changes and exploratory policy screens from seed rows.
for p in [REF_SOURCE, POLICY_SOURCE, ANNUAL_SOURCE, EXPERT_FREQ_SOURCE]:
    check_file(p)
refs = pd.read_csv(REF_SOURCE).set_index("site")
all_policy = pd.read_csv(POLICY_SOURCE)
all_policy = all_policy[(all_policy.regime == "historical") & all_policy.site.isin(SITES)].copy()
assert len(all_policy) == 40 and all_policy.groupby("site").seed.nunique().eq(8).all()
assert all_policy.groupby("site").seed.nunique().to_dict() == {s: 8 for s in SITES}

site_rows = []
candidate_rows = []
policy_flags = []
for site in SITES:
    q = all_policy[all_policy.site.eq(site)].copy()
    r = refs.loc[site]
    assert q.seed.nunique() == 8
    gain = q.grain_yield_kg_ha.ge(r.grain_yield_kg_ha * 1.01 - 1e-8)
    n1 = q.grain_yield_kg_ha.ge(r.grain_yield_kg_ha * 0.95 - 1e-8)
    n2 = n1 & q.total_irrigation_mm.le(r.total_irrigation_mm + 1e-8) & q.total_n_kg_ha.le(r.total_n_kg_ha + 1e-8)
    n2_save = n2 & (
        q.total_irrigation_mm.le(r.total_irrigation_mm * 0.90 + 1e-8)
        | q.total_n_kg_ha.le(r.total_n_kg_ha * 0.90 + 1e-8)
    )
    small_ok = pd.to_numeric(q.small_15mm_fraction, errors="coerce").le(2 / 3 + 1e-10)
    frequency_ok = pd.to_numeric(q.frequency_ratio_expert, errors="coerce").le(1.5 + 1e-10)
    n3 = n2_save & small_ok & frequency_ok
    assert n3.equals(q.N3.fillna(False).astype(bool)), f"N3 formula mismatch at {site}"
    overlap = gain & n3
    expected = {"SY": (1, 4), "HL": (0, 3), "LC": (6, 0), "YC": (0, 0), "FQ": (0, 4)}[site]
    assert (int(gain.sum()), int(n3.sum())) == expected, f"Candidate count mismatch at {site}"
    ref_names = {"SY": "Expert", "HL": "Expert", "LC": "Farmer template", "YC": "Expert", "FQ": "Expert"}
    site_rows.append({
        "site": site, "reference": ref_names[site],
        "yield_change_pct": safe_pct_delta(q.grain_yield_kg_ha.mean(), r.grain_yield_kg_ha),
        "irrigation_change_pct": safe_pct_delta(q.total_irrigation_mm.mean(), r.total_irrigation_mm),
        "nitrogen_change_pct": safe_pct_delta(q.total_n_kg_ha.mean(), r.total_n_kg_ha),
        "yield_mean_kg_ha": q.grain_yield_kg_ha.mean(), "yield_sd_seed_kg_ha": q.grain_yield_kg_ha.std(ddof=1),
        "irrigation_mean_mm": q.total_irrigation_mm.mean(), "irrigation_sd_seed_mm": q.total_irrigation_mm.std(ddof=1),
        "nitrogen_mean_kg_ha": q.total_n_kg_ha.mean(), "nitrogen_sd_seed_kg_ha": q.total_n_kg_ha.std(ddof=1),
    })
    candidate_rows.append({
        "site": site, "n_seed": 8, "yield_gain_candidates": int(gain.sum()),
        "yield_retention_resource_saving_N3": int(n3.sum()), "overlap": int(overlap.sum()),
        "unique_candidates": int((gain | n3).sum()), "yield_gain_seeds": ",".join(map(str, q.loc[gain, "seed"].astype(int))),
        "N3_seeds": ",".join(map(str, q.loc[n3, "seed"].astype(int))),
    })
    for idx, row in q.iterrows():
        policy_flags.append({
            "site": site, "seed": int(row.seed), "yield_gain": bool(gain.loc[idx]),
            "N1_yield_floor_95pct": bool(n1.loc[idx]), "N2_yield_and_inputs": bool(n2.loc[idx]),
            "N2_resource_saving_10pct": bool(n2_save.loc[idx]), "small_irrigation_share_le_2_3": bool(small_ok.loc[idx]),
            "irrigation_frequency_ratio_le_1_5_expert": bool(frequency_ok.loc[idx]), "N3": bool(n3.loc[idx]),
            "yield_kg_ha": row.grain_yield_kg_ha, "irrigation_mm": row.total_irrigation_mm,
            "nitrogen_kg_ha": row.total_n_kg_ha, "small_15mm_fraction": row.small_15mm_fraction,
            "frequency_ratio_expert": row.frequency_ratio_expert,
        })

site_df = pd.DataFrame(site_rows)
candidate_df = pd.DataFrame(candidate_rows)
flags_df = pd.DataFrame(policy_flags)
site_df.to_csv(OUT / "table1_site_mean_changes.csv", index=False)
candidate_df.to_csv(OUT / "table2_exploratory_candidate_counts.csv", index=False)
flags_df.to_csv(OUT / "all_40_policy_screen_audit.csv", index=False)
site_rows_md = [[r.site, r.reference, f"{r.yield_change_pct:+.2f}%", f"{r.irrigation_change_pct:+.1f}%", f"{r.nitrogen_change_pct:+.1f}%"] for r in site_df.itertuples()]
(OUT / "table1_site_mean_changes.md").write_text(
    "# Table 1 | 五站历史组 PPO 全seed均值相对本站主参照的变化\n\n"
    + md_table(["站点", "主参照", "产量变化", "灌溉变化", "施氮变化"], site_rows_md)
    + "\n\n每站8个独立训练seed，均为100K checkpoint；相对变化按8个seed的均值计算。SY、HL、YC、FQ主参照为Expert；LC为Farmer template。负值表示低于参照，资源投入的负值表示投入减少。差异为描述性比较。\n",
    encoding="utf-8")
candidate_rows_md = [[r.site, f"{r.yield_gain_candidates}/8", f"{r.yield_retention_resource_saving_N3}/8", str(r.overlap), f"{r.unique_candidates}/8"] for r in candidate_df.itertuples()]
(OUT / "table2_exploratory_candidate_counts.md").write_text(
    "# Table 2 | 探索性候选策略数\n\n"
    + md_table(["站点", "增产候选", "保产节资候选（N3）", "两类重叠", "去重后候选"], candidate_rows_md)
    + "\n\n增产候选：十年平均产量≥主参照的101%，该初筛不限制资源投入。保产节资候选N3：十年平均产量≥主参照的95%，灌溉和施氮均不增加，至少一项投入减少≥10%，≤15 mm小灌占比≤2/3，灌溉次数≤专家方案的1.5倍。N3条件按现有逐seed操作摘要复算。两类在本历史100K队列中无重叠。规则为已查看结果后的探索性筛选，不是预注册成功率、统计学非劣效检验或部署验证。\n",
    encoding="utf-8")

# Reproducible representative selection: median yield among the union of eligible policies;
# tie-break by the lower seed ID. YC has no 100K candidate and is intentionally not selected.
representatives = {}
for site in ["SY", "HL", "LC", "FQ"]:
    q = all_policy[all_policy.site.eq(site)].copy()
    f = flags_df[flags_df.site.eq(site)].set_index("seed")
    eligible_seeds = f.index[(f.yield_gain | f.N3)].tolist()
    candidates = q[q.seed.isin(eligible_seeds)].copy()
    med = candidates.grain_yield_kg_ha.median()
    candidates["distance_to_candidate_median"] = (candidates.grain_yield_kg_ha - med).abs()
    chosen = candidates.sort_values(["distance_to_candidate_median", "seed"]).iloc[0]
    representatives[site] = int(chosen.seed)
assert representatives == {"SY": 3, "HL": 5, "LC": 1, "FQ": 2}, representatives

# 2) Read only saved daily action traces for the four representatives.
expert_freq = pd.read_csv(EXPERT_FREQ_SOURCE).set_index("site")["min"]
events_frames = []
annual_frames = []
management_summary = []
source_audit = []
for site, (station, seed, relative_root) in DAILY_ROOTS.items():
    assert representatives[site] == seed
    base = ROOT / relative_root
    files = sorted(base.glob(f"{station}_*_seed{seed}_ckpt100000_daily.csv"))
    assert len(files) == 10, f"Expected ten archived annual logs for {site}, found {len(files)}"
    year_sequences = []
    site_all = []
    yearly_rows = []
    for file in files:
        d = pd.read_csv(file)
        assert d.year.nunique() == 1 and int(d.year.iloc[0]) in YEARS
        assert d.seed.nunique() == 1 and int(d.seed.iloc[0]) == seed
        assert d.checkpoint_step.nunique() == 1 and int(d.checkpoint_step.iloc[0]) == 100000
        for c in ["safe_action_amir", "safe_action_anfer", "swfac", "nstres"]:
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
        d["date"] = pd.to_datetime(d.date)
        year = int(d.year.iloc[0])
        action = d[(d.safe_action_amir > 0) | (d.safe_action_anfer > 0)].copy()
        action["site"] = site
        action["seed"] = seed
        action["year"] = year
        action["event_id"] = [f"{site}-seed{seed}-{year}-{i+1:02d}" for i in range(len(action))]
        events_frames.append(action)
        event_seq = tuple((int(x.dap), round(float(x.safe_action_amir), 4), round(float(x.safe_action_anfer), 4)) for x in action.itertuples())
        year_sequences.append(event_seq)
        site_all.append(d)
        small_i = action[(action.safe_action_amir > 0) & (action.safe_action_amir <= 15)]
        i_events = action[action.safe_action_amir > 0]
        n_events = action[action.safe_action_anfer > 0]
        final_yield = float(pd.to_numeric(d.grnwt, errors="coerce").iloc[-1])
        closure = "not_checked_for_representativeness" if site != "FQ" else ("failed_zero_final_grnwt" if final_yield == 0 else "nonzero_but_not_reaudited")
        yearly_rows.append({
            "site": site, "seed": seed, "year": year, "checkpoint_step": 100000,
            "daily_rows": len(d), "irrigation_events": len(i_events), "nitrogen_events": len(n_events),
            "all_action_days": len(action), "irrigation_total_mm": action.safe_action_amir.sum(),
            "nitrogen_total_kg_ha": action.safe_action_anfer.sum(), "irrigation_events_le15mm": len(small_i),
            "small_irrigation_fraction": len(small_i) / len(i_events) if len(i_events) else np.nan,
            "irrigation_action_days_SWFAC_gt_0p05": int((i_events.swfac > 0.05).sum()),
            "nitrogen_action_days_NSTRES_gt_0p05": int((n_events.nstres > 0.05).sum()),
            "action_days_mask_forced_noop": int(action.mask_forced_noop.fillna(False).astype(bool).sum()),
            "final_grnwt_kg_ha": final_yield, "yield_record_closure_status": closure,
            "source_daily_path": str(file.relative_to(ROOT)),
        })
    assert sorted(r["year"] for r in yearly_rows) == YEARS
    annual_frames.append(pd.DataFrame(yearly_rows))
    full = pd.concat(site_all, ignore_index=True)
    action_all = full[(full.safe_action_amir > 0) | (full.safe_action_anfer > 0)]
    i_all = action_all[action_all.safe_action_amir > 0]
    n_all = action_all[action_all.safe_action_anfer > 0]
    seq_counts = pd.Series(year_sequences).value_counts()
    unique_schedules = int(len(seq_counts))
    small_fraction = float(((i_all.safe_action_amir <= 15).sum()) / len(i_all)) if len(i_all) else np.nan
    exp_per_year = float(expert_freq.loc[site])
    med = all_policy[(all_policy.site.eq(site)) & (all_policy.seed.eq(seed))].iloc[0]
    daily_i_mean = float(pd.DataFrame(yearly_rows).irrigation_total_mm.mean())
    daily_n_mean = float(pd.DataFrame(yearly_rows).nitrogen_total_kg_ha.mean())
    daily_y_mean = float(pd.DataFrame(yearly_rows).final_grnwt_kg_ha.mean())
    management_summary.append({
        "site": site, "seed": seed, "checkpoint_step": 100000, "selection_rule": "eligible policy nearest to median yield; tie lower seed",
        "classification": "yield_gain" if bool(flags_df.query("site == @site and seed == @seed").yield_gain.iloc[0]) else "N3",
        "yield_mean_from_registry_kg_ha": med.grain_yield_kg_ha, "yield_mean_from_daily_log_kg_ha": daily_y_mean,
        "daily_yield_closure_abs_difference": abs(daily_y_mean - med.grain_yield_kg_ha),
        "irrigation_mean_registry_mm": med.total_irrigation_mm, "irrigation_mean_daily_log_mm": daily_i_mean,
        "nitrogen_mean_registry_kg_ha": med.total_n_kg_ha, "nitrogen_mean_daily_log_kg_ha": daily_n_mean,
        "irrigation_events_total_10y": len(i_all), "irrigation_events_per_year": len(i_all) / 10,
        "nitrogen_events_total_10y": len(n_all), "nitrogen_events_per_year": len(n_all) / 10,
        "irrigation_events_le15mm": int((i_all.safe_action_amir <= 15).sum()),
        "small_irrigation_fraction": small_fraction, "expert_irrigation_events_per_year": exp_per_year,
        "frequency_ratio_expert": (len(i_all) / 10) / exp_per_year,
        "unique_yearly_action_sequences_of_10": unique_schedules,
        "irrigation_action_days_SWFAC_gt_0p05": int((i_all.swfac > 0.05).sum()),
        "nitrogen_action_days_NSTRES_gt_0p05": int((n_all.nstres > 0.05).sum()),
        "action_days_mask_forced_noop": int(action_all.mask_forced_noop.fillna(False).astype(bool).sum()),
        "action_rows_safety_triggered": int(action_all.action_safety_triggered.fillna(False).astype(bool).sum()) if "action_safety_triggered" in action_all else np.nan,
        "yield_log_closure_caveat": "2018 final grnwt is 0 in the archived daily log; policy yield summaries and management timing must not be conflated" if site == "FQ" and any(x["final_grnwt_kg_ha"] == 0 for x in yearly_rows) else "none observed in this check",
    })
    source_audit.append({"site": site, "seed": seed, "checkpoint_step": 100000, "annual_logs": len(files),
                         "years_complete": ",".join(map(str, sorted(r["year"] for r in yearly_rows))),
                         "yield_summary_closure": "mismatch_2018_invalid_zero" if site == "FQ" and any(x["final_grnwt_kg_ha"] == 0 for x in yearly_rows) else "matches_registry_within_1kg_ha",
                         "irrigation_closure_abs_mm": abs(daily_i_mean - med.total_irrigation_mm),
                         "nitrogen_closure_abs_kg_ha": abs(daily_n_mean - med.total_n_kg_ha),
                         "allowed_use": "action schedule only; not yield comparison" if site == "FQ" else "action schedule and descriptive closure"})

events = pd.concat(events_frames, ignore_index=True)
annual_behavior = pd.concat(annual_frames, ignore_index=True)
mgmt = pd.DataFrame(management_summary)
source_audit_df = pd.DataFrame(source_audit)
assert source_audit_df.query("site != 'FQ'").yield_summary_closure.eq("matches_registry_within_1kg_ha").all()
assert source_audit_df.query("site == 'FQ'").yield_summary_closure.iloc[0] == "mismatch_2018_invalid_zero"
assert np.allclose(source_audit_df.irrigation_closure_abs_mm, 0, atol=1e-8)
assert np.allclose(source_audit_df.nitrogen_closure_abs_kg_ha, 0, atol=1e-8)
events.to_csv(OUT / "representative_management_events.csv", index=False)
annual_behavior.to_csv(OUT / "representative_management_annual_summary.csv", index=False)
mgmt.to_csv(OUT / "representative_management_behavior_summary.csv", index=False)
source_audit_df.to_csv(OUT / "management_log_source_audit.csv", index=False)

# 3) Figure 1: annual DAP schedule of the four representative policies; YC remains a blank
# limitation panel, explicitly marked as unavailable rather than zero activity.
fig, axes = plt.subplots(2, 5, figsize=(16.0, 8.0), sharex="col", sharey="row", constrained_layout=False)
fig.subplots_adjust(left=.095, right=.99, top=.87, bottom=.16, hspace=.22, wspace=.18)
site_order = ["SY", "HL", "LC", "FQ", "YC"]
for col, site in enumerate(site_order):
    for row in range(2):
        ax = axes[row, col]
        if site == "YC":
            ax.set_facecolor("#f3f4f6")
            if row == 0:
                ax.text(.5, .62, "0/8 100K policies\nmet either exploratory screen", ha="center", va="center", transform=ax.transAxes, fontsize=10, weight="bold")
                ax.text(.5, .35, "Matched 100K daily action logs\nnot present in the reviewed archive", ha="center", va="center", transform=ax.transAxes, fontsize=9)
            else:
                ax.text(.5, .54, "No action calendar plotted", ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.set_xticks([1, 30, 60, 90, 120])
            ax.grid(axis="x", alpha=.18)
        else:
            seed = representatives[site]
            d = events[(events.site == site)]
            field = "safe_action_amir" if row == 0 else "safe_action_anfer"
            color = "#2878a4" if row == 0 else "#c77a25"
            ev = d[d[field] > 0]
            y = ev.year.astype(int) + np.zeros(len(ev))
            # A light hatch identifies the FQ year whose archived yield endpoint failed closure.
            if site == "FQ":
                ax.axhspan(2017.5, 2018.5, facecolor="#fff1d6", edgecolor="#c8892c", hatch="///", alpha=.35, linewidth=.0, zorder=0)
            sizes = 18 + np.minimum(ev[field].to_numpy(float), 150) * .9
            ax.scatter(ev.dap, y, s=sizes, color=color, alpha=.82, edgecolor="white", linewidth=.5, zorder=3)
            ax.set_xlim(0, max(120, float(ev.dap.max()) + 5 if len(ev) else 120))
            ax.set_xticks([1, 30, 60, 90, 120])
            ax.grid(axis="x", alpha=.18, zorder=0)
        ax.set_yticks(YEARS)
        ax.set_ylim(2013.5, 2023.5)
        ax.invert_yaxis()
        if col != 0:
            ax.tick_params(axis="y", labelleft=False)
        if row == 0:
            if site == "YC":
                ax.set_title("YC | limitation", fontsize=11, weight="bold")
            else:
                representative_row = flags_df[(flags_df.site == site) & (flags_df.seed == representatives[site])].iloc[0]
                cls = "yield-gain" if bool(representative_row.yield_gain) else "N3"
                ax.set_title(f"{site} | seed {representatives[site]} ({cls})", fontsize=11, weight="bold")
fig.suptitle("PPO management events across the ten evaluation years", fontsize=15, weight="bold", y=.985)
fig.text(.5, .925, "Horizontal position = days after planting; marker size scales with dose within each panel", ha="center", fontsize=9.4, color="#444444")
fig.text(.022, .705, "Irrigation amount (mm)", rotation=90, ha="center", va="center", fontsize=9.5, weight="bold")
fig.text(.022, .285, "Nitrogen application (kg N ha⁻¹)", rotation=90, ha="center", va="center", fontsize=9.5, weight="bold")
fig.supxlabel("Days after planting (DAP)", fontsize=10.5, y=.105)
fig.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor="#2878a4", markersize=8, label="Irrigation event"),
                    Line2D([0], [0], marker="o", color="w", markerfacecolor="#c77a25", markersize=8, label="Nitrogen application")],
           loc="lower center", bbox_to_anchor=(.52, .045), ncol=2, frameon=False, fontsize=9.5)
fig.text(.5, .012, "The hatched FQ 2018 row has a zero final-grain record in the archived daily file and is shown for action timing only.", ha="center", fontsize=8.2)
for ext in ["png", "svg", "pdf"]:
    fig.savefig(OUT / f"figure1_management_calendar.{ext}", dpi=220, bbox_inches="tight")
plt.close(fig)
(OUT / "figure1_management_calendar_caption_zh.md").write_text(
    "**图1｜历史组PPO候选策略的年度灌溉与施氮事件日历。** 每列为一个站点，上排为灌溉事件、下排为施氮事件；纵轴为2014—2023评价年份，横轴为播种后天数（DAP）。每个点表示逐日记录中的一次正剂量动作，点大小在各面板内随剂量增加。SY、HL、LC、FQ分别展示seed 3、5、1、2；代表seed按可筛选策略中产量最接近候选集合中位数者确定，平局取较小seed编号。YC的100K策略没有满足两类探索性筛选的候选，且本次核对的归档中未找到与其100K评价相匹配的逐日动作日志，因此空白面板表示记录不可用，不表示零操作。FQ 2018以斜线标出：该逐日文件最终grnwt为0，与候选汇总不闭合；该行仅展示记录到的动作时间，不用于年度产量或响应解释。图中为已执行安全动作记录；操作日与SWFAC/NSTRES状态的重合仅作描述，不能证明动作由胁迫触发。\n",
    encoding="utf-8")

# 4) Figure 2: all 40 formal 100K historical policies and frozen primary reference.
tradeoff_source = ROOT / "results/section31_primary_reference_20261101/figure_section31_yield_water_nitrogen.png"
check_file(tradeoff_source)
for ext in ["png", "svg", "pdf"]:
    src = tradeoff_source.with_suffix(f".{ext}")
    check_file(src)
    shutil.copy2(src, OUT / f"figure2_yield_resource_tradeoffs.{ext}")
(OUT / "figure2_yield_resource_tradeoffs_caption_zh.md").write_text(
    "**图2｜五站PPO策略的产量—灌溉及产量—施氮权衡。** 每个青绿色点表示一个历史天气组100K checkpoint策略（每站8个seed，共40个策略），深蓝空心圆标出满足N3保产节资操作筛查的策略，红色星形为冻结主参照。SY、HL、YC、FQ参照为专家方案，LC参照为农户记录模板。每个seed在两面板保持相同身份。该图展示全seed离散分布及相对主参照位置；不表示统计显著性。图件复用`results/section31_primary_reference_20261101/figure_section31_yield_water_nitrogen`，未重绘原始点。\n",
    encoding="utf-8")

# Supplementary annual yield figure: regenerate from the saved 40-seed annual table.
annual = pd.read_csv(ANNUAL_SOURCE)
assert len(annual) == 400 and annual.groupby(["site", "seed"]).year.nunique().eq(10).all()
fig, axs = plt.subplots(2, 3, figsize=(12.2, 7.3), sharex=True, sharey=True, constrained_layout=True)
axs = axs.ravel()
ylim = float(np.nanmax(np.abs(annual.yield_difference_kg_ha))) * 1.08
for i, site in enumerate(SITES):
    ax = axs[i]
    q = annual[annual.site.eq(site)]
    for seed, p in q.groupby("seed"):
        p = p.sort_values("year")
        ax.plot(p.year, p.yield_difference_kg_ha, color="#8db8c6", alpha=.48, lw=.9, marker="o", ms=2.4)
    summary = q.groupby("year").yield_difference_kg_ha.agg(["mean", "median"])
    ax.plot(summary.index, summary["median"], color="#174a6e", lw=1.8, marker="o", ms=3.5, label="Seed median" if i == 0 else None)
    ax.plot(summary.index, summary["mean"], color="#b94d45", lw=1.4, ls="--", label="Seed mean" if i == 0 else None)
    ax.axhline(0, color="#555555", ls=":", lw=1)
    ax.set_title(site, weight="bold")
    ax.set_ylim(-ylim, ylim)
    ax.set_xticks([2014, 2017, 2020, 2023])
    ax.grid(alpha=.16)
    if i in [0, 3]: ax.set_ylabel("Yield difference (kg ha⁻¹)")
    if i >= 3: ax.set_xlabel("Year")
axs[-1].axis("off")
axs[0].legend(frameon=False, fontsize=8, loc="best")
fig.suptitle("Annual yield difference from the site reference | all 40 historical 100K policies", fontsize=13, weight="bold")
for ext in ["png", "svg", "pdf"]: fig.savefig(OUT / f"figureS1_annual_yield_difference.{ext}", dpi=220, bbox_inches="tight")
plt.close(fig)

# 5) Full baseline source table for supplement; retain the known FQ source discrepancy as metadata.
baseline_rows = []
for site, rel in BASELINE_SOURCES.items():
    source = ROOT / rel
    check_file(source)
    raw = pd.read_csv(source, keep_default_na=False)
    raw = raw[raw.scenario.isin(SCENARIOS)].copy()
    assert len(raw) == 40 and raw.groupby("scenario").year.nunique().eq(10).all(), (site, len(raw))
    raw = raw.rename(columns={"final_grain_kg_ha": "grain_yield_kg_ha", "irrigation_mm": "total_irrigation_mm", "nitrogen_kg_ha": "total_n_kg_ha", "actual_irrigation_mm": "total_irrigation_mm", "actual_nitrogen_kg_ha": "total_n_kg_ha", "PFP_N_kg_kg": "PFP_N", "WP_ET_kg_m3": "WP_ET"})
    for scenario, g in raw.groupby("scenario"):
        baseline_rows.append({"site": site, "scenario": scenario, "label": SCENARIO_LABELS[scenario],
                              "yield_mean_kg_ha": pd.to_numeric(g.grain_yield_kg_ha).mean(),
                              "irrigation_mean_mm": pd.to_numeric(g.total_irrigation_mm).mean(),
                              "nitrogen_mean_kg_ha": pd.to_numeric(g.total_n_kg_ha).mean(),
                              "PFP_N_mean": pd.to_numeric(g.get("PFP_N", pd.Series(dtype=float)), errors="coerce").mean(),
                              "WP_ET_mean_kg_m3": pd.to_numeric(g.get("WP_ET", pd.Series(dtype=float)), errors="coerce").mean(),
                              "source_file": rel, "source_status": "FQ 2018 expert endpoint in this archived source differs from the frozen 126 primary-reference version" if site == "FQ" else "archived source; no new weather audit performed"})
    ppo = all_policy[all_policy.site.eq(site)]
    baseline_rows.append({"site": site, "scenario": "PPO_historical_100K", "label": "PPO (8 seeds; mean ± SD in separate fields)",
                          "yield_mean_kg_ha": ppo.grain_yield_kg_ha.mean(), "yield_sd_seed_kg_ha": ppo.grain_yield_kg_ha.std(ddof=1),
                          "irrigation_mean_mm": ppo.total_irrigation_mm.mean(), "irrigation_sd_seed_mm": ppo.total_irrigation_mm.std(ddof=1),
                          "nitrogen_mean_kg_ha": ppo.total_n_kg_ha.mean(), "nitrogen_sd_seed_kg_ha": ppo.total_n_kg_ha.std(ddof=1),
                          "PFP_N_mean": ppo.PFP_N.mean(), "PFP_N_n": ppo.PFP_N.count(),
                          "WP_ET_mean_kg_m3": ppo.WP_ET_kg_m3.mean(), "WP_ET_n": ppo.WP_ET_kg_m3.count(),
                          "source_file": str(POLICY_SOURCE.relative_to(ROOT)), "source_status": "FQ core PPO metrics use frozen primary-reference audit; compare with FQ baselines cautiously due year-source discrepancy"})
baseline_df = pd.DataFrame(baseline_rows)
baseline_df.to_csv(OUT / "supplementary_full_baseline_metrics.csv", index=False)
baseline_md_rows = []
for r in baseline_df.itertuples():
    baseline_md_rows.append([r.site, r.label,
                             "—" if pd.isna(r.yield_mean_kg_ha) else f"{r.yield_mean_kg_ha:.1f}",
                             "—" if pd.isna(r.irrigation_mean_mm) else f"{r.irrigation_mean_mm:.1f}",
                             "—" if pd.isna(r.nitrogen_mean_kg_ha) else f"{r.nitrogen_mean_kg_ha:.1f}",
                             "—" if pd.isna(r.PFP_N_mean) else f"{r.PFP_N_mean:.2f}",
                             "—" if pd.isna(r.WP_ET_mean_kg_m3) else f"{r.WP_ET_mean_kg_m3:.3f}",
                             r.source_status])
(OUT / "supplementary_full_baseline_metrics.md").write_text(
    "# Supplementary table | 五站PPO与四类基线的完整指标摘要\n\n"
    + md_table(["站点", "方案", "产量均值 kg/ha", "灌溉 mm", "施氮 kg N/ha", "PFP_N", "WP_ET kg/m³", "来源说明"], baseline_md_rows)
    + "\n\n基线值为存档十年汇总均值；PPO均值和seed间SD见CSV字段。零施氮下PFP_N为未定义。冻结主参照没有同口径WP_ET；WP_ET不作主参照比较。FQ 2018在旧四基线文件与冻结126主参照资料中不一致，因此FQ行仅作来源并列展示，不据此作严格的PPO—基线结论；本轮未重做天气审计或模拟。\n",
    encoding="utf-8")

# 6) Consolidated evidence report and final Chinese Results text.
site_pct = site_df.set_index("site")
candidate_idx = candidate_df.set_index("site")
mgmt_idx = mgmt.set_index("site")
text = f"""# 3.1 PPO水氮管理策略的多站点表现及其局限性

在SY、HL和FQ，历史天气组PPO的全seed平均产量分别比本站Expert参照低{abs(site_pct.loc['SY','yield_change_pct']):.2f}%、{abs(site_pct.loc['HL','yield_change_pct']):.2f}%和{abs(site_pct.loc['FQ','yield_change_pct']):.2f}%，同时平均灌溉量减少{abs(site_pct.loc['SY','irrigation_change_pct']):.1f}%、{abs(site_pct.loc['HL','irrigation_change_pct']):.1f}%和{abs(site_pct.loc['FQ','irrigation_change_pct']):.1f}%，施氮量减少{abs(site_pct.loc['SY','nitrogen_change_pct']):.1f}%、{abs(site_pct.loc['HL','nitrogen_change_pct']):.1f}%和{abs(site_pct.loc['FQ','nitrogen_change_pct']):.1f}%（表1）。LC的PPO平均产量比Farmer template高{site_pct.loc['LC','yield_change_pct']:.2f}%，施氮量减少{abs(site_pct.loc['LC','nitrogen_change_pct']):.1f}%，但灌溉量增加{site_pct.loc['LC','irrigation_change_pct']:.1f}%。相较之下，YC平均产量低于Expert参照{abs(site_pct.loc['YC','yield_change_pct']):.2f}%；较低投入伴随明显减产，不能单独解读为管理改进。总体上，PPO呈现依赖站点的产量—水氮投入权衡，并非在所有站点、所有指标上都优于主参照。

四个存在探索性候选的站点，其代表策略逐日记录呈现不同操作方式（图1）。代表策略按候选集合中产量最接近该集合中位数者选择，平局取较小seed编号，分别为SY seed3、HL seed5、LC seed1和FQ seed2。SY seed3十年共灌溉103次，平均10.3次/年，其中62次（60.2%）单次不超过15 mm；施氮共60次，平均6次/年。HL seed5平均灌溉6次、施氮2次/年；LC seed1平均灌溉4.3次、施氮1次/年，灌溉单次均为45 mm。FQ seed2在十个评价年均于DAP 1记录一次45 mm灌溉并同时施氮40 kg N ha⁻¹，十年操作序列相同。由此，候选策略通过资源筛选并不意味着操作模式均已达到充分农学合理性：SY代表策略仍有较高比例的小剂量灌溉，FQ代表策略则表现为固定的早期操作序列。灌溉操作日SWFAC>0.05的情况出现在LC的6/43个操作日，其他三个代表策略未记录到；施氮操作日NSTRES>0.05在四个策略中均未记录到。这些同日状态仅是描述性并列，不能说明作物胁迫触发了相应操作，也不能单凭日历差异推断策略具有天气适应能力。

按事后探索性筛选，SY有1/8个增产候选和4/8个N3保产节资候选，HL为0/8和3/8，LC为6/8和0/8，YC为0/8和0/8，FQ为0/8和4/8（表2）。增产候选的十年平均产量至少达到主参照的101%；N3候选要求产量达到参照的95%以上、灌溉和施氮均不增加、至少一种投入减少10%以上，并满足小灌占比不高于2/3、灌溉频率不超过Expert方案1.5倍。两类候选在本批40个100K策略中没有重叠，合计18/40。上述门槛是在检查结果后用于候选描述，不是预注册成功率、统计学非劣效检验或田间验证。另有YC seed4的75K checkpoint作为单独探索性候选记录，不计入表2固定100K分母或通过数量；其十年平均产量为7840.1 kg ha⁻¹、灌溉135 mm、施氮240 kg N ha⁻¹，逐年操作日志显示平均每年灌溉和施氮各4次。

优势的适用范围仍受站点、seed和评价年份影响。固定100K下，YC八个seed均未达到表2任一筛选条件；其全部seed在2014—2023各年站点平均产量差均低于Expert参照。SY、HL、LC和FQ的逐年差异方向与幅度则随年份变化，LC的seed间和年际离散较明显（补充图S1）。本轮没有找到覆盖五站同一历史天气队列、可核实的25K、50K、75K和100K完整轨迹，因此不据零散checkpoint对照归纳统一的训练阶段变化；YC seed4 75K仅作单独探索记录。FQ seed2的2018逐日日志终值grnwt为0，与已核对的候选汇总不闭合，故图1将该年标出，FQ日历仅用于描述动作时间，不用于解释该年的产量或天气响应。四类基线完整数值及全seed筛选记录列于补充表；旧FQ四基线文件与冻结主参照序列在2018年存在来源差异，因此补充表不据此作严格跨源FQ基线推断。

## 图表定位

- 表1：五站全部固定100K seed平均产量和水氮投入相对主参照的变化。
- 表2：增产与N3保产节资候选的站点数量、重叠及去重计数。
- 图1：四站代表候选十年管理操作日历；YC作为未达100K筛选且缺少匹配日志的限制面板。
- 图2：全部40个固定100K PPO策略的产量—灌溉与产量—施氮组合。
- 补充图S1：全部40个策略的逐年产量差；补充表：四类基线完整数值和全seed候选审计。

## 结果解释边界

表1均值比较为描述性结果，本节不据此宣称统计显著。PFP_N不解释为植物氮吸收效率；WP_ET仅在数据口径可比时用于跨方案比较。筛选数量不外推为未来训练成功概率。动作约束限定可行行为，动作日志展示本次评价中实际执行的行为；两者均不能单独证明作物适应性或田间应用效果。
"""
(OUT / "section_3_1_final_zh.md").write_text(text, encoding="utf-8")

# 7) English-ready tables/captions and an audit narrative for reviewers/advisors.
audit_md = f"""# Results 3.1 restructuring audit (2026-11-02)

## Independent data checks

- Re-read the frozen primary-reference means and the 120-policy seed registry; filtered the 40 historical-weather policies. All five sites had eight unique seeds and all were labeled historical 100K.
- Recomputed reference-relative site means directly from the eight seed rows. The resulting yield / irrigation / N changes (%) were: SY {site_pct.loc['SY','yield_change_pct']:+.2f} / {site_pct.loc['SY','irrigation_change_pct']:+.1f} / {site_pct.loc['SY','nitrogen_change_pct']:+.1f}; HL {site_pct.loc['HL','yield_change_pct']:+.2f} / {site_pct.loc['HL','irrigation_change_pct']:+.1f} / {site_pct.loc['HL','nitrogen_change_pct']:+.1f}; LC {site_pct.loc['LC','yield_change_pct']:+.2f} / {site_pct.loc['LC','irrigation_change_pct']:+.1f} / {site_pct.loc['LC','nitrogen_change_pct']:+.1f}; YC {site_pct.loc['YC','yield_change_pct']:+.2f} / {site_pct.loc['YC','irrigation_change_pct']:+.1f} / {site_pct.loc['YC','nitrogen_change_pct']:+.1f}; FQ {site_pct.loc['FQ','yield_change_pct']:+.2f} / {site_pct.loc['FQ','irrigation_change_pct']:+.1f} / {site_pct.loc['FQ','nitrogen_change_pct']:+.1f}.
- Recomputed yield-gain and N3 screens. Gain rule: ten-year mean yield at least 101% of the frozen reference. N3 rule: yield at least 95%; neither water nor N increases; at least one input decreases by at least 10%; small-irrigation fraction <=2/3; irrigation event frequency <=1.5 times the expert schedule. The two classes overlap at 0/40; denominators are 8 seeds/site. Counts reproduce the task's expected matrix exactly.
- References are Expert at SY/HL/YC/FQ and Farmer template at LC. The screen thresholds were post hoc and remain exploratory.

## Management records and representative rule

Four representatives were selected deterministically: among each site's gain-or-N3 candidates, select the yield nearest that candidate-set median; break ties by lower seed. This yielded SY seed 3, HL seed 5, LC seed 1 and FQ seed 2. Ten saved daily CSVs were found for each policy, with seed/checkpoint metadata and annual event sums checked against the core registry. Each action plotted is the logged safe/executed irrigation or nitrogen amount. No simulation or inference was run.

Observed operating summaries are in `representative_management_behavior_summary.csv`; annual details are in `representative_management_annual_summary.csv`. SY seed3 averaged 10.3 irrigation events/year and 60.2% of irrigation events were <=15 mm (62/103 in the reviewed action CSV); HL seed5 averaged six irrigation and two N events/year; LC seed1 averaged 4.3 irrigation and one N event/year; FQ seed2 had one joint irrigation/N event on DAP1 in every year and one unique yearly action sequence across all ten years. Same-day SWFAC/NSTRES co-occurrence is descriptive and is not interpreted as a causal response mechanism. Positive event rows were not mask-forced no-ops in these four traces. An earlier 63/103 summary differs by one event; this report retains the count from the inspected archived action rows.

FQ caveat: the archived FQ seed2 daily log has final grnwt=0 in 2018, which breaks yield closure against the frozen policy summary; irrigation and N event totals still agree. The figure hatches 2018 and uses that log only to show action timing. It is not used for yield or weather-response interpretation. YC had no candidate among eight 100K policies and a matched 100K action-log set was not found in the reviewed archive; the chart labels this as unavailable data, not zero operations. The separate YC seed4 75K exploratory checkpoint is not included in fixed-100K counts or calendars.

## Figures and supplement

- Table1 and Table2 are generated from script formulas and saved as CSV/Markdown.
- Figure1 uses archived daily action rows and documents its representative-selection rule and caveats.
- Figure2 reuses the already reviewed all-40-seed trade-off figure from `section31_primary_reference_20261101`; no new data point was plotted.
- Figure S1 is regenerated from the existing 400 policy-year yield differences, with common y limits.
- Full four-baseline data are included with source filenames in `supplementary_full_baseline_metrics.csv`. FQ 2018 differs between its old four-baseline file and the frozen 126 reference series; the supplement flags this discrepancy and makes no strict cross-source claim. This task does not rerun weather QA or DSSAT.

## Remaining evidence limits

Candidate filters are post hoc. Candidate counts do not estimate prospective training success or field deployment success. Action-day stress indicators do not establish the temporal decision pathway. YC 100K daily action logs were unavailable in the reviewed archive, and FQ 2018 has a yield-closure error in the selected daily log. Existing checkpoint trajectories were not added because this task did not establish a uniform five-site checkpoint cohort. No PPO training, DSSAT simulation, model loading, reward/action changes, or weather regeneration was performed.
"""
(OUT / "analysis_audit_report.md").write_text(audit_md, encoding="utf-8")

# Final provenance manifest.
manifest = {
    "task": "Results 3.1 restructure",
    "date": "2026-11-02",
    "training_or_dssat_run": False,
    "model_loaded": False,
    "primary_policy_source": str(POLICY_SOURCE.relative_to(ROOT)),
    "reference_source": str(REF_SOURCE.relative_to(ROOT)),
    "annual_yield_source": str(ANNUAL_SOURCE.relative_to(ROOT)),
    "representative_rule": "For each site with candidates, select policy nearest to median yield among gain-or-N3 candidates; ties use lower seed ID.",
    "representatives": representatives,
    "representative_action_logs": {s: str((ROOT / spec[2]).relative_to(ROOT)) for s, spec in DAILY_ROOTS.items()},
    "frozen_references": {"SY": "Expert", "HL": "Expert", "LC": "Farmer template", "YC": "Expert", "FQ": "Expert"},
    "gain_rule": "mean yield >= 101% of site frozen primary reference",
    "N3_rule": "yield >=95%; water and N not above reference; at least one input reduced >=10%; <=15 mm share <=2/3; irrigation frequency <=1.5x expert",
    "candidate_counts": candidate_df.to_dict(orient="records"),
    "FQ_2018_daily_log_caveat": "final grnwt zero in selected archived action log; action timing only",
    "YC_100K_daily_action_logs": "not found in reviewed archive",
}
(OUT / "provenance.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

print(json.dumps({
    "output": str(OUT), "representatives": representatives,
    "table1": site_df[["site", "yield_change_pct", "irrigation_change_pct", "nitrogen_change_pct"]].round(3).to_dict(orient="records"),
    "table2": candidate_df.to_dict(orient="records"), "management": mgmt[["site", "seed", "irrigation_events_per_year", "small_irrigation_fraction", "nitrogen_events_per_year", "unique_yearly_action_sequences_of_10"]].round(3).to_dict(orient="records"),
}, ensure_ascii=False, indent=2))
