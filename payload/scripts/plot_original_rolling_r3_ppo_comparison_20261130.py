"""Plot updated no-forecast vs 7/14-day forecast-assisted R3/PPO pairs."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/original_7_14_all_sites_models_10years_20261130"
SOURCE = BASE / "paired_results_r3_ppo.csv"
OUT = BASE / "r3_ppo_forecast_comparison_2014_2023"
SITES = ["HL", "FQ", "LC", "SY", "YC"]
METHODS = ["PPO", "R3"]
YEARS = list(range(2014, 2024))
METRICS = {
    "yield": ("original_yield_kg_ha", "assisted_yield_kg_ha", "Grain yield (kg ha$^{-1}$)"),
    "irrigation": ("original_irrigation", "assisted_irrigation", "Irrigation (mm)"),
    "nitrogen": ("original_nitrogen", "assisted_nitrogen", "Nitrogen applied (kg N ha$^{-1}$)"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(SOURCE)
    expected = {(s, m, y) for s in SITES for m in METHODS for y in YEARS}
    observed = set(zip(data.site, data.method, data.year.astype(int)))
    if len(data) != 100 or observed != expected or data.status.ne("PASS").any():
        raise ValueError(f"Expected 100 unique passing R3/PPO pairs; found {len(data)} rows, {len(observed)} keys")
    if data.duplicated(["site", "method", "year"]).any():
        raise ValueError("Duplicate site/model/year pair detected")

    data = data.sort_values(["site", "method", "year"])
    data.to_csv(OUT / "paired_results_r3_ppo.csv", index=False)
    summaries = []
    for (site, method), group in data.groupby(["site", "method"], sort=False):
        item = {"site": site, "method": method, "paired_years": len(group),
                "joint_pass_years": int(group.joint_pass.astype(bool).sum()),
                "mean_yield_delta_kg_ha": group.yield_delta.mean(),
                "mean_yield_change_pct": 100 * (group.assisted_yield_kg_ha.mean() / group.original_yield_kg_ha.mean() - 1),
                "mean_irrigation_delta_mm": group.water_delta.mean(),
                "mean_nitrogen_delta_kg_ha": group.nitrogen_delta.mean()}
        for metric, (original_col, assisted_col, _) in METRICS.items():
            item[f"mean_original_{metric}"] = group[original_col].mean()
            item[f"mean_forecast_{metric}"] = group[assisted_col].mean()
            item[f"mean_delta_{metric}"] = group[assisted_col].mean() - group[original_col].mean()
        summaries.append(item)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "site_model_paired_summary.csv", index=False, float_format="%.4f")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    colors = {"no_forecast": "#4C566A", "forecast": "#147D92"}
    outputs = []
    for metric, (original_col, assisted_col, ylabel) in METRICS.items():
        fig, axes = plt.subplots(len(SITES), len(METHODS), figsize=(11.2, 11.2), sharex=True)
        for row, site in enumerate(SITES):
            for col, method in enumerate(METHODS):
                ax = axes[row, col]
                g = data[(data.site == site) & (data.method == method)].sort_values("year")
                ax.plot(g.year, g[original_col], color=colors["no_forecast"], marker="o",
                        markersize=3.5, linewidth=1.35, label="Without forecast")
                ax.plot(g.year, g[assisted_col], color=colors["forecast"], marker="s",
                        markersize=3.3, linewidth=1.45, label="With 7/14-day forecast")
                mean_delta = (g[assisted_col] - g[original_col]).mean()
                sign = "+" if mean_delta >= 0 else ""
                ax.set_title(f"{site} | {method}   |   mean Δ {sign}{mean_delta:.1f}",
                             loc="left", fontweight="bold", fontsize=8.8)
                ax.set_ylabel(ylabel)
                ax.set_xticks(YEARS[::2])
                ax.grid(axis="y", color="#D9DEE5", linewidth=.65, alpha=.8)
                ax.spines[["top", "right"]].set_visible(False)
                if row == len(SITES) - 1:
                    ax.set_xlabel("Year")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(.5, .972), fontsize=9)
        fig.suptitle(f"{ylabel}: original vs 7/14-day forecast-assisted (2014–2023)",
                     x=.5, y=1.005, ha="center", fontsize=12, fontweight="bold")
        fig.subplots_adjust(left=.16, right=.99, bottom=.055, top=.925, hspace=.24, wspace=.18)
        for ext in ["png", "pdf", "svg"]:
            path = OUT / f"{metric}_without_vs_with_forecast_2014_2023.{ext}"
            fig.savefig(path, dpi=260, bbox_inches="tight")
            outputs.append(path.name)
        plt.close(fig)

    audit = {
        "status": "PASS", "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "pairs": len(data), "sites": SITES, "models": METHODS, "years": YEARS,
        "metrics": list(METRICS), "plot_files": outputs,
        "forecast_method": "rolling perfect-weather replay: 7-day daily decision plus 14-day replanning",
        "notes": ["Paired original-policy and forecast-assisted runs use the same site, model checkpoint, year, and weather.",
                  "Annual yield is taken from DSSAT Summary.OUT HWAM; irrigation and nitrogen are action totals.",
                  "One frozen representative seed/checkpoint per site and model; no seed-level uncertainty is shown."],
    }
    (OUT / "figure_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    page = ['<!doctype html><meta charset="utf-8"><title>R3/PPO forecast paired replay</title>',
            '<style>body{font:16px Arial;max-width:1250px;margin:24px auto;padding:0 20px;color:#20252b}img{width:100%;margin:8px 0 24px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccd;padding:6px 8px}</style>',
            '<h1>R3/PPO: Without vs With 7/14-day Forecast</h1>',
            '<p>Five sites × two models × ten years; 100 paired cases. Each pair uses the same checkpoint and actual weather in both arms. Forecast-assisted replay uses a daily 7-day decision and 14-day replanning.</p>',
            '<p>Annual yield is reported from DSSAT Summary.OUT HWAM. Each panel annotates the mean paired change over 2014–2023. This is one representative seed/checkpoint per site and model.</p>',
            '<h2>Annual paired summaries</h2>', summary.round(2).to_html(index=False, escape=True)]
    for metric in METRICS:
        page.append(f'<h2>{metric.title()}</h2><img src="{metric}_without_vs_with_forecast_2014_2023.png" alt="{metric} without vs with forecast">')
    (OUT / "index.html").write_text("\n".join(page), encoding="utf-8")
    print(json.dumps({"status": "PASS", "pairs": len(data), "output": str(OUT), "plots": len(outputs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
