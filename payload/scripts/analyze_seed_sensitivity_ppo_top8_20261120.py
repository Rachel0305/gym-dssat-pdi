from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1]
out = root / "results/seed_sensitivity_ppo_top8_20261120"
source = root / "results/literature_ppo_sac_five_scenario/sac_8seed_comparison_annual_20261119.csv"
d = pd.read_csv(source)
top_source = root / "results/five_site_selected_policy_comparison/annual_site_panels_multiseed_expert_gray/seed_year_inputs.csv"
top = pd.read_csv(top_source).query("method == 'PPO Top 8'").copy()
assert len(top) == 400 and top.groupby(["site", "year"]).size().eq(8).all()
top["score"] = .158*top.yield_kg_ha - 1.1*top.irrigation_mm - .79*top.nitrogen_kg_ha
d = pd.concat([d[d.method.ne("PPO")].assign(regime=""), top], ignore_index=True)
methods = ["R3", "PPO Top 8", "A2C", "SAC"]
sites = ["YC", "LC", "FQ", "SY", "HL"]
metrics = ["yield_kg_ha", "score", "irrigation_mm", "nitrogen_kg_ha", "WP_ET_kg_m3", "PFP_N"]
d = d[d.method.isin(methods + ["Expert"])].copy()
keys = ["site", "method", "regime", "seed"]
assert not d.duplicated(keys + ["year"]).any()
for key, part in d.groupby(keys):
    assert set(part.year) == set(range(2014, 2024)), key
d["zero_n_years"] = d.nitrogen_kg_ha.eq(0)
d["zero_water_n_years"] = d.zero_n_years & d.irrigation_mm.eq(0)
g = d.groupby(keys)
seed = g[metrics].mean().join(g[["zero_n_years", "zero_water_n_years"]].sum())
seed["PFP_N_valid_years"] = g.PFP_N.count()
seed = seed.reset_index()
expert = seed[seed.method.eq("Expert")].set_index("site")
seed = seed[seed.method.isin(methods)].copy()
for site in sites:
    for method in methods:
        selected = seed.loc[seed.site.eq(site) & seed.method.eq(method)]
        assert len(selected) == 8
for metric in ("yield_kg_ha", "score"):
    seed[f"{metric}_delta_expert"] = seed[metric] - seed.site.map(expert[metric])
seed.to_csv(out / "seed_metrics.csv", index=False)
summary = []
for (site, method), part in seed.groupby(["site", "method"]):
    for metric in metrics:
        values = part[metric].dropna()
        summary.append(dict(site=site, method=method, metric=metric, seeds=len(part),
                            valid_seeds=len(values), mean=values.mean(), sd=values.std(),
                            median=values.median(), q25=values.quantile(.25), q75=values.quantile(.75),
                            minimum=values.min(), maximum=values.max(),
                            expert=expert.loc[site, metric],
                            above_expert=int((values > expert.loc[site, metric]).sum())
                            if pd.notna(expert.loc[site, metric]) else np.nan))
pd.DataFrame(summary).to_csv(out / "site_seed_dispersion.csv", index=False)
expert.to_csv(out / "expert_reference.csv")
colors = ["#2BAD48", "#CC2580", "#D6A700", "#507C9B"]
for metric, ylabel in [("yield_kg_ha", "Grain yield (kg/ha)"), ("score", "Economic score")]:
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.8), sharey=True)
    for ax, site in zip(axes, sites):
        ax.axhline(expert.loc[site, metric], color="#555555", linestyle="--", lw=1)
        for x, (method, color) in enumerate(zip(methods, colors)):
            v = seed.loc[seed.site.eq(site) & seed.method.eq(method), metric]
            ax.scatter(x + np.linspace(-.16, .16, len(v)), v, color=color, s=24, alpha=.8)
            ax.errorbar(x+.25, v.mean(), yerr=v.std(ddof=1), fmt="o",
                        color=".15", ms=4, capsize=3, lw=1, zorder=4)
        ax.set_title(site)
        ax.set_xticks(range(4), ["R3\n(8)", "PPO\n(8)", "A2C\n(8)", "SAC\n(8)"])
        ax.set_xlim(-.42, 3.45)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel(ylabel)
    fig.legend(handles=[Line2D([], [], color="#555555", ls="--", label="Expert"),
                        Line2D([], [], color=".15", marker="o", ls="none", label="Mean ± 1 SD")],
               loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(out / f"seed_{metric}.png", dpi=180)
    fig.savefig(out / f"seed_{metric}.pdf")
    plt.close(fig)
print(seed.groupby("method")[["zero_water_n_years"]].sum().to_string())
print(seed.groupby("method").apply(lambda g: (g[["yield_kg_ha_delta_expert","score_delta_expert"]]>0).sum(), include_groups=False))


