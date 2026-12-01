"""Compose a paper figure from the selected-policy case year and annual panels.

Reads the existing CSVs and saves new PNG/PDF/SVG outputs in the source result
folder. Existing source plots and data are left untouched.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path("results/five_site_selected_policy_comparison")
DAILY_DIR = ROOT / "case_year_panels_seven_scenarios_2023_yc_sac_final"
ANNUAL_DIR = ROOT / "annual_site_panels_case_overlap_yc_sac_final"
OUT = ROOT / "paper_composite_case_annual_yc_sac_final"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none"})

daily = pd.read_csv(DAILY_DIR / "FQ_2023_daily.csv", parse_dates=["date"])
annual = pd.read_csv(ANNUAL_DIR / "annual_case_policy_metrics.csv")
climate = pd.read_csv(ROOT / "annual_site_panels_multiseed_expert_gray" / "all_sites_annual_climate.csv")
selection = pd.read_csv(ANNUAL_DIR / "case_checkpoint_selection.csv")
case_year = int(selection.loc[selection.site.eq("FQ"), "year"].iloc[0])

policy_labels = {
    "R3": "R3", "PPO": "PPO", "A2C": "A2C", "SAC": "SAC",
    "official_extension_expert": "Expert",
    "recorded_farmer_template": "Farmer", "dssat_auto_external_n": "DSSAT auto",
}
colors = {"R3": "#2BAD48", "PPO": "#CC2580", "A2C": "#D6A700",
          "SAC": "#507C9B", "Expert": "#80868E"}
markers = {"R3": "s", "PPO": "o", "A2C": "v", "SAC": "^", "Expert": "*"}

fig = plt.figure(figsize=(9.2, 9.0), constrained_layout=False)
outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.12], left=.10, right=.78,
                         top=.95, bottom=.12, hspace=.32)

# Panel A: daily management decisions; short rows preserve date readability.
gs_daily = outer[0].subgridspec(7, 1, hspace=.16)
daily_axes = [fig.add_subplot(gs_daily[i, 0], sharex=None if i == 0 else None)
              for i in range(7)]
# Share date limits and ticks explicitly; independent axes avoid shared-label surprises.
date_min, date_max = daily.date.min(), daily.date.max()
rain = daily.groupby("date").rainfall_mm.max()
legend_handles = None
for i, (policy, label) in enumerate(policy_labels.items()):
    ax = daily_axes[i]
    g = daily[daily.policy.eq(policy)].sort_values("date")
    bars = ax.bar(rain.index, rain.values, color="#bdd9e8", width=1.0, label="Rainfall")
    irrigation = g[g.irrigation_executed_mm.gt(0)]
    water = ax.vlines(irrigation.date, 0, irrigation.irrigation_executed_mm,
                      color="#d85843", lw=1.1, label="Irrigation")
    n_ax = ax.twinx()
    fert = g[g.nitrogen_executed_kg_ha.gt(0)]
    nitrogen = n_ax.vlines(fert.date, 0, fert.nitrogen_executed_kg_ha,
                           color="#557b32", lw=1.1, label="N applied")
    n_ax.set_ylim(0, max(1, daily.nitrogen_executed_kg_ha.max()) * 1.1)
    n_ax.tick_params(axis="y", labelsize=6, length=2)
    n_ax.set_ylabel("N (kg/ha)" if i == 6 else "", fontsize=6, labelpad=1)
    stress = ax.twinx()
    w, = stress.plot(g.date, g.water_stress_index_wspd, color="#18759c", lw=.8,
                     label="Water stress")
    n, = stress.plot(g.date, g.nitrogen_stress_index_nstd, color="#9662a4", ls="--",
                     lw=.8, label="N stress")
    stress.set_ylim(-.03, 1.03)
    stress.spines["right"].set_position(("outward", 43))
    stress.set_yticks([0, .5, 1] if i == 6 else [0, 1])
    stress.tick_params(axis="y", labelsize=5, length=2,
                       labelright=(i == 6), right=True)
    stress.set_ylabel("Stress" if i == 6 else "", fontsize=6, labelpad=1)
    ax.set_xlim(date_min, date_max)
    ax.set_ylim(0, max(1, rain.max()) * 1.05)
    if i == 6:
        ax.set_ylabel("Water (mm)", fontsize=6, labelpad=1)
    else:
        ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=5, length=2)
    ax.text(.003, .77, f"({chr(97+i)}) {label}", transform=ax.transAxes,
            fontsize=5, va="top", fontweight="bold")
    if i < 6:
        ax.tick_params(labelbottom=False)
    else:
        ax.tick_params(axis="x", labelsize=7, rotation=25)
        ax.set_xlabel("Date", fontsize=8)
    if i == 0:
        legend_handles = [bars, water, nitrogen, w, n]

fig.legend(legend_handles, ["Rainfall", "Irrigation", "N applied", "Water stress", "N stress"],
           loc="upper center", bbox_to_anchor=(.46, .995), ncol=5, frameon=False,
           columnspacing=1.0, handlelength=1.5, fontsize=6)

# Panel B: six compact annual subplots, with the case year shown consistently.
gs_year = outer[1].subgridspec(3, 2, hspace=.48, wspace=.38)
annual_axes = [fig.add_subplot(gs_year[i, j]) for i in range(3) for j in range(2)]
annual_labels = ["Grain yield (kg/ha)", "Irrigation (mm)", "N applied (kg/ha)",
                 "WP_ET (kg/m³)", "PFP_N (kg/kg)"]
annual_fields = ["yield_kg_ha", "irrigation_mm", "nitrogen_kg_ha", "WP_ET_kg_m3", "PFP_N"]
years = list(range(2014, 2024))
f = annual[annual.site.eq("FQ")]
for ix, (ax, field, ylabel) in enumerate(zip(annual_axes[:5], annual_fields, annual_labels)):
    for method, color in colors.items():
        rows = f[f.method.eq(method)].sort_values("year").set_index("year").reindex(years)
        ax.plot(years, rows[field], color=color, marker=markers[method], ms=3.2,
                lw=1.25, ls="--" if method == "Expert" else "-", label=method)
    if field == "PFP_N":
        zero_n = f[f.nitrogen_kg_ha.eq(0)].year.unique()
        for year in zero_n:
            ax.plot(year, -.06, transform=ax.get_xaxis_transform(), clip_on=False,
                    marker="x", color="#507C9B", ms=4, ls="none")
    ax.axvline(case_year, color="#AAB1B8", lw=.8, alpha=.7, zorder=0)
    if ix % 2 == 1:
        ax.yaxis.set_label_position("right")
        ax.yaxis.tick_right()
        ax.set_ylabel(ylabel, fontsize=6, labelpad=3)
    else:
        ax.set_ylabel(ylabel, fontsize=6, labelpad=3)
    ax.set_xticks([2014, 2016, 2018, 2020, 2022, 2023])
    ax.tick_params(labelsize=6, length=2)
    if ix < 4:
        ax.tick_params(axis="x", labelbottom=False)
    ax.grid(axis="y", alpha=.16, lw=.5)
    ax.text(.015, .98, f"({chr(98+ix)})", transform=ax.transAxes,
            va="top", fontsize=5, fontweight="bold")

ax = annual_axes[5]
c = climate[climate.site.eq("FQ")].sort_values("year")
ax.bar(c.year, c.annual_rainfall_mm, color="#70aeca", alpha=.85, width=.65)
ax.set_ylabel("Rainfall (mm)", color="#287a9b", fontsize=6, labelpad=3)
ax.yaxis.set_label_position("left")
ax.yaxis.tick_left()
temp_ax = ax.twinx()
temp_ax.plot(c.year, c.annual_mean_temperature_c, color="#df6547", marker="o", ms=3,
             lw=1.2)
temp_ax.set_ylabel("Mean temperature (°C)", color="#c4543d", fontsize=6, labelpad=3)
ax.axvline(case_year, color="#AAB1B8", lw=.8, alpha=.7, zorder=0)
ax.set_xticks([2014, 2016, 2018, 2020, 2022, 2023])
ax.tick_params(labelsize=6, length=2, labelbottom=False)
temp_ax.tick_params(labelsize=6, length=2)
ax.grid(axis="y", alpha=.16, lw=.5)
ax.text(.015, .965, "(g)", transform=ax.transAxes, va="top", fontsize=6, fontweight="bold")

handles, labels = annual_axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .075), ncol=5,
           frameon=False, columnspacing=1.2, handlelength=1.6)
fig.text(.10, .025,
         f"Gray guide: {case_year} case year. ×: PFP_N undefined when no N was applied.",
         fontsize=7)

for ext in ("png", "pdf", "svg"):
    path = OUT / f"FQ_case_year_and_annual_policies.{ext}"
    fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)

# A simple raster juxtaposition is included as a direct-source comparison.
with Image.open(DAILY_DIR / "FQ_2023_daily_measures.png") as top_img, \
     Image.open(ANNUAL_DIR / "FQ_annual_case_checkpoints.png") as bottom_img:
    top_img = top_img.convert("RGB")
    bottom_img = bottom_img.convert("RGB")
    width = max(top_img.width, bottom_img.width)
    top_img.thumbnail((width, width * 2))
    bottom_img.thumbnail((width, width * 2))
    canvas = Image.new("RGB", (width, top_img.height + bottom_img.height), "white")
    canvas.paste(top_img, ((width - top_img.width) // 2, 0))
    canvas.paste(bottom_img, ((width - bottom_img.width) // 2, top_img.height))
    canvas.save(OUT / "FQ_source_PNGs_stacked.png", dpi=(300, 300), optimize=True)
    canvas.close()

print(f"Saved paper composite outputs to {OUT}")
