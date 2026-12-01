"""Updated 3x2 paired-change heatmap for the completed R3/PPO replay."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/original_7_14_all_sites_models_10years_20261130"
SRC = RUN / "paired_results_r3_ppo.csv"
OUT = RUN / "heatmap_3x2_r3_ppo_2014_2023"
SITES = ["FQ", "HL", "LC", "SY", "YC"]
MODELS = ["PPO", "R3"]
YEARS = list(range(2014, 2024))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC)
    expected = {(site, model, year) for site in SITES for model in MODELS for year in YEARS}
    actual = set(zip(df.site, df.method, df.year.astype(int)))
    if len(df) != 100 or actual != expected or df.status.ne("PASS").any():
        raise ValueError(f"Expected 100 unique passing R3/PPO pairs, got {len(df)} rows and {len(actual)} keys")
    if df.duplicated(["site", "method", "year"]).any():
        raise ValueError("Duplicate site/model/year pair detected")

    # A positive value is desirable for all three rows.
    df["yield_benefit_pct"] = df["yield_change_pct"]
    df["irrigation_saved_mm"] = -df["water_delta"]
    df["nitrogen_saved_kg_ha"] = -df["nitrogen_delta"]
    specs = [
        ("yield_benefit_pct", "Yield change (%)", "+.1f"),
        ("irrigation_saved_mm", "Irrigation saved (mm)", "+.0f"),
        ("nitrogen_saved_kg_ha", "Nitrogen saved (kg N/ha)", "+.0f"),
    ]
    limits = {}
    for field, _, _ in specs:
        limit = float(np.percentile(np.abs(df[field].to_numpy(float)), 95))
        limits[field] = max(limit, 1.0)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Microsoft YaHei"],
        "font.size": 9,
        "axes.linewidth": .6,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    cmap = plt.get_cmap("RdYlGn").copy()
    fig, axes = plt.subplots(3, 2, figsize=(14.2, 8.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.85, top=.85, bottom=.205, wspace=.10, hspace=.14)

    for r, (field, row_title, fmt) in enumerate(specs):
        limit = limits[field]
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        for c, model in enumerate(MODELS):
            ax = axes[r, c]
            subset = df[df.method.eq(model)]
            matrix = np.full((len(SITES), len(YEARS)), np.nan, dtype=float)
            for rec in subset.itertuples(index=False):
                matrix[SITES.index(rec.site), YEARS.index(int(rec.year))] = float(getattr(rec, field))
            image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm,
                              aspect="auto", interpolation="nearest")
            if r == 0:
                ax.set_title(model, fontsize=15, weight="bold", pad=9)
            ax.set_yticks(range(len(SITES)))
            ax.set_yticklabels(SITES, fontsize=10)
            ax.set_xticks(range(len(YEARS)))
            if r == 2:
                ax.set_xticklabels([str(y) for y in YEARS], rotation=45, ha="right", fontsize=8)
                ax.set_xlabel("Year", labelpad=4)
            else:
                ax.set_xticklabels([])
            ax.tick_params(length=0, pad=4)
            ax.set_xticks(np.arange(-.5, len(YEARS), 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(SITES), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.5)
            ax.tick_params(which="minor", bottom=False, left=False)
            ax.set_ylabel("Site", fontsize=10, labelpad=7)
            for si in range(len(SITES)):
                for yi in range(len(YEARS)):
                    value = matrix[si, yi]
                    rgba = cmap(norm(np.clip(value, -limit, limit)))
                    luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                    shown = 0.0 if abs(value) < .05 else value
                    ax.text(yi, si, format(shown, fmt), ha="center", va="center",
                            fontsize=7.5, color="#17212b" if luminance > .58 else "white")
            for spine in ax.spines.values():
                spine.set_visible(False)
        cax = fig.add_axes([.875, .672 - r * .218, .014, .16])
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        colorbar = fig.colorbar(sm, cax=cax)
        colorbar.ax.tick_params(labelsize=9, length=3)
        colorbar.set_label(row_title, fontsize=9, labelpad=5)

    fig.suptitle("Forecast assistance: paired changes across sites and years",
                 y=.97, fontsize=16, weight="bold")
    fig.text(.5, .925,
             "Original policy vs rolling perfect-weather 7/14-day assistance | 100 paired site–model–year results",
             ha="center", fontsize=9.5)
    fig.text(.5, .065,
             "Green = yield gain or resource saving; red = yield loss or increased input. "
             "Color scales are shared between PPO and R3 within each metric row.",
             ha="center", fontsize=8.5, color="#444444")
    fig.text(.5, .028,
             "Yield change is relative to the same checkpoint without forecast assistance; positive irrigation/nitrogen values indicate savings.",
             ha="center", fontsize=8, color="#555555")

    outputs = {}
    stem = "forecast_assistance_r3_ppo_all_sites_years_heatmap_3x2"
    for ext in ["png", "pdf", "svg"]:
        path = OUT / f"{stem}.{ext}"
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight")
        outputs[ext] = {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size}
    plt.close(fig)

    audit = {
        "status": "PASS",
        "source": SRC.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "pairs": len(df),
        "grid": {"rows": ["yield change (%)", "irrigation saved (mm)", "nitrogen saved (kg N/ha)"],
                 "columns": MODELS, "x_axis": YEARS, "y_axis": SITES},
        "color_direction": "green=desirable positive paired change; red=undesirable negative paired change",
        "scales": {field: [-limits[field], limits[field]] for field, _, _ in specs},
        "colorscale": "RdYlGn, shared between PPO and R3 within each row; symmetric about zero, 95th percentile absolute range",
        "yield_source": "DSSAT Summary.OUT HWAM from completed paired replay",
        "files": outputs,
    }
    (OUT / "heatmap_3x2_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "pairs": len(df), "output": str(OUT), "files": outputs}, ensure_ascii=False))


if __name__ == "__main__":
    main()
