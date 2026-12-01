"""Plot paired forecast effects for PPO, R3, A2C, and DQN (3x4 heatmap)."""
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
PPO_R3_SOURCE = RUN / "paired_results_r3_ppo.csv"
A2C_SOURCE = RUN / "paired_results_a2c.csv"
DQN_SOURCE = RUN / "paired_results_dqn.csv"
OUT = RUN / "heatmap_3x4_ppo_r3_a2c_dqn_2014_2023"
SITES = ["FQ", "HL", "LC", "SY", "YC"]
MODELS = ["PPO", "R3", "A2C", "DQN"]
YEARS = list(range(2014, 2024))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for source in [PPO_R3_SOURCE, A2C_SOURCE, DQN_SOURCE]:
        if not source.exists():
            raise FileNotFoundError(f"Missing paired results: {source}")
    OUT.mkdir(parents=True, exist_ok=True)
    ppo_r3 = pd.read_csv(PPO_R3_SOURCE)
    a2c = pd.read_csv(A2C_SOURCE)
    dqn = pd.read_csv(DQN_SOURCE)
    if set(ppo_r3.method) != {"PPO", "R3"} or set(a2c.method) != {"A2C"} or set(dqn.method) != {"DQN"}:
        raise ValueError("Input CSVs do not match expected model scopes")
    df = pd.concat([ppo_r3, a2c, dqn], ignore_index=True)
    expected = {(site, model, year) for site in SITES for model in MODELS for year in YEARS}
    actual = set(zip(df.site, df.method, df.year.astype(int)))
    if len(df) != 200 or actual != expected or df.status.ne("PASS").any():
        raise ValueError(f"Expected 200 unique passing pairs, got {len(df)} rows and {len(actual)} keys")
    if df.duplicated(["site", "method", "year"]).any():
        raise ValueError("Duplicate site/model/year pair detected")
    df["yield_benefit_pct"] = df["yield_change_pct"]
    df["irrigation_saved_mm"] = -df["water_delta"]
    df["nitrogen_saved_kg_ha"] = -df["nitrogen_delta"]
    df.to_csv(OUT / "paired_results_ppo_r3_a2c_dqn.csv", index=False)

    specs = [
        ("yield_benefit_pct", "Yield change (%)", "+.1f"),
        ("irrigation_saved_mm", "Irrigation saved (mm)", "+.0f"),
        ("nitrogen_saved_kg_ha", "Nitrogen saved (kg N/ha)", "+.0f"),
    ]
    limits = {}
    for field, _, _ in specs:
        abs_values = np.abs(df[field].to_numpy(float))
        limits[field] = max(float(np.percentile(abs_values, 95)), 1.0) if field != "nitrogen_saved_kg_ha" else max(float(abs_values.max()), 1.0)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Microsoft YaHei"],
        "font.size": 9,
        "axes.linewidth": .6,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    cmap = plt.get_cmap("RdYlGn").copy()
    fig, axes = plt.subplots(3, 4, figsize=(22.5, 8.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.055, right=.89, top=.85, bottom=.205, wspace=.10, hspace=.14)

    for r, (field, row_title, fmt) in enumerate(specs):
        limit = limits[field]
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        for c, model in enumerate(MODELS):
            ax = axes[r, c]
            subset = df[df.method.eq(model)]
            matrix = np.full((len(SITES), len(YEARS)), np.nan, dtype=float)
            for rec in subset.itertuples(index=False):
                matrix[SITES.index(rec.site), YEARS.index(int(rec.year))] = float(getattr(rec, field))
            ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm,
                      aspect="auto", interpolation="nearest")
            if r == 0:
                ax.set_title(model, fontsize=15, weight="bold", pad=9)
            ax.set_yticks(range(len(SITES)))
            ax.set_yticklabels(SITES, fontsize=9.5)
            ax.set_xticks(range(len(YEARS)))
            if r == 2:
                ax.set_xticklabels([str(y) for y in YEARS], rotation=45, ha="right", fontsize=7.8)
                ax.set_xlabel("Year", labelpad=3)
            else:
                ax.set_xticklabels([])
            ax.tick_params(length=0, pad=3)
            ax.set_xticks(np.arange(-.5, len(YEARS), 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(SITES), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.35)
            ax.tick_params(which="minor", bottom=False, left=False)
            ax.set_ylabel("Site", fontsize=9.5, labelpad=5)
            for si in range(len(SITES)):
                for yi in range(len(YEARS)):
                    value = matrix[si, yi]
                    rgba = cmap(norm(np.clip(value, -limit, limit)))
                    luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                    shown = 0.0 if abs(value) < .05 else value
                    ax.text(yi, si, format(shown, fmt), ha="center", va="center",
                            fontsize=6.7, color="#17212b" if luminance > .58 else "white")
            for spine in ax.spines.values():
                spine.set_visible(False)
        cax = fig.add_axes([.915, .672 - r * .218, .014, .16])
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        colorbar = fig.colorbar(sm, cax=cax)
        colorbar.ax.tick_params(labelsize=8.5, length=3)
        colorbar.set_label(row_title, fontsize=9, labelpad=5)

    fig.suptitle("Forecast assistance: paired changes across sites and years",
                 y=.97, fontsize=16, weight="bold")
    fig.text(.5, .925,
             "Original policy vs rolling perfect-weather 7/14-day assistance | 200 paired site–model–year results",
             ha="center", fontsize=9)
    fig.text(.5, .065,
             "Green = yield gain or resource saving; red = yield loss or increased input. "
             "Color scales are shared across models within each metric row.",
             ha="center", fontsize=8.3, color="#444444")
    fig.text(.5, .028,
             "Yield change is relative to the same checkpoint without forecast assistance; positive irrigation/nitrogen values indicate savings.",
             ha="center", fontsize=7.8, color="#555555")

    stem = "forecast_assistance_ppo_r3_a2c_dqn_all_sites_years_heatmap_3x4"
    outputs = {}
    for ext in ["png", "pdf", "svg"]:
        path = OUT / f"{stem}.{ext}"
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight")
        outputs[ext] = {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size}
    plt.close(fig)

    audit = {
        "status": "PASS", "pairs": len(df),
        "sources": {"PPO_R3": {"path": str(PPO_R3_SOURCE.relative_to(ROOT).as_posix()), "sha256": sha256(PPO_R3_SOURCE)},
                    "A2C": {"path": str(A2C_SOURCE.relative_to(ROOT).as_posix()), "sha256": sha256(A2C_SOURCE)},
                    "DQN": {"path": str(DQN_SOURCE.relative_to(ROOT).as_posix()), "sha256": sha256(DQN_SOURCE)}},
        "models": MODELS, "sites": SITES, "years": YEARS,
        "metric_rows": [x[1] for x in specs],
        "dqn_reuse": "14 existing complete.json pairs reused; 36 missing pairs newly replayed",
        "color_scales": limits, "files": outputs,
    }
    (OUT / "heatmap_3x4_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "pairs": len(df), "output": str(OUT), "files": outputs}))


if __name__ == "__main__":
    main()
