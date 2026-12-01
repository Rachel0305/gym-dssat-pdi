from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/original_7_14_all_sites_10years_20261130/daily_comparisons_2023'
# Keep the established run directory if the actual source is there.
if not OUT.exists():
    OUT = ROOT / 'results/original_7_14_all_sites_models_10years_20261130/daily_comparisons_2023'
SRC = OUT / '2023汇报指标表.csv'
df = pd.read_csv(SRC)
assert len(df) == 20 and not df.duplicated(['站点', '模型']).any()

sites = ['FQ', 'HL', 'LC', 'SY', 'YC']
models = ['PPO', 'R3', 'A2C', 'DQN']
site_names = {'FQ': 'FQ', 'HL': 'HL', 'LC': 'LC', 'SY': 'SY', 'YC': 'YC'}
model_names = {'PPO': 'PPO', 'R3': 'R3', 'A2C': 'A2C', 'DQN': 'DQN'}

df['灌溉节省_mm'] = df['原灌溉_mm'] - df['辅助后灌溉_mm']
df['氮节省_kg_ha'] = df['原氮_kg_ha'] - df['辅助后氮_kg_ha']
metrics = [
    # One shared directional scale: green = desirable, red = undesirable.
    # Values are normalized within each metric for color only; annotations retain physical units.
    ('产量变化_pct', 'Yield change (%)', '{:+.1f}%'),
    ('灌溉节省_mm', 'Irrigation saved (mm)', '{:+.0f} mm'),
    ('氮节省_kg_ha', 'Nitrogen saved (kg N/ha)', '{:+.0f} kg'),
]
COLOR_SCALE = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'font.size': 10,
    'axes.linewidth': .8,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
})

fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.4), constrained_layout=False)
fig.subplots_adjust(left=.09, right=.91, top=.79, bottom=.19, wspace=.42)
for ax, (field, title, fmt) in zip(axes, metrics):
    mat = (df.pivot(index='站点', columns='模型', values=field)
           .reindex(index=sites, columns=models))
    values = mat.values.astype(float)
    if field == '产量变化_pct':
        color_values = np.clip(values / 4.0, -1, 1)
    elif field == '灌溉节省_mm':
        color_values = np.clip(values / 60.0, -1, 1)
    else:
        color_values = np.clip(values / 40.0, -1, 1)
    im = ax.imshow(color_values, cmap='RdYlGn', norm=COLOR_SCALE, aspect='auto')
    ax.set_xticks(range(len(models)), [model_names[m] for m in models])
    ax.set_yticks(range(len(sites)), [site_names[s] for s in sites])
    ax.tick_params(length=0, pad=7)
    ax.set_title(title, fontsize=12, weight='bold', pad=12)
    ax.set_xticks(np.arange(-.5, len(models), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(sites), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2.0)
    ax.tick_params(which='minor', bottom=False, left=False)
    for i, site in enumerate(sites):
        for j, model in enumerate(models):
            row = df[(df['站点'] == site) & (df['模型'] == model)].iloc[0]
            value = float(row[field])
            shown_value = 0.0 if abs(value) < 0.05 else value
            text = fmt.format(shown_value)
            # Use a deterministic luminance threshold for readable labels.
            cval = float(color_values[i, j])
            rgba = plt.get_cmap('RdYlGn')(COLOR_SCALE(cval))
            luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
            ax.text(j, i, text, ha='center', va='center', fontsize=9,
                    color='#17212b' if luminance > .58 else 'white', weight='bold')
            # Green outline marks the joint gate: no yield loss, no extra water, no extra N.
            if bool(row['产量不降且水氮不增']):
                ax.add_patch(Rectangle((j-.47, i-.47), .94, .94, fill=False,
                                       edgecolor='#006b4f', linewidth=2.0))
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.048, pad=.035, ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(['Worse', 'No change', 'Better'])
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_linewidth(.5)

fig.suptitle('Forecast-assisted management in 2023: yield and water–nitrogen inputs', y=.96,
             fontsize=16, weight='bold')
fig.text(.5, .885,
         'Each cell is one site × model pair (n = 20). Shared directional colors: greener = more yield gain or resource saving; redder = worse. Colors are normalized within each metric; labels retain original units. Green borders mark pairs meeting all three criteria.',
         ha='center', fontsize=10)
fig.text(.5, .115,
         'Compared with the same policy without the 7/14-day rule package; observed future weather for the target year was used in a perfect-forecast replay. These are paired changes, not comparisons with Expert.',
         ha='center', fontsize=9, color='#444444')
fig.text(.5, .075,
         'Color normalization ranges: yield change ±4%; irrigation saved ±60 mm; nitrogen saved 0–40 kg N/ha. Values beyond these ranges are clipped to the color-scale limits. Nitrogen savings were zero in 19/20 pairs; only SY–R3 saved 40 kg N/ha.',
         ha='center', fontsize=9, color='#444444')

base = OUT / 'forecast_assistance_yield_water_n_heatmaps_2023'
files = {}
for ext in ['png', 'pdf', 'svg']:
    path = base.with_suffix('.' + ext)
    fig.savefig(path, dpi=300 if ext == 'png' else None, bbox_inches='tight')
    files[ext] = {'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size}
plt.close(fig)

audit = {
    'status': 'PASS',
    'source': SRC.relative_to(ROOT).as_posix(),
    'n_site_model_pairs': int(len(df)),
    'heatmaps': ['yield_change_pct', 'irrigation_saved_mm', 'nitrogen_saved_kg_ha'],
    'shared_colormap': 'RdYlGn; green=more yield gain/resource saving, red=yield loss/resource increase',
    'color_normalization': {'yield_change_pct': [-4, 4], 'irrigation_saved_mm': [-60, 60], 'nitrogen_saved_kg_ha': [0, 40]},
    'joint_gate_pairs': int(df['产量不降且水氮不增'].sum()),
    'nitrogen_unchanged_pairs': int((df['氮节省_kg_ha'] == 0).sum()),
    'nitrogen_saving_pairs': int((df['氮节省_kg_ha'] > 0).sum()),
    'response_surface_fit': 'not_performed; 19/20 N-savings values are zero and only 20 paired outcomes exist',
    'scope': '7/14-day perfect-forecast replay vs same frozen policy without forecast package; not vs Expert',
    'files': files,
}
(OUT / 'forecast_assistance_yield_water_n_heatmaps_2023_audit.json').write_text(
    json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit, ensure_ascii=False))
