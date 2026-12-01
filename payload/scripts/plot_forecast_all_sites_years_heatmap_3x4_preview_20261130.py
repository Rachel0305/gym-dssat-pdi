from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/original_7_14_all_sites_models_10years_20261130'
SRC = RUN / 'paired_results.csv'
STATUS = RUN / 'queue_status.json'
OUT = RUN / 'heatmap_3x4_preview_20261130'
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SRC)
status = json.loads(STATUS.read_text(encoding='utf-8'))
assert set(['site', 'method', 'year', 'status', 'yield_change_pct', 'water_delta', 'nitrogen_delta']).issubset(df.columns)
assert not df.duplicated(['site', 'method', 'year']).any()
df = df[df['status'].eq('PASS')].copy()
SITES = ['FQ', 'HL', 'LC', 'SY', 'YC']
MODELS = ['PPO', 'R3', 'A2C', 'DQN']
YEARS = list(range(2014, 2024))
assert set(df['site']).issubset(SITES) and set(df['method']).issubset(MODELS)
assert set(df['year']).issubset(YEARS)

# Paired changes: positive is always desirable.
df['yield_benefit_pct'] = df['yield_change_pct']
df['irrigation_saved_mm'] = -df['water_delta']
df['nitrogen_saved_kg_ha'] = -df['nitrogen_delta']

# Keep one shared color scale across the four algorithms within each metric row.
# Robust 95th-percentile limits preserve contrast for most cases; values beyond
# limits saturate, while exact values remain printed in each available cell.
yield_limit = float(np.percentile(np.abs(df['yield_benefit_pct']), 95)) if len(df) else 1.0
yield_limit = max(yield_limit, 1.0)
water_limit = float(np.percentile(np.abs(df['irrigation_saved_mm']), 95)) if len(df) else 1.0
water_limit = max(water_limit, 1.0)
n_limit = float(np.abs(df['nitrogen_saved_kg_ha']).max()) if len(df) else 1.0
n_limit = max(n_limit, 1.0)

rows = [
    ('yield_benefit_pct', 'Yield change (%)', TwoSlopeNorm(vmin=-yield_limit, vcenter=0, vmax=yield_limit), '{:+.1f}'),
    ('irrigation_saved_mm', 'Irrigation saved (mm)', TwoSlopeNorm(vmin=-water_limit, vcenter=0, vmax=water_limit), '{:+.0f}'),
    ('nitrogen_saved_kg_ha', 'Nitrogen saved (kg N/ha)', TwoSlopeNorm(vmin=-n_limit, vcenter=0, vmax=n_limit), '{:+.0f}'),
]

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Microsoft YaHei'],
    'font.size': 8,
    'axes.linewidth': .6,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
})

fig, axes = plt.subplots(3, 4, figsize=(18, 10), sharex=True, sharey=True)
fig.subplots_adjust(left=.075, right=.91, top=.86, bottom=.12, wspace=.08, hspace=.27)
cmap = plt.get_cmap('RdYlGn').copy()
cmap.set_bad('#E3E6E8')
images = []

for r, (field, row_title, norm, fmt) in enumerate(rows):
    for c, model in enumerate(MODELS):
        ax = axes[r, c]
        subset = df[df['method'].eq(model)]
        matrix = np.full((len(SITES), len(YEARS)), np.nan, dtype=float)
        lookup = {}
        for _, rec in subset.iterrows():
            si = SITES.index(rec['site'])
            yi = YEARS.index(int(rec['year']))
            val = float(rec[field])
            matrix[si, yi] = val
            lookup[(si, yi)] = val
        im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm,
                       aspect='auto', interpolation='nearest')
        if r == 0:
            ax.set_title(model, fontsize=14, weight='bold', pad=9)
        ax.set_xticks(range(len(YEARS)))
        if r == 2:
            ax.set_xticklabels([str(y) for y in YEARS], rotation=45, ha='right', fontsize=7)
            ax.set_xlabel('Year', labelpad=3)
        else:
            ax.set_xticklabels([])
        ax.set_yticks(range(len(SITES)))
        ax.set_yticklabels(SITES, fontsize=9)
        ax.set_ylabel('')
        ax.tick_params(length=0, pad=3)
        ax.set_xticks(np.arange(-.5, len(YEARS), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(SITES), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1.4)
        ax.tick_params(which='minor', bottom=False, left=False)
        for (si, yi), val in lookup.items():
            color_value = float(np.clip(val, norm.vmin, norm.vmax))
            rgba = cmap(norm(color_value))
            luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
            shown = 0.0 if abs(val) < 0.05 else val
            ax.text(yi, si, fmt.format(shown), ha='center', va='center',
                    fontsize=5.8, color='#17212b' if luminance > .58 else 'white',
                    weight='medium')
        for spine in ax.spines.values():
            spine.set_visible(False)
        images.append((r, im))

# One colorbar per metric row, shared by all four model panels.
for r, (_, row_title, norm, _) in enumerate(rows):
    cax = fig.add_axes([.925, .665 - r * .275, .012, .18])
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=9, length=3)
    cb.set_label(row_title, fontsize=10, labelpad=6)

fig.suptitle('Forecast-assisted outcomes across sites and years', y=.965,
             fontsize=16, weight='bold')
fig.text(.5, .915,
         f'Paired change versus the same frozen policy without forecast assistance | {len(df)}/{int(status.get("total", 200))} site–model–year pairs complete',
         ha='center', fontsize=9)
fig.legend(handles=[Patch(facecolor='#E3E6E8', edgecolor='white', label='Not yet completed')],
           loc='lower center', bbox_to_anchor=(.5, .045), frameon=False, fontsize=8)
fig.text(.5, .02,
         'Green = more yield gain or resource saving; red = yield loss or increased input. Color scales are shared across models within each row; gray cells are pending.',
         ha='center', fontsize=8, color='#444444')

files = {}
for ext in ['png', 'pdf', 'svg']:
    p = OUT / f'forecast_assistance_all_sites_years_heatmap_3x4_preview.{ext}'
    fig.savefig(p, dpi=300 if ext == 'png' else None, bbox_inches='tight')
    files[ext] = {'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size}
plt.close(fig)

audit = {
    'status': 'PASS_PREVIEW',
    'source': SRC.relative_to(ROOT).as_posix(),
    'queue_status': status,
    'rows_loaded': int(len(df)),
    'expected_total': int(status.get('total', 200)),
    'grid': {'rows': ['yield change (%)', 'irrigation saved (mm)', 'nitrogen saved (kg N/ha)'],
             'columns': MODELS, 'x_axis': YEARS, 'y_axis': SITES},
    'color_direction': 'green=desirable positive paired change; red=undesirable negative paired change; gray=pending',
    'shared_scales_per_metric_row': {'yield_pct': [-yield_limit, yield_limit],
                                    'irrigation_saved_mm': [-water_limit, water_limit],
                                    'nitrogen_saved_kg_ha': [-n_limit, n_limit]},
    'files': files,
}
(OUT / 'heatmap_3x4_preview_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit, ensure_ascii=False))
