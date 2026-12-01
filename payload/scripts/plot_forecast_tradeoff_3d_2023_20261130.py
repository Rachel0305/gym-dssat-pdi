from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/original_7_14_all_sites_models_10years_20261130/daily_comparisons_2023'
SRC = OUT / '2023汇报指标表.csv'
df = pd.read_csv(SRC)
assert len(df) == 20 and not df.duplicated(['站点', '模型']).any()
df['灌溉节省_mm'] = df['原灌溉_mm'] - df['辅助后灌溉_mm']
df['氮节省_kg_ha'] = df['原氮_kg_ha'] - df['辅助后氮_kg_ha']
# The source field is already a percent, not a fraction.
df['产量变化_pct'] = df['产量变化_pct']

model_colors = {'PPO': '#2F6B9A', 'R3': '#D87932', 'A2C': '#438C68', 'DQN': '#8055A5'}
site_markers = {'FQ': 'o', 'HL': 's', 'LC': 'D', 'SY': '^', 'YC': 'v'}
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'font.size': 9, 'axes.linewidth': .7, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
})

fig = plt.figure(figsize=(15.2, 11.8), facecolor='white')
fig.subplots_adjust(left=.07, right=.98, top=.82, bottom=.14, hspace=.25, wspace=.14)
views = [(24, -58), (24, 32), (31, 145), (15, 220)]
axes = [fig.add_subplot(2, 2, i + 1, projection='3d') for i in range(4)]
xlim, ylim, zlim = (-75, 120), (-5, 45), (-5, 15)

for i, (ax, (elev, azim)) in enumerate(zip(axes, views), start=1):
    # Each site-model run is drawn at its exact value. Color identifies algorithm;
    # marker shape identifies site. No jitter is applied to the observations.
    for _, row in df.iterrows():
        site, method = row['站点'], row['模型']
        ax.scatter(row['灌溉节省_mm'], row['氮节省_kg_ha'], row['产量变化_pct'],
                   color=model_colors[method], marker=site_markers[site], s=58,
                   edgecolors='white', linewidths=.65, alpha=.93, depthshade=False)

    # Thin zero-reference axes clarify which side represents savings/gain.
    ax.plot([xlim[0], xlim[1]], [0, 0], [0, 0], color='#777777', lw=.75, ls='--', alpha=.8)
    ax.plot([0, 0], [ylim[0], ylim[1]], [0, 0], color='#777777', lw=.75, ls='--', alpha=.8)
    ax.plot([0, 0], [0, 0], [zlim[0], zlim[1]], color='#777777', lw=.75, ls='--', alpha=.8)

    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_zlim(*zlim)
    ax.set_xticks([-60, 0, 30, 60, 90, 120])
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_zticks([-5, 0, 5, 10, 15])
    ax.set_xlabel('灌溉节省量（mm）', labelpad=5)
    ax.set_ylabel('施氮节省量（kg N/ha）', labelpad=6)
    ax.set_zlabel('产量变化（%）', labelpad=5)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((2.55, 1.0, 1.55))
    ax.set_title(f'视角 {i}  |  elev={elev}°, azim={azim}°', pad=7, fontsize=10, weight='bold')
    ax.grid(True, alpha=.3, linewidth=.5)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.set_facecolor((1, 1, 1, 0))
        pane.set_edgecolor('#d0d0d0')

fig.suptitle('2023年天气预报辅助后的产量—水氮投入变化', y=.975, fontsize=16, weight='bold')
fig.text(.5, .935,
         '同一组20个站点–模型配对在四个观察角度下展示；坐标为原始差值，未抖动。正值表示节省投入或增产。',
         ha='center', fontsize=10)
legend = [Line2D([0], [0], marker='o', color='none', markerfacecolor=model_colors[m],
                 markeredgecolor='white', markersize=8, label=m) for m in ['PPO', 'R3', 'A2C', 'DQN']]
legend += [Line2D([0], [0], marker=site_markers[s], color='#555555', markerfacecolor='white',
                  markersize=7, label=s) for s in ['FQ', 'HL', 'LC', 'SY', 'YC']]
fig.legend(handles=legend, loc='lower center', ncol=9, frameon=False, bbox_to_anchor=(.5, .075),
           title='颜色表示模型；点形表示站点')
fig.text(.5, .035,
         '19/20组施氮量不变，位于氮节省=0平面；仅SY–R3减氮40 kg N/ha。FQ–DQN与SY–DQN恰好同坐标，点位真实重合。相对同一模型未加7/14天规则包；窗口内为真实未来天气（完美预报回放），不是相对Expert。',
         ha='center', fontsize=8.5, color='#444444')

files = {}
for ext in ['png', 'pdf', 'svg']:
    path = OUT / f'forecast_assistance_yield_water_n_tradeoff_3d_2023.{ext}'
    fig.savefig(path, dpi=280 if ext == 'png' else None, bbox_inches='tight')
    files[ext] = {'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size}
plt.close(fig)

audit = {
    'status': 'PASS', 'source': SRC.relative_to(ROOT).as_posix(), 'points': int(len(df)),
    'views': [{'elev': a, 'azim': b} for a, b in views],
    'coordinate_jitter': False,
    'nitrogen_zero_plane_points': int((df['氮节省_kg_ha'] == 0).sum()),
    'nitrogen_saving_points': int((df['氮节省_kg_ha'] > 0).sum()),
    'exact_coordinate_overlaps': ['FQ–DQN / SY–DQN'],
    'figure_scope': '7/14-day package vs same frozen policy without package; perfect-forecast replay; not vs Expert',
    'files': files,
}
(OUT / 'forecast_assistance_yield_water_n_tradeoff_3d_2023_audit.json').write_text(
    json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit, ensure_ascii=False))
