from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/original_7_14_all_sites_models_10years_20261130/daily_comparisons_2023'
SRC = OUT / '2023汇报指标表.csv'
df = pd.read_csv(SRC)
assert len(df) == 20 and not df.duplicated(['站点', '模型']).any()
df['灌溉节省量_mm'] = df['原灌溉_mm'] - df['辅助后灌溉_mm']
df['施氮节省量_kgN_ha'] = df['原氮_kg_ha'] - df['辅助后氮_kg_ha']
df['产量变化_pct'] = df['产量变化_pct']  # already in percent units
df['点位'] = df['站点'] + '–' + df['模型']

colors = {'PPO': '#2F6B9A', 'R3': '#E07A32', 'A2C': '#438C68', 'DQN': '#8055A5'}
site_symbols = {'FQ': 'circle', 'HL': 'square', 'LC': 'diamond', 'SY': 'cross', 'YC': 'x'}

# Interactive true-coordinate 3D scatter: rotate to inspect the cloud and hover for identity.
fig3 = px.scatter_3d(
    df, x='灌溉节省量_mm', y='施氮节省量_kgN_ha', z='产量变化_pct',
    color='模型', symbol='站点', symbol_map=site_symbols, color_discrete_map=colors,
    hover_name='点位',
    hover_data={'模型': True, '站点': True, '灌溉节省量_mm': ':.1f',
                '施氮节省量_kgN_ha': ':.1f', '产量变化_pct': ':.3f',
                '灌溉节省量_mm': ':.1f', '产量变化_pct': ':.3f'},
    title='2023年预报辅助：产量与水氮投入变化（可旋转）',
    labels={'灌溉节省量_mm': '灌溉节省量（mm）',
            '施氮节省量_kgN_ha': '施氮节省量（kg N/ha）',
            '产量变化_pct': '产量变化（%）'})
fig3.update_traces(marker=dict(size=7, opacity=.88, line=dict(width=.6, color='white')))
fig3.update_layout(
    scene=dict(xaxis=dict(range=[-75, 120], zeroline=True, zerolinecolor='#555'),
               yaxis=dict(range=[-5, 45], zeroline=True, zerolinecolor='#555'),
               zaxis=dict(range=[-5, 15], zeroline=True, zerolinecolor='#555'),
               camera=dict(eye=dict(x=1.7, y=1.8, z=1.25))),
    legend_title_text='模型颜色 / 站点形状',
    margin=dict(l=0, r=0, t=65, b=0),
    annotations=[dict(text='正值表示节省投入或增产；悬停查看站点、模型及精确数值。19/20组施氮未变，位于氮节省=0平面。',
                       x=.5, y=-.02, xref='paper', yref='paper', showarrow=False)])
html_path = OUT / 'forecast_assistance_yield_water_n_tradeoff_3d_2023_interactive.html'
fig3.write_html(html_path, include_plotlyjs=True, full_html=True)

# Orthogonal projections expose the cloud even when a static 3D view occludes points.
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
                     'font.size': 10})
fig, axes = plt.subplots(1, 3, figsize=(16, 5.7))
fig.subplots_adjust(left=.065, right=.985, top=.80, bottom=.23, wspace=.28)
projections = [
    ('灌溉节省量_mm', '施氮节省量_kgN_ha', '灌溉节省量（mm）', '施氮节省量（kg N/ha）', '水–氮投入变化'),
    ('灌溉节省量_mm', '产量变化_pct', '灌溉节省量（mm）', '产量变化（%）', '灌溉–产量变化'),
    ('施氮节省量_kgN_ha', '产量变化_pct', '施氮节省量（kg N/ha）', '产量变化（%）', '施氮–产量变化'),
]
site_markers = {'FQ': 'o', 'HL': 's', 'LC': 'D', 'SY': '^', 'YC': 'v'}
for ax, (xcol, ycol, xlabel, ylabel, title) in zip(axes, projections):
    ax.axhline(0, color='#777', ls='--', lw=.9, zorder=0)
    ax.axvline(0, color='#777', ls='--', lw=.9, zorder=0)
    for _, row in df.iterrows():
        ax.scatter(row[xcol], row[ycol], marker=site_markers[row['站点']],
                   color=colors[row['模型']], s=62, edgecolor='white', linewidth=.7, alpha=.9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, weight='bold')
    ax.grid(True, color='#ddd', lw=.6, alpha=.75)

fig.suptitle('2023年天气预报辅助后的三变量配对分布', fontsize=16, weight='bold', y=.96)
fig.text(.5, .88, '三个面板为同一批20个点的正交投影，坐标未抖动。颜色区分模型（蓝PPO、橙R3、绿A2C、紫DQN）；点形区分站点（圆FQ、方HL、菱LC、上三角SY、下三角YC）。', ha='center')
fig.text(.5, .12, '19/20组施氮投入不变，落在施氮节省=0线上；SY–R3单独减少40 kg N/ha。', ha='center', color='#444')
fig.text(.5, .055, '相对同一模型未加7/14天规则包；窗口内使用真实未来天气（完美预报回放），不是相对Expert比较。', ha='center', color='#555', fontsize=9)
files = {'html': {'path': html_path.relative_to(ROOT).as_posix(), 'bytes': html_path.stat().st_size}}
for ext in ['png', 'pdf', 'svg']:
    out = OUT / f'forecast_assistance_yield_water_n_tradeoff_projections_2023.{ext}'
    fig.savefig(out, dpi=240 if ext == 'png' else None, bbox_inches='tight')
    files[ext] = {'path': out.relative_to(ROOT).as_posix(), 'bytes': out.stat().st_size}
plt.close(fig)

audit = {'status': 'PASS', 'source': SRC.relative_to(ROOT).as_posix(), 'point_count': len(df),
         'true_coordinate_jitter': False, 'nitrogen_zero_plane_points': int((df['施氮节省量_kgN_ha'] == 0).sum()),
         'nitrogen_saving_points': int((df['施氮节省量_kgN_ha'] > 0).sum()),
         'note': 'Three orthogonal static projections plus a hoverable, rotatable interactive 3D scatter.',
         'files': files}
(OUT / 'forecast_assistance_yield_water_n_tradeoff_projections_2023_audit.json').write_text(
    json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit, ensure_ascii=False))
