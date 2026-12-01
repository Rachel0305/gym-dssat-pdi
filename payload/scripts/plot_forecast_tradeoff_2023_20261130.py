from pathlib import Path
import json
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
# The source column is already expressed in percent (not a 0-1 ratio).
df['产量变化_percent'] = df['产量变化_pct']

sites = ['FQ', 'HL', 'LC', 'SY', 'YC']
colors = {'PPO': '#2F6B9A', 'R3': '#E07A32', 'A2C': '#438C68', 'DQN': '#8055A5'}
markers = {'PPO': 'o', 'R3': 's', 'A2C': '^', 'DQN': 'D'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
                     'axes.spines.top': False, 'axes.titleweight': 'bold', 'font.size': 10})
fig, axes = plt.subplots(1, 5, figsize=(18.5, 7.1), sharex=True, sharey=True)
fig.subplots_adjust(left=.065, right=.985, top=.72, bottom=.27, wspace=.22)

for ax, site in zip(axes, sites):
    sub = df[df['站点'].eq(site)]
    ax.axhline(0, color='#777777', lw=.9, ls='--', zorder=0)
    ax.axvline(0, color='#777777', lw=.9, ls='--', zorder=0)
    # Preserve exact coordinates; when points coincide, label the shared point with all policies.
    grouped = []
    for _, row in sub.iterrows():
        found = next((g for g in grouped if abs(g['灌溉节省_mm']-row['灌溉节省_mm']) < 1e-9
                      and abs(g['产量变化_percent']-row['产量变化_percent']) < .03), None)
        if found is None:
            found = {'灌溉节省_mm': row['灌溉节省_mm'], '产量变化_percent': row['产量变化_percent'],
                     '氮节省_kg_ha': row['氮节省_kg_ha'], 'models': []}
            grouped.append(found)
        found['models'].append(row['模型'])
        found['氮节省_kg_ha'] = max(found['氮节省_kg_ha'], row['氮节省_kg_ha'])
    for point in grouped:
        models = point['models']
        model = models[0]
        x = point['灌溉节省_mm']
        y = point['产量变化_percent']
        nsave = point['氮节省_kg_ha']
        ax.scatter(x, y, s=95, marker=markers[model], color=colors[model],
                   edgecolor='#222222' if nsave > 0 else 'white', linewidth=1.7 if nsave > 0 else .8,
                   zorder=3)
        label = '/'.join(models) + (f'  N−{nsave:g}' if nsave > 0 else '')
        # Slightly different label positions by site prevent collisions without moving data.
        offset = {'FQ': (7, 6), 'HL': (7, 4), 'LC': (7, -12), 'SY': (7, 5), 'YC': (7, 6)}[site]
        ax.annotate(label, (x, y), xytext=offset, textcoords='offset points',
                    fontsize=8, color=colors[model], weight='bold')
    ax.set_title(site, fontsize=13, pad=10)
    ax.grid(axis='both', color='#dddddd', lw=.55, alpha=.75)
    ax.set_xlim(-78, 125)
    ax.set_ylim(-5, 15)
    ax.set_xticks([-60, -30, 0, 30, 60, 90, 120])
    ax.set_yticks([-5, 0, 5, 10, 15])
    ax.set_xlabel('灌溉节省量（mm）', fontsize=9)

axes[0].set_ylabel('辅助后相对原策略的产量变化（%）')
fig.suptitle('2023年天气预报辅助后的产量—水氮投入变化', fontsize=16, weight='bold', y=.96)
fig.text(.5, .875,
         '每个点代表一个冻结的站点–模型组合；横坐标=原策略灌溉量−辅助后灌溉量；纵坐标=辅助后相对原策略的产量变化。',
         ha='center', va='center', fontsize=10)
fig.text(.5, .835,
         '横线以上表示增产，竖线右侧表示节水。19/20组施氮不变；SY–R3减氮40 kg N/ha（黑边标记）。',
         ha='center', va='center', fontsize=9, color='#444444')
legend = [Line2D([0], [0], marker=markers[m], color='none', markerfacecolor=colors[m],
                 markeredgecolor='white', markersize=8, label=m) for m in ['PPO', 'R3', 'A2C', 'DQN']]
fig.legend(handles=legend, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, .12), title='Frozen policy')
fig.text(.5, .035,
         '配对比较：同一模型未加7/14天规则包 vs 加规则包；窗口内使用真实未来天气（完美预报回放），每站每模型1个seed/checkpoint；不是与Expert比较。',
         ha='center', fontsize=8, color='#555555')

files = {}
for ext in ['png', 'pdf', 'svg']:
    path = OUT / f'forecast_assistance_yield_water_n_tradeoff_2023.{ext}'
    fig.savefig(path, dpi=240 if ext == 'png' else None, bbox_inches='tight')
    files[ext] = {'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size}
plt.close(fig)

audit = {
    'status': 'PASS', 'source': SRC.relative_to(ROOT).as_posix(), 'rows': int(len(df)),
    'unique_site_model_pairs': int(df[['站点', '模型']].drop_duplicates().shape[0]),
    'yield_gain': int((df['产量变化_percent'] > 1e-10).sum()),
    'yield_unchanged': int((df['产量变化_percent'].abs() <= 1e-10).sum()),
    'yield_loss': int((df['产量变化_percent'] < -1e-10).sum()),
    'irrigation_saved': int((df['灌溉节省_mm'] > 0).sum()),
    'irrigation_unchanged': int((df['灌溉节省_mm'] == 0).sum()),
    'irrigation_increased': int((df['灌溉节省_mm'] < 0).sum()),
    'nitrogen_saved': int((df['氮节省_kg_ha'] > 0).sum()),
    'nitrogen_unchanged': int((df['氮节省_kg_ha'] == 0).sum()),
    'nitrogen_increased': int((df['氮节省_kg_ha'] < 0).sum()),
    'combined_no_yield_loss_and_nonincreasing_inputs': int(df['产量不降且水氮不增'].astype(bool).sum()),
    'figure_scope': 'forecast package vs no-forecast original; not vs Expert', 'files': files,
}
(OUT / 'forecast_assistance_yield_water_n_tradeoff_2023_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit, ensure_ascii=False))
