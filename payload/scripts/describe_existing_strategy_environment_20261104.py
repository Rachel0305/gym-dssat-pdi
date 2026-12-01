"""Descriptive follow-up, using compact CSVs only. No model or simulation."""
import csv,json,statistics,math
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]/'results/strategy_value_existing_20261104'
def read(name):
    with (BASE/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (BASE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def corr(x,y):
    a=statistics.mean(x);b=statistics.mean(y);den=math.sqrt(sum((v-a)**2 for v in x)*sum((v-b)**2 for v in y))
    return sum((u-a)*(v-b) for u,v in zip(x,y))/den if den else ''
def main():
    pairs=read('yearly_paired.csv');weather=read('weather_observed_window.csv');events=read('management_schedules.csv');summary=read('candidate_value_summary.csv')
    weather={(r['candidate'],r['year']):r for r in weather}
    associations=[];mgmt=[];pareto=[]
    for candidate in sorted({r['candidate'] for r in pairs}):
        p=[r for r in pairs if r['candidate']==candidate and r['control']=='official_extension_expert']
        valid=[r for r in p if float(r['baseline_Y'])>0 and float(r['Y'])>0 and (candidate,r['year']) in weather]
        for metric in ['rain_mm','mean_temp_c','max_consecutive_rain_lt1mm_days']:
            x=[float(weather[candidate,r['year']][metric]) for r in valid];y=[float(r['delta_Y']) for r in valid]
            associations.append(dict(candidate=candidate,weather_metric=metric,n=len(x),pearson_r=corr(x,y),window='PPO existing log coverage; not common phenological window',excluded_zero_yield_years=','.join(r['year'] for r in p if float(r['baseline_Y'])<=0 or float(r['Y'])<=0)))
        es=[r for r in events if r['candidate']==candidate];schedules=[json.loads(r['schedule']) for r in es]
        def span(resource):
            vals=[x['day'] for schedule in schedules for x in schedule if (x[resource] or 0)>0 and x['day'] is not None]
            return f'{min(vals):g}–{max(vals):g}' if vals else ''
        mgmt.append(dict(candidate=candidate,mean_I_events=statistics.mean(int(r['I_events']) for r in es),mean_N_events=statistics.mean(int(r['N_events']) for r in es),I_day_range=span('I'),N_day_range=span('N'),unique_schedules=len(set(r['schedule'] for r in es)),I_doses=','.join(str(v) for v in sorted({x['I'] for s in schedules for x in s if (x['I'] or 0)>0})),N_doses=','.join(str(v) for v in sorted({x['N'] for s in schedules for x in s if (x['N'] or 0)>0}))))
    expert=[r for r in summary if r['control']=='official_extension_expert']
    for r in expert:
        site=r['candidate'].split('_')[0]
        dominators=[]
        for b in expert:
            if b['candidate']==r['candidate'] or b['candidate'].split('_')[0]!=site:continue
            y,i,n=map(float,(r['Y'],r['I'],r['N']));by,bi,bn=map(float,(b['Y'],b['I'],b['N']))
            if by>=y and bi<=i and bn<=n and (by>y or bi<i or bn<n):dominators.append(b['candidate'])
        pareto.append(dict(candidate=r['candidate'],dominated_by=';'.join(dominators),nondominated_among_existing_screened_candidates=not dominators,scope='descriptive means; contracts not yet unified'))
    write('environment_associations_exploratory.csv',associations);write('management_summary.csv',mgmt);write('candidate_pareto_descriptive.csv',pareto)
    report=['# 管理行为与环境描述补充','', '## 管理结构','', '|候选|平均灌溉次数|平均施氮次数|灌溉日范围|施氮日范围|不同序列数|','|---|---:|---:|---|---|---:|']
    for r in mgmt:report.append(f"|{r['candidate']}|{r['mean_I_events']:.1f}|{r['mean_N_events']:.1f}|{r['I_day_range']}|{r['N_day_range']}|{r['unique_schedules']}|")
    report+=['','日范围沿用源表DAS/DAP；二者起算不同，未经日历核验不能跨站比较。管理序列数不是天气响应能力的证明。','', '## 天气关联的适用范围','environment_associations_exploratory.csv记录站内逐年产量差与降雨、均温和最长少雨段的Pearson相关。每策略仅9–10年，没有显著性筛选，不用于因果结论。FQ零产年在主价值分析中保留，在环境关联中因异常单独标记并排除。','当前天气窗口为各策略逐日日志实际覆盖期，存在收获日期内生影响；这些相关仅用于定位下一步核查年份，不能作为论文中的环境规律结论。必须用同站同年的共同日历窗口、以及确认过的物候阶段重新计算后再解释。','', '## 策略选择建议（候选，不是最终排名）','- SY：基础seed6为节资主案例；基础seed0与增强seed5为保产/增产对照候选。','- HL：基础seed6为均值兼顾产量与资源的候选，seed7保留为更强节资路线；seed5保留完整记录。','- LC：基础seed1为减氮兼顾增产候选，seed3为高产候选，seed5为低氮路线；不能把三者指标拼接。','- FQ：增强seed4为产量候选、基础seed4为节水候选；2018问题处理前均为暂定。','- YC：仅标记为后续优化对象，不执行训练。','', '## 执行记录与尚未完成的门槛','已完成12候选、240行逐年配对、120条管理序列、120条天气窗口统计及源文件SHA256；零产年不计为同时增产节资成功。首次统计版本保留在attempt01目录，修正了零产年成功计数。','尚未完成：预报策略与当前历史/增强候选的统一合同和同天气审计；FQ修正版基线与模型对应；生育阶段字段匹配；共同天气窗口重算；逐日胁迫字段来源/方向统一。这些完成前不能宣布四站最终最优，也不能声称水热机制已闭环。','本轮仅CSV分析，无DSSAT、gym-DSSAT、训练、反事实模拟、DQN、Git推送。']
    (BASE/'management_environment_zh.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(dict(associations=len(associations),management=len(mgmt),pareto=len(pareto))))
if __name__=='__main__':main()
