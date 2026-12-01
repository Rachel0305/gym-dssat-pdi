"""Final read-only SY augmentation audit; standard library only."""
from pathlib import Path
import json,csv,hashlib,collections,statistics
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy_augmentation_closure_070_20261029';HASH={};cache={}
def path(p):
 p=Path(p)
 if not p.is_absolute():p=ROOT/p
 assert p.resolve().is_relative_to(ROOT)
 return p
def sha(p):
 p=path(p);key=str(p.relative_to(ROOT))
 if key not in HASH:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(65536),b''):h.update(b)
  HASH[key]=h.hexdigest()
 return HASH[key]
def read(p):p=path(p);sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def table(p):
 p=path(p);sha(p)
 with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(name,rr):
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def weather(p):
 key=str(p)
 if key in cache:return cache[key]
 p=path(p);sha(p);rr=[]
 for line in p.read_text().splitlines():
  v=line.split()
  if len(v)==5 and v[0].isdigit() and len(v[0])==7:rr.append((int(v[0])%1000,*map(float,v[1:])))
 assert len(rr) in (365,366)
 normalized=hashlib.sha256(json.dumps(rr).encode()).hexdigest()
 season=[r for r in rr if 111<=r[0]<=250];longest=current=0
 for r in season:
  current=current+1 if r[4]<1 else 0;longest=max(current,longest)
 result=dict(days=len(rr),normalized_weather_hash=normalized,season_rain=sum(r[4] for r in season),season_max_daily_rain=max(r[4] for r in season),season_longest_dry_days=longest,early_rain=sum(r[4] for r in rr if 111<=r[0]<=155),middle_rain=sum(r[4] for r in rr if 156<=r[0]<=200),late_rain=sum(r[4] for r in rr if 201<=r[0]<=250),hot_days=sum(r[2]>=30 for r in season))
 cache[key]=result;return result
def main():
 OUT.mkdir(exist_ok=False);coverage=[];combos=[];weather_rows=[];learning=[];endpoint=[];gaps=[]
 for seed in range(8):
  directory=f'results/sylc_external_weather_059/SY/seed{seed}';base=f'benchmark_results/059SYs{seed}_frozen_weather_augmented_100k'
  manifest=read(f'{directory}/weather_manifest.json');used=[r for r in manifest if not r['unused_initialization']]
  plan=list(table(f'results/sylc_external_weather_057/SY/sampling/seed{seed}.csv'));switch=list(table(f'{base}/logs/032_22_SYA_training_year_switch_log.csv'))
  assert len(used)==len(switch)
  for i,r in enumerate(used):
   assert r['sampling_episode']==i and int(plan[i]['year'])==r['year'] and int(plan[i]['weather_seed'])==r['weather_seed']
   assert int(switch[i]['year'])==r['year']
   assert sha(r['bank_WTH'])==r['source_sha256']==r['WTH_sha256']==sha(r['WTH'])
  counter=collections.Counter((r['year'],r['weather_seed']) for r in used)
  for (year,ws),n in sorted(counter.items()):combos.append(dict(seed=seed,year=year,weather_seed=ws,episodes=n))
  hashes={weather(r['bank_WTH'])['normalized_weather_hash'] for r in used}
  for r in used:weather(r['bank_WTH'])
  gate=read(f'{directory}/gate.json');complete=read(f'{directory}/completion_audit.json')
  assert complete['sampling_episodes']==len(used)
  coverage.append(dict(seed=seed,episodes=len(used),years=len({r['year'] for r in used}),weather_seed_ids=len({r['weather_seed'] for r in used}),year_weather_combinations=len(counter),independent_DOY_sequences=len(hashes),minimum_repeats=min(counter.values()),maximum_repeats=max(counter.values()),mean_repeats=statistics.mean(counter.values()),training_weather_states_matched=gate.get('training_weather_states_matched',''),plan_and_year_order_match=True,injected_hashes_match=True))
  validation=list(table(f'{base}/evaluation/059SYs{seed}_checkpoint_validation_summary.csv'))
  assert len(validation)==40
  for ck in (25000,50000,75000,100000):
   rr=[r for r in validation if int(float(r['checkpoint_step']))==ck];assert len(rr)==10
   learning.append(dict(seed=seed,checkpoint=ck,mean_yield=statistics.mean(float(r['final_grnwt']) for r in rr),mean_I=statistics.mean(float(r['total_irrigation']) for r in rr),mean_N=statistics.mean(float(r['total_n']) for r in rr),mean_reward=statistics.mean(float(r['reward_stress_aware_sum']) for r in rr),distinct_schedules=len({r['action_sequence'] for r in rr}),mean_water_stress_days=statistics.mean(float(r['swfac_stress_days_gt_0p05']) for r in rr)))
   if ck==100000:
    for r in rr:endpoint.append({k:r[k] for k in ('seed','year','checkpoint_step','final_grnwt','total_irrigation','total_n','reward_stress_aware_sum','irrigation_event_count','swfac_stress_days_gt_0p05','nstres_days_gt_0p05','action_sequence')})
 for p,values in cache.items():weather_rows.append(dict(bank_WTH=p,**values))
 screen=[r for r in table('results/ppt_results_update_064/all_80_frozen_reference_screen.csv') if r['site']=='SY'];write('original_SY_screen.csv',screen)
 write('actual_training_coverage.csv',coverage);write('year_weather_repetitions.csv',combos);write('bank_weather_features.csv',weather_rows);write('augmented_checkpoint_learning.csv',learning);write('augmented_final_years.csv',endpoint)
 means=[r for r in table('results/ppt_results_update_064/current_2V02_seed_means.csv') if r['site']=='SY'];write('existing_SY_cohort_metrics.csv',means)
 for p in [Path(__file__),ROOT/'prompt_02/070_sy_weather_augmentation_closure.md']:sha(p)
 report=['# SY天气增强机制审计与收口','', '## 核查结果','真实注入记录逐episode匹配冻结计划及训练年份切换；本轮重新核对实际使用bank和渲染WTH哈希。未用初始化已排除。','', '|seed|训练episodes|年×天气组合|独立DOY天气序列|组合重复范围|','|---|---:|---:|---:|---|']
 for r in coverage:report.append(f"|{r['seed']}|{r['episodes']}|{r['year_weather_combinations']}|{r['independent_DOY_sequences']}|{r['minimum_repeats']}–{r['maximum_repeats']}|")
 report+=['','DOY标准化哈希去除年份数字，但保留闰年和每日气象；90份年映射文件不等于90份独立气象过程。组合重复少于历史单年份重复是暴露稀释的描述，不是预算不足的因果证明。','', '## 真实天气多样性','以下为DOY111–250窗口，不冒充各年实际作物关键期：']
 for k in ('season_rain','early_rain','middle_rain','late_rain','season_longest_dry_days','hot_days'):
  vals=[r[k] for r in weather_rows];report.append(f'- {k}：{min(vals):.2f}–{max(vals):.2f}')
 report+=['','## 策略响应与学习','|seed|25k均产|100k均产|25k回报|100k回报|100k独立动作序列|原筛选原因|','|---|---:|---:|---:|---:|---:|---|']
 for s in range(8):
  a=next(r for r in learning if r['seed']==s and r['checkpoint']==25000);b=next(r for r in learning if r['seed']==s and r['checkpoint']==100000);sc=next(r for r in screen if r['regime']=='augmented' and int(r['seed'])==s)
  report.append(f"|{s}|{a['mean_yield']:.2f}|{b['mean_yield']:.2f}|{a['mean_reward']:.4f}|{b['mean_reward']:.4f}|{b['distinct_schedules']}|{sc['failure_reasons'] or '通过'}|")
 report+=['','## 可排除与不可排除','可以排除增强情景没有注入训练或实际采样完全漏掉天气seed；覆盖是否具有充分决策价值仍未验证。','五个增强seed被原筛选判为固定十年日程；这一现象直接来自增强组，不借用预报组的机制证据。天气变化没有稳定转为评估期管理适应性，但固定日程本身不证明策略忽略天气或一定非最优。','同样训练量分摊到更多年×天气组合，单组合重复减少，可能增加学习难度；未做等覆盖/等重复对照，不能确定这是主因。','天气库气象范围有差异，但未比较历史/增强状态分布和最优动作差异；不能宣称覆盖了所有关键决策，也不能据此判增强无价值。','检查点端点是历史评估结果，不是训练奖励曲线；不能从后期波动确定优化器、critic或探索的根因。','', '## 收口结论','在当前SY训练合同与固定预算下，增强确实进入训练并覆盖全部天气seed，但没有稳定提高筛选通过或消除固定日程。可支持的是“环境多样性未稳定转化为有益管理适应性”；暴露稀释与策略学习局限是并存候选机制，尚不可因果排序。','本任务至此结束，不自动新增训练或模拟。未完成的机制分离列为研究限制，不以找出唯一根因为收口前提。']
 (OUT/'report_zh.md').write_text('\n'.join(report),encoding='utf-8')
 (OUT/'provenance.json').write_text(json.dumps(HASH,indent=2),encoding='utf-8')
 (OUT/'verification.json').write_text(json.dumps(dict(seeds=8,actual_episodes=sum(r['episodes'] for r in coverage),bank_files=len(weather_rows),checkpoint_summaries=len(learning),year_endpoints=len(endpoint),training_runs=0,dssat_runs=0,all_assertions_passed=True),indent=2),encoding='utf-8')
 print(json.dumps(coverage));print(OUT)
if __name__=='__main__':main()
