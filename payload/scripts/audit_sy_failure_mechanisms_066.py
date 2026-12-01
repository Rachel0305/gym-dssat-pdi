"""Streaming existing logs only; never imports training or simulator modules."""
from pathlib import Path
import csv,json,hashlib,math,collections,statistics
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/sy_failure_mechanisms_066_20261028'
sources={}
def source(p):
    p=Path(p)
    if not p.is_absolute():p=ROOT/p
    assert p.resolve().is_relative_to(ROOT)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    sources[str(p.relative_to(ROOT))]=h.hexdigest()
    return p
def load(p):return json.loads(source(p).read_text(encoding='utf-8-sig'))
def save(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    OUT.mkdir(exist_ok=False)
    bins=[];decomp=[];contracts=[];checks=[]
    for seed in (0,1,3,4,5,6,7):
        folder=ROOT/('results/sy_forecast_seed0_100k_091_20261022' if seed==0 else f'results/sy_forecast_seeds1_7_095_20261022/seed{seed}')
        rt=load(folder/'train_runtime.json');cfg=rt['reward'];chain=load(folder/'train_wrapper_chain.json')
        contracts.append(dict(seed=seed,ppo=rt['ppo'],reward=cfg,safety=rt['action_safety'],wrapper=chain))
        groups={}
        with source(folder/'training_steps.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                step=int(r['step']);k=min((step-1)//25000,3)
                g=groups.setdefault(k,dict(n=0,choice=0,forced=0,actions=collections.Counter(),choice_actions=collections.Counter(),years=collections.Counter(),I=0.,N=0.,reward=0.,events=0,small=0))
                g['n']+=1;legal=int(r['legal_count']);g['choice']+=legal>1;g['forced']+=legal==1
                a=int(r['action']);g['actions'][a]+=1
                if legal>1:g['choice_actions'][a]+=1
                g['years'][r['year']]+=1;i=float(r['I']);g['I']+=i;g['N']+=float(r['N']);g['reward']+=float(r['reward']);g['events']+=i>0;g['small']+=0<i<=15
        for k,g in groups.items():
            n=g['choice'];h=-sum((v/n)*math.log(v/n) for v in g['choice_actions'].values()) if n else 0
            bins.append(dict(seed=seed,segment=k+1,steps=g['n'],choice_states=n,forced_fraction=g['forced']/g['n'],choice_empirical_action_entropy=h,choice_noop_fraction=g['choice_actions'][0]/n if n else '',I=g['I'],N=g['N'],reward=g['reward'],irrigation_events=g['events'],small_fraction=g['small']/g['events'] if g['events'] else '',years=json.dumps(g['years'],sort_keys=True),choice_action_counts=json.dumps(g['choice_actions'],sort_keys=True)))
        for ck in (25000,50000,75000,100000):
            for year in range(2014,2024):
                r=load(folder/f'eval_{ck}_{year}_summary.json')
                s=cfg['reward_scale'];yieldpart=s*cfg['yield_coef']*r['yield_kg_ha'];water=-s*cfg['water_cost']*r['I'];nitrogen=-s*cfg['nitrogen_cost']*r['N'];res=r['reward_sum']-yieldpart-water-nitrogen
                decomp.append(dict(seed=seed,checkpoint=ck,year=year,yield_kg_ha=r['yield_kg_ha'],I=r['I'],N=r['N'],reward=r['reward_sum'],terminal_yield=yieldpart,water_cost=water,nitrogen_cost=nitrogen,stress_bonus_minus_guardrail_residual=res,normal=r['normal_termination']))
        checks.append(dict(seed=seed,optimization_files=[str(p.relative_to(folder)) for p in folder.glob('*optim*')],training_log_bytes=(folder/'train.log').stat().st_size))
    save('training_segments.csv',bins);save('evaluation_reward_components.csv',decomp)
    means=[]
    for seed in (0,1,3,4,5,6,7):
        for ck in (25000,50000,75000,100000):
            rr=[r for r in decomp if r['seed']==seed and r['checkpoint']==ck]
            means.append(dict(seed=seed,checkpoint=ck,**{k:statistics.mean(r[k] for r in rr) for k in ['yield_kg_ha','I','N','reward','terminal_yield','water_cost','nitrogen_cost','stress_bonus_minus_guardrail_residual']}))
    save('checkpoint_reward_means.csv',means)
    for p in ['src/run_free_timing_stress_aware_ppo_dqn_smoke_032_00.py','src/run_sya_lowIC_ppo_i240_swfac_guardrail_reward_040_28.py','src/run_sya_lowIC_ppo_late_irrigation_reserve_mask_040_36.py','scripts/run_sy_forecast_seed_extension_095.py','prompt_02/066_sy_failure_mechanism_audit.md',str(Path(__file__).relative_to(ROOT))]:source(p)
    (OUT/'contracts.json').write_text(json.dumps(contracts,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'optimizer_log_inventory.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    (OUT/'provenance.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
    assert len(decomp)==280 and len(bins)==28 and all(r['normal'] for r in decomp)
    assert all(c['ppo']['gamma']==1 and c['ppo']['gae_lambda']==1 for c in contracts)
    (OUT/'verification.json').write_text(json.dumps(dict(evaluation_rows=len(decomp),training_segments=len(bins),training_steps=sum(b['steps'] for b in bins),gamma=1,gae_lambda=1,training_runs=0,dssat_runs=0),indent=2),encoding='utf-8')
    report='''# SY预报PPO失败机制核查

## 已支持的结论

- 实际配置gamma=1、GAE lambda=1。不存在gamma<1造成的季末奖励指数衰减；仍可能存在长期信用分配困难，但本轮未证明。
- 奖励实现为季末0.158×产量，减1.1×灌溉量、1.58×氮量，加水氮胁迫缓解奖励，再减SWFAC过程惩罚，整体scale=0.001。剂量成本按量计费，没有独立的每次操作费用，也没有小灌占比直接处罚。因此相同总水量的直接水成本不因操作次数变化；总回报仍可因时机、胁迫和产量变化。
- 最小灌溉间隔为7天，观察到每7天操作不能直接解释为学到了最佳周期，可能贴着最早合法窗口行动。保留DAP90前195mm累计上限、后期45mm机会的规则。
- seed3后25k训练中，在legal_count>1的状态里noop比例98.91%，经验动作熵0.072；seed6为96.04%、0.248。对应forced比例20.56%、27.25%。支持自主行动趋于稀少，不支持仅由mask强迫不操作的解释。经验动作熵混合了不同状态，不等于策略分布熵，不足以证明网络熵塌缩。
- seed5在75k到100k评估中：产量收益项+0.00613，水成本项-0.09735，胁迫奖励减过程惩罚残差+0.01773，总回报-0.07349。最终回报降低不能解释为当前奖励总是鼓励更多水。后25k行为经验熵回升至1.710，也不同于seed3/6的稀疏行动模式。
- seed0的75k到100k回报提高，同时最终小灌操作门槛仍失败：存在优化目标与操作筛选不完全一致的明确结构性证据，但未证明事件成本训练一定能解决。

## 证据边界

训练log均为0字节，无优化CSV。原训练runner使用verbose=0，没有本任务可用的KL、clip fraction、策略熵、critic explained variance时间序列。因此不宣称学习率、裁剪或critic失效是根因。未加载模型，未启动训练或模拟。

reward_components中的残差=总回报-终点产量项-水成本项-氮成本项。它不是单独的胁迫缓解奖励；包含SWFAC惩罚。没有后状态原始胁迫的精确绑定，不把残差拆成伪精确分项。所有280个年度端点正常结束，避免以truncated为成功收获。

## 下一步仅做一个验证

优先针对seed0/5的碎片化操作，预先固定训练期诊断年份，做少量删除单次15mm灌溉、其余日程不变的反事实回放，测产量和胁迫的边际损失。若删减无明显生产损失且减少操作，再考虑单独增加操作事件成本；若小灌确实必要，应重新审视操作门槛的农艺依据，而不是为了通过筛选强加惩罚。本轮不执行回放、不新训。

seed3/6停滞与seed5/7退化保留为不同待查机制。若未来授权训练，应先在短冒烟中保存优化日志，而非无日志延长100k。
'''
    (OUT/'report_zh.md').write_text(report,encoding='utf-8')
    print(json.dumps(checks));print(OUT)
if __name__=='__main__':main()
