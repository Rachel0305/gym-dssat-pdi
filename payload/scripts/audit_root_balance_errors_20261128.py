from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'results/forecast_root_balance_error_audit_20261128';O.mkdir(exist_ok=True)
base=R/'five_site_masked_r3_forecast/runs_root_balance_20261128/DQN/HL/smoke'
errors=[];interventions=[];stats=[]
for arm in ['control','balance','no_forecast']:
 logs=json.loads((base/arm/'decisions.json').read_text())
 for i,x in enumerate(logs):
  candidates=x['candidates'];dose=x['applied']//4*15
  actual=next((c for c in candidates if c['dose']==dose),None)
  safe1=[c['dose'] for c in candidates if c['trace'][0]>=x['floor_mm']]
  safe7=[c['dose'] for c in candidates if c['min_aw']>=x['floor_mm']]
  if x['applied']!=x['policy']:
   interventions.append(dict(arm=arm,date=x['date'],reason=x['reason'],model_mm=x['policy']//4*15,executed_mm=dose,AW=x['AW_mm'],TAW=x['TAW_mm'],depletion=x['depletion'],stress=x['stress'],demand_day=x['demand_mm_day'],demand_7day=7*x['demand_mm_day'],rain7=sum(x['rain']),effective_rain_7=sum(actual['effective_rain']) if actual else np.nan,min_safe_1day=min(safe1) if safe1 else np.nan,min_safe_7day=min(safe7) if safe7 else np.nan))
  if actual:
   for h in [1,7]:
    if i+h>=len(logs):continue
    window=logs[i:i+h+1];dates=pd.to_datetime([v['date'] for v in window]);consecutive=bool((pd.Series(dates).diff().dropna()==pd.Timedelta(days=1)).all())
    stable=max(v['TAW_mm'] for v in window)-min(v['TAW_mm'] for v in window)<=.1
    later_irrigation=any(v['applied']//4>0 for v in logs[i+1:i+h])
    observed=logs[i+h]['AW_mm'];pred=actual['trace'][h-1]
    errors.append(dict(arm=arm,date=x['date'],horizon=h,predicted_AW=pred,actual_AW=observed,error=pred-observed,stable_root=stable,consecutive=consecutive,later_irrigation=later_irrigation,eligible=stable and consecutive and not later_irrigation))
 valid=[x for x in logs if x['TAW_mm']>0]
 stats.append(dict(arm=arm,root_days=len(valid),below_floor_days=sum(x['AW_mm']<x['floor_mm'] for x in valid),stress_days=sum(x['stress']>.05 for x in valid),below_floor_without_stress=sum(x['AW_mm']<x['floor_mm'] and x['stress']<=.05 for x in valid)))
e=pd.DataFrame(errors);t=pd.DataFrame(interventions);st=pd.DataFrame(stats)
e.to_csv(O/'prediction_errors_all_windows.csv',index=False);t.to_csv(O/'intervention_diagnosis.csv',index=False);st.to_csv(O/'floor_vs_stress.csv',index=False)
summary=[]
for (arm,h),g in e[e.eligible].groupby(['arm','horizon']):
 summary.append(dict(arm=arm,horizon=h,n=len(g),bias=g.error.mean(),MAE=g.error.abs().mean(),RMSE=np.sqrt((g.error**2).mean()),min_error=g.error.min(),max_error=g.error.max()))
s=pd.DataFrame(summary);s.to_csv(O/'error_summary.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,h in zip(axes,[1,7]):
 for arm,g in e[e.eligible&e.horizon.eq(h)].groupby('arm'):ax.scatter(g.actual_AW,g.predicted_AW,s=13,label=arm,alpha=.6)
 ax.plot([0,240],[0,240],color='gray',ls='--');ax.set(xlabel='Actual root-zone available water (mm)',ylabel='Predicted (mm)',title=f'{h}-day forecast; stable-root windows');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(O/'water_prediction_audit.png',dpi=180);plt.close(fig)
lines=['# 根区水量账本审计','无新增训练或DSSAT运行，仅审计已有日志。误差为预测减实际；排除根区容量变化>0.1mm、日期不连续、窗口内后续灌溉，避免把根扩展和闭环加水混入误差。七天有效样本是条件子集，不代表全季。',s.to_string(index=False),st.to_string(index=False),'增灌/减量细节：',t.to_string(index=False),'主门槛已失败，不能将“零胁迫”视为优化成功。65%可用水下限与当前ET持续七天的假设须检验；保护线以下但无实际胁迫并不证明保护线无意义，可能存在作物阶段、空间分布和阈值定义差别。本审计为单年描述，不据此拟合最佳系数。下一阶段可先采用执行当日/次日需水保护、用七天预报安排后续再决策，避免把一周水分下限全部要求今天满足；有效雨与耗水预测应分别校核，固定规则后验证独立年份。']
(O/'审计报告.md').write_text('\n\n'.join(lines),encoding='utf-8')
print(s.to_string(index=False));print(st.to_string(index=False));print(t[t.arm.eq('balance')][['date','reason','model_mm','executed_mm','depletion','stress','demand_day','min_safe_1day','min_safe_7day']].to_string(index=False))
