"""Offline inference only. No simulator or training runner imports."""
from pathlib import Path
import json,csv,hashlib,gc,collections,math
import numpy as np
import torch
from sb3_contrib import MaskablePPO
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy_checkpoint_diagnosis_067_20261028'
SEEDS=(1,3,4,5,6,7);CK=(25000,50000,75000,100000);HASH={}
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def source(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 HASH[str(p.relative_to(ROOT))]=h.hexdigest();return p
def folder(s):return ROOT/f'results/sy_forecast_seeds1_7_095_20261022/seed{s}'
def write(name,rows):
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def infer(model,obs,masks):
 pp=[];vv=[]
 with torch.no_grad():
  for start in range(0,len(obs),256):
   x=torch.as_tensor(obs[start:start+256],device='cpu')
   d=model.policy.get_distribution(x,action_masks=masks[start:start+256])
   pp.append(d.distribution.probs.cpu().numpy());vv.append(model.policy.predict_values(x).cpu().numpy().ravel())
 return np.concatenate(pp),np.concatenate(vv)
def main():
 OUT.mkdir(exist_ok=False);states=[]
 for s in SEEDS:
  for ck in (25000,100000):
   for year in range(2014,2024):
    p=source(folder(s)/f'eval_{ck}_{year}_steps.jsonl')
    with p.open() as f:rows=[json.loads(x) for x in f]
    ret=0
    for r in reversed(rows):ret+=r['reward'];r['remaining_return']=ret
    counts=collections.Counter()
    for r in rows:
     phase=min(r['step']//45,2);choice=sum(r['mask'])>1;key=(phase,choice)
     if counts[key]>=2:continue
     counts[key]+=1
     states.append(dict(id=len(states),source_seed=s,source_checkpoint=ck,year=year,step=r['step'],phase=phase,choice=choice,action=r['action'],remaining_return=r['remaining_return'],obs=r['obs'],mask=r['mask']))
 obs=np.asarray([r['obs'] for r in states],dtype=np.float32);masks=np.asarray([r['mask'] for r in states],dtype=bool)
 (OUT/'fixed_states.json').write_text(json.dumps(states),encoding='utf-8')
 assert obs.shape[1]==37 and masks.shape[1]==16 and masks.any(axis=1).all()
 metrics=[];detailed=[];klrows=[];checks=[]
 for s in SEEDS:
  prev=None
  for ck in CK:
   path=source(folder(s)/f'forecast_seed{s}_ckpt{ck}.zip')
   model=MaskablePPO.load(path,device='cpu');model.policy.set_training_mode(False)
   p,v=infer(model,obs,masks);a=p.argmax(axis=1);entropy=-(p*np.log(np.maximum(p,1e-30))).sum(axis=1)
   assert np.isfinite(p).all() and np.isfinite(v).all() and np.max(np.abs(p.sum(axis=1)-1))<1e-5
   own=np.asarray([r['source_seed']==s and r['source_checkpoint']==ck for r in states]);expected=np.asarray([r['action'] for r in states])
   mismatch=int(np.sum(a[own]!=expected[own]));checks.append(dict(seed=s,checkpoint=ck,own_states=int(own.sum()),argmax_mismatch=mismatch))
   if mismatch:raise RuntimeError(('source_model_trace_mismatch',checks[-1]))
   for phase in (-1,0,1,2):
    selected=np.asarray([r['choice'] and (phase==-1 or r['phase']==phase) for r in states]);n=int(selected.sum())
    ret=np.asarray([r['remaining_return'] for r in states]);err=v-ret
    metrics.append(dict(seed=s,checkpoint=ck,phase=phase,choice_states=n,policy_entropy=float(entropy[selected].mean()),noop_probability=float(p[selected,0].mean()),noop_argmax_fraction=float((a[selected]==0).mean()),critic_mean=float(v[selected].mean()),offpolicy_return_mae=float(np.abs(err[selected]).mean())))
   for j,r in enumerate(states):detailed.append(dict(seed=s,checkpoint=ck,state_id=r['id'],policy_entropy=float(entropy[j]),noop_probability=float(p[j,0]),argmax=int(a[j]),critic=float(v[j]),remaining_behavior_return=r['remaining_return'],source_model_match=bool(own[j])))
   if prev is not None:
    kl=(prev*np.log(np.maximum(prev,1e-30)/np.maximum(p,1e-30))).sum(axis=1)
    for phase in (-1,0,1,2):
     sel=np.asarray([r['choice'] and (phase==-1 or r['phase']==phase) for r in states])
     klrows.append(dict(seed=s,old_checkpoint=CK[CK.index(ck)-1],new_checkpoint=ck,phase=phase,KL_old_new_mean=float(kl[sel].mean()),KL_max=float(kl[sel].max())))
   prev=p.copy();del model;gc.collect()
   print(f'completed seed{s} ckpt{ck}',flush=True)
 write('policy_summary.csv',metrics);write('state_predictions.csv',detailed);write('checkpoint_KL.csv',klrows);write('source_trace_checks.csv',checks)
 source(Path(__file__));source(ROOT/'prompt_02/067_sy_checkpoint_policy_diagnosis.md')
 (OUT/'provenance.json').write_text(json.dumps(HASH,indent=2))
 (OUT/'verification.json').write_text(json.dumps(dict(states=len(states),models=24,source_trace_mismatches=sum(c['argmax_mismatch'] for c in checks),training_runs=0,dssat_runs=0,torch=torch.__version__),indent=2))
 report=['# SY检查点同状态诊断','', '所有模型使用同一固定评估状态集及源mask；phase是日志step分箱，不冒充生育期。训练日志没有完整mask，所以没有使用训练状态。混合状态含跨策略分布偏移。','', '|seed|25k熵|100k熵|25k noop概率|100k noop概率|','|---|---:|---:|---:|---:|']
 for s in SEEDS:
  first=next(r for r in metrics if r['seed']==s and r['checkpoint']==25000 and r['phase']==-1);last=next(r for r in metrics if r['seed']==s and r['checkpoint']==100000 and r['phase']==-1)
  report.append(f"|{s}|{first['policy_entropy']:.4f}|{last['policy_entropy']:.4f}|{first['noop_probability']:.4f}|{last['noop_probability']:.4f}|")
 report+=['','源模型相同样本argmax全部复现通过。KL是检查点间同状态策略分布差异，不能恢复更新级KL/clip fraction。','critic误差基于混合行为轨迹未折扣剩余回报，是off-policy诊断，不是原训练explained variance，不能单凭误差认定critic失效。','低熵可能是正常收敛，也可能是退化；必须与通过seed和阶段性动作结果一起判断。本轮无闭环反事实，不判定因果，也不据此自动修改熵系数或裁剪。']
 (OUT/'report_zh.md').write_text('\n'.join(report),encoding='utf-8')
 print(OUT)
if __name__=='__main__':main()
