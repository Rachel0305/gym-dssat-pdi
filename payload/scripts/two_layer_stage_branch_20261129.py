from pathlib import Path
import sys,json,shutil,inspect
import numpy as np
from datetime import datetime,date,timedelta
R=Path(__file__).resolve().parents[1];B=R/'results/two_layer_7_14_pilot_20261129/attempt3_seasonal_thresholds'
name,weather,mode,horizon,first=sys.argv[1:];mode=int(mode);horizon=int(horizon);first=int(first)
dest=B/'branches'/name;dest.mkdir(parents=True,exist_ok=True)
if (dest/'result.json').exists():sys.exit(0)
helper=(R/'scripts/replay_five_site_balanced_checkpoints.py').read_text(encoding='utf-8-sig');ns={'__file__':str(R/'scripts/replay_five_site_balanced_checkpoints.py')}
exec(compile(helper[:helper.index('for row in pd.read_csv')],'branch_setup','exec'),ns)
engine,batch,CONFIGS,layout=[ns[k] for k in ['engine','batch','CONFIGS','layout']]
cfg=json.loads((R/'configs'/(CONFIGS['HL']+'.json')).read_text());station=cfg['station_code'];engine.SITES=[station];batch.SITE_NAMES[station]='HL';engine.BINARY_IRRIGATION_LEVELS=cfg['actions']['irrigation_levels_mm'];engine.BINARY_NITROGEN_LEVELS=cfg['actions']['nitrogen_levels_kg_ha']
design=json.loads((B/'design.json').read_text());engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT=R/(design['forecast_input'] if weather=='forecast' else 'DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual');engine.patch_base_module(dest,dest/'record.md',0,[])
config=engine.load_config();env_config=batch.direct_ppo.build_env_config(config,batch.build_selection(batch.load_split()))
import pandas as pd
ref=pd.read_csv(R/'results/five_site_selected_policy_comparison/all_four_top8_rain7_20261128/checkpoint_sources_and_events.csv');ref=ref[(ref.site=='HL')&(ref.method=='DQN')].iloc[0]
season=json.loads(((R/str(ref.source).replace('\\','/')).parent/'season.json').read_text());modelpath=R/season['model'].replace('\\','/')
model,step=ns['StrictMaskableDQN'].load(modelpath);assert step==100000
prefix=json.loads((R/'five_site_masked_r3_forecast/runs_root_balance_20261128/DQN/HL/smoke/control/decisions.json').read_text());prefix={x['date']:x for x in prefix};t0=date.fromisoformat(design['t0']);end=t0+timedelta(days=13);records=[]
env=batch.base.make_env(config,env_config,station,2023,3,'two_layer_'+name,evaluation=True)
def state(raw):
 sw,ll,dul,depth=[np.asarray(raw[k],float).ravel() for k in ['sw','ll','dul','dlayr']];root=float(raw['rtdep']);w=np.minimum(depth,np.maximum(0,root-np.r_[0,np.cumsum(depth[:-1])]))*10
 return dict(AW_mm=float(np.dot(np.clip(sw-ll,0,dul-ll),w)),profile_mm=float(np.dot(sw,depth*10)),root_cm=root,stress=float(raw['swfac']),biomass=float(raw['topwt']),grain=float(raw['grnwt']),EP=float(raw['ep']),ES=float(raw['es']))
try:
 obs,_=env.reset();done=False
 while not done:
  raw=env.unwrapped._state;dt=datetime.strptime(str(int(float(raw['yrdoy']))),'%Y%j').date();mask=env.action_masks();original=int(model.select_action(obs,mask,step,deterministic=True));applied=original
  if dt<t0:
   assert original==prefix[dt.isoformat()]['policy'],f'History mismatch {dt}'
   applied=prefix[dt.isoformat()]['applied']
  else:
   proposed_n=original%4*40 # N execution remains fixed at baseline zero
   dose=original//4*15
   if mode in [1,2,3] and ((weather=='forecast' and horizon==0) or dt<=end):
    theta={1:.3,2:.5,3:.7}[mode]
    sw,ll,dul,depth=[np.asarray(raw[k],float).ravel() for k in ['sw','ll','dul','dlayr']]
    root=float(raw['rtdep']);weights=np.minimum(depth,np.maximum(0,root-np.r_[0,np.cumsum(depth[:-1])]))*10
    taw=float(np.dot(dul-ll,weights));aw=float(np.dot(np.clip(sw-ll,0,dul-ll),weights))
    legal=[i for i in [0,15,30,45] if mask[i//15*4]]
    need=max(0,.8*taw-aw)
    if taw>0 and aw/taw<1-theta:
     candidates=[i for i in legal if i>=min(45,need)]
     dose=min(candidates) if candidates else max(legal)
    else:dose=0

   if dt==t0 and first>=0:dose=first
   applied=dose//15*4
  if not mask[applied]:
   (dest/'result.json').write_text(json.dumps(dict(status='inadmissible',date=dt.isoformat(),action=applied)));sys.exit(0)
  before=state(raw);obs,reward,done,truncated,info=env.step(applied);assert not truncated
  after=state(env.unwrapped._state);records.append(dict(date=dt.isoformat(),policy=original,applied=applied,before=before,after=after))
  if horizon and dt>=t0+timedelta(days=horizon-1):break
 if horizon:
  future=[x for x in records if x['date']>=t0.isoformat()];result=dict(status='ok',name=name,weather=weather,mode=mode,horizon=horizon,first=first,stress_sum=sum(x['after']['stress'] for x in future),EP=sum(x['after']['EP'] for x in future),irrigation=sum(x['applied']//4*15 for x in future),end_state=records[-1]['after'])
 else:
  rawpath=ns['ns']['snapshot_from_env'](env)
  for filename in ['Summary.OUT','Weather.OUT','PlantGro.OUT','SoilWat.OUT','MgmtEvent.OUT']:shutil.copyfile(rawpath/filename,dest/filename)
  sr,_,_=ns['summary_row'](dest,records[-1]['after']['grain'],sum(x['applied']//4*15 for x in records),0)
  y=float(ns['num'](sr,'HWAM'));et=float(ns['num'](sr,'ETCP'));result=dict(status='ok',name=name,weather=weather,mode=mode,horizon=0,first=first,yield_kg_ha=y,irrigation=sum(x['applied']//4*15 for x in records),nitrogen=0,ETCP=et,WP_ET=y/(10*et))
 (dest/'decisions.json').write_text(json.dumps(records,indent=2));(dest/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
finally:env.close()
