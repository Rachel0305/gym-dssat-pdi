from pathlib import Path
from datetime import date,datetime,timedelta
import json,sys,shutil,gc,hashlib
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'five_site_masked_r3_forecast'))
from forecast_rain import read_wth_rows

def dtw(a,b):
 n=len(a);prev=np.full(n+1,np.inf);prev[0]=0
 for i in range(1,n+1):
  row=np.full(n+1,np.inf)
  for j in range(max(1,i-7),min(n,i+7)+1):row[j]=abs(a[i-1]-b[j-1])+min(prev[j],row[j-1],prev[j-1])
  prev=row
 return float(prev[n])

class Native:
 def __init__(self,out,year):
  self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.year=year
  helper=(R/'scripts/replay_five_site_balanced_checkpoints.py').read_text(encoding='utf-8-sig');ns={'__file__':str(R/'scripts/replay_five_site_balanced_checkpoints.py')};exec(compile(helper[:helper.index('for row in pd.read_csv')],'rolling_setup','exec'),ns)
  self.ns=ns;self.engine=ns['engine'];self.batch=ns['batch'];self.cfg=json.loads((R/'configs'/(ns['CONFIGS']['HL']+'.json')).read_text());self.station=self.cfg['station_code']
  ref=pd.read_csv(R/'results/five_site_selected_policy_comparison/all_four_top8_rain7_20261128/checkpoint_sources_and_events.csv');r=ref[(ref.site=='HL')&(ref.method=='DQN')].iloc[0]
  source=R/str(r.source).replace('\\','/');self.model_path=R/json.loads((source.parent/'season.json').read_text())['model'].replace('\\','/');self.model,self.step=ns['StrictMaskableDQN'].load(self.model_path);assert self.step==100000
  self.src=R/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL';self.actual_root=self.src.parent;self.actual=read_wth_rows([self.src/f'CNHL{year%100:02d}01.WTH'])
  history={y:read_wth_rows([self.src/f'CNHL{y%100:02d}01.WTH']) for y in range(2004,2014)};self.features=['rain','tmax','tmin','srad'];self.scale=np.maximum(np.std([[v[k] for k in self.features] for w in history.values() for v in w.values()],axis=0),1e-6);self.history={y:w for y,w in history.items() if y!=2012}
  self.counters=dict(simulations=0,cached=0,dominated_skips=0)
 def forecast(self,today,horizon,name):
  cut=today+timedelta(days=horizon-1) if horizon else today
  match_start=getattr(self,'match_start',date(self.year,5,1))
  days=[d for d in self.actual if match_start<=d<=cut];assert days,('empty matching window',match_start,today,cut)
  aa=np.array([[self.actual[d][k] for k in self.features] for d in days])/self.scale
  costs=[]
  for y,w in self.history.items():
   bb=np.array([[w[date(y,d.month,d.day)][k] for k in self.features] for d in days])/self.scale;costs.append((sum(dtw(aa[:,j],bb[:,j]) for j in range(4)),y))
  score,analogue=min(costs);root=self.out/'weather'/name;dest=root/'HL';dest.mkdir(parents=True,exist_ok=True)
  for p in self.src.iterdir():
   if p.is_file() and p.suffix.lower()!='.wth' and not (dest/p.name).exists():shutil.copy2(p,dest/p.name)
  lines=[]
  for line in (self.src/f'CNHL{self.year%100:02d}01.WTH').read_text(encoding='utf-8-sig').splitlines():
   tok=line.split()
   if len(tok)>=5 and tok[0].isdigit() and len(tok[0])==7:
    day=date(self.year,1,1)+timedelta(days=int(tok[0][-3:])-1)
    if day>cut:
     v=self.history[analogue][date(analogue,day.month,day.day)];line=f'{tok[0]} {v["srad"]:5.1f} {v["tmax"]:5.1f} {v["tmin"]:5.1f} {v["rain"]:5.1f}'
   lines.append(line)
  target=dest/f'CNHL{self.year%100:02d}01.WTH'
  if not target.exists():target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
  checked=read_wth_rows([target]);assert all(checked[d]==self.actual[d] for d in self.actual if d<=cut);assert all(checked[d]==self.history[analogue][date(analogue,d.month,d.day)] for d in self.actual if d>cut)
  meta=dict(today=today.isoformat(),known_through=cut.isoformat(),horizon_days=horizon,analogue_year=analogue,DTW=score,forecast_file=str(target.relative_to(R)),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
  (root/'provenance.json').write_text(json.dumps(meta,indent=2));return root,meta
 @staticmethod
 def state(raw):
  sw,ll,dul,depth=[np.asarray(raw[k],float).ravel() for k in ['sw','ll','dul','dlayr']];root=float(raw['rtdep']);w=np.minimum(depth,np.maximum(0,root-np.r_[0,np.cumsum(depth[:-1])]))*10
  return dict(AW=float(np.dot(np.clip(sw-ll,0,dul-ll),w)),TAW=float(np.dot(dul-ll,w)),profile=float(np.dot(sw,depth*10)),root=root,stress=float(raw['swfac']),biomass=float(raw['topwt']),grain=float(raw['grnwt']),EP=float(raw['ep']),ES=float(raw['es']))
 @staticmethod
 def same(a,b):
  return all(abs(a[k]-b[k])<=1e-6 for k in ['AW','TAW','profile','root','stress','biomass','grain'])
 def rollout(self,name,root,prefix,today,mode=0,days=0,first=None,rule=None,expected=None):
  dest=self.out/'branches'/name;result_file=dest/'result.json'
  if result_file.exists():
   self.counters['cached']+=1;return json.loads(result_file.read_text())
  dest.mkdir(parents=True,exist_ok=True);engine,batch=self.engine,self.batch
  engine.SITES=[self.station];batch.SITE_NAMES[self.station]='HL';engine.BINARY_IRRIGATION_LEVELS=self.cfg['actions']['irrigation_levels_mm'];engine.BINARY_NITROGEN_LEVELS=self.cfg['actions']['nitrogen_levels_kg_ha'];engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT=Path(root)
  engine.patch_base_module(dest,dest/'record.md',0,[]);config=engine.load_config();env_config=batch.direct_ppo.build_env_config(config,batch.build_selection(batch.load_split()));env=batch.base.make_env(config,env_config,self.station,self.year,3,'r_'+name,evaluation=True)
  records=[];self.counters['simulations']+=1
  try:
   obs,_=env.reset();done=False
   while not done:
    raw=env.unwrapped._state;day=datetime.strptime(str(int(float(raw['yrdoy']))),'%Y%j').date();mask=env.action_masks();proposal=int(self.model.select_action(obs,mask,self.step,deterministic=True));before=self.state(raw)
    if day<today:
     assert day.isoformat() in prefix,('missing actual history',day)
     applied=prefix[day.isoformat()]
    else:
     if day==today and expected is not None:assert self.same(before,expected),('state reconstruction mismatch',day)
     dose=proposal//4*15
     if mode:
      theta={1:.3,2:.5,3:.7}[mode];legal=[x for x in [0,15,30,45] if mask[x//15*4]];need=max(0,.8*before['TAW']-before['AW'])
      if before['TAW']>0 and before['AW']/before['TAW']<1-theta:
       candidates=[x for x in legal if x>=min(45,need)];dose=min(candidates) if candidates else max(legal)
      else:dose=0
     if rule=='rain7' and dose>0 and sum(self.actual[day+timedelta(days=k)]['rain'] for k in range(7))>5:dose=0
     if day==today and first is not None:dose=first
     applied=dose//15*4
    if not mask[applied]:
     out=dict(status='inadmissible',date=day.isoformat(),action=applied);result_file.write_text(json.dumps(out));return out
    obs,_,done,truncated,_=env.step(applied);assert not truncated;after=self.state(env.unwrapped._state)
    rec=dict(date=day.isoformat(),proposal=proposal,applied=applied,before=before,after=after,done=bool(done))
    if day==today:rec['legal_doses']=[x for x in [0,15,30,45] if mask[x//15*4]]
    records.append(rec)
    if days and day>=today+timedelta(days=days-1):break
   future=[x for x in records if x['date']>=today.isoformat()]
   if not future:
    assert not days and records and all(x['date'] in prefix for x in records), 'No forecast interval and incomplete committed history'
    future=[records[-1]] # completed-history actual verification, not a planning candidate
   out=dict(status='ok',name=name,mode=mode,first_override=first,days=days,irrigation=sum(x['applied']//4*15 for x in records),irrigation_window=sum(x['applied']//4*15 for x in future),nitrogen=0,stress_sum=sum(x['after']['stress'] for x in future),end_state=records[-1]['after'],first_step=future[0],records_path=str((dest/'decisions.json').relative_to(R)))
   if not days:
    rawpath=self.ns['ns']['snapshot_from_env'](env)
    for filename in ['Summary.OUT','Weather.OUT','PlantGro.OUT','SoilWat.OUT','MgmtEvent.OUT']:shutil.copyfile(rawpath/filename,dest/filename)
    sr,_,_=self.ns['summary_row'](dest,records[-1]['after']['grain'],out['irrigation'],0);et=float(self.ns['num'](sr,'ETCP'));assert et>0;out.update(yield_kg_ha=records[-1]['after']['grain'],ETCP=et,WP_ET=records[-1]['after']['grain']/(10*et),score=.158*records[-1]['after']['grain']-1.1*out['irrigation'],irrigation_events=sum(x['applied']//4>0 for x in records),PFP_N=None)
   (dest/'decisions.json').write_text(json.dumps(records,indent=2));result_file.write_text(json.dumps(out,indent=2));return out
  finally:env.close();gc.collect()
