from pathlib import Path
from datetime import date,datetime,timedelta
import json,sys,shutil,gc,hashlib
import numpy as np
import pandas as pd
from rolling_native_engine_20261129 import Native,dtw,R
from forecast_rain import read_wth_rows
O=R/'results/original_7_14_all_sites_models_10years_20261130'
def put(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,separators=(',',':')),encoding='utf-8');t.replace(p)
def get(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class MultiNative:
 state=staticmethod(Native.state);same=staticmethod(Native.same)
 def __init__(self,site,method,year,out):
  self.site=site;self.method=method;self.year=year;self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
  helper=R/'scripts/replay_five_site_balanced_checkpoints.py';s=helper.read_text(encoding='utf-8-sig');ns={'__file__':str(helper)};exec(compile(s[:s.index('for row in pd.read_csv')],'multi_setup','exec'),ns)
  self.ns=ns;self.engine=ns['engine'];self.batch=ns['batch'];self.cfg=get(R/'configs'/(ns['CONFIGS'][site]+'.json'));self.station=self.cfg['station_code']
  rows=pd.read_csv(O/'frozen_models.csv');row=rows[(rows.site==site)&(rows.method==method)].iloc[0];self.seed=int(row.seed);self.step=int(row.step);self.model_path=R/row.model;assert sha(self.model_path)==row.model_sha256
  if method=='DQN':self.model,step=ns['StrictMaskableDQN'].load(self.model_path);assert step==self.step
  else:self.model=ns['ns']['MaskablePPO'].load(self.model_path,device='cpu');assert self.model.num_timesteps==self.step
  suffix='_lowIC_manual' if self.cfg['input_profile']=='lowIC' else '';self.base_src=R/f'DSSAT_auto_validation/multisite_new_cultivar_inputs_013{suffix}'/site
  self.src=self.base_src
  if site=='FQ' and year==2018:
   m=get(R/'benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json');assert sha(R/m['corrected_weather'])==m['corrected_weather_sha256'];self.src=R/m['corrected_root']/site
  self.actual_root=self.src.parent;self.wfile=next(self.src.glob(f'*{year%100:02d}01.WTH'));self.actual=read_wth_rows([self.wfile])
  hist={y:read_wth_rows([next(self.base_src.glob(f'*{y%100:02d}01.WTH'))]) for y in range(2004,2014)};self.features=['rain','tmax','tmin','srad'];self.scale=np.maximum(np.std([[v[k] for k in self.features] for w in hist.values() for v in w.values()],axis=0),1e-6);self.history={y:w for y,w in hist.items() if y!=2012};self.simulations=0
  self.identity=dict(site=site,method=method,year=year,seed=self.seed,step=self.step,model=str(self.model_path.relative_to(R)),model_sha256=sha(self.model_path),config_sha256=sha(R/'configs'/(ns['CONFIGS'][site]+'.json')),actual_weather=str(self.wfile.relative_to(R)),actual_weather_sha256=sha(self.wfile),nitrogen='preserve current model component')
  if site=='FQ':self.identity['reset_protocol']='cold_process_reset_project_local_v1'
  if (self.out/'identity.json').exists():assert get(self.out/'identity.json')==self.identity
  else:put(self.out/'identity.json',self.identity)
 def action(self,obs,mask):
  if self.method=='DQN':return int(self.model.select_action(obs,mask,self.step,deterministic=True))
  return int(self.model.predict(obs,action_masks=mask,deterministic=True)[0])
 def annual_summary_row(self,dest,state_yield,water,nitrogen):
  try:
   row,score,index=self.ns['summary_row'](dest,state_yield,water,nitrogen)
   return row,score,index
  except ValueError as exc:
   if 'Summary row mismatch' not in str(exc):raise
   # The terminal observation may precede DSSAT's final harvest output by one
   # phenology step. Keep resource totals strict and use the completed-season
   # HWAM from Summary.OUT as the authoritative annual yield in that case.
   from run_yc_fq_lc_site_specific_stage_maskable_ppo_027_07 import parse_summary_out
   rows=parse_summary_out(Path(dest)/'Summary.OUT');matches=[]
   for index,row in enumerate(rows):
    hwam=self.ns['num'](row,'HWAM');ircm=self.ns['num'](row,'IRCM');nicm=self.ns['num'](row,'NICM')
    hyear=self.ns['num'](row,'HYEAR');hday=self.ns['num'](row,'HDAT')
    if hwam is None or ircm is None or nicm is None or hyear is None or hday is None:continue
    if int(hyear)!=self.year or hday<=0:continue
    if abs(ircm-water)<=2.0 and abs(nicm-nitrogen)<=2.0:matches.append((index,row))
   if not matches:raise exc
   index,row=matches[-1]
   hwam=float(self.ns['num'](row,'HWAM'))
   put(Path(dest)/'summary_state_yield_mismatch.json',dict(
    status='RESOLVED_WITH_HARVEST_SUMMARY',site=self.site,method=self.method,year=self.year,
    state_yield=float(state_yield),summary_hwam=hwam,delta_hwam_minus_state=hwam-float(state_yield),
    irrigation_expected=float(water),irrigation_summary=float(self.ns['num'](row,'IRCM')),
    nitrogen_expected=float(nitrogen),nitrogen_summary=float(self.ns['num'](row,'NICM')),
    harvest_year=int(self.ns['num'](row,'HYEAR')),harvest_day=int(self.ns['num'](row,'HDAT')),
    summary_row_index=index,selection='last same-year row matching cumulative irrigation and nitrogen',
   ))
   return row,None,index
 def forecast(self,today,horizon):
  cut=today+timedelta(days=horizon-1);start=min(self.start,date(self.year,5,1));token=f'{today:%Y%m%d}_h{horizon}_s{start:%m%d}_{sha(self.wfile)[:10]}';root=O/'shared_weather'/self.site/str(self.year)/token;meta=root/'provenance.json'
  if meta.exists():
   v=get(meta);assert v['input_sha256']==sha(self.wfile);return root,v
  days=[d for d in self.actual if start<=d<=cut];assert days;aa=np.array([[self.actual[d][k] for k in self.features] for d in days])/self.scale
  costs=[]
  for y,w in self.history.items():
   bb=np.array([[w[date(y,d.month,d.day)][k] for k in self.features] for d in days])/self.scale;costs.append((sum(dtw(aa[:,j],bb[:,j]) for j in range(4)),y))
  cost,analogue=min(costs);dest=root/self.site;dest.mkdir(parents=True,exist_ok=True)
  for p in self.src.iterdir():
   if p.is_file() and p.suffix.lower()!='.wth':shutil.copyfile(p,dest/p.name)
  lines=[]
  for line in self.wfile.read_text(encoding='utf-8-sig').splitlines():
   tok=line.split()
   if len(tok)>=5 and len(tok[0])==7 and tok[0].isdigit():
    d=date(self.year,1,1)+timedelta(days=int(tok[0][-3:])-1)
    if d>cut:
     v=self.history[analogue][date(analogue,d.month,d.day)];line=f'{tok[0]} {v["srad"]:5.1f} {v["tmax"]:5.1f} {v["tmin"]:5.1f} {v["rain"]:5.1f}'
   lines.append(line)
  target=dest/self.wfile.name;target.write_text('\n'.join(lines)+'\n',encoding='utf-8');checked=read_wth_rows([target]);assert all(checked[d]==self.actual[d] for d in self.actual if d<=cut);assert all(checked[d]==self.history[analogue][date(analogue,d.month,d.day)] for d in self.actual if d>cut)
  v=dict(today=str(today),horizon=horizon,known_through=str(cut),analogue=analogue,DTW=cost,path=str(target.relative_to(R)),sha256=sha(target),input_sha256=sha(self.wfile));put(meta,v);return root,v
 def rollout(self,name,root,prefix,today,mode=0,days=0,first=None,expected=None):
  dest=self.out/'branches'/name;rf=dest/'result.json'
  if rf.exists():return get(rf)
  dest.mkdir(parents=True,exist_ok=True);engine,batch=self.engine,self.batch;engine.SITES=[self.station];batch.SITE_NAMES[self.station]=self.site;engine.BINARY_IRRIGATION_LEVELS=self.cfg['actions']['irrigation_levels_mm'];engine.BINARY_NITROGEN_LEVELS=self.cfg['actions']['nitrogen_levels_kg_ha'];engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT=Path(root)
  engine.patch_base_module(dest,dest/'record.md',0,[]);config=engine.load_config();ec=batch.direct_ppo.build_env_config(config,batch.build_selection(batch.load_split()));env=batch.base.make_env(config,ec,self.station,self.year,self.seed,'m_'+name,evaluation=True)
  records=[];self.simulations+=1
  try:
   # Standard reset completes a preceding full season in the same Fortran process.
   # At FQ this contaminates reconstructed history with forecast-window weather.
   # A fresh process retains the original inputs/seed and avoids that carry-over.
   # Do not edit the installed package or relax the state-equality assertions.
   if self.site=='FQ':
    raw_env=env.unwrapped;raw_env.close();original_reset=raw_env.reset
    def reset_with_observation(*args,**kwargs):
     value=original_reset(*args,**kwargs)
     # The installed reset() closed branch calls reset_hard() but omits return.
     return raw_env.observation if value is None else value
    raw_env.reset=reset_with_observation
    try:obs,_=env.reset()
    finally:raw_env.reset=original_reset
   else:obs,_=env.reset()
   done=False
   while not done:
    raw=env.unwrapped._state;day=datetime.strptime(str(int(float(raw['yrdoy']))),'%Y%j').date();mask=env.action_masks();before=self.state(raw)
    if day<today:
     assert str(day) in prefix;applied=prefix[str(day)];proposal=-1
    else:
     if day==today and expected is not None:assert self.same(before,expected)
     if np.asarray(obs).size==0:
      put(dest/'empty_observation_diagnostic.json',dict(day=str(day),records=len(records),native_done=bool(env.unwrapped.done),native_observation=str(env.unwrapped.observation),raw_state_keys=list(raw),native_closed=bool(env.unwrapped.closed)))
     proposal=self.action(obs,mask);nindex=proposal%4;dose=proposal//4*15;legal=[d for d in [0,15,30,45] if mask[d//15*4+nindex]]
     if mode:
      theta={1:.3,2:.5,3:.7}[mode];need=max(0,.8*before['TAW']-before['AW'])
      if before['TAW']>0 and before['AW']/before['TAW']<1-theta:
       choices=[x for x in legal if x>=min(45,need)];dose=min(choices) if choices else max(legal)
      else:dose=0
     if day==today and first is not None:dose=first
     applied=dose//15*4+nindex
    if not mask[applied]:v=dict(status='inadmissible',date=str(day),action=applied);put(rf,v);return v
    obs,_,done,truncated,_=env.step(applied);assert not truncated;after=self.state(env.unwrapped._state);rec=dict(date=str(day),proposal=proposal,applied=applied,before=before,after=after,done=bool(done))
    if day==today:rec['legal_doses']=legal
    records.append(rec)
    if days and day>=today+timedelta(days=days-1):break
   future=[x for x in records if x['date']>=str(today)]
   if not future:assert not days and records and all(x['date'] in prefix for x in records);future=[records[-1]]
   water=sum(x['applied']//4*15 for x in records);nitrogen=sum(x['applied']%4*40 for x in records)
   v=dict(status='ok',name=name,mode=mode,days=days,irrigation=water,nitrogen=nitrogen,irrigation_window=sum(x['applied']//4*15 for x in future),stress_sum=sum(x['after']['stress'] for x in future),end_state=records[-1]['after'],first_step=future[0],records_path=str((dest/'decisions.json').relative_to(R)))
   if not days:
    rawpath=self.ns['ns']['snapshot_from_env'](env)
    for fn in ['Summary.OUT','Weather.OUT','PlantGro.OUT','SoilWat.OUT','MgmtEvent.OUT']:shutil.copyfile(rawpath/fn,dest/fn)
    sr,_,_=self.annual_summary_row(dest,records[-1]['after']['grain'],water,nitrogen);et=float(self.ns['num'](sr,'ETCP'));assert et>0
    final_yield=float(self.ns['num'](sr,'HWAM'))
    v.update(yield_kg_ha=final_yield,yield_source='DSSAT Summary.OUT HWAM',ETCP=et,WP_ET=final_yield/(10*et),PFP_N=final_yield/nitrogen if nitrogen else None,score=.158*final_yield-1.1*water-.79*nitrogen,irrigation_events=sum(x['applied']//4>0 for x in records),nitrogen_events=sum(x['applied']%4>0 for x in records))
   put(dest/'decisions.json',records);put(rf,v);return v
  finally:
   env.close()
   if self.simulations%20==0:gc.collect()
