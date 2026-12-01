"""Separate experiment engine: original masks plus an explicit external water ledger."""
from datetime import datetime
import json,shutil,gc
from rolling_native_engine_20261129 import Native,R

class BudgetNative(Native):
 def rollout_budget(self,name,root,prefix,today,budget,first=None,expected=None):
  dest=self.out/'branches'/name;dest.mkdir(parents=True,exist_ok=True);rf=dest/'result.json'
  if rf.exists():
   v=json.loads(rf.read_text());assert v['budget_mm']==budget;self.counters['cached']+=1;return v
  if sum(v//4*15 for v in prefix.values())>budget:
   v=dict(status='historical_budget_infeasible',budget_mm=budget);rf.write_text(json.dumps(v));return v
  engine,batch=self.engine,self.batch;engine.SITES=[self.station];batch.SITE_NAMES[self.station]='HL'
  engine.BINARY_IRRIGATION_LEVELS=self.cfg['actions']['irrigation_levels_mm'];engine.BINARY_NITROGEN_LEVELS=self.cfg['actions']['nitrogen_levels_kg_ha'];engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT=root
  engine.patch_base_module(dest,dest/'record.md',0,[]);config=engine.load_config();ec=batch.direct_ppo.build_env_config(config,batch.build_selection(batch.load_split()));env=batch.base.make_env(config,ec,self.station,self.year,3,'b_'+name,evaluation=True)
  records=[];spent=0;self.counters['simulations']+=1
  try:
   obs,_=env.reset();done=False
   while not done:
    raw=env.unwrapped._state;day=datetime.strptime(str(int(float(raw['yrdoy']))),'%Y%j').date();mask=env.action_masks();before=self.state(raw)
    proposal=int(self.model.select_action(obs,mask,self.step,deterministic=True))
    legal=[x for x in [0,15,30,45] if mask[x//15*4] and spent+x<=budget]
    if day<today:
     assert day.isoformat() in prefix;action=prefix[day.isoformat()];dose=action//4*15
    else:
     if day==today and expected is not None:assert self.same(before,expected)
     assert legal,'no legal budget action'
     dose=max(x for x in legal if x<=proposal//4*15)
     if day==today and first is not None:dose=first
     action=dose//15*4
    if dose not in legal or not mask[action]:
     v=dict(status='inadmissible_budget_action',date=day.isoformat(),action=action,budget_mm=budget);rf.write_text(json.dumps(v));return v
    obs,_,done,truncated,_=env.step(action);assert not truncated;spent+=dose
    row=dict(date=day.isoformat(),proposal=proposal,applied=action,before=before,after=self.state(env.unwrapped._state),done=bool(done),spent_mm=spent)
    if day==today:row['legal_doses']=legal
    records.append(row)
   future=[x for x in records if x['date']>=today.isoformat()];assert future
   first_step=future[0];window=future[:7];end=window[-1]['after'];et=None
   rawpath=self.ns['ns']['snapshot_from_env'](env)
   for fn in ['Summary.OUT','Weather.OUT','PlantGro.OUT','SoilWat.OUT','MgmtEvent.OUT']:shutil.copyfile(rawpath/fn,dest/fn)
   sr,_,_=self.ns['summary_row'](dest,records[-1]['after']['grain'],spent,0);et=float(self.ns['num'](sr,'ETCP'));assert et>0
   v=dict(status='ok',name=name,budget_mm=budget,irrigation=spent,nitrogen=0,yield_kg_ha=records[-1]['after']['grain'],ETCP=et,WP_ET=records[-1]['after']['grain']/(10*et),score=.158*records[-1]['after']['grain']-1.1*spent,first_step=first_step,stress7=sum(x['after']['stress'] for x in window),water7=sum(x['applied']//4*15 for x in window),AW7=end['AW'],biomass7=end['biomass'],end_state=records[-1]['after'],records_path=str((dest/'decisions.json').relative_to(R)))
   assert spent<=budget
   (dest/'decisions.json').write_text(json.dumps(records,indent=2));rf.write_text(json.dumps(v,indent=2));return v
  finally:env.close();gc.collect()
