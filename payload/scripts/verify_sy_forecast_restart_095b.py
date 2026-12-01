from pathlib import Path
import os,sys,json,ast,threading,hashlib,zipfile,time
from unittest.mock import patch
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy_forecast_preflight_095b_20261022';OUT.mkdir(exist_ok=False)
sys.path.insert(0,str(ROOT/'src'))
from sy_forecast_disk_guard_095 import directory_bytes
checks={};started=time.monotonic()
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(262144),b''):h.update(b)
 return h.hexdigest()
try:
 paths=[ROOT/'scripts/run_sy_forecast_seed_extension_095.py',ROOT/'scripts/manage_sy_forecast_seeds1_7_095.py']
 for p in paths:compile(p.read_text(encoding='utf-8-sig'),str(p),'exec')
 checks['compile_both_layers']=True
 workers=[]
 for name in ['094','095']:
  tree=ast.parse((ROOT/f'scripts/run_sy_forecast_seed_extension_{name}.py').read_text(encoding='utf-8-sig'))
  workers.append(ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker')))
 assert workers[0]==workers[1];checks['training_evaluation_worker_ast_unchanged']=True
 for p in paths:
  s=p.read_text(encoding='utf-8-sig')
  assert 'rglob(' not in s and 'directory_bytes(OUT)' in s
  assert 'os.replace(temporary,p)' in s
 checks['both_supervisors_use_safe_scan_and_atomic_json']=True
 with patch('sy_forecast_disk_guard_095.os.walk',return_value=[('virtual',[],['missing','stable'])]),patch('pathlib.Path.is_symlink',return_value=False),patch('pathlib.Path.stat',side_effect=[FileNotFoundError(),SimpleNamespace(st_size=17)]):
  assert directory_bytes('virtual')==17
 checks['file_disappears_between_enumeration_and_stat']=True
 def vanished(root,onerror,followlinks):
  onerror(FileNotFoundError());onerror(NotADirectoryError());return []
 with patch('sy_forecast_disk_guard_095.os.walk',side_effect=vanished):assert directory_bytes('virtual')==0
 checks['directory_disappears_during_descent']=True
 def denied(root,onerror,followlinks):onerror(PermissionError('expected test failure'));return []
 with patch('sy_forecast_disk_guard_095.os.walk',side_effect=denied):
  try:directory_bytes('virtual')
  except PermissionError:pass
  else:raise AssertionError('PermissionError swallowed')
 checks['real_errors_not_suppressed']=True
 race=OUT/'race_test';race.mkdir(exist_ok=False)
 (race/'stable.txt').write_bytes(b'stable!')
 moving=race/'moving';moving.mkdir();(moving/'nested').mkdir();(moving/'nested'/'probe.txt').write_bytes(b'probe')
 alternate=race/'moving_alt';stop=threading.Event();errors=[];counts=[0]
 def mover():
  current,other=moving,alternate
  while not stop.is_set():
   try:
    current.rename(other);current,other=other,current;counts[0]+=1
   except PermissionError:
    # Windows-backed bind mounts can deny rename while scanner holds a handle.
    # Retry the synthetic renamer; real scanner errors are not suppressed.
    time.sleep(.002)
   except BaseException as e:
    errors.append(dict(type=type(e).__name__,error=repr(e)));break
 thread=threading.Thread(target=mover);thread.start()
 try:
  for i in range(2500):
   assert directory_bytes(race)>=7
   if i%500==0:print(json.dumps(dict(scans=i,renames=counts[0])),flush=True)
 finally:stop.set();thread.join(timeout=10)
 assert not thread.is_alive() and not errors,dict(thread_alive=thread.is_alive(),errors=errors,renames=counts[0])
 assert counts[0]>0
 checks['real_concurrent_rename_2500_scans']=dict(passed=True,renames=counts[0])
 old=[]
 for name in ['run_sy_forecast_seed_extension_093.py','manage_sy_forecast_seeds1_7_093.py','run_sy_forecast_seed_extension_094.py','manage_sy_forecast_scheduler_repair_094.py']:old.append(ROOT/'scripts'/name)
 for rel in ['results/sy_forecast_seeds1_7_093_20261022/FAILED.json','results/sy_forecast_seeds1_7_093_20261022/seed1/FAILED.json','results/sy_forecast_seeds1_7_093_20261022/control_094/FAILED.json','results/sy_forecast_seed0_100k_091_20261022/forecast_seed0_ckpt100000.zip','results/sy_forecast_seed0_100k_091_20261022/result.json']:old.append(ROOT/rel)
 old+=list((ROOT/'results/sy_forecast_seeds1_7_093_20261022/seed1').glob('*.zip'))
 zips=[]
 for p in old:
  if p.suffix=='.zip':
   with zipfile.ZipFile(p) as z:assert z.testzip() is None
   zips.append(str(p.relative_to(ROOT)))
 (OUT/'old_protected_sha256.json').write_text(json.dumps({str(p.relative_to(ROOT)):digest(p) for p in old},indent=2))
 checks['existing_checkpoint_zip_integrity']=zips
 (OUT/'resume_assessment.json').write_text(json.dumps(dict(exact_resume_supported=False,last_recorded_steps=62784,last_checkpoint=50000,missing=['DSSAT live state','environment year RNG','global RNG states','unupdated rollout buffer'],decision='Restart from scratch in new095 directory; preserve old checkpoints'),indent=2))
 (OUT/'gates.json').write_text(json.dumps(dict(status='passed',checks=checks,seconds=time.monotonic()-started,no_simulation=True),indent=2))
 print((OUT/'gates.json').read_text())
except BaseException:
 import traceback
 (OUT/'FAILED_preflight.json').write_text(json.dumps(dict(traceback=traceback.format_exc(),renamer_errors=locals().get('errors',[]),renames=locals().get('counts',[])),indent=2));raise
