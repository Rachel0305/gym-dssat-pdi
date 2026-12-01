"""Open a fresh production queue only after099/101/102 evidence passes."""
from pathlib import Path
import json,ast,hashlib
ROOT=Path(__file__).resolve().parents[1]
gates=['results/hl_pause_equivalence_099_20261023/result.json','results/hl_recovery_101_20261023/result.json','results/pause_supervisors_102_tests_20261023/result.json','results/four_site_forecast_102_20261023/qa_result.json']
for p in gates:assert json.loads((ROOT/p).read_text())['status']=='passed',p
files={}
for name in ['run_four_site_forecast','manage_four_site_forecast','monitor_forecast_host_memory']:
    p=f'scripts/{name}_103.py'
    s=(ROOT/f'scripts/{name}_102.py').read_text(encoding='utf-8').replace('four_site_forecast_102','four_site_forecast_103')
    if name=='manage_four_site_forecast':
        s=s.replace("    assert PLAN.get('production_gate')=='OPEN_VERIFIED','Production gate is closed; do not start formal work'", "    assert PLAN.get('production_gate')=='OPEN_VERIFIED','Production gate closed'\n    for gate in PLAN['gate_evidence']:assert read(ROOT/gate)['status']=='passed',gate")
    if name=='monitor_forecast_host_memory':
        s=s.replace("dump(obj);w.writerow", "\n            try:\n                import psutil\n                records=[]\n                for proc in psutil.process_iter(['pid','name','memory_info','create_time']):\n                    info=proc.info;mem=info.get('memory_info')\n                    if mem:records.append(dict(pid=info['pid'],name=info['name'],created=info['create_time'],rss_bytes=mem.rss,private_bytes=getattr(mem,'private',0)))\n                obj['top_processes']=sorted(records,key=lambda v:v['rss_bytes'],reverse=True)[:10]\n            except Exception as error:obj['process_sampling_error']=type(error).__name__\n            obj['commit_used_bytes']=status.total_page_file-status.available_page_file\n            dump(obj);w.writerow")
    ast.parse(s);assert not (ROOT/p).exists();(ROOT/p).write_text(s,encoding='utf-8');files[p]=s
plan=json.loads((ROOT/'configs/four_site_forecast_102.json').read_text())
plan.update(output_root='results/four_site_forecast_103_20261023',production_gate='OPEN_VERIFIED',gate_evidence=gates)
plan['memory_tolerance']=dict(start_minimum_mib=3072,start_stable_seconds=300,pause_below_mib=1024,resume_minimum_mib=2048,resume_stable_seconds=60,host_pressure_kills_worker=False,recovery_bundle_interval_steps=1008,automatic_crash_retry=False)
for p in [*files,*gates]:plan['frozen_sha256'][p]=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
p=ROOT/'configs/four_site_forecast_103.json';assert not p.exists();p.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
out=ROOT/plan['output_root'];out.mkdir(exist_ok=False)
(out/'preparation.json').write_text(json.dumps(dict(status='validated_queue_prepared',gates=gates,formal_training_launched=False,memory_tolerance=plan['memory_tolerance']),indent=2))
print('103 ready; no process started by preparation')
