"""Lightweight097 control-plane checks. Never imports torch or calls DSSAT."""
from pathlib import Path
import ast,fcntl,importlib.util,json,os,subprocess,sys,time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/four_site_forecast_097_20261022/control_tests'

def main():
    OUT.mkdir(exist_ok=False)
    before=(ROOT/'results/sy_forecast_seeds1_7_095_20261022/batch_status.json').read_text()
    for rel in ['scripts/manage_four_site_forecast_097.py','scripts/run_four_site_forecast_097.py','scripts/prepare_four_site_forecast_097.py']:
        compile((ROOT/rel).read_text(),rel,'exec')
    spec=importlib.util.spec_from_file_location('queue097',ROOT/'scripts/manage_four_site_forecast_097.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.verify_frozen();m.resources()
    assert m.classify_dssat_threads(['dscsm048','ZMQbg/Reaper','ZMQbg/IO/0'])==(1,2)
    assert m.classify_dssat_threads(['dscsm048','dscsm048','ZMQbg/Reaper','ZMQbg/IO/0'])==(2,2)
    assert m.classify_dssat_threads(['dscsm048','unknown'])==(2,0)
    # A concurrent worker must be refused before Popen, even if no DSSAT is live yet.
    with patch.object(m,'host_memory',return_value=2*1024**3),patch.object(m,'active_simulations',return_value=[dict(pid=-1,name='other_worker')]),patch.object(m.subprocess,'Popen',side_effect=AssertionError('Popen must not be reached')) as popen:
        try:m.launch('HL',0,True)
        except AssertionError as e:assert 'Other simulator/worker active' in str(e)
        else:raise AssertionError('Concurrent task was accepted')
        assert not popen.called
    # Separate open file descriptions must not both acquire the same global lock.
    with (OUT/'test_queue.lock').open('a+') as a,(OUT/'test_queue.lock').open('a+') as b:
        fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise AssertionError('Duplicate queue lock accepted')
    # Exercise real owned-process termination while preserving an unrelated process.
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],env=env)
    owned=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],env=env)
    try:
        m.terminate_owned(owned.pid);owned.wait(timeout=5)
        assert unrelated.poll() is None,'Unrelated process was touched'
    finally:
        if owned.poll() is None:owned.terminate();owned.wait(timeout=5)
        unrelated.terminate();unrelated.wait(timeout=5)
    # Failed workers must propagate failure, not advance silently.
    class FailedChild:
        pid=-999
        returncode=7
        def poll(self):return 7
    actual_out=m.OUT;m.OUT=OUT/'synthetic_queue';m.OUT.mkdir()
    with patch.object(m,'host_memory',return_value=2*1024**3),patch.object(m,'active_simulations',return_value=[]),patch.object(m.subprocess,'Popen',return_value=FailedChild()):
        try:m.launch('HL',0,True)
        except AssertionError as e:assert 'Worker failed' in str(e)
        else:raise AssertionError('Worker failure was swallowed')
    assert (m.OUT/'HL/smoke_seed0_manager.log').exists()
    m.dump('queue_status.json',dict(status='running',completed_runs=[]))
    waited=[]
    with patch.object(m,'host_memory',side_effect=lambda:1024*1024**2 if len(waited)<2 else 2*1024**3),patch.object(m,'resources'),patch.object(m.time,'sleep',side_effect=lambda seconds:waited.append(seconds)),patch.object(m,'active_simulations',return_value=[dict(pid=-1,name='other_worker')]):
        try:m.launch('HL',0,True)
        except AssertionError as e:assert 'Other simulator/worker active' in str(e)
        else:raise AssertionError('Concurrent worker accepted after memory wait')
    assert waited==[30,30]
    assert json.loads((m.OUT/'queue_status.json').read_text())['status']=='site_smoke'
    m.dump('host_memory.json',dict(updated_unix=time.time()-121,available_bytes=2*1024**3))
    try:m.host_memory()
    except AssertionError as e:assert 'stale' in str(e)
    else:raise AssertionError('Stale telemetry accepted')
    # Completed single seed must yield10 main rows and remain an incomplete site.
    folder=m.OUT/'HL/seed0';folder.mkdir()
    def save(name,value):(folder/name).write_text(json.dumps(value))
    save('result.json',dict(status='completed_100k_and_40_evaluations'))
    save('protected_files_check.json',dict(unchanged=True))
    save('evaluation_summaries.json',[dict(checkpoint_step=s,year=y,yield_kg_ha=1000.,I=45.,N=40.,PFP_N=25.) for s in [25000,50000,75000,100000] for y in range(2014,2024)])
    save('baseline_replays.json',[dict(year=y,yield_kg_ha=900.,I=30.,N=40.,PFP_N=22.5) for y in range(2014,2024)])
    m.aggregate();summary=json.loads((m.OUT/'summary_partial.json').read_text())
    assert summary['completed_seed_runs']==1 and summary['seed_year_rows']==10
    assert summary['sites']['HL']['complete'] is False
    assert summary['sites']['HL']['metrics']['delta_yield_kg_ha']['mean']==100.
    m.OUT=actual_out
    after=(ROOT/'results/sy_forecast_seeds1_7_095_20261022/batch_status.json').read_text()
    result=dict(status='passed',compile=True,frozen_hashes=True,resource_gate=True,concurrent_worker_refused=True,exclusive_lock=True,owned_process_only_termination=True,worker_failure_propagates=True,incomplete_site_summary_correct=True,sy_status_before=json.loads(before),sy_status_after=json.loads(after),simulation_started=False,torch_imported='torch' in sys.modules)
    assert not result['torch_imported']
    (OUT/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':main()
