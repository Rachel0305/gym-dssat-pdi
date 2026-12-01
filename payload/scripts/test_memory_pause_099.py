"""Small process-level fault injection; no training and no DSSAT."""
from pathlib import Path
import json,os,signal,sys,time,threading
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forecast_memory_pause_099 import MemoryPause,paused_seconds
OUT=ROOT/'results/memory_pause_099_control_tests_20261023';OUT.mkdir(exist_ok=False)
telemetry=OUT/'telemetry.json'
def memory(mib):
    temp=OUT/'telemetry.tmp';temp.write_text(json.dumps(dict(updated_unix=time.time(),available_bytes=mib*1024**2)));os.replace(temp,telemetry)
def run():
    pause=MemoryPause(telemetry,OUT/'pause_test.json',stable_seconds=.1,poll_seconds=.02)
    counts=[]
    for _ in range(3):
        memory(100);signal.alarm(1)
        t=threading.Thread(target=lambda:(time.sleep(1.2),memory(3000)));t.start()
        start=time.monotonic();pause.checkpoint(lambda:counts.append('flushed'));signal.alarm(0);t.join()
        assert time.monotonic()-start>1.2
    assert counts==['flushed']*3 and pause.total>3.6
    assert abs(paused_seconds(OUT)-pause.total)<.01
    telemetry.write_text(json.dumps(dict(updated_unix=time.time()-121,available_bytes=4*1024**3)))
    assert pause.available() is None
    assert not json.loads(pause.state.read_text())['paused']
    result=dict(status='passed',forced_pauses=3,alarm_survives_pause_longer_than_alarm=True,flush_calls=3,stale_telemetry_detected=True,paused_seconds=pause.total,no_training=True)
    (OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
run()
