from pathlib import Path
import importlib.util,ctypes,threading,time,json
root=Path('.').resolve();spec=importlib.util.spec_from_file_location('monitor105',root/'scripts/monitor_forecast_host_memory_105.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
out=root/'results/monitor105_file_lock_test';out.mkdir(exist_ok=False);m.OUT=out;p=out/'host_memory.json';p.write_text('{}')
k=ctypes.windll.kernel32;k.CreateFileW.restype=ctypes.c_void_p
h=k.CreateFileW(str(p),0x80000000,0,None,3,0,None);assert h not in [None,ctypes.c_void_p(-1).value]
def release():time.sleep(1);k.CloseHandle(ctypes.c_void_p(h))
t=threading.Thread(target=release);t.start();start=time.monotonic();assert m.dump(dict(status='test',updated_unix=time.time()));t.join();elapsed=time.monotonic()-start;assert elapsed>=.9
assert json.loads(p.read_text())['status']=='test'
(out/'result.json').write_text(json.dumps(dict(status='passed',real_Windows_exclusive_file_lock=True,retried_without_exit=True,seconds=elapsed),indent=2));print((out/'result.json').read_text())
