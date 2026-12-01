"""Small Windows host memory telemetry for097; no system settings changed."""
from pathlib import Path
import ctypes,csv,json,os,time,traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/four_site_forecast_102_20261023'
class MemoryStatus(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(n,ctypes.c_ulonglong) for n in ['total_physical','available_physical','total_page_file','available_page_file','total_virtual','available_virtual','available_extended_virtual']]]
def dump(obj):
    p=OUT/'host_memory.json';tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');os.replace(tmp,p)
def main():
    assert os.name=='nt'
    started=time.monotonic();OUT.mkdir(exist_ok=True)
    with (OUT/'host_memory_history.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['unix_time','available_physical_mib','memory_load_percent'])
        while time.monotonic()-started<73*3600:
            status=MemoryStatus();status.length=ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):raise ctypes.WinError()
            now=time.time();obj=dict(updated_unix=now,pid=os.getpid(),available_bytes=status.available_physical,total_bytes=status.total_physical,load_percent=status.load)
            dump(obj);w.writerow([now,status.available_physical/1024**2,status.load]);f.flush()
            state=OUT/'queue_status.json'
            if state.exists() and json.loads(state.read_text())['status'] in ['completed','failed']:return
            time.sleep(15)
if __name__=='__main__':
    try:main()
    except BaseException:
        (OUT/'HOST_MONITOR_FAILED.json').write_text(json.dumps(dict(error=traceback.format_exc()),indent=2),encoding='utf-8');raise
