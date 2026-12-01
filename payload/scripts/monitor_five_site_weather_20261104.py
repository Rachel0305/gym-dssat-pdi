"""Small Windows host memory telemetry for097; no system settings changed."""
from pathlib import Path
import ctypes,csv,json,os,time,traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/five_site_weather_ppo_20261104/runs/forecast'
class MemoryStatus(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(n,ctypes.c_ulonglong) for n in ['total_physical','available_physical','total_page_file','available_page_file','total_virtual','available_virtual','available_extended_virtual']]]
def dump(obj):
    p=OUT/'host_memory.json';tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8')
    for attempt in range(60):
        try:
            os.replace(tmp,p)
            return True
        except PermissionError:
            time.sleep(.25)
    with (OUT/'monitor_105_events.jsonl').open('a') as log:
        log.write(json.dumps(dict(event='replace_busy_retry_next_sample',unix=time.time(),pid=os.getpid()))+'\n')
    return False

def main():
    assert os.name=='nt'
    started=time.monotonic();OUT.mkdir(exist_ok=True)
    with (OUT/f'host_memory_history_105_{os.getpid()}.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['unix_time','available_physical_mib','memory_load_percent'])
        while time.monotonic()-started<73*3600:
            status=MemoryStatus();status.length=ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):raise ctypes.WinError()
            now=time.time();obj=dict(updated_unix=now,pid=os.getpid(),available_bytes=status.available_physical,total_bytes=status.total_physical,load_percent=status.load)
            
            try:
                import psutil
                records=[]
                for proc in psutil.process_iter(['pid','name','memory_info','create_time']):
                    info=proc.info;mem=info.get('memory_info')
                    if mem:records.append(dict(pid=info['pid'],name=info['name'],created=info['create_time'],rss_bytes=mem.rss,private_bytes=getattr(mem,'private',0)))
                obj['top_processes']=sorted(records,key=lambda v:v['rss_bytes'],reverse=True)[:10]
            except Exception as error:obj['process_sampling_error']=type(error).__name__
            obj['commit_used_bytes']=status.total_page_file-status.available_page_file
            if not dump(obj):continue
            (OUT/'HOST_MONITOR_REPLACEMENT_105.json').write_text(json.dumps(dict(status='healthy',pid=os.getpid(),updated_unix=time.time(),supersedes='104 monitor PermissionError; old failure retained')),encoding='utf-8')
            w.writerow([now,status.available_physical/1024**2,status.load]);f.flush()
            state=OUT/'queue_status.json'
            try:
                if state.exists() and json.loads(state.read_text())['status'] in ['completed','failed']:return
            except (OSError,ValueError,KeyError):pass
            time.sleep(15)
if __name__=='__main__':
    try:main()
    except BaseException:
        (OUT/'HOST_MONITOR_FAILED.json').write_text(json.dumps(dict(error=traceback.format_exc()),indent=2),encoding='utf-8');raise
