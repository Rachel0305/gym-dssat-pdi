"""Serial smoke -> actual interruption/resume equivalence -> 100K per site/arm."""
from pathlib import Path
import argparse, csv, json, os, signal, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from train_weather_ppo_20261104 import write


def main():
    import psutil, fcntl
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/weather_ppo_20261104_v2.json');a=p.parse_args()
    cfg=json.loads((ROOT/a.config).read_text());batch=ROOT/cfg['output_root'];batch.mkdir(parents=True,exist_ok=True)
    lock=(batch/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(batch/'queue_pid.json',dict(pid=os.getpid(),started=time.time()))
    runner=ROOT/'scripts/train_weather_ppo_20261104.py'

    def memory_ready():
        try:
            m=json.loads((batch/'host_memory.json').read_text())
            return time.time()-m['updated_unix']<90 and m['available_bytes']>=cfg['memory']['minimum_host_mib']*1024**2
        except (OSError,ValueError,KeyError):return False

    def run(site,arm,seed,phase,extra=()):
        while not memory_ready():
            write(batch/'queue_status.json',dict(status='waiting_for_host_memory',site=site,arm=arm,phase=phase,minimum_mib=cfg['memory']['minimum_host_mib']))
            time.sleep(5)
        log=batch/'logs'/f'{site}_{arm}_seed{seed}_{phase}_{time.time_ns()}.log';log.parent.mkdir(exist_ok=True)
        command=[sys.executable,str(runner),'--config',a.config,'--site',site,'--arm',arm,'--seed',str(seed),'--phase',phase,*extra]
        with log.open('x') as f:
            child=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while child.poll() is None:
                    rss=0
                    try:
                        tree=[psutil.Process(child.pid),*psutil.Process(child.pid).children(recursive=True)]
                        for q in tree:
                            try:rss+=q.memory_info().rss
                            except psutil.Error:pass
                    except psutil.Error:pass
                    write(batch/'queue_status.json',dict(status='running',site=site,arm=arm,seed=seed,phase=phase,pid=child.pid,rss_mib=rss/1024**2,log=str(log.relative_to(ROOT)),updated=time.time()))
                    if rss>cfg['memory']['worker_rss_limit_mib']*1024**2:
                        raise RuntimeError(f'Owned worker RSS exceeded limit: {rss/1024**2:.1f} MiB')
                    time.sleep(3)
                assert child.returncode==0,f'Worker failed ({child.returncode}); inspect {log}'
            finally:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()

    try:
        for site in cfg['site_order']:
            for arm in cfg['arms']:
                for seed in cfg['seeds']:
                    base=batch/'runs'/site/arm/f'seed{seed}'
                    def finished(phase):
                        path=base/phase/'result.json'
                        return path.exists() and json.loads(path.read_text()).get('status')=='completed'
                    if not finished('smoke'):run(site,arm,seed,'smoke')
                    gate=base/'recovery_equivalence.json'
                    if not gate.exists():
                        folder=base/'recovery_test'
                        if not (folder/'latest_recovery.json').exists():
                            run(site,arm,seed,'recovery_test',['--stop-after',str(cfg['ppo']['n_steps'])])
                        if not finished('recovery_test'):run(site,arm,seed,'recovery_test',['--resume'])
                        subprocess.run([sys.executable,str(ROOT/'scripts/verify_weather_ppo_recovery_20261104.py'),str(base)],check=True)
                    if not finished('formal'):
                        extra=['--resume'] if (base/'formal/latest_recovery.json').exists() else []
                        run(site,arm,seed,'formal',extra)
                    if not (base/'formal/evaluation/result.json').exists():
                        run(site,arm,seed,'formal',['--evaluate'])
        write(batch/'queue_status.json',dict(status='completed',updated=time.time()))
    except BaseException as e:
        write(batch/'queue_status.json',dict(status='failed',error=repr(e),updated=time.time()))
        raise


if __name__=='__main__':main()
