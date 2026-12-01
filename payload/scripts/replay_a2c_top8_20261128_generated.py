from pathlib import Path
import pandas as pd
import json
root=Path.cwd()
out=root/'results/top8_all_four_three_sets_20261128'
out.mkdir(exist_ok=True)
candidates=pd.read_csv(root/'results/a2c_top8_yield_aligned_20261128/selected_top8.csv').rename(columns={'checkpoint':'step','model_path':'model'})
candidates.to_csv(out/'a2c_selected_models.csv',index=False)
source=root/'scripts/replay_five_site_balanced_checkpoints.py'
code=source.read_text(encoding='utf-8-sig')
code=code.replace('out=root/"results/five_site_selected_policy_comparison"',"out=root/'results/top8_all_four_three_sets_20261128'")
code=code.replace('pd.read_csv(out/(sys.argv[1] if len(sys.argv)>1 else "shortlist.csv"))','candidates')
code=code.replace('cache=cached(method,site,seed,step,year)', 'cache=None if site=="FQ" and year==2018 else cached(method,site,seed,step,year)')
code=code.replace('for year in range(2014,2024):','for year in range(2014,2024):\n        station,config,env_config=configure(site,dest)')
code=code.replace('    engine.patch_base_module(dest,dest/"record.md",0,[])', '''    if site=='FQ' and globals().get('year')==2018:
        manifest=json.loads((root/'benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json').read_text())
        engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT=root/manifest['corrected_root']
    engine.patch_base_module(dest,dest/"record.md",0,[])''')
code=code.replace('def configure(site,dest):', '''import inspect
daily_code=inspect.getsource(layout.daily_from_snapshot)
daily_code=daily_code.replace('w.merge(p, on=["doy", "das"], how="left").merge(s, on=["doy", "das"], how="left")','w.merge(p.drop(columns="das"), on="doy", how="left").merge(s.drop(columns="das"), on="doy", how="left")')
exec(daily_code,layout.__dict__)
def configure(site,dest):''')
code=code.replace('    for year in range(2014,2024):','''    for year in range(2014,2024):
        import time
        while True:
            mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
            if int(mem['MemAvailable'].split()[0])>=1048576:break
            print('Waiting for memory',flush=True);time.sleep(30)''')
exec(compile(code,str(source),'exec'))
