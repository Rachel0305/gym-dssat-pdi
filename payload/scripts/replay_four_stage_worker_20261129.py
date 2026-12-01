"""One policy per process; season-level restart, no training."""
from pathlib import Path
import sys,json,inspect,gc
import pandas as pd
R=Path(__file__).resolve().parents[1];B=R/'results/all_models_best_checkpoint_three_sets_20261129'
table=pd.read_csv(B/'four_stage_candidates.csv',keep_default_na=False)
row=table.iloc[int(sys.argv[1])];years=list(map(int,sys.argv[2:])) or list(range(2014,2024))
if row.site=='FQ':years=[y for y in years if y!=2018]
candidates=pd.DataFrame([row]);source=R/'scripts/replay_five_site_balanced_checkpoints.py'
code=source.read_text(encoding='utf-8-sig')
code=code.replace('out=root/"results/five_site_selected_policy_comparison"',"out=root/'results/all_models_best_checkpoint_three_sets_20261129'")
code=code.replace('pd.read_csv(out/(sys.argv[1] if len(sys.argv)>1 else "shortlist.csv"))','candidates')
code=code.replace('dest=out/"replays"/site/method/f"{step}_{seed}"','dest=out/"replays"/row.policy_id')
code=code.replace('if (dest/"seasons.csv").exists():','if False:')
code=code.replace('for year in range(2014,2024):','for year in years:\n        station,config,env_config=configure(site,dest)')
code=code.replace('cache=cached(method,site,seed,step,year)','cache=None')
code=code.replace('        snap=dest/str(year)', '''        import time
        while True:
            available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
            if available>=2097152:break
            print('Waiting for 2 GiB available memory',flush=True);time.sleep(30)
        snap=dest/str(year)''')
code=code.replace('def configure(site,dest):','''daily_code=inspect.getsource(layout.daily_from_snapshot)
daily_code=daily_code.replace('w.merge(p, on=["doy", "das"], how="left").merge(s, on=["doy", "das"], how="left")','w.merge(p.drop(columns="das"), on="doy", how="left").merge(s.drop(columns="das"), on="doy", how="left")')
exec(daily_code,layout.__dict__)
def configure(site,dest):''')
code=code.replace('item=dict(site=site,method=method,seed=seed,step=step,year=year,','item=dict(policy_id=row.policy_id,regime=row.regime,stage=row.stage,site=site,method=method,seed=seed,step=step,year=year,')
exec(compile(code,str(source),'exec'),dict(globals(),root=R))
