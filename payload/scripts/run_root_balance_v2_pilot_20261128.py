from pathlib import Path
import shutil
R=Path(__file__).resolve().parents[1]
old=R/'five_site_masked_r3_forecast/runs_root_balance_20261128/DQN/HL/smoke/control'
new=R/'five_site_masked_r3_forecast/runs_root_balance_v2_20261128/DQN/HL/smoke/control'
if not new.exists():
    new.mkdir(parents=True)
    for name in ['decisions.json','replay.ok']:
        shutil.copy2(old/name,new/name)
    validation=next(old.rglob('validation.csv'))
    target=new/validation.relative_to(old)
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(validation,target)
s=(R/'scripts/run_root_balance_pilot_20261128.py').read_text(encoding='utf-8-sig')
s=s.replace('forecast_root_balance_pilot_20261128','forecast_root_balance_v2_pilot_20261128').replace('runs_root_balance_20261128','runs_root_balance_v2_20261128').replace('local_root_balance_20261128.py','local_root_balance_v2_20261128.py')
exec(compile(s,'run_root_balance_v2','exec'),{'__file__':str(R/'scripts/run_root_balance_pilot_20261128.py'),'__name__':'__main__'})
