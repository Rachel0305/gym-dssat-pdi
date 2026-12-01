from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ.update(FORECAST097_SITE='LC',FORECAST097_SEED='0',FORECAST097_SMOKE='0')
source=ROOT/'scripts/run_four_site_forecast_113.py';text=source.read_text()
old="OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')"
text=text.replace(old,"OUT=ROOT/'results/lc_terminal_fix_113_qa'")
text=text.replace("path=OUT/f'forecast_seed{SEED}_ckpt{step}.zip'","path=ROOT/'results/four_site_forecast_110_20261023/LC/seed0'/f'forecast_seed{SEED}_ckpt{step}.zip'")
text=text.replace("BATCH/'host_memory.json'","ROOT/'results/lc112_host.json'")
out=ROOT/'results/lc_terminal_fix_113_qa';out.mkdir(exist_ok=False)
(out/'executed_source.txt').write_text(text)
ns={'__file__':str(source),'__name__':'diagnostic112'}
exec(compile(text,str(source),'exec'),ns)
ns['worker']('eval_25000_2021')
