from pathlib import Path
import os
root=Path(__file__).resolve().parents[1]
os.environ.update(FORECAST097_SITE='HL',FORECAST097_SEED='0',FORECAST097_SMOKE='1')
p=root/'scripts/run_four_site_forecast_097.py'
s=p.read_text().replace("assert np.asarray(obs).shape==(37,) and np.isfinite(obs).all()", "dump('observation_diagnostic.json',dict(shape=list(np.asarray(obs).shape),finite=bool(np.isfinite(obs).all()),obs=np.asarray(obs).tolist(),base_dim=env.base_observation_dim,state=env.unwrapped._state));env.close();raise RuntimeError('Diagnostic stop after snapshot')")
s=s.replace("OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')", "OUT=BATCH/'HL_observation_diagnostic';OUT.mkdir(exist_ok=False)")
g={'__file__':str(p),'__name__':'diagnostic097'}
exec(compile(s,str(p),'exec'),g)
g['worker']('memory_probe')
