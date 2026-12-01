import json
from pathlib import Path
import pandas as pd

root=Path.cwd()
base=root/"results/five_site_selected_policy_comparison"
source=root/"scripts/replay_five_site_balanced_checkpoints.py"
code=source.read_text(encoding="utf-8-sig")
manifest=json.loads((root/"benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json").read_text())
code=code.replace('out=root/"results/five_site_selected_policy_comparison"','out=base/"multiseed_weather_closed"')
code=code.replace('pd.read_csv(out/(sys.argv[1] if len(sys.argv)>1 else "shortlist.csv"))','candidates')
code=code.replace('for year in range(2014,2024):','for year in ([2018] if method=="A2C" else range(2014,2024)):\n        station,config,env_config=configure(site,dest)')
code=code.replace('def configure(site,dest):','def configure(site,dest):')
code=code.replace('    engine.patch_base_module(dest,dest/"record.md",0,[])','    if site=="FQ" and globals().get("year")==2018:\n        engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT=root/manifest["corrected_root"]\n    engine.patch_base_module(dest,dest/"record.md",0,[])')
code=code.replace('cache=cached(method,site,seed,step,year)','cache=None')
records=[]
for method,folder in [("R3","five_site_masked_r3/runs/r3"),("A2C","five_site_masked_a2c_8seed/runs")]:
 for latest in (root/"experiments"/folder).glob("*/*/latest.json"):
  site=latest.parent.parent.name
  seed=int(latest.parent.name)
  meta=json.loads(latest.read_text(encoding="utf-8-sig"))
  if meta["step"]!=100080 or (method=="A2C" and (site!="FQ" or seed>=8)):
   continue
  records.append(dict(site=site,method=method,seed=seed,step=100080,
  model=(latest.parent/meta["folder"]/"checkpoint.zip").relative_to(root).as_posix()))
candidates=pd.DataFrame(records).sort_values(["site","method","seed"])
assert len(candidates)==23
exec(compile(code,str(source),"exec"))
