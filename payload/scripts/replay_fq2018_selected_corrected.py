import hashlib
import json
from pathlib import Path
import pandas as pd

root=Path.cwd()
output=root/"results/five_site_selected_policy_comparison/fq2018_corrected"
output.mkdir(parents=True,exist_ok=True)
manifest=json.loads((root/"benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json").read_text())
weather=root/manifest["corrected_weather"]
assert hashlib.sha256(weather.read_bytes()).hexdigest()==manifest["corrected_weather_sha256"]
source=root/"scripts/replay_five_site_balanced_checkpoints.py"
code=source.read_text(encoding="utf-8-sig")
code=code.replace('out=root/"results/five_site_selected_policy_comparison"','out=output')
code=code.replace('engine.patch_base_module(dest,dest/"record.md",0,[])','engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT=root/manifest["corrected_root"]\n    engine.patch_base_module(dest,dest/"record.md",0,[])')
code=code.replace('pd.read_csv(out/(sys.argv[1] if len(sys.argv)>1 else "shortlist.csv"))','candidates')
code=code.replace('range(2014,2024)','[2018]').replace('cache=cached(method,site,seed,step,year)','cache=None')
candidates=pd.read_csv(root/"results/five_site_selected_policy_comparison/case_policies_ten_year/ten_year_metrics.csv")
candidates=candidates[candidates.site.eq("FQ") & candidates.method.ne("DQN")]
candidate_models=pd.read_csv(root/"results/five_site_selected_policy_comparison/shortlist_sac_screen.csv")
candidates=candidates.merge(candidate_models[["site","method","seed","step","model"]],on=["site","method","seed","step"],validate="one_to_one",suffixes=("_old",""))
assert len(candidates)==4
exec(compile(code,str(source),"exec"))
