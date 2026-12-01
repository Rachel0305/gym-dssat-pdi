from pathlib import Path
import sys,json,hashlib
R=Path(__file__).resolve().parents[1]
m=json.loads((R/'benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json').read_text())
assert hashlib.sha256((R/m['corrected_weather']).read_bytes()).hexdigest()==m['corrected_weather_sha256']
s=(R/'scripts/replay_four_stage_worker_20261129.py').read_text()
s=s.replace("if row.site=='FQ':years=[y for y in years if y!=2018]","assert row.site=='FQ';years=[2018]")
s=s.replace("code=code.replace('cache=cached(method,site,seed,step,year)','cache=None')", "code=code.replace('cache=cached(method,site,seed,step,year)','cache=None')\ncode=code.replace('pd.DataFrame(seasons).to_csv(dest/\"seasons.csv\",index=False)','pd.DataFrame(seasons).to_csv(dest/\"corrected2018_seasons.csv\",index=False)')")
anchor="code=code.replace('def configure(site,dest):'"
pos=s.index(anchor)
patch="code=code.replace('    engine.patch_base_module(dest,dest/\"record.md\",0,[])', '    engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT=root/'+repr(m['corrected_root'])+'\\n    engine.patch_base_module(dest,dest/\"record.md\",0,[])')\n"
s=s[:pos]+patch+s[pos:]
exec(compile(s,'fq2018_corrected_worker','exec'),dict(__file__=str(R/'scripts/replay_four_stage_worker_20261129.py'),__name__='__main__',m=m))
