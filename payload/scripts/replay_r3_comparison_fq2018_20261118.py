import hashlib
import json
from pathlib import Path
import pandas as pd

root = Path.cwd()
output = root / "results/r3_baseline_comparison_20261115/etcp_replay_20261118"
output.mkdir(parents=True, exist_ok=True)
manifest = json.loads((root / "benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json").read_text())
assert hashlib.sha256((root / manifest["corrected_weather"]).read_bytes()).hexdigest() == manifest["corrected_weather_sha256"]
rows = []
site = "FQ"
for method, experiment, count in (
    ("PPO", "five_site_literature_maskableppo", 3),
    ("A2C", "five_site_masked_a2c_8seed", 8),
):
    for seed in range(count):
        run = root / "experiments" / experiment / "runs/FQ" / str(seed)
        pointer = json.loads((run / "latest.json").read_text(encoding="utf-8-sig"))
        assert pointer["step"] == 100080, run
        rows.append(dict(method=method, site=site, seed=seed, step=100080,
                         model=(run / pointer["folder"] / "checkpoint.zip").relative_to(root).as_posix()))
candidates = pd.DataFrame(rows)
source = root / "scripts/replay_five_site_balanced_checkpoints.py"
code = source.read_text(encoding="utf-8-sig")
code = code.replace('out=root/"results/five_site_selected_policy_comparison"', 'out=output')
code = code.replace('pd.read_csv(out/(sys.argv[1] if len(sys.argv)>1 else "shortlist.csv"))', 'candidates')
code = code.replace('            env=batch.base.make_env', '''            if site == "FQ" and year == 2018:
                engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT = root / manifest["corrected_root"]
                station, config, env_config = configure(site, dest)
                engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT = root / manifest["corrected_root"]
                env_config = batch.direct_ppo.build_env_config(config,batch.build_selection(batch.load_split()))
            elif site == "FQ" and year == 2019:
                station,config,env_config=configure(site,dest)
            env=batch.base.make_env''')
code = code.replace("range(2014,2024)", "(2018,)").replace("cache=cached(method,site,seed,step,year)", "cache=None")
exec(compile(code, str(source), "exec"))

