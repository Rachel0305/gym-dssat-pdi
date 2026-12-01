from pathlib import Path
import ast,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
files={}
for name in ['run_four_site_forecast','manage_four_site_forecast','monitor_forecast_host_memory']:
    text=(ROOT/f'scripts/{name}_103.py').read_text(encoding='utf-8').replace('four_site_forecast_103','four_site_forecast_104')
    if name=='run_four_site_forecast':
        text=text.replace('    from sb3_contrib import MaskablePPO','    from ppo_optimization_logging_104 import LoggedMaskablePPO as MaskablePPO')
        text=text.replace("        assert model.observation_space.shape==(BASE_DIM+12,)","        model.set_optimization_log(OUT/'ppo_optimization_metrics.csv')\n        assert model.observation_space.shape==(BASE_DIM+12,)")
        text=text.replace("        dump('training_log_gate.json'", "        with (OUT/'ppo_optimization_metrics.csv').open() as f:metric_rows=list(csv.DictReader(f))\n        assert len(metric_rows)==ACTUAL//144\n        assert [int(r['timesteps']) for r in metric_rows]==list(range(144,ACTUAL+1,144))\n        assert int(metric_rows[-1]['n_updates'])==(ACTUAL//144)*5\n        dump('optimization_log_gate.json',dict(status='passed',rows=len(metric_rows),last_step=int(metric_rows[-1]['timesteps']),last_n_updates=int(metric_rows[-1]['n_updates']),entropy_definition='negative of SB3 entropy_loss'))\n        dump('training_log_gate.json'")
    if name=='manage_four_site_forecast':
        text=text.replace("\n    assert read(folder/'protected_files_check.json')['unchanged']", "\n    assert read(folder/'protected_files_check.json')['unchanged']\n    assert read(folder/'optimization_log_gate.json')['status']=='passed'")
    path=f'scripts/{name}_104.py';ast.parse(text)
    if (ROOT/path).exists():assert (ROOT/path).read_text(encoding='utf-8')==text,'Existing source differs'
    else:(ROOT/path).write_text(text,encoding='utf-8')
    files[path]=text
plan=json.loads((ROOT/'configs/four_site_forecast_103.json').read_text())
plan['output_root']='results/four_site_forecast_104_20261023'
plan['production_gate']='CLOSED_METRICS_QA'
for p in [*files,'src/ppo_optimization_logging_104.py']:plan['frozen_sha256'][p]=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
p=ROOT/'configs/four_site_forecast_104.json';assert not p.exists();p.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
print('104 built; formal gate closed until metrics QA passes')
