from pathlib import Path
import subprocess,sys,json,time,traceback
R=Path(__file__).resolve().parents[1];B=R/'results/all_models_best_checkpoint_three_sets_20261129'
try:
 for script in ['run_four_stage_queue_20261129.py','build_four_stage_best_figures_20261129.py']:
  with (B/(script+'.log')).open('a',encoding='utf-8') as f:subprocess.run([sys.executable,'-u',str(R/'scripts'/script)],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 (B/'pipeline_status.json').write_text(json.dumps(dict(status='complete',time=time.strftime('%Y-%m-%d %H:%M:%S')),indent=2))
except Exception:
 (B/'pipeline_status.json').write_text(json.dumps(dict(status='failed',error=traceback.format_exc(),time=time.strftime('%Y-%m-%d %H:%M:%S')),indent=2));raise
