"""Read-only capture of SB3 optimizer metrics; no RNG calls or model updates."""
import csv,json,os,math
from pathlib import Path

class OptimizerMetricWriter:
    def __init__(self,directory):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.path=self.directory/'optimization_metrics.jsonl'
        self.file=self.path.open('x',encoding='utf-8')
        self.last=None
    def capture(self,model,phase):
        values={}
        for key,value in model.logger.name_to_value.items():
            if key.startswith(('train/','rollout/','time/')):
                try:number=float(value)
                except (TypeError,ValueError):continue
                values[key]=number if math.isfinite(number) else None
        if not any(k.startswith('train/') for k in values):return
        identity=(int(model.num_timesteps),values.get('train/n_updates'))
        if identity==self.last:return
        row=dict(num_timesteps=int(model.num_timesteps),optimizer_updates=int(model._n_updates),phase=phase,metrics=values)
        self.file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');self.file.flush();self.last=identity
    def close(self):self.file.close()

def make_optimizer_logging_callback(directory):
    from stable_baselines3.common.callbacks import BaseCallback
    class OptimizerLoggingCallback(BaseCallback):
        def _on_training_start(self):self.writer=OptimizerMetricWriter(directory)
        def _on_rollout_start(self):self.writer.capture(self.model,'after_previous_rollout_update')
        def _on_step(self):return True
        def _on_training_end(self):
            try:self.writer.capture(self.model,'training_end')
            finally:self.writer.close()
    return OptimizerLoggingCallback()
