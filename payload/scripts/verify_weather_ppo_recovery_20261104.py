"""Isolated comparison process, releases Torch RAM after comparison."""
from pathlib import Path
import json,sys
import torch
from sb3_contrib import MaskablePPO
base=Path(sys.argv[1]);folder=base/'recovery_test'
x=MaskablePPO.load(base/'smoke/final_model.zip',device='cpu')
y=MaskablePPO.load(folder/'final_model.zip',device='cpu')
assert x.num_timesteps==y.num_timesteps
assert all(torch.equal(v,y.policy.state_dict()[k]) for k,v in x.policy.state_dict().items()),'Recovery parameter mismatch'
def transitions(path):
    with path.open() as f:
        return [(v['year'],v['variant'],v['action'],v['reward']) for line in f for v in [json.loads(line)]]
assert transitions(base/'smoke/training_steps.jsonl')==transitions(folder/'training_steps.jsonl'),'Recovery trajectory mismatch'
(base/'recovery_equivalence.json').write_text(json.dumps(dict(status='passed',steps=x.num_timesteps,parameters_bitwise_equal=True,actions_rewards_weather_equal=True)))
