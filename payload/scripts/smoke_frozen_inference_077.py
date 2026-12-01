"""32-state CPU smoke before resuming archived-state inference."""
from pathlib import Path
import io,json,zipfile,hashlib,traceback
import psutil

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy_frozen_forecast_diagnostic_077_20261022/smoke';OUT.mkdir(parents=True,exist_ok=False)
try:
    assert psutil.virtual_memory().available/1024**2>=700,'Available memory below startup gate'
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import numpy as np
    model=ROOT/'benchmark_results/143E2_sya_originIC_dual_branch_weather_reader_5k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt5000.zip'
    states=json.loads((ROOT/'benchmark_results/143E2_sya_dual_branch_weather_reader_5k_validation/143E2_5k_state_trace.json').read_text(encoding='utf-8-sig'))[:32]
    with zipfile.ZipFile(model) as z:s=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
    base=torch.tensor([r['base_obs'] for r in states],dtype=torch.float32);fc=torch.tensor([r['real_forecast'] for r in states],dtype=torch.float32);mask=torch.tensor([r['mask'] for r in states],dtype=torch.bool)
    def calc(weather):
        with torch.inference_mode():
            def enc(x,p):
                h=F.linear(x,s[p+'.0.weight'],s[p+'.0.bias'])
                return torch.tanh(F.layer_norm(h,(h.shape[1],),s[p+'.1.weight'],s[p+'.1.bias'],1e-5))
            x=torch.cat([enc(base,'pi_features_extractor.base_encoder'),enc(weather,'pi_features_extractor.weather_encoder')],dim=1)
            for k in ['0','2']:x=torch.tanh(F.linear(x,s['mlp_extractor.policy_net.'+k+'.weight'],s['mlp_extractor.policy_net.'+k+'.bias']))
            logits=F.linear(x,s['action_net.weight'],s['action_net.bias'])
            return torch.softmax(torch.where(mask,logits,torch.full_like(logits,-1e8)),dim=1).numpy()
    real=calc(fc);alternate=calc(torch.roll(fc,1,dims=0))
    expected=((alternate-real)*np.repeat([0.,15.,30.,45.],4)[None,:]).sum(axis=1)
    assert np.isfinite(expected).all() and real.argmax(axis=1).tolist()==[r['actual_action'] for r in states]
    assert np.allclose(real.sum(axis=1),1)
    rss=psutil.Process().memory_info().rss/1024**2;available=psutil.virtual_memory().available/1024**2
    assert rss<=512 and available>=350,'Resource gate failed'
    result=dict(status='passed',rows=32,actions_reproduced=32,probability_and_expected_dose_calculation=True,rss_mb=rss,available_mb=available,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),training=False,simulation=False)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
except Exception as exc:
    (OUT/'FAILED.json').write_text(json.dumps({'error':str(exc),'traceback':traceback.format_exc()},indent=2),encoding='utf-8');raise
