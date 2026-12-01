"""Post-run verification and report; no simulator or training calls."""
from pathlib import Path
import sys,json,csv,zipfile,hashlib,time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/sy_forecast_action_date_smoke_087_20261022'

def load(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def dump(name,obj):
    p=OUT/name
    assert not p.exists(),f'Refusing overwrite:{p}'
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    import torch,numpy as np,psutil
    from sb3_contrib import MaskablePPO
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert load('protected_files_check.json')['unchanged']
    assert load('date_gate.json')['status']=='passed'
    assert load('smoke_gate.json')['status']=='passed_technical_only'
    path=OUT/'forecast_seed0_ckpt2000.zip'
    model=MaskablePPO.load(str(path),device='cpu')
    assert model.num_timesteps==2000 and model._n_updates==65
    # Real serialization roundtrip of this frozen loaded model; no new policy learning.
    roundtrip=OUT/'verification_roundtrip_ckpt2000.zip'
    assert not roundtrip.exists();model.save(str(roundtrip))
    again=MaskablePPO.load(str(roundtrip),device='cpu')
    assert all(torch.equal(v,again.policy.state_dict()[k]) for k,v in model.policy.state_dict().items())
    counted={}
    for year in [2014,2018,2023]:
        rows=[json.loads(line) for line in (OUT/f'smoke_eval{year}_steps.jsonl').open()]
        for row in rows:
            obs=np.asarray(row['obs'],dtype=np.float32);mask=np.asarray(row['mask'],dtype=bool)
            assert obs.shape==(37,) and mask.shape==(16,) and mask[row['action']]
            assert np.isfinite(obs).all()
            assert np.array_equal(obs[25:],np.asarray(row['supplied_forecast'],dtype=np.float32))
            for m in [model,again]:
                assert int(m.predict(obs,action_masks=mask,deterministic=True)[0])==row['action']
        counted[year]=len(rows)
    expected={2014:144,2018:129,2023:138};assert counted==expected
    with zipfile.ZipFile(OUT/'forecast_seed0_final2016.zip') as z:finaldata=json.loads(z.read('data'))
    assert finaldata['num_timesteps']==2016 and finaldata['_n_updates']==70
    date_resources=load('date_probe_resources.json');smoke_resources=load('smoke_resources.json')
    peak=max(r['rss_tree_mib'] for r in date_resources+smoke_resources)
    elapsed=date_resources[-1]['seconds']+smoke_resources[-1]['seconds']
    assert peak<768,'Observed run exceeded evaluation768MiB threshold'
    protected=load('protected_sha256_before.json')
    dump('postrun_verification.json',dict(status='passed',saved_checkpoint_steps=2000,saved_checkpoint_updates=65,final_training_steps=2016,final_training_updates=70,full_trajectory_save_load_roundtrip_actions_checked=sum(counted.values()),eval_steps=counted,protected_file_count=len(protected),protected_files_unchanged=True,training_and_probe_peak_tree_mib=peak,monitored_stage_seconds=elapsed,postrun_verifier_rss_mib=psutil.Process().memory_info().rss/1024**2,no_new_simulation_in_verifier=True,no_new_training_in_verifier=True))
    results=load('smoke_evaluation_results.json')
    table='\n'.join(f"| {r['year']} | {r['steps']} | {r['yield_kg_ha']:.4f} | {r['I']:.0f} | {r['N']:.0f} | {r['PFP_N']:.4f} |" for r in results)
    prompt=ROOT/'prompts/2026-10-22_087_sy_forecast_corrected_date_and_smoke.md'
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [prompt,Path(__file__),path,OUT/'forecast_seed0_final2016.zip',roundtrip]}
    dump('postrun_artifact_sha256.json',hashes)
    report=f'''# 087日期验证与2K技术smoke结果

已完成，技术门槛通过。仅SY seed0，未训练100K，未扩站/seed，未重训无预报组，未加气候态。执行prompt：prompts/2026-10-22_087_sy_forecast_corrected_date_and_smoke.md。

## 日期和物理执行证据

SY2014日期探针144步通过。原始yrdoy=D为动作日，原始天气与实际WTH的D−1日逐步一致；提供的12维未来摘要覆盖D..D+6，无重叠或漏日。首日2014-04-17请求I15/N40，SoilWat.OUT在2014年第107日IRRC=15mm，累计施氮状态也为40kg/ha；未来窗口为2014-04-17至04-23。不是085原先的D+1..D+7。每步分别保存决策前特征与执行后特征，二者不混比。

证据：action_date_evidence.csv、date_gate.json、date_probe2014_snapshot/dssat/SoilWat.OUT。观察wrapper为087副本→LateIrrigationReserveMaskWrapper→GymDssatWrapper→DssatPdi。

## 训练与技术评估

实际训练2016步；主要smoke模型为按原_on_step时点保存的2000步模型（65次epoch更新计数），2016步最终模型另存（70次）。37维输入、单分支MLP隐藏层[64,64]，无E2双分支/LayerNorm，参数14289。原始25维基础输入保持原尺度，12维天气采用E1固定缩放；无新VecNormalize。年份独立default_rng(0)抽样序列与旧046_10前缀一致，单活动年度环境，切换时关闭旧环境。

以下只是2K模型的技术运行输出，不是正式预报收益比较：

| 年份 | 步数 | 产量kg/ha | 灌溉mm | N kg/ha | PFP_N kg/kg |
|---|---:|---:|---:|---:|---:|
{table}

三年均正常终止；411个评估决策均通过合法动作、有限值、独立天气计算与时间检查。冻模型另做真实save→load roundtrip，参数完全一致，全部411个已记录状态的确定性动作保持一致；此核验没有新增模拟或训练。各年均用满240mm/240kg/ha，不据此宣称节水节氮或稳定预报收益。技术门槛不要求性能获胜或动作多样。

训练内部15次年度reset选择（不等同已完成15个episode）另见training_year_switch_log.csv。非训练完整episode共4个：1探针＋3评估；环境构造内部reset另计。训练模型未与100K基线作收益比较。

## 资源和保护

父监控器记录两阶段合计约{elapsed:.1f}秒，峰值进程树RSS约{peak:.1f}MiB；CPU单线程、串行，无OOM。后处理核验耗时另计。执行期监控探针768MiB、训练及其随后评估阶段1024MiB，实际全程峰值低于768MiB；每年评估还有180秒alarm。不能将配置写成三个评估各有独立768MiB父监控器。未来正式执行应拆分评估worker以独立实施上限。

受保护的{len(protected)}项源文件、基线模型与原始研究输入前后哈希一致。056/057、085、086、087副本及原WTH/数据/奖励/模型未被覆盖；所有新输出独立保存。本批无失败日志；历史084/086失败仍保留。087 runner源自086复制，未修改086。

## 边界与下一步

这证明修正后的日期和2K技术管线可以运行，不证明预报输入被有效利用、增产、节水或跨seed可靠。2014—2023仍是历史验证范围，不能称未触碰测试集。需要审阅本次证据和计算预算后，再由用户决定是否授权100K；本次明确在此停止。
'''
    p=OUT/'report_zh.md';assert not p.exists();p.write_text(report,encoding='utf-8')
    print(json.dumps(dict(status='verified',peak_mib=peak,seconds=elapsed,eval_steps=counted),ensure_ascii=False))

if __name__=='__main__':main()
