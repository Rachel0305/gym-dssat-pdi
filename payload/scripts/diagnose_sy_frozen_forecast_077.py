"""CPU tensor-only frozen inference on archived states; no simulator or training."""
from pathlib import Path
import json,hashlib,io,zipfile,gc,traceback
import psutil

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy_frozen_forecast_diagnostic_077_20261022/full';OUT.mkdir(exist_ok=False)
sources={};resources=[];PROC=psutil.Process()
def stamp(stage):
    rss=PROC.memory_info().rss/1024**2;avail=psutil.virtual_memory().available/1024**2
    resources.append(dict(stage=stage,rss_mb=rss,available_mb=avail))
    if rss>512 or avail<350:raise MemoryError(f'Resource stop: rss={rss:.1f}MB, available={avail:.1f}MB')
def safe(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p;p=p.resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Outside project')
    return p
def sha(p):
    p=safe(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(262144),b''):h.update(v)
    result=h.hexdigest();sources[p.relative_to(ROOT).as_posix()]=result;return result
def read(p):
    p=safe(p);sha(p)
    if p.suffix=='.csv':return pd.read_csv(p)
    return json.loads(p.read_text(encoding='utf-8-sig'))
def save(d,n):pd.DataFrame(d).to_csv(OUT/(n+'.csv'),index=False,encoding='utf-8-sig')

def main():
    global np,pd
    if psutil.virtual_memory().available/1024**2<700:raise MemoryError('Startup requires at least 700MB available RAM')
    stamp('before_torch')
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import numpy as np
    import pandas as pd
    stamp('torch_imported')
    tracepath='benchmark_results/143E2_sya_dual_branch_weather_reader_5k_validation/143E2_5k_state_trace.json'
    trace=read(tracepath);states=pd.DataFrame(trace);old=read('benchmark_results/143E2_sya_dual_branch_weather_reader_5k_validation/143E2_5k_validation_summary.json')
    assert len(states)==1381 and not states.duplicated(['year','step']).any()
    base=np.array(states.base_obs.tolist(),dtype=np.float32);real=np.array(states.real_forecast.tolist(),dtype=np.float32);mask=np.array(states['mask'].tolist(),dtype=bool)
    assert base.shape==(1381,25) and real.shape==(1381,12) and mask.shape==(1381,16)
    assert np.isfinite(base).all() and np.isfinite(real).all() and mask.sum(axis=1).min()>=1
    iv=np.repeat(np.array([0,15,30,45]),4);nv=np.tile(np.array([0,40,80,120]),4)
    actual=states.actual_action.to_numpy(dtype=int)
    assert mask[np.arange(len(mask)),actual].all()
    assert np.allclose(iv[actual],states.real_i) and np.allclose(nv[actual],states.real_n)
    legal=mask.sum(axis=1)>1;post=states.dap.to_numpy()>1
    rng=np.random.default_rng(20261022);swapidx=[];shuffleidx=[];available=[]
    for i,row in states.iterrows():
        opts=states.index[states.step.eq(row.step)&states.year.ne(row.year)].to_numpy()
        if len(opts):
            opts=sorted(opts,key=lambda j:(int(states.loc[j,'year'])<=int(row.year),int(states.loc[j,'year'])))
            swapidx.append(opts[0]);shuffleidx.append(int(rng.choice(opts)));available.append(True)
        else:swapidx.append(i);shuffleidx.append(i);available.append(False)
    available=np.array(available);swapidx=np.array(swapidx);shuffleidx=np.array(shuffleidx)
    variants={'real':real,'swap_step':real[swapidx],'shuffled_step':real[shuffleidx],'zero_vector_ood':np.zeros_like(real)}
    roots={'forecast':'benchmark_results/143E2_sya_originIC_dual_branch_weather_reader_5k','zero_signal':'benchmark_results/152E3_sya_originIC_dual_branch_noforecast_control_5k_seed0'}
    static=[];man={};metadata={};modelpaths={}
    for branch,root in roots.items():
        prefix='143E2' if branch=='forecast' else '152E3';man[branch]=read(root+'/'+prefix+'_run_manifest.json')
        modelpaths[branch]=root+'/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt5000.zip';sha(modelpaths[branch])
        with zipfile.ZipFile(safe(modelpaths[branch])) as z:metadata[branch]=json.loads(z.read('data'))
        assert metadata[branch]['seed']==0 and metadata[branch]['num_timesteps']==5000
    for field in ['policy_architecture','actions','training','seed']:
        static.append(dict(component=field,equal=man['forecast']['config'].get(field)==man['zero_signal']['config'].get(field),scope='saved config'))
    for field in ['resolved_input_root','source_mzx','engine_train_years','engine_validation_years']:
        static.append(dict(component=field,equal=man['forecast']['preflight'].get(field)==man['zero_signal']['preflight'].get(field),scope='saved preflight'))
    yaml='configs/config_032_00_free_timing_stress_aware_ppo_dqn_smoke.yaml'
    yaml_hashes=[sha(root+'/'+yaml) for root in roots.values()];static.append(dict(component='archived_base_yaml_sha256',equal=yaml_hashes[0]==yaml_hashes[1],scope='base YAML only; runtime overrides not fully reconstructed'))
    for k in ['learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','clip_range','ent_coef','vf_coef','max_grad_norm']:
        x=metadata['forecast'].get(k);y=metadata['zero_signal'].get(k)
        if isinstance(x,(int,float,str,bool)) and isinstance(y,(int,float,str,bool)):static.append(dict(component='zip_metadata_'+k,equal=x==y,scope='plain model JSON'))
    save(static,'saved_contract_comparison');assert all(r['equal'] for r in static)

    def loadweights(p):
        with zipfile.ZipFile(safe(p)) as z:s=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
        for head in ['pi_features_extractor','vf_features_extractor']:
            for k,v in s.items():
                if k.startswith('features_extractor.'):
                    assert torch.equal(v,s[head+k[len('features_extractor'):]])
        assert s['action_net.weight'].shape==(16,64)
        return s
    def probs(s,fc):
        out=[]
        with torch.inference_mode():
            for start in range(0,len(base),32):
                b=torch.from_numpy(base[start:start+32]);w=torch.from_numpy(fc[start:start+32]);m=torch.from_numpy(mask[start:start+32])
                def enc(v,pref):
                    h=F.linear(v,s[pref+'.0.weight'],s[pref+'.0.bias'])
                    return torch.tanh(F.layer_norm(h,(h.shape[1],),s[pref+'.1.weight'],s[pref+'.1.bias'],1e-5))
                h=torch.cat([enc(b,'pi_features_extractor.base_encoder'),enc(w,'pi_features_extractor.weather_encoder')],dim=1)
                for layer in ['0','2']:h=torch.tanh(F.linear(h,s['mlp_extractor.policy_net.'+layer+'.weight'],s['mlp_extractor.policy_net.'+layer+'.bias']))
                logits=F.linear(h,s['action_net.weight'],s['action_net.bias']);logits=torch.where(m,logits,torch.full_like(logits,-1e8))
                out.append(torch.softmax(logits,dim=1).numpy())
                if start%256==0:stamp('inference_batch_'+str(start))
        return np.concatenate(out)

    s=loadweights(modelpaths['forecast']);stamp('forecast_weights_loaded');pr=probs(s,real);pred=pr.argmax(axis=1)
    consistency=states[['year','step','dap','actual_action']].copy();consistency['recomputed_action']=pred;consistency['match']=actual==pred;consistency['legal_action_count']=mask.sum(axis=1);save(consistency,'forward_reproduction_1381')
    assert np.array_equal(actual,pred),'Actor forward did not reproduce all archived real actions; stop diagnosis'
    baseline_probs=pr.copy();details=[];summary=[]
    selections={'all_records':np.ones(len(states),dtype=bool),'multiple_legal_actions':legal,'multiple_legal_actions_DAP_gt1':legal&post}
    for name,fc in variants.items():
        pv=pr if name=='real' else probs(s,fc);act=pv.argmax(axis=1);tv=np.abs(pv-pr).sum(axis=1)/2
        donor=swapidx if name=='swap_step' else shuffleidx if name=='shuffled_step' else np.arange(len(states))
        valid=available if name in ['swap_step','shuffled_step'] else np.ones(len(states),dtype=bool)
        # Avoid invoking a second BLAS/OpenMP runtime for these tiny reductions.
        ei=((pv-pr)*iv[None,:]).sum(axis=1);en=((pv-pr)*nv[None,:]).sum(axis=1)
        for i,row in states.iterrows():
            details.append(dict(model='forecast',variant=name,year=int(row.year),step=int(row.step),dap=int(row.dap),donor_year=int(states.iloc[donor[i]].year),donor_step=int(states.iloc[donor[i]].step),donor_available=bool(valid[i]),legal_action_count=int(mask[i].sum()),real_action=int(pred[i]),variant_action=int(act[i]),action_changed=bool(act[i]!=pred[i]),irrigation_changed=bool(iv[act[i]]!=iv[pred[i]]),nitrogen_changed=bool(nv[act[i]]!=nv[pred[i]]),TV=float(tv[i]),max_probability_change=float(np.abs(pv[i]-pr[i]).max()),expected_irrigation_delta_mm=float(ei[i]),expected_nitrogen_delta_kg_ha=float(en[i]),real_rain_next7_norm=float(real[i,2]),variant_rain_next7_norm=float(fc[i,2])))
        for label,sel in selections.items():
            sel=sel&valid;n=int(sel.sum())
            summary.append(dict(model='forecast',variant=name,denominator=label,n=n,action_changes=int((act[sel]!=pred[sel]).sum()),action_change_rate=float((act[sel]!=pred[sel]).mean()) if n else np.nan,irrigation_changes=int((iv[act[sel]]!=iv[pred[sel]]).sum()),nitrogen_changes=int((nv[act[sel]]!=nv[pred[sel]]).sum()),mean_TV=float(tv[sel].mean()) if n else np.nan,max_TV=float(tv[sel].max()) if n else np.nan,TV_gt_1e_6_count=int((tv[sel]>1e-6).sum()),mean_abs_expected_I_change=float(np.abs(ei[sel]).mean()) if n else np.nan,mean_abs_expected_N_change=float(np.abs(en[sel]).mean()) if n else np.nan))
    del s;gc.collect();stamp('forecast_weights_released')
    sz=loadweights(modelpaths['zero_signal']);pz=probs(sz,np.zeros_like(real));zact=pz.argmax(axis=1)
    zrows=states[['year','step','dap']].copy();zrows['E2_real_action']=pred;zrows['E3_zero_input_action']=zact;zrows['different_action_on_E2_state_bank']=pred!=zact;zrows['legal_action_count']=mask.sum(axis=1);save(zrows,'E3_on_E2_state_bank_diagnostic_only')
    del sz;gc.collect();stamp('zero_weights_released')
    det=pd.DataFrame(details);save(det,'forecast_sensitivity_by_state');save(summary,'forecast_sensitivity_summary')
    byyear=[]
    for (variant,year),g in det[det.donor_available&det.legal_action_count.gt(1)].groupby(['variant','year']):
        byyear.append(dict(variant=variant,year=year,n=len(g),action_changes=int(g.action_changed.sum()),action_change_rate=float(g.action_changed.mean()),mean_TV=float(g.TV.mean()),mean_abs_expected_I_delta=float(g.expected_irrigation_delta_mm.abs().mean())))
    save(byyear,'multiple_legal_actions_by_year')
    save(pd.DataFrame(det[det.variant.eq('real')][['year','step','dap','legal_action_count']]).groupby('year').agg(n=('step','size'),n_multiple_legal=('legal_action_count',lambda v:int(v.gt(1).sum()))).reset_index(),'state_denominators_by_year')
    endpoints=[]
    for branch,root in roots.items():
        prefix='143E2' if branch=='forecast' else '152E3';e=read(root+'/evaluation/'+prefix+'_checkpoint_validation_summary.csv');e=e[e.checkpoint_step.eq(5000)]
        endpoints.append(dict(branch=branch,checkpoint=5000,seed=0,n_years=len(e),yield_mean=float(e.final_grnwt.mean()),irrigation_mean=float(e.total_irrigation.mean()),nitrogen_mean=float(e.total_n.mean())))
    save(endpoints,'archived_native_rollout_endpoints_NOT_replayed')
    for f in ['src/run_142E2_sya_dual_branch_weather_reader_smoke2k.py','src/audit_111_112_sy_lc_rolling7d_counterfactual.py']:sha(f)
    metrics=pd.DataFrame(summary);selected=metrics[metrics.denominator.eq('multiple_legal_actions')&metrics.variant.isin(['swap_step','shuffled_step','zero_vector_ood'])]
    lines=['# SY冻结5K策略：天气信息响应诊断','', '## 一、执行结果','',f'在已保存的143E2/5K轨迹上重新计算1381次动作，{int((actual==pred).sum())}/1381与归档动作完全一致。使用CPU张量前向，未调用DSSAT、未收集新状态、未训练。主机无sb3_contrib，因此按已保存参数与源码重建actor；这一实现经全部真实动作重现验证。概率数值由该明确前向计算，不声称已与旧SB3概率逐项对照。','',f'全部记录{len(states)}，有至少两个合法动作的记录{int(legal.sum())}，其中DAP>1为{int((legal&post).sum())}。可跨年同step替换覆盖{int(available.sum())}/{len(states)}。原DAP在同年有重复，故按相同step且不同年份选择整个预报向量；新协议与旧按DAP替换协议不同，不直接比较变化率。','','## 二、有选择余地的状态：主诊断结果','','|替换方式|可解释状态数|动作改变数|改变比例|平均TV|概率改变>1e-6状态数|平均绝对期望灌溉变化 mm|','|---|---|---|---|---|---|---|']
    for r in selected.itertuples():lines.append(f'|{r.variant}|{r.n}|{r.action_changes}|{100*r.action_change_rate:.2f}%|{r.mean_TV:.6f}|{r.TV_gt_1e_6_count}|{r.mean_abs_expected_I_change:.4f}|')
    lines+=['','TV为mask后动作概率分布总变差，0表示相同，1为互不重叠；>1e-6只用于排除数值零，不是管理有效性标准。全零向量可能不属于真实天气分布，只是额外诊断，不等同重新训练无预报策略。单一合法动作的状态必然不改变动作，不能用来证明忽略天气；完整分母结果仍保留在CSV。','','## 三、零信号控制的正确解释','', '152E3按训练协议将天气分支始终置零；在同一E2访问状态库上计算了其决策，作为同结构决策比较。供体变化经置零后输入不变，不能把这种不变解释成模型自行学会忽略天气。该状态库不属于E3自身闭环轨迹，因此不能据此推断E3自然运行的产量或行为优劣；也不将预报向量直接注入未见过天气的控制策略来冒充公平比较。','','## 四、输入设置与历史收益线索','',f'核对保存的结构、动作、seed、步数、年份、输入根/MZX和基础YAML哈希，共{len(static)}项一致。它们支持归档对照一致性；基础YAML不是完整运行时覆盖，当前路径相同也不证明历史临时目录字节相同，仍不声称全运行时认证。','',f'原始5K归档：有预报均产{endpoints[0]["yield_mean"]:.2f}，零天气信号{endpoints[1]["yield_mean"]:.2f} kg/ha，差{endpoints[0]["yield_mean"]-endpoints[1]["yield_mean"]:+.2f} kg/ha；两边灌溉和施氮均240。本次没有重放端点，不作为新收益实验。','', '本轮还找到143E2同一5K旧确定性响应审计，而075仅列了2K审计：旧协议全1381状态swap改变25次（1.81%）、shuffle18次（1.30%）。本轮使用同step供体并按动作可选择性分母重算，还新增概率诊断，不把两协议当相同实验。','','## 五、可行性判断与下一步','', '若主结果存在非零响应，只能确认该冻结模型的天气输入会影响部分决策；不是这些变化有益、节水或提高重复收益的证据。若argmax不变但TV非零，说明概率受影响但当前确定性选择未变。真实供体与打乱供体的变化率高低不能替代闭环收益对照。','', '**本轮不批准直接扩展训练。** 下一步如继续，应限定SY这两个冻结5K模型，先把运行时输入/奖励/约束覆盖核实到可复放，再制定少量真实/置换预报的闭环回放计划。没有这样的对照，不能新增论文的预报收益结论。预报特征、网络和奖励本次均未改动；不扩seed、站点或100K。','', '## 六、范围与资源记录','', '仅1381条E2状态，整向量供体匹配维持已有特征内部关系，但交换其他年份天气仍是反事实、可能偏离当前作物状态的自然联合分布。DAP可能在出苗前后重复；日期字段来自旧记录，未据此重建天气，更不声称本轮重验未来信息时间泄漏。共享状态库不代表跨站或跨seed总体。单次CPU推理、单线程、每批32，峰值RSS和可用内存见resource_usage.csv。原始文件和权重未修改。']
    (OUT/'冻结预报诊断结果与下一步.md').write_text('\n'.join(lines),encoding='utf-8')
    summaryout=dict(status='completed_frozen_inference_no_simulator',rows=len(states),real_actions_reproduced=int((actual==pred).sum()),multiple_legal_states=int(legal.sum()),multiple_legal_DAP_gt1=int((legal&post).sum()),donor_coverage=int(available.sum()),saved_contract_components=len(static),static_components_match=True,forecast_sensitivity_multiple_legal=selected.to_dict(orient='records'),peak_rss_mb=max(r['rss_mb'] for r in resources),min_available_mb=min(r['available_mb'] for r in resources),training=False,simulation=False,model_files_modified=False,new_native_endpoint_evaluation=False,long_training_allowed=False,torch_version=torch.__version__)
    (OUT/'summary.json').write_text(json.dumps(summaryout,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summaryout,ensure_ascii=False),flush=True)

try:
    main()
except Exception as exc:
    (OUT/'FAILED.json').write_text(json.dumps({'error':str(exc),'traceback':traceback.format_exc(),'training':False,'simulation':False},ensure_ascii=False,indent=2),encoding='utf-8')
    raise
finally:
    save(resources,'resource_usage')
    sha(Path(__file__));sha('prompts/2026-10-22_077_resume_frozen_diagnostic.md')
    (OUT/'source_sha256.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
