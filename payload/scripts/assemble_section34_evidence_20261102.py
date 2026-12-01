"""Read-only Section 3.4 evidence audit; standard library, no simulation."""
from pathlib import Path
import csv, json, hashlib, statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/section34_evidence_20261102'
if OUT.exists():
    raise SystemExit('Output exists; preserve it and select a new output directory.')
OUT.mkdir()
sources = {}
def read(rel):
    p = ROOT / rel
    sources[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def save(name, rows):
    with (OUT / (name+'.csv')).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    keys = list(rows[0])
    lines = ['|'+'|'.join(keys)+'|', '|'+'|'.join(['---']*len(keys))+'|']
    lines += ['|'+'|'.join(str(r[k]) for k in keys)+'|' for r in rows]
    (OUT / (name+'.md')).write_text('\n'.join(lines)+'\n', encoding='utf-8')
def flag(row, key):
    assert row[key] in ('True','False'), (key,row[key])
    return row[key] == 'True'

base = 'results/all_seed_diagnosis_075_20261029_attempt02/'
rows = read(base+'all_120_seed_diagnosis.csv')
policies = read('results/three_route_results_126_20261027/policy_120.csv')
key = lambda r:(r['site'],r['regime'],int(r['seed']))
assert len(rows)==len(policies)==120 and len({key(r) for r in rows})==120
index = {key(r):r for r in policies}
for r in rows:
    q=index[key(r)]
    for k in ('grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','reference_yield','reference_I','reference_N'):
        assert abs(float(r[k])-float(q[k])) < 1e-7, (key(r),k)
    y,i,n = (float(r[k]) for k in ('grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha'))
    ry,ri,rn = (float(r[k]) for k in ('reference_yield','reference_I','reference_N'))
    n1=y>=.95*ry
    n2=n1 and i<=ri and n<=rn
    n3=n2 and float(r['small_15mm_fraction'])<=2/3 and float(r['frequency_ratio_expert'])<=1.5
    saving=n2 and (i<=.9*ri or n<=.9*rn)
    for k,v in [('N1',n1),('N2',n2),('N3',n3),('saving',saving),('gain',y>=1.01*ry)]:
        assert flag(r,k)==v, (key(r),k)

groups=[]
for site in ['SY','HL','LC','YC','FQ']:
    for route in ['historical','augmented','forecast']:
        rr=[r for r in rows if r['site']==site and r['regime']==route]
        assert len(rr)==8
        yy=[float(r['grain_yield_kg_ha']) for r in rr]
        groups.append(dict(site=site,route=route,n=8,mean_yield=round(statistics.mean(yy),2),seed_yield_SD=round(statistics.stdev(yy),2),below_yield_floor=sum(not flag(r,'N1') for r in rr),resource_excess=sum(float(r['total_irrigation_mm'])>float(r['reference_I']) or float(r['total_n_kg_ha'])>float(r['reference_N']) for r in rr),small_irrigation_excess=sum(float(r['small_15mm_fraction'])>2/3 for r in rr),frequency_excess=sum(float(r['frequency_ratio_expert'])>1.5 for r in rr),fixed_schedule=sum(flag(r,'fixed_full_sequence') for r in rr),N3=sum(flag(r,'N3') for r in rr),saving=sum(flag(r,'saving') for r in rr)))
save('table34_seed_and_behavior',groups)
save('all_120_verified_policies',rows)
scale=read(base+'route_vs_seed_scale_30.csv')
save('tableS34_route_vs_seed_scale',scale)
decomp=read(base+'seed_year_SS_decomposition_45.csv')
assert all(abs(sum(float(r[k]) for k in ['seed_fraction','year_fraction','interaction_fraction'])-1)<1e-8 for r in decomp)
save('tableS34_variation_decomposition',decomp)
replay='results/five_site_actor_critic_072_20261029_attempt02/'
pairs=read(replay+'paired_MC_results.csv')
summary=read(replay+'site_mechanism_summary_final_073.csv')
assert len(pairs)==15 and len(summary)==5
for r in summary:
    vals=[float(p['delta_MC_return']) for p in pairs if p['site']==r['site']]
    assert len(vals)==3
    for field,value in [('mean_delta_MC_return',statistics.mean(vals)),('min_delta_MC_return',min(vals)),('max_delta_MC_return',max(vals))]:
        assert abs(float(r[field])-value)<1e-10
save('table34_local_action_probe',summary)
save('tableS34_all_paired_replays',pairs)
verification=dict(policies=120,groups=15,paired_replays=15,probe_sites=5,source_endpoint_agreement=True,thresholds_recomputed=True,decomposition_closure=True,probe_statistics_recomputed=True,new_training_runs=0,new_DSSAT_runs=0)
(OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
sources[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'source_sha256.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
print(json.dumps(verification))
