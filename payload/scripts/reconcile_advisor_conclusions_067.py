"""Reconcile the 066 readout with reviewer comments without rewriting fixed rules."""
from pathlib import Path
import hashlib,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];OLD=ROOT/'results/benefit_reliability_066_20261019';OUT=ROOT/'results/conclusion_reconciliation_067_20261019'
OUT.mkdir(exist_ok=False)
d=pd.read_csv(OLD/'primary_policy_table_80.csv');rows=[]
for site in ['SY','LC','YC','HL','FQ']:
 q=d[d.site.eq(site)];y=q.yield_delta_pct.ge(-5-1e-8);i=y&q.no_input_increase;op=i&~q.small_share_above_two_thirds&~q.frequency_above_1p5_expert
 rows.append(dict(site=site,N1_yield_ge_95pct=int(y.sum()),N2_neither_input_increased=int(i.sum()),N3_no_small_or_frequency_flag=int(op.sum()),fixed_sequences_among_N3=int((op&q.fixed_full_sequence).sum())))
pd.DataFrame(rows).to_csv(OUT/'yield_only_start_descriptive_funnel.csv',index=False,encoding='utf-8-sig')
c=pd.read_csv(OLD/'core_table_primary_10.csv');c.to_csv(OUT/'seed_repeatability_existing_rules.csv',index=False,encoding='utf-8-sig')
a=pd.read_csv(ROOT/'results/advisor_evidence_065_20261018_attempt02/annual_800_with_expert.csv');a[(a.site=='HL')&(a.regime=='historical')&(a.seed==6)][['year','yield_delta_expert','yield_pct_expert']].to_csv(OUT/'HL_historical_seed6_yearly_differences.csv',index=False,encoding='utf-8-sig')
note={'scope':'Correct interpretation and add yield-only-start descriptive funnel; do not rewrite 066 fixed definitions. Fixed schedules are annotations in this supplementary funnel, not exclusion criteria. No acceptance probability or deployment claim.','previous_43_31_12':'Nested mathematically, but starts from a resource-conditioned union, not yield alone; old interpretation was too strong.','new_51_31_19':'Yield floor only, then neither input increased, then no small-dose/frequency marker. Seven of the nineteen are fixed schedules; retained and annotated.','no_training':True,'no_simulation':True}
(OUT/'interpretation_changes.json').write_text(json.dumps(note,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'input_sha256.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [OLD/'primary_policy_table_80.csv',OLD/'core_table_primary_10.csv',ROOT/'results/advisor_evidence_065_20261018_attempt02/annual_800_with_expert.csv']},indent=2),encoding='utf-8')
print(pd.DataFrame(rows).to_string(index=False))
