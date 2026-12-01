"""Render cached 066 numerical tables after the first table-label error; no recalculation."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/benefit_reliability_066_20261019'
SITES=['SY','LC','YC','HL','FQ'];REGIMES=['historical','augmented']
core=pd.read_csv(OUT/'core_table_all_references_30.csv');funnel=pd.read_csv(OUT/'nested_funnels.csv');primary_d=pd.read_csv(OUT/'primary_policy_table_80.csv');scan=pd.read_csv(OUT/'benefit_threshold_sensitivity_500.csv')
diversity=pd.read_csv(OUT/'behavior_diversity_and_model_counts.csv').to_dict('records')
mc=pd.read_csv(OUT/'model_identity_80.csv');site_summary=pd.read_csv(OUT/'site_summary_5.csv');welch=pd.read_csv(OUT/'weather_yield_Welch_vs_bootstrap.csv')
source=(ROOT/'scripts/analyze_benefit_reliability_066.py').read_text(encoding='utf-8')
# Reuse the exact plotting block; computed result files remain untouched.
plot_block=source.split('# Figure contract:')[1].split('\nsummary=')[0]
plot_block=plot_block[plot_block.index('plt.rcParams.update'):]
plot_block=plot_block.replace("OUT/'figures'","OUT/'figures_final_v2'").replace("第二轮核心表与图表.pdf","第二轮图表_正式核验.pdf")
(OUT/'figures_final_v2').mkdir(exist_ok=False)
exec(compile(plot_block,'066_cached_plot_block','exec'))
stamp=json.loads((OUT/'RULES_FIXED_BEFORE_COMPUTE.json').read_text(encoding='utf-8-sig'))
summary={'rules_sha256':stamp['sha256'],'policies':len(primary_d),'model_hashes_distinct':int(mc.sha256.nunique()),'model_hash_matches':int(mc.manifest_matches.sum()),'unique_behaviors_summed_within_site':int(pd.DataFrame(diversity).query("regime=='both'").unique_tested_ten_year_behaviors.sum()),'gain_primary':int(primary_d.yield_gain.sum()),'saving_primary':int(primary_d.yield_preserving_saving.sum()),'overlap_primary':int((primary_d.yield_gain&primary_d.yield_preserving_saving).sum()),'benefit_union_primary':int(primary_d.benefit_union.sum()),'final_conditions_primary':int(primary_d.all_conditions_union.sum()),'modal_at_least_90pct':int(primary_d.modal_sequence_year_fraction.ge(.9).sum()),'exactly_fixed':int(primary_d.modal_sequence_year_fraction.eq(1).sum()),'no_training':True,'no_DSSAT':True,'no_model_deserialization':True,'input_version':'2V02','runtime':sys.executable}
(OUT/'key_numbers.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False));print(site_summary.to_string(index=False));print(welch[['site','difference','welch_low','welch_high']].to_string(index=False));print(primary_d[primary_d.all_conditions_union][['site','regime','seed','yield_delta_pct','I_delta_mm','N_delta_kg_ha']].to_string(index=False))
