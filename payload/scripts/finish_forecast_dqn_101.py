from pathlib import Path
import pandas as pd
import re,shutil
R=Path(__file__).resolve().parents[1];desk=R/'forecast_desk'
original=desk/'097_all_comparisons.html'
backup=R/'backups/forecast_097_before_dqn_20261126/097_all_comparisons.html';backup.parent.mkdir(parents=True,exist_ok=True)
if not backup.exists():shutil.copy2(original,backup)
html=backup.read_text(encoding='utf-8-sig');rows=[]
for site in ['HL','LC','YC','FQ','SY']:
 run=R/'five_site_masked_r3_forecast/runs_local_dqn_101/DQN'/site/'smoke'
 pair={}
 for arm in ['control','skip']:
  assert (run/arm/'replay.ok').exists()
  files=list((run/arm).rglob('validation.csv'));assert len(files)==1
  pair[arm]=pd.read_csv(files[0]).iloc[0]
 a,b=pair['control'],pair['skip'];change=100*(b.final_grnwt/a.final_grnwt-1)
 row=f'<tr><td>DQN</td><td>{site}</td><td>{a.total_irrigation:g} → {b.total_irrigation:g}</td><td>{a.final_grnwt:.2f} → {b.final_grnwt:.2f}</td><td>{change:+.4f}</td><td>{a.total_n:g} → {b.total_n:g}</td></tr>'
 html=re.sub(r'<tr><td>SAC</td><td>'+site+r'</td>.*?</tr>',lambda m:row,html)
 rows.append(dict(site=site,irrigation_before=a.total_irrigation,irrigation_after=b.total_irrigation,yield_before=a.final_grnwt,yield_after=b.final_grnwt,yield_change_pct=change,n_before=a.total_n,n_after=b.total_n))
html=html.replace('SAC','DQN')
for site in ['HL','LC','YC','FQ','SY']:html=html.replace(f'097_{site}_DQN_2023',f'101_{site}_DQN_2023')
html=html.replace('<nav>','<p>DQN已替换原SAC，使用2023七情景图同一组seed/checkpoint；原策略与辅助策略均为新配对回放。其余算法沿用原结果。</p><nav>')
for link in re.findall(r'(?:src|href)="([^"]+)"',html):
 if not link.startswith('#'):assert (desk/link).exists(),link
(desk/'101_all_comparisons_dqn.html').write_text(html,encoding='utf-8')
original.write_text(html,encoding='utf-8')
pd.DataFrame(rows).to_csv(desk/'101_dqn_forecast_comparison.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print('PAGE UPDATED')
