from pathlib import Path
import shutil,json
R=Path(__file__).resolve().parents[1];P=R/'results/two_layer_7_14_pilot_20261129';B=P/'attempt2_qc';B.mkdir(exist_ok=True)
code=(R/'scripts/prepare_two_layer_7_14_20261129.py').read_text(encoding='utf-8-sig').replace("B=R/'results/two_layer_7_14_pilot_20261129'","B=R/'results/two_layer_7_14_pilot_20261129/attempt2_qc'")
anchor="scores=[]"
code=code.replace(anchor,"qc_rejected=[dict(year=y,date=d.isoformat(),tmax=z['tmax'],tmin=z['tmin']) for y,w in historical.items() for d,z in w.items() if 6<=d.month<=8 and z['tmin']< -10 and z['tmax']>20]\nrejected_years={x['year'] for x in qc_rejected}\nhistorical={y:w for y,w in historical.items() if y not in rejected_years}\n(B/'weather_qc.json').write_text(json.dumps(dict(rejected=qc_rejected,original_weather_modified=False,screen='June-Aug TMIN<-10 and TMAX>20; suspicious-input isolation, not validated correction'),indent=2))\n"+anchor)
exec(compile(code,'prepare_attempt2','exec'),dict(__file__=str(R/'scripts/prepare_two_layer_7_14_20261129.py'),__name__='__main__'))
for name in ['control_actual','control_actual_repeat']:
 dest=B/'branches'/name
 if not dest.exists():shutil.copytree(P/'branches'/name,dest)
for filename in ['two_layer_native_branch_20261129.py','run_two_layer_7_14_pilot_20261129.py']:
 s=(R/'scripts'/filename).read_text(encoding='utf-8-sig').replace("B=R/'results/two_layer_7_14_pilot_20261129'","B=R/'results/two_layer_7_14_pilot_20261129/attempt2_qc'")
 if filename.startswith('run_'):
  s=s.replace("'scripts/two_layer_native_branch_20261129.py'","'scripts/two_layer_native_branch_attempt2_20261129.py'")
  s=s.replace("base=outer[0];assert base['status']=='ok'","base=outer[0];assert base['status']=='ok' and base['yield_kg_ha']>0, 'Invalid zero-yield forecast baseline; stop optimization'")
  target=R/'scripts/run_two_layer_attempt2_20261129.py'
 else:target=R/'scripts/two_layer_native_branch_attempt2_20261129.py'
 if not target.exists():target.write_text(s,encoding='utf-8')
print('ATTEMPT2 READY')
