import importlib.util
import json
from pathlib import Path
import sys

root=Path.cwd()
path=root/"src/051_fqa_originIC_site_transfer/run_051_01_fqa_originIC_external_auto_n_rule_minimal.py"
sys.path.insert(0,str(path.parent))
spec=importlib.util.spec_from_file_location("auto_baseline",path)
auto=importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto)
manifest=json.loads((root/"benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json").read_text())
auto.INPUT_PROFILES["originIC"]=root/manifest["corrected_root"]
dest=root/"results/five_site_selected_policy_comparison/fq2018_corrected/auto_baseline"
auto.output_root=lambda *_:dest
result=auto.run(auto.DEFAULT_CONFIG,dry_run=False,years_override=[2018],run_id="corrected_fq_annual")
print(result)
assert (dest/"evaluation/051_01_external_auto_n_summary.csv").stat().st_size>100
