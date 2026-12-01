from pathlib import Path
import sys,json
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path.cwd()/'src'))
from sy_forecast_disk_guard_094 import directory_bytes
checks={}
with patch('sy_forecast_disk_guard_094.os.walk',return_value=[('virtual',[],['gone','stable'])]),patch('pathlib.Path.is_symlink',return_value=False),patch('pathlib.Path.stat',side_effect=[FileNotFoundError(),SimpleNamespace(st_size=11)]):
 assert directory_bytes('virtual')==11
 checks['disappearing_file_skipped_stable_file_counted']=True
def vanished(root,onerror,followlinks):
 onerror(FileNotFoundError());onerror(NotADirectoryError());return []
with patch('sy_forecast_disk_guard_094.os.walk',side_effect=vanished):
 assert directory_bytes('virtual')==0
 checks['disappearing_directory_tolerated']=True
def denied(root,onerror,followlinks):
 onerror(PermissionError('synthetic permission error'));return []
with patch('sy_forecast_disk_guard_094.os.walk',side_effect=denied):
 try:directory_bytes('virtual')
 except PermissionError:checks['permission_error_not_suppressed']=True
 else:raise AssertionError('PermissionError swallowed')
out=Path('results/sy_forecast_scheduler_repair_preflight_094_20261022');out.mkdir(exist_ok=False)
(out/'regression_checks.json').write_text(json.dumps(dict(status='passed',no_simulation=True,checks=checks),indent=2))
print(json.dumps(checks))
