"""Restore the selected backup files and verify each source SHA256."""
import argparse,gzip,hashlib,json,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('destination');args=p.parse_args()
root=Path(__file__).resolve().parent;out=Path(args.destination).resolve()
for item in json.loads((root/'SOURCE_MANIFEST.json').read_text(encoding='utf-8')):
 target=out/item['relative_source']
 if os.name=='nt':target=Path('\\\\?\\'+str(target))
 target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():raise FileExistsError(target)
 h=hashlib.sha256()
 with target.open('wb') as dst:
  for part in item['backup_parts']:
   q=root/part
   if os.name=='nt':q=Path('\\\\?\\'+str(q))
   opener=gzip.open if part.endswith('.gz') and len(item['backup_parts'])>=1 and '.part' in part else open
   with opener(q,'rb') as src:
    while data:=src.read(1024*1024):h.update(data);dst.write(data)
 if h.hexdigest()!=item['sha256']:raise ValueError(f'Hash mismatch: {target}')
print('Restored and verified every selected file')
