"""Verify downloaded release files; does not load models or execute training."""
from pathlib import Path
import argparse,csv,hashlib,json,zipfile

def digest(stream):
 h=hashlib.sha256()
 for block in iter(lambda:stream.read(1048576),b''):h.update(block)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('files',nargs='*');p.add_argument('--assets',type=Path,default=Path('.'));a=p.parse_args()
 root=Path(__file__).resolve().parent
 assets=json.loads((root/'release_assets.json').read_text())['assets'];lookup={x['name']:x for x in assets}
 names=a.files or list(lookup)
 for name in names:
  item=lookup[name];path=a.assets/name
  assert path.stat().st_size==item['bytes'],path
  with path.open('rb') as f:assert digest(f)==item['sha256'],path
  if name=='experiment-weights-50.zip':
   with zipfile.ZipFile(path) as z:
    rows=list(csv.DictReader((root/'results/all_50_weights.csv').open(encoding='utf-8-sig')))
    for r in rows:
     with z.open(r['weight']) as f:assert digest(f)==r['sha256'],r['weight']
    assert len(rows)==50
  print('VERIFIED',name,flush=True)

if __name__=='__main__':main()
