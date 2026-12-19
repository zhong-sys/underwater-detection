"""Retain selected images byte-for-byte; expose native full-frame CAM files."""
from pathlib import Path
import json,hashlib,os,shutil
from PIL import Image
P=Path(__file__).resolve().parent;BASE=P/'audited_neckP3_logit_gradcam_20261106';OUT=P/'native_fullframe_delivery';OUT.mkdir(exist_ok=True)
data=json.loads((BASE/'checks.json').read_text());audit=[]
for ds in ['DUO','URPC2021']:
 for i,r in enumerate([r for r in data['records'] if r['dataset']==ds],1):
  folder=OUT/ds/(f'{i:02d}_'+Path(r['image']).stem);folder.mkdir(parents=True,exist_ok=True)
  source=Path(r['source_image']);digest=hashlib.sha256(source.read_bytes()).hexdigest();assert digest==r['source_sha256']
  native=Image.open(source).size
  files={'00_original'+source.suffix:source,'01_original_GT.png':Path(r['outputs']['YOLO11n']).parent/'original_GT.png','02_YOLO11n_GradCAM.png':Path(r['outputs']['YOLO11n']),'03_Full_model_GradCAM.png':Path(r['outputs']['Ours'])}
  for name,src in files.items():
   with Image.open(src) as im:assert im.size==native
   target=folder/name
   if not target.exists():
    if str(src.resolve()).lower().startswith(str(P.parent.resolve()).lower()+os.sep):os.link(src,target)
    else:shutil.copyfile(src,target)
   assert hashlib.sha256(target.read_bytes()).digest()==hashlib.sha256(src.read_bytes()).digest()
  audit.append(dict(dataset=ds,image=r['image'],native_size=list(native),original_sha256=digest,all_files_byte_identical_to_sources=True,resize=False,crop=False,cam_recomputed=False))
(OUT/'native_size_checks.json').write_text(json.dumps(audit,indent=2))
print('NATIVE_FULL_FRAMES',len(audit),'IMAGES',len(audit)*4,flush=True)
