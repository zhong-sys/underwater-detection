from pathlib import Path
import sys,json,zipfile,os,re
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
import numpy as np,cv2,torch,ultralytics
from PIL import Image
OUT=P/'audited_neckP3_logit_gradcam_20261106'
data=json.loads((OUT/'checks.json').read_text());records=data['records'];audit=json.loads((P/'more_candidates/audit.json').read_text())
assert len(records)==24
data['runtime']=dict(torch=torch.__version__,cuda=torch.version.cuda,ultralytics_file=ultralytics.__file__,dtype='float32',eval=True)
for ds,names in audit['selection'].items():assert [r['image'] for r in records if r['dataset']==ds]==names
counts={};seen=0
for r in records:
 h,w=r['letterbox']['original_hw'];ids=r['shared_gt'];assert r['normalization']['heat_opacity']==.35 and not r['normalization']['gt_spatial_mask']
 assert ids==[t['gt_index'] for t in r['matching'] if all(t['models'][m]['reliable'] for m in ['YOLO11n','Ours'])]
 for m in ['YOLO11n','Ours']:
  layer=r['layers'][m];assert layer['strides'][layer['p3_branch']]==8 and layer['feature_shape']==[1,64,r['letterbox']['input_hw'][0]//8,r['letterbox']['input_hw'][1]//8]
  cam=r['cams'][m];assert cam['status']=='ok' and cam['gradient_norm']>0 and cam['gradient_finite'] and cam['used_gt']==ids
  np.testing.assert_allclose(cam['logits'],[r['matching'][i]['models'][m]['logit'] for i in ids],rtol=1e-5,atol=1e-5)
  assert np.isclose(cam['value'],np.mean(cam['logits']),rtol=1e-5,atol=1e-5)
  path=Path(r['outputs'][m]);v=np.load(path.with_name(m+'_raw.npz'));assert v['cam_raw'].shape==(h,w);assert np.isfinite(v['cam_raw']).all()
  expected=v['cam_raw']/r['normalization']['maximum'];np.testing.assert_allclose(v['cam_normalized'],expected,rtol=1e-6,atol=1e-6)
  rgb=cv2.cvtColor(cv2.imread(r['source_image']),cv2.COLOR_BGR2RGB);heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.round(expected*255)),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
  result=np.uint8(np.clip(np.round(rgb*.65+heat*.35),0,255));assert np.array_equal(np.array(Image.open(path)),result);seen+=1
counts['maps_checked']=seen;counts['total_gt']=sum(len(r['gt_classes']) for r in records);counts['shared_gt']=sum(len(r['shared_gt']) for r in records)
counts['excluded_gt']=counts['total_gt']-counts['shared_gt'];counts['pdfs']={}
for ds in ['DUO','URPC2021']:
 with Image.open(OUT/(ds+'_three_columns.png')) as im:assert im.width==2160 and im.height>=12150;im.verify()
 b=(OUT/(ds+'_three_columns.pdf')).read_bytes();assert b.rstrip().endswith(b'%%EOF') and b'/FontFile2' in b and b'TimesNewRoman' in b
 counts['pdfs'][ds]=dict(times_new_roman_embedded=True,max_raster_width=max(map(int,re.findall(rb'/Width\s+(\d+)',b))),vector_font=True)
data['verification']=counts;(OUT/'checks.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
note=OUT/'检查记录.md';content=note.read_text(encoding='utf-8')
content+='\n补充核查：48 张叠加 PNG 已逐像素验证，等于原图×0.65＋共享色阶热图×0.35；已验证反传 logit 与匹配阶段记录一致，且两模型的共同 GT 索引完全一致。PDF 验证 Times New Roman TrueType 嵌入，文字和 GT 框为矢量，栅格源图最大宽度 3840 像素。\n'
content+='\n人工观察：DUO train__460 仍存在部分海胆边缘及目标间背景响应；URPC2021 u002236 仍有岩石纹理和边缘响应。实现核查通过不代表这些背景响应就是有效目标证据，也不足以宣称完整模型更聚焦。未对热点作移动、目标框遮罩或局部重新归一化。\n'
content+='\n局部区域未收到用户固定坐标，当前均为建议 ROI，按共同可靠 GT 的几何中心选定，坐标和来源逐图记录；三列相同。原选图、模型权重不变。当前使用本地定制 ultralytics，运行库 torch '+torch.__version__+'，该可视化不替代原 AutoDL 的正式评测。\n'
content+='\n交付打包：本地 D 盘空间不足，压缩包仅含 PNG 和检查记录；两份完整 PDF 在同目录单独交付，未删除。\n';note.write_text(content,encoding='utf-8')
archive=P/'audited_neckP3_logit_gradcam_delivery.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
 for f in list(OUT.glob('*.png'))+[note,OUT/'checks.json',OUT/'matching.csv']:z.write(f,f.name)
with zipfile.ZipFile(archive) as z:assert len(z.namelist())==5 and z.testzip() is None
backup=P.parent/'_autodl_backup_20261105/visualization_final_pairs'
for f in [archive,note,OUT/'checks.json',OUT/'matching.csv',P/'gradcam_all_objects.py',Path(__file__)]+list(OUT.glob('*.png'))+list(OUT.glob('*.pdf')):
 target=backup/('audited_'+f.name)
 if not target.exists():os.link(f,target)
raw_backup=backup/'audited_raw_CAM';raw_backup.mkdir(exist_ok=True)
for r in records:
 for m in ['YOLO11n','Ours']:
  src=Path(r['outputs'][m]).with_name(m+'_raw.npz');target=raw_backup/(r['dataset']+'_'+Path(r['image']).stem+'_'+m+'.npz')
  if not target.exists():os.link(src,target)
print(json.dumps(dict(verified=counts,archive_bytes=archive.stat().st_size),indent=2))
