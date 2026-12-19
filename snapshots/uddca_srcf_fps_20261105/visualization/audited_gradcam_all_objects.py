"""Audited neck-P3 matched-logit Grad-CAM; only visualization, no training."""
from pathlib import Path
import sys,json,argparse,hashlib,gc,csv,zipfile,os,shutil
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
import cv2,numpy as np,torch
import torch.nn.functional as F
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from ultralytics import YOLO
import ultralytics
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops
OUT=P/'audited_neckP3_logit_gradcam_20261106';OUT.mkdir(exist_ok=True)
ROOTS={'DUO':Path('D:/duo/DUO_811'),'URPC2021':P.parent/'datasets/urpc2021_nonempty_balanced_811'}
COLORS=['#00E5FF','#FF6A00','#FFE600','#FF00C8'];NAMES=['sea cucumber','sea urchin','scallop','starfish']
FONT=FontProperties(fname='C:/Windows/Fonts/times.ttf');plt.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42})
torch.set_num_threads(4)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def overlap(a,b):
 wh=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0);inter=wh.prod(2)
 return inter/np.maximum(np.prod(a[:,2:]-a[:,:2],1)[:,None]+np.prod(b[:,2:]-b[:,:2],1)[None,:]-inter,1e-12)
def prepare(ds,name):
 path=ROOTS[ds]/'images/test'/name;im=cv2.imread(str(path));h,w=im.shape[:2]
 lab=np.array([list(map(float,l.split())) for l in (ROOTS[ds]/'labels/test'/Path(name).with_suffix('.txt').name).read_text().splitlines() if l.strip()]).reshape(-1,5)
 gt=np.concatenate([(lab[:,1:3]-lab[:,3:5]/2)*[w,h],(lab[:,1:3]+lab[:,3:5]/2)*[w,h]],1)
 lb=LetterBox((640,640),auto=True,stride=32);p=lb.get_params({'img':im});pad=lb(image=im);nw,nh=p['new_unpad'];x,y=p['left'],p['top']
 assert np.array_equal(pad[y:y+nh,x:x+nw],cv2.resize(im,(nw,nh),interpolation=lb.interpolation))
 geometry=dict(original_hw=[h,w],input_hw=list(pad.shape[:2]),resize_wh=list(p['new_unpad']),ratio=list(p['ratio']),padding_ltrb=[p[k] for k in ['left','top','right','bottom']],crop_pixel_check=True)
 tensor=torch.from_numpy(pad[:,:,::-1].transpose(2,0,1).copy()).to('cuda:0').float()[None]/255
 return path,cv2.cvtColor(im,cv2.COLOR_BGR2RGB),gt,lab[:,0].astype(int),tensor,geometry

class NeckP3:
 def __init__(self,weight):
  self.weight=weight;self.sha=sha(weight);self.model=YOLO(str(weight));self.net=self.model.model.to('cuda:0').float().eval();self.net.fuse(verbose=False);self.net.requires_grad_(True);self.head=self.net.model[-1]
  assert not self.head.end2end and not self.head.export
  strides=self.head.stride.cpu().tolist();branches=[i for i,s in enumerate(strides) if s==8];assert len(branches)==1;self.branch=branches[0]
  source=self.head.f[self.branch];self.index=int(source if source>=0 else len(self.net.model)-1+source);self.module=self.net.model[self.index]
  self.info=dict(head=type(self.head).__name__,sources=list(self.head.f),strides=strides,p3_branch=self.branch,source_index=self.index,module_name=f'model.{self.index}',module_type=type(self.module).__name__,weight=str(weight),sha256=self.sha)
 def forward(self,x,grad):
  got={}
  def act(m,ins,out):got['feature']=out
  def pre(m,ins):got['inputs']=list(ins[0])
  def cls(m,ins,out):got['logits']=out
  handles=[self.module.register_forward_hook(act),self.head.register_forward_pre_hook(pre),self.head.cv3[self.branch].register_forward_hook(cls)]
  try:
   with torch.set_grad_enabled(grad),torch.cuda.amp.autocast(enabled=False):y,raw=self.net(x)
  finally:
   for h in handles:h.remove()
  f=got['feature'];logits=got['logits'];ins=got['inputs'];assert f is ins[self.branch]
  assert x.shape[2]==f.shape[2]*8 and x.shape[3]==f.shape[3]*8
  assert f.dtype==logits.dtype==torch.float32 and not self.net.training
  counts=[int(v.shape[2]*v.shape[3]) for v in ins];offset=sum(counts[:self.branch]);count=counts[self.branch]
  torch.testing.assert_close(logits.flatten(2),raw['scores'][:,:,offset:offset+count],rtol=1e-5,atol=1e-5)
  torch.testing.assert_close(logits.flatten(2).sigmoid(),y[:,4:,offset:offset+count],rtol=1e-5,atol=1e-5)
  assert all(torch.isfinite(v).all() for v in [f,logits,y])
  return y,f,logits,offset,count
 def match(self,x,gt,classes,geo):
  y,f,logits,offset,count=self.forward(x,False);boxes=y[0,:4,offset:offset+count].T
  if not self.head.xyxy:boxes=ops.xywh2xyxy(boxes)
  boxes=boxes.cpu().numpy();left,top,_,_=geo['padding_ltrb'];rx,ry=geo['ratio'];boxes=(boxes-[left,top,left,top])/[rx,ry,rx,ry]
  ov=overlap(boxes,gt);anchors=ov.argmax(0);flat=logits.flatten(2)[0].cpu().numpy();rows=[]
  for i,(anchor,c) in enumerate(zip(anchors,classes)):
   logit=float(flat[c,anchor]);value=float(ov[anchor,i]);rows.append(dict(gt_index=i,gt_class=int(c),gt_box=gt[i].tolist(),p3_anchor=int(anchor),global_anchor=int(offset+anchor),iou=value,reliable=value>=.5,logit=logit,probability=float(1/(1+np.exp(-np.clip(logit,-80,80)))),prediction_box=boxes[anchor].tolist()))
  self.info.update(feature_shape=list(f.shape),logit_shape=list(logits.shape),p3_candidate_count=count)
  print('P3_LAYER',json.dumps(self.info),flush=True);return rows,y.detach().cpu()
 def cam(self,x,matches,ids,reference,geo):
  if not ids:return None,dict(status='no_common_reliable_matches',used_gt=[])
  y,f,logits,offset,count=self.forward(x,True);torch.testing.assert_close(y.detach().cpu(),reference,rtol=1e-5,atol=1e-5)
  assert f.requires_grad and logits.requires_grad
  anchor=torch.tensor([matches[i]['p3_anchor'] for i in ids],device='cuda:0');cls=torch.tensor([matches[i]['gt_class'] for i in ids],device='cuda:0')
  chosen=logits.flatten(2)[0,cls,anchor];scalar=chosen.mean();gradient=torch.autograd.grad(scalar,f,retain_graph=False)[0];assert torch.isfinite(gradient).all()
  norm=float(gradient.detach().norm());raw=F.relu((f*gradient.mean((2,3),keepdim=True)).sum(1,keepdim=True))
  full=F.interpolate(raw,size=geo['input_hw'],mode='bilinear',align_corners=False)[0,0].detach().cpu().numpy();left,top,_,_=geo['padding_ltrb'];nw,nh=geo['resize_wh'];h,w=geo['original_hw']
  restored=cv2.resize(full[top:top+nh,left:left+nw],(w,h),interpolation=cv2.INTER_LINEAR);assert np.isfinite(restored).all()
  return restored,dict(status='ok' if norm>0 and restored.max()>0 else 'zero_gradient_or_positive_cam',used_gt=ids,scalar='mean fixed GT-class raw logits at highest-IoU P3 anchors',value=float(scalar.detach()),logits=chosen.detach().cpu().tolist(),gradient_norm=norm,gradient_finite=True,activation_shape=list(f.shape),gradient_shape=list(gradient.shape),activation_requires_grad=True,forward_unchanged=True,raw_max=float(restored.max()))

def choose_roi(ds,name,gt,ids,w,h,manual):
 if ds+'/'+name in manual:return list(map(int,manual[ds+'/'+name])),'user_supplied'
 if not ids:return [0,0,w,h],'full_frame_no_reliable_match'
 centers=(gt[ids,:2]+gt[ids,2:])/2;i=ids[int(np.argmin(np.sum((centers-centers.mean(0))**2,1)))];b=gt[i];cx,cy=(b[:2]+b[2:])/2
 rw=min(w,max(256,(b[2]-b[0])*2.6,(b[3]-b[1])*2.6*4/3));rh=rw*3/4
 if rh>h:rh=h;rw=rh*4/3
 rw,rh=int(round(rw)),int(round(rh));xx=int(np.clip(round(cx-rw/2),0,w-rw));yy=int(np.clip(round(cy-rh/2),0,h-rh))
 return [xx,yy,xx+rw,yy+rh],'suggested_central_shared_GT_context_not_CAM_selected'
def save_gt(rgb,gt,classes,path):
 im=Image.fromarray(rgb);d=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/times.ttf',max(10,round(rgb.shape[1]/120)))
 for box,c in zip(gt,classes):d.rectangle(tuple(box),outline=COLORS[c],width=max(1,round(rgb.shape[1]/960)));d.text((box[0],max(0,box[1]-font.size-2)),NAMES[c],font=font,fill=COLORS[c])
 im.save(path,dpi=(300,300))

def layout(records,ds,dpi):
 width=7.2;gap=.025;head=.35;scene_h=1.78;height=head+len(records)*scene_h;cw=(width-4*gap)/3
 fig=plt.figure(figsize=(width,height),facecolor='white')
 for ri,rec in enumerate(records):
  original=Image.open(rec['source_image']).convert('RGB');gt=np.array(rec['gt_boxes']);classes=rec['gt_classes'];w,h=original.size
  images=[original]+[Image.open(rec['outputs'][m]).convert('RGB') if rec['outputs'].get(m) else original for m in ['YOLO11n','Ours']]
  top=head+ri*scene_h;caption=f"{ri+1:02d} {Path(rec['image']).stem} | shared reliable GT: {len(rec['shared_gt'])}/{len(classes)}"
  fig.text(gap/width,1-top/height,caption,fontsize=7,fontproperties=FONT,va='top');x1,y1,x2,y2=rec['roi']
  for detail in [False]:
   row_top=top+.28+(1.49 if detail else 0);row_h=1.72 if detail else 1.32
   for ci,(im,title) in enumerate(zip(images,['Original + GT','YOLO11n Grad-CAM','Full model Grad-CAM'])):
    ax=fig.add_axes([(gap+ci*(cw+gap))/width,1-(row_top+row_h)/height,cw/width,row_h/height]);ax.set_axis_off()
    if detail:ax.imshow(np.asarray(im)[y1:y2,x1:x2],interpolation='none');ox,oy=x1,y1;bounds=rec['roi']
    else:ax.imshow(im,interpolation='none');ox,oy=0,0;bounds=[0,0,w,h]
    if ci==0:
     for b,c in zip(gt,classes):
      bx,by,bxx,byy=b
      if bxx<=bounds[0] or bx>=bounds[2] or byy<=bounds[1] or by>=bounds[3]:continue
      ax.add_patch(Rectangle((bx-ox,by-oy),bxx-bx,byy-by,fill=False,edgecolor=COLORS[c],linewidth=.45,clip_on=True));ax.text(bx-ox,by-oy,NAMES[c],fontsize=3.4,color=COLORS[c],fontproperties=FONT,clip_on=True)
    ax.set_title(f'Detail ({x1},{y1})-({x2},{y2})' if detail else title,fontsize=6 if detail else 7,pad=1,fontproperties=FONT)
    if ci>0:
     status=rec['cams'][['YOLO11n','Ours'][ci-1]]['status']
     if status!='ok':ax.text(.5,.5,status,transform=ax.transAxes,ha='center',fontsize=7,fontproperties=FONT,color='red')
 fig.text(.5,1-.03/height,f'{ds} | neck P3 | matched raw logits | heat opacity 0.35',ha='center',va='top',fontsize=8,fontproperties=FONT)
 fig.savefig(OUT/(ds+'_three_columns.png'),dpi=dpi,facecolor='white');fig.savefig(OUT/(ds+'_three_columns.pdf'),dpi=dpi,facecolor='white');plt.close(fig)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--render-only',action='store_true');ap.add_argument('--roi-json',type=Path);ap.add_argument('--dpi',type=int,default=300);args=ap.parse_args()
 audit=json.loads((P/'more_candidates/audit.json').read_text());selection=audit['selection'];manual=json.loads(args.roi_json.read_text()) if args.roi_json else {};log=OUT/('smoke_check.json' if args.smoke else 'checks.json')
 if args.render_only:records=json.loads(log.read_text())['records']
 else:
  records=[]
  for ds,all_names in selection.items():
   if args.smoke and records:break
   models={m:NeckP3(P/'autodl_weights'/(ds+'_'+m+'.pt')) for m in ['YOLO11n','Ours']}
   for name in (all_names[:1] if args.smoke else all_names):
    path,rgb,gt,classes,x,geo=prepare(ds,name);h,w=rgb.shape[:2];matches={};refs={}
    for m,model in models.items():matches[m],refs[m]=model.match(x,gt,classes,geo)
    ids=[i for i in range(len(gt)) if all(matches[m][i]['reliable'] for m in models)];matching=[]
    for i,c in enumerate(classes):
     reasons=[m+': IoU < 0.5' for m in models if not matches[m][i]['reliable']]
     matching.append(dict(gt_index=i,gt_class=int(c),used_in_both=i in ids,reason='common reliable P3 match' if not reasons else '; '.join(reasons),models={m:matches[m][i] for m in models}))
    raw={};infos={}
    for m,model in models.items():raw[m],infos[m]=model.cam(x,matches[m],ids,refs[m],geo)
    maximum=max([float(v.max()) for v in raw.values() if v is not None]+[0.]);outputs={};dest=OUT/ds/Path(name).stem;dest.mkdir(parents=True,exist_ok=True)
    save_gt(rgb,gt,classes,dest/'original_GT.png')
    for m,v in raw.items():
     if v is None:outputs[m]=None;continue
     normalized=v/maximum if maximum>0 else np.zeros_like(v);color=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.round(normalized*255)),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
     overlay=np.uint8(np.clip(np.round(rgb*.65+color*.35),0,255));output=dest/(m+'_GradCAM.png');Image.fromarray(overlay).save(output,dpi=(300,300));outputs[m]=str(output)
     np.savez_compressed(dest/(m+'_raw.npz'),cam_raw=v,cam_normalized=normalized,shared_gt=np.array(ids),gt_boxes=gt,gt_classes=classes)
    roi,roi_source=choose_roi(ds,name,gt,ids,w,h,manual);assert 0<=roi[0]<roi[2]<=w and 0<=roi[1]<roi[3]<=h
    rec=dict(dataset=ds,image=name,source_image=str(path),source_sha256=sha(path),gt_boxes=gt.tolist(),gt_classes=classes.tolist(),shared_gt=ids,matching=matching,layers={m:mod.info.copy() for m,mod in models.items()},letterbox=geo,cams=infos,normalization=dict(method='shared pair maximum after ReLU and valid-frame restoration',minimum=0,maximum=maximum,colormap='JET',heat_opacity=.35,gt_spatial_mask=False),roi=roi,roi_source=roi_source,outputs=outputs)
    records.append(rec);dump(log,dict(runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,ultralytics_file=ultralytics.__file__,dtype='float32',eval=True),records=records));print('IMAGE_DONE',ds,name,'shared',len(ids),'GT',len(gt),{m:v['status'] for m,v in infos.items()},flush=True)
   for model in models.values():assert model.sha==sha(model.weight)
   del models;gc.collect();torch.cuda.empty_cache()
 if args.smoke:print('SMOKE_COMPLETE',flush=True);return
 for ds in selection:layout([r for r in records if r['dataset']==ds],ds,args.dpi)
 rows=[]
 for r in records:
  for t in r['matching']:
   for m,v in t['models'].items():rows.append(dict(dataset=r['dataset'],image=r['image'],gt_index=t['gt_index'],gt_class=t['gt_class'],model=m,used_in_both=t['used_in_both'],reason=t['reason'],iou=v['iou'],p3_anchor=v['p3_anchor'],logit=v['logit'],probability=v['probability']))
 with open(OUT/'matching.csv','w',newline='',encoding='utf-8-sig') as f:writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 used=sum(len(r['shared_gt']) for r in records);total=sum(len(r['gt_classes']) for r in records);bad=[(r['dataset'],r['image'],m,v['status']) for r in records for m,v in r['cams'].items() if v['status']!='ok']
 note=f'''# Grad-CAM 检查记录

选图 {len(records)} 张不变，仅 YOLO11n 和完整模型，无训练或权重修改。

修正：原脚本选骨干 stride=8/16 特征，现根据 Detect 的 stride=8 输入反查颈部来源，核对模块、张量身份和尺寸；原概率×IoU 反传改为固定 GT 类别的原始分类 logit。不是 EigenCAM 或特征通道均值。

P3 NMS 前候选按最高 IoU 匹配，IoU≥0.5 为可靠；两模型共同可靠的同一组 GT 的 logit 均值作为标量。GT 共 {total} 个，其中 {used} 个参与两模型共同解释，{total-used} 个不可靠目标逐一记录在 matching.csv，照片和全部 GT 标注保留。不能声称本版解释了所有 GT。

eval、FP32、保留梯度；验证 logits 与检测头原始 scores 一致、sigmoid 与解码概率一致、hook 前后输出一致。记录激活、梯度形状、有限性和范数。LetterBox 使用实际 ratio/new_unpad/四边 padding，验证去填充区域与 resize 像素一致。

两模型同图使用共享最大值归一化、JET、热图透明度 0.35；保留框外响应，不按 GT 遮罩或抬高热点。当前版只展示完整画面，取消局部放大；ROI 字段仅为历史检查记录，不在当前排版使用。原始尺寸单图在 native_fullframe_delivery。Times New Roman 排版。PDF 文字、GT 框为矢量；原图和热图仍为栅格图像。

异常：{bad}。

背景偏响应不能通过后处理修饰；需要结合本版三列图如实判断，不据颜色强弱宣称模型更好。
'''
 (OUT/'检查记录.md').write_text(note,encoding='utf-8')
 archive=P/'audited_neckP3_logit_gradcam_delivery.zip'
 delivery=list(OUT.glob('*.png'))+[OUT/'检查记录.md',OUT/'checks.json',OUT/'matching.csv']
 pdfs=list(OUT.glob('*.pdf'))
 if shutil.disk_usage(OUT).free>sum(f.stat().st_size for f in delivery+pdfs)*1.1:delivery+=pdfs
 else:print('PDF_DOWNLOAD_SEPARATELY_DISK_SPACE',flush=True)
 try:
  with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
   for f in delivery:z.write(f,f.name)
 except OSError:
  if archive.exists():archive.unlink()
  raise
 backup=P.parent/'_autodl_backup_20261105/visualization_final_pairs'
 for f in [archive,OUT/'checks.json',OUT/'matching.csv',OUT/'检查记录.md',Path(__file__)]+list(OUT.glob('*.png'))+pdfs:
  target=backup/('audited_'+f.name)
  if not target.exists():os.link(f,target)
 print('COMPLETE',len(records),used,total,archive.stat().st_size,flush=True)
if __name__=='__main__':main()
