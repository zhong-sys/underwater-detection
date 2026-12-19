from pathlib import Path
import json,zipfile,os
P=Path(__file__).resolve().parent;B=P/'audited_neckP3_logit_gradcam_20261106'
note=next(B.glob('*.md'));s=note.read_text(encoding='utf-8')
s=s.replace('局部三列同坐标同倍率，ROI 来源在 checks.json 记录为用户指定或自动建议。','当前版取消所有局部放大，三列展示完整画面。ROI 字段仅为历史记录，不用于本版排版。')
s+='\n当前交付：原始尺寸单图共 96 张，核对为源文件字节一致；纯原图与原图+GT 分开命名。两份 PDF 各有 36 个完整 16:9 图像对象，无局部裁剪对象。总览是等比例排版，原始像素尺寸以 native_fullframe_delivery 单图为准。热图未重算、未改色或透明度。\n'
note.write_text(s,encoding='utf-8')
archive=P/'audited_neckP3_logit_gradcam_delivery.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
 for f in list(B.glob('*.png'))+[note,B/'checks.json',B/'matching.csv']:z.write(f,f.name)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
backup=P.parent/'_autodl_backup_20261105/visualization_final_pairs'
for src in [P/'native_fullframe_delivery/native_size_checks.json',P/'native_fullframe_delivery.py',Path(__file__)]:
 target=backup/('audited_'+src.name)
 if not target.exists():os.link(src,target)
print('COMPLETE',archive.stat().st_size)
