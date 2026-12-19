"""Export real detector comparisons and internal modulation maps, without training."""
import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops
from ultralytics.utils.torch_utils import select_device

plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
NAMES = ['holothurian', 'echinus', 'scallop', 'starfish']
EXPS = {'duo': [92, 109, 126], 'urpc': [152, 150, 151]}
DATA = {'duo': 'duo.yaml', 'urpc': 'urpc2021_nonempty_balanced_811.yaml'}
ROLES = ['baseline', 'uddca_srcf', 'full_fps']
PROTOCOL = dict(imgsz=640, batch=16, conf=.001, iou=.70, max_det=300,
                rect=True, half=False, augment=False, seed=42, workers=0)


class CaptureValidator(DetectionValidator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []

    def finalize_metrics(self):
        super().finalize_metrics()
        self.metrics.paper_records = self.records

    def update_metrics(self, preds, batch):
        for si, pred in enumerate(preds):
            gt = self._prepare_batch(si, batch)
            scaled = self.scale_preds(pred, gt)
            boxes = ops.scale_boxes(gt['imgsz'], gt['bboxes'].clone(),
                                    gt['ori_shape'], ratio_pad=gt['ratio_pad'])
            self.records.append(dict(image=str(Path(gt['im_file']).resolve()),
                gt_boxes=boxes.cpu().numpy(), gt_cls=gt['cls'].cpu().numpy().astype(int),
                boxes=scaled['bboxes'].cpu().numpy(), cls=scaled['cls'].cpu().numpy().astype(int),
                scores=scaled['conf'].cpu().numpy()))
        super().update_metrics(preds, batch)


def ious(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi-lo, 0).prod(2)
    aa = np.maximum(a[:, 2:]-a[:, :2], 0).prod(1)
    bb = np.maximum(b[:, 2:]-b[:, :2], 0).prod(1)
    return inter / np.maximum(aa[:, None]+bb[None, :]-inter, 1e-12)


def classify(r, conf):
    keep = r['scores'] >= conf
    p, c, s = r['boxes'][keep], r['cls'][keep], r['scores'][keep]
    g, gc = r['gt_boxes'], r['gt_cls']
    mat = ious(p, g)
    hit = np.full(len(g), -1, dtype=int)
    status, overlap = [], []
    # Greedy by descending score, same class, one prediction per GT.
    for j in np.argsort(-s, kind='stable'):
        eligible = np.where((gc == c[j]) & (hit < 0) & (mat[j] >= .5))[0]
        if len(eligible):
            gi = eligible[np.argmax(mat[j, eligible])]
            hit[gi] = j
    for j in range(len(p)):
        same = mat[j, gc == c[j]]
        best_same = float(same.max()) if len(same) else 0.
        best_any = float(mat[j].max()) if len(g) else 0.
        overlap.append(best_same)
        if j in hit:
            status.append('TP')
        elif best_same >= .5:
            status.append('duplicate')
        elif best_any >= .5:
            status.append('class')
        elif best_same >= .1:
            status.append('localization')
        else:
            status.append('background')
    return dict(boxes=p, cls=c, scores=s, hit=hit, status=status, overlap=overlap)


def draw_boxes(ax, image, boxes, labels, colors):
    ax.imshow(image)
    ax.axis('off')
    for b, label, color in zip(boxes, labels, colors):
        x1, y1, x2, y2 = b
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, ec=color, lw=.8))
        ax.text(x1, y1, label, color='white', fontsize=5,
                bbox=dict(facecolor=color, edgecolor='none', alpha=.8, pad=.4))


def comparison(records, path, out, conf, tag, focus_gt):
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 4, figsize=(24, 6*image.shape[0]/image.shape[1]+1))
    gt = records[0]
    draw_boxes(axes[0], image, gt['gt_boxes'],
               [f'{i}:{NAMES[c]}' for i, c in enumerate(gt['gt_cls'])], ['#0072B2']*len(gt['gt_cls']))
    axes[0].set_title('Ground truth (index:class)')
    palette = dict(TP='#009E73', duplicate='#CC79A7',
                   localization='#E69F00', background='#D55E00', **{'class': '#882255'})
    for ax, role, r in zip(axes[1:], ROLES, records):
        a = classify(r, conf)
        labels = [f'{NAMES[c]} {s:.2f} IoU={u:.2f} {t}' for c, s, u, t in
                  zip(a['cls'], a['scores'], a['overlap'], a['status'])]
        draw_boxes(ax, image, a['boxes'], labels, [palette[t] for t in a['status']])
        missed = np.where(a['hit'] < 0)[0]
        for gi in missed:
            x1, y1, x2, y2 = r['gt_boxes'][gi]
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                                   ec='#0072B2', lw=1, ls='--'))
        ax.set_title(f'{role} | TP={sum(a["hit"] >= 0)} FN={len(missed)}')
    for ax in axes:
        x1, y1, x2, y2 = gt['gt_boxes'][focus_gt]
        ax.add_patch(Rectangle((x1-4, y1-4), x2-x1+8, y2-y1+8,
                               fill=False, ec='#F0E442', lw=1.5, ls=':'))
    fig.suptitle(f'{Path(path).name} | {tag} | display conf={conf:g}, matching IoU=0.50', fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out.with_suffix('.'+ext), dpi=220, bbox_inches='tight')
    plt.close(fig)


def heatmaps(model, path, out, device):
    captured = {}
    handles = []
    for name, module in model.named_modules():
        if module.__class__.__name__ == 'UDDCAConv':
            def gate_hook(m, inputs, output, key=name):
                captured[key+'_gate'] = output.float().mean(1)[0].cpu().numpy()
            handles.append(module.gate.register_forward_hook(gate_hook))
        if module.__class__.__name__ == 'SRCF':
            for branch in ('high_proj', 'low_proj'):
                def proj_hook(m, inputs, output, key=name+'_'+branch):
                    captured[key] = F.normalize(output.float(), dim=1, eps=1e-6)
                handles.append(getattr(module, branch).register_forward_hook(proj_hook))
            def srcf_hook(m, inputs, output, key=name):
                cosine = (captured.pop(key+'_high_proj')*captured.pop(key+'_low_proj')).sum(1)[0]
                alpha = float(.5*m.alpha_logit.sigmoid())
                captured[key+'_cosine'] = cosine.cpu().numpy()
                captured[key+'_multiplier'] = (1+alpha*cosine).cpu().numpy()
            handles.append(module.register_forward_hook(srcf_hook))
    im = cv2.imread(path)
    h, w = im.shape[:2]
    resized = LetterBox((640, 640), auto=False)(image=im)
    tensor = torch.from_numpy(resized[:, :, ::-1].transpose(2, 0, 1).copy()).to(device).float()[None]/255
    try:
        with torch.no_grad():
            model(tensor)
    finally:
        for handle in handles:
            handle.remove()
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    ratio = min(640/h, 640/w)
    rh, rw = round(h*ratio), round(w*ratio)
    top, left = round((640-rh)/2-.1), round((640-rw)/2-.1)
    fig, axes = plt.subplots(1, len(captured)+1, figsize=(5*(len(captured)+1), 5))
    axes[0].imshow(rgb); axes[0].set_title('Original'); axes[0].axis('off')
    for ax, (key, value) in zip(axes[1:], captured.items()):
        up = cv2.resize(value, (640, 640), interpolation=cv2.INTER_LINEAR)
        mapped = cv2.resize(up[top:top+rh, left:left+rw], (w, h))
        vmin, vmax = (-1, 1) if key.endswith('cosine') else ((.5, 1.5) if key.endswith('multiplier') else (0, 1))
        ax.imshow(rgb)
        artist = ax.imshow(mapped, cmap='coolwarm' if key.endswith('cosine') else 'viridis',
                           vmin=vmin, vmax=vmax, alpha=.5)
        ax.set_title(key+'\nFixed color range'); ax.axis('off')
        fig.colorbar(artist, ax=ax, fraction=.03, pad=.02)
    fig.suptitle(Path(path).name+' | full model, eval FP32; internal maps, not attribution', fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out.with_suffix('.'+ext), dpi=200, bbox_inches='tight')
    np.savez_compressed(out.with_suffix('.npz'), **captured)
    plt.close(fig)
    return list(captured)


def run(args, dataset):
    out = args.out / dataset
    out.mkdir(parents=True, exist_ok=True)
    collections = []
    manifest = dict(dataset=dataset, data=str(ROOT/DATA[dataset]), split=args.split,
                    protocol=PROTOCOL, display_conf=args.display_conf, weights={})
    for role, exp in zip(ROLES, EXPS[dataset]):
        weight = ROOT/f'ultralytics/runs/detect/runs/train/baseline_exp_25-{exp}/weights/best.pt'
        if not weight.is_file():
            raise FileNotFoundError(weight)
        manifest['weights'][role] = str(weight)
        cache = out/f'{role}_predictions.pt'
        if cache.exists():
            saved = torch.load(cache, map_location='cpu')
            assert saved['weight'] == str(weight) and saved['protocol'] == PROTOCOL and saved['split'] == args.split
            records = saved['records']
        else:
            yolo = YOLO(str(weight))
            metrics = yolo.val(data=str(ROOT/DATA[dataset]), split=args.split,
                device=args.device, validator=CaptureValidator, plots=False,
                project=str(out/'evaluation'), name=role, exist_ok=False, **PROTOCOL)
            records = metrics.paper_records
            torch.save(dict(weight=str(weight), protocol=PROTOCOL, split=args.split,
                            records=records, metrics=metrics.results_dict), cache)
            del yolo
        collections.append({r['image']: r for r in records})
    assert all(set(c) == set(collections[0]) for c in collections)
    buckets, rows = {}, []
    for path, r in collections[0].items():
        rr = [c[path] for c in collections]
        for other in rr[1:]:
            np.testing.assert_allclose(r['gt_boxes'], other['gt_boxes'], atol=1e-3)
            np.testing.assert_array_equal(r['gt_cls'], other['gt_cls'])
        matched = [classify(v, args.display_conf)['hit'] >= 0 for v in rr]
        for gi, cls in enumerate(r['gt_cls']):
            a, b = matched[0][gi], matched[2][gi]
            group = 'recovered' if not a and b else 'new_failure' if a and not b else 'both_failed' if not a else 'both_correct'
            buckets.setdefault((int(cls), group), []).append((path, gi))
            rows.append(dict(image=path, gt_index=gi, class_name=NAMES[cls],
                baseline_correct=int(a), pair_correct=int(matched[1][gi]), full_correct=int(b), group=group))
    with (out/'gt_pairing.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    rng = random.Random(42)
    selected, used = [], set()
    # One seeded image per class x outcome, prioritizing sea cucumber and scallop.
    for cls in (0, 2, 1, 3):
        for group in ('recovered', 'new_failure', 'both_failed', 'both_correct'):
            candidates = sorted(buckets.get((cls, group), []))
            rng.shuffle(candidates)
            chosen = next(((p, gi) for p, gi in candidates if p not in used), None)
            if chosen:
                p, gi = chosen; used.add(p)
                selected.append(dict(image=p, gt_index=gi, class_name=NAMES[cls], group=group))
    (out/'detection_cases').mkdir(exist_ok=True)
    (out/'module_heatmaps').mkdir(exist_ok=True)
    for i, case in enumerate(selected):
        path = case['image']; tag = f'{case["class_name"]}:{case["group"]}:GT{case["gt_index"]}'
        comparison([c[path] for c in collections], path,
                   out/'detection_cases'/f'{i:02d}_{case["class_name"]}_{case["group"]}', args.display_conf, tag, case['gt_index'])
    model = YOLO(manifest['weights']['full_fps']).model.to(args.torch_device).float().eval()
    map_cases = [v for cls in ('holothurian', 'scallop')
                 for v in [s for s in selected if s['class_name'] == cls][:2]]
    for i, case in enumerate(map_cases):
        keys = heatmaps(model, case['image'], out/'module_heatmaps'/f'{i:02d}_{case["class_name"]}_{case["group"]}', next(model.parameters()).device)
        assert sum(k.endswith('_gate') for k in keys) == 2 and len(keys) == 4
    with (out/'cases.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'gt_index', 'class_name', 'group'])
        writer.writeheader(); writer.writerows(selected)
    manifest.update(images=len(collections[0]), gt=len(rows), selected=selected, heatmap_cases=map_cases)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    gallery = ['# '+dataset+'真实案例与内部热图', '',
               '黄色点线框定位本例所选GT；不是模型预测。检测对照使用conf=0.25，热图为内部调制，不是因果归因。', '']
    for i, case in enumerate(selected):
        stem = f'{i:02d}_{case["class_name"]}_{case["group"]}'
        gallery.extend([f'## {stem} — {Path(case["image"]).name}', '',
                        f'![{stem}](detection_cases/{stem}.png)', ''])
    for i, case in enumerate(map_cases):
        stem = f'{i:02d}_{case["class_name"]}_{case["group"]}'
        gallery.extend([f'## 内部热图 {stem}', '', f'![{stem}](module_heatmaps/{stem}.png)', ''])
    (out/'gallery.md').write_text('\n'.join(gallery), encoding='utf-8')
    print(f'COMPLETED {dataset}: {len(selected)} comparisons, {len(map_cases)} heatmaps -> {out}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['duo', 'urpc', 'both'], default='both')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--device', default='1')
    p.add_argument('--display-conf', type=float, default=.25)
    p.add_argument('--out', type=Path, default=ROOT/'reports'/('paper_visualizations_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    args = p.parse_args()
    args.torch_device = select_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for dataset in (['duo', 'urpc'] if args.dataset == 'both' else [args.dataset]):
        run(args, dataset)
    (args.out/'README.md').write_text(
        '# Real prediction comparisons and internal maps\n\n'
        'See each dataset manifest.json for weights, actual image paths, selection reasons and protocol.\n'
        'All images inferred using standard rect validation at conf=0.001. Figures use fixed conf=0.25 by default.\n'
        'Matching: descending score, same class, IoU>=0.5, best unmatched GT, one-to-one.\n'
        'Green=TP; blue dashed=missed GT; magenta=duplicate; purple=class error; orange=localization; red=background.\n'
        'Unmatched predictions: same-class IoU>=0.5 duplicate; otherwise any-class IoU>=0.5 class; '
        'otherwise same-class IoU>=0.1 localization; otherwise background. These are operational categories, not proof of annotation correctness.\n'
        'Seed42 sampling is stratified by class and paired outcome, not a representative prevalence estimate. '
        'GT pairing at a fixed working point is not AP. Annotation-audit candidates are not verified false positives.\n'
        'Heatmaps: full model only; mean-channel UDDCA gate [0,1], SRCF cosine [-1,1], multiplier [0.5,1.5]. '
        'Fixed square LetterBox640 is used for internal maps, unlike batched rect evaluation; raw maps saved as NPZ. '
        'Maps demonstrate modulation, not causal attribution, physical degradation or prediction correctness. '
        'No training, weight edits, or FPS test-time loss replay.\n', encoding='utf-8')
    print(args.out, flush=True)


if __name__ == '__main__':
    main()
