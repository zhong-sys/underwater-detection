"""Read-only FP32 task-gradient and fusion snapshot audit (train split only).

Example:
python tools/diagnose_uddca_srcf_gradients.py --weights best.pt --data duo.yaml --device 0 --output reports/gradient_audit/duo
Multiple --weights share the exact same saved sample manifest. No optimizer is constructed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.modules.block import C3k2
from ultralytics.nn.modules.conv import Concat
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.modules.srcf import SRCF
from ultralytics.nn.modules.uddca import CSP_UDDCAConv, UDDCAConv
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import YAML
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import init_seeds


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_sha(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def distribution(values):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = x[np.isfinite(x)]
    if not len(finite):
        return dict(mean=None, std=None, p5=None, p50=None, p95=None, valid_values=0, invalid_values=len(x))
    q = np.percentile(finite, [5, 50, 95])
    return dict(mean=float(finite.mean()), std=float(finite.std()), p5=float(q[0]),
                p50=float(q[1]), p95=float(q[2]), valid_values=len(finite), invalid_values=len(x)-len(finite))


class ExactDistributions:
    """Exact pooled quantiles on temporary disk-backed arrays; no subsampling or histogram bins."""
    def __init__(self, folder):
        self.folder, self.entries = Path(folder), {}
        self.batch_stats = {}

    def add(self, key, value):
        array = value.detach().float().cpu().contiguous().numpy().reshape(-1)
        stats = distribution(array)
        self.batch_stats[key] = stats
        entry = self.entries.setdefault(key, dict(path=self.folder / f"{len(self.entries)}.bin",
            count=0, invalid=0, total=0.0, squares=0.0))
        finite = array[np.isfinite(array)]
        entry["count"] += len(finite)
        entry["invalid"] += len(array)-len(finite)
        entry["total"] += float(np.sum(finite, dtype=np.float64))
        entry["squares"] += float(np.square(finite.astype(np.float64)).sum())
        with entry["path"].open("ab") as f:
            finite.tofile(f)

    def finalize(self):
        result = {}
        for key, e in self.entries.items():
            n = e["count"]
            if not n:
                result[key] = distribution([])
                result[key]["invalid_values"] = e["invalid"]
                continue
            values = np.memmap(e["path"], dtype=np.float32, mode="r+", shape=(n,))
            q = np.percentile(values, [5, 50, 95], overwrite_input=True)
            mean = e["total"] / n
            result[key] = dict(mean=mean, std=max(e["squares"]/n-mean*mean, 0)**0.5,
                p5=float(q[0]), p50=float(q[1]), p95=float(q[2]), valid_values=n, invalid_values=e["invalid"])
            values._mmap.close()
        return result


def rms(x):
    return x.float().square().mean(dim=(1, 2, 3)).sqrt()


class FusionHooks:
    def __init__(self, model, store):
        self.store, self.handles, self.cache, self.shapes = store, [], {}, {}
        for name, module in model.named_modules():
            if isinstance(module, UDDCAConv):
                self.pre(module, name, lambda a: dict(x=a[0].detach()))
                for suffix, sub in (("feat", module.enhance), ("Gs", module.gate.local_gate),
                                    ("Gc", module.gate.channel_gate), ("gate", module.gate)):
                    self.capture(sub, name, suffix)
                self.handles.append(module.register_forward_hook(self.uddca(name)))
            elif type(module) is SRCF:
                self.pre(module, name, lambda a: dict(high=a[0][0].detach(), low=a[0][1].detach()))
                self.capture(module.high_proj, name, "high_proj")
                self.capture(module.low_proj, name, "low_proj")
                self.handles.append(module.register_forward_hook(self.srcf(name)))

    def pre(self, module, name, transform):
        def hook(m, args):
            self.cache[name] = transform(args)
        self.handles.append(module.register_forward_pre_hook(hook))

    def capture(self, module, name, key):
        def hook(m, args, out):
            self.cache[name][key] = out.detach()
        self.handles.append(module.register_forward_hook(hook))

    def uddca(self, name):
        @torch.no_grad()
        def hook(m, args, out):
            c = self.cache.pop(name)
            weight = 0.5 + c["gate"]
            delta = m.gamma.detach() * weight * c["feat"]
            torch.testing.assert_close(out.detach(), c["x"] + delta, rtol=1e-6, atol=1e-7)
            for key, x in (("gamma", m.gamma), ("Gs", c["Gs"]), ("Gc", c["Gc"]), ("weight", weight)):
                self.store.add(name + "." + key, x)
            numerator, denominator = rms(delta), rms(c["x"])
            ratio = torch.where(denominator > 0, numerator / denominator, torch.full_like(denominator, float("nan")))
            self.store.add(name + ".residual_to_input_rms", ratio)
        return hook

    def srcf(self, name):
        @torch.no_grad()
        def hook(m, args, out):
            c = self.cache.pop(name)
            # Captured actual projection outputs; no repeated projection/BN forward.
            cosine = (F.normalize(c["high_proj"], dim=1, eps=1e-6) *
                      F.normalize(c["low_proj"], dim=1, eps=1e-6)).sum(1, keepdim=True)
            alpha = 0.5 * m.alpha_logit.detach().sigmoid()
            weight = 1 + alpha * cosine
            low_mod = out.detach()[:, c["high"].shape[1]:]
            torch.testing.assert_close(low_mod, c["low"] * weight, rtol=1e-6, atol=1e-7)
            for key, x in (("alpha", alpha), ("cosine", cosine), ("weight", weight),
                           ("high_rms", rms(c["high"])), ("low_rms", rms(c["low"])),
                           ("low_mod_rms", rms(low_mod))):
                self.store.add(name + "." + key, x)
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def locate_groups(model):
    """Resolve P3 by Detect.f, UDDCA by type and observed stride, never assume layer 16."""
    head = model.model[-1]
    if type(head) is not Detect or head.end2end:
        raise ValueError("Expected original non-end2end Detect head, no experimental head.")
    stages = [(i, m) for i, m in enumerate(model.model) if type(m) is CSP_UDDCAConv]
    srcfs = [(i, m) for i, m in enumerate(model.model) if type(m) is SRCF]
    if len(stages) != 2 or len(srcfs) != 1:
        raise ValueError("Expected exactly two CSP_UDDCAConv stages and one SRCF.")
    p3_index = head.f[0]
    p3 = model.model[p3_index]
    if type(p3) is not C3k2 or p3.f != -1 or type(model.model[p3_index-1]) is not Concat:
        raise ValueError("P3 detection source must be a post-fusion C3k2.")
    p3_concat = model.model[p3_index-1]
    if stages[1][0] not in p3_concat.f:
        raise ValueError("P3 fusion does not consume the second UDDCA stage.")
    groups = OrderedDict()
    for key, (i, m) in zip(("A_P2_UDDCA", "B_P3_UDDCA"), stages):
        groups[key] = [(f"model.{i}.{k}", p) for k, p in m.named_parameters()]
    i, srcf = srcfs[0]
    groups["C_SRCF_projections"] = [(f"model.{i}.{k}", p) for k, p in srcf.named_parameters()
                                   if k.startswith(("high_proj.", "low_proj."))]
    groups["D_P3_postfusion_C3k2"] = [(f"model.{p3_index}.{k}", p) for k, p in p3.named_parameters()]
    metadata = dict(uddca=[dict(index=i, type=type(m).__name__, from_=m.f) for i,m in stages],
        srcf=dict(index=i, type=type(srcf).__name__, from_=srcf.f),
        p3=dict(index=p3_index, type=type(p3).__name__, from_=p3.f,
                fusion_from=p3_concat.f, detection_sources=head.f),
        parameters={key:[dict(name=n, shape=list(p.shape), numel=p.numel()) for n,p in pairs]
                    for key,pairs in groups.items()})
    return groups, metadata, stages, p3_index


def gradient_metrics(pairs, cls_grads, reg_grads, lookup, eps):
    cc = rr = cr = 0.0
    excluded, cls_missing, reg_missing = [], [], []
    for name, parameter in pairs:
        j = lookup[id(parameter)]
        c, r = cls_grads[j], reg_grads[j]
        if c is None and r is None:
            excluded.append(name)
            continue
        if c is None: cls_missing.append(name)
        if r is None: reg_missing.append(name)
        if c is not None: cc += float(c.double().square().sum())
        if r is not None: rr += float(r.double().square().sum())
        if c is not None and r is not None: cr += float((c.double()*r.double()).sum())
    nc, nr = cc**0.5, rr**0.5
    return dict(cls_norm=nc, reg_norm=nr, norm_ratio=nc/nr if nr > eps else None,
        cosine=cr/(nc*nr) if nc > eps and nr > eps else None,
        dot_cls_total=cc+cr, dot_reg_total=rr+cr, dot_cls_reg=cr,
        cosine_valid=nc > eps and nr > eps, excluded_both_unused=excluded,
        cls_missing_zero_filled=cls_missing, reg_missing_zero_filled=reg_missing)


def summarize_gradients(rows, groups):
    result = {}
    for key in groups:
        values = [r["gradients"][key] for r in rows]
        item = {}
        for metric in ("cls_norm", "reg_norm", "norm_ratio", "cosine", "dot_cls_total", "dot_reg_total"):
            x = [v[metric] for v in values if v[metric] is not None and np.isfinite(v[metric])]
            q = np.percentile(x, [25, 50, 75]) if x else [None]*3
            item[metric] = dict(valid_batches=len(x), q25=float(q[0]) if x else None,
                median=float(q[1]) if x else None, q75=float(q[2]) if x else None)
            if metric in ("cosine", "dot_cls_total", "dot_reg_total"):
                item[metric]["negative_fraction"] = sum(v < 0 for v in x)/len(x) if x else None
        result[key] = item
    return result


def create_samples(args, output):
    data = check_det_dataset(args.data, autodownload=False)
    dataset = YOLODataset(img_path=data["train"], data=data, imgsz=640, batch_size=args.batch,
        hyp=get_cfg(), augment=False, rect=False, cache=False, stride=32, pad=0.0,
        prefix="diagnostic train only: ", task="detect")
    if dataset.augment or dataset.rect:
        raise AssertionError("Augmentation/rect sorting unexpectedly enabled")
    count = args.batch * args.num_batches
    if len(dataset) < count:
        raise ValueError(f"Need {count} train images without replacement, only {len(dataset)} available")
    # Draw without replacement using seed42, then fix lexicographic order. Never shuffle loader.
    sorted_indices = sorted(range(len(dataset)), key=lambda i: dataset.im_files[i])
    selected = np.random.default_rng(42).choice(len(sorted_indices), count, replace=False)
    indices = sorted((sorted_indices[int(i)] for i in selected), key=lambda i: dataset.im_files[i])
    manifest = dict(seed=42, split="train", batch=args.batch, num_batches=args.num_batches, imgsz=640,
        data=str(Path(args.data).resolve()), sampling="seed42 random without replacement; then sorted paths",
        augment=False, shuffle=False, multi_scale=False, rect=False,
        transforms=[type(t).__name__ for t in dataset.transforms.transforms],
        images=[dict(order=j, batch=j//args.batch, path=dataset.im_files[i],
                     sha256=file_sha(dataset.im_files[i])) for j,i in enumerate(indices)])
    manifest_path = output / "samples.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing manifest differs; use a new output directory")
    else:
        write_json(manifest_path, manifest)
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch, shuffle=False, num_workers=0,
                        collate_fn=dataset.collate_fn, drop_last=True, pin_memory=False)
    return data, loader, manifest


def audit_checkpoint(weight, args, data, loader, manifest, folder):
    folder.mkdir(parents=True, exist_ok=False)
    weight = Path(weight).resolve()
    checkpoint_hash = file_sha(weight)
    model, checkpoint = load_checkpoint(str(weight), device=args.device, fuse=False)
    model.float().eval()
    canonical = YAML.load(ROOT / "yolo11n-uddca-srcf-p5p4-only.yaml")
    for key in ("backbone", "head", "scales"):
        if model.yaml.get(key) != canonical.get(key):
            raise ValueError(f"Checkpoint is not fixed original UDDCA+SRCF: {key} mismatch")
    if getattr(model, "uapc", None) is not None or getattr(model, "unit_module", None) is not None:
        raise ValueError("Frontend present; do not silently remove a trained module")
    if model.yaml.get("input_processor", "none") != "none":
        raise ValueError("Non-neutral input processor setting")
    enabled_extras = [k for k,v in model.yaml.items() if isinstance(v, dict) and v.get("enabled", False)]
    if enabled_extras:
        raise ValueError(f"Extra enabled model settings: {enabled_extras}")
    train_args = checkpoint.get("train_args", {})
    model.args = get_cfg(overrides={k:v for k,v in train_args.items() if k in vars(get_cfg())})
    if model.args.cls_loss_type != "bce" or getattr(model, "class_weights", None) is not None:
        raise ValueError("Expected original unweighted classification BCE")
    groups, topology, stages, p3_index = locate_groups(model)
    parameters = list(dict((id(p), p) for pairs in groups.values() for _,p in pairs).values())
    lookup = {id(p):i for i,p in enumerate(parameters)}
    # Checkpoints stripped for inference freeze all parameters; explicitly restore chosen ones.
    for p in model.parameters():
        p.requires_grad_(id(p) in lookup)
    head = model.model[-1]
    head.training = True  # ONLY parent flag: children (including every BN) remain in eval.
    assert not any(m.training for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    training_flags = {n:m.training for n,m in model.named_modules()}
    before = state_sha(model)
    criterion = model.init_criterion()
    if type(criterion) is not v8DetectionLoss or criterion.cls_loss_type != "bce" or any(
        getattr(criterion,k,False) for k in ("fps_enabled", "high_iou_enabled", "cdpa_enabled")):
        raise ValueError("Expected unchanged v8DetectionLoss BCE+CIoU+DFL+TAL")
    if head.nc != len(data["names"]):
        raise ValueError("Checkpoint class count and data YAML differ")
    # Fail on a future loss layout change instead of blindly indexing a new vector.
    source = inspect.getsource(type(criterion).get_assigned_targets_and_loss)
    required = ("loss[0] *= self.hyp.box", "loss[1] *= self.hyp.cls", "loss[2] *= self.hyp.dfl")
    if not all(text in source for text in required):
        raise RuntimeError("Loss layout changed; re-audit box/cls/dfl mapping before diagnosis")
    metadata = dict(checkpoint=str(weight), checkpoint_sha256=checkpoint_hash, topology=topology,
        scope="single checkpoint snapshot, not optimization history", saved_epoch=checkpoint.get("epoch"),
        saved_train_metrics=checkpoint.get("train_metrics"), source_data=train_args.get("data"),
        selected_parameters=sum(p.numel() for p in parameters), precision="FP32; AMP disabled",
        model_mode="eval; only Detect.training=True to return raw dict, head children remain eval",
        loss_order=["box", "cls", "dfl"], loss_gains={k:getattr(model.args,k) for k in ("box","cls","dfl")},
        loss_definition="L_cls=loss[cls]; L_reg=loss[box]+loss[dfl]; original gains, TAL normalization and batch scaling",
        normalizer="target_scores_sum=max(sum(TAL target_scores),1), unmodified criterion",
        direction_semantics="dot(g_task,g_cls+g_reg)<0: negative total gradient locally increases task loss for this group; not a momentum/decay SGD update",
        norm_epsilon=args.norm_eps, near_zero_policy="cosine undefined if either group norm <= norm_epsilon; not a conflict threshold",
        quantiles="exact empirical percentiles; pooled feature samples disk-backed temporarily; no approximate sampling",
        state_sha256_before=before)
    write_json(folder / "metadata.json", metadata)
    shapes, shape_handles = {}, []
    for index in [stages[0][0], stages[1][0], p3_index]:
        def shape_hook(m,a,o,index=index): shapes[index] = list(o.shape)
        shape_handles.append(model.model[index].register_forward_hook(shape_hook))
    assigner_calls = []
    def assignment_hook(m,a,o):
        assigner_calls.append(dict(foreground=int(o[3].sum()), target_scores_sum=float(o[2].sum())))
    assignment_handle = criterion.assigner.register_forward_hook(assignment_hook)
    rows = []
    try:
        with tempfile.TemporaryDirectory(prefix="_exact_stats_", dir=folder) as temporary:
            store = ExactDistributions(temporary)
            hooks = FusionHooks(model, store)
            try:
                with (folder / "batches.jsonl").open("w", encoding="utf-8") as raw:
                    for index, batch in enumerate(loader):
                        assert index < args.num_batches
                        expected = [r["path"] for r in manifest["images"][index*args.batch:(index+1)*args.batch]]
                        assert list(batch["im_file"]) == expected
                        batch = {k:(v.to(args.device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
                        batch["img"] = batch["img"].float()/255
                        assert list(batch["img"].shape) == [args.batch,3,640,640]
                        store.batch_stats = {}
                        assigner_calls.clear()
                        with torch.enable_grad(), torch.autocast(device_type=args.device.type, enabled=False):
                            predictions = model(batch["img"])
                            if not isinstance(predictions, dict) or not {"boxes","scores","feats"}.issubset(predictions):
                                raise TypeError("Expected original raw Detect output dict, never decoded inference predictions")
                            losses, detached = criterion(predictions, batch)  # ONE forward, ONE TAL assignment.
                            assert losses.shape == (3,) and len(assigner_calls) == 1
                            if not torch.isfinite(losses).all(): raise FloatingPointError("Non-finite detection losses")
                            l_cls, l_reg = losses[1], losses[0]+losses[2]
                            gc = torch.autograd.grad(l_cls, parameters, retain_graph=True, allow_unused=True)
                            gr = torch.autograd.grad(l_reg, parameters, allow_unused=True)
                        assert all(p.grad is None for p in model.parameters())
                        assert shapes[stages[0][0]][-2:] == [160,160]  # observed P2 stride4
                        assert shapes[stages[1][0]][-2:] == [80,80] and shapes[p3_index][-2:] == [80,80]
                        row = dict(batch=index, paths=expected, input_shape=list(batch["img"].shape),
                            loss_vector_batch_scaled=losses.detach().cpu().tolist(), loss_items_before_batch_scale=detached.cpu().tolist(),
                            L_cls=float(l_cls.detach()), L_reg=float(l_reg.detach()), assignment=assigner_calls[0],
                            TAL_calls=1, gradients={key:gradient_metrics(pairs,gc,gr,lookup,args.norm_eps) for key,pairs in groups.items()},
                            fusion=store.batch_stats)
                        raw.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                        raw.flush()
                        rows.append(row)
                        print(f"{weight.parent.parent.name}: batch {index+1}/{args.num_batches}; " +
                              "; ".join(f"{k} cos={v['cosine']:.4f}" if v['cosine'] is not None else f"{k} cos=undefined"
                                        for k,v in row["gradients"].items()), flush=True)
                        del predictions, losses, detached, l_cls, l_reg, gc, gr, batch
            finally:
                hooks.close()
            fusion_summary = store.finalize()
    finally:
        assignment_handle.remove()
        for h in shape_handles: h.remove()
    assert len(rows) == args.num_batches
    after = state_sha(model)
    assert before == after, "Model parameters/buffers changed during read-only diagnosis"
    assert training_flags == {n:m.training for n,m in model.named_modules()}
    assert file_sha(weight) == checkpoint_hash, "Checkpoint file changed"
    summary = dict(metadata=metadata, batches=len(rows), samples=len(manifest["images"]),
        observed_shapes={str(k):v for k,v in shapes.items()}, gradients=summarize_gradients(rows,groups),
        fusion=fusion_summary, state_sha256_after=after, state_unchanged=True, checkpoint_unchanged=True,
        all_parameter_grad_fields_none=True, optimizer_created=False, optimizer_steps=0, EMA_updates=0,
        warnings=["Snapshot only; negative cosine alone does not prove harm.",
            "Frozen BN measures gradients at checkpoint eval statistics, not original train-mode batch statistics.",
            "Direction dot products describe a local plain-gradient counterfactual, not actual momentum/weight-decay updates.",
            "No foreground/background feature analysis; cosine similarity does not establish target saliency.",
            "Different branch RMS is descriptive, not an error criterion; no automatic conflict threshold.",
            "Absence of an observed anomaly cannot exclude generalization problems."])
    write_json(folder / "summary.json", summary)
    with (folder / "gradients.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=["batch","group","cls_norm","reg_norm","norm_ratio","cosine","dot_cls_total","dot_reg_total","cosine_valid"])
        writer.writeheader()
        for row in rows:
            for key,v in row["gradients"].items(): writer.writerow({"batch":row["batch"],"group":key,**{k:v[k] for k in writer.fieldnames[2:]}})
    write_report(folder, summary)
    return str(folder / "summary.json")


def write_report(folder, summary):
    lines = ["# UDDCA+SRCF 分类—回归梯度及融合诊断", "", "## 实际观察", "",
        f"权重：{summary['metadata']['checkpoint']}",
        f"仅train划分：{summary['samples']}张、{summary['batches']}个batch，seed42、FP32、640，无随机增强/打乱。",
        "原始损失向量顺序box/cls/dfl；分类与回归取自同一次前向和同一次TAL分配。", "",
        "| 参数组 | cos中位数 [Q25,Q75] | 有效batch | 负cos比例 | cls/reg范数比中位数 | cls方向dot<0 | reg方向dot<0 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    def fmt(x): return "不可判定" if x is None else f"{x:.5g}"
    for key,v in summary["gradients"].items():
        c=v["cosine"]
        lines.append(f"| {key} | {fmt(c['median'])} [{fmt(c['q25'])},{fmt(c['q75'])}] | {c['valid_batches']} | "
                     f"{fmt(c['negative_fraction'])} | {fmt(v['norm_ratio']['median'])} | "
                     f"{fmt(v['dot_cls_total']['negative_fraction'])} | {fmt(v['dot_reg_total']['negative_fraction'])} |")
    lines += ["", "融合分布均为全样本精确统计（std为总体标准差），不是batch分位数的平均。RMS按每图C/H/W均方根计算。", "",
              "| 量 | mean | std | P5 | P50 | P95 |", "|---|---:|---:|---:|---:|---:|"]
    for key,v in summary["fusion"].items():
        lines.append("| " + key + " | " + " | ".join(fmt(v[k]) for k in ("mean","std","p5","p50","p95")) + " |")
    lines += ["", "## 可能机制", "",
        "在某参数组上，若任务与总梯度的dot为负，则普通负总梯度方向对该任务存在局部一阶上升分量；需要后续对照才可判断是否值得处理。负余弦也可能由范数不对称而被总方向抵消。",
        "投影相似度、残差比例和两路RMS描述当前特征与调制幅度，不能单独用于判定融合错误。", "",
        "## 当前证据不能支持的判断", "",
        "没有早/中期权重或配对干预时，不能推断整个优化过程、实际SGD更新伤害或对test泛化的因果影响。未读取test。",
        "不以gamma为负、weight接近1、两路RMS不同直接判错；没有前景背景分析，不能把高相似度解释为目标突出。",
        "不跨不同参数组计算任务余弦，不把独立训练模型的通道当作逐一语义对应。无显著异常也不排除泛化问题。", "",
        "## 状态与证据", "",
        "参数与buffers诊断前后SHA256一致，checkpoint文件SHA256一致；所有parameter.grad均为空。无优化器、无step、无EMA更新。",
        "batches.jsonl保留每batch损失、一次TAL计数、参数缺失/排除情况和精确门控分布；gradients.csv保留原始梯度标量；summary.json保留完整汇总。",
        "范数<=1e-12默认只作为数值不可判定条件（可用--norm-eps指定），不是人为冲突结论阈值。"]
    (folder / "report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", nargs="+", required=True, help="one or several same-architecture checkpoint snapshots")
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--num-batches", "--num_batches", dest="num_batches", type=int, default=32)
    parser.add_argument("--output", required=True)
    parser.add_argument("--norm-eps", type=float, default=1e-12)
    args = parser.parse_args()
    if args.batch < 1 or args.num_batches < 1 or args.norm_eps < 0: parser.error("Invalid batch/count/epsilon")
    args.device = torch.device("cpu" if args.device == "cpu" else f"cuda:{args.device}")
    init_seeds(42, deterministic=True)
    torch.set_num_threads(1)
    output = Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    data, loader, manifest = create_samples(args,output)
    reports = []
    for index, weight in enumerate(args.weights):
        folder = output / f"{index:02d}_{Path(weight).parent.parent.name}_{Path(weight).stem}"
        reports.append(audit_checkpoint(weight,args,data,loader,manifest,folder))
    write_json(output / "index.json",dict(reports=reports,samples=str(output/"samples.json"),
        scope="multiple supplied snapshots, same samples" if len(reports)>1 else "one best checkpoint snapshot only",
        comparisons="Only matching groups across checkpoints; independent models are not channel-wise semantic counterparts."))


if __name__ == "__main__":
    main()
