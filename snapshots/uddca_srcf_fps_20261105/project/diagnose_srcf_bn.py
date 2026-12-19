#!/usr/bin/env python3
"""诊断 SRCF 跨数据集增益消失是否由 BatchNorm running-stats 失配导致。

方法（都在 UTDAC test 集上评估 DUO 训练好的权重）：
  A) UDDCA+SRCF (exp109) 正常 eval      —— BN 用 DUO running stats（复现"增益消失"）
  B) UDDCA+SRCF (exp109) BN 强制 batch  —— BN 用 UTDAC 统计量，看增益是否回来
  C) UDDCA-only (exp98)  正常 eval      —— "UDDCA 有效"的参照

结论判读：
  B >> A 且 B ≈ C  → SRCF 的 BN running-stats 失配是主因（FCWF 无 BN，对症）
  B ≈ A            → BN 不是主因，是 SRCF 学到的 cosine-attention 权重本身过拟合 DUO
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ultralytics"))

from ultralytics import YOLO  # noqa: E402

SRCF_CKPT = ROOT / "ultralytics" / "runs" / "detect" / "runs" / "train" / "baseline_exp_25-109" / "weights" / "best.pt"
UDDCA_CKPT = ROOT / "ultralytics" / "runs" / "detect" / "runs" / "train" / "baseline_exp_25-98" / "weights" / "best.pt"
DATA = ROOT / "utdac.yaml"
SPLIT = "test"
WORKERS = 0  # 0 最稳（Windows 上避免 spawn 问题）；test.py 用 8 亦可


def _bn_force_batch_stats(module: nn.Module, inp):
    """Force BatchNorm into train mode so it normalizes with batch stats instead of running stats."""
    module.train()
    return None


def evaluate(ckpt: Path, force_bn_batch: bool, label: str) -> dict:
    assert ckpt.exists(), f"checkpoint 不存在: {ckpt}"
    model = YOLO(str(ckpt))
    handles = []
    if force_bn_batch:
        for m in model.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                handles.append(m.register_forward_pre_hook(_bn_force_batch_stats))
    try:
        metrics = model.val(
            data=str(DATA),
            split=SPLIT,
            imgsz=640,
            batch=16,
            device=0,
            workers=WORKERS,
            plots=False,
            verbose=False,
        )
        rd = metrics.results_dict
        out = {
            "mAP50": float(rd["metrics/mAP50(B)"]),
            "mAP50-95": float(rd["metrics/mAP50-95(B)"]),
            "P": float(rd["metrics/precision(B)"]),
            "R": float(rd["metrics/recall(B)"]),
        }
        print(f"[{label}]  mAP50={out['mAP50']:.4f}  mAP50-95={out['mAP50-95']:.4f}  P={out['P']:.4f}  R={out['R']:.4f}")
        return out
    finally:
        for h in handles:
            h.remove()
        del model


def main() -> None:
    print("=" * 72)
    print("SRCF BatchNorm 跨数据集诊断")
    print(f"data = {DATA}   split = {SPLIT}")
    print("=" * 72)

    a = evaluate(SRCF_CKPT, force_bn_batch=False, label="A UDDCA+SRCF 正常BN(DUO stats)")
    b = evaluate(SRCF_CKPT, force_bn_batch=True, label="B UDDCA+SRCF BN用batch stats(UTDAC)")
    c = evaluate(UDDCA_CKPT, force_bn_batch=False, label="C UDDCA-only 正常BN")

    d_ab = b["mAP50-95"] - a["mAP50-95"]
    d_ca = c["mAP50-95"] - a["mAP50-95"]
    d_ab50 = b["mAP50"] - a["mAP50"]

    print("\n" + "=" * 72)
    print("判读")
    print("=" * 72)
    print(f"B - A (mAP50-95) = {d_ab:+.4f}")
    print(f"B - A (mAP50)    = {d_ab50:+.4f}")
    print(f"C - A (mAP50-95) = {d_ca:+.4f}   <-- UDDCA-only 相对 UDDCA+SRCF 正常eval 的完整增益")
    print()
    if d_ca <= 0.001:
        print("⚠ 注意：UDDCA-only 相对 UDDCA+SRCF 并没有增益（C≈A）。请确认 exp98/exp109 是否就是你说的对照。")
    if d_ab > 0.5 * d_ca and d_ab > 0.005:
        print("=> 结论：BN running-stats 失配是主因。SRCF 的 BN 在 DUO 上估计的统计量迁移到 UTDAC 后失配，")
        print("   吞掉了 UDDCA 的增益。FCWF（无 BN）对症；或给 SRCF 换 GroupNorm / 做 AdaBN。")
    elif d_ab <= 0.005:
        print("=> 结论：BN 不是主因。问题在 SRCF 学到的 cosine-attention 权重本身过拟合 DUO。")
        print("   光去掉 BN 不够，需要更根本地约束 SRCF 的可学部分（FCWF 的加性残差 + 固定核方向）。")
    else:
        print("=> 结论：BN 部分相关，但不是全部。SRCF 同时存在统计失配与注意力过拟合，需要两者都解决。")


if __name__ == "__main__":
    main()
