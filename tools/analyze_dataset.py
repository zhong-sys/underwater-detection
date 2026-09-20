#!/usr/bin/env python3
"""
RUOD 数据集深度分析：直接读取标注文件，统计 bbox 尺寸、宽高比、类别分布、标注质量。
"""
import os
from pathlib import Path
from collections import defaultdict
import numpy as np

DATASET_ROOT = Path("D:/ruod_split_811")
SPLITS = ["train", "val", "test"]
CLASS_NAMES = [
    "holothurian", "echinus", "scallop", "starfish", "fish",
    "corals", "diver", "cuttlefish", "turtle", "jellyfish",
]
# 图像尺寸假设（RUOD 原始图像）
IMG_W, IMG_H = 1920, 1080


def load_labels(split: str):
    """加载一个划分的所有标注，返回 [(img_name, cls_id, cx, cy, w, h)]"""
    label_dir = DATASET_ROOT / "labels" / split
    annotations = []
    empty_count = 0
    for label_file in sorted(label_dir.glob("*.txt")):
        img_name = label_file.stem + ".jpg"
        with open(label_file) as f:
            lines = [l.strip() for l in f if l.strip()]
        if not lines:
            empty_count += 1
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            annotations.append((img_name, cls_id, cx, cy, w, h))
    return annotations, empty_count


def compute_stats(annotations: list, split_name: str) -> dict:
    """计算各统计量"""
    stats = {
        "split": split_name,
        "total_objects": len(annotations),
        "per_class": defaultdict(lambda: {"count": 0, "areas": [], "widths": [], "heights": [], "aspect_ratios": []}),
        "images": set(),
        "image_obj_counts": [],
    }

    for img_name, cls_id, cx, cy, w, h in annotations:
        stats["images"].add(img_name)

        area = w * h  # 归一化面积
        abs_w = w * IMG_W
        abs_h = h * IMG_H
        aspect = w / h if h > 0 else 0

        cls_name = CLASS_NAMES[cls_id]
        stats["per_class"][cls_name]["count"] += 1
        stats["per_class"][cls_name]["areas"].append(area)
        stats["per_class"][cls_name]["widths"].append(abs_w)
        stats["per_class"][cls_name]["heights"].append(abs_h)
        stats["per_class"][cls_name]["aspect_ratios"].append(aspect)

    # 每图目标数
    per_image = defaultdict(int)
    for img_name, *_ in annotations:
        per_image[img_name] += 1
    stats["image_obj_counts"] = list(per_image.values())

    return stats


def main():
    print("=" * 90)
    print("RUOD 数据集深度分析")
    print(f"图像尺寸: {IMG_W}×{IMG_H}")
    print("=" * 90)

    all_stats = {}
    for split in SPLITS:
        print(f"\n加载 {split} 标注...")
        annotations, empty = load_labels(split)
        stats = compute_stats(annotations, split)
        stats["empty_images"] = empty
        all_stats[split] = stats
        print(f"  {len(stats['images'])} 图像, {stats['total_objects']} 目标, {empty} 空标注")

    # ===== 1. 每类 bbox 尺寸分析 =====
    print("\n" + "=" * 90)
    print("一、各类别 BBox 尺寸分布 (绝对像素)")
    print("=" * 90)
    print(f"{'类别':<15s} {'划分':<6s} {'数量':>6s} {'宽均值':>8s} {'宽中位':>8s} {'高均值':>8s} {'高中位':>8s} {'宽/高比':>8s}")
    print("-" * 85)

    for cls_name in CLASS_NAMES:
        for split in SPLITS:
            s = all_stats[split]["per_class"][cls_name]
            if s["count"] == 0:
                continue
            w_mean = np.mean(s["widths"])
            w_med = np.median(s["widths"])
            h_mean = np.mean(s["heights"])
            h_med = np.median(s["heights"])
            ar_mean = np.mean(s["aspect_ratios"])
            print(f"{cls_name:<15s} {split:<6s} {s['count']:>6d} {w_mean:>8.1f} {w_med:>8.1f} {h_mean:>8.1f} {h_med:>8.1f} {ar_mean:>8.2f}")
        print()

    # ===== 2. 跨划分类别分布一致性 =====
    print("=" * 90)
    print("二、跨划分类别分布一致性")
    print("=" * 90)
    print(f"{'类别':<15s} {'Train%':>8s} {'Val%':>8s} {'Test%':>8s} {'最大偏差':>8s} {'评级':>6s}")
    print("-" * 65)

    for cls_name in CLASS_NAMES:
        ratios = []
        for split in SPLITS:
            s = all_stats[split]
            ratio = s["per_class"][cls_name]["count"] / s["total_objects"] * 100
            ratios.append(ratio)
        max_dev = max(ratios) - min(ratios)
        grade = "OK" if max_dev < 1.5 else "WARN" if max_dev < 3.0 else "BAD"
        print(f"{cls_name:<15s} {ratios[0]:>7.2f}% {ratios[1]:>7.2f}% {ratios[2]:>7.2f}% {max_dev:>8.2f}% {grade:>6s}")

    # ===== 3. bbox 尺寸分位数 =====
    print("\n" + "=" * 90)
    print("三、各类别 BBox 面积分位数 (归一化, ‰)")
    print("=" * 90)
    print(f"{'类别':<15s} {'P10':>8s} {'P25':>8s} {'P50':>8s} {'P75':>8s} {'P90':>8s} {'均值':>8s}")
    print("-" * 65)

    for cls_name in CLASS_NAMES:
        all_areas = []
        for split in SPLITS:
            all_areas.extend(all_stats[split]["per_class"][cls_name]["areas"])
        if not all_areas:
            continue
        areas = np.array(all_areas) * 1000  # 转为千分比
        print(f"{cls_name:<15s} {np.percentile(areas,10):>8.2f} {np.percentile(areas,25):>8.2f} "
              f"{np.percentile(areas,50):>8.2f} {np.percentile(areas,75):>8.2f} "
              f"{np.percentile(areas,90):>8.2f} {np.mean(areas):>8.2f}")

    # ===== 4. 每图目标数分布 =====
    print("\n" + "=" * 90)
    print("四、每图目标数分布")
    print("=" * 90)
    for split in SPLITS:
        counts = all_stats[split]["image_obj_counts"]
        print(f"{split:<6s}: min={np.min(counts):>3d}, P25={np.percentile(counts,25):>5.1f}, "
              f"median={np.median(counts):>5.1f}, P75={np.percentile(counts,75):>5.1f}, "
              f"max={np.max(counts):>4d}, mean={np.mean(counts):>5.1f}")

    # ===== 5. 极小/极大目标统计 =====
    print("\n" + "=" * 90)
    print("五、小目标与大目标统计 (按绝对像素面积)")
    print("=" * 90)
    # 小目标: 面积 < 32×32=1024px², 大目标: 面积 > 256×256=65536px²
    print(f"{'类别':<15s} {'小(<32²)%':>10s} {'中%':>8s} {'大(>256²)%':>10s} {'极小(<16²)%':>10s}")
    print("-" * 60)

    for cls_name in CLASS_NAMES:
        all_w = []
        all_h = []
        for split in SPLITS:
            s = all_stats[split]["per_class"][cls_name]
            all_w.extend(s["widths"])
            all_h.extend(s["heights"])
        if not all_w:
            continue
        w = np.array(all_w)
        h = np.array(all_h)
        areas = w * h
        tiny = np.mean(areas < 256) * 100      # <16²
        small = np.mean(areas < 1024) * 100     # <32²
        large = np.mean(areas > 65536) * 100    # >256²
        medium = 100 - small - large
        print(f"{cls_name:<15s} {small:>9.1f}% {medium:>7.1f}% {large:>9.1f}% {tiny:>9.1f}%")

    # ===== 6. 异常标注检测 =====
    print("\n" + "=" * 90)
    print("六、潜在标注问题检测")
    print("=" * 90)

    for split in SPLITS:
        annotations, _ = load_labels(split)
        issues = []
        for img_name, cls_id, cx, cy, w, h in annotations:
            # bbox 超出图像边界
            if cx - w/2 < -0.001 or cx + w/2 > 1.001 or cy - h/2 < -0.001 or cy + h/2 > 1.001:
                issues.append((img_name, f"bbox out of bounds: cx={cx:.4f},cy={cy:.4f},w={w:.4f},h={h:.4f}"))
            # bbox 面积过小
            if w * h < 1e-6:
                issues.append((img_name, f"zero-area bbox: w={w:.6f},h={h:.6f}"))
            # bbox 面积过大
            if w > 0.99 or h > 0.99:
                issues.append((img_name, f"overly large bbox: w={w:.4f},h={h:.4f}"))

        if issues:
            print(f"\n  {split}: {len(issues)} 个潜在问题")
            for img, issue in issues[:10]:
                print(f"    {img}: {issue}")
            if len(issues) > 10:
                print(f"    ... 还有 {len(issues)-10} 个")
        else:
            print(f"  {split}: 未发现明显问题")

    print("\n✅ 分析完成。")


if __name__ == "__main__":
    main()
