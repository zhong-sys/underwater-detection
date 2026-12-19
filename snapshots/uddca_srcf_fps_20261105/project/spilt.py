# -*- coding: utf-8 -*-
"""
RUOD 8:1:1 split script with image-count, object-count, class-count and
density-distribution constraints.

The splitter builds a stratification key for every image:
    dominant_class + density_bin

Each stratum is split with multiple candidate seeds, scored globally, and the
lowest-score split is selected. The script then writes:
    - ruod.yaml
    - split_stats.csv
    - split_manifest.csv
"""

import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


# ====================== Edit paths here when needed ======================

DATASET_ROOT = "D:/ruod_1"
OUTPUT_ROOT = str(Path(DATASET_ROOT).parent / "ruod_split_811")

SPLIT_RATIO = (0.8, 0.1, 0.1)
SPLIT_NAMES = ("train", "val", "test")
SEEDS = (0, 1, 2, 3, 4, 5, 10, 42, 123, 2024, 3407)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
OVERWRITE = True

CLASS_NAMES = [
    "holothurian",
    "echinus",
    "scallop",
    "starfish",
    "fish",
    "corals",
    "diver",
    "cuttlefish",
    "turtle",
    "jellyfish",
]

# Small classes called out in the current split diagnosis.
MIN_VAL_TEST_CLASSES = ("diver", "cuttlefish", "turtle")

# ========================================================================


def find_images(image_dir: Path) -> List[Path]:
    images = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(images)


def read_yolo_label(label_path: Path, nc: int) -> List[int]:
    counts = [0] * nc

    if not label_path.exists():
        return counts

    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(float(parts[0]))
            except ValueError:
                continue
            if 0 <= cls_id < nc:
                counts[cls_id] += 1

    return counts


def density_bin(num_objects: int) -> str:
    if num_objects == 0:
        return "empty"
    if num_objects <= 2:
        return "low"
    if num_objects <= 5:
        return "medium"
    if num_objects <= 10:
        return "high"
    return "very_high"


def dominant_class(counts: Sequence[int]) -> str:
    if sum(counts) == 0:
        return "empty"
    max_count = max(counts)
    return str(next(i for i, c in enumerate(counts) if c == max_count))


def build_samples(image_dir: Path, label_dir: Path, nc: int) -> List[Dict]:
    images = find_images(image_dir)
    if not images:
        raise RuntimeError(f"No images found under: {image_dir}")

    samples = []
    missing_labels = 0
    empty_labels = 0

    for img_path in images:
        rel = img_path.relative_to(image_dir)
        label_path = label_dir / rel.with_suffix(".txt")

        if not label_path.exists():
            missing_labels += 1

        counts = read_yolo_label(label_path, nc)
        num_objects = sum(counts)

        if num_objects == 0:
            empty_labels += 1

        d_class = dominant_class(counts)
        d_bin = density_bin(num_objects)

        samples.append(
            {
                "image": img_path,
                "label": label_path,
                "relative": rel,
                "counts": counts,
                "num_objects": num_objects,
                "dominant_class": d_class,
                "density_bin": d_bin,
                "stratify_key": f"{d_class}_{d_bin}",
            }
        )

    print(f"Found images: {len(samples)}")
    print(f"Missing label files: {missing_labels}")
    print(f"Empty/missing-label images: {empty_labels}")

    return samples


def target_split_sizes(n: int, ratios: Sequence[float]) -> Dict[str, int]:
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    n_test = n - n_train - n_val
    return {"train": n_train, "val": n_val, "test": n_test}


def allocate_group_counts(n: int, ratios: Sequence[float]) -> Dict[str, int]:
    raw = [n * r for r in ratios]
    base = [int(x) for x in raw]
    remain = n - sum(base)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - base[i], reverse=True)
    for i in order[:remain]:
        base[i] += 1
    return dict(zip(SPLIT_NAMES, base))


def rebalance_sizes(splits: Dict[str, List[Dict]], target_sizes: Dict[str, int], seed: int) -> None:
    rng = random.Random(seed)

    def surplus_names() -> List[str]:
        return [name for name in SPLIT_NAMES if len(splits[name]) > target_sizes[name]]

    def deficit_names() -> List[str]:
        return [name for name in SPLIT_NAMES if len(splits[name]) < target_sizes[name]]

    while surplus_names() and deficit_names():
        src = max(surplus_names(), key=lambda name: len(splits[name]) - target_sizes[name])
        dst = max(deficit_names(), key=lambda name: target_sizes[name] - len(splits[name]))
        sample = choose_rebalance_sample(splits[src], splits[dst], rng)
        splits[src].remove(sample)
        splits[dst].append(sample)


def choose_rebalance_sample(src_samples: List[Dict], dst_samples: List[Dict], rng: random.Random) -> Dict:
    if not src_samples:
        raise RuntimeError("Cannot rebalance from an empty split")

    dst_keys = {s["stratify_key"] for s in dst_samples}
    preferred = [s for s in src_samples if s["stratify_key"] in dst_keys]
    candidates = preferred if preferred else src_samples
    return rng.choice(candidates)


def split_once(samples: List[Dict], ratios: Sequence[float], seed: int) -> Dict[str, List[Dict]]:
    rng = random.Random(seed)
    groups: Dict[str, List[Dict]] = defaultdict(list)

    for sample in samples:
        groups[sample["stratify_key"]].append(sample)

    splits = {name: [] for name in SPLIT_NAMES}

    # Larger groups first makes global size correction smaller and more stable.
    for _, group_samples in sorted(groups.items(), key=lambda item: len(item[1]), reverse=True):
        group_samples = group_samples[:]
        rng.shuffle(group_samples)
        counts = allocate_group_counts(len(group_samples), ratios)

        start = 0
        for split_name in SPLIT_NAMES:
            end = start + counts[split_name]
            splits[split_name].extend(group_samples[start:end])
            start = end

    rebalance_sizes(splits, target_split_sizes(len(samples), ratios), seed)
    return splits


def sum_class_counts(samples: Iterable[Dict], nc: int) -> List[int]:
    counts = [0] * nc
    for sample in samples:
        for i, c in enumerate(sample["counts"]):
            counts[i] += c
    return counts


def density_counts(samples: Iterable[Dict]) -> Dict[str, int]:
    bins = {"empty": 0, "low": 0, "medium": 0, "high": 0, "very_high": 0}
    for sample in samples:
        bins[sample["density_bin"]] += 1
    return bins


def squared_relative_error(actual: float, target: float, denom: float) -> float:
    return ((actual - target) / max(denom, 1.0)) ** 2


def score_split(splits: Dict[str, List[Dict]], samples: List[Dict], nc: int, ratios: Sequence[float]) -> float:
    total_images = len(samples)
    total_cls = sum_class_counts(samples, nc)
    total_objects = sum(total_cls)
    total_avg = total_objects / max(total_images, 1)
    total_density = density_counts(samples)

    total_score = 0.0
    min_class_indices = [CLASS_NAMES.index(name) for name in MIN_VAL_TEST_CLASSES if name in CLASS_NAMES]

    for ratio, split_name in zip(ratios, SPLIT_NAMES):
        split_samples = splits[split_name]
        split_images = len(split_samples)
        split_cls = sum_class_counts(split_samples, nc)
        split_objects = sum(split_cls)
        split_avg = split_objects / max(split_images, 1)
        split_density = density_counts(split_samples)

        target_images = total_images * ratio
        target_objects = total_objects * ratio

        image_loss = squared_relative_error(split_images, target_images, total_images)
        object_loss = squared_relative_error(split_objects, target_objects, total_objects)
        avg_loss = ((split_avg - total_avg) / max(total_avg, 1.0)) ** 2

        class_loss = 0.0
        for i in range(nc):
            target_cls = total_cls[i] * ratio
            class_loss += squared_relative_error(split_cls[i], target_cls, max(total_cls[i], 1))

        density_loss = 0.0
        for bin_name, total_bin_count in total_density.items():
            target_bin = total_bin_count * ratio
            density_loss += squared_relative_error(split_density[bin_name], target_bin, max(total_bin_count, 1))

        rare_penalty = 0.0
        if split_name in ("val", "test"):
            for cls_idx in min_class_indices:
                target_cls = total_cls[cls_idx] * ratio
                # Penalize large undersampling more than harmless oversampling.
                if split_cls[cls_idx] < target_cls:
                    rare_penalty += ((target_cls - split_cls[cls_idx]) / max(target_cls, 1.0)) ** 2

        total_score += (
            5.0 * image_loss
            + 8.0 * object_loss
            + 2.0 * avg_loss
            + 3.0 * class_loss
            + 1.0 * density_loss
            + 4.0 * rare_penalty
        )

    return total_score


def choose_best_split(samples: List[Dict], nc: int, ratios: Sequence[float]) -> Tuple[int, float, Dict[str, List[Dict]]]:
    best_seed = None
    best_score = float("inf")
    best_splits = None

    for seed in SEEDS:
        splits = split_once(samples, ratios, seed)
        score = score_split(splits, samples, nc, ratios)
        print(f"seed={seed:<5} score={score:.8f}")
        if score < best_score:
            best_seed = seed
            best_score = score
            best_splits = splits

    if best_seed is None or best_splits is None:
        raise RuntimeError("Failed to generate a split")

    return best_seed, best_score, best_splits


def safe_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.copy2(src, dst)


def copy_split_files(splits: Dict[str, List[Dict]], output_root: Path) -> None:
    for split_name in SPLIT_NAMES:
        for sample in splits[split_name]:
            img_dst = output_root / "images" / split_name / sample["relative"].name
            label_dst = output_root / "labels" / split_name / sample["relative"].with_suffix(".txt").name

            safe_copy(sample["image"], img_dst)
            label_dst.parent.mkdir(parents=True, exist_ok=True)

            if sample["label"].exists():
                safe_copy(sample["label"], label_dst)
            else:
                label_dst.write_text("", encoding="utf-8")


def write_yaml(output_root: Path, class_names: List[str]) -> None:
    names_text = "\n".join(f"  {i}: {name}" for i, name in enumerate(class_names))
    content = f"""path: {output_root.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
{names_text}

nc: {len(class_names)}
"""
    (output_root / "ruod.yaml").write_text(content, encoding="utf-8")


def write_stats(output_root: Path, splits: Dict[str, List[Dict]], class_names: List[str], total_images: int) -> None:
    stats_path = output_root / "split_stats.csv"
    nc = len(class_names)

    header = [
        "split",
        "num_images",
        "image_ratio",
        "num_objects",
        "object_ratio",
        "avg_objects_per_image",
        "empty_images",
        "low_images",
        "medium_images",
        "high_images",
        "very_high_images",
    ]
    for name in class_names:
        header.extend([f"{name}_objects", f"{name}_object_ratio"])

    total_objects = sum(sum_class_counts([s for split in splits.values() for s in split], nc))

    with stats_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for split_name in SPLIT_NAMES:
            split_samples = splits[split_name]
            cls_counts = sum_class_counts(split_samples, nc)
            num_objects = sum(cls_counts)
            d_counts = density_counts(split_samples)

            row = [
                split_name,
                len(split_samples),
                round(len(split_samples) / max(total_images, 1), 6),
                num_objects,
                round(num_objects / max(total_objects, 1), 6),
                round(num_objects / max(len(split_samples), 1), 6),
                d_counts["empty"],
                d_counts["low"],
                d_counts["medium"],
                d_counts["high"],
                d_counts["very_high"],
            ]

            for i in range(nc):
                ratio = cls_counts[i] / max(num_objects, 1)
                row.extend([cls_counts[i], round(ratio, 6)])

            writer.writerow(row)


def write_manifest(output_root: Path, splits: Dict[str, List[Dict]], class_names: List[str]) -> None:
    manifest_path = output_root / "split_manifest.csv"
    header = [
        "split",
        "image",
        "label",
        "relative",
        "num_objects",
        "dominant_class",
        "density_bin",
        "stratify_key",
        *class_names,
    ]

    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for split_name in SPLIT_NAMES:
            for sample in splits[split_name]:
                writer.writerow(
                    [
                        split_name,
                        str(sample["image"]),
                        str(sample["label"]),
                        sample["relative"].as_posix(),
                        sample["num_objects"],
                        sample["dominant_class"],
                        sample["density_bin"],
                        sample["stratify_key"],
                        *sample["counts"],
                    ]
                )


def write_best_seed(output_root: Path, best_seed: int, best_score: float) -> None:
    (output_root / "best_seed.txt").write_text(
        f"best_seed: {best_seed}\nbest_score: {best_score:.8f}\n",
        encoding="utf-8",
    )


def print_split_summary(splits: Dict[str, List[Dict]], class_names: List[str]) -> None:
    nc = len(class_names)
    print("\n" + "=" * 80)
    print("Split summary")
    print("=" * 80)

    for split_name in SPLIT_NAMES:
        split_samples = splits[split_name]
        cls_counts = sum_class_counts(split_samples, nc)
        num_objects = sum(cls_counts)
        d_counts = density_counts(split_samples)

        print(f"\n[{split_name}]")
        print(f"images: {len(split_samples)}")
        print(f"objects: {num_objects}")
        print(f"avg objects/image: {num_objects / max(len(split_samples), 1):.4f}")
        print(f"density bins: {d_counts}")
        for i, name in enumerate(class_names):
            print(f"  {i:02d} {name:<12}: {cls_counts[i]}")

    print("=" * 80)


def main() -> None:
    dataset_root = Path(DATASET_ROOT)
    image_dir = dataset_root / "images"
    label_dir = dataset_root / "labels"
    output_root = Path(OUTPUT_ROOT)

    if not image_dir.exists():
        raise FileNotFoundError(f"images directory does not exist: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"labels directory does not exist: {label_dir}")

    print("Scanning dataset...")
    samples = build_samples(image_dir, label_dir, len(CLASS_NAMES))

    print("\nTrying candidate seeds...")
    best_seed, best_score, splits = choose_best_split(samples, len(CLASS_NAMES), SPLIT_RATIO)
    print(f"\nBest seed: {best_seed}")
    print(f"Best score: {best_score:.8f}")

    if output_root.exists() and OVERWRITE:
        print(f"\nOutput directory exists, deleting: {output_root}")
        shutil.rmtree(output_root)

    for split_name in SPLIT_NAMES:
        (output_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    print("\nCopying images and labels...")
    copy_split_files(splits, output_root)

    print("\nWriting ruod.yaml, split_stats.csv, split_manifest.csv and best_seed.txt...")
    write_yaml(output_root, CLASS_NAMES)
    write_stats(output_root, splits, CLASS_NAMES, len(samples))
    write_manifest(output_root, splits, CLASS_NAMES)
    write_best_seed(output_root, best_seed, best_score)

    print_split_summary(splits, CLASS_NAMES)

    print("\nDone.")
    print(f"Output root: {output_root.resolve()}")
    print(f"YAML: {output_root / 'ruod.yaml'}")
    print(f"Stats: {output_root / 'split_stats.csv'}")
    print(f"Manifest: {output_root / 'split_manifest.csv'}")
    print(f"Best seed: {output_root / 'best_seed.txt'}")


if __name__ == "__main__":
    main()
