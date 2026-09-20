"""Compare official URPC optical images with DUO using exact and perceptual hashes.

This is an evaluation-only utility.  It does not modify either dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np


URPC_ROOT = Path(r"D:\yolo-ce\datasets\URPC2021_official\extracted")
DUO_ROOT = Path(r"D:\duo\DUO_811")
OUT_ROOT = Path(r"D:\yolo-ce\runs\diagnostics\urpc2021_duo_hash")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PHASH_THRESHOLDS = (4, 6, 8, 10)
CHUNK_SIZE = 128
DEFAULT_NONOVERLAP_OUT = Path(r"D:\yolo-ce\datasets\URPC2021_train_nonoverlap_duo")
DEFAULT_811_OUT = Path(r"D:\yolo-ce\datasets\URPC2021_train_nonoverlap_duo_811")
DEFAULT_811_YAML = Path(r"D:\yolo-ce\urpc2021_train_nonoverlap_duo_811.yaml")
DOWNLOADED_URPC_ROOT = Path(r"D:\yolo-ce\datasets\urpc2021\URPC2021")
DEFAULT_DOWNLOADED_811_OUT = Path(r"D:\yolo-ce\datasets\urpc2021_nonempty_811")
DEFAULT_DOWNLOADED_811_YAML = Path(r"D:\yolo-ce\urpc2021_nonempty_811.yaml")
SPLIT_NAMES = ("train", "val", "test")
SPLIT_RATIOS = (0.8, 0.1, 0.1)
SPLIT_SEED = 42
CLASS_NAMES = ("holothurian", "echinus", "scallop", "starfish")
IGNORED_XML_CLASSES = ("waterweeds",)


def collect_images(root: Path, dataset: str) -> list[dict]:
    records: list[dict] = []
    if dataset == "URPC":
        roots = [("train", root / "train"), ("A_test", root.parent / "extracted_A_test"), ("B_test", root.parent / "extracted_B_test")]
    else:
        roots = [("DUO_811", root)]
    for split, split_root in roots:
        if not split_root.exists():
            continue
        for path in sorted(split_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                records.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "path": str(path),
                        "relative": str(path.relative_to(split_root)).replace("\\", "/"),
                    }
                )
    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def phash64(path: Path) -> int | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    image = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coeff = cv2.dct(image)[:8, :8].reshape(-1)
    # The DC coefficient is excluded from the threshold, while its bit is retained.
    threshold = float(np.median(coeff[1:]))
    bits = (coeff > threshold).astype(np.uint8)
    packed = np.packbits(bits, bitorder="little")
    return int(packed.view("<u8")[0])


def add_hashes(records: list[dict], label: str) -> tuple[list[dict], list[int]]:
    hashes: list[int] = []
    bad = 0
    started = time.time()
    for index, record in enumerate(records, 1):
        path = Path(record["path"])
        record["sha256"] = sha256_file(path)
        value = phash64(path)
        if value is None:
            bad += 1
            value = 0
        record["phash64"] = f"{value:016x}"
        hashes.append(value)
        if index % 500 == 0 or index == len(records):
            print(f"{label}: {index}/{len(records)} hashed")
    print(f"{label}: invalid_images={bad}, seconds={time.time() - started:.1f}")
    return records, hashes


def extract_train_nonoverlap(matches_path: Path, output_root: Path) -> None:
    """Copy the labeled URPC train complement of the verified DUO d=0 set."""

    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_root}")
    if not matches_path.exists():
        raise FileNotFoundError(f"Hash audit does not exist: {matches_path}")
    with matches_path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("urpc_split") == "train"]
    selected = [row for row in rows if int(row["nearest_phash_hamming"]) > 0]
    if not selected:
        raise RuntimeError("No URPC train complement rows found")

    image_out = output_root / "images" / "train"
    annotation_out = output_root / "annotations_voc" / "train"
    image_out.mkdir(parents=True, exist_ok=False)
    annotation_out.mkdir(parents=True, exist_ok=False)
    manifest_rows: list[dict[str, str | int]] = []
    for row in selected:
        source_image = Path(row["urpc_path"])
        if not source_image.exists() or source_image.parent.name.lower() != "image":
            raise FileNotFoundError(f"Unexpected URPC image path: {source_image}")
        source_xml = source_image.parent.parent / "box" / f"{source_image.stem}.xml"
        if not source_xml.exists():
            raise FileNotFoundError(f"Missing matching VOC annotation: {source_xml}")
        destination_image = image_out / source_image.name
        destination_xml = annotation_out / source_xml.name
        shutil.copy2(source_image, destination_image)
        shutil.copy2(source_xml, destination_xml)
        manifest_rows.append(
            {
                "selection_rule": "URPC train nearest DUO pHash Hamming > 0; d=0 set was pixel-verified as high-risk overlap",
                "urpc_relative": row["urpc_relative"],
                "source_image": str(source_image),
                "copied_image": str(destination_image),
                "source_voc_xml": str(source_xml),
                "copied_voc_xml": str(destination_xml),
                "urpc_sha256": row["urpc_sha256"],
                "nearest_duo_split": row["nearest_duo_split"],
                "nearest_duo_relative": row["nearest_duo_relative"],
                "nearest_duo_path": row["nearest_duo_path"],
                "nearest_phash_hamming": int(row["nearest_phash_hamming"]),
                "phash_pairs_le_4": int(row["phash_pairs_le_4"]),
                "phash_pairs_le_6": int(row["phash_pairs_le_6"]),
                "phash_pairs_le_8": int(row["phash_pairs_le_8"]),
                "phash_pairs_le_10": int(row["phash_pairs_le_10"]),
            }
        )
    manifest_fields = list(manifest_rows[0])
    with (output_root / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    distance_counts = Counter(item["nearest_phash_hamming"] for item in manifest_rows)
    readme = "\n".join(
        [
            "# URPC2021 train / DUO 非 d=0 重合候选集",
            "",
            "本目录由 `tools/compare_urpc_duo_hashes.py --extract-train-nonoverlap` 只读复制生成。原始 URPC2021 与 DUO 文件未修改。",
            "",
            f"- 来源：`{URPC_ROOT / 'train'}`",
            f"- 图片：{len(manifest_rows)} 张；每张对应一个原始 VOC XML 标注",
            "- 选择规则：URPC train 中 `nearest_phash_hamming > 0` 的图片；URPC train 的 d=0 最近邻集合已在前序审计中做像素复核并作为高风险重合集合排除",
            "- 注意：pHash 距离 1–10 仍是弱近似候选，不能仅凭本目录声明绝对无来源重合；详见 `manifest.csv`",
            "",
            "## 最近邻距离计数",
            "",
            "| nearest DUO pHash distance | images |",
            "|---:|---:|",
            *[f"| {distance} | {count} |" for distance, count in sorted(distance_counts.items())],
            "",
            "图片位于 `images/train/`，VOC 标注位于 `annotations_voc/train/`。",
        ]
    )
    (output_root / "README.md").write_text(readme + "\n", encoding="utf-8")
    print(f"Extracted {len(manifest_rows)} labeled URPC train images to {output_root}")
    print(json.dumps({"images": len(manifest_rows), "nearest_distance_counts": dict(sorted(distance_counts.items())), "output": str(output_root)}, ensure_ascii=False, indent=2))


def density_bin(object_count: int) -> str:
    if object_count == 0:
        return "empty"
    if object_count <= 2:
        return "low"
    if object_count <= 5:
        return "medium"
    if object_count <= 10:
        return "high"
    return "very_high"


def dominant_class(counts: list[int]) -> str:
    if not sum(counts):
        return "empty"
    return str(max(range(len(counts)), key=lambda index: (counts[index], -index)))


def allocate_group_counts(size: int) -> dict[str, int]:
    raw = [size * ratio for ratio in SPLIT_RATIOS]
    counts = [int(value) for value in raw]
    for index in sorted(range(3), key=lambda item: raw[item] - counts[item], reverse=True)[: size - sum(counts)]:
        counts[index] += 1
    return dict(zip(SPLIT_NAMES, counts))


def target_split_sizes(size: int) -> dict[str, int]:
    train = int(round(size * SPLIT_RATIOS[0]))
    val = int(round(size * SPLIT_RATIOS[1]))
    return {"train": train, "val": val, "test": size - train - val}


def load_nonoverlap_samples(source_root: Path) -> list[dict[str, object]]:
    manifest_path = source_root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing candidate manifest: {manifest_path}")
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as stream:
        manifest_rows = list(csv.DictReader(stream))
    samples: list[dict[str, object]] = []
    seen_names: set[str] = set()
    for row in manifest_rows:
        image_path = Path(row["copied_image"])
        xml_path = Path(row["copied_voc_xml"])
        if not image_path.exists() or not xml_path.exists():
            raise FileNotFoundError(f"Missing candidate image/XML: {image_path}, {xml_path}")
        if image_path.name in seen_names:
            raise RuntimeError(f"Duplicate image filename in candidate set: {image_path.name}")
        seen_names.add(image_path.name)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read candidate image: {image_path}")
        height, width = image.shape[:2]
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError as exc:
            raise RuntimeError(f"Could not parse VOC XML: {xml_path}") from exc
        boxes: list[tuple[int, float, float, float, float]] = []
        counts = [0] * len(CLASS_NAMES)
        clipped_box_count = 0
        ignored_class_counts = Counter()
        invalid_box_count = 0
        for object_node in root.findall("object"):
            name = (object_node.findtext("name") or "").strip().lower()
            if name in IGNORED_XML_CLASSES:
                ignored_class_counts[name] += 1
                continue
            if name not in CLASS_NAMES:
                raise RuntimeError(f"Unexpected URPC class '{name}' in {xml_path}")
            box_node = object_node.find("bndbox")
            if box_node is None:
                raise RuntimeError(f"Missing bndbox in {xml_path}")
            try:
                xmin, ymin, xmax, ymax = [float(box_node.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Invalid bndbox in {xml_path}") from exc
            if not (0 <= xmin < xmax <= width + 1 and 0 <= ymin < ymax <= height + 1):
                if xmin >= xmax or ymin >= ymax:
                    invalid_box_count += 1
                    continue
                raise RuntimeError(f"Out-of-bounds bndbox in {xml_path}: {(xmin, ymin, xmax, ymax)} vs {(width, height)}")
            clipped = (max(0.0, xmin), max(0.0, ymin), min(float(width), xmax), min(float(height), ymax))
            if clipped != (xmin, ymin, xmax, ymax):
                clipped_box_count += 1
            class_id = CLASS_NAMES.index(name)
            counts[class_id] += 1
            if not (clipped[0] < clipped[2] and clipped[1] < clipped[3]):
                raise RuntimeError(f"Degenerate bndbox after image-boundary clipping in {xml_path}: {clipped}")
            boxes.append((class_id, *clipped))
        object_count = len(boxes)
        density = density_bin(object_count)
        samples.append(
            {
                "image_path": image_path,
                "xml_path": xml_path,
                "source_relative": row["urpc_relative"],
                "overlap_row": row,
                "width": width,
                "height": height,
                "boxes": boxes,
                "counts": counts,
                "object_count": object_count,
                "clipped_box_count": clipped_box_count,
                "ignored_class_counts": dict(ignored_class_counts),
                "invalid_box_count": invalid_box_count,
                "dominant_class": dominant_class(counts),
                "density_bin": density,
                "stratify_key": f"{dominant_class(counts)}_{density}",
            }
        )
    if not samples:
        raise RuntimeError("Candidate set contains no labeled samples")
    return samples


def split_labeled_samples(samples: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    rng = random.Random(SPLIT_SEED)
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for sample in samples:
        groups[str(sample["stratify_key"])].append(sample)
    splits: dict[str, list[dict[str, object]]] = {name: [] for name in SPLIT_NAMES}
    for key, group in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        shuffled = group[:]
        rng.shuffle(shuffled)
        allocation = allocate_group_counts(len(shuffled))
        start = 0
        for split in SPLIT_NAMES:
            end = start + allocation[split]
            splits[split].extend(shuffled[start:end])
            start = end
    targets = target_split_sizes(len(samples))
    while True:
        surplus = [split for split in SPLIT_NAMES if len(splits[split]) > targets[split]]
        deficit = [split for split in SPLIT_NAMES if len(splits[split]) < targets[split]]
        if not surplus or not deficit:
            break
        source_name = max(surplus, key=lambda split: len(splits[split]) - targets[split])
        destination_name = max(deficit, key=lambda split: targets[split] - len(splits[split]))
        destination_keys = {str(sample["stratify_key"]) for sample in splits[destination_name]}
        candidates = [sample for sample in splits[source_name] if str(sample["stratify_key"]) in destination_keys]
        sample = rng.choice(candidates if candidates else splits[source_name])
        splits[source_name].remove(sample)
        splits[destination_name].append(sample)
    return splits


def write_split_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def split_train_nonoverlap(source_root: Path, output_root: Path, yaml_path: Path) -> None:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    yaml_path = yaml_path.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing split output: {output_root}")
    if yaml_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing YAML: {yaml_path}")
    samples = load_nonoverlap_samples(source_root)
    splits = split_labeled_samples(samples)
    expected_sizes = target_split_sizes(len(samples))
    actual_sizes = {split: len(splits[split]) for split in SPLIT_NAMES}
    if actual_sizes != expected_sizes:
        raise RuntimeError(f"Unexpected split sizes: actual={actual_sizes}, expected={expected_sizes}")

    for split in SPLIT_NAMES:
        (output_root / "images" / split).mkdir(parents=True, exist_ok=False)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=False)
        (output_root / "annotations_voc" / split).mkdir(parents=True, exist_ok=False)

    manifest_rows: list[dict[str, object]] = []
    for split in SPLIT_NAMES:
        for index, sample in enumerate(sorted(splits[split], key=lambda item: str(item["source_relative"])), 1):
            image_path = Path(str(sample["image_path"]))
            xml_path = Path(str(sample["xml_path"]))
            destination_image = output_root / "images" / split / image_path.name
            destination_xml = output_root / "annotations_voc" / split / xml_path.name
            destination_label = output_root / "labels" / split / f"{image_path.stem}.txt"
            shutil.copy2(image_path, destination_image)
            shutil.copy2(xml_path, destination_xml)
            width, height = int(sample["width"]), int(sample["height"])
            label_lines: list[str] = []
            for class_id, xmin, ymin, xmax, ymax in sample["boxes"]:  # type: ignore[misc]
                center_x = ((xmin + xmax) / 2.0) / width
                center_y = ((ymin + ymax) / 2.0) / height
                box_width = (xmax - xmin) / width
                box_height = (ymax - ymin) / height
                label_lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}")
            destination_label.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
            overlap_row = sample["overlap_row"]
            manifest_rows.append(
                {
                    "split": split,
                    "split_index": index,
                    "source_relative": sample["source_relative"],
                    "image": str(destination_image),
                    "yolo_label": str(destination_label),
                    "voc_xml": str(destination_xml),
                    "width": width,
                    "height": height,
                    "object_count": sample["object_count"],
                    "dominant_class": CLASS_NAMES[int(sample["dominant_class"])] if sample["dominant_class"] != "empty" else "empty",
                    "density_bin": sample["density_bin"],
                    "clipped_box_count": sample["clipped_box_count"],
                    "ignored_waterweeds": int(sample["ignored_class_counts"].get("waterweeds", 0)),
                    "invalid_box_count": sample["invalid_box_count"],
                    "nearest_duo_split": overlap_row["nearest_duo_split"],
                    "nearest_duo_relative": overlap_row["nearest_duo_relative"],
                    "nearest_phash_hamming": int(overlap_row["nearest_phash_hamming"]),
                    **{f"class_{name}": sample["counts"][class_id] for class_id, name in enumerate(CLASS_NAMES)},
                }
            )

    manifest_fields = list(manifest_rows[0])
    write_split_csv(output_root / "split_manifest.csv", manifest_fields, manifest_rows)
    stats_rows: list[dict[str, object]] = []
    for split in SPLIT_NAMES:
        split_samples = splits[split]
        class_counts = [sum(sample["counts"][class_id] for sample in split_samples) for class_id in range(len(CLASS_NAMES))]
        total_objects = sum(class_counts)
        row: dict[str, object] = {
            "split": split,
            "images": len(split_samples),
            "target_ratio": SPLIT_RATIOS[SPLIT_NAMES.index(split)],
            "actual_ratio": len(split_samples) / len(samples),
            "annotations": total_objects,
            "mean_instances_per_image": total_objects / len(split_samples),
            "no_target_images": sum(int(sample["object_count"] == 0) for sample in split_samples),
            "clipped_boxes_for_yolo": sum(int(sample["clipped_box_count"]) for sample in split_samples),
            "ignored_waterweeds": sum(int(sample["ignored_class_counts"].get("waterweeds", 0)) for sample in split_samples),
            "invalid_boxes_skipped": sum(int(sample["invalid_box_count"]) for sample in split_samples),
        }
        for class_id, name in enumerate(CLASS_NAMES):
            row[f"{name}_instances"] = class_counts[class_id]
            row[f"{name}_proportion"] = class_counts[class_id] / total_objects if total_objects else 0.0
        stats_rows.append(row)
    stats_fields = list(stats_rows[0])
    write_split_csv(output_root / "split_stats.csv", stats_fields, stats_rows)

    yaml_lines = [
        f"path: {output_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
        *[f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES)],
        "",
        f"nc: {len(CLASS_NAMES)}",
    ]
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    summary = {
        "seed": SPLIT_SEED,
        "source": str(source_root),
        "output": str(output_root),
        "yaml": str(yaml_path),
        "selection_rule": "URPC train nearest DUO pHash Hamming > 0; excludes the 4406 d=0 pixel-verified high-risk overlap images",
        "stratification": "dominant class + object-density bin",
        "ignored_xml_classes": list(IGNORED_XML_CLASSES),
        "invalid_boxes_skipped_from_yolo": sum(int(sample["invalid_box_count"]) for sample in samples),
        "ratios": dict(zip(SPLIT_NAMES, SPLIT_RATIOS)),
        "counts": {"total_images": len(samples), "split_images": actual_sizes, "split_annotations": {row["split"]: row["annotations"] for row in stats_rows}},
        "class_names": list(CLASS_NAMES),
        "outputs": ["split_manifest.csv", "split_stats.csv", "README.md", "images/", "labels/", "annotations_voc/"],
    }
    (output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    readme_lines = [
        "# URPC2021 train / DUO non-overlap candidate 8:1:1",
        "",
        "This dataset is a new copy. The original URPC2021, DUO, and the unsplit candidate directory are unchanged.",
        "",
        f"- Images: {len(samples)}; split sizes: {actual_sizes}",
        f"- Seed: {SPLIT_SEED}",
        "- Stratification: dominant class + object-density bin, followed by exact global size rebalance",
        "- YOLO labels are generated from the original VOC XML; original XML is retained under annotations_voc/",
        "- The project uses four target classes; XML `waterweeds` objects are ignored in YOLO txt and counted in split_manifest.csv, while source XML remains unchanged.",
        "- One degenerate zero-area VOC box is skipped in YOLO txt and counted in split_stats.csv; its original XML remains unchanged.",
        "- A VOC inclusive boundary such as xmax=image_width+1 is clipped only in generated YOLO txt; original XML is unchanged. See split_manifest.csv/split_stats.csv.",
        "- This is the complement of the audited d=0 overlap set. pHash distance 1–10 candidates remain listed in split_manifest.csv and are not provenance proof.",
        "",
        "Use `urpc2021_train_nonoverlap_duo_811.yaml` for YOLO.",
    ]
    (output_root / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def load_downloaded_yolo_samples(source_root: Path) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    """Load a YOLO-layout URPC package and exclude images with empty labels."""

    source_root = source_root.resolve()
    image_root = source_root / "images"
    label_root = source_root / "labels"
    if not image_root.exists() or not label_root.exists():
        raise FileNotFoundError(f"Expected YOLO directories under {source_root}: images/ and labels/")

    samples: list[dict[str, object]] = []
    empty_rows: list[dict[str, str]] = []
    seen_image_names: set[str] = set()
    for source_split in SPLIT_NAMES:
        split_image_root = image_root / source_split
        split_label_root = label_root / source_split
        if not split_image_root.exists():
            continue
        for image_path in sorted(split_image_root.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = split_label_root / f"{image_path.stem}.txt"
            if not label_path.exists():
                raise FileNotFoundError(f"Missing YOLO label for {image_path}: {label_path}")
            if image_path.name in seen_image_names:
                raise RuntimeError(f"Duplicate image filename across source splits: {image_path.name}")
            seen_image_names.add(image_path.name)

            lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            relative = str(image_path.relative_to(source_root)).replace("\\", "/")
            if not lines:
                empty_rows.append(
                    {
                        "source_split": source_split,
                        "source_image": str(image_path),
                        "source_label": str(label_path),
                        "source_relative": relative,
                    }
                )
                continue

            counts = [0] * len(CLASS_NAMES)
            for line_number, line in enumerate(lines, 1):
                parts = line.split()
                if len(parts) != 5:
                    raise RuntimeError(f"Expected 5 YOLO fields in {label_path}:{line_number}, got {len(parts)}")
                try:
                    class_id = int(parts[0])
                    values = [float(value) for value in parts[1:]]
                except ValueError as exc:
                    raise RuntimeError(f"Invalid YOLO label in {label_path}:{line_number}: {line}") from exc
                if class_id < 0 or class_id >= len(CLASS_NAMES):
                    raise RuntimeError(f"Unexpected class id {class_id} in {label_path}:{line_number}")
                if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
                    raise RuntimeError(f"Out-of-range YOLO coordinates in {label_path}:{line_number}: {line}")
                counts[class_id] += 1

            presence_mask = sum(1 << class_id for class_id, count in enumerate(counts) if count)
            object_count = sum(counts)
            samples.append(
                {
                    "image_path": image_path,
                    "label_path": label_path,
                    "source_split": source_split,
                    "source_relative": relative,
                    "counts": counts,
                    "object_count": object_count,
                    "presence_mask": presence_mask,
                    "density_bin": density_bin(object_count),
                    "dominant_class": dominant_class(counts),
                    "stratify_key": f"{presence_mask:02d}_{density_bin(object_count)}",
                }
            )
    if not samples:
        raise RuntimeError(f"No non-empty labeled images found under {source_root}")
    return samples, empty_rows


def materialize_split_file(source: Path, destination: Path, mode: str) -> None:
    """Create a split file without overwriting an existing destination."""

    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing split file: {destination}")
    if mode == "hardlink":
        os.link(source, destination)
    elif mode == "copy":
        shutil.copy2(source, destination)
    else:
        raise ValueError(f"Unsupported materialization mode: {mode}")


def rebalance_downloaded_yolo_splits(samples: list[dict[str, object]], splits: dict[str, list[dict[str, object]]]) -> tuple[dict[str, list[dict[str, object]]], int, float]:
    """Improve class and density balance with deterministic pairwise swaps."""

    density_names = ("low", "medium", "high", "very_high")
    class_counts = np.asarray(
        [[int(value) for value in sample["counts"]] for sample in samples],
        dtype=np.int64,
    )
    class_presence = (class_counts > 0).astype(np.int64)
    density_counts = np.asarray(
        [[int(sample["density_bin"] == name) for name in density_names] for sample in samples],
        dtype=np.int64,
    )
    sample_indices = {id(sample): index for index, sample in enumerate(samples)}
    groups: list[list[int]] = []
    for split_index, split in enumerate(SPLIT_NAMES):
        indices = [sample_indices[id(sample)] for sample in splits[split]]
        groups.append(indices)

    ratios = np.asarray(SPLIT_RATIOS, dtype=np.float64)
    instance_targets = class_counts.sum(axis=0)[None, :] * ratios[:, None]
    presence_targets = class_presence.sum(axis=0)[None, :] * ratios[:, None]
    density_targets = density_counts.sum(axis=0)[None, :] * ratios[:, None]

    def aggregate(current_groups: list[list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        instances = np.zeros((len(SPLIT_NAMES), len(CLASS_NAMES)), dtype=np.int64)
        presence = np.zeros_like(instances)
        densities = np.zeros((len(SPLIT_NAMES), len(density_names)), dtype=np.int64)
        for split_index, indices in enumerate(current_groups):
            instances[split_index] = class_counts[indices].sum(axis=0)
            presence[split_index] = class_presence[indices].sum(axis=0)
            densities[split_index] = density_counts[indices].sum(axis=0)
        return instances, presence, densities

    def objective(instances: np.ndarray, presence: np.ndarray, densities: np.ndarray) -> float:
        instance_error = np.sum(((instances - instance_targets) / np.maximum(instance_targets, 1.0)) ** 2)
        presence_error = np.sum(((presence - presence_targets) / np.maximum(presence_targets, 1.0)) ** 2)
        density_error = np.sum(((densities - density_targets) / np.maximum(density_targets, 1.0)) ** 2)
        return float(instance_error + presence_error + 0.1 * density_error)

    instances, presence, densities = aggregate(groups)
    current_objective = objective(instances, presence, densities)
    rng = random.Random(SPLIT_SEED)
    accepted = 0
    for _ in range(250_000):
        left, right = rng.sample(range(len(SPLIT_NAMES)), 2)
        left_sample = rng.choice(groups[left])
        right_sample = rng.choice(groups[right])
        candidate_instances = instances.copy()
        candidate_presence = presence.copy()
        candidate_densities = densities.copy()
        candidate_instances[left] += class_counts[right_sample] - class_counts[left_sample]
        candidate_instances[right] += class_counts[left_sample] - class_counts[right_sample]
        candidate_presence[left] += class_presence[right_sample] - class_presence[left_sample]
        candidate_presence[right] += class_presence[left_sample] - class_presence[right_sample]
        candidate_densities[left] += density_counts[right_sample] - density_counts[left_sample]
        candidate_densities[right] += density_counts[left_sample] - density_counts[right_sample]
        candidate_objective = objective(candidate_instances, candidate_presence, candidate_densities)
        if candidate_objective + 1e-12 < current_objective:
            groups[left].remove(left_sample)
            groups[left].append(right_sample)
            groups[right].remove(right_sample)
            groups[right].append(left_sample)
            instances = candidate_instances
            presence = candidate_presence
            densities = candidate_densities
            current_objective = candidate_objective
            accepted += 1

    rebalanced = {
        split: [samples[index] for index in groups[split_index]]
        for split_index, split in enumerate(SPLIT_NAMES)
    }
    return rebalanced, accepted, current_objective


def split_downloaded_urpc_811(source_root: Path, output_root: Path, yaml_path: Path, materialize_mode: str) -> None:
    """Exclude empty labels and create a deterministic, stratified 8:1:1 YOLO copy."""

    source_root = source_root.resolve()
    output_root = output_root.resolve()
    yaml_path = yaml_path.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_root}")
    if yaml_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing YAML: {yaml_path}")

    samples, empty_rows = load_downloaded_yolo_samples(source_root)
    splits = split_labeled_samples(samples)
    splits, accepted_swaps, final_balance_objective = rebalance_downloaded_yolo_splits(samples, splits)
    expected_sizes = target_split_sizes(len(samples))
    actual_sizes = {split: len(splits[split]) for split in SPLIT_NAMES}
    if actual_sizes != expected_sizes:
        raise RuntimeError(f"Unexpected split sizes: actual={actual_sizes}, expected={expected_sizes}")

    for split in SPLIT_NAMES:
        (output_root / "images" / split).mkdir(parents=True, exist_ok=False)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=False)

    for split in SPLIT_NAMES:
        for sample in sorted(splits[split], key=lambda item: str(item["source_relative"])):
            source_image = Path(str(sample["image_path"]))
            source_label = Path(str(sample["label_path"]))
            materialize_split_file(source_image, output_root / "images" / split / source_image.name, materialize_mode)
            materialize_split_file(source_label, output_root / "labels" / split / source_label.name, materialize_mode)

    manifest_rows: list[dict[str, object]] = []
    for split in SPLIT_NAMES:
        for index, sample in enumerate(sorted(splits[split], key=lambda item: str(item["source_relative"])), 1):
            source_image = Path(str(sample["image_path"]))
            source_label = Path(str(sample["label_path"]))
            counts = sample["counts"]
            manifest_rows.append(
                {
                    "split": split,
                    "split_index": index,
                    "source_split": sample["source_split"],
                    "source_relative": sample["source_relative"],
                    "image": str(output_root / "images" / split / source_image.name),
                    "label": str(output_root / "labels" / split / source_label.name),
                    "object_count": sample["object_count"],
                    "presence_mask": sample["presence_mask"],
                    "density_bin": sample["density_bin"],
                    "dominant_class": CLASS_NAMES[int(sample["dominant_class"])] if sample["dominant_class"] != "empty" else "empty",
                    **{f"class_{name}": counts[class_id] for class_id, name in enumerate(CLASS_NAMES)},
                }
            )
    write_split_csv(output_root / "split_manifest.csv", list(manifest_rows[0]), manifest_rows)
    empty_fields = list(empty_rows[0]) if empty_rows else ["source_split", "source_image", "source_label", "source_relative"]
    write_split_csv(output_root / "excluded_empty_images.csv", empty_fields, empty_rows)

    global_counts = [sum(sample["counts"][class_id] for sample in samples) for class_id in range(len(CLASS_NAMES))]
    global_presence = [sum(bool(sample["counts"][class_id]) for sample in samples) for class_id in range(len(CLASS_NAMES))]
    stats_rows: list[dict[str, object]] = []
    for split in SPLIT_NAMES:
        split_samples = splits[split]
        split_counts = [sum(sample["counts"][class_id] for sample in split_samples) for class_id in range(len(CLASS_NAMES))]
        split_presence = [sum(bool(sample["counts"][class_id]) for sample in split_samples) for class_id in range(len(CLASS_NAMES))]
        split_objects = sum(split_counts)
        object_values = np.asarray([int(sample["object_count"]) for sample in split_samples], dtype=np.float64)
        row: dict[str, object] = {
            "split": split,
            "images": len(split_samples),
            "image_ratio": len(split_samples) / len(samples),
            "annotations": split_objects,
            "annotation_ratio": split_objects / sum(global_counts),
            "mean_instances_per_image": float(object_values.mean()),
            "median_instances_per_image": float(np.median(object_values)),
            "p10_instances_per_image": float(np.quantile(object_values, 0.10)),
            "p90_instances_per_image": float(np.quantile(object_values, 0.90)),
        }
        for class_id, name in enumerate(CLASS_NAMES):
            row[f"{name}_instances"] = split_counts[class_id]
            row[f"{name}_instance_proportion"] = split_counts[class_id] / global_counts[class_id]
            row[f"{name}_image_count"] = split_presence[class_id]
            row[f"{name}_image_proportion"] = split_presence[class_id] / global_presence[class_id] if global_presence[class_id] else 0.0
        stats_rows.append(row)
    write_split_csv(output_root / "split_stats.csv", list(stats_rows[0]), stats_rows)

    yaml_lines = [
        f"path: {output_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
        *[f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES)],
        "",
        f"nc: {len(CLASS_NAMES)}",
    ]
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    summary = {
        "seed": SPLIT_SEED,
        "source_root": str(source_root),
        "output_root": str(output_root),
        "yaml": str(yaml_path),
        "filter": "exclude images whose paired YOLO TXT contains no non-empty label line",
        "source_image_count": len(samples) + len(empty_rows),
        "excluded_empty_images": len(empty_rows),
        "retained_images": len(samples),
        "split_ratios": dict(zip(SPLIT_NAMES, SPLIT_RATIOS)),
        "split_images": actual_sizes,
        "split_annotations": {row["split"]: row["annotations"] for row in stats_rows},
        "class_names": list(CLASS_NAMES),
        "global_instances": dict(zip(CLASS_NAMES, global_counts)),
        "stratification": "class-presence mask + per-image object-density bin, deterministic seed 42, exact global 8:1:1 rebalance",
        "balance_optimization": {
            "objective": "normalized squared error for per-class instances, per-class image presence, and density-bin counts",
            "accepted_pairwise_swaps": accepted_swaps,
            "final_objective": final_balance_objective,
        },
        "materialize_mode": materialize_mode,
        "source_unchanged": True,
        "outputs": ["images/", "labels/", "split_manifest.csv", "split_stats.csv", "excluded_empty_images.csv", "summary.json", "README.md"],
    }
    (output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = "\n".join(
        [
            "# URPC2021 non-empty 8:1:1",
            "",
            "This is a new split view of the downloaded YOLO dataset. The source dataset is unchanged.",
            "",
            f"- Source: `{source_root}`",
            f"- Retained: {len(samples)} images with at least one valid YOLO object",
            f"- Excluded: {len(empty_rows)} images with empty label files; see `excluded_empty_images.csv`",
            f"- Split sizes: {actual_sizes}",
            f"- Seed: {SPLIT_SEED}",
            "- Stratification: class-presence mask plus per-image object-density bin; exact global split-size rebalance",
            f"- Materialization: `{materialize_mode}`. Hardlinks save disk space and leave source contents unchanged; keep the source directory while using this split.",
            "- Class mapping: 0 holothurian, 1 echinus, 2 scallop, 3 starfish",
            "",
            "Use `urpc2021_nonempty_811.yaml` for YOLO training.",
        ]
    )
    (output_root / "README.md").write_text(readme + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def popcount_distances(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    # Keep compatibility with the project's Python version (which may predate
    # int.bit_count()).
    table = np.array([bin(int(i)).count("1") for i in range(256)], dtype=np.uint8)
    xor = np.bitwise_xor(query[:, None], reference[None, :])
    bytes_view = xor.view(np.uint8).reshape(query.shape[0], reference.shape[0], 8)
    return table[bytes_view].sum(axis=2, dtype=np.uint16)


def quantile(values: list[int], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float32), q))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract-train-nonoverlap",
        action="store_true",
        help="Copy labeled URPC train images whose DUO nearest pHash distance is > 0",
    )
    parser.add_argument("--matches", type=Path, default=OUT_ROOT / "hash_matches.csv", help="Existing URPC-DUO hash_matches.csv")
    parser.add_argument("--extract-out", type=Path, default=DEFAULT_NONOVERLAP_OUT, help="New output directory; must not already exist")
    parser.add_argument(
        "--split-train-nonoverlap-811",
        action="store_true",
        help="Create a stratified 8:1:1 YOLO dataset from the labeled non-overlap candidate set",
    )
    parser.add_argument("--split-source", type=Path, default=DEFAULT_NONOVERLAP_OUT, help="Unsplit labeled candidate directory")
    parser.add_argument("--split-out", type=Path, default=DEFAULT_811_OUT, help="New 8:1:1 output directory; must not exist")
    parser.add_argument("--yaml-out", type=Path, default=DEFAULT_811_YAML, help="Output YOLO dataset YAML; must not exist")
    parser.add_argument(
        "--split-downloaded-urpc2021-811",
        action="store_true",
        help="Exclude empty labels and create a stratified 8:1:1 dataset from the downloaded YOLO URPC2021 package",
    )
    parser.add_argument("--downloaded-urpc-root", type=Path, default=DOWNLOADED_URPC_ROOT, help="Downloaded YOLO URPC2021 root")
    parser.add_argument(
        "--downloaded-urpc-split-out",
        type=Path,
        default=DEFAULT_DOWNLOADED_811_OUT,
        help="New downloaded-URPC split directory; must not exist",
    )
    parser.add_argument(
        "--downloaded-urpc-yaml-out",
        type=Path,
        default=DEFAULT_DOWNLOADED_811_YAML,
        help="New downloaded-URPC YAML path; must not exist",
    )
    parser.add_argument(
        "--downloaded-urpc-materialize",
        choices=("hardlink", "copy"),
        default="hardlink",
        help="How to materialize retained images/labels; hardlink avoids duplicating the large source files",
    )
    args = parser.parse_args()
    if args.extract_train_nonoverlap:
        extract_train_nonoverlap(args.matches, args.extract_out)
        return
    if args.split_train_nonoverlap_811:
        split_train_nonoverlap(args.split_source, args.split_out, args.yaml_out)
        return
    if args.split_downloaded_urpc2021_811:
        split_downloaded_urpc_811(
            args.downloaded_urpc_root,
            args.downloaded_urpc_split_out,
            args.downloaded_urpc_yaml_out,
            args.downloaded_urpc_materialize,
        )
        return
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    urpc = collect_images(URPC_ROOT, "URPC")
    duo = collect_images(DUO_ROOT, "DUO")
    if not urpc or not duo:
        raise SystemExit(f"image scan failed: URPC={len(urpc)}, DUO={len(duo)}")

    urpc, urpc_hashes = add_hashes(urpc, "URPC")
    duo, duo_hashes = add_hashes(duo, "DUO")
    urpc_phash = np.asarray(urpc_hashes, dtype=np.uint64)
    duo_phash = np.asarray(duo_hashes, dtype=np.uint64)

    exact_map: dict[str, list[int]] = defaultdict(list)
    for idx, record in enumerate(duo):
        exact_map[record["sha256"]].append(idx)

    # Per-image nearest pHash and threshold pair counts.
    match_rows: list[dict] = []
    nearest_distances: list[int] = []
    threshold_pair_counts = Counter()
    threshold_image_counts = Counter()
    started = time.time()
    for start in range(0, len(urpc), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(urpc))
        distances = popcount_distances(urpc_phash[start:stop], duo_phash)
        nearest_idx = distances.argmin(axis=1)
        nearest = distances[np.arange(stop - start), nearest_idx].astype(int)
        nearest_distances.extend(nearest.tolist())
        for local, distance in enumerate(nearest):
            row = urpc[start + local]
            all_exact = exact_map.get(row["sha256"], [])
            row_out = {
                "urpc_split": row["split"],
                "urpc_relative": row["relative"],
                "urpc_path": row["path"],
                "urpc_sha256": row["sha256"],
                "urpc_phash64": row["phash64"],
                "exact_duo_count": len(all_exact),
                "nearest_duo_split": duo[int(nearest_idx[local])]["split"],
                "nearest_duo_relative": duo[int(nearest_idx[local])]["relative"],
                "nearest_duo_path": duo[int(nearest_idx[local])]["path"],
                "nearest_phash_hamming": int(distance),
            }
            for threshold in PHASH_THRESHOLDS:
                pair_count = int((distances[local] <= threshold).sum())
                row_out[f"phash_pairs_le_{threshold}"] = pair_count
                if pair_count:
                    threshold_image_counts[threshold] += 1
                threshold_pair_counts[threshold] += pair_count
            match_rows.append(row_out)
        print(f"pHash matching: {stop}/{len(urpc)} URPC images")
    print(f"pHash matching seconds={time.time() - started:.1f}")

    with (OUT_ROOT / "urpc_hashes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "split", "relative", "path", "sha256", "phash64"])
        writer.writeheader()
        writer.writerows(urpc)
    with (OUT_ROOT / "duo_hashes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "split", "relative", "path", "sha256", "phash64"])
        writer.writeheader()
        writer.writerows(duo)
    with (OUT_ROOT / "hash_matches.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(match_rows[0]))
        writer.writeheader()
        writer.writerows(match_rows)

    exact_images = sum(row["exact_duo_count"] > 0 for row in match_rows)
    exact_pairs = sum(row["exact_duo_count"] for row in match_rows)
    summary = {
        "source": {
            "official_openi_dataset": "http://openi.pcl.ac.cn/OpenOrcinus_orca/URPC_opticalimage_dataset/datasets",
            "urpc_attachment_train_uuid": "95f7cb13-7337-42d1-b5b4-d95f1f73a649",
            "urpc_attachment_a_test_uuid": "33eb523d-34dc-4bc9-9f08-96f77f2c82ba",
            "urpc_attachment_b_test_uuid": "62727f57-f132-46e5-9dbb-83a08be217e1",
        },
        "counts": {
            "urpc_total_images": len(urpc),
            "urpc_by_split": dict(Counter(row["split"] for row in urpc)),
            "duo_total_images": len(duo),
            "exact_match_urpc_images": int(exact_images),
            "exact_match_pairs": int(exact_pairs),
        },
        "phash": {
            "definition": "grayscale resize 32x32 -> DCT -> top-left 8x8, median threshold on AC coefficients, 64-bit Hamming distance",
            "thresholds": {
                str(t): {
                    "urpc_images_with_at_least_one_pair": int(threshold_image_counts[t]),
                    "urpc_duo_pairs": int(threshold_pair_counts[t]),
                }
                for t in PHASH_THRESHOLDS
            },
            "nearest_distance_min": int(min(nearest_distances)),
            "nearest_distance_median": quantile(nearest_distances, 0.5),
            "nearest_distance_p90": quantile(nearest_distances, 0.9),
            "nearest_distance_max": int(max(nearest_distances)),
        },
        "outputs": {"directory": str(OUT_ROOT)},
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    sorted_matches = sorted(match_rows, key=lambda row: (row["nearest_phash_hamming"], row["urpc_split"], row["urpc_relative"]))
    report_lines = [
        "# URPC2021 与 DUO 精确/近重复检查",
        "",
        "## 数据来源",
        "",
        "URPC 图像来自 OpenI 公共项目的光学赛项附件；本次没有使用第三方镜像。比较对象为本地 `D:\\duo\\DUO_811` 全部图片。",
        "",
        f"- URPC 总图像：{len(urpc)}（训练 {sum(r['split']=='train' for r in urpc)}，A 榜 {sum(r['split']=='A_test' for r in urpc)}，B 榜 {sum(r['split']=='B_test' for r in urpc)}）",
        f"- DUO 图像：{len(duo)}",
        f"- 精确 SHA-256 命中：{exact_images} 张 URPC 图像，{exact_pairs} 对",
        "",
        "## pHash 方法",
        "",
        "灰度 32×32 → DCT → 左上 8×8 系数，以 AC 系数中位数二值化为 64 位 pHash；距离为 64 位 Hamming distance。阈值越小越严格。pHash 命中仅表示视觉近似，不能单独证明数据泄漏；应结合文件名、像素和标注人工复核。",
        "",
        "| pHash 距离阈值 | URPC 图像（至少一对） | URPC-DUO 配对数 |",
        "|---:|---:|---:|",
    ]
    for threshold in PHASH_THRESHOLDS:
        report_lines.append(f"| ≤{threshold} | {threshold_image_counts[threshold]} | {threshold_pair_counts[threshold]} |")
    report_lines.extend(
        [
            "",
            f"最近邻距离：min={min(nearest_distances)}，median={quantile(nearest_distances, 0.5):.1f}，P90={quantile(nearest_distances, 0.9):.1f}，max={max(nearest_distances)}。",
            "",
            "## 最严格近邻样本（前 50 条）",
            "",
            "| URPC split | URPC 文件 | DUO 文件 | Hamming |",
            "|---|---|---|---:|",
        ]
    )
    for row in sorted_matches[:50]:
        report_lines.append(f"| {row['urpc_split']} | `{row['urpc_relative']}` | `{row['nearest_duo_relative']}` | {row['nearest_phash_hamming']} |")
    report_lines.extend(
        [
            "",
            "完整逐图结果见 `hash_matches.csv`；原始 SHA-256/pHash 见 `urpc_hashes.csv` 与 `duo_hashes.csv`。本检查不删除、不覆盖任何数据。",
        ]
    )
    (OUT_ROOT / "dedup_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"report={OUT_ROOT / 'dedup_report.md'}")


if __name__ == "__main__":
    main()
