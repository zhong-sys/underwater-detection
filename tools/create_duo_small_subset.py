"""Create a deterministic, class-stratified small DUO subset without touching the source data."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path


CLASS_NAMES = {
    0: "holothurian",
    1: "echinus",
    2: "scallop",
    3: "starfish",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def read_records(source: Path, split: str) -> list[dict]:
    image_dir = source / "images" / split
    label_dir = source / "labels" / split
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    records = []
    seen_stems = set()
    for image in images:
        if image.stem in seen_stems:
            raise RuntimeError(f"Duplicate image stem in {image_dir}: {image.stem}")
        seen_stems.add(image.stem)
        label = label_dir / f"{image.stem}.txt"
        counts = [0, 0, 0, 0]
        if label.exists():
            for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) < 5:
                    raise ValueError(f"Malformed label: {label}:{line_no}")
                class_id = int(float(fields[0]))
                if class_id not in CLASS_NAMES:
                    raise ValueError(f"Unexpected class id {class_id}: {label}:{line_no}")
                counts[class_id] += 1
        records.append({"image": image, "label": label, "counts": counts, "instances": sum(counts)})
    return records


def state_objective(counts: list[int], present: list[int], empty: int, targets: dict) -> float:
    class_error = sum(
        ((counts[i] - targets["class_counts"][i]) / max(targets["class_counts"][i], 1.0)) ** 2
        for i in range(4)
    )
    present_error = sum(
        ((present[i] - targets["class_images"][i]) / max(targets["class_images"][i], 1.0)) ** 2
        for i in range(4)
    )
    empty_error = ((empty - targets["empty_images"]) / max(targets["empty_images"], 1.0)) ** 2
    return class_error + 0.05 * present_error + 0.01 * empty_error


def select_records(records: list[dict], fraction: float, seed: int) -> tuple[list[dict], dict]:
    if not records:
        return [], {"target_images": 0, "class_counts": [0] * 4, "class_images": [0] * 4, "empty_images": 0}
    rng = random.Random(seed)
    target_images = max(1, round(len(records) * fraction))
    full_counts = [sum(record["counts"][i] for record in records) for i in range(4)]
    full_present = [sum(record["counts"][i] > 0 for record in records) for i in range(4)]
    full_empty = sum(record["instances"] == 0 for record in records)
    ratio = target_images / len(records)
    targets = {
        "target_images": target_images,
        "class_counts": [value * ratio for value in full_counts],
        "class_images": [value * ratio for value in full_present],
        "empty_images": full_empty * ratio,
    }

    selected: list[int] = []
    selected_set = set()
    remaining = set(range(len(records)))
    counts = [0, 0, 0, 0]
    present = [0, 0, 0, 0]
    empty = 0
    for _ in range(target_images):
        best_score = float("inf")
        best = []
        for index in remaining:
            record = records[index]
            new_counts = [counts[i] + record["counts"][i] for i in range(4)]
            new_present = [present[i] + int(record["counts"][i] > 0) for i in range(4)]
            score = state_objective(new_counts, new_present, empty + int(record["instances"] == 0), targets)
            if score < best_score - 1e-12:
                best_score = score
                best = [index]
            elif abs(score - best_score) <= 1e-12:
                best.append(index)
        index = rng.choice(best)
        record = records[index]
        selected.append(index)
        selected_set.add(index)
        remaining.remove(index)
        counts = [counts[i] + record["counts"][i] for i in range(4)]
        present = [present[i] + int(record["counts"][i] > 0) for i in range(4)]
        empty += int(record["instances"] == 0)

    current = state_objective(counts, present, empty, targets)
    no_improvement = 0
    for _ in range(max(2000, target_images * 8)):
        selected_pos = rng.randrange(len(selected))
        out_index = selected[selected_pos]
        in_index = rng.choice(tuple(remaining))
        out_record = records[out_index]
        in_record = records[in_index]
        new_counts = [counts[i] - out_record["counts"][i] + in_record["counts"][i] for i in range(4)]
        new_present = [
            present[i] - int(out_record["counts"][i] > 0) + int(in_record["counts"][i] > 0) for i in range(4)
        ]
        new_empty = empty - int(out_record["instances"] == 0) + int(in_record["instances"] == 0)
        score = state_objective(new_counts, new_present, new_empty, targets)
        if score < current - 1e-12:
            selected[selected_pos] = in_index
            selected_set.remove(out_index)
            selected_set.add(in_index)
            remaining.remove(in_index)
            remaining.add(out_index)
            counts, present, empty, current = new_counts, new_present, new_empty, score
            no_improvement = 0
        else:
            no_improvement += 1
            if no_improvement >= 3000:
                break
    return [records[index] for index in sorted(selected_set)], targets


def summarize(records: list[dict]) -> dict:
    counts = [sum(record["counts"][i] for record in records) for i in range(4)]
    instances = [record["instances"] for record in records]
    total = sum(counts)
    return {
        "images": len(records),
        "annotations": total,
        "empty_images": sum(value == 0 for value in instances),
        "class_counts": {CLASS_NAMES[i]: counts[i] for i in range(4)},
        "class_proportions": {CLASS_NAMES[i]: (counts[i] / total if total else 0.0) for i in range(4)},
        "instances_per_image": {
            "mean": (sum(instances) / len(instances) if instances else 0.0),
            "median": percentile(instances, 0.5),
            "P10": percentile(instances, 0.1),
            "P90": percentile(instances, 0.9),
        },
    }


def copy_subset(records: list[dict], source: Path, output: Path, split: str) -> list[dict]:
    del source
    rows = []
    image_out = output / "images" / split
    label_out = output / "labels" / split
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)
    for record in records:
        dst_image = image_out / record["image"].name
        shutil.copy2(record["image"], dst_image)
        dst_label = label_out / record["label"].name
        if record["label"].exists():
            shutil.copy2(record["label"], dst_label)
        rows.append(
            {
                "split": split,
                "source_image": str(record["image"]),
                "source_label": str(record["label"]) if record["label"].exists() else "",
                "subset_image": str(dst_image),
                "subset_label": str(dst_label) if record["label"].exists() else "",
                "instances": record["instances"],
                **{CLASS_NAMES[i]: record["counts"][i] for i in range(4)},
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(r"D:\duo\DUO_811"))
    parser.add_argument("--output", type=Path, default=Path(r"D:\yolo-ce\datasets\DUO_small_811"))
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if not args.source.exists():
        raise FileNotFoundError(args.source)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    all_stats = {"source": str(args.source), "output": str(args.output), "fraction": args.fraction, "seed": args.seed, "splits": {}}
    manifest_rows = []
    for split in SPLITS:
        source_records = read_records(args.source, split)
        selected_records, targets = select_records(source_records, args.fraction, args.seed + SPLITS.index(split))
        manifest_rows.extend(copy_subset(selected_records, args.source, args.output, split))
        all_stats["splits"][split] = {
            "source": summarize(source_records),
            "subset": summarize(selected_records),
            "target": targets,
        }

    with (args.output / "subset_manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["split", "source_image", "source_label", "subset_image", "subset_label", "instances", *CLASS_NAMES.values()]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    (args.output / "subset_stats.json").write_text(json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "README.md").write_text(
        "# DUO small 811 subset\n\n"
        f"Deterministic per-split {args.fraction:.0%} subset, seed={args.seed}.\n"
        "The original `D:/duo/DUO_811` data was not modified. See `subset_stats.json` and `subset_manifest.csv`.\n",
        encoding="utf-8",
    )
    print(json.dumps(all_stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
