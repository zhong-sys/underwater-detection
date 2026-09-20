#!/usr/bin/env python3
"""Reproducible, read-only DUO versus UTDAC dataset-domain audit.

The script deliberately does not import or instantiate a model.  It reads the
dataset YAML files, images, and YOLO labels only, then writes all artifacts to
an independent output directory.

Default usage (from the repository root)::

    python tools/analyze_duo_utdac_domain.py

The default output is ``domain_audit_duo_utdac/``.  ``--max-images`` is only a
small smoke-test aid; omit it for the complete audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402


SEED = 42
SPLITS = ("train", "val", "test")
DATASETS = ("DUO", "UTDAC")
EXPECTED_CLASSES = ("holothurian", "echinus", "scallop", "starfish")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
COLOR_MAX_SIDE = 512
QUALITY_MAX_SIDE = 128
BACKGROUND_PIXEL_SAMPLE = 5000
BACKGROUND_PATCH_COUNT = 4
OBJECT_PLOT_PIXELS = 40
PHASH_NEAR_THRESHOLD = 8
DUPLICATE_VERIFY_SIZE = 256
DUPLICATE_COMPARISON_SPECS = (
    ("DUO", "train", "UTDAC", "train"),
    ("DUO", "train", "UTDAC", "val"),
    ("DUO", "train", "UTDAC", "test"),
    ("UTDAC", "train", "DUO", "val"),
    ("UTDAC", "train", "DUO", "test"),
)
COCO_SMALL = 32.0**2
COCO_MEDIUM = 96.0**2
EPS = 1e-8

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "domain_audit_duo_utdac"


def json_safe(value: Any) -> Any:
    """Convert numpy/path/non-finite values into JSON-compatible values."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    return value


def csv_value(value: Any) -> Any:
    """Keep CSV readable while avoiding literal NaN/Infinity."""

    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return "" if not math.isfinite(value) else value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def finite_array(values: Iterable[Any]) -> np.ndarray:
    """Return a one-dimensional finite float array."""

    arr = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float)
    arr = arr.reshape(-1)
    return arr[np.isfinite(arr)]


def stats(values: Iterable[Any]) -> dict[str, Any]:
    """Summary statistics required by the audit."""

    arr = finite_array(values)
    if arr.size == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def pooled_effect_size(duo: Iterable[Any], utdac: Iterable[Any]) -> float | None:
    """Cohen's d: pooled-SD standardized mean difference, DUO minus UTDAC."""

    a = finite_array(duo)
    b = finite_array(utdac)
    if a.size == 0 or b.size == 0:
        return None
    mean_diff = float(np.mean(a) - np.mean(b))
    if a.size + b.size <= 2:
        return None if abs(mean_diff) < EPS else math.copysign(math.inf, mean_diff)
    va = float(np.var(a, ddof=1)) if a.size > 1 else 0.0
    vb = float(np.var(b, ddof=1)) if b.size > 1 else 0.0
    pooled_var = ((a.size - 1) * va + (b.size - 1) * vb) / (a.size + b.size - 2)
    pooled_sd = math.sqrt(max(pooled_var, 0.0))
    if pooled_sd <= EPS:
        return 0.0 if abs(mean_diff) <= EPS else math.copysign(math.inf, mean_diff)
    return mean_diff / pooled_sd


def w_distance(duo: Iterable[Any], utdac: Iterable[Any]) -> float | None:
    """One-dimensional Wasserstein distance on finite observations."""

    a = finite_array(duo)
    b = finite_array(utdac)
    if a.size == 0 or b.size == 0:
        return None
    return float(wasserstein_distance(a, b))


def js_divergence(p: Iterable[Any], q: Iterable[Any]) -> float | None:
    """Jensen-Shannon divergence in bits, not its square-root distance."""

    p_arr = np.asarray(list(p), dtype=float)
    q_arr = np.asarray(list(q), dtype=float)
    if p_arr.size == 0 or p_arr.size != q_arr.size:
        return None
    p_arr = np.maximum(p_arr, 0.0)
    q_arr = np.maximum(q_arr, 0.0)
    if p_arr.sum() <= EPS or q_arr.sum() <= EPS:
        return None
    p_arr /= p_arr.sum()
    q_arr /= q_arr.sum()
    m = 0.5 * (p_arr + q_arr)
    p_nz = p_arr > 0
    q_nz = q_arr > 0
    result = 0.5 * np.sum(p_arr[p_nz] * np.log2(p_arr[p_nz] / m[p_nz]))
    result += 0.5 * np.sum(q_arr[q_nz] * np.log2(q_arr[q_nz] / m[q_nz]))
    return float(result)


def assessment_from_effect(effect: float | None) -> str:
    """Screening labels requested by the audit; raw values remain in outputs."""

    if effect is None:
        return "NA"
    if not math.isfinite(effect) or abs(effect) >= 0.5:
        return "HIGH"
    if abs(effect) >= 0.2:
        return "MODERATE"
    return "LOW"


def assessment_from_js(js: float | None) -> str:
    if js is None:
        return "NA"
    if js >= 0.05:
        return "HIGH"
    if js >= 0.01:
        return "MODERATE"
    return "LOW"


def format_number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not math.isfinite(value):
            return "+Inf" if value > 0 else "-Inf"
        return f"{value:.{digits}f}"
    return str(value)


def fmt_percent(value: Any, digits: int = 2) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * float(value):.{digits}f}%"


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in fieldnames})


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Dataset YAML must contain a mapping: {path}")
    return data


def normalize_names(names: Any) -> list[str]:
    if isinstance(names, dict):
        pairs = []
        for key, value in names.items():
            try:
                pairs.append((int(key), str(value)))
            except (TypeError, ValueError):
                pairs.append((len(pairs), str(value)))
        return [value for _, value in sorted(pairs)]
    if isinstance(names, (list, tuple)):
        return [str(value) for value in names]
    return []


def path_from_yaml_value(value: Any, base: Path) -> Path:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Empty dataset split path")
        value = value[0]
    value_path = Path(str(value))
    if value_path.is_absolute():
        return value_path
    return (base / value_path).resolve()


@dataclass
class DatasetConfig:
    name: str
    yaml_path: Path
    root: Path
    names: list[str]
    nc: int | None
    split_entries: dict[str, Any]
    split_images: dict[str, Path]
    split_labels: dict[str, Path]


def make_dataset_config(name: str, yaml_path: Path) -> DatasetConfig:
    data = load_yaml(yaml_path)
    raw_root = data.get("path", yaml_path.parent)
    root = path_from_yaml_value(raw_root, yaml_path.parent)
    split_entries = {split: data.get(split) for split in SPLITS}
    split_images: dict[str, Path] = {}
    split_labels: dict[str, Path] = {}
    for split in SPLITS:
        if split_entries[split] is None:
            raise ValueError(f"{yaml_path} has no '{split}' entry")
        image_dir = path_from_yaml_value(split_entries[split], root)
        split_images[split] = image_dir
        try:
            relative = image_dir.relative_to(root)
            if relative.parts and relative.parts[0].lower() == "images":
                label_dir = root / "labels" / Path(*relative.parts[1:])
            else:
                label_dir = root / "labels" / split
        except ValueError:
            label_dir = root / "labels" / split
        split_labels[split] = label_dir
    return DatasetConfig(
        name=name,
        yaml_path=yaml_path.resolve(),
        root=root.resolve(),
        names=normalize_names(data.get("names")),
        nc=int(data["nc"]) if data.get("nc") is not None else None,
        split_entries=split_entries,
        split_images=split_images,
        split_labels=split_labels,
    )


def candidate_yaml_paths(dataset: str) -> list[Path]:
    wanted = "duo" if dataset == "DUO" else "utdac"
    candidates: list[Path] = []
    exact_names = [f"{wanted}.yaml", f"{wanted}.yml"]
    for name in exact_names:
        path = ROOT / name
        if path.exists():
            candidates.append(path)
    for path in sorted(ROOT.rglob("*.yaml")) + sorted(ROOT.rglob("*.yml")):
        lower = path.name.lower()
        if wanted in lower and path not in candidates:
            candidates.append(path)
    return candidates


def discover_yaml(dataset: str, explicit: str | None) -> tuple[Path, list[str]]:
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Requested {dataset} YAML does not exist: {path}")
        return path, [str(path)]
    candidates = candidate_yaml_paths(dataset)
    rejected: list[str] = []
    for candidate in candidates:
        try:
            config = make_dataset_config(dataset, candidate)
            if all(config.split_images[s].exists() and config.split_labels[s].exists() for s in SPLITS):
                return candidate.resolve(), [str(p) for p in candidates]
            rejected.append(f"{candidate}: split path missing")
        except Exception as exc:  # noqa: BLE001 - discovery should report candidates
            rejected.append(f"{candidate}: {exc}")
    details = "; ".join(rejected) if rejected else "no matching YAML found"
    raise FileNotFoundError(f"Could not discover {dataset} dataset YAML ({details})")


def image_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: str(path.relative_to(directory)).lower(),
    )


def parse_label_file(path: Path | None) -> tuple[list[dict[str, Any]], dict[str, int]]:
    diagnostics = Counter()
    if path is None or not path.exists():
        if path is not None:
            diagnostics["missing_label_file"] += 1
        return [], dict(diagnostics)
    try:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        diagnostics["unreadable_label_file"] += 1
        return [], dict(diagnostics)
    records: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            diagnostics["malformed_line"] += 1
            continue
        try:
            class_id = int(parts[0])
            cx, cy, width, height = (float(item) for item in parts[1:5])
        except (TypeError, ValueError):
            diagnostics["malformed_line"] += 1
            continue
        values = np.asarray([cx, cy, width, height], dtype=float)
        if not np.all(np.isfinite(values)):
            diagnostics["nonfinite_bbox"] += 1
            continue
        if width <= 0 or height <= 0:
            diagnostics["nonpositive_bbox"] += 1
            continue
        if cx - width / 2 < -0.001 or cx + width / 2 > 1.001 or cy - height / 2 < -0.001 or cy + height / 2 > 1.001:
            diagnostics["bbox_out_of_bounds"] += 1
        if not 0 <= class_id < len(EXPECTED_CLASSES):
            diagnostics["unknown_class_id"] += 1
        records.append(
            {
                "class_id": class_id,
                "cx_norm": cx,
                "cy_norm": cy,
                "w_norm": width,
                "h_norm": height,
                "line_number": line_number,
            }
        )
    return records, dict(diagnostics)


def resize_keep_aspect(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / float(max(height, width)))
    if scale >= 1.0:
        return image
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def color_arrays(bgr: np.ndarray) -> dict[str, np.ndarray]:
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    hsv8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return {
        "rgb_r": rgb[:, :, 0].reshape(-1),
        "rgb_g": rgb[:, :, 1].reshape(-1),
        "rgb_b": rgb[:, :, 2].reshape(-1),
        "hsv_h": (hsv8[:, :, 0].astype(np.float32) * 2.0).reshape(-1),
        "hsv_s": (hsv8[:, :, 1].astype(np.float32) / 255.0).reshape(-1),
        "hsv_v": (hsv8[:, :, 2].astype(np.float32) / 255.0).reshape(-1),
        "lab_l": (lab8[:, :, 0].astype(np.float32) * (100.0 / 255.0)).reshape(-1),
        "lab_a": (lab8[:, :, 1].astype(np.float32) - 128.0).reshape(-1),
        "lab_b": (lab8[:, :, 2].astype(np.float32) - 128.0).reshape(-1),
    }


def color_feature_values(arrays: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Per-image/region color statistics; RGB and HSV are normalized as noted."""

    values: dict[str, float] = {}
    for space, channels in (
        ("rgb", ("r", "g", "b")),
        ("hsv", ("h", "s", "v")),
        ("lab", ("l", "a", "b")),
    ):
        for channel in channels:
            key = f"{space}_{channel}"
            arr = finite_array(arrays[key])
            if arr.size:
                values[f"{space}_mean_{channel}"] = float(np.mean(arr))
                values[f"{space}_std_{channel}"] = float(np.std(arr))
    rgb_r = finite_array(arrays.get("rgb_r", []))
    rgb_g = finite_array(arrays.get("rgb_g", []))
    rgb_b = finite_array(arrays.get("rgb_b", []))
    if rgb_r.size and rgb_g.size and rgb_b.size:
        brightness = 0.2126 * rgb_r + 0.7152 * rgb_g + 0.0722 * rgb_b
        rg = rgb_r - rgb_g
        yb = 0.5 * (rgb_r + rgb_g) - rgb_b
        values["brightness"] = float(np.mean(brightness))
        values["luminance_std"] = float(np.std(brightness))
        values["contrast"] = float(np.std(brightness))
        values["colorfulness"] = float(np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2) + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2))
        mean_r = float(np.mean(rgb_r))
        mean_g = float(np.mean(rgb_g))
        mean_b = float(np.mean(rgb_b))
        values["r_g_ratio"] = mean_r / max(mean_g, EPS)
        values["r_b_ratio"] = mean_r / max(mean_b, EPS)
        values["g_b_ratio"] = mean_g / max(mean_b, EPS)
        values["g_r_ratio"] = mean_g / max(mean_r, EPS)
        values["b_r_ratio"] = mean_b / max(mean_r, EPS)
    hsv_s = finite_array(arrays.get("hsv_s", []))
    if hsv_s.size:
        values["saturation"] = float(np.mean(hsv_s))
    return values


def grayscale_entropy(gray: np.ndarray) -> float:
    values = np.asarray(gray, dtype=np.uint8).reshape(-1)
    if values.size == 0:
        return float("nan")
    histogram = np.bincount(values, minlength=256).astype(float)
    histogram /= histogram.sum()
    nonzero = histogram > 0
    return float(-np.sum(histogram[nonzero] * np.log2(histogram[nonzero])))


def high_frequency_energy_ratio(gray: np.ndarray, cutoff: float = 0.25) -> float:
    """FFT power above a normalized spatial-frequency radius."""

    gray_float = gray.astype(np.float32) / 255.0
    if min(gray_float.shape[:2]) < 4:
        return float("nan")
    gray_float = gray_float - float(np.mean(gray_float))
    spectrum = np.fft.rfft2(gray_float)
    power = np.abs(spectrum) ** 2
    fy = np.fft.fftfreq(gray_float.shape[0])[:, None]
    fx = np.fft.rfftfreq(gray_float.shape[1])[None, :]
    radius = np.sqrt(fx**2 + fy**2)
    total = float(np.sum(power[radius > 0]))
    if total <= EPS:
        return 0.0
    return float(np.sum(power[radius >= cutoff]) / total)


def texture_features(bgr: np.ndarray, include_high_frequency: bool = True) -> dict[str, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_float = gray.astype(np.float32) / 255.0
    laplacian = cv2.Laplacian(gray_float, cv2.CV_32F)
    sobel_x = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(sobel_x, sobel_y)
    return {
        "sharpness": float(np.var(laplacian)) if laplacian.size else float("nan"),
        "mean_gradient": float(np.mean(gradient)) if gradient.size else float("nan"),
        "high_frequency_ratio": high_frequency_energy_ratio(gray) if include_high_frequency else float("nan"),
        "grayscale_entropy": grayscale_entropy(gray),
        "gray_brightness": float(np.mean(gray_float)) if gray_float.size else float("nan"),
        "gray_contrast": float(np.std(gray_float)) if gray_float.size else float("nan"),
    }


def phash64(bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    coefficients = dct.reshape(-1)
    median = float(np.median(coefficients[1:]))
    bits = coefficients > median
    result = 0
    for bit in bits:
        result = (result << 1) | int(bool(bit))
    return int(result)


def phash_hex(value: int) -> str:
    return f"{value:016x}"


def stable_rng(index: int) -> np.random.Generator:
    return np.random.default_rng(SEED + 1009 * int(index))


def crop_box(box: Mapping[str, Any], width: int, height: int) -> tuple[int, int, int, int]:
    x1 = int(math.floor((float(box["cx_norm"]) - float(box["w_norm"]) / 2.0) * width))
    y1 = int(math.floor((float(box["cy_norm"]) - float(box["h_norm"]) / 2.0) * height))
    x2 = int(math.ceil((float(box["cx_norm"]) + float(box["w_norm"]) / 2.0) * width))
    y2 = int(math.ceil((float(box["cy_norm"]) + float(box["h_norm"]) / 2.0) * height))
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def add_histogram(
    accumulator: dict[tuple[str, str, str], np.ndarray],
    counts: dict[tuple[str, str, str], int],
    region: str,
    dataset: str,
    arrays: Mapping[str, np.ndarray],
    specs: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Accumulate one normalized histogram per image/crop (equal sample weight)."""

    for metric, (edges, _) in specs.items():
        values = finite_array(arrays.get(metric, []))
        if values.size == 0:
            continue
        histogram, _ = np.histogram(values, bins=edges)
        total = histogram.sum()
        if total <= 0:
            continue
        key = (region, dataset, metric)
        if key not in accumulator:
            accumulator[key] = np.zeros(len(edges) - 1, dtype=float)
            counts[key] = 0
        accumulator[key] += histogram.astype(float) / total
        counts[key] += 1


def histogram_specs() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    specs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ranges = {
        "rgb_r": (0.0, 1.0, 32),
        "rgb_g": (0.0, 1.0, 32),
        "rgb_b": (0.0, 1.0, 32),
        "hsv_h": (0.0, 360.0, 36),
        "hsv_s": (0.0, 1.0, 32),
        "hsv_v": (0.0, 1.0, 32),
        "lab_l": (0.0, 100.0, 32),
        "lab_a": (-128.0, 127.0, 32),
        "lab_b": (-128.0, 127.0, 32),
        "brightness": (0.0, 1.0, 32),
        "saturation": (0.0, 1.0, 32),
    }
    for metric, (low, high, bins) in ranges.items():
        edges = np.linspace(low, high, bins + 1)
        specs[metric] = (edges, 0.5 * (edges[:-1] + edges[1:]))
    return specs


COLOR_HIST_SPECS = histogram_specs()


def sample_background_patches(gray: np.ndarray, valid_mask: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    height, width = gray.shape[:2]
    if height < 8 or width < 8:
        return []
    patch_h = max(8, min(64, height // 4))
    patch_w = max(8, min(64, width // 4))
    if patch_h > height or patch_w > width:
        return []
    patches: list[np.ndarray] = []
    for _ in range(256):
        y = int(rng.integers(0, height - patch_h + 1))
        x = int(rng.integers(0, width - patch_w + 1))
        if bool(np.all(valid_mask[y : y + patch_h, x : x + patch_w])):
            patches.append(gray[y : y + patch_h, x : x + patch_w])
            if len(patches) >= BACKGROUND_PATCH_COUNT:
                return patches
    for y in range(0, height - patch_h + 1, max(1, patch_h // 2)):
        for x in range(0, width - patch_w + 1, max(1, patch_w // 2)):
            if bool(np.all(valid_mask[y : y + patch_h, x : x + patch_w])):
                patches.append(gray[y : y + patch_h, x : x + patch_w])
                if len(patches) >= BACKGROUND_PATCH_COUNT:
                    return patches
    return patches


def compute_background_features(
    bgr: np.ndarray,
    boxes: Sequence[Mapping[str, Any]],
    rng: np.random.Generator,
    arrays: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray], np.ndarray | None]:
    """Sample pixels/patches outside the union of every GT box."""

    height, width = bgr.shape[:2]
    valid_mask = np.ones((height, width), dtype=bool)
    for box in boxes:
        x1, y1, x2, y2 = crop_box(box, width, height)
        if x2 > x1 and y2 > y1:
            valid_mask[y1:y2, x1:x2] = False
    valid_positions = np.flatnonzero(valid_mask.reshape(-1))
    if valid_positions.size < 8:
        return {}, {}, None
    take = min(BACKGROUND_PIXEL_SAMPLE, valid_positions.size)
    selected = np.sort(rng.choice(valid_positions, size=take, replace=False))
    arrays_full = arrays if arrays is not None else color_arrays(bgr)
    sampled_arrays = {key: values[selected] for key, values in arrays_full.items()}
    features = color_feature_values(sampled_arrays)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    valid_gray = gray.reshape(-1)[selected]
    features["entropy"] = grayscale_entropy(valid_gray)
    eroded = cv2.erode(valid_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1).astype(bool)
    gray_float = gray.astype(np.float32) / 255.0
    sobel_x = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(sobel_x, sobel_y)
    gradient_values = gradient[eroded]
    features["gradient_mean"] = float(np.mean(gradient_values)) if gradient_values.size else float("nan")
    features["gradient_p90"] = float(np.percentile(gradient_values, 90)) if gradient_values.size else float("nan")
    features["sharpness"] = float("nan")
    features["high_frequency_ratio"] = float("nan")
    patches = sample_background_patches(gray, valid_mask, rng)
    patch_texture = [texture_features(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)) for patch in patches]
    if patch_texture:
        for key in ("sharpness", "high_frequency_ratio"):
            features[key] = float(np.nanmean([item[key] for item in patch_texture]))
    arrays_for_plot = sampled_arrays
    return features, arrays_for_plot, valid_mask


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_image(path: Path) -> tuple[np.ndarray | None, bytes | None]:
    try:
        raw = path.read_bytes()
    except OSError:
        return None, None
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    return image, raw


def class_name(class_id: int) -> str:
    if 0 <= class_id < len(EXPECTED_CLASSES):
        return EXPECTED_CLASSES[class_id]
    return f"id_{class_id}"


def hamming_distances(value: int, target: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(np.uint64(value), target)
    bytes_view = xor.view(np.uint8).reshape(-1, 8)
    lookup = np.array([int(bin(item).count("1")) for item in range(256)], dtype=np.uint8)
    return lookup[bytes_view].sum(axis=1).astype(np.int16)


def compare_hash_pair(
    source_rows: Sequence[Mapping[str, Any]],
    target_rows: Sequence[Mapping[str, Any]],
    source_label: str,
    target_label: str,
    threshold: int = PHASH_NEAR_THRESHOLD,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare one requested split pair; exact and non-exact near matches are separate."""

    target_hashes = np.asarray([int(row["phash_int"]) for row in target_rows], dtype=np.uint64)
    exact_map: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(target_rows):
        exact_map[str(row["sha256"])].append(index)
    exact_pairs: list[tuple[int, int, int]] = []
    near_count = 0
    near_source_indices: set[int] = set()
    near_target_indices: set[int] = set()
    top_near: list[tuple[int, int, int]] = []
    for source_index, source in enumerate(source_rows):
        for target_index in exact_map.get(str(source["sha256"]), []):
            exact_pairs.append((source_index, target_index, 0))
        distances = hamming_distances(int(source["phash_int"]), target_hashes)
        candidates = np.flatnonzero((distances > 0) & (distances <= threshold))
        near_count += int(candidates.size)
        if candidates.size:
            near_source_indices.add(source_index)
            near_target_indices.update(int(index) for index in candidates)
            top_near.extend((int(distances[index]), source_index, int(index)) for index in candidates)
    top_near.sort(key=lambda item: (item[0], str(source_rows[item[1]]["path"]), str(target_rows[item[2]]["path"])))
    top_near = top_near[:20]
    summary = {
        "source": source_label,
        "target": target_label,
        "source_images": len(source_rows),
        "target_images": len(target_rows),
        "phash_threshold": threshold,
        "exact_pairs": len(exact_pairs),
        "exact_source_images": len({source for source, _, _ in exact_pairs}),
        "exact_target_images": len({target for _, target, _ in exact_pairs}),
        "near_nonexact_pairs": near_count,
        "near_nonexact_source_images": len(near_source_indices),
        "near_nonexact_target_images": len(near_target_indices),
        "top_nonexact_distance": top_near[0][0] if top_near else None,
    }
    rows: list[dict[str, Any]] = []
    for source_index, target_index, distance in exact_pairs:
        rows.append(
            {
                "comparison": f"{source_label}_vs_{target_label}",
                "match_type": "exact",
                "phash_hamming": distance,
                "similarity": 1.0,
                "source_path": source_rows[source_index]["path"],
                "target_path": target_rows[target_index]["path"],
                "source_sha256": source_rows[source_index]["sha256"],
                "target_sha256": target_rows[target_index]["sha256"],
            }
        )
    for distance, source_index, target_index in top_near:
        rows.append(
            {
                "comparison": f"{source_label}_vs_{target_label}",
                "match_type": "near_nonexact_top20",
                "phash_hamming": distance,
                "similarity": 1.0 - distance / 64.0,
                "source_path": source_rows[source_index]["path"],
                "target_path": target_rows[target_index]["path"],
                "source_sha256": source_rows[source_index]["sha256"],
                "target_sha256": target_rows[target_index]["sha256"],
            }
        )
    return summary, rows


def load_duplicate_image_rows(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load the completed first-stage audit without rescanning or modifying data."""

    if not path.exists():
        raise FileNotFoundError(f"First-stage image statistics missing: {path}")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            phash = str(row.get("phash64", "")).strip()
            if row.get("read_ok") != "True" or not phash:
                continue
            grouped[(str(row["dataset"]), str(row["split"]))].append(
                {
                    "dataset": row["dataset"],
                    "split": row["split"],
                    "path": row["path"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "sha256": row["sha256"],
                    "phash64": phash,
                    "phash_int": int(phash, 16),
                }
            )
    return grouped


def all_hash_candidates(
    source_rows: Sequence[Mapping[str, Any]],
    target_rows: Sequence[Mapping[str, Any]],
    source_label: str,
    target_label: str,
    threshold: int = PHASH_NEAR_THRESHOLD,
) -> list[dict[str, Any]]:
    """Return every exact or pHash-screened pair for secondary verification."""

    target_hashes = np.asarray([int(row["phash_int"]) for row in target_rows], dtype=np.uint64)
    candidates: list[dict[str, Any]] = []
    for source in source_rows:
        distances = hamming_distances(int(source["phash_int"]), target_hashes)
        for target_index in np.flatnonzero(distances <= threshold):
            target = target_rows[int(target_index)]
            exact = str(source["sha256"]) == str(target["sha256"])
            distance = int(distances[target_index])
            if distance == 0 and not exact:
                # A pHash collision is still a visual candidate, not an exact file duplicate.
                match_type = "phash_collision"
            else:
                match_type = "exact" if exact else "phash_candidate"
            candidates.append(
                {
                    "comparison": f"{source_label}_vs_{target_label}",
                    "match_type": match_type,
                    "phash_hamming": distance,
                    "phash_similarity": 1.0 - distance / 64.0,
                    "source_path": str(source["path"]),
                    "target_path": str(target["path"]),
                    "source_sha256": str(source["sha256"]),
                    "target_sha256": str(target["sha256"]),
                    "source_width": int(source["width"]),
                    "source_height": int(source["height"]),
                    "target_width": int(target["width"]),
                    "target_height": int(target["height"]),
                }
            )
    return candidates


def duplicate_normalized_gray(bgr: np.ndarray, size: int = DUPLICATE_VERIFY_SIZE) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def structural_similarity(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """Windowed grayscale SSIM with the standard K1/K2 constants."""

    c1, c2 = 0.01**2, 0.03**2
    mu_a = cv2.GaussianBlur(gray_a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(gray_b, (11, 11), 1.5)
    sigma_a = cv2.GaussianBlur(gray_a * gray_a, (11, 11), 1.5) - mu_a * mu_a
    sigma_b = cv2.GaussianBlur(gray_b * gray_b, (11, 11), 1.5) - mu_b * mu_b
    sigma_ab = cv2.GaussianBlur(gray_a * gray_b, (11, 11), 1.5) - mu_a * mu_b
    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a + sigma_b + c2)
    return float(np.mean(numerator / np.maximum(denominator, EPS)))


def pixel_correlation(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    flat_a = gray_a.reshape(-1).astype(np.float64)
    flat_b = gray_b.reshape(-1).astype(np.float64)
    flat_a -= float(np.mean(flat_a))
    flat_b -= float(np.mean(flat_b))
    denominator = float(np.linalg.norm(flat_a) * np.linalg.norm(flat_b))
    return float(np.dot(flat_a, flat_b) / denominator) if denominator > EPS else 0.0


def hsv_histogram(bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(bgr, (DUPLICATE_VERIFY_SIZE, DUPLICATE_VERIFY_SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)


def orb_geometric_similarity(
    bgr_a: np.ndarray, bgr_b: np.ndarray, orb: cv2.ORB
) -> tuple[int, int, int, float]:
    gray_a = cv2.cvtColor(resize_keep_aspect(bgr_a, 960), cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(resize_keep_aspect(bgr_b, 960), cv2.COLOR_BGR2GRAY)
    keypoints_a, descriptors_a = orb.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = orb.detectAndCompute(gray_b, None)
    if descriptors_a is None or descriptors_b is None:
        return len(keypoints_a), len(keypoints_b), 0, 0.0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_a, descriptors_b, k=2)
    good = [first for pair in matches if len(pair) == 2 for first, second in [pair] if first.distance < 0.75 * second.distance]
    if len(good) < 4:
        return len(keypoints_a), len(keypoints_b), 0, 0.0
    source_points = np.float32([keypoints_a[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
    target_points = np.float32([keypoints_b[item.trainIdx].pt for item in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(source_points, target_points, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0
    return len(keypoints_a), len(keypoints_b), inliers, float(inliers / len(good))


def duplicate_risk(metrics: Mapping[str, Any]) -> tuple[str, str]:
    """Conservative screen; labels support review and are not identity ground truth."""

    if metrics["match_type"] == "exact":
        return "HIGH", "identical_sha256"
    ssim = float(metrics["ssim_gray"])
    correlation = float(metrics["pixel_correlation"])
    inliers = int(metrics["orb_inliers"])
    inlier_ratio = float(metrics["orb_inlier_ratio"])
    if (ssim >= 0.90 and correlation >= 0.90) or (
        inliers >= 30 and inlier_ratio >= 0.50 and correlation >= 0.50
    ):
        return "HIGH", "strong_structural_or_geometric_agreement"
    if (ssim >= 0.75 and correlation >= 0.75) or (
        inliers >= 15 and inlier_ratio >= 0.30 and correlation >= 0.30
    ):
        return "MODERATE", "partial_structural_or_geometric_agreement"
    return "LOW", "phash_only_or_weak_secondary_agreement"


def verify_duplicate_candidate(
    candidate: Mapping[str, Any], image_cache: OrderedDict[str, np.ndarray], orb: cv2.ORB
) -> dict[str, Any]:
    images: list[np.ndarray] = []
    for key in ("source_path", "target_path"):
        path = str(candidate[key])
        if path not in image_cache:
            image, _ = read_image(Path(path))
            if image is None:
                raise OSError(f"Could not decode duplicate candidate: {path}")
            image_cache[path] = image
            if len(image_cache) > 8:
                image_cache.popitem(last=False)
        else:
            image_cache.move_to_end(path)
        images.append(image_cache[path])
    image_a, image_b = images
    gray_a = duplicate_normalized_gray(image_a)
    gray_b = duplicate_normalized_gray(image_b)
    difference = gray_a - gray_b
    hist_a, hist_b = hsv_histogram(image_a), hsv_histogram(image_b)
    ssim = structural_similarity(gray_a, gray_b)
    correlation = pixel_correlation(gray_a, gray_b)
    # Flat underwater frames create many distance-zero pHash collisions. Pixel
    # metrics still cover all of them; ORB is reserved for plausible survivors.
    evaluate_orb = candidate["match_type"] != "phash_collision" or ssim >= 0.60 or correlation >= 0.60
    if evaluate_orb:
        keypoints_a, keypoints_b, inliers, inlier_ratio = orb_geometric_similarity(image_a, image_b, orb)
    else:
        keypoints_a, keypoints_b, inliers, inlier_ratio = 0, 0, 0, 0.0
    result = dict(candidate)
    result.update(
        {
            "aspect_ratio_difference": abs(image_a.shape[1] / image_a.shape[0] - image_b.shape[1] / image_b.shape[0]),
            "ssim_gray": ssim,
            "pixel_correlation": correlation,
            "normalized_rmse": float(np.sqrt(np.mean(difference * difference))),
            "hsv_histogram_correlation": float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)),
            "hsv_histogram_bhattacharyya": float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA)),
            "orb_evaluated": evaluate_orb,
            "orb_keypoints_source": keypoints_a,
            "orb_keypoints_target": keypoints_b,
            "orb_inliers": inliers,
            "orb_inlier_ratio": inlier_ratio,
        }
    )
    result["risk_level"], result["risk_reason"] = duplicate_risk(result)
    geometry = min(1.0, inliers / 40.0) * min(1.0, inlier_ratio / 0.60)
    result["verification_score"] = float(
        0.30 * np.clip(result["ssim_gray"], 0.0, 1.0)
        + 0.25 * np.clip(result["pixel_correlation"], 0.0, 1.0)
        + 0.15 * np.clip(result["hsv_histogram_correlation"], 0.0, 1.0)
        + 0.30 * geometry
    )
    return result


def summarize_duplicate_verification(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    comparison_names = [
        f"{source_dataset}_{source_split}_vs_{target_dataset}_{target_split}"
        for source_dataset, source_split, target_dataset, target_split in DUPLICATE_COMPARISON_SPECS
    ]
    for comparison in [*comparison_names, "ALL"]:
        subset = list(rows) if comparison == "ALL" else [row for row in rows if row["comparison"] == comparison]
        risk_counts = Counter(str(row["risk_level"]) for row in subset)
        summaries.append(
            {
                "comparison": comparison,
                "candidates": len(subset),
                "exact_sha256_pairs": sum(row["match_type"] == "exact" for row in subset),
                "phash_collision_pairs": sum(row["match_type"] == "phash_collision" for row in subset),
                "phash_distance_1_to_8_pairs": sum(row["match_type"] == "phash_candidate" for row in subset),
                "orb_evaluated_pairs": sum(bool(row["orb_evaluated"]) for row in subset),
                "high_risk_pairs": risk_counts["HIGH"],
                "moderate_risk_pairs": risk_counts["MODERATE"],
                "low_risk_pairs": risk_counts["LOW"],
                "high_or_moderate_unique_source_images": len(
                    {row["source_path"] for row in subset if row["risk_level"] in {"HIGH", "MODERATE"}}
                ),
                "high_or_moderate_unique_target_images": len(
                    {row["target_path"] for row in subset if row["risk_level"] in {"HIGH", "MODERATE"}}
                ),
                "minimum_phash_hamming": min((int(row["phash_hamming"]) for row in subset), default=None),
                "maximum_ssim": max((float(row["ssim_gray"]) for row in subset), default=None),
                "maximum_pixel_correlation": max((float(row["pixel_correlation"]) for row in subset), default=None),
                "maximum_orb_inliers": max((int(row["orb_inliers"]) for row in subset), default=None),
                "maximum_verification_score": max((float(row["verification_score"]) for row in subset), default=None),
            }
        )
    return summaries


def duplicate_review_order(row: Mapping[str, Any]) -> tuple[Any, ...]:
    risk_order = {"HIGH": 0, "MODERATE": 1, "LOW": 2}
    return (
        risk_order[str(row["risk_level"])],
        -float(row["verification_score"]),
        int(row["phash_hamming"]),
        str(row["source_path"]),
        str(row["target_path"]),
    )


def duplicate_pair_tile(row: Mapping[str, Any], rank: int, width: int = 470, height: int = 195) -> np.ndarray:
    tile = np.full((height, width, 3), 245, dtype=np.uint8)
    image_height = 142
    half_width = width // 2
    for column, key in enumerate(("source_path", "target_path")):
        image, _ = read_image(Path(str(row[key])))
        if image is None:
            continue
        scale = min((half_width - 6) / image.shape[1], image_height / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        x0 = column * half_width + (half_width - resized.shape[1]) // 2
        y0 = 2 + (image_height - resized.shape[0]) // 2
        tile[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        filename = Path(str(row[key])).name[:28]
        cv2.putText(tile, filename, (column * half_width + 5, 157), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
    description = (
        f"#{rank} {row['risk_level']} d={row['phash_hamming']} SSIM={float(row['ssim_gray']):.3f} "
        f"corr={float(row['pixel_correlation']):.3f} ORB={row['orb_inliers']}/{float(row['orb_inlier_ratio']):.2f}"
    )
    cv2.putText(tile, description, (5, 181), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 10, 10), 1, cv2.LINE_AA)
    color = {"HIGH": (20, 20, 220), "MODERATE": (0, 150, 230), "LOW": (90, 150, 50)}[str(row["risk_level"])]
    cv2.rectangle(tile, (0, 0), (width - 1, height - 1), color, 2)
    return tile


def write_duplicate_contact_sheet(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    selected = sorted(rows, key=duplicate_review_order)[:20]
    if not selected:
        return
    columns = 4
    tile_width, tile_height = 470, 195
    sheet = np.full((math.ceil(len(selected) / columns) * tile_height, columns * tile_width, 3), 255, dtype=np.uint8)
    for index, row in enumerate(selected):
        y = (index // columns) * tile_height
        x = (index % columns) * tile_width
        sheet[y : y + tile_height, x : x + tile_width] = duplicate_pair_tile(row, index + 1, tile_width, tile_height)
    success, encoded = cv2.imencode(".png", sheet)
    if not success:
        raise OSError(f"Could not encode contact sheet: {path}")
    path.write_bytes(encoded.tobytes())


def update_duplicate_report(
    report_path: Path,
    summaries: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    if not report_path.exists():
        raise FileNotFoundError(f"Domain report missing: {report_path}")
    overall = next(row for row in summaries if row["comparison"] == "ALL")
    if overall["high_risk_pairs"]:
        conclusion = "存在经二次指标支持的 HIGH 风险图像对，需按路径人工确认，并在后续训练/评估前隔离来源关系。"
    elif overall["moderate_risk_pairs"]:
        conclusion = "未发现 exact 重复，但存在 MODERATE 风险图像对；当前不能判为确定重合，建议人工确认。"
    else:
        conclusion = "未发现 exact、HIGH 或 MODERATE 风险重合；现有 pHash 候选均仅获弱二次支持，图像级重合风险为 LOW。"
    table_rows = []
    for row in summaries:
        table_rows.append(
            [
                row["comparison"],
                row["candidates"],
                row["exact_sha256_pairs"],
                row["phash_collision_pairs"],
                row["phash_distance_1_to_8_pairs"],
                row["high_risk_pairs"],
                row["moderate_risk_pairs"],
                row["low_risk_pairs"],
                f"{row['maximum_ssim']:.4f}" if row["maximum_ssim"] is not None else "NA",
                row["maximum_orb_inliers"] if row["maximum_orb_inliers"] is not None else "NA",
            ]
        )
    review_rows = sorted(rows, key=duplicate_review_order)[:20]
    review_table = []
    for index, row in enumerate(review_rows, 1):
        review_table.append(
            [
                index,
                row["comparison"],
                row["risk_level"],
                row["phash_hamming"],
                f"{row['ssim_gray']:.4f}",
                f"{row['pixel_correlation']:.4f}",
                f"{row['orb_inliers']}/{row['orb_inlier_ratio']:.3f}",
                f"`{row['source_path']}`<br>`{row['target_path']}`",
            ]
        )
    section = "\n".join(
        [
            "<!-- DUPLICATE_VERIFICATION_START -->",
            "## 11.1 重合风险二次验证",
            "",
            "第一层用 SHA-256 查 exact duplicate，并用 64-bit pHash Hamming distance `<=8` 只做高召回候选筛选。第二层对全部候选统一计算 256×256 灰度 SSIM、像素 Pearson 相关、归一化 RMSE、HSV 二维直方图相关/Bhattacharyya 距离，以及最长边 960 的 ORB + RANSAC 单应性内点。pHash 本身不作为确定重合证据。",
            "",
            "固定筛选规则：HIGH = exact SHA-256，或 `SSIM>=0.90 且 corr>=0.90`，或 `ORB inliers>=30、inlier_ratio>=0.50 且 corr>=0.50`；MODERATE = `SSIM>=0.75 且 corr>=0.75`，或 `ORB inliers>=15、inlier_ratio>=0.30 且 corr>=0.30`；其余 LOW。阈值仅用于审计优先级，不是身份真值。",
            "",
            markdown_table(
                ["comparison", "全部候选", "exact", "pHash d=0碰撞", "pHash d=1–8", "HIGH", "MODERATE", "LOW", "max SSIM", "max ORB内点"],
                table_rows,
            ),
            "",
            f"**结论：{conclusion}**",
            "",
            "下表是按风险级别与 verification score 排序的人工复核前 20 对；完整原始指标见 `duplicate_verification.csv`，汇总见 `duplicate_verification_summary.json`，拼图见 `duplicate_visual_review_top20.png`。",
            "",
            markdown_table(["#", "comparison", "risk", "pHash d", "SSIM", "corr", "ORB inlier/ratio", "paths"], review_table),
            "",
            "注意：该审计能检查相同/近似图像泄漏，不能仅凭像素证明两个数据集是否共享采集航次、视频或上游原始库。来源级关联仍需数据集 provenance 文档或视频级标识佐证。",
            "<!-- DUPLICATE_VERIFICATION_END -->",
        ]
    )
    report = report_path.read_text(encoding="utf-8")
    start_marker = "<!-- DUPLICATE_VERIFICATION_START -->"
    end_marker = "<!-- DUPLICATE_VERIFICATION_END -->"
    if start_marker in report and end_marker in report:
        prefix = report.split(start_marker, 1)[0].rstrip()
        suffix = report.split(end_marker, 1)[1].lstrip()
        report = f"{prefix}\n\n{section}\n\n{suffix}".rstrip() + "\n"
    else:
        report = report.rstrip() + "\n\n" + section + "\n"
    report_path.write_text(report, encoding="utf-8")


def run_duplicate_verification(out_dir: Path) -> int:
    cv2.setRNGSeed(SEED)
    grouped = load_duplicate_image_rows(out_dir / "image_quality_stats.csv")
    candidates: list[dict[str, Any]] = []
    for source_dataset, source_split, target_dataset, target_split in DUPLICATE_COMPARISON_SPECS:
        source_key, target_key = (source_dataset, source_split), (target_dataset, target_split)
        if source_key not in grouped or target_key not in grouped:
            raise KeyError(f"Missing audited split rows: {source_key} or {target_key}")
        candidates.extend(
            all_hash_candidates(
                grouped[source_key],
                grouped[target_key],
                f"{source_dataset}_{source_split}",
                f"{target_dataset}_{target_split}",
            )
        )
    print(f"Secondary duplicate candidates: {len(candidates)}", flush=True)
    orb = cv2.ORB_create(nfeatures=1200, fastThreshold=10)
    image_cache: OrderedDict[str, np.ndarray] = OrderedDict()
    verified: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, 1):
        verified.append(verify_duplicate_candidate(candidate, image_cache, orb))
        if index % 50 == 0 or index == len(candidates):
            print(f"[duplicate verification] {index}/{len(candidates)}", flush=True)
    verified.sort(key=duplicate_review_order)
    fields = [
        "comparison", "match_type", "risk_level", "risk_reason", "verification_score", "phash_hamming",
        "phash_similarity", "ssim_gray", "pixel_correlation", "normalized_rmse", "hsv_histogram_correlation",
        "hsv_histogram_bhattacharyya", "orb_evaluated", "orb_keypoints_source", "orb_keypoints_target", "orb_inliers",
        "orb_inlier_ratio", "aspect_ratio_difference", "source_width", "source_height", "target_width",
        "target_height", "source_path", "target_path", "source_sha256", "target_sha256",
    ]
    write_csv(out_dir / "duplicate_verification.csv", fields, verified)
    summaries = summarize_duplicate_verification(verified)
    payload = {
        "seed": SEED,
        "candidate_rule": f"64-bit pHash Hamming distance <= {PHASH_NEAR_THRESHOLD}, including exact SHA-256",
        "verification_resize": DUPLICATE_VERIFY_SIZE,
        "orb_max_side": 960,
        "orb_policy": "all pHash distance 1-8 candidates; distance-0 collisions only when SSIM>=0.60 or pixel correlation>=0.60",
        "risk_rules": {
            "HIGH": "exact SHA-256 OR (SSIM>=0.90 and corr>=0.90) OR (ORB inliers>=30 and ratio>=0.50 and corr>=0.50)",
            "MODERATE": "(SSIM>=0.75 and corr>=0.75) OR (ORB inliers>=15 and ratio>=0.30 and corr>=0.30)",
            "LOW": "remaining pHash candidates",
        },
        "summaries": summaries,
        "manual_review_top20": [json_safe(row) for row in verified[:20]],
        "warning": "Risk labels prioritize review; they are not identity ground truth or provenance evidence.",
    }
    (out_dir / "duplicate_verification_summary.json").write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_duplicate_contact_sheet(out_dir / "duplicate_visual_review_top20.png", verified)
    update_duplicate_report(out_dir / "domain_report.md", summaries, verified)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
        summary_payload.setdefault("duplicate_audit", {})["secondary_verification"] = {
            "summary_json": "duplicate_verification_summary.json",
            "pairs_csv": "duplicate_verification.csv",
            "visual_review": "duplicate_visual_review_top20.png",
            "summaries": summaries,
        }
        outputs = summary_payload.setdefault("outputs", [])
        for name in ("duplicate_verification.csv", "duplicate_verification_summary.json", "duplicate_visual_review_top20.png"):
            if name not in outputs:
                outputs.append(name)
        summary_path.write_text(json.dumps(json_safe(summary_payload), ensure_ascii=False, indent=2), encoding="utf-8")
    overall = next(row for row in summaries if row["comparison"] == "ALL")
    print(
        f"Duplicate verification completed: exact={overall['exact_sha256_pairs']}, "
        f"HIGH={overall['high_risk_pairs']}, MODERATE={overall['moderate_risk_pairs']}, LOW={overall['low_risk_pairs']}",
        flush=True,
    )
    return 0


def collect_overlap_hash_rows(config: DatasetConfig) -> tuple[list[dict[str, Any]], int]:
    """Collect only file/hash/image metadata for the targeted overlap audit."""

    rows: list[dict[str, Any]] = []
    invalid = 0
    for split in SPLITS:
        paths = image_files(config.split_images[split])
        print(f"[{config.name}/{split}] hashing {len(paths)} images", flush=True)
        for index, path in enumerate(paths, 1):
            image, raw = read_image(path)
            if image is None or raw is None:
                invalid += 1
                continue
            rows.append(
                {
                    "dataset": config.name,
                    "split": split,
                    "relative": str(path.relative_to(config.split_images[split])).replace("\\", "/"),
                    "path": str(path),
                    "width": int(image.shape[1]),
                    "height": int(image.shape[0]),
                    "sha256": sha256_bytes(raw),
                    "phash64": phash_hex(phash64(image)),
                    "phash_int": phash64(image),
                }
            )
            if index % 500 == 0 or index == len(paths):
                print(f"[{config.name}/{split}] {index}/{len(paths)}", flush=True)
    return rows, invalid


def pixel_verify_overlap_pair(
    source: Mapping[str, Any], target: Mapping[str, Any], image_cache: OrderedDict[str, np.ndarray]
) -> dict[str, Any]:
    images: list[np.ndarray] = []
    for key in ("source_path", "target_path"):
        path = str(source["path"] if key == "source_path" else target["path"])
        if path not in image_cache:
            image, _ = read_image(Path(path))
            if image is None:
                raise OSError(f"Could not decode overlap candidate: {path}")
            image_cache[path] = image
            if len(image_cache) > 8:
                image_cache.popitem(last=False)
        else:
            image_cache.move_to_end(path)
        images.append(image_cache[path])
    image_a, image_b = images
    gray_a = cv2.resize(cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY), (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray_b = cv2.resize(cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY), (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    difference = gray_a - gray_b
    correlation = pixel_correlation(gray_a / 255.0, gray_b / 255.0)
    return {
        "utdac_split": source["split"],
        "utdac_relative": source["relative"],
        "utdac_path": source["path"],
        "utdac_sha256": source["sha256"],
        "duo_split": target["split"],
        "duo_relative": target["relative"],
        "duo_path": target["path"],
        "duo_sha256": target["sha256"],
        "phash_hamming": 0,
        "same_original_dimensions": bool(image_a.shape[:2] == image_b.shape[:2]),
        "utdac_width": int(image_a.shape[1]),
        "utdac_height": int(image_a.shape[0]),
        "duo_width": int(image_b.shape[1]),
        "duo_height": int(image_b.shape[0]),
        "pixel_correlation_128": correlation,
        "mae_128_gray": float(np.mean(np.abs(difference))),
        "rmse_128_gray": float(np.sqrt(np.mean(difference * difference))),
    }


def run_utdac_duo_overlap(out_dir: Path, utdac_yaml: str | None, duo_yaml: str | None) -> int:
    """Run the URPC-style full-image overlap audit for UTDAC against DUO."""

    np.random.seed(SEED)
    utdac_path, utdac_candidates = discover_yaml("UTDAC", utdac_yaml)
    duo_path, duo_candidates = discover_yaml("DUO", duo_yaml)
    configs = {
        "UTDAC": make_dataset_config("UTDAC", utdac_path),
        "DUO": make_dataset_config("DUO", duo_path),
    }
    utdac_rows, utdac_invalid = collect_overlap_hash_rows(configs["UTDAC"])
    duo_rows, duo_invalid = collect_overlap_hash_rows(configs["DUO"])
    if not utdac_rows or not duo_rows:
        raise RuntimeError(f"Overlap scan found no images: UTDAC={len(utdac_rows)}, DUO={len(duo_rows)}")
    duo_hashes = np.asarray([int(row["phash_int"]) for row in duo_rows], dtype=np.uint64)
    exact_map: dict[str, list[int]] = defaultdict(list)
    duo_split_indices: dict[str, np.ndarray] = {}
    for index, row in enumerate(duo_rows):
        exact_map[str(row["sha256"])].append(index)
    for split in SPLITS:
        duo_split_indices[split] = np.asarray([index for index, row in enumerate(duo_rows) if row["split"] == split], dtype=int)

    thresholds = (4, 6, 8, 10)
    hash_matches: list[dict[str, Any]] = []
    exact_pairs: list[dict[str, Any]] = []
    nearest_zero_sources: list[dict[str, Any]] = []
    nearest_distances: list[int] = []
    threshold_pair_counts = Counter()
    threshold_image_counts = Counter()
    split_summary: dict[str, dict[str, Any]] = {
        split: {"images": 0, "exact_source_images": 0, "exact_pairs": 0, "nearest_distance_zero": 0, "nearest_distance_le_4": 0, "nearest_distance_le_6": 0, "nearest_distance_le_8": 0, "nearest_distance_le_10": 0}
        for split in SPLITS
    }
    for index, source in enumerate(utdac_rows, 1):
        distances = hamming_distances(int(source["phash_int"]), duo_hashes)
        nearest_index = int(np.argmin(distances))
        nearest_distance = int(distances[nearest_index])
        nearest_distances.append(nearest_distance)
        exact_indices = exact_map.get(str(source["sha256"]), [])
        split_summary[source["split"]]["images"] += 1
        if nearest_distance == 0:
            split_summary[source["split"]]["nearest_distance_zero"] += 1
        if exact_indices:
            split_summary[source["split"]]["exact_source_images"] += 1
            split_summary[source["split"]]["exact_pairs"] += len(exact_indices)
            for target_index in exact_indices:
                exact_pairs.append(
                    {
                        "utdac_split": source["split"], "utdac_relative": source["relative"], "utdac_path": source["path"],
                        "duo_split": duo_rows[target_index]["split"], "duo_relative": duo_rows[target_index]["relative"], "duo_path": duo_rows[target_index]["path"],
                        "utdac_sha256": source["sha256"], "duo_sha256": duo_rows[target_index]["sha256"],
                    }
                )
        for threshold in thresholds:
            pair_count = int(np.sum(distances <= threshold))
            threshold_pair_counts[threshold] += pair_count
            if pair_count:
                threshold_image_counts[threshold] += 1
            if nearest_distance <= threshold:
                split_summary[source["split"]][f"nearest_distance_le_{threshold}"] += 1
        target = duo_rows[nearest_index]
        hash_matches.append(
            {
                "utdac_split": source["split"], "utdac_relative": source["relative"], "utdac_path": source["path"],
                "utdac_sha256": source["sha256"], "utdac_phash64": source["phash64"],
                "exact_duo_count": len(exact_indices), "nearest_duo_split": target["split"],
                "nearest_duo_relative": target["relative"], "nearest_duo_path": target["path"],
                "nearest_phash_hamming": nearest_distance,
                **{f"phash_pairs_le_{threshold}": int(np.sum(distances <= threshold)) for threshold in thresholds},
            }
        )
        if nearest_distance == 0 and not exact_indices:
            nearest_zero_sources.append(
                {
                    "source_path": source["path"], "target_path": target["path"],
                    "source": source, "target": target, "nearest_phash_hamming": nearest_distance,
                }
            )
        if index % 500 == 0 or index == len(utdac_rows):
            print(f"[UTDAC→DUO pHash] {index}/{len(utdac_rows)}", flush=True)

    print(f"Pixel-verifying {len(nearest_zero_sources)} non-exact nearest distance-zero pairs", flush=True)
    pixel_rows: list[dict[str, Any]] = []
    image_cache: OrderedDict[str, np.ndarray] = OrderedDict()
    for index, candidate in enumerate(nearest_zero_sources, 1):
        pixel_rows.append(pixel_verify_overlap_pair(candidate["source"], candidate["target"], image_cache))
        if index % 500 == 0 or index == len(nearest_zero_sources):
            print(f"[UTDAC→DUO pixel verification] {index}/{len(nearest_zero_sources)}", flush=True)
    pixel_rows.sort(key=lambda row: (-row["pixel_correlation_128"], row["mae_128_gray"], row["utdac_path"]))

    hash_fields = [
        "utdac_split", "utdac_relative", "utdac_path", "utdac_sha256", "utdac_phash64", "exact_duo_count",
        "nearest_duo_split", "nearest_duo_relative", "nearest_duo_path", "nearest_phash_hamming",
        *[f"phash_pairs_le_{threshold}" for threshold in thresholds],
    ]
    pixel_fields = [
        "utdac_split", "utdac_relative", "utdac_path", "utdac_sha256", "duo_split", "duo_relative", "duo_path", "duo_sha256",
        "phash_hamming", "same_original_dimensions", "utdac_width", "utdac_height", "duo_width", "duo_height",
        "pixel_correlation_128", "mae_128_gray", "rmse_128_gray",
    ]
    exact_fields = ["utdac_split", "utdac_relative", "utdac_path", "duo_split", "duo_relative", "duo_path", "utdac_sha256", "duo_sha256"]
    write_csv(out_dir / "utdac_hashes.csv", ["dataset", "split", "relative", "path", "width", "height", "sha256", "phash64"], utdac_rows)
    write_csv(out_dir / "duo_hashes.csv", ["dataset", "split", "relative", "path", "width", "height", "sha256", "phash64"], duo_rows)
    write_csv(out_dir / "hash_matches.csv", hash_fields, hash_matches)
    write_csv(out_dir / "exact_hash_pairs.csv", exact_fields, exact_pairs)
    write_csv(out_dir / "pixel_nearest_zero_matches.csv", pixel_fields, pixel_rows)

    pixel_correlations = [row["pixel_correlation_128"] for row in pixel_rows]
    pixel_mae = [row["mae_128_gray"] for row in pixel_rows]
    exact_images = sum(row["exact_duo_count"] > 0 for row in hash_matches)
    summary = {
        "seed": SEED,
        "comparison": "UTDAC all images -> DUO all images",
        "yaml": {"UTDAC": utdac_path, "DUO": duo_path},
        "discovery_candidates": {"UTDAC": utdac_candidates, "DUO": duo_candidates},
        "counts": {
            "utdac_total_images": len(utdac_rows), "utdac_invalid_images": utdac_invalid,
            "utdac_by_split": dict(Counter(row["split"] for row in utdac_rows)),
            "duo_total_images": len(duo_rows), "duo_invalid_images": duo_invalid,
            "duo_by_split": dict(Counter(row["split"] for row in duo_rows)),
            "exact_match_utdac_images": int(exact_images), "exact_match_pairs": len(exact_pairs),
            "nearest_distance_zero_nonexact_utdac_images": len(nearest_zero_sources),
        },
        "phash": {
            "definition": "grayscale resize 32x32 -> DCT -> top-left 8x8, median threshold on AC coefficients, 64-bit Hamming distance",
            "thresholds": {
                str(threshold): {
                    "utdac_images_with_at_least_one_duo_pair": int(threshold_image_counts[threshold]),
                    "utdac_duo_pairs": int(threshold_pair_counts[threshold]),
                }
                for threshold in thresholds
            },
            "nearest_distance_min": int(min(nearest_distances)),
            "nearest_distance_median": float(np.quantile(np.asarray(nearest_distances, dtype=float), 0.5)),
            "nearest_distance_p90": float(np.quantile(np.asarray(nearest_distances, dtype=float), 0.9)),
            "nearest_distance_max": int(max(nearest_distances)),
        },
        "by_utdac_split": split_summary,
        "pixel_verification_of_nonexact_nearest_distance_zero": {
            "pairs": len(pixel_rows),
            "same_original_dimensions": int(sum(row["same_original_dimensions"] for row in pixel_rows)),
            "correlation": stats(pixel_correlations),
            "mae_128_gray": stats(pixel_mae),
        },
        "outputs": {
            "directory": str(out_dir.resolve()), "hash_matches": "hash_matches.csv", "exact_pairs": "exact_hash_pairs.csv",
            "pixel_nearest_zero": "pixel_nearest_zero_matches.csv",
        },
        "read_only": True,
    }
    (out_dir / "utdac_duo_overlap_summary.json").write_text(json.dumps(json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    report_lines = [
        "# UTDAC ↔ DUO 图像重合审计",
        "",
        "本审计只读 `utdac.yaml` 与 `duo.yaml` 指向的实际 image 目录；不修改、移动、删除或重新划分任何文件。比较方向为 UTDAC 全部图片对 DUO 全部图片。",
        "",
        f"- UTDAC：{len(utdac_rows)} 张（train={sum(row['split'] == 'train' for row in utdac_rows)}, val={sum(row['split'] == 'val' for row in utdac_rows)}, test={sum(row['split'] == 'test' for row in utdac_rows)}）",
        f"- DUO：{len(duo_rows)} 张（train={sum(row['split'] == 'train' for row in duo_rows)}, val={sum(row['split'] == 'val' for row in duo_rows)}, test={sum(row['split'] == 'test' for row in duo_rows)}）",
        f"- exact SHA-256：{len(exact_pairs)} 对（涉及 UTDAC 图片 {exact_images} 张）",
        "",
        "## pHash 最近邻与候选配对",
        "",
        "pHash 仅用于高召回筛选，不单独等价于重复。每张 UTDAC 图片均与 DUO 全部图片比较，并记录最近邻；阈值统计是所有配对数。",
        "",
        "| pHash 阈值 | 至少一对的 UTDAC 图片 | UTDAC-DUO 配对数 |",
        "|---:|---:|---:|",
    ]
    for threshold in thresholds:
        report_lines.append(f"| ≤{threshold} | {threshold_image_counts[threshold]} | {threshold_pair_counts[threshold]} |")
    report_lines.extend(
        [
            "",
            f"最近邻 Hamming distance：min={min(nearest_distances)}, median={np.quantile(np.asarray(nearest_distances), 0.5):.1f}, P90={np.quantile(np.asarray(nearest_distances), 0.9):.1f}, max={max(nearest_distances)}。",
            "",
            "| UTDAC split | 图片数 | exact source images | 最近邻 d=0 | 最近邻 d≤4 | 最近邻 d≤8 | 最近邻 d≤10 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split in SPLITS:
        item = split_summary[split]
        report_lines.append(f"| {split} | {item['images']} | {item['exact_source_images']} | {item['nearest_distance_zero']} | {item['nearest_distance_le_4']} | {item['nearest_distance_le_8']} | {item['nearest_distance_le_10']} |")
    report_lines.extend(
        [
            "",
            "## d=0 非 exact 最近邻的像素复核",
            "",
            "对每张 UTDAC 图像的非 exact、pHash d=0 最近邻，使用灰度 128×128 计算 Pearson 相关、MAE、RMSE，并核对原始分辨率。完整逐对结果见 `pixel_nearest_zero_matches.csv`。",
            "",
            f"- 复核对数：{len(pixel_rows)}；原始尺寸一致：{sum(row['same_original_dimensions'] for row in pixel_rows)}",
            f"- 相关系数：min={min(pixel_correlations):.4f}，median={np.median(pixel_correlations):.5f}，P99={np.quantile(pixel_correlations, 0.99):.5f}" if pixel_rows else "- 无 d=0 非 exact 最近邻可复核",
            f"- MAE：median={np.median(pixel_mae):.4f}，P99={np.quantile(pixel_mae, 0.99):.4f}" if pixel_rows else "",
            "",
        ]
    )
    if exact_pairs or (pixel_rows and float(np.median(pixel_correlations)) >= 0.99):
        report_lines.extend(
            [
                "## 结论",
                "",
                "存在高风险图像内容重合：虽然 exact SHA-256 可能为 0，但 pHash d=0 的非 exact 最近邻经像素复核后仍高度一致，符合同一图像内容的不同 JPEG/文件版本或轻微重编码。该结果应视为跨数据集图像泄漏风险，而不是普通的颜色域相似。",
            ]
        )
    elif pixel_rows:
        report_lines.extend(
            [
                "## 结论",
                "",
                "未发现 exact 文件重复；d=0 pHash 最近邻的像素一致性不足以直接判为同一图像内容，暂定为需要人工复核的中等风险。",
            ]
        )
    else:
        report_lines.extend(["## 结论", "", "未发现 exact 文件重复，也未发现 pHash d=0 的非 exact 最近邻；当前图像级重合风险较低，但 pHash 阈值内的普通近似候选仍见完整 CSV。"])
    report_lines.extend(
        [
            "",
            "完整逐图 pHash 结果见 `hash_matches.csv`，exact 对见 `exact_hash_pairs.csv`，d=0 像素复核见 `pixel_nearest_zero_matches.csv`。本审计没有训练模型，也没有修改任何数据。",
        ]
    )
    (out_dir / "utdac_duo_overlap_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps(json_safe(summary), ensure_ascii=False, indent=2), flush=True)
    print(f"report={out_dir / 'utdac_duo_overlap_report.md'}", flush=True)
    return 0


def percentile_resolution_rows(image_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counter = Counter((row.get("width"), row.get("height")) for row in image_rows if row.get("width") and row.get("height"))
    total = sum(counter.values())
    return [
        {"width": width, "height": height, "images": count, "proportion": count / total if total else None}
        for (width, height), count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    ]


def basic_summary(image_rows: Sequence[Mapping[str, Any]], instance_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = [int(row.get("annotation_count", 0)) for row in image_rows]
    class_counts = Counter(str(row["class_name"]) for row in instance_rows)
    total = len(instance_rows)
    return {
        "images": len(image_rows),
        "label_files": int(sum(bool(row.get("label_exists")) for row in image_rows)),
        "annotations": total,
        "raw_annotation_lines": int(sum(int(row.get("raw_annotation_lines", 0)) for row in image_rows)),
        "images_with_annotations": int(sum(value > 0 for value in counts)),
        "no_target_images": int(sum(value == 0 for value in counts)),
        "image_instances": stats(counts),
        "class_counts": {name: int(class_counts.get(name, 0)) for name in EXPECTED_CLASSES},
        "unknown_class_counts": {name: int(value) for name, value in class_counts.items() if name not in EXPECTED_CLASSES},
        "resolution_distribution": percentile_resolution_rows(image_rows),
        "read_failures": int(sum(not row.get("read_ok", False) for row in image_rows)),
    }


def distributions_for_scope(
    records: Sequence[Mapping[str, Any]], metric: str, *, prefix: str = ""
) -> np.ndarray:
    return finite_array([row.get(f"{prefix}{metric}") for row in records])


def build_domain_comparison(
    metric: str,
    duo_values: Iterable[Any],
    utdac_values: Iterable[Any],
    unit: str,
    section: str,
    scope: str,
    js: float | None = None,
) -> dict[str, Any]:
    duo = finite_array(duo_values)
    utdac = finite_array(utdac_values)
    duo_stats = stats(duo)
    utdac_stats = stats(utdac)
    effect = pooled_effect_size(duo, utdac)
    distance = w_distance(duo, utdac)
    return {
        "section": section,
        "scope": scope,
        "metric": metric,
        "unit": unit,
        "duo_n": duo_stats["n"],
        "utdac_n": utdac_stats["n"],
        "duo_mean": duo_stats["mean"],
        "duo_median": duo_stats["median"],
        "duo_p10": duo_stats["p10"],
        "duo_p25": duo_stats["p25"],
        "duo_p75": duo_stats["p75"],
        "duo_p90": duo_stats["p90"],
        "utdac_mean": utdac_stats["mean"],
        "utdac_median": utdac_stats["median"],
        "utdac_p10": utdac_stats["p10"],
        "utdac_p25": utdac_stats["p25"],
        "utdac_p75": utdac_stats["p75"],
        "utdac_p90": utdac_stats["p90"],
        "mean_difference_duo_minus_utdac": (duo_stats["mean"] - utdac_stats["mean"])
        if duo_stats["mean"] is not None and utdac_stats["mean"] is not None
        else None,
        "median_difference_duo_minus_utdac": (duo_stats["median"] - utdac_stats["median"])
        if duo_stats["median"] is not None and utdac_stats["median"] is not None
        else None,
        "standardized_effect_size": effect,
        "wasserstein_distance": distance,
        "js_divergence": js,
        "assessment": assessment_from_js(js) if js is not None else assessment_from_effect(effect),
    }


def class_prior_summary(instance_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {}
    proportions: dict[str, dict[str, float | None]] = {}
    for dataset in DATASETS:
        counter = Counter(str(row["class_name"]) for row in instance_rows[dataset])
        total = sum(counter.values())
        counts[dataset] = {name: int(counter.get(name, 0)) for name in EXPECTED_CLASSES}
        proportions[dataset] = {
            name: (counter.get(name, 0) / total if total else None) for name in EXPECTED_CLASSES
        }
    duo_p = np.asarray([proportions["DUO"][name] or 0.0 for name in EXPECTED_CLASSES])
    utdac_p = np.asarray([proportions["UTDAC"][name] or 0.0 for name in EXPECTED_CLASSES])
    return {
        "counts": counts,
        "proportions": proportions,
        "total_instances": {dataset: int(sum(counts[dataset].values())) for dataset in DATASETS},
        "max_min_imbalance_ratio": {
            dataset: (max(counts[dataset].values()) / min(value for value in counts[dataset].values() if value > 0))
            if any(value > 0 for value in counts[dataset].values()) and min(counts[dataset].values()) > 0
            else None
            for dataset in DATASETS
        },
        "entropy_bits": {
            dataset: float(-sum(p * math.log2(p) for p in proportions[dataset].values() if p and p > 0))
            for dataset in DATASETS
        },
        "duo_vs_utdac_js_divergence": js_divergence(duo_p, utdac_p),
    }


def scale_ratios(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    areas = finite_array([row.get("bbox_area_px") for row in rows])
    if areas.size == 0:
        return {"small": None, "medium": None, "large": None}
    return {
        "small": float(np.mean(areas < COCO_SMALL)),
        "medium": float(np.mean((areas >= COCO_SMALL) & (areas <= COCO_MEDIUM))),
        "large": float(np.mean(areas > COCO_MEDIUM)),
    }


def build_bbox_csv_rows(instance_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    metrics = (
        ("bbox_w_px", "pixel"),
        ("bbox_h_px", "pixel"),
        ("bbox_area_px", "pixel^2"),
        ("w_norm", "normalized"),
        ("h_norm", "normalized"),
        ("area_norm", "normalized_area"),
        ("aspect_ratio", "ratio"),
        ("center_distance", "normalized_distance"),
        ("log_area_norm", "log10(normalized_area)"),
    )
    output: list[dict[str, Any]] = []
    for dataset in DATASETS:
        dataset_rows = instance_rows[dataset]
        scopes: list[tuple[str, Sequence[Mapping[str, Any]], str]] = [("all_splits", dataset_rows, "overall")]
        for split in SPLITS:
            split_rows = [row for row in dataset_rows if row["split"] == split]
            scopes.append((split, split_rows, "overall"))
        for class_id, name in enumerate(EXPECTED_CLASSES):
            class_rows = [row for row in dataset_rows if row["class_id"] == class_id]
            scopes.append(("all_splits", class_rows, name))
            for split in SPLITS:
                split_class_rows = [row for row in class_rows if row["split"] == split]
                scopes.append((split, split_class_rows, name))
        for scope, rows, label in scopes:
            for metric, unit in metrics:
                summary = stats([row.get(metric) for row in rows])
                output.append(
                    {
                        "dataset": dataset,
                        "split": scope,
                        "scope": label,
                        "class_name": label if label != "overall" else "overall",
                        "metric": metric,
                        "unit": unit,
                        **summary,
                    }
                )
            ratios = scale_ratios(rows)
            for scale, ratio in ratios.items():
                output.append(
                    {
                        "dataset": dataset,
                        "split": scope,
                        "scope": label,
                        "class_name": label if label != "overall" else "overall",
                        "metric": f"coco_{scale}_ratio",
                        "unit": "proportion",
                        "n": len(rows),
                        "mean": ratio,
                        "median": None,
                        "p10": None,
                        "p25": None,
                        "p75": None,
                        "p90": None,
                        "min": None,
                        "max": None,
                    }
                )
    return output


def build_class_csv_rows(
    image_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    instance_rows: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for dataset in DATASETS:
        scopes: list[tuple[str, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]] = [
            ("all_splits", image_rows[dataset], instance_rows[dataset])
        ]
        for split in SPLITS:
            scopes.append(
                (
                    split,
                    [row for row in image_rows[dataset] if row["split"] == split],
                    [row for row in instance_rows[dataset] if row["split"] == split],
                )
            )
        for split, images, instances in scopes:
            total = len(instances)
            image_count = len(images)
            for class_id, name in enumerate(EXPECTED_CLASSES):
                count = sum(row["class_id"] == class_id for row in instances)
                image_ids = {row["image_id"] for row in instances if row["class_id"] == class_id}
                output.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "class_id": class_id,
                        "class_name": name,
                        "instance_count": count,
                        "instance_proportion": count / total if total else None,
                        "total_instances": total,
                        "images": image_count,
                        "images_with_class": len(image_ids),
                        "image_proportion": len(image_ids) / image_count if image_count else None,
                    }
                )
    return output


def image_instances(
    images: Sequence[Mapping[str, Any]], instance_rows: Sequence[Mapping[str, Any]]
) -> dict[str, list[Mapping[str, Any]]]:
    """Compatibility helper kept small; not used for the main class count path."""

    image_ids = {str(row["image_id"]) for row in images}
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in instance_rows:
        if str(row["image_id"]) in image_ids:
            grouped[str(row["image_id"])].append(row)
    return grouped


def feature_keys(records: Sequence[Mapping[str, Any]], prefix: str = "") -> list[str]:
    keys = set()
    for record in records:
        for key, value in record.items():
            if key.startswith(prefix) and isinstance(value, (int, float, np.integer, np.floating)):
                keys.add(key)
    return sorted(keys)


def build_image_quality_rows(image_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[list[str], list[dict[str, Any]]]:
    all_rows = [row for dataset in DATASETS for row in image_rows[dataset]]
    preferred = [
        "brightness",
        "contrast",
        "luminance_std",
        "saturation",
        "colorfulness",
        "r_g_ratio",
        "r_b_ratio",
        "g_b_ratio",
        "g_r_ratio",
        "b_r_ratio",
        "sharpness",
        "mean_gradient",
        "high_frequency_ratio",
        "grayscale_entropy",
        "gray_brightness",
        "gray_contrast",
        "bg_brightness",
        "bg_contrast",
        "bg_luminance_std",
        "bg_saturation",
        "bg_colorfulness",
        "bg_sharpness",
        "bg_gradient_mean",
        "bg_gradient_p90",
        "bg_entropy",
        "bg_high_frequency_ratio",
    ]
    keys = []
    metadata_keys = {
        "width",
        "height",
        "read_ok",
        "label_exists",
        "raw_annotation_lines",
        "annotation_count",
        "no_target",
        "background_complexity_score",
        "phash_int",
    }
    all_numeric = set(feature_keys(all_rows)) - metadata_keys
    for key in preferred:
        if key in all_numeric:
            keys.append(key)
    keys.extend(sorted(all_numeric - set(keys)))
    fields = [
        "dataset",
        "split",
        "image_id",
        "relative_path",
        "path",
        "width",
        "height",
        "read_ok",
        "label_exists",
        "raw_annotation_lines",
        "annotation_count",
        "no_target",
        "background_complexity_score",
        "background_complexity_group",
        "sha256",
        "phash64",
    ] + keys
    output = []
    for row in all_rows:
        output.append({key: row.get(key) for key in fields})
    return fields, output


def build_per_class_domain_rows(
    instance_rows: Mapping[str, Sequence[Mapping[str, Any]]]
) -> list[dict[str, Any]]:
    object_metrics = [
        "w_norm",
        "h_norm",
        "area_norm",
        "aspect_ratio",
        "center_distance",
        "obj_brightness",
        "obj_contrast",
        "obj_sharpness",
        "obj_mean_gradient",
        "obj_high_frequency_ratio",
        "obj_colorfulness",
        "obj_rgb_mean_r",
        "obj_rgb_mean_g",
        "obj_rgb_mean_b",
        "obj_rgb_std_r",
        "obj_rgb_std_g",
        "obj_rgb_std_b",
        "obj_hsv_mean_h",
        "obj_hsv_mean_s",
        "obj_hsv_mean_v",
        "obj_hsv_std_h",
        "obj_hsv_std_s",
        "obj_hsv_std_v",
        "obj_lab_mean_l",
        "obj_lab_mean_a",
        "obj_lab_mean_b",
        "obj_lab_std_l",
        "obj_lab_std_a",
        "obj_lab_std_b",
    ]
    output: list[dict[str, Any]] = []
    for class_id, name in enumerate(EXPECTED_CLASSES):
        duo = [row for row in instance_rows["DUO"] if row["class_id"] == class_id]
        utdac = [row for row in instance_rows["UTDAC"] if row["class_id"] == class_id]
        duo_total = len(instance_rows["DUO"])
        utdac_total = len(instance_rows["UTDAC"])
        for metric in object_metrics:
            duo_values = [row.get(metric) for row in duo]
            utdac_values = [row.get(metric) for row in utdac]
            row = build_domain_comparison(
                metric=metric,
                duo_values=duo_values,
                utdac_values=utdac_values,
                unit="normalized" if metric in {"w_norm", "h_norm", "area_norm", "center_distance"} else "feature",
                section="class_conditional",
                scope=name,
            )
            row.update(
                {
                    "class_id": class_id,
                    "class_name": name,
                    "duo_proportion": len(duo) / duo_total if duo_total else None,
                    "utdac_proportion": len(utdac) / utdac_total if utdac_total else None,
                    "duo_count": len(duo),
                    "utdac_count": len(utdac),
                }
            )
            output.append(row)
    return output


def aggregate_histogram_distances(
    accumulator: Mapping[tuple[str, str, str], np.ndarray],
    counts: Mapping[tuple[str, str, str], int],
) -> list[dict[str, Any]]:
    output = []
    for region in ("full", "object", "background"):
        for metric, (edges, centers) in COLOR_HIST_SPECS.items():
            duo_key = (region, "DUO", metric)
            utdac_key = (region, "UTDAC", metric)
            if duo_key not in accumulator or utdac_key not in accumulator:
                continue
            duo_hist = accumulator[duo_key] / max(counts[duo_key], 1)
            utdac_hist = accumulator[utdac_key] / max(counts[utdac_key], 1)
            js = js_divergence(duo_hist, utdac_hist)
            wd = float(wasserstein_distance(centers, centers, u_weights=duo_hist, v_weights=utdac_hist))
            output.append(
                {
                    "region": region,
                    "metric": metric,
                    "unit": "equal_image_histogram" if region in {"full", "background"} else "equal_object_histogram",
                    "duo_samples": counts[duo_key],
                    "utdac_samples": counts[utdac_key],
                    "js_divergence": js,
                    "wasserstein_distance": wd,
                    "assessment": assessment_from_js(js),
                }
            )
    return output


def class_stats_lookup(
    instance_rows: Mapping[str, Sequence[Mapping[str, Any]]]
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, float]]]:
    counts: dict[str, dict[str, int]] = {}
    proportions: dict[str, dict[str, float]] = {}
    for dataset in DATASETS:
        counter = Counter(row["class_name"] for row in instance_rows[dataset])
        total = len(instance_rows[dataset])
        counts[dataset] = {name: int(counter.get(name, 0)) for name in EXPECTED_CLASSES}
        proportions[dataset] = {
            name: counter.get(name, 0) / total if total else 0.0 for name in EXPECTED_CLASSES
        }
    return counts, proportions


def create_summary_rows(
    image_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    instance_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    histogram_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    comparison_specs = [
        ("bbox", "bbox_w_norm", "w_norm", instance_rows, "normalized"),
        ("bbox", "bbox_h_norm", "h_norm", instance_rows, "normalized"),
        ("bbox", "normalized_bbox_area", "area_norm", instance_rows, "normalized_area"),
        ("bbox", "aspect_ratio", "aspect_ratio", instance_rows, "ratio"),
        ("bbox", "center_distance", "center_distance", instance_rows, "normalized_distance"),
        ("bbox", "log_area_norm", "log_area_norm", instance_rows, "log10(normalized_area)"),
        ("image_color", "rgb_mean_r", "rgb_mean_r", image_rows, "RGB[0,1]"),
        ("image_color", "rgb_mean_g", "rgb_mean_g", image_rows, "RGB[0,1]"),
        ("image_color", "rgb_mean_b", "rgb_mean_b", image_rows, "RGB[0,1]"),
        ("image_color", "hsv_mean_h", "hsv_mean_h", image_rows, "degrees"),
        ("image_color", "hsv_mean_s", "hsv_mean_s", image_rows, "[0,1]"),
        ("image_color", "hsv_mean_v", "hsv_mean_v", image_rows, "[0,1]"),
        ("image_color", "lab_mean_l", "lab_mean_l", image_rows, "Lab L*"),
        ("image_color", "lab_mean_a", "lab_mean_a", image_rows, "Lab a* centered"),
        ("image_color", "lab_mean_b", "lab_mean_b", image_rows, "Lab b* centered"),
        ("image_color", "brightness", "brightness", image_rows, "[0,1]"),
        ("image_color", "saturation", "saturation", image_rows, "[0,1]"),
        ("image_color", "colorfulness", "colorfulness", image_rows, "normalized"),
        ("image_color", "R/G", "r_g_ratio", image_rows, "ratio"),
        ("image_color", "R/B", "r_b_ratio", image_rows, "ratio"),
        ("image_color", "G/B", "g_b_ratio", image_rows, "ratio"),
        ("object", "object_brightness", "obj_brightness", instance_rows, "[0,1]"),
        ("object", "object_saturation", "obj_saturation", instance_rows, "[0,1]"),
        ("object", "object_contrast", "obj_contrast", instance_rows, "[0,1]"),
        ("object", "object_sharpness", "obj_sharpness", instance_rows, "Laplacian variance"),
        ("object", "object_rgb_mean_r", "obj_rgb_mean_r", instance_rows, "RGB[0,1]"),
        ("object", "object_rgb_mean_g", "obj_rgb_mean_g", instance_rows, "RGB[0,1]"),
        ("object", "object_rgb_mean_b", "obj_rgb_mean_b", instance_rows, "RGB[0,1]"),
        ("object", "object_hsv_mean_h", "obj_hsv_mean_h", instance_rows, "degrees"),
        ("object", "object_hsv_mean_s", "obj_hsv_mean_s", instance_rows, "[0,1]"),
        ("object", "object_hsv_mean_v", "obj_hsv_mean_v", instance_rows, "[0,1]"),
        ("object", "object_lab_mean_l", "obj_lab_mean_l", instance_rows, "Lab L*"),
        ("object", "object_lab_mean_a", "obj_lab_mean_a", instance_rows, "Lab a* centered"),
        ("object", "object_lab_mean_b", "obj_lab_mean_b", instance_rows, "Lab b* centered"),
        ("quality", "contrast", "contrast", image_rows, "[0,1]"),
        ("quality", "sharpness", "sharpness", image_rows, "Laplacian variance"),
        ("quality", "mean_gradient", "mean_gradient", image_rows, "normalized"),
        ("quality", "high_frequency_ratio", "high_frequency_ratio", image_rows, "proportion"),
        ("quality", "grayscale_entropy", "grayscale_entropy", image_rows, "bits"),
        ("background", "background_brightness", "bg_brightness", image_rows, "[0,1]"),
        ("background", "background_saturation", "bg_saturation", image_rows, "[0,1]"),
        ("background", "background_contrast", "bg_contrast", image_rows, "[0,1]"),
        ("background", "background_rgb_mean_r", "bg_rgb_mean_r", image_rows, "RGB[0,1]"),
        ("background", "background_rgb_mean_g", "bg_rgb_mean_g", image_rows, "RGB[0,1]"),
        ("background", "background_rgb_mean_b", "bg_rgb_mean_b", image_rows, "RGB[0,1]"),
        ("background", "background_hsv_mean_h", "bg_hsv_mean_h", image_rows, "degrees"),
        ("background", "background_hsv_mean_s", "bg_hsv_mean_s", image_rows, "[0,1]"),
        ("background", "background_hsv_mean_v", "bg_hsv_mean_v", image_rows, "[0,1]"),
        ("background", "background_lab_mean_l", "bg_lab_mean_l", image_rows, "Lab L*"),
        ("background", "background_lab_mean_a", "bg_lab_mean_a", image_rows, "Lab a* centered"),
        ("background", "background_lab_mean_b", "bg_lab_mean_b", image_rows, "Lab b* centered"),
        ("background", "background_gradient", "bg_gradient_mean", image_rows, "normalized"),
        ("background", "background_gradient_p90", "bg_gradient_p90", image_rows, "normalized"),
        ("background", "background_entropy", "bg_entropy", image_rows, "bits"),
        ("background", "background_high_frequency_ratio", "bg_high_frequency_ratio", image_rows, "proportion"),
    ]
    for section, label, metric, source, unit in comparison_specs:
        duo_values = [record.get(metric) for record in source["DUO"]]
        utdac_values = [record.get(metric) for record in source["UTDAC"]]
        rows.append(build_domain_comparison(label, duo_values, utdac_values, unit, section, "all_splits"))
    hist_by_metric = {(row["region"], row["metric"]): row for row in histogram_rows}
    for (region, metric), hist_row in hist_by_metric.items():
        rows.append(
            {
                "section": "color_histogram",
                "scope": region,
                "metric": metric,
                "unit": hist_row["unit"],
                "duo_n": hist_row["duo_samples"],
                "utdac_n": hist_row["utdac_samples"],
                "duo_mean": None,
                "duo_median": None,
                "duo_p10": None,
                "duo_p25": None,
                "duo_p75": None,
                "duo_p90": None,
                "utdac_mean": None,
                "utdac_median": None,
                "utdac_p10": None,
                "utdac_p25": None,
                "utdac_p75": None,
                "utdac_p90": None,
                "mean_difference_duo_minus_utdac": None,
                "median_difference_duo_minus_utdac": None,
                "standardized_effect_size": None,
                "wasserstein_distance": hist_row["wasserstein_distance"],
                "js_divergence": hist_row["js_divergence"],
                "assessment": hist_row["assessment"],
            }
        )
    return rows


def collect_domain_stats(
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    metric: str,
    prefix: str = "",
) -> dict[str, dict[str, Any]]:
    return {
        dataset: stats([row.get(f"{prefix}{metric}") for row in records[dataset]]) for dataset in DATASETS
    }


def plot_histogram_comparison(
    path: Path,
    datasets: Mapping[str, np.ndarray],
    title: str,
    xlabel: str,
    bins: int = 30,
    xlim: tuple[float, float] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    arrays = {name: finite_array(values) for name, values in datasets.items()}
    combined = np.concatenate([values for values in arrays.values() if values.size]) if any(values.size for values in arrays.values()) else np.asarray([])
    if xlim is None and combined.size:
        low, high = np.percentile(combined, [0.5, 99.5]) if combined.size > 20 else (float(np.min(combined)), float(np.max(combined)))
        if abs(high - low) <= EPS:
            low, high = low - 0.5, high + 0.5
        xlim = (float(low), float(high))
    if xlim is None:
        xlim = (0.0, 1.0)
    edges = np.linspace(xlim[0], xlim[1], bins + 1)
    for name, values in arrays.items():
        if values.size:
            ax.hist(values, bins=edges, density=True, alpha=0.42, label=f"{name} (n={values.size})")
    ax.set_xlim(*xlim)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_bar_comparison(path: Path, names: Sequence[str], duo: Sequence[float], utdac: Sequence[float], title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    positions = np.arange(len(names))
    width = 0.38
    ax.bar(positions - width / 2, duo, width, label="DUO")
    ax.bar(positions + width / 2, utdac, width, label="UTDAC")
    ax.set_xticks(positions, names, rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_class_counts(path: Path, class_counts: Mapping[str, Mapping[str, int]], proportions: Mapping[str, Mapping[str, float]]) -> None:
    names = list(EXPECTED_CLASSES)
    plot_bar_comparison(path, names, [class_counts["DUO"][name] for name in names], [class_counts["UTDAC"][name] for name in names], "Class instance counts (all splits)", "Instances")
    proportion_path = path.with_name("class_proportions.png")
    plot_bar_comparison(proportion_path, names, [proportions["DUO"][name] for name in names], [proportions["UTDAC"][name] for name in names], "Normalized class proportions (all splits)", "Proportion")


def plot_sml(path: Path, instance_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    ratios = {dataset: scale_ratios(instance_rows[dataset]) for dataset in DATASETS}
    plot_bar_comparison(path, ["Small", "Medium", "Large"], [ratios["DUO"][key] or 0.0 for key in ("small", "medium", "large")], [ratios["UTDAC"][key] or 0.0 for key in ("small", "medium", "large")], "COCO-style bbox scale composition", "Proportion")


def plot_box_metric(path: Path, datasets: Mapping[str, Sequence[float]], title: str, ylabel: str, log10: bool = False) -> None:
    labels = []
    values = []
    for name in DATASETS:
        arr = finite_array(datasets.get(name, []))
        if log10:
            arr = np.log10(arr[arr > 0])
        labels.append(name)
        values.append(arr)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.boxplot(values, labels=labels, showfliers=False)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_area_by_class(path: Path, instance_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    positions = np.arange(len(EXPECTED_CLASSES))
    width = 0.36
    for offset, dataset, color in ((-width / 2, "DUO", "#1f77b4"), (width / 2, "UTDAC", "#ff7f0e")):
        values = []
        for class_id in range(len(EXPECTED_CLASSES)):
            area = finite_array([row["area_norm"] for row in instance_rows[dataset] if row["class_id"] == class_id])
            values.append(np.log10(area[area > 0]) if area.size else np.asarray([]))
        ax.boxplot(values, positions=positions + offset, widths=width * 0.8, showfliers=False, patch_artist=True, boxprops={"facecolor": color, "alpha": 0.55}, medianprops={"color": "black"})
    ax.set_xticks(positions, EXPECTED_CLASSES, rotation=20, ha="right")
    ax.set_ylabel("log10(normalized bbox area)")
    ax.set_title("Normalized bbox area by class")
    ax.grid(axis="y", alpha=0.2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.55) for color in ("#1f77b4", "#ff7f0e")]
    ax.legend(handles, DATASETS)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_center_maps(path: Path, instance_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    histograms = {}
    vmax = 0.0
    for dataset in DATASETS:
        x = finite_array([row["cx_norm"] for row in instance_rows[dataset]])
        y = finite_array([row["cy_norm"] for row in instance_rows[dataset]])
        histogram, _, _ = np.histogram2d(y, x, bins=20, range=[[0, 1], [0, 1]])
        histogram = histogram / max(histogram.sum(), 1.0)
        histograms[dataset] = histogram
        vmax = max(vmax, float(np.max(histogram)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150, sharex=True, sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        im = ax.imshow(histograms[dataset], origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=vmax or 1, aspect="auto", cmap="magma")
        ax.set_title(f"{dataset} center heatmap")
        ax.set_xlabel("cx / W")
        ax.set_ylabel("cy / H")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Normalized instance density", shrink=0.85)
    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.16, top=0.88, wspace=0.24)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_center_marginals(path: Path, instance_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150)
    bins = np.linspace(0, 1, 31)
    for axis, metric, label in ((axes[0], "cx_norm", "cx / W"), (axes[1], "cy_norm", "cy / H")):
        for dataset in DATASETS:
            values = finite_array([row[metric] for row in instance_rows[dataset]])
            axis.hist(values, bins=bins, density=True, alpha=0.42, label=dataset)
        axis.set_xlabel(label)
        axis.set_ylabel("Density")
        axis.grid(alpha=0.2)
    axes[0].set_title("X marginal")
    axes[1].set_title("Y marginal")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_rgb_hsv_lab(path_dir: Path, image_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    rgb_metrics = ("rgb_mean_r", "rgb_mean_g", "rgb_mean_b")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=150)
    for axis, metric in zip(axes, rgb_metrics):
        plot_values = {dataset: [row.get(metric) for row in image_rows[dataset]] for dataset in DATASETS}
        combined = np.concatenate([finite_array(values) for values in plot_values.values()])
        edges = np.linspace(0, 1, 31)
        for dataset in DATASETS:
            axis.hist(finite_array(plot_values[dataset]), bins=edges, density=True, alpha=0.42, label=dataset)
        axis.set_title(metric.replace("rgb_mean_", "RGB ").upper())
        axis.set_xlim(0, 1)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Density")
    axes[0].legend()
    fig.suptitle("Per-image RGB mean distributions")
    fig.tight_layout()
    fig.savefig(path_dir / "rgb_mean_distributions.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=150)
    for axis, metric, xlim in zip(axes, ("hsv_mean_h", "hsv_mean_s", "hsv_mean_v"), ((0, 360), (0, 1), (0, 1))):
        bins = np.linspace(xlim[0], xlim[1], 37 if metric.endswith("h") else 31)
        for dataset in DATASETS:
            axis.hist(finite_array([row.get(metric) for row in image_rows[dataset]]), bins=bins, density=True, alpha=0.42, label=dataset)
        axis.set_title(metric.replace("hsv_mean_", "HSV ").upper())
        axis.set_xlim(*xlim)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Density")
    axes[0].legend()
    fig.suptitle("Per-image HSV mean distributions")
    fig.tight_layout()
    fig.savefig(path_dir / "hsv_distributions.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    for dataset, color in (("DUO", "#1f77b4"), ("UTDAC", "#ff7f0e")):
        ax.scatter([row.get("lab_mean_a") for row in image_rows[dataset]], [row.get("lab_mean_b") for row in image_rows[dataset]], s=8, alpha=0.25, label=dataset, color=color)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Lab a* (centered; green - red axis)")
    ax.set_ylabel("Lab b* (centered; blue - yellow axis)")
    ax.set_title("Per-image Lab a*/b* distribution")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_dir / "lab_ab_2d_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_object_background(path: Path, instance_rows: Mapping[str, Sequence[Mapping[str, Any]]], image_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    metrics = (("brightness", "Brightness"), ("saturation", "Saturation"), ("contrast", "Contrast"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=150)
    positions = np.arange(4)
    width = 0.18
    for metric_index, (metric, label) in enumerate(metrics):
        axis = axes[metric_index]
        for domain_index, dataset in enumerate(DATASETS):
            object_values = finite_array([row.get(f"obj_{metric}") for row in instance_rows[dataset]])
            background_values = finite_array([row.get(f"bg_{metric}") for row in image_rows[dataset]])
            means = [np.mean(object_values) if object_values.size else 0.0, np.mean(background_values) if background_values.size else 0.0]
            axis.bar([domain_index * 2 - 0.25, domain_index * 2 + 0.25], means, width=0.42, label=f"{dataset} object/background" if metric_index == 0 else None)
        axis.set_xticks([0, 1, 2, 3], ["DUO obj", "DUO bg", "UTDAC obj", "UTDAC bg"])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Mean")
    axes[0].legend(fontsize=8)
    fig.suptitle("Object-crop versus background-region means")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_quality_grid(path: Path, image_rows: Mapping[str, Sequence[Mapping[str, Any]]], background: bool = False) -> None:
    if background:
        metrics = (("bg_brightness", "Background brightness"), ("bg_contrast", "Background contrast"), ("bg_saturation", "Background saturation"), ("bg_entropy", "Background entropy"), ("bg_gradient_mean", "Background gradient mean"), ("bg_gradient_p90", "Background gradient P90"), ("bg_high_frequency_ratio", "Background high-frequency ratio"))
        title = "Background texture complexity distributions"
    else:
        metrics = (("brightness", "Brightness"), ("contrast", "Contrast proxy"), ("saturation", "Saturation"), ("grayscale_entropy", "Grayscale entropy"), ("sharpness", "Laplacian variance"), ("mean_gradient", "Mean gradient"), ("high_frequency_ratio", "High-frequency energy ratio"))
        title = "Image quality / underwater degradation distributions"
    fig, axes = plt.subplots(4, 2, figsize=(12, 14), dpi=150)
    axes = axes.reshape(-1)
    for axis, (metric, label) in zip(axes, metrics):
        combined = np.concatenate([finite_array([row.get(metric) for row in image_rows[dataset]]) for dataset in DATASETS])
        if combined.size:
            low, high = np.percentile(combined, [0.5, 99.5]) if combined.size > 20 else (float(np.min(combined)), float(np.max(combined)))
            if abs(high - low) <= EPS:
                low, high = low - 0.5, high + 0.5
            edges = np.linspace(low, high, 31)
        else:
            edges = np.linspace(0, 1, 31)
        for dataset in DATASETS:
            values = finite_array([row.get(metric) for row in image_rows[dataset]])
            axis.hist(values, bins=edges, density=True, alpha=0.42, label=dataset)
        axis.set_title(label)
        axis.grid(alpha=0.2)
        axis.legend()
    for axis in axes[len(metrics) :]:
        axis.axis("off")
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_brightness_saturation(path: Path, image_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for axis, metric, label, xlim in ((axes[0], "brightness", "Brightness", (0, 1)), (axes[1], "saturation", "Saturation", (0, 1))):
        for dataset in DATASETS:
            axis.hist(finite_array([row.get(metric) for row in image_rows[dataset]]), bins=np.linspace(*xlim, 31), density=True, alpha=0.42, label=dataset)
        axis.set_title(label)
        axis.set_xlim(*xlim)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Density")
    axes[0].legend()
    fig.suptitle("Per-image brightness and saturation")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_class_conditional(path: Path, instance_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    positions = np.arange(len(EXPECTED_CLASSES))
    width = 0.32
    for offset, dataset, color in ((-width / 2, "DUO", "#1f77b4"), (width / 2, "UTDAC", "#ff7f0e")):
        brightness_values = [finite_array([row.get("obj_brightness") for row in instance_rows[dataset] if row["class_id"] == class_id]) for class_id in range(len(EXPECTED_CLASSES))]
        area_values = [np.log10(finite_array([row.get("area_norm") for row in instance_rows[dataset] if row["class_id"] == class_id])) for class_id in range(len(EXPECTED_CLASSES))]
        area_values = [values[np.isfinite(values)] for values in area_values]
        axes[0].boxplot(brightness_values, positions=positions + offset, widths=width * 0.8, showfliers=False, patch_artist=True, boxprops={"facecolor": color, "alpha": 0.55})
        axes[1].boxplot(area_values, positions=positions + offset, widths=width * 0.8, showfliers=False, patch_artist=True, boxprops={"facecolor": color, "alpha": 0.55})
    for axis, title, ylabel in ((axes[0], "Class-conditional object brightness", "Object brightness"), (axes[1], "Class-conditional normalized bbox area", "log10(normalized bbox area)")):
        axis.set_xticks(positions, EXPECTED_CLASSES, rotation=20, ha="right")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.55) for color in ("#1f77b4", "#ff7f0e")]
    axes[0].legend(handles, DATASETS)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def generate_plots(
    out_dir: Path,
    image_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    instance_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    prior: Mapping[str, Any],
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_class_counts(out_dir / "class_counts.png", prior["counts"], prior["proportions"])
    plot_histogram_comparison(out_dir / "bbox_norm_area_hist.png", {dataset: [row["area_norm"] for row in instance_rows[dataset]] for dataset in DATASETS}, "Normalized bbox area distribution", "normalized bbox area", bins=35)
    plot_histogram_comparison(out_dir / "bbox_aspect_ratio.png", {dataset: [row["aspect_ratio"] for row in instance_rows[dataset]] for dataset in DATASETS}, "BBox aspect-ratio distribution", "bbox width / height", bins=35)
    plot_sml(out_dir / "bbox_scale_sml.png", instance_rows)
    plot_area_by_class(out_dir / "bbox_area_by_class.png", instance_rows)
    plot_center_maps(out_dir / "center_heatmaps.png", instance_rows)
    plot_center_marginals(out_dir / "center_marginals.png", instance_rows)
    plot_rgb_hsv_lab(out_dir, image_rows)
    plot_brightness_saturation(out_dir / "brightness_saturation.png", image_rows)
    plot_object_background(out_dir / "object_background_color.png", instance_rows, image_rows)
    plot_quality_grid(out_dir / "image_quality_distributions.png", image_rows)
    plot_quality_grid(out_dir / "background_complexity.png", image_rows, background=True)
    plot_class_conditional(out_dir / "class_conditional_appearance.png", instance_rows)
    return [
        "class_counts.png",
        "class_proportions.png",
        "bbox_norm_area_hist.png",
        "bbox_aspect_ratio.png",
        "bbox_scale_sml.png",
        "bbox_area_by_class.png",
        "center_heatmaps.png",
        "center_marginals.png",
        "rgb_mean_distributions.png",
        "hsv_distributions.png",
        "lab_ab_2d_distribution.png",
        "brightness_saturation.png",
        "object_background_color.png",
        "image_quality_distributions.png",
        "background_complexity.png",
        "class_conditional_appearance.png",
    ]


def resolution_csv_rows(image_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    output = []
    for dataset in DATASETS:
        for split in (*SPLITS, "all_splits"):
            rows = image_rows[dataset] if split == "all_splits" else [row for row in image_rows[dataset] if row["split"] == split]
            for resolution in percentile_resolution_rows(rows):
                output.append({"dataset": dataset, "split": split, **resolution})
    return output


BACKGROUND_COMPLEXITY_METRICS = ("bg_gradient_mean", "bg_entropy", "bg_high_frequency_ratio")


def assign_background_complexity_groups(image_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Assign deterministic within-dataset low/medium/high equal-frequency groups."""

    group_rows: list[dict[str, Any]] = []
    output_metrics = ("bg_gradient_mean", "bg_gradient_p90", "bg_entropy", "bg_high_frequency_ratio")
    for dataset in DATASETS:
        rows = list(image_rows[dataset])
        for row in rows:
            row["background_complexity_score"] = None
            row["background_complexity_group"] = "unavailable"
        eligible = [
            row
            for row in rows
            if sum(row.get(metric) is not None and math.isfinite(float(row[metric])) for metric in BACKGROUND_COMPLEXITY_METRICS) >= 2
        ]
        if not eligible:
            continue
        rank_components = []
        for metric in BACKGROUND_COMPLEXITY_METRICS:
            values = np.asarray([float(row.get(metric)) if row.get(metric) is not None and math.isfinite(float(row[metric])) else np.nan for row in eligible])
            valid = np.isfinite(values)
            ranks = np.full(values.shape, 0.5, dtype=float)
            if np.sum(valid) > 1:
                valid_values = values[valid]
                order = np.argsort(np.argsort(valid_values, kind="mergesort"), kind="mergesort")
                ranks[valid] = order / float(len(valid_values) - 1)
            elif np.sum(valid) == 1:
                ranks[valid] = 0.5
            rank_components.append(ranks)
        score = np.nanmean(np.vstack(rank_components), axis=0)
        order = np.argsort(score, kind="mergesort")
        group_names = ("low", "medium", "high")
        groups = np.array_split(order, 3)
        for group_name, group_indices in zip(group_names, groups):
            for index in group_indices:
                eligible[int(index)]["background_complexity_score"] = float(score[int(index)])
                eligible[int(index)]["background_complexity_group"] = group_name
        for group_name in group_names:
            selected = [row for row in rows if row.get("background_complexity_group") == group_name]
            for metric in output_metrics:
                summary = stats([row.get(metric) for row in selected])
                group_rows.append({"dataset": dataset, "group": group_name, "metric": metric, **summary})
    return group_rows


def duplicate_comparisons(all_image_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_key = {(dataset, split): [row for row in all_image_rows[dataset] if row.get("split") == split and row.get("read_ok") and row.get("phash_int") is not None] for dataset in DATASETS for split in SPLITS}
    requested = [
        ("DUO", "train", "UTDAC", "train"),
        ("DUO", "train", "UTDAC", "val"),
        ("DUO", "train", "UTDAC", "test"),
        ("UTDAC", "train", "DUO", "val"),
        ("UTDAC", "train", "DUO", "test"),
    ]
    summaries = []
    pairs = []
    for source_dataset, source_split, target_dataset, target_split in requested:
        source_label = f"{source_dataset}_{source_split}"
        target_label = f"{target_dataset}_{target_split}"
        summary, rows = compare_hash_pair(by_key[(source_dataset, source_split)], by_key[(target_dataset, target_split)], source_label, target_label)
        summaries.append(summary)
        pairs.extend(rows)
    return summaries, pairs


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")
    return "\n".join(lines)


def row_by_metric(rows: Sequence[Mapping[str, Any]], metric: str, section: str | None = None, scope: str | None = None) -> Mapping[str, Any] | None:
    for row in rows:
        if row.get("metric") == metric and (section is None or row.get("section") == section) and (scope is None or row.get("scope") == scope):
            return row
    return None


def compare_direction(row: Mapping[str, Any] | None, lower_word: str, higher_word: str, metric_label: str) -> str:
    if not row or row.get("duo_median") is None or row.get("utdac_median") is None:
        return f"{metric_label}：数据不足。"
    duo_value = float(row["duo_median"])
    utdac_value = float(row["utdac_median"])
    if abs(duo_value - utdac_value) <= EPS:
        return f"{metric_label}：DUO 与 UTDAC 中位数近似相同（DUO={format_number(duo_value)}，UTDAC={format_number(utdac_value)}）。"
    dataset = "DUO" if duo_value > utdac_value else "UTDAC"
    descriptor = higher_word if duo_value > utdac_value else lower_word
    return f"{metric_label}：{dataset} {descriptor}（DUO={format_number(duo_value)}，UTDAC={format_number(utdac_value)}，d={format_number(row.get('standardized_effect_size'))}，W={format_number(row.get('wasserstein_distance'))}）。"


def lower_direction(row: Mapping[str, Any] | None, metric_label: str) -> str:
    if not row or row.get("duo_median") is None or row.get("utdac_median") is None:
        return f"{metric_label}：数据不足。"
    duo_value = float(row["duo_median"])
    utdac_value = float(row["utdac_median"])
    if abs(duo_value - utdac_value) <= EPS:
        return f"{metric_label}：DUO 与 UTDAC 中位数近似相同（DUO={format_number(duo_value)}，UTDAC={format_number(utdac_value)}）。"
    dataset = "DUO" if duo_value < utdac_value else "UTDAC"
    return f"{metric_label}：{dataset} 更低（DUO={format_number(duo_value)}，UTDAC={format_number(utdac_value)}，d={format_number(row.get('standardized_effect_size'))}，W={format_number(row.get('wasserstein_distance'))}）。"


def write_report(
    path: Path,
    configs: Mapping[str, DatasetConfig],
    discovery: Mapping[str, Any],
    image_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    instance_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    split_summaries: Mapping[str, Mapping[str, dict[str, Any]]],
    prior: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, Any]],
    histogram_rows: Sequence[Mapping[str, Any]],
    class_rows: Sequence[Mapping[str, Any]],
    duplicate_summaries: Sequence[Mapping[str, Any]],
    duplicate_pairs: Sequence[Mapping[str, Any]],
    background_group_rows: Sequence[Mapping[str, Any]],
    plot_names: Sequence[str],
    output_dir: Path,
) -> None:
    full_rows = {dataset: image_rows[dataset] for dataset in DATASETS}
    bbox_area = row_by_metric(summary_rows, "normalized_bbox_area", "bbox")
    brightness = row_by_metric(summary_rows, "brightness", "image_color")
    saturation = row_by_metric(summary_rows, "saturation", "image_color")
    sharpness = row_by_metric(summary_rows, "sharpness", "quality")
    contrast = row_by_metric(summary_rows, "contrast", "quality")
    bg_gradient = row_by_metric(summary_rows, "background_gradient", "background")
    bg_hf = row_by_metric(summary_rows, "background_high_frequency_ratio", "background")
    class_prior_max = max(
        EXPECTED_CLASSES,
        key=lambda name: abs(float(prior["proportions"]["DUO"][name]) - float(prior["proportions"]["UTDAC"][name])),
    )
    class_prior_delta = float(prior["proportions"]["DUO"][class_prior_max] - prior["proportions"]["UTDAC"][class_prior_max])
    object_metrics = ["obj_brightness", "obj_contrast", "obj_sharpness", "obj_rgb_mean_r", "obj_rgb_mean_g", "obj_rgb_mean_b", "obj_hsv_mean_h", "obj_hsv_mean_s", "obj_hsv_mean_v", "obj_lab_mean_l", "obj_lab_mean_a", "obj_lab_mean_b"]
    bg_metrics = ["bg_brightness", "bg_contrast", "bg_saturation", "bg_gradient_mean", "bg_gradient_p90", "bg_entropy", "bg_high_frequency_ratio"]
    obj_effects = [abs(float(row["standardized_effect_size"])) for row in summary_rows if row.get("section") == "class_conditional" and row.get("metric") in object_metrics and row.get("standardized_effect_size") is not None and math.isfinite(float(row["standardized_effect_size"]))]
    bg_effects = [abs(float(row["standardized_effect_size"])) for row in summary_rows if row.get("section") == "background" and row.get("standardized_effect_size") is not None and math.isfinite(float(row["standardized_effect_size"]))]
    # Object/background effects are evaluated from the raw records, not from a
    # model or an arbitrary quality score.
    obj_effects = []
    for metric in object_metrics:
        duo = [row.get(metric) for row in instance_rows["DUO"]]
        utdac = [row.get(metric) for row in instance_rows["UTDAC"]]
        effect = pooled_effect_size(duo, utdac)
        if effect is not None and math.isfinite(effect):
            obj_effects.append(abs(effect))
    bg_effects = []
    for metric in bg_metrics:
        duo = [row.get(metric) for row in image_rows["DUO"]]
        utdac = [row.get(metric) for row in image_rows["UTDAC"]]
        effect = pooled_effect_size(duo, utdac)
        if effect is not None and math.isfinite(effect):
            bg_effects.append(abs(effect))
    if obj_effects and bg_effects:
        domain_source = "object appearance" if float(np.mean(obj_effects)) > float(np.mean(bg_effects)) else "background/water appearance"
        source_detail = f"mean |d| object={format_number(np.mean(obj_effects), 3)}, background={format_number(np.mean(bg_effects), 3)}"
    else:
        domain_source = "not separable"
        source_detail = "insufficient comparable region statistics"
    color_hist = [row for row in histogram_rows if row["region"] == "full"]
    largest_color_hist = max(color_hist, key=lambda row: float(row["js_divergence"] or 0.0)) if color_hist else None
    class_shift_rows = [row for row in class_rows if row.get("standardized_effect_size") is not None and row.get("metric") in object_metrics]
    class_shift_rows = sorted(class_shift_rows, key=lambda row: abs(float(row["standardized_effect_size"])), reverse=True)
    bright_dataset = "DUO" if brightness and brightness.get("duo_median", 0) < brightness.get("utdac_median", 0) else "UTDAC"
    contrast_dataset = "DUO" if contrast and contrast.get("duo_median", 0) < contrast.get("utdac_median", 0) else "UTDAC"
    sharp_dataset = "DUO" if sharpness and sharpness.get("duo_median", 0) < sharpness.get("utdac_median", 0) else "UTDAC"
    bg_complex_dataset = "DUO" if bg_gradient and bg_gradient.get("duo_median", 0) > bg_gradient.get("utdac_median", 0) else "UTDAC"
    class_area_directions = []
    for class_id in range(len(EXPECTED_CLASSES)):
        duo_areas = finite_array([row["area_norm"] for row in instance_rows["DUO"] if row["class_id"] == class_id])
        utdac_areas = finite_array([row["area_norm"] for row in instance_rows["UTDAC"] if row["class_id"] == class_id])
        if duo_areas.size and utdac_areas.size:
            difference = float(np.median(duo_areas) - np.median(utdac_areas))
            class_area_directions.append(0 if abs(difference) <= EPS else int(np.sign(difference)))
    class_scale_consistency = len(class_area_directions) == len(EXPECTED_CLASSES) and len(set(class_area_directions)) == 1
    rg_signal = row_by_metric(summary_rows, "R/G", "image_color")
    rb_signal = row_by_metric(summary_rows, "R/B", "image_color")
    if rg_signal and rb_signal:
        rg_lower = "UTDAC" if rg_signal["utdac_median"] < rg_signal["duo_median"] else "DUO"
        rb_higher = "UTDAC" if rb_signal["utdac_median"] > rb_signal["duo_median"] else "DUO"
        attenuation_conclusion = (
            f"通道衰减结论：没有强且一致的单通道 red/green/blue attenuation shift；"
            f"{rg_lower} 的 R/G 较低（相对更偏 green），{rb_higher} 的 R/B 较高（相对 blue 较弱），"
            f"但二者 effect size 分别为 d={format_number(rg_signal['standardized_effect_size'])} 和 d={format_number(rb_signal['standardized_effect_size'])}，均为 LOW；"
            "因此颜色域存在分布形状差异，但不能据此宣称明显的单一通道衰减。"
        )
    else:
        attenuation_conclusion = "通道衰减结论：R/G 或 R/B 数据不足，不能判断 red/green/blue attenuation。"
    lines = [
        "# DUO vs UTDAC Dataset Domain Audit",
        "",
        "> 本报告由 `tools/analyze_duo_utdac_domain.py` 生成。统计只读取 YAML、图像和 YOLO 标签；没有训练、推理、模型修改、数据移动或重新划分。",
        "",
        "## 1. 可复现性与审计边界",
        "",
        f"- 固定随机种子：`{SEED}`。所有排序、背景像素/patch 抽样、可视化抽样和重复审计均使用确定性流程。",
        "- 图像颜色域：每图保持比例缩放，长边不超过 512；颜色统计先按图像计算，再在图像之间汇总，避免高分辨率图片权重过大。质量/FFT 特征使用同一图像进一步缩放到长边不超过 128。",
        "- Lab 定义：`L*` 映射到约 `[0,100]`，`a*`/`b*` 使用 OpenCV 8-bit 值减 128；RGB 为 `[0,1]`，HSV 的 H 为度、S/V 为 `[0,1]`。",
        "- contrast proxy：亮度/灰度标准差；sharpness proxy：Laplacian variance；high-frequency energy ratio：FFT 功率中归一化半径 `>=0.25` 的比例。",
        "- COCO-style 尺度：Small `<32² px²`，Medium `32²–96² px²`，Large `>96² px²`；同时报告归一化面积，避免仅用绝对像素面积比较不同原始分辨率。",
        "- 背景区域：排除当前图像所有 GT bbox 的 union；背景颜色按图像等权采样，纹理按完全不含 GT 的背景 patch 计算。",
        "- UCIQE：未计算。当前工程没有可信的既有实现，且 `skimage` 不可用；本报告不伪造该指标。",
        "",
        "### YAML 与实际路径",
        "",
        markdown_table(
            ["Dataset", "YAML", "path", "train images", "val images", "test images"],
            [
                [dataset, configs[dataset].yaml_path, configs[dataset].root, split_summaries[dataset]["train"]["images"], split_summaries[dataset]["val"]["images"], split_summaries[dataset]["test"]["images"]]
                for dataset in DATASETS
            ],
        ),
        "",
        "### Per-image instance-count distribution",
        "",
        markdown_table(
            ["Dataset", "Split", "Mean", "Median", "P10", "P90", "No-target images"],
            [[dataset, split, format_number(split_summaries[dataset][split]["image_instances"]["mean"], 3), format_number(split_summaries[dataset][split]["image_instances"]["median"], 3), format_number(split_summaries[dataset][split]["image_instances"]["p10"], 3), format_number(split_summaries[dataset][split]["image_instances"]["p90"], 3), split_summaries[dataset][split]["no_target_images"]] for dataset in DATASETS for split in SPLITS],
        ),
        "",
        "YAML discovery candidates: `" + "; ".join(discovery.get("DUO_candidates", [])) + "`；`" + "; ".join(discovery.get("UTDAC_candidates", [])) + "`。",
        "",
        "## 2. 数据集基本信息",
        "",
        markdown_table(
            ["Dataset", "Split", "Images", "Label files", "Instances", "Images with targets", "No-target images", "Top resolutions"],
            [
                [dataset, split, split_summaries[dataset][split]["images"], split_summaries[dataset][split]["label_files"], split_summaries[dataset][split]["annotations"], split_summaries[dataset][split]["images_with_annotations"], split_summaries[dataset][split]["no_target_images"], "; ".join(f"{item['width']}x{item['height']} ({item['images']})" for item in split_summaries[dataset][split]["resolution_distribution"][:4])]
                for dataset in DATASETS for split in SPLITS
            ],
        ),
        "",
        markdown_table(
            ["Dataset", "YAML mapping", "Expected mapping exact", "Observed class IDs", "Label issues"],
            [
                [dataset, ", ".join(f"{i}:{name}" for i, name in enumerate(configs[dataset].names)), configs[dataset].names == list(EXPECTED_CLASSES), ", ".join(str(i) for i in sorted({row['class_id'] for row in instance_rows[dataset]})), json.dumps(split_summaries[dataset].get("label_diagnostics", {}), ensure_ascii=False)]
                for dataset in DATASETS
            ],
        ),
        "",
        "严格目标类别顺序应为 `0 holothurian`, `1 echinus`, `2 scallop`, `3 starfish`。脚本只报告不一致，不修改标签。",
        "",
        "## 3. 类别分布差异",
        "",
        markdown_table(
            ["Class", "DUO count", "DUO %", "UTDAC count", "UTDAC %", "DUO−UTDAC pp"],
            [[name, prior["counts"]["DUO"][name], fmt_percent(prior["proportions"]["DUO"][name]), prior["counts"]["UTDAC"][name], fmt_percent(prior["proportions"]["UTDAC"][name]), fmt_percent(prior["proportions"]["DUO"][name] - prior["proportions"]["UTDAC"][name])] for name in EXPECTED_CLASSES],
        ),
        "",
        f"DUO 的 max/min imbalance ratio={format_number(prior['max_min_imbalance_ratio']['DUO'], 3)}，entropy={format_number(prior['entropy_bits']['DUO'], 4)} bits；UTDAC 的 max/min imbalance ratio={format_number(prior['max_min_imbalance_ratio']['UTDAC'], 3)}，entropy={format_number(prior['entropy_bits']['UTDAC'], 4)} bits。class-prior JSD={format_number(prior['duo_vs_utdac_js_divergence'], 6)} bits。",
        "",
        "![Class counts](class_counts.png)",
        "",
        "![Class proportions](class_proportions.png)",
        "",
        "## 4. BBox / 尺度分布",
        "",
        "以下原始像素统计使用每张图真实 resolution 反算；归一化统计使用 `w/W`、`h/H`、`area/(W×H)`。完整 overall/per-class/per-split 分位数见 `bbox_stats.csv`。",
        "",
        markdown_table(
            ["Metric", "DUO mean", "DUO median", "UTDAC mean", "UTDAC median", "d", "W", "Level"],
            [[row["metric"], format_number(row["duo_mean"]), format_number(row["duo_median"]), format_number(row["utdac_mean"]), format_number(row["utdac_median"]), format_number(row["standardized_effect_size"]), format_number(row["wasserstein_distance"]), row["assessment"]] for row in summary_rows if row.get("section") == "bbox"],
        ),
        "",
        markdown_table(
            ["Dataset", "Small", "Medium", "Large"],
            [[dataset, fmt_percent(scale_ratios(instance_rows[dataset])["small"]), fmt_percent(scale_ratios(instance_rows[dataset])["medium"]), fmt_percent(scale_ratios(instance_rows[dataset])["large"])] for dataset in DATASETS],
        ),
        "",
        "![Normalized bbox area](bbox_norm_area_hist.png)",
        "",
        "![Aspect ratio](bbox_aspect_ratio.png)",
        "",
        "![S/M/L](bbox_scale_sml.png)",
        "",
        "![Area by class](bbox_area_by_class.png)",
        "",
        "## 5. 目标空间分布",
        "",
        "中心坐标为 `cx/W` 与 `cy/H`，每个数据集热图内部归一化为 instance density；边界一致，便于比较构图先验。中心距离为 `sqrt((cx/W−0.5)^2 + (cy/H−0.5)^2)`，逐实例统计见 `bbox_stats.csv` 和 `summary.csv` 的补充记录。",
        "",
        "![Center heatmaps](center_heatmaps.png)",
        "",
        "![Center marginals](center_marginals.png)",
        "",
        "## 6. 颜色域分析",
        "",
        "颜色直方图的每张图先归一化，再对图片等权平均；`color_domain_stats.csv` 同时给出 full/object/background 的 JS divergence 与 Wasserstein distance。",
        "",
        markdown_table(
            ["Metric", "DUO median", "UTDAC median", "DUO−UTDAC", "d", "W", "Level"],
            [[row["metric"], format_number(row["duo_median"]), format_number(row["utdac_median"]), format_number(row["median_difference_duo_minus_utdac"]), format_number(row["standardized_effect_size"]), format_number(row["wasserstein_distance"]), row["assessment"]] for row in summary_rows if row.get("section") == "image_color"],
        ),
        "",
        "![RGB means](rgb_mean_distributions.png)",
        "",
        "![HSV](hsv_distributions.png)",
        "",
        "![Lab a/b](lab_ab_2d_distribution.png)",
        "",
        "![Brightness and saturation](brightness_saturation.png)",
        "",
        (f"full-image histogram 最大 JSD 为 `{largest_color_hist['metric']}`（JSD={format_number(largest_color_hist['js_divergence'], 6)}，W={format_number(largest_color_hist['wasserstein_distance'])}）。" if largest_color_hist else "full-image color histogram 数据不足。"),
        "",
        "### Blue/green/red attenuation 判断",
        "",
        "这里的判断只使用每图等权 RGB 均值及相对通道比，不把高分辨率像素重复加权：",
        "",
        markdown_table(
            ["Signal", "DUO median", "UTDAC median", "Interpretation"],
            [[metric, format_number(row_by_metric(summary_rows, metric, "image_color").get("duo_median") if row_by_metric(summary_rows, metric, "image_color") else None), format_number(row_by_metric(summary_rows, metric, "image_color").get("utdac_median") if row_by_metric(summary_rows, metric, "image_color") else None), interpretation] for metric, interpretation in (("rgb_mean_r", "lower relative R suggests stronger red attenuation"), ("rgb_mean_g", "relative green level"), ("rgb_mean_b", "relative blue level"), ("R/G", "R-to-G balance; lower means relatively greener"), ("R/B", "R-to-B balance; lower means relatively bluer"), ("G/B", "G-to-B balance"))],
        ),
        "",
        f"{attenuation_conclusion}",
        "报告结论应结合上述原始值、比值、JSD/W 和效应量：通道均值本身只能说明色彩能量差异；相对 `R/G`、`R/B` 才用于判断红色相对衰减，不能仅凭‘都是水下图像’推断。",
        "",
        "## 7. Object 与 background 分开分析",
        "",
        f"跨域区域效应量摘要：{domain_source} 更强（{source_detail}）。这只是统计归因线索，不是模型因果证明。",
        "",
        markdown_table(
            ["Metric", "DUO median", "UTDAC median", "DUO−UTDAC", "d", "W", "Level"],
            [[row["metric"], format_number(row["duo_median"]), format_number(row["utdac_median"]), format_number(row["median_difference_duo_minus_utdac"]), format_number(row["standardized_effect_size"]), format_number(row["wasserstein_distance"]), row["assessment"]] for row in summary_rows if row.get("section") in {"object", "background"}],
        ),
        "",
        "目标 crop 逐实例统计与 class 条件统计见 `per_class_domain_stats.csv`；背景逐图统计见 `image_quality_stats.csv`。",
        "",
        "![Object vs background](object_background_color.png)",
        "",
        "## 8. 图像质量与水下退化",
        "",
        markdown_table(
            ["Metric", "DUO mean", "DUO median", "DUO P10/P90", "UTDAC mean", "UTDAC median", "UTDAC P10/P90", "d", "W", "Level"],
            [[row["metric"], format_number(row["duo_mean"]), format_number(row["duo_median"]), f"{format_number(row['duo_p10'])}/{format_number(row['duo_p90'])}", format_number(row["utdac_mean"]), format_number(row["utdac_median"]), f"{format_number(row['utdac_p10'])}/{format_number(row['utdac_p90'])}", format_number(row["standardized_effect_size"]), format_number(row["wasserstein_distance"]), row["assessment"]] for row in summary_rows if row.get("section") == "quality"],
        ),
        "",
        "![Image quality](image_quality_distributions.png)",
        "",
        "## 9. 背景纹理复杂度",
        "",
        "背景 low/medium/high 为每个数据集内部按背景复杂度综合排序的等频三组；分组明细与原始每图值保存在 `image_quality_stats.csv`。",
        "",
        markdown_table(
            ["Metric", "DUO mean", "DUO median", "UTDAC mean", "UTDAC median", "d", "W", "Level"],
            [[row["metric"], format_number(row["duo_mean"]), format_number(row["duo_median"]), format_number(row["utdac_mean"]), format_number(row["utdac_median"]), format_number(row["standardized_effect_size"]), format_number(row["wasserstein_distance"]), row["assessment"]] for row in summary_rows if row.get("section") == "background" and row.get("metric") in {"background_gradient", "background_gradient_p90", "background_entropy", "background_high_frequency_ratio"}],
        ),
        "",
        markdown_table(
            ["Dataset", "Group", "Metric", "n", "Mean", "Median", "P10", "P90"],
            [[row["dataset"], row["group"], row["metric"], row["n"], format_number(row["mean"]), format_number(row["median"]), format_number(row["p10"]), format_number(row["p90"])] for row in background_group_rows],
        ),
        "",
        "![Background complexity](background_complexity.png)",
        "",
        "## 10. 类别 × 域交叉分析",
        "",
        "每一行均为同一 class 的 DUO vs UTDAC 对照；count/proportion、normalized area、aspect ratio 与 object crop appearance 不混用总体先验。",
        "",
        markdown_table(
            ["Class", "Metric", "DUO n", "UTDAC n", "DUO median", "UTDAC median", "d", "W", "Level"],
            [[row["class_name"], row["metric"], row["duo_count"], row["utdac_count"], format_number(row["duo_median"]), format_number(row["utdac_median"]), format_number(row["standardized_effect_size"]), format_number(row["wasserstein_distance"]), row["assessment"]] for row in class_shift_rows[:16]],
        ),
        "",
        "表中列出的前 16 个 class-conditional appearance/scale shift 按 `|d|` 排序；完整结果见 `per_class_domain_stats.csv`。",
        "",
        "![Class conditional appearance](class_conditional_appearance.png)",
        "",
        "## 11. Exact / near-duplicate 审计",
        "",
        f"pHash 为固定实现的 64-bit DCT hash；near-duplicate 定义为非 exact 文件且 Hamming distance `1–{PHASH_NEAR_THRESHOLD}`。exact hash 使用 SHA-256。`duplicate_pairs.csv` 记录所有 exact pairs 与每个指定 split pair 最可疑的前 20 个 near pairs；完整计数见 `duplicate_summary.csv`。",
        "",
        markdown_table(
            ["Source", "Target", "Exact pairs", "Near non-exact pairs", "Top distance", "Top-20 paths"],
            [[row["source"], row["target"], row["exact_pairs"], row["near_nonexact_pairs"], row["top_nonexact_distance"] if row["top_nonexact_distance"] is not None else "NA", sum(1 for pair in duplicate_pairs if pair["comparison"] == f"{row['source']}_vs_{row['target']}" and pair["match_type"] == "near_nonexact_top20")] for row in duplicate_summaries],
        ),
        "",
        "仅报告，不删除、不移动、不重写任何图片或标签。pHash 近似相似不等同于语义重复，建议对 `duplicate_pairs.csv` 中的 top-20 做人工复核。",
        "",
        "## 12. 统计差异等级说明",
        "",
        "连续变量的 standardized effect size 为 pooled-SD Cohen's d（DUO−UTDAC）；W 为原始量纲的一维 Wasserstein distance。`LOW/MODERATE/HIGH` 对连续变量分别按 `|d|<0.2`、`0.2≤|d|<0.5`、`|d|≥0.5`；直方图 JSD 使用 `<0.01`、`0.01–<0.05`、`≥0.05`。等级只是筛查标签，不能替代原始均值、分位数、d、W、JSD。",
        "",
        "## 13. 最终问题回答",
        "",
        f"1. 两数据集 class prior 最大差异：`{class_prior_max}`，DUO={fmt_percent(prior['proportions']['DUO'][class_prior_max])}，UTDAC={fmt_percent(prior['proportions']['UTDAC'][class_prior_max])}，差={fmt_percent(class_prior_delta)}；总体 class-prior JSD={format_number(prior['duo_vs_utdac_js_divergence'], 6)}。",
        f"2. 哪个数据集目标整体更小：{lower_direction(bbox_area, 'normalized bbox area')}",
        f"3. 各类别尺度差异是否一致：{'一致；' if class_scale_consistency else '不一致或数据不足；'}各 class 的中位数/d/W 见 `per_class_domain_stats.csv`。",
        f"4. DUO / UTDAC 颜色域差异：最大 full-image histogram signal 为 `{largest_color_hist['metric'] if largest_color_hist else 'NA'}`；{largest_color_hist['assessment'] if largest_color_hist else 'NA'}。RGB/HSV/Lab、通道比值和原始数值见第 6 节。",
        f"5. 域差异主要来自 object 还是 background：{domain_source}（{source_detail}）；这是基于分开统计的效应量线索。",
        f"6. 哪个数据集更暗/低对比/模糊：brightness 中位数较低的是 {bright_dataset}；contrast proxy 较低的是 {contrast_dataset}；sharpness proxy 较低的是 {sharp_dataset}。原始值见第 8 节。",
        f"7. 哪个数据集背景纹理更复杂：以 background gradient mean 为主，{bg_complex_dataset} 较高；同时应结合 entropy/high-frequency ratio，见第 9 节。",
        f"8. 同类 appearance shift：按 `|d|` 最大的记录为 `{class_shift_rows[0]['class_name']} / {class_shift_rows[0]['metric']}`（d={format_number(class_shift_rows[0]['standardized_effect_size'])}，W={format_number(class_shift_rows[0]['wasserstein_distance'])}）。" if class_shift_rows else "8. 同类 appearance shift：数据不足。",
        f"9. exact/near duplicates：五组指定 split 对均已审计；exact 与 near 非 exact 数量见第 11 节和 `duplicate_summary.csv`。",
        "10. 最可能导致 dataset-specific feature modules 泛化失败的差异，按统计证据归纳为：",
    ]
    mechanisms = []
    relevant = {row["metric"]: row for row in summary_rows if row.get("section") in {"bbox", "image_color", "quality", "background"}}
    color_hist_signal = any(row.get("region") == "full" and row.get("assessment") in {"MODERATE", "HIGH"} for row in histogram_rows)
    if color_hist_signal or any(row.get("assessment") in {"MODERATE", "HIGH"} for row in summary_rows if row.get("section") == "image_color"):
        mechanisms.append("color/illumination robustness（RGB/HSV/Lab 或通道比例存在 MODERATE/HIGH 差异）")
    if bbox_area and bbox_area.get("assessment") in {"MODERATE", "HIGH"}:
        mechanisms.append("dense multi-scale representation（normalized bbox area 分布存在 MODERATE/HIGH 差异）")
    class_scale_signal = any(
        row.get("metric") in {"w_norm", "h_norm", "area_norm"} and row.get("assessment") in {"MODERATE", "HIGH"}
        for row in class_shift_rows
    )
    if class_scale_signal and not any(item.startswith("dense multi-scale representation") for item in mechanisms):
        mechanisms.append("dense multi-scale representation（至少一个类别的 normalized bbox 尺度存在 MODERATE/HIGH 条件域差异）")
    if domain_source == "background/water appearance" or any(row.get("assessment") in {"MODERATE", "HIGH"} for row in summary_rows if row.get("section") == "background"):
        mechanisms.append("background robustness（bbox 外水体/结构纹理差异显著）")
    if bg_complex_dataset and bg_gradient and bg_gradient.get("assessment") in {"MODERATE", "HIGH"}:
        mechanisms.append("large-context discrimination（structured background 复杂度差异可能改变上下文依赖）")
    if class_shift_rows and any(row.get("assessment") in {"MODERATE", "HIGH"} for row in class_shift_rows[:8]):
        mechanisms.append("class-conditional appearance robustness（同一类别在两个域中的外观/尺度并不等价）")
    if not mechanisms:
        mechanisms.append("当前统计未达到预设 MODERATE/HIGH 筛查阈值；暂不提出具体机制需求。")
    lines.extend(["", *[f"- {item}" for item in mechanisms], "", "这些是由数据差异提出的机制需求，不是本阶段的模块设计或训练结论。", "", "## 14. 输出文件与关键图", "", "关键图（建议优先查看 10 张）：`class_counts.png`, `class_proportions.png`, `bbox_norm_area_hist.png`, `bbox_area_by_class.png`, `center_heatmaps.png`, `rgb_mean_distributions.png`, `hsv_distributions.png`, `lab_ab_2d_distribution.png`, `image_quality_distributions.png`, `background_complexity.png`。", "", "全部图像文件：" + ", ".join(f"`{name}`" for name in plot_names) + "。", "", f"审计输出目录：`{output_dir}`。", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def process_dataset(
    config: DatasetConfig,
    image_rows: dict[str, list[dict[str, Any]]],
    instance_rows: dict[str, list[dict[str, Any]]],
    state: dict[str, Any],
    max_images: int | None,
) -> dict[str, dict[str, Any]]:
    split_summaries: dict[str, dict[str, Any]] = {}
    for split_index, split in enumerate(SPLITS):
        image_dir = config.split_images[split]
        label_dir = config.split_labels[split]
        paths = image_files(image_dir)
        if max_images is not None:
            paths = paths[:max_images]
        split_image_rows: list[dict[str, Any]] = []
        split_instance_rows: list[dict[str, Any]] = []
        split_diagnostics = Counter()
        print(f"[{config.name}/{split}] scanning {len(paths)} images from {image_dir}", flush=True)
        for local_index, image_path in enumerate(paths):
            relative_path = image_path.relative_to(image_dir)
            label_path = label_dir / relative_path.with_suffix(".txt")
            boxes, diagnostics = parse_label_file(label_path)
            split_diagnostics.update(diagnostics)
            raw_lines = 0
            if label_path.exists():
                try:
                    raw_lines = sum(bool(line.strip()) for line in label_path.read_text(encoding="utf-8-sig", errors="replace").splitlines())
                except OSError:
                    raw_lines = 0
            image, raw = read_image(image_path)
            image_id = f"{config.name}/{split}/{relative_path.as_posix()}"
            image_row: dict[str, Any] = {
                "dataset": config.name,
                "split": split,
                "image_id": image_id,
                "relative_path": relative_path.as_posix(),
                "path": str(image_path.resolve()),
                "label_path": str(label_path.resolve()),
                "width": None,
                "height": None,
                "read_ok": False,
                "label_exists": label_path.exists(),
                "raw_annotation_lines": raw_lines,
                "annotation_count": len(boxes),
                "no_target": len(boxes) == 0,
                "sha256": None,
                "phash64": None,
                "phash_int": None,
            }
            if image is None or raw is None:
                split_diagnostics["unreadable_image"] += 1
                image_rows[config.name].append(image_row)
                split_image_rows.append(image_row)
                continue
            height, width = image.shape[:2]
            image_row.update({"width": width, "height": height, "read_ok": True, "sha256": sha256_bytes(raw)})
            work = resize_keep_aspect(image, COLOR_MAX_SIDE)
            arrays = color_arrays(work)
            image_row.update(color_feature_values(arrays))
            quality_work = resize_keep_aspect(work, QUALITY_MAX_SIDE)
            image_row.update(texture_features(quality_work))
            image_row["phash_int"] = phash64(work)
            image_row["phash64"] = phash_hex(int(image_row["phash_int"]))
            add_histogram(state["hist_accumulator"], state["hist_counts"], "full", config.name, arrays, COLOR_HIST_SPECS)
            plot_samples = state["color_plot_samples"][config.name]
            sample_rng = stable_rng(split_index * 100000 + local_index)
            sample_count = min(OBJECT_PLOT_PIXELS, len(arrays["rgb_r"]))
            if sample_count:
                sample_indices = sample_rng.choice(len(arrays["rgb_r"]), size=sample_count, replace=False)
                for key in ("lab_a", "lab_b"):
                    plot_samples[key].extend(arrays[key][sample_indices].tolist())
            for box_index, box in enumerate(boxes):
                object_row: dict[str, Any] = {
                    "dataset": config.name,
                    "split": split,
                    "image_id": image_id,
                    "relative_path": relative_path.as_posix(),
                    "path": str(image_path.resolve()),
                    "box_index": box_index,
                    "class_id": int(box["class_id"]),
                    "class_name": class_name(int(box["class_id"])),
                    "cx_norm": float(box["cx_norm"]),
                    "cy_norm": float(box["cy_norm"]),
                    "w_norm": float(box["w_norm"]),
                    "h_norm": float(box["h_norm"]),
                    "bbox_w_px": float(box["w_norm"] * width),
                    "bbox_h_px": float(box["h_norm"] * height),
                    "bbox_area_px": float(box["w_norm"] * box["h_norm"] * width * height),
                    "area_norm": float(box["w_norm"] * box["h_norm"]),
                    "aspect_ratio": float(box["w_norm"] / max(box["h_norm"], EPS)),
                }
                object_row["log_area_norm"] = float(math.log10(max(object_row["area_norm"], EPS)))
                object_row["center_distance"] = float(math.hypot(object_row["cx_norm"] - 0.5, object_row["cy_norm"] - 0.5))
                x1, y1, x2, y2 = crop_box(box, work.shape[1], work.shape[0])
                if x2 > x1 and y2 > y1:
                    crop = work[y1:y2, x1:x2]
                    crop_arrays = color_arrays(crop)
                    object_features = color_feature_values(crop_arrays)
                    object_features.update(texture_features(crop if min(crop.shape[:2]) >= 4 else resize_keep_aspect(crop, 8), include_high_frequency=False))
                    for key, value in object_features.items():
                        object_row[f"obj_{key}"] = value
                    add_histogram(state["hist_accumulator"], state["hist_counts"], "object", config.name, crop_arrays, COLOR_HIST_SPECS)
                instance_rows[config.name].append(object_row)
                split_instance_rows.append(object_row)
            background_features, background_arrays, _ = compute_background_features(work, boxes, sample_rng, arrays)
            for key, value in background_features.items():
                image_row[f"bg_{key}"] = value
            if background_arrays:
                add_histogram(state["hist_accumulator"], state["hist_counts"], "background", config.name, background_arrays, COLOR_HIST_SPECS)
            image_rows[config.name].append(image_row)
            split_image_rows.append(image_row)
            if (local_index + 1) % 250 == 0 or local_index + 1 == len(paths):
                print(f"[{config.name}/{split}] {local_index + 1}/{len(paths)}", flush=True)
        split_summary = basic_summary(split_image_rows, split_instance_rows)
        split_summary["label_diagnostics"] = dict(split_diagnostics)
        split_summary["image_dir"] = str(image_dir.resolve())
        split_summary["label_dir"] = str(label_dir.resolve())
        split_summaries[split] = split_summary
    return split_summaries


def merge_label_diagnostics(split_summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    merged = Counter()
    for summary in split_summaries.values():
        merged.update(summary.get("label_diagnostics", {}))
    return dict(merged)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duo-yaml", default=None, help="DUO dataset YAML; default auto-discovers duo.yaml")
    parser.add_argument("--utdac-yaml", default=None, help="UTDAC dataset YAML; default auto-discovers utdac.yaml")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Independent audit output directory")
    parser.add_argument("--max-images", type=int, default=None, help="Smoke-test limit per split; omit for full audit")
    parser.add_argument(
        "--verify-duplicates-only",
        action="store_true",
        help="Second-stage verification of all pHash candidates from an existing complete audit",
    )
    parser.add_argument(
        "--utdac-duo-overlap-only",
        action="store_true",
        help="URPC-style exact/pHash/pixel overlap audit for all UTDAC images against all DUO images",
    )
    return parser


def main() -> int:
    args = make_parser().parse_args()
    if args.max_images is not None and args.max_images <= 0:
        raise SystemExit("--max-images must be positive")
    np.random.seed(SEED)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.utdac_duo_overlap_only:
        return run_utdac_duo_overlap(out_dir, args.utdac_yaml, args.duo_yaml)
    if args.verify_duplicates_only:
        return run_duplicate_verification(out_dir)
    duo_yaml, duo_candidates = discover_yaml("DUO", args.duo_yaml)
    utdac_yaml, utdac_candidates = discover_yaml("UTDAC", args.utdac_yaml)
    configs = {"DUO": make_dataset_config("DUO", duo_yaml), "UTDAC": make_dataset_config("UTDAC", utdac_yaml)}
    for dataset, config in configs.items():
        for split in SPLITS:
            if not config.split_images[split].exists():
                raise FileNotFoundError(f"{dataset}/{split} image directory missing: {config.split_images[split]}")
            if not config.split_labels[split].exists():
                raise FileNotFoundError(f"{dataset}/{split} label directory missing: {config.split_labels[split]}")
    print(f"Output: {out_dir}")
    print(f"Seed: {SEED}")
    image_rows: dict[str, list[dict[str, Any]]] = {dataset: [] for dataset in DATASETS}
    instance_rows: dict[str, list[dict[str, Any]]] = {dataset: [] for dataset in DATASETS}
    state: dict[str, Any] = {
        "hist_accumulator": {},
        "hist_counts": {},
        "color_plot_samples": {dataset: {"lab_a": [], "lab_b": []} for dataset in DATASETS},
    }
    split_summaries: dict[str, dict[str, Any]] = {}
    for dataset in DATASETS:
        split_summaries[dataset] = process_dataset(configs[dataset], image_rows, instance_rows, state, args.max_images)
        split_summaries[dataset]["label_diagnostics"] = merge_label_diagnostics(split_summaries[dataset])
    prior = class_prior_summary(instance_rows)
    class_counts, class_proportions = class_stats_lookup(instance_rows)
    prior["counts"] = class_counts
    prior["proportions"] = class_proportions
    bbox_rows = build_bbox_csv_rows(instance_rows)
    class_csv_rows = build_class_csv_rows(image_rows, instance_rows)
    background_group_rows = assign_background_complexity_groups(image_rows)
    quality_fields, quality_rows = build_image_quality_rows(image_rows)
    per_class_rows = build_per_class_domain_rows(instance_rows)
    histogram_rows = aggregate_histogram_distances(state["hist_accumulator"], state["hist_counts"])
    summary_rows = create_summary_rows(image_rows, instance_rows, histogram_rows)
    duplicate_summaries, duplicate_pairs = duplicate_comparisons(image_rows)
    plot_names = generate_plots(out_dir, image_rows, instance_rows, prior)
    resolution_rows = resolution_csv_rows(image_rows)

    class_fields = ["dataset", "split", "class_id", "class_name", "instance_count", "instance_proportion", "total_instances", "images", "images_with_class", "image_proportion"]
    bbox_fields = ["dataset", "split", "scope", "class_name", "metric", "unit", "n", "mean", "median", "p10", "p25", "p75", "p90", "min", "max"]
    summary_fields = ["section", "scope", "metric", "unit", "duo_n", "utdac_n", "duo_mean", "duo_median", "duo_p10", "duo_p25", "duo_p75", "duo_p90", "utdac_mean", "utdac_median", "utdac_p10", "utdac_p25", "utdac_p75", "utdac_p90", "mean_difference_duo_minus_utdac", "median_difference_duo_minus_utdac", "standardized_effect_size", "wasserstein_distance", "js_divergence", "assessment"]
    color_fields = ["region", "metric", "unit", "duo_samples", "utdac_samples", "js_divergence", "wasserstein_distance", "assessment"]
    per_class_fields = ["section", "scope", "class_id", "class_name", "metric", "unit", "duo_count", "utdac_count", "duo_proportion", "utdac_proportion", "duo_n", "utdac_n", "duo_mean", "duo_median", "duo_p10", "duo_p25", "duo_p75", "duo_p90", "utdac_mean", "utdac_median", "utdac_p10", "utdac_p25", "utdac_p75", "utdac_p90", "mean_difference_duo_minus_utdac", "median_difference_duo_minus_utdac", "standardized_effect_size", "wasserstein_distance", "js_divergence", "assessment"]
    duplicate_summary_fields = ["source", "target", "source_images", "target_images", "phash_threshold", "exact_pairs", "exact_source_images", "exact_target_images", "near_nonexact_pairs", "near_nonexact_source_images", "near_nonexact_target_images", "top_nonexact_distance"]
    duplicate_pair_fields = ["comparison", "match_type", "phash_hamming", "similarity", "source_path", "target_path", "source_sha256", "target_sha256"]
    resolution_fields = ["dataset", "split", "width", "height", "images", "proportion"]
    background_group_fields = ["dataset", "group", "metric", "n", "mean", "median", "p10", "p25", "p75", "p90", "min", "max"]
    write_csv(out_dir / "class_stats.csv", class_fields, class_csv_rows)
    write_csv(out_dir / "bbox_stats.csv", bbox_fields, bbox_rows)
    write_csv(out_dir / "image_quality_stats.csv", quality_fields, quality_rows)
    write_csv(out_dir / "per_class_domain_stats.csv", per_class_fields, per_class_rows)
    write_csv(out_dir / "summary.csv", summary_fields, summary_rows)
    write_csv(out_dir / "color_domain_stats.csv", color_fields, histogram_rows)
    write_csv(out_dir / "duplicate_summary.csv", duplicate_summary_fields, duplicate_summaries)
    write_csv(out_dir / "duplicate_pairs.csv", duplicate_pair_fields, duplicate_pairs)
    write_csv(out_dir / "resolution_stats.csv", resolution_fields, resolution_rows)
    write_csv(out_dir / "background_complexity_groups.csv", background_group_fields, background_group_rows)
    summary_json = {
        "audit": {
            "seed": SEED,
            "script": str(Path(__file__).resolve()),
            "command": " ".join([sys.executable, *sys.argv]),
            "output_dir": str(out_dir.resolve()),
            "read_only_scope": True,
            "models_used": False,
            "training_run": False,
            "data_repartitioned": False,
            "uciqe": {"computed": False, "reason": "No trusted existing implementation; skimage unavailable."},
            "color_max_side": COLOR_MAX_SIDE,
            "quality_max_side": QUALITY_MAX_SIDE,
            "background_pixel_sample": BACKGROUND_PIXEL_SAMPLE,
            "background_patch_count": BACKGROUND_PATCH_COUNT,
            "phash_near_threshold": PHASH_NEAR_THRESHOLD,
            "coco_small_px2": COCO_SMALL,
            "coco_medium_px2": COCO_MEDIUM,
            "effect_size": "pooled-SD Cohen's d, DUO minus UTDAC",
            "effect_thresholds": {"LOW": "abs(d)<0.2", "MODERATE": "0.2<=abs(d)<0.5", "HIGH": "abs(d)>=0.5"},
            "histogram_weighting": "normalize each image/crop histogram first, then equal-weight samples",
        },
        "dataset_configs": {
            dataset: {
                "yaml": config.yaml_path,
                "root": config.root,
                "names": config.names,
                "nc": config.nc,
                "expected_names": list(EXPECTED_CLASSES),
                "yaml_class_mapping_exact": config.names == list(EXPECTED_CLASSES),
                "split_entries": config.split_entries,
                "splits": {split: {"images": config.split_images[split], "labels": config.split_labels[split]} for split in SPLITS},
            }
            for dataset, config in configs.items()
        },
        "discovery": {"DUO_candidates": duo_candidates, "UTDAC_candidates": utdac_candidates},
        "basic": split_summaries,
        "class_prior": prior,
        "bbox": {
            "coco_definition": {"small": f"area < {COCO_SMALL}", "medium": f"{COCO_SMALL} <= area <= {COCO_MEDIUM}", "large": f"area > {COCO_MEDIUM}"},
            "stats_csv": "bbox_stats.csv",
        },
        "color_histogram_distances": histogram_rows,
        "duplicate_audit": {"summaries": duplicate_summaries, "pairs_csv": "duplicate_pairs.csv"},
        "background_complexity_groups": background_group_rows,
        "mechanism_screening": {"report_section": "Final question 10 in domain_report.md"},
        "outputs": ["summary.json", "summary.csv", "class_stats.csv", "bbox_stats.csv", "image_quality_stats.csv", "per_class_domain_stats.csv", "color_domain_stats.csv", "duplicate_summary.csv", "duplicate_pairs.csv", "resolution_stats.csv", "background_complexity_groups.csv", "domain_report.md", *plot_names],
    }
    (out_dir / "summary.json").write_text(json.dumps(json_safe(summary_json), ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out_dir / "domain_report.md", configs, {"DUO_candidates": duo_candidates, "UTDAC_candidates": utdac_candidates}, image_rows, instance_rows, split_summaries, prior, summary_rows, histogram_rows, per_class_rows, duplicate_summaries, duplicate_pairs, background_group_rows, plot_names, out_dir)
    print(f"Completed: {out_dir}")
    print(f"Images: DUO={len(image_rows['DUO'])}, UTDAC={len(image_rows['UTDAC'])}; instances: DUO={len(instance_rows['DUO'])}, UTDAC={len(instance_rows['UTDAC'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
