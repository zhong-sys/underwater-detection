# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
import os
import random
from collections.abc import Iterator
from csv import writer
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import Dataset, dataloader, distributed

from ultralytics.cfg import IterableSimpleNamespace
from ultralytics.data.dataset import (
    GroundingDataset,
    PolygonSemanticDataset,
    SemanticDataset,
    YOLODataset,
    YOLOMultiModalDataset,
)
from ultralytics.data.loaders import (
    LOADERS,
    LoadImagesAndVideos,
    LoadPilAndNumpy,
    LoadScreenshots,
    LoadStreams,
    LoadTensor,
    SourceTypes,
    autocast_list,
)
from ultralytics.data.utils import IMG_FORMATS, VID_FORMATS, get_hash
from ultralytics.utils import LOGGER, RANK, colorstr
from ultralytics.utils.checks import check_file
from ultralytics.utils.torch_utils import TORCH_2_0


class InfiniteDataLoader(dataloader.DataLoader):
    """DataLoader that reuses workers for infinite iteration.

    This dataloader extends the PyTorch DataLoader to provide infinite recycling of workers, which improves efficiency
    for training loops that need to iterate through the dataset multiple times without recreating workers.

    Attributes:
        batch_sampler (_RepeatSampler): A sampler that repeats indefinitely.
        iterator (Iterator): The iterator from the parent DataLoader.

    Methods:
        __len__: Return the length of the batch sampler's sampler.
        __iter__: Yield batches from the underlying iterator.
        __del__: Ensure workers are properly terminated.
        reset: Reset the iterator, useful when modifying dataset settings during training.

    Examples:
        Create an infinite DataLoader for training
        >>> dataset = YOLODataset(...)
        >>> dataloader = InfiniteDataLoader(dataset, batch_size=16, shuffle=True)
        >>> for batch in dataloader:  # Infinite iteration
        >>>     train_step(batch)
    """

    def __init__(self, *args: Any, **kwargs: Any):
        """Initialize the InfiniteDataLoader with the same arguments as DataLoader."""
        if not TORCH_2_0:
            kwargs.pop("prefetch_factor", None)  # not supported by earlier versions
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "batch_sampler", _RepeatSampler(self.batch_sampler))
        self.iterator = super().__iter__()

    def __len__(self) -> int:
        """Return the length of the batch sampler's sampler."""
        return len(self.batch_sampler.sampler)

    def __iter__(self) -> Iterator:
        """Create an iterator that yields indefinitely from the underlying iterator."""
        for _ in range(len(self)):
            yield next(self.iterator)

    def __del__(self):
        """Ensure that workers are properly terminated when the DataLoader is deleted."""
        try:
            if not hasattr(self.iterator, "_workers"):
                return
            for w in self.iterator._workers:  # force terminate
                if w.is_alive():
                    w.terminate()
            self.iterator._shutdown_workers()  # cleanup
        except Exception:
            pass

    def reset(self):
        """Reset the iterator to allow modifications to the dataset during training."""
        self.iterator = self._get_iterator()


class _RepeatSampler:
    """Sampler that repeats forever for infinite iteration.

    This sampler wraps another sampler and yields its contents indefinitely, allowing for infinite iteration over a
    dataset without recreating the sampler.

    Attributes:
        sampler (torch.utils.data.Sampler): The sampler to repeat.
    """

    def __init__(self, sampler: Any):
        """Initialize the _RepeatSampler with a sampler to repeat indefinitely."""
        self.sampler = sampler

    def __iter__(self) -> Iterator:
        """Iterate over the sampler indefinitely, yielding its contents."""
        while True:
            yield from iter(self.sampler)


class ContiguousDistributedSampler(torch.utils.data.Sampler):
    """Distributed sampler that assigns contiguous batch-aligned chunks of the dataset to each GPU.

    Unlike PyTorch's DistributedSampler which distributes samples in a round-robin fashion (GPU 0 gets indices
    [0,2,4,...], GPU 1 gets [1,3,5,...]), this sampler gives each GPU contiguous batches of the dataset (GPU 0 gets
    batches [0,1,2,...], GPU 1 gets batches [k,k+1,...], etc.). This preserves any ordering or grouping in the original
    dataset, which is critical when samples are organized by similarity (e.g., images sorted by size to enable efficient
    batching without padding when using rect=True).

    The sampler handles uneven batch counts by distributing remainder batches to the first few ranks, ensuring all
    samples are covered exactly once across all GPUs.

    Args:
        dataset (Dataset): Dataset to sample from. Must implement __len__.
        num_replicas (int, optional): Number of distributed processes. Defaults to world size.
        batch_size (int, optional): Batch size used by dataloader. Defaults to dataset.batch_size or 1.
        rank (int, optional): Rank of current process. Defaults to current rank.
        shuffle (bool, optional): Whether to shuffle indices within each rank's chunk. Defaults to False. When True,
            shuffling is deterministic and controlled by set_epoch() for reproducibility.

    Examples:
        >>> # For validation with size-grouped images
        >>> sampler = ContiguousDistributedSampler(val_dataset, batch_size=32, shuffle=False)
        >>> loader = DataLoader(val_dataset, batch_size=32, sampler=sampler)
        >>> # For training with shuffling
        >>> sampler = ContiguousDistributedSampler(train_dataset, batch_size=32, shuffle=True)
        >>> for epoch in range(num_epochs):
        ...     sampler.set_epoch(epoch)
        ...     for batch in loader:
        ...         ...
    """

    def __init__(
        self,
        dataset: Dataset,
        num_replicas: int | None = None,
        batch_size: int | None = None,
        rank: int | None = None,
        shuffle: bool = False,
    ) -> None:
        """Initialize the sampler with dataset and distributed training parameters."""
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        if batch_size is None:
            batch_size = getattr(dataset, "batch_size", 1)

        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.shuffle = shuffle
        self.total_size = len(dataset)
        # ensure all ranks have a sample if batch size >= total size; degenerates to round-robin sampler
        self.batch_size = 1 if batch_size >= self.total_size else batch_size
        self.num_batches = math.ceil(self.total_size / self.batch_size)

    def _get_rank_indices(self) -> tuple[int, int]:
        """Calculate the start and end sample indices for this rank."""
        # Calculate which batches this rank handles
        batches_per_rank_base = self.num_batches // self.num_replicas
        remainder = self.num_batches % self.num_replicas

        # This rank gets an extra batch if rank < remainder
        batches_for_this_rank = batches_per_rank_base + (1 if self.rank < remainder else 0)

        # Calculate starting batch: base position + number of extra batches given to earlier ranks
        start_batch = self.rank * batches_per_rank_base + min(self.rank, remainder)
        end_batch = start_batch + batches_for_this_rank

        # Convert batch indices to sample indices
        start_idx = start_batch * self.batch_size
        end_idx = min(end_batch * self.batch_size, self.total_size)

        return start_idx, end_idx

    def __iter__(self) -> Iterator:
        """Generate indices for this rank's contiguous chunk of the dataset."""
        start_idx, end_idx = self._get_rank_indices()
        indices = list(range(start_idx, end_idx))

        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = [indices[i] for i in torch.randperm(len(indices), generator=g).tolist()]

        return iter(indices)

    def __len__(self) -> int:
        """Return the number of samples in this rank's chunk."""
        start_idx, end_idx = self._get_rank_indices()
        return end_idx - start_idx

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for this sampler to ensure different shuffling patterns across epochs.

        Args:
            epoch (int): Epoch number to use as the random seed for shuffling.
        """
        self.epoch = epoch


class PDBCCurriculumSampler(torch.utils.data.Sampler):
    """Blend natural sampling with capped inverse-domain sampling over a bounded training curriculum."""

    requires_epoch_reset = True

    def __init__(
        self,
        domain_ids: np.ndarray | list[int],
        epochs: int,
        warmup_epochs: int = 20,
        ramp_epochs: int = 40,
        restore_epochs: int = 20,
        max_weight: float = 1.5,
        seed: int = 0,
        num_replicas: int | None = None,
        rank: int | None = None,
    ) -> None:
        """Initialize a deterministic sampler for physics-domain balanced curriculum training."""
        domain_ids = np.asarray(domain_ids, dtype=np.int64)
        if domain_ids.ndim != 1 or not len(domain_ids):
            raise ValueError("PDBC domain_ids must be a non-empty one-dimensional array.")
        if epochs <= 0 or min(warmup_epochs, ramp_epochs, restore_epochs) < 0:
            raise ValueError("PDBC epochs must be positive and curriculum phase lengths must be non-negative.")
        if warmup_epochs + restore_epochs >= epochs:
            raise ValueError("PDBC warmup_epochs + restore_epochs must be smaller than total training epochs.")
        if max_weight < 1.0:
            raise ValueError(f"PDBC max_weight must be >= 1.0, got {max_weight}.")

        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        if not 0 <= rank < num_replicas:
            raise ValueError(f"PDBC rank {rank} must be in [0, {num_replicas}).")

        self.domain_ids = torch.as_tensor(domain_ids, dtype=torch.long)
        self.epochs = int(epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.ramp_epochs = int(ramp_epochs)
        self.restore_epochs = int(restore_epochs)
        self.seed = int(seed)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.epoch = 0
        self.num_samples = math.ceil(len(domain_ids) / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

        _, inverse, counts = np.unique(domain_ids, return_inverse=True, return_counts=True)
        inverse_frequency = len(domain_ids) / (len(counts) * counts[inverse].astype(np.float64))
        inverse_frequency = np.clip(inverse_frequency, 1.0 / max_weight, max_weight)
        self.domain_weights = torch.as_tensor(inverse_frequency, dtype=torch.double)
        self.domain_counts = counts

    def curriculum_strength(self, epoch: int | None = None) -> float:
        """Return the domain-balanced sampling proportion for an epoch in [0, 1]."""
        epoch = self.epoch if epoch is None else int(epoch)
        if epoch < self.warmup_epochs:
            return 0.0
        if self.ramp_epochs and epoch < self.warmup_epochs + self.ramp_epochs:
            return min((epoch - self.warmup_epochs + 1) / self.ramp_epochs, 1.0)
        restore_start = self.epochs - self.restore_epochs
        if self.restore_epochs and epoch >= restore_start:
            if self.restore_epochs == 1:
                return 0.0
            return max((self.epochs - 1 - epoch) / (self.restore_epochs - 1), 0.0)
        return 1.0

    def __iter__(self) -> Iterator[int]:
        """Yield quota-balanced indices, repeating samples only when a domain quota exceeds its inventory."""
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        strength = self.curriculum_strength()
        sample_weights = 1.0 + strength * (self.domain_weights - 1.0)
        unique_domains = torch.unique(self.domain_ids, sorted=True)
        domain_mass = torch.stack([sample_weights[self.domain_ids == domain].sum() for domain in unique_domains])
        expected = domain_mass / domain_mass.sum() * self.total_size
        quotas = torch.floor(expected).long()
        remainder = self.total_size - int(quotas.sum())
        if remainder:
            largest_fraction = torch.argsort(expected - quotas, descending=True)[:remainder]
            quotas[largest_fraction] += 1

        sampled = []
        for domain, quota in zip(unique_domains, quotas.tolist()):
            candidates = torch.nonzero(self.domain_ids == domain, as_tuple=False).flatten()
            remaining = quota
            while remaining:
                order = torch.randperm(len(candidates), generator=generator)
                take = min(remaining, len(candidates))
                sampled.extend(candidates[order[:take]].tolist())
                remaining -= take
        order = torch.randperm(len(sampled), generator=generator).tolist()
        sampled = [sampled[i] for i in order]

        indices = sampled[self.rank : self.total_size : self.num_replicas]
        return iter(indices)

    def __len__(self) -> int:
        """Return the number of samples assigned to this rank."""
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch used by the deterministic curriculum and random generator."""
        self.epoch = int(epoch)
        milestones = {0, self.warmup_epochs, self.epochs - 1}
        if self.ramp_epochs:
            milestones.add(self.warmup_epochs + self.ramp_epochs - 1)
        if self.restore_epochs:
            milestones.add(self.epochs - self.restore_epochs)
        if self.rank == 0 and self.epoch in milestones:
            LOGGER.info(f"PDBC: epoch {self.epoch + 1}/{self.epochs}, curriculum strength={self.curriculum_strength():.3f}.")


def _pdbc_image_metrics(im_file: str, thumbnail_size: int) -> tuple[float, float, float, float]:
    """Measure brightness, contrast, color cast, and normalized sharpness on a small RGB thumbnail."""
    try:
        with Image.open(im_file) as image:
            image = image.convert("RGB")
            image.thumbnail((thumbnail_size, thumbnail_size), Image.Resampling.BILINEAR)
            rgb = np.asarray(image, dtype=np.float32) / 255.0
    except Exception as error:
        raise RuntimeError(f"PDBC could not read image '{im_file}': {error}") from error

    channel_mean = rgb.mean(axis=(0, 1))
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    brightness = float(luminance.mean())
    contrast = float(luminance.std())
    color_cast = float(channel_mean.max() - channel_mean.min())
    gradient = np.abs(np.diff(luminance, axis=0)).mean() + np.abs(np.diff(luminance, axis=1)).mean()
    sharpness = float(gradient / max(contrast, 1e-6))
    return brightness, contrast, color_cast, sharpness


def build_pdbc_domains(
    im_files: list[str],
    cache_path: str | Path,
    bins: int = 2,
    thumbnail_size: int = 64,
) -> np.ndarray:
    """Assign images to appearance domains and cache the deterministic result in the run directory."""
    if bins < 2:
        raise ValueError(f"PDBC bins must be >= 2, got {bins}.")
    if thumbnail_size < 16:
        raise ValueError(f"PDBC thumbnail_size must be >= 16, got {thumbnail_size}.")

    cache_path = Path(cache_path)
    fingerprint = f"{get_hash(im_files)}:{bins}:{thumbnail_size}"
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                if str(cache["fingerprint"].item()) == fingerprint:
                    domain_ids = cache["domain_ids"].astype(np.int64)
                    if len(domain_ids) == len(im_files):
                        return domain_ids
        except Exception as error:
            LOGGER.warning(f"PDBC ignored invalid cache '{cache_path}': {error}")

    LOGGER.info(f"PDBC: scoring {len(im_files)} training images into physics-aware appearance domains...")
    workers = min(8, os.cpu_count() or 1)
    with ThreadPool(workers) as pool:
        metrics = np.asarray(pool.starmap(_pdbc_image_metrics, ((f, thumbnail_size) for f in im_files)))

    raw_ids = np.zeros(len(im_files), dtype=np.int64)
    for metric in metrics.T:
        thresholds = np.quantile(metric, np.arange(1, bins) / bins)
        raw_ids = raw_ids * bins + np.searchsorted(thresholds, metric, side="right")
    _, domain_ids = np.unique(raw_ids, return_inverse=True)
    domain_ids = domain_ids.astype(np.int64)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, fingerprint=fingerprint, domain_ids=domain_ids, metrics=metrics)
    report_path = cache_path.with_suffix(".csv")
    with report_path.open("w", newline="", encoding="utf-8") as report:
        csv_writer = writer(report)
        csv_writer.writerow(("im_file", "domain", "brightness", "contrast", "color_cast", "sharpness"))
        for im_file, domain_id, values in zip(im_files, domain_ids, metrics):
            csv_writer.writerow((im_file, int(domain_id), *(f"{value:.8f}" for value in values)))

    counts = np.bincount(domain_ids)
    LOGGER.info(
        f"PDBC: built {len(counts)} domains with counts={counts.tolist()}; "
        f"cache='{cache_path}', report='{report_path}'."
    )
    return domain_ids


def seed_worker(worker_id: int) -> None:
    """Set dataloader worker seed for reproducibility across worker processes."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_yolo_dataset(
    cfg: IterableSimpleNamespace,
    img_path: str,
    batch: int,
    data: dict[str, Any],
    mode: str = "train",
    rect: bool = False,
    stride: int = 32,
    multi_modal: bool = False,
    fraction: float | None = None,
) -> Dataset:
    """Build and return a YOLO dataset based on configuration parameters."""
    pad = 0.0 if mode == "train" else 0.5
    if cfg.task == "semantic":
        data_path = Path(data.get("path", ""))
        if "masks_dir" in data:
            dataset = SemanticDataset
        elif (data_path / "masks").exists():
            dataset = SemanticDataset
        else:
            dataset = PolygonSemanticDataset
        pad = 0.0  # no pad for semantic
    elif multi_modal:
        dataset = YOLOMultiModalDataset
    else:
        dataset = YOLODataset

    if fraction is None:
        fraction = cfg.fraction if mode == "train" else 1.0
    return dataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=cfg,
        rect=cfg.rect or rect,
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=stride,
        pad=pad,
        prefix=colorstr(f"{mode}: "),
        task=cfg.task,
        classes=cfg.classes,
        data=data,
        fraction=fraction,
    )


def build_grounding(
    cfg: IterableSimpleNamespace,
    img_path: str,
    json_file: str,
    batch: int,
    mode: str = "train",
    rect: bool = False,
    stride: int = 32,
    max_samples: int = 80,
) -> Dataset:
    """Build and return a GroundingDataset based on configuration parameters."""
    return GroundingDataset(
        img_path=img_path,
        json_file=json_file,
        max_samples=max_samples,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",  # augmentation
        hyp=cfg,  # TODO: probably add a get_hyps_from_cfg function
        rect=cfg.rect or rect,  # rectangular batches
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=stride,
        pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=cfg.task,
        classes=cfg.classes,
        fraction=cfg.fraction if mode == "train" else 1.0,
    )


def build_dataloader(
    dataset,
    batch: int,
    workers: int,
    shuffle: bool = True,
    rank: int = -1,
    drop_last: bool = False,
    pin_memory: bool = True,
    sampler: torch.utils.data.Sampler | None = None,
) -> InfiniteDataLoader:
    """Create and return an InfiniteDataLoader for training or validation.

    Args:
        dataset (Dataset): Dataset to load data from.
        batch (int): Batch size for the dataloader.
        workers (int): Number of worker processes for data loading.
        shuffle (bool, optional): Whether to shuffle the dataset.
        rank (int, optional): Process rank in distributed training. -1 for single-GPU training.
        drop_last (bool, optional): Whether to drop the last incomplete batch.
        pin_memory (bool, optional): Whether to use pinned memory for dataloader.
        sampler (Sampler, optional): Explicit sampler. When provided, automatic shuffling/distributed sampling is off.

    Returns:
        (InfiniteDataLoader): A dataloader that can be used for training or validation.

    Examples:
        Create a dataloader for training
        >>> dataset = YOLODataset(...)
        >>> dataloader = build_dataloader(dataset, batch=16, workers=4, shuffle=True)
    """
    batch = min(batch, len(dataset))
    nd = torch.cuda.device_count()  # number of CUDA devices
    nw = min(os.cpu_count() // max(nd, 1), workers)  # number of workers
    if sampler is None:
        sampler = (
            None
            if rank == -1
            else distributed.DistributedSampler(dataset, shuffle=shuffle)
            if shuffle
            else ContiguousDistributedSampler(dataset)
        )
    generator = torch.Generator()
    generator.manual_seed(6148914691236517205 + RANK)
    return InfiniteDataLoader(
        dataset=dataset,
        batch_size=batch,
        shuffle=shuffle and sampler is None,
        num_workers=nw,
        sampler=sampler,
        prefetch_factor=4 if nw > 0 else None,  # increase over default 2
        pin_memory=nd > 0 and pin_memory,
        collate_fn=getattr(dataset, "collate_fn", None),
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=drop_last and len(dataset) % batch != 0,
    )


def check_source(
    source: str | int | Path | list | tuple | np.ndarray | Image.Image | torch.Tensor,
) -> tuple[Any, bool, bool, bool, bool, bool]:
    """Check the type of input source and return corresponding flag values.

    Args:
        source (str | int | Path | list | tuple | np.ndarray | PIL.Image | torch.Tensor): The input source to check.

    Returns:
        source (str | int | Path | list | tuple | np.ndarray | PIL.Image | torch.Tensor): The processed source.
        webcam (bool): Whether the source is a webcam.
        screenshot (bool): Whether the source is a screenshot.
        from_img (bool): Whether the source is an image or list of images.
        in_memory (bool): Whether the source is an in-memory object.
        tensor (bool): Whether the source is a torch.Tensor.

    Examples:
        Check a file path source
        >>> source, webcam, screenshot, from_img, in_memory, tensor = check_source("image.jpg")

        Check a webcam source
        >>> source, webcam, screenshot, from_img, in_memory, tensor = check_source(0)
    """
    webcam, screenshot, from_img, in_memory, tensor = False, False, False, False, False
    if isinstance(source, (str, int, Path)):  # int for local usb camera
        source = str(source)
        source_lower = source.lower()
        is_url = source_lower.startswith(("https://", "http://", "rtsp://", "rtmp://", "tcp://"))
        is_file = (urlsplit(source_lower).path if is_url else source_lower).rpartition(".")[-1] in (
            IMG_FORMATS | VID_FORMATS
        )
        webcam = source.isnumeric() or source.endswith(".streams") or (is_url and not is_file)
        screenshot = source_lower == "screen"
        if is_url and is_file:
            source = check_file(source)  # download
    elif isinstance(source, LOADERS):
        in_memory = True
    elif isinstance(source, (list, tuple)):
        source = autocast_list(source)  # convert all list elements to PIL or np arrays
        from_img = True
    elif isinstance(source, (Image.Image, np.ndarray)):
        from_img = True
    elif isinstance(source, torch.Tensor):
        tensor = True
    else:
        raise TypeError("Unsupported image type. For supported types see https://docs.ultralytics.com/modes/predict")

    return source, webcam, screenshot, from_img, in_memory, tensor


def load_inference_source(
    source: str | int | Path | list | tuple | np.ndarray | Image.Image | torch.Tensor,
    batch: int = 1,
    vid_stride: int = 1,
    buffer: bool = False,
    channels: int = 3,
):
    """Load an inference source for object detection and apply necessary transformations.

    Args:
        source (str | int | Path | list | tuple | np.ndarray | PIL.Image | torch.Tensor): The input source for
            inference.
        batch (int, optional): Batch size for dataloaders.
        vid_stride (int, optional): The frame interval for video sources.
        buffer (bool, optional): Whether stream frames will be buffered.
        channels (int, optional): The number of input channels for the model.

    Returns:
        (Dataset): A dataset object for the specified input source with attached source_type attribute.

    Examples:
        Load an image source for inference
        >>> dataset = load_inference_source("image.jpg", batch=1)

        Load a video stream source
        >>> dataset = load_inference_source("rtsp://example.com/stream", vid_stride=2)
    """
    source, stream, screenshot, from_img, in_memory, tensor = check_source(source)
    source_type = source.source_type if in_memory else SourceTypes(stream, screenshot, from_img, tensor)

    # DataLoader
    if tensor:
        dataset = LoadTensor(source)
    elif in_memory:
        dataset = source
    elif stream:
        dataset = LoadStreams(source, vid_stride=vid_stride, buffer=buffer, channels=channels)
    elif screenshot:
        dataset = LoadScreenshots(source, channels=channels)
    elif from_img:
        dataset = LoadPilAndNumpy(source, channels=channels)
    else:
        dataset = LoadImagesAndVideos(source, batch=batch, vid_stride=vid_stride, channels=channels)

    # Attach source types to the dataset
    setattr(dataset, "source_type", source_type)

    return dataset
