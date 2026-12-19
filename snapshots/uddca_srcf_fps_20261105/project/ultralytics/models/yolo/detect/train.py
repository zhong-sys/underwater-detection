# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
import random
from copy import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.build import PDBCCurriculumSampler, build_pdbc_domains
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models import yolo
from ultralytics.nn.tasks import DetectionModel, SBRHModel
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK
from ultralytics.utils.patches import override_configs
from ultralytics.utils.plotting import plot_images, plot_labels
from ultralytics.utils.torch_utils import torch_distributed_zero_first, unwrap_model


class DetectionTrainer(BaseTrainer):
    """A class extending the BaseTrainer class for training based on a detection model.

    This trainer specializes in object detection tasks, handling the specific requirements for training YOLO models for
    object detection including dataset building, data loading, preprocessing, and model configuration.

    Attributes:
        model (DetectionModel): The YOLO detection model being trained.
        data (dict): Dictionary containing dataset information including class names and number of classes.
        loss_names (tuple): Names of the loss components used in training (box_loss, cls_loss, dfl_loss).

    Methods:
        build_dataset: Build YOLO dataset for training or validation.
        get_dataloader: Construct and return dataloader for the specified mode.
        preprocess_batch: Preprocess a batch of images by scaling and converting to float.
        set_model_attributes: Set model attributes based on dataset information.
        get_model: Return a YOLO detection model.
        get_validator: Return a validator for model evaluation.
        label_loss_items: Return a loss dictionary with labeled training loss items.
        progress_string: Return a formatted string of training progress.
        plot_training_samples: Plot training samples with their annotations.
        plot_training_labels: Create a labeled training plot of the YOLO model.
        auto_batch: Calculate optimal batch size based on model memory requirements.

    Examples:
        >>> from ultralytics.models.yolo.detect import DetectionTrainer
        >>> args = dict(model="yolo26n.pt", data="coco8.yaml", epochs=3)
        >>> trainer = DetectionTrainer(overrides=args)
        >>> trainer.train()
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks: dict | None = None):
        """Initialize a DetectionTrainer object for training YOLO object detection models.

        Args:
            cfg (dict, optional): Default configuration dictionary containing training parameters.
            overrides (dict, optional): Dictionary of parameter overrides for the default configuration.
            _callbacks (dict, optional): Dictionary of callback functions to be executed during training.
        """
        super().__init__(cfg, overrides, _callbacks)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Build YOLO Dataset for training or validation.

        Args:
            img_path (str): Path to the folder containing images.
            mode (str): 'train' mode or 'val' mode, users are able to customize different augmentations for each mode.
            batch (int, optional): Size of batches, this is for 'rect' mode.

        Returns:
            (Dataset): YOLO dataset object configured for the specified mode.
        """
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        data = dict(self.data)
        unit_cfg = getattr(unwrap_model(self.model), "yaml", {}).get("unitmodule", {}) or {}
        data["unitmodule_ucrt"] = bool(unit_cfg.get("enabled", False) and unit_cfg.get("ucrt", True))
        return build_yolo_dataset(self.args, img_path, batch, data, mode=mode, rect=mode == "val", stride=gs)

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        """Construct and return dataloader for the specified mode.

        Args:
            dataset_path (str): Path to the dataset.
            batch_size (int): Number of images per batch.
            rank (int): Process rank for distributed training.
            mode (str): 'train' for training dataloader, 'val' for validation dataloader.

        Returns:
            (DataLoader): PyTorch dataloader object.
        """
        assert mode in {"train", "val"}, f"Mode must be 'train' or 'val', not {mode}."
        with torch_distributed_zero_first(rank):  # init dataset *.cache only once if DDP
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train"
        sampler = None
        if mode == "train":
            model = unwrap_model(self.model)
            pdbc = (getattr(model, "yaml", {}).get("pdbc", {}) or {})
            if pdbc.get("enabled", False):
                if getattr(dataset, "rect", False):
                    raise ValueError("PDBC is incompatible with rect=True because it changes sample order.")
                bins = int(pdbc.get("bins", 2))
                thumbnail_size = int(pdbc.get("thumbnail_size", 64))
                with torch_distributed_zero_first(rank):
                    domain_ids = build_pdbc_domains(
                        dataset.im_files,
                        cache_path=self.save_dir / "pdbc_domains.npz",
                        bins=bins,
                        thumbnail_size=thumbnail_size,
                    )
                sampler = PDBCCurriculumSampler(
                    domain_ids,
                    epochs=self.epochs,
                    warmup_epochs=int(pdbc.get("warmup_epochs", 20)),
                    ramp_epochs=int(pdbc.get("ramp_epochs", 40)),
                    restore_epochs=int(pdbc.get("restore_epochs", 20)),
                    max_weight=float(pdbc.get("max_weight", 1.5)),
                    seed=int(self.args.seed),
                )
                shuffle = False
                LOGGER.info(
                    f"PDBC: enabled with {len(sampler.domain_counts)} domains, "
                    f"warmup={sampler.warmup_epochs}, ramp={sampler.ramp_epochs}, "
                    f"restore={sampler.restore_epochs}, max_weight={pdbc.get('max_weight', 1.5)}."
                )
        if getattr(dataset, "rect", False) and shuffle and not np.all(dataset.batch_shapes == dataset.batch_shapes[0]):
            LOGGER.warning("'rect=True' is incompatible with DataLoader shuffle, setting shuffle=False")
            shuffle = False
        return build_dataloader(
            dataset,
            batch=batch_size,
            workers=self.args.workers if mode == "train" else self.args.workers * 2,
            shuffle=shuffle,
            rank=rank,
            drop_last=self.args.compile and mode == "train",
            sampler=sampler,
        )

    def preprocess_batch(self, batch: dict) -> dict:
        """Preprocess a batch of images by scaling and converting to float.

        Args:
            batch (dict): Dictionary containing batch data with 'img' tensor.

        Returns:
            (dict): Preprocessed batch with normalized images.
        """
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self.device, non_blocking=self.device.type == "cuda")
        batch["img"] = batch["img"].float() / 255
        if self.args.multi_scale > 0.0:
            imgs = batch["img"]
            sz = (
                random.randrange(
                    max(self.stride, int(self.args.imgsz * (1.0 - self.args.multi_scale))),  # min imgsz
                    int(self.args.imgsz * (1.0 + self.args.multi_scale) + self.stride),  # max imgsz
                )
                // self.stride
                * self.stride
            )  # size
            sf = sz / max(imgs.shape[2:])  # scale factor
            if sf != 1:
                ns = [
                    math.ceil(x * sf / self.stride) * self.stride for x in imgs.shape[2:]
                ]  # new shape (stretched to gs-multiple)
                imgs = nn.functional.interpolate(imgs, size=ns, mode="bilinear", align_corners=False)
            batch["img"] = imgs
        return batch

    def set_model_attributes(self):
        """Set model attributes based on dataset information."""
        # Nl = de_parallel(self.model).model[-1].nl  # number of detection layers (to scale hyps)
        # self.args.box *= 3 / nl  # scale to layers
        # self.args.cls *= self.data["nc"] / 80 * 3 / nl  # scale to classes and layers
        # self.args.cls *= (self.args.imgsz / 640) ** 2 * 3 / nl  # scale to image size and layers
        self.model.nc = self.data["nc"]  # attach number of classes to model
        self.model.names = self.data["names"]  # attach class names to model
        self.model.args = self.args  # attach hyperparameters to model
        if getattr(self.model, "end2end", False):
            self.model.set_head_attr(max_det=self.args.max_det)

    def set_class_weights(self):
        """Compute and set class weights for handling class imbalance.

        Legacy weights use inverse-frequency power with class-mean normalization. The optional rare-class balance uses
        effective-number weights normalized by observed class frequency so the expected positive weight equals 1.0.
        """
        assert 0 <= self.args.cls_pw <= 1.0, "cls_pw must be in the range [0, 1]"
        model = unwrap_model(self.model)
        rcb = getattr(model, "yaml", {}).get("rare_class_balance", {}) or {}
        rcb_enabled = bool(rcb.get("enabled", False))
        if rcb_enabled and self.args.cls_pw != 0.0:
            raise ValueError("rare_class_balance and legacy cls_pw cannot be enabled together.")
        if not rcb_enabled and self.args.cls_pw == 0.0:
            return
        classes = np.concatenate([lb["cls"].flatten() for lb in self.train_loader.dataset.labels], 0)
        class_counts = np.bincount(classes.astype(int), minlength=self.data["nc"]).astype(np.float32)
        present = class_counts > 0
        safe_counts = np.where(present, class_counts, 1.0)

        if rcb_enabled:
            beta = float(rcb.get("beta", 0.9995))
            if not 0.0 <= beta < 1.0:
                raise ValueError(f"rare_class_balance beta must be in [0, 1), got {beta}.")
            weights = np.ones_like(safe_counts)
            weights[present] = (1.0 - beta) / np.maximum(1.0 - np.power(beta, safe_counts[present]), 1e-12)
            weights[present] /= np.average(weights[present], weights=class_counts[present])
            model.class_weights_positive_only = True
        else:
            weights = (1.0 / safe_counts) ** self.args.cls_pw  # apply power directly
            weights = weights / weights.mean()  # preserve legacy normalization
            model.class_weights_positive_only = False
        model.class_weights = torch.from_numpy(weights).to(self.device)
        LOGGER.info(
            f"Class weights ({'positive-only effective-number' if rcb_enabled else 'legacy'}): "
            f"{model.class_weights.cpu().numpy().round(3)}"
        )

    def get_model(self, cfg: str | None = None, weights: str | None = None, verbose: bool = True):
        """Return a YOLO detection model.

        Args:
            cfg (str, optional): Path to model configuration file.
            weights (str, optional): Path to model weights.
            verbose (bool): Whether to display model information.

        Returns:
            (DetectionModel): YOLO detection model.
        """
        model = DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        """Return a DetectionValidator for YOLO model validation."""
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss", "quality_loss") if getattr(
            unwrap_model(self.model).model[-1], "uses_dgqh", False
        ) else ("box_loss", "cls_loss", "dfl_loss")
        if getattr(unwrap_model(self.model), "unit_module", None) is not None:
            from ultralytics.nn.modules.unitmodule import AUX_NAMES

            self.loss_names += (*AUX_NAMES, "total_objective")
        if self.args.consistency_mode != "off":
            self.loss_names += (("aux_box_loss", "aux_cls_loss", "aux_dfl_loss")
                if self.args.consistency_mode in {"dual_aux_full", "dual_aux_cls"}
                else ("cls_con", "box_con", "con_weighted"))
        return yolo.detect.DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def save_metrics(self, metrics):
        """Save standard detection metrics."""
        processor = getattr(unwrap_model(self.model), "uapc", None)
        if processor is not None:
            metrics = {**metrics, **processor.parameter_stats()}
            processor.reset_parameter_stats()
        super().save_metrics(metrics)

    def label_loss_items(self, loss_items: list[float] | None = None, prefix: str = "train"):
        """Return a loss dict with labeled training loss items tensor.

        Args:
            loss_items (list[float], optional): List of loss values.
            prefix (str): Prefix for keys in the returned dictionary.

        Returns:
            (dict | list): Dictionary of labeled loss items if loss_items is provided, otherwise list of keys.
        """
        keys = [f"{prefix}/{x}" for x in self.loss_names]
        if loss_items is not None:
            loss_items = [round(float(x), 10 if name in {"cls_con", "box_con", "con_weighted"} else 5)
                          for x, name in zip(loss_items, self.loss_names)]
            return dict(zip(keys, loss_items))
        else:
            return keys

    def progress_string(self):
        """Return a formatted string of training progress with epoch, GPU memory, loss, instances and size."""
        return ("\n" + "%11s" * (4 + len(self.loss_names))) % (
            "Epoch",
            "GPU_mem",
            *self.loss_names,
            "Instances",
            "Size",
        )

    def plot_training_samples(self, batch: dict[str, Any], ni: int) -> None:
        """Plot training samples with their annotations.

        Args:
            batch (dict[str, Any]): Dictionary containing batch data.
            ni (int): Batch index used for naming the output file.
        """
        plot_images(
            labels=batch,
            paths=batch["im_file"],
            fname=self.save_dir / f"train_batch{ni}.jpg",
            on_plot=self.on_plot,
        )

    def plot_training_labels(self):
        """Create a labeled training plot of the YOLO model."""
        boxes = np.concatenate([lb["bboxes"] for lb in self.train_loader.dataset.labels], 0)
        cls = np.concatenate([lb["cls"] for lb in self.train_loader.dataset.labels], 0)
        plot_labels(boxes, cls.squeeze(), names=self.data["names"], save_dir=self.save_dir, on_plot=self.on_plot)

    def auto_batch(self):
        """Get optimal batch size by calculating memory occupation of model.

        Returns:
            (int): Optimal batch size.
        """
        with override_configs(self.args, overrides={"cache": False}) as self.args:
            train_dataset = self.build_dataset(self.data["train"], mode="train", batch=16)
        max_num_obj = max(len(label["cls"]) for label in train_dataset.labels) * 4  # 4 for mosaic augmentation
        n = len(train_dataset)
        del train_dataset  # free memory
        return super().auto_batch(max_num_obj, dataset_size=n)


class _SBRHTrainer(DetectionTrainer):
    """Shared trainer wiring for the two explicit SBRH boundary-source variants."""

    sbrh_boundary_source = None

    def get_model(self, cfg: str | None = None, weights: str | None = None, verbose: bool = True):
        """Build SBRHModel and verify that the YAML selects the requested boundary source."""
        model = SBRHModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if model.model[-1].sbrh_boundary_source != self.sbrh_boundary_source:
            raise ValueError(
                f"{self.__class__.__name__} requires {self.sbrh_boundary_source}, "
                f"got {model.model[-1].sbrh_boundary_source}."
            )
        if weights:
            model.load(weights)
        return model


class SBRHP3Trainer(_SBRHTrainer):
    """DetectionTrainer for SBRH using the P3 regression feature as boundary source."""

    sbrh_boundary_source = "p3"


class SBRHP2Trainer(_SBRHTrainer):
    """DetectionTrainer for SBRH using backbone P2 only as boundary source."""

    sbrh_boundary_source = "p2"
