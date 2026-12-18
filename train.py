# -*- coding: utf-8 -*-
"""
ASPRS 2026 GeoChallenge - Burnmakers
Module: train.py

Purpose:
    Train deep learning models for Sentinel-2
    fire perimeter segmentation using the official T0 imagery.
"""


# %% 01. Import libraries

import argparse
import gc
import logging
import math
import os
import random
import time

from pathlib import Path
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tqdm import tqdm

from config import (
    RUN_NAME,
    MODEL_NAMES,
    MODEL_TRAINING_OVERRIDES,
    PRITHVI_ENCODER_LEARNING_RATE,
    PRITHVI_FREEZE_ENCODER,
    PRITHVI_TRAIN_DECODER,
    PRITHVI_TRAIN_HEAD,
    PRITHVI_UNFREEZE_LAST_N_BLOCKS,
    MODEL_DIR,
    HISTORY_DIR,
    LOG_DIR,
    RANDOM_SEED,
    BATCH_SIZE,
    NUM_EPOCHS,
    NUM_WORKERS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    USE_AMP,
    PRIMARY_METRIC,
    LOSS_NAME,
    BCE_WEIGHT,
    IOU_WEIGHT,
    LOSS_EPSILON,
    PATCH_SIZE,
    PREDICTION_THRESHOLD,
    USE_LR_SCHEDULER,
    SCHEDULER_PATIENCE,
    SCHEDULER_FACTOR,
    MIN_LEARNING_RATE,
    USE_EARLY_STOPPING,
    EARLY_STOPPING_PATIENCE,
    EARLY_STOPPING_MIN_DELTA,
    USE_GRADIENT_CLIPPING,
    MAX_GRAD_NORM,
    SAVE_LAST_CHECKPOINT,
    validate_settings,
)

from dataset import (
    prepare_dataset_indices,
    create_dataloaders,
)

from models import (
    create_model,
    count_parameters,
)

from metrics import (
    SegmentationMetrics,
    format_metrics,
)


# %% 01.01. Validate loss inputs

def validate_loss_inputs(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> None:
    """
    Validate tensor dimensions and device consistency.

    Expected dimensions:
        logits     : [B, 1, H, W]
        target     : [B, 1, H, W]
        valid_mask : [B, 1, H, W]
    """

    if logits.ndim != 4:

        raise ValueError(
            "Logits must have dimensions [B, C, H, W]."
        )

    if logits.shape[1] != 1:

        raise ValueError(
            "Binary segmentation requires one output channel."
        )

    if logits.shape != target.shape:

        raise ValueError(
            f"Logit and target shape mismatch: "
            f"{logits.shape} versus {target.shape}"
        )

    if logits.shape != valid_mask.shape:

        raise ValueError(
            f"Logit and valid mask shape mismatch: "
            f"{logits.shape} versus {valid_mask.shape}"
        )

    if valid_mask.dtype != torch.bool:

        raise TypeError(
            "valid_mask must have Boolean dtype."
        )

    if not (
        logits.device
        == target.device
        == valid_mask.device
    ):

        raise RuntimeError(
            "Loss inputs must be on the same device."
        )


# %% 01.02. Masked Binary Cross Entropy

class MaskedBCELoss(nn.Module):
    """
    Binary Cross Entropy calculated over valid pixels.

    NOTE: BCEWithLogits combines sigmoid and BCE
          using a numerically stable implementation.
    """

    def __init__(self) -> None:

        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:

        validate_loss_inputs(
            logits,
            target,
            valid_mask,
        )


        logits = logits.float()

        target = target.float()

        # Select valid pixels before loss calculation.

        valid_logits = logits[valid_mask]

        valid_targets = target[valid_mask]

        # NOTE: Return differentiable zero when no
        #       valid observations are available.

        if valid_logits.numel() == 0:

            return valid_logits.sum()

        loss = F.binary_cross_entropy_with_logits(

            valid_logits,

            valid_targets,

            reduction="mean",

        )

        return loss


# %% 01.03. Masked Soft IoU loss

class MaskedIoULoss(nn.Module):
    """
    Differentiable foreground IoU loss pooled across valid batch pixels.

    """

    def __init__(self, epsilon: float = LOSS_EPSILON) -> None:
        super().__init__()
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        self.epsilon = epsilon

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:

        validate_loss_inputs(logits, target, valid_mask)

        valid_logits = logits.float()[valid_mask]
        valid_targets = target.float()[valid_mask]

        if valid_logits.numel() == 0:
            return valid_logits.sum()

        probabilities = torch.sigmoid(valid_logits)
        intersection = (probabilities * valid_targets).sum()

        # NOTE: Equivalent to P + Y - intersection, without cancellation.
        union = (
            probabilities + valid_targets * (1.0 - probabilities)
        ).sum()

        return 1.0 - (
            (intersection + self.epsilon) / (union + self.epsilon)
        )

    def forward_components(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        loss = self.forward(logits, target, valid_mask)
        return {"loss": loss, "iou_loss": loss}


# %% 01.04. Combined masked BCE and Soft IoU loss

class MaskedBCEIoULoss(nn.Module):
    """Combine BCE and Soft IoU over the same valid observation mask."""

    def __init__(
        self,
        bce_weight: float = BCE_WEIGHT,
        iou_weight: float = IOU_WEIGHT,
        epsilon: float = LOSS_EPSILON,
    ) -> None:

        super().__init__()

        if min(bce_weight, iou_weight) < 0:
            raise ValueError("Loss weights must be nonnegative.")
        if abs(bce_weight + iou_weight - 1.0) > 1e-6:
            raise ValueError("BCE and IoU weights must sum to 1.")

        self.bce_weight = bce_weight
        self.iou_weight = iou_weight
        self.bce = MaskedBCELoss()
        self.iou = MaskedIoULoss(epsilon)

    def forward_components(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:

        bce_loss = self.bce(logits, target, valid_mask)
        iou_loss = self.iou(logits, target, valid_mask)

        return {
            "loss": self.bce_weight * bce_loss + self.iou_weight * iou_loss,
            "bce_loss": bce_loss,
            "iou_loss": iou_loss,
        }

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:

        return self.forward_components(logits, target, valid_mask)["loss"]


# %% 01.05. Loss factory

def create_loss(
    loss_name: str = LOSS_NAME,
) -> nn.Module:
    """Create the official masked BCE + soft IoU objective."""
    if loss_name.strip().lower() != "bce_iou":
        raise ValueError(f"Unsupported loss function: {loss_name}. Expected bce_iou.")

    return MaskedBCEIoULoss(
        bce_weight=BCE_WEIGHT,
        iou_weight=IOU_WEIGHT,
        epsilon=LOSS_EPSILON,
    )


# %% 01.06. Verification: Standard loss and gradients

def verify_standard_loss(loss_name: str = LOSS_NAME) -> None:
    """
    Verify finite loss and successful backpropagation.
    """

    logits = torch.randn(

        4,

        1,

        PATCH_SIZE,

        PATCH_SIZE,

        requires_grad=True,

    )

    target = (

        torch.rand_like(logits) > 0.85

    ).float()

    valid_mask = (

        torch.rand_like(logits) > 0.2

    )

    criterion = create_loss(loss_name)

    loss = criterion(

        logits,

        target,

        valid_mask,

    )

    assert torch.isfinite(loss)

    loss.backward()

    assert logits.grad is not None

    assert torch.isfinite(
        logits.grad
    ).all()

    print(
        f"[OK] Standard loss: {loss.item():.6f}"
    )

    print(
        "[OK] Backpropagation successful."
    )


# %% 01.07. Verification: Invalid pixels

def verify_mask_invariance(loss_name: str = LOSS_NAME) -> None:
    """
    Verify invalid pixels cannot influence the loss.

    Changing logits and labels in invalid areas
    must produce identical loss values.
    """

    logits = torch.randn(

        2,

        1,

        32,

        32,

        requires_grad=True,

    )

    target = (

        torch.rand_like(logits) > 0.8

    ).float()

    valid_mask = (

        torch.rand_like(logits) > 0.3

    )

    criterion = create_loss(loss_name)

    original_loss = criterion(

        logits,

        target,

        valid_mask,

    )

    modified_logits = (

        logits.detach().clone()

    )

    modified_target = target.clone()

    # NOTE: Deliberately change invalid pixel values.

    modified_logits[~valid_mask] = 100.0

    modified_target[~valid_mask] = 255.0

    modified_loss = criterion(

        modified_logits,

        modified_target,

        valid_mask,

    )

    torch.testing.assert_close(

        original_loss.detach(),

        modified_loss,

        rtol=0.0,

        atol=1e-7,

    )

    original_loss.backward()

    assert (

        logits.grad[~valid_mask] == 0

    ).all()

    print(
        "[OK] Invalid pixels do not affect loss."
    )

    print(
        "[OK] Invalid pixels receive zero gradients."
    )


# %% 01.08. Verification: Completely invalid samples

def verify_empty_mask(loss_name: str = LOSS_NAME) -> None:
    """
    Verify completely invalid samples return zero loss.

    """

    logits = torch.randn(

        2,

        1,

        32,

        32,

        requires_grad=True,

    )

    target = torch.zeros_like(
        logits
    )

    valid_mask = torch.zeros_like(

        logits,

        dtype=torch.bool,

    )

    criterion = create_loss(loss_name)

    loss = criterion(

        logits,

        target,

        valid_mask,

    )

    assert loss.item() == 0.0

    loss.backward()

    assert logits.grad is not None

    assert (

        logits.grad == 0

    ).all()

    print(
        "[OK] Fully invalid batch returns zero loss."
    )

    print(
        "[OK] Fully invalid batch returns zero gradients."
    )


# %% 01.09. Verification: Perfect prediction

def verify_perfect_prediction(loss_name: str = LOSS_NAME) -> None:
    """
    Verify near-perfect predictions produce near-zero loss.
    """

    target = torch.zeros(

        1,

        1,

        32,

        32,

    )

    target[:, :, 8:24, 8:24] = 1.0

    logits = torch.where(

        target == 1.0,

        20.0,

        -20.0,

    )

    valid_mask = torch.ones_like(

        target,

        dtype=torch.bool,

    )

    criterion = create_loss(loss_name)

    loss = criterion(

        logits,

        target,

        valid_mask,

    )

    assert loss.item() < 1e-5

    print(

        f"[OK] Perfect prediction loss: "

        f"{loss.item():.8f}"

    )


# %% 01.10. Verification: Completely wrong prediction

def verify_wrong_prediction(loss_name: str = LOSS_NAME) -> None:
    """
    Verify incorrect predictions receive a higher loss.
    """

    target = torch.zeros(

        1,

        1,

        32,

        32,

    )

    target[:, :, 8:24, 8:24] = 1.0

    correct_logits = torch.where(

        target == 1.0,

        20.0,

        -20.0,

    )

    wrong_logits = -correct_logits

    valid_mask = torch.ones_like(

        target,

        dtype=torch.bool,

    )

    criterion = create_loss(loss_name)

    correct_loss = criterion(

        correct_logits,

        target,

        valid_mask,

    )

    wrong_loss = criterion(

        wrong_logits,

        target,

        valid_mask,

    )

    assert wrong_loss > correct_loss

    print(

        f"[OK] Incorrect prediction loss: "

        f"{wrong_loss.item():.6f}"

    )


# %% 01.11. Verification: Unburned background

def verify_background_patch(loss_name: str = LOSS_NAME) -> None:
    """
    Verify patches with no burned pixels remain usable.

    """

    target = torch.zeros(

        1,

        1,

        32,

        32,

    )

    valid_mask = torch.ones_like(

        target,

        dtype=torch.bool,

    )

    correct_logits = torch.full_like(

        target,

        -20.0,

    )

    wrong_logits = torch.full_like(

        target,

        20.0,

    )

    criterion = create_loss(loss_name)

    correct_loss = criterion(

        correct_logits,

        target,

        valid_mask,

    )

    wrong_loss = criterion(

        wrong_logits,

        target,

        valid_mask,

    )

    assert torch.isfinite(correct_loss)

    assert torch.isfinite(wrong_loss)

    assert wrong_loss > correct_loss

    print(

        f"[OK] Background prediction loss: "

        f"{correct_loss.item():.6f}"

    )

    print(

        f"[OK] False positive prediction loss: "

        f"{wrong_loss.item():.6f}"

    )


# %% 01.12. Combined objective and background gradient verification

def verify_iou_components() -> None:
    """Verify the exact weighted objective and usable background gradients."""

    logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, :, :2, :] = 1.0
    valid = torch.ones_like(logits, dtype=torch.bool)

    criterion = create_loss("bce_iou")
    result = criterion.forward_components(logits, target, valid)

    # Eight burned and eight unburned pixels, probabilities all 0.5.
    expected_iou = 1.0 - (4.0 + LOSS_EPSILON) / (12.0 + LOSS_EPSILON)

    torch.testing.assert_close(
        result["iou_loss"], torch.tensor(expected_iou)
    )
    torch.testing.assert_close(
        result["loss"],
        BCE_WEIGHT * result["bce_loss"] + IOU_WEIGHT * result["iou_loss"],
    )

    background_logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
    background = torch.zeros_like(background_logits)
    loss = criterion(background_logits, background, valid)
    loss.backward()

    # Positive gradients lower logits during gradient descent.
    assert (background_logits.grad > 0).all()
    print("[OK] Soft IoU formula and BCE + IoU background gradients.")


# %% 01.13. Main verification workflow

def verify_losses() -> None:
    """Verify the official masked BCE + soft IoU objective."""

    torch.manual_seed(42)
    torch.set_num_threads(4)

    print("=" * 75)
    print("ASPRS 2026 GEOCHALLENGE")
    print("STEP 06: MASKED SEGMENTATION LOSS")
    print("=" * 75)
    print(f"[INFO] Configured loss: {LOSS_NAME}")
    print(f"[INFO] BCE weight: {BCE_WEIGHT}")
    print(f"[INFO] IoU weight: {IOU_WEIGHT}")

    print("\n[VERIFYING bce_iou]")
    verify_standard_loss()
    verify_mask_invariance()
    verify_empty_mask()
    verify_perfect_prediction()
    verify_wrong_prediction()
    verify_background_patch()

    verify_iou_components()

    print("\n" + "=" * 75)
    print("[OK] All loss verification tests passed.")
    print("=" * 75)


# %% 02. Command line arguments

def parse_args() -> argparse.Namespace:
    """Parse training execution arguments."""

    parser = argparse.ArgumentParser(

        description=(
            "ASPRS 2026 GeoChallenge "
            "fire segmentation training"
        )

    )

    parser.add_argument(

        "--model",

        type=str,

        choices=[*MODEL_NAMES, "all"],

        default="burntnet",

    )

    parser.add_argument(

        "--experiment",

        type=str,

        choices=("T0", "all"),

        default="T0",

    )

    parser.add_argument(

        "--gpu",

        type=int,

        default=0,

        help="Visible CUDA device index.",

    )

    parser.add_argument(

        "--cpu",

        action="store_true",

        help="Force CPU execution.",

    )

    parser.add_argument(

        "--epochs",

        type=int,

        default=NUM_EPOCHS,

    )

    parser.add_argument(

        "--batch-size",

        type=int,

        default=None,
        help="Override model-specific batch size.",

    )

    parser.add_argument(

        "--workers",

        type=int,

        default=NUM_WORKERS,

    )

    parser.add_argument(

        "--resume",

        action="store_true",

    )

    parser.add_argument(

        "--overwrite",

        action="store_true",

        help="Allow replacement of an existing training run.",

    )

    parser.add_argument(

        "--smoke-test",

        action="store_true",

        help="Verify training using a few batches.",

    )

    parser.add_argument(
        "--verify-losses",
        action="store_true",
        help="Run CPU loss and gradient tests without training.",
    )

    args = parser.parse_args()

    if args.epochs < 1:

        parser.error("--epochs must be positive.")

    if args.batch_size is not None and args.batch_size < 1:

        parser.error("--batch-size must be positive.")

    if args.workers < 0:

        parser.error("--workers cannot be negative.")

    if args.resume and args.overwrite:

        parser.error(
            "--resume and --overwrite cannot be combined."
        )

    if args.smoke_test and args.resume:

        parser.error(
            "Smoke tests cannot resume production training."
        )

    return args


# %% 03. Reproducibility

def set_random_seed(
    seed: int = RANDOM_SEED,
) -> None:
    """Initialize reproducible random states."""

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    # NOTE: Benchmark is disabled for reproducibility.

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True


# %% 04. Device configuration

def select_device(
    gpu_index: int,
    force_cpu: bool = False,
) -> torch.device:
    """
    Select and verify the requested computation device.

    """

    if force_cpu:

        print("[INFO] CPU execution requested.")

        return torch.device("cpu")

    if not torch.cuda.is_available():

        raise RuntimeError(

            "CUDA is unavailable. "

            "Check GPU allocation or use --cpu."

        )

    device_count = torch.cuda.device_count()

    if not 0 <= gpu_index < device_count:

        raise ValueError(

            f"GPU index {gpu_index} is unavailable. "

            f"Visible devices: {device_count}"

        )

    device = torch.device(
        f"cuda:{gpu_index}"
    )

    try:

        torch.cuda.set_device(device)

        # IMPORTANT: Verify real GPU allocation.

        test_tensor = torch.zeros(

            (2, 2),

            device=device,

        )

        test_tensor += 1

        torch.cuda.synchronize(device)

        del test_tensor

    except RuntimeError as error:

        raise RuntimeError(

            f"Unable to access {device}. "

            "Check cluster GPU permissions and allocation."

        ) from error

    properties = torch.cuda.get_device_properties(
        device
    )

    print(
        f"[OK] Device: {device}"
    )

    print(
        f"[INFO] GPU: {properties.name}"
    )

    print(

        f"[INFO] GPU memory: "

        f"{properties.total_memory / 1024**3:.2f} GiB"

    )

    print(

        f"[INFO] CUDA_VISIBLE_DEVICES: "

        f"{os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}"

    )

    return device


# %% 05. Output directory management

def prepare_output_paths(
    model_name: str,
    experiment: str,
    smoke_test: bool = False,
) -> dict[str, Path]:
    """Create independent experimental output paths."""

    model_root = MODEL_DIR

    history_root = HISTORY_DIR

    log_root = LOG_DIR

    # IMPORTANT: Smoke tests must not overwrite
    #            production training outputs.

    if smoke_test:

        model_root = MODEL_DIR / "smoke_test"

        history_root = HISTORY_DIR / "smoke_test"

        log_root = LOG_DIR / "smoke_test"

    model_path = (

        model_root

        / model_name

        / experiment

    )

    history_path = (

        history_root

        / model_name

        / experiment

    )

    for directory in (

        model_path,

        history_path,

        log_root,

    ):

        directory.mkdir(

            parents=True,

            exist_ok=True,

        )

    return {

        "model_dir": model_path,

        "history_dir": history_path,

        "best_checkpoint": (
            model_path / "best_model.pth"
        ),

        "last_checkpoint": (
            model_path / "last_checkpoint.pth"
        ),

        "history_csv": (
            history_path / "training_history.csv"
        ),

        "summary_csv": (
            history_path / "training_summary.csv"
        ),

        "log_file": (

            log_root

            / f"{model_name}_{experiment}.log"

        ),

    }


# %% 06. Logging configuration

def create_logger(
    model_name: str,
    experiment: str,
    log_path: Path,
    resume: bool = False,
) -> logging.Logger:
    """Create independent training logs."""

    logger = logging.getLogger(

        f"{model_name}_{experiment}"

    )

    logger.setLevel(
        logging.INFO
    )

    logger.propagate = False

    for handler in list(logger.handlers):

        handler.close()

        logger.removeHandler(handler)

    formatter = logging.Formatter(

        "%(asctime)s | %(levelname)s | %(message)s",

        datefmt="%Y-%m-%d %H:%M:%S",

    )

    file_handler = logging.FileHandler(

        log_path,

        mode="a" if resume else "w",

        encoding="utf-8",

    )

    file_handler.setFormatter(
        formatter
    )

    console_handler = logging.StreamHandler()

    console_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        file_handler
    )

    logger.addHandler(
        console_handler
    )

    return logger


# %% 07. Filter invalid samples

def filter_valid_samples(
    batch: dict,
    device: torch.device,
) -> tuple | None:
    """
    Remove samples containing no valid observations.

    """

    valid_mask = batch["valid_mask"]

    usable_samples = (

        valid_mask

        .flatten(start_dim=1)

        .any(dim=1)

    )

    if not usable_samples.any().item():

        return None

    non_blocking = (
        device.type == "cuda"
    )

    images = batch["image"][
        usable_samples
    ].to(

        device,

        non_blocking=non_blocking,

    )

    labels = batch["label"][
        usable_samples
    ].to(

        device,

        non_blocking=non_blocking,

    )

    masks = valid_mask[
        usable_samples
    ].to(

        device,

        non_blocking=non_blocking,

    )

    removed_samples = int(

        (~usable_samples).sum().item()

    )

    return (

        images,

        labels,

        masks,

        removed_samples,

    )


# %% 08. Singleton BatchNorm handling

@contextmanager
def singleton_batchnorm_context(
    model: nn.Module,
    batch_size: int,
):
    """
    Temporarily use running BatchNorm statistics
    when only one training sample remains.

    """

    changed_modules = []

    if batch_size == 1:

        for module in model.modules():

            if isinstance(

                module,

                nn.modules.batchnorm._BatchNorm,

            ) and module.training:

                changed_modules.append(module)

                module.eval()

    try:

        yield

    finally:

        for module in changed_modules:

            module.train()


# %% 09. Optimizer and scheduler

def resolve_training_settings(model_name: str, batch_size: int | None = None) -> dict:
    """Resolve model defaults and explicit CLI overrides."""
    settings = {
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "use_amp": USE_AMP,
    }
    settings.update(MODEL_TRAINING_OVERRIDES.get(model_name, {}))
    if batch_size is not None:
        settings["batch_size"] = batch_size
    return settings


def create_optimizer(
    model: nn.Module,
    model_name: str,
    settings: dict,
) -> torch.optim.Optimizer:
    """Optimize trainable parameters; use a separate LR for an unfrozen encoder."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters.")
    groups = trainable
    if model_name == "prithvi":
        encoder = [p for p in model.model.encoder.parameters() if p.requires_grad]
        encoder_ids = {id(p) for p in encoder}
        other = [p for p in trainable if id(p) not in encoder_ids]
        groups = []
        if other:
            groups.append({"params": other, "lr": settings["learning_rate"]})
        if encoder:
            groups.append({"params": encoder, "lr": PRITHVI_ENCODER_LEARNING_RATE})
    return torch.optim.AdamW(
        groups, lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )


def checkpoint_settings(model_name: str, settings: dict) -> dict:
    """Preserve official checkpoint settings and record the Prithvi policy."""
    result = {
        "learning_rate": settings["learning_rate"],
        "weight_decay": settings["weight_decay"],
        "loss_name": LOSS_NAME,
        "bce_weight": BCE_WEIGHT,
        "threshold": PREDICTION_THRESHOLD,
        "primary_metric": PRIMARY_METRIC,
        "random_seed": RANDOM_SEED,
    }
    result["iou_weight"] = IOU_WEIGHT
    if model_name == "prithvi":
        result.update({
            "batch_size": settings["batch_size"],
            "use_amp": settings["use_amp"],
            "freeze_encoder": PRITHVI_FREEZE_ENCODER,
            "train_decoder": PRITHVI_TRAIN_DECODER,
            "train_head": PRITHVI_TRAIN_HEAD,
            "unfreeze_last_n_blocks": PRITHVI_UNFREEZE_LAST_N_BLOCKS,
            "encoder_learning_rate": PRITHVI_ENCODER_LEARNING_RATE,
        })
    return result


def create_scheduler(
    optimizer: torch.optim.Optimizer,
):
    """Create the validation IoU scheduler."""

    if not USE_LR_SCHEDULER:

        return None

    return torch.optim.lr_scheduler.ReduceLROnPlateau(

        optimizer,

        mode="max",

        factor=SCHEDULER_FACTOR,

        patience=SCHEDULER_PATIENCE,

        min_lr=MIN_LEARNING_RATE,

    )


# %% 10. Loss component accumulation

class LossAccumulator:
    """
    Accumulate the actual optimized loss and active loss components.

    """

    def __init__(self) -> None:
        self.keys = ("loss", "bce_loss", "iou_loss")
        self.sums = dict.fromkeys(self.keys, 0.0)
        self.valid_pixels = 0

    def update(self, components: dict, valid_pixels: int) -> None:
        if valid_pixels <= 0:
            return
        for key in self.keys:
            self.sums[key] += components[key].detach().item() * valid_pixels
        self.valid_pixels += valid_pixels

    def compute(self) -> dict[str, float]:
        if self.valid_pixels == 0:
            return dict.fromkeys(self.keys, float("nan"))
        return {
            key: value / self.valid_pixels
            for key, value in self.sums.items()
        }


# %% 11. Train one epoch

def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    amp_enabled: bool,
    max_batches: int | None = None,
) -> dict:
    """Execute one training epoch."""

    model.train()
    optimizer_steps = 0
    skipped_optimizer_steps = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    metrics = SegmentationMetrics()

    losses = LossAccumulator()

    skipped_batches = 0

    skipped_samples = 0

    singleton_batches = 0

    processed_batches = 0

    start_time = time.perf_counter()

    progress = tqdm(

        dataloader,

        total=(

            min(len(dataloader), max_batches)

            if max_batches is not None

            else len(dataloader)

        ),

        desc=f"Train {epoch:02d}/{total_epochs:02d}",

        unit="batch",

        dynamic_ncols=True,

        leave=False,

    )

    for batch_index, batch in enumerate(progress):

        if (

            max_batches is not None

            and batch_index >= max_batches

        ):

            break

        filtered = filter_valid_samples(

            batch,

            device,

        )

        if filtered is None:

            skipped_batches += 1

            skipped_samples += batch["image"].shape[0]

            continue

        images, labels, masks, removed = filtered

        skipped_samples += removed

        if images.shape[0] == 1:

            singleton_batches += 1

        optimizer.zero_grad(

            set_to_none=True

        )

        # %% Forward propagation

        with singleton_batchnorm_context(

            model,

            images.shape[0],

        ):

            with torch.autocast(

                device_type=device.type,

                dtype=torch.float16,

                enabled=amp_enabled,

            ):

                logits = model(images)

            # NOTE: Loss calculations use Float32.

            components = criterion.forward_components(

                logits.float(),

                labels,

                masks,

            )

            loss = components["loss"]

        if not torch.isfinite(loss).item():

            raise FloatingPointError(

                f"Nonfinite training loss at "

                f"epoch {epoch}, batch {batch_index}."

            )

        # %% Backpropagation

        scaler.scale(
            loss
        ).backward()

        if USE_GRADIENT_CLIPPING:

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=MAX_GRAD_NORM,

            )

        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            skipped_optimizer_steps += 1
        else:
            optimizer_steps += 1

        # %% Accumulate statistics

        valid_pixels = int(
            masks.sum().item()
        )

        losses.update(

            components,

            valid_pixels,

        )

        metrics.update(

            logits.detach(),

            labels,

            masks,

        )

        processed_batches += 1

        # NOTE: These metrics represent predictions
        #       collected during model optimization.

        running_metrics = metrics.compute()

        progress.set_postfix({

            "loss": f"{loss.item():.4f}",

            "IoU": f"{running_metrics['iou']:.4f}",

            "F1": f"{running_metrics['f1']:.4f}",

        })

    progress.close()

    if processed_batches == 0:

        raise RuntimeError(

            "No usable training batches were processed."

        )

    if optimizer_steps == 0:
        raise RuntimeError("No successful optimizer updates in training epoch.")

    results = losses.compute()
    results["optimizer_steps"] = optimizer_steps
    results["skipped_optimizer_steps"] = skipped_optimizer_steps
    results["peak_gpu_memory_gib"] = (
        torch.cuda.max_memory_allocated(device) / 1024**3
        if device.type == "cuda" else 0.0
    )

    results.update(
        metrics.compute()
    )

    results.update({

        "skipped_batches": skipped_batches,

        "skipped_samples": skipped_samples,

        "singleton_batches": singleton_batches,

        "processed_batches": processed_batches,

        "duration_seconds": (

            time.perf_counter()

            - start_time

        ),

    })

    return results


# %% 12. Validate one epoch

@torch.inference_mode()
def validate_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    amp_enabled: bool,
    max_batches: int | None = None,
) -> dict:
    """
    Evaluate the current model on validation data.

    """

    model.eval()

    metrics = SegmentationMetrics()

    losses = LossAccumulator()

    skipped_batches = 0

    skipped_samples = 0

    processed_batches = 0

    start_time = time.perf_counter()

    progress = tqdm(

        dataloader,

        total=(

            min(len(dataloader), max_batches)

            if max_batches is not None

            else len(dataloader)

        ),

        desc=f"Val   {epoch:02d}/{total_epochs:02d}",

        unit="batch",

        dynamic_ncols=True,

        leave=False,

    )

    for batch_index, batch in enumerate(progress):

        if (

            max_batches is not None

            and batch_index >= max_batches

        ):

            break

        filtered = filter_valid_samples(

            batch,

            device,

        )

        if filtered is None:

            skipped_batches += 1

            skipped_samples += batch["image"].shape[0]

            continue

        images, labels, masks, removed = filtered

        skipped_samples += removed

        with torch.autocast(

            device_type=device.type,

            dtype=torch.float16,

            enabled=amp_enabled,

        ):

            logits = model(images)

        components = criterion.forward_components(

            logits.float(),

            labels,

            masks,

        )

        loss = components["loss"]

        if not torch.isfinite(loss).item():

            raise FloatingPointError(

                f"Nonfinite validation loss at "

                f"epoch {epoch}, batch {batch_index}."

            )

        valid_pixels = int(
            masks.sum().item()
        )

        losses.update(

            components,

            valid_pixels,

        )

        metrics.update(

            logits,

            labels,

            masks,

        )

        processed_batches += 1

        running_metrics = metrics.compute()

        progress.set_postfix({

            "loss": f"{loss.item():.4f}",

            "IoU": f"{running_metrics['iou']:.4f}",

            "F1": f"{running_metrics['f1']:.4f}",

        })

    progress.close()

    if processed_batches == 0:

        raise RuntimeError(

            "No usable validation batches were processed."

        )

    results = losses.compute()

    results.update(
        metrics.compute()
    )

    results.update({

        "skipped_batches": skipped_batches,

        "skipped_samples": skipped_samples,

        "processed_batches": processed_batches,

        "duration_seconds": (

            time.perf_counter()

            - start_time

        ),

    })

    return results


# %% 13. Checkpoint management

def save_checkpoint(
    checkpoint: dict,
    path: Path,
) -> None:
    """
    Save checkpoint using an atomic replacement.

    NOTE: This reduces the risk of corrupting
          existing checkpoints during interruption.
    """

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(

        checkpoint,

        temporary_path,

    )

    temporary_path.replace(path)


def build_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    model_name: str,
    experiment: str,
    epoch: int,
    best_iou: float,
    best_epoch: int,
    epochs_without_improvement: int,
    history: list[dict],
    train_loader,
    settings: dict,
) -> dict:
    """Construct a recoverable training checkpoint."""

    return {

        "model_name": model_name,

        "experiment": experiment,

        "run_name": RUN_NAME,

        "epoch": epoch,

        "best_iou": best_iou,

        "best_epoch": best_epoch,

        "epochs_without_improvement": (
            epochs_without_improvement
        ),

        "model_state_dict": (
            model.state_dict()
        ),

        "optimizer_state_dict": (
            optimizer.state_dict()
        ),

        "scheduler_state_dict": (

            scheduler.state_dict()

            if scheduler is not None

            else None

        ),

        "scaler_state_dict": (
            scaler.state_dict()
        ),

        "history": history,

        "random_state": (
            random.getstate()
        ),

        "numpy_random_state": (
            np.random.get_state()
        ),

        "torch_random_state": (
            torch.get_rng_state()
        ),

        "cuda_random_state": (

            torch.cuda.get_rng_state_all()

            if next(model.parameters()).is_cuda

            else None

        ),

        "loader_generator_state": (

            train_loader.generator.get_state()

            if train_loader.generator is not None

            else None

        ),

        "settings": checkpoint_settings(model_name, settings),

    }


# %% 14. Resume training

def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    model_name: str,
    experiment: str,
    train_loader,
    device: torch.device,
    settings: dict,
) -> dict:
    """
    Restore model and training state.

    IMPORTANT: Load only checkpoints generated by
               this project.
    """

    if not path.is_file():

        raise FileNotFoundError(path)

    checkpoint = torch.load(

        path,

        map_location="cpu",

        weights_only=False,

    )

    if checkpoint["model_name"] != model_name:

        raise ValueError(

            "Checkpoint model architecture mismatch."

        )

    if checkpoint["experiment"] != experiment:

        raise ValueError(

            "Checkpoint experiment mismatch."

        )

    if checkpoint["run_name"] != RUN_NAME:

        raise ValueError(

            "Checkpoint dataset run mismatch."

        )

    expected_settings = checkpoint_settings(model_name, settings)

    if checkpoint["settings"] != expected_settings:

        raise ValueError(

            "Training settings differ from checkpoint."

        )

    model.load_state_dict(

        checkpoint["model_state_dict"]

    )

    optimizer.load_state_dict(

        checkpoint["optimizer_state_dict"]

    )

    if (

        scheduler is not None

        and checkpoint["scheduler_state_dict"] is not None

    ):

        scheduler.load_state_dict(

            checkpoint["scheduler_state_dict"]

        )

    if checkpoint["scaler_state_dict"]:

        scaler.load_state_dict(

            checkpoint["scaler_state_dict"]

        )

    random.setstate(

        checkpoint["random_state"]

    )

    np.random.set_state(

        checkpoint["numpy_random_state"]

    )

    torch.set_rng_state(

        checkpoint["torch_random_state"]

    )

    cuda_state = checkpoint["cuda_random_state"]

    if (

        device.type == "cuda"

        and cuda_state is not None

        and len(cuda_state) == torch.cuda.device_count()

    ):

        torch.cuda.set_rng_state_all(cuda_state)

    loader_state = checkpoint.get(

        "loader_generator_state"

    )

    if (

        loader_state is not None

        and train_loader.generator is not None

    ):

        train_loader.generator.set_state(

            loader_state

        )

    return checkpoint


# %% 15. Export training history

def export_history(
    history: list[dict],
    path: Path,
) -> None:
    """Export epoch statistics as UTF-8 CSV."""

    temporary_path = path.with_suffix(
        ".csv.tmp"
    )

    pd.DataFrame(history).to_csv(

        temporary_path,

        index=False,

        encoding="utf-8",

    )

    temporary_path.replace(path)


# %% 16. Plot training curves

def plot_training_history(
    history: list[dict],
    output_dir: Path,
    model_name: str,
    experiment: str,
) -> None:
    """Generate individual training history figures."""

    if not history:

        return

    df = pd.DataFrame(history)

    plot_settings = (

        ("loss", "BCE + Soft IoU Loss"),

        ("bce_loss", "BCE Loss"),

        ("iou_loss", "Soft IoU Loss"),

        ("iou", "Intersection over Union"),

        ("f1", "F1 Score"),

        ("precision", "Precision"),

        ("recall", "Recall"),

    )

    for metric, ylabel in plot_settings:

        train_column = f"train_{metric}"

        val_column = f"val_{metric}"

        if (

            train_column not in df.columns

            or val_column not in df.columns

        ):

            continue

        fig, ax = plt.subplots(

            figsize=(8, 5),

        )

        ax.plot(

            df["epoch"],

            df[train_column],

            label="Training",

            linewidth=2,

        )

        ax.plot(

            df["epoch"],

            df[val_column],

            label="Validation",

            linewidth=2,

        )

        ax.set_xlabel("Epoch")

        ax.set_ylabel(ylabel)

        ax.set_title(

            f"{model_name.upper()} | {experiment}"

        )

        ax.grid(

            alpha=0.25,

        )

        ax.legend()

        if metric in (

            "iou",

            "f1",

            "precision",

            "recall",

        ):

            ax.set_ylim(0, 1)

        fig.tight_layout()

        fig.savefig(

            output_dir / f"{metric}_curve.png",

            dpi=200,

            bbox_inches="tight",

        )

        plt.close(fig)

    # %% Learning rate curve

    fig, ax = plt.subplots(

        figsize=(8, 5),

    )

    ax.plot(

        df["epoch"],

        df["learning_rate"],

        linewidth=2,

    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Learning Rate")

    ax.set_yscale("log")

    ax.set_title(

        f"{model_name.upper()} | {experiment}"

    )

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        output_dir / "learning_rate_curve.png",

        dpi=200,

        bbox_inches="tight",

    )

    plt.close(fig)


# %% 17. Train one experimental configuration

def train_experiment(
    model_name: str,
    experiment: str,
    indices: dict,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    """
    Execute one independent training experiment.

    """

    if model_name not in MODEL_NAMES or experiment != "T0":
        raise ValueError(f"Unsupported configuration: {model_name} | {experiment}")
    if LOSS_NAME != "bce_iou":
        raise ValueError("Official training requires LOSS_NAME = 'bce_iou'.")
    settings = resolve_training_settings(model_name, args.batch_size)
    batch_size = settings["batch_size"]
    set_random_seed()

    paths = prepare_output_paths(

        model_name,

        experiment,

        smoke_test=args.smoke_test,

    )

    # IMPORTANT: Protect existing training results.

    if not args.resume:

        existing_outputs = [

            path

            for path in (

                paths["best_checkpoint"],

                paths["last_checkpoint"],

                paths["history_csv"],

            )

            if path.exists()

        ]

        if existing_outputs and not args.overwrite:

            raise FileExistsError(

                "Training outputs already exist. "

                "Use --resume or --overwrite."

            )

        if args.overwrite:

            for path in existing_outputs:

                path.unlink()

    logger = create_logger(

        model_name,

        experiment,

        paths["log_file"],

        resume=args.resume,

    )

    logger.info("=" * 70)

    logger.info(

        "Model: %s | Experiment: %s",

        model_name,

        experiment,

    )

    logger.info(

        "Run: %s | Device: %s",

        RUN_NAME,

        device,

    )

    # %% Initialize DataLoaders

    loaders = create_dataloaders(

        experiment=experiment,

        num_workers=args.workers,

        batch_size=batch_size,

        indices=indices,

    )

    train_loader = loaders["train"]

    val_loader = loaders["val"]


    logger.info(

        "Training patches: %s",

        len(train_loader.dataset),

    )

    logger.info(

        "Validation patches: %s",

        len(val_loader.dataset),

    )

    logger.info(

        "Batch size: %s",

        batch_size,

    )

    logger.info(

        "DataLoader workers: %s",

        args.workers,

    )

    # %% Initialize model

    model = create_model(

        model_name,

        experiment,

    )

    model = model.to(device)

    logger.info(

        "Model parameters: %s",

        count_parameters(model),

    )

    # %% Initialize optimization components

    criterion = create_loss(

        loss_name=LOSS_NAME,

    ).to(device)

    if not hasattr(

        criterion,

        "forward_components",

    ):

        raise TypeError(

            "Training requires a loss with forward_components()."

        )

    logger.info("Loss objective: %s", LOSS_NAME)

    optimizer = create_optimizer(model, model_name, settings)

    logger.info("Optimizer learning rates: %s", [g["lr"] for g in optimizer.param_groups])
    scheduler = create_scheduler(optimizer)

    amp_enabled = (

        settings["use_amp"]

        and device.type == "cuda"

    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=amp_enabled,

    )

    logger.info(

        "AMP enabled: %s",

        amp_enabled,

    )

    # %% Initialize training state

    start_epoch = 1

    best_iou = -float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    if args.resume:

        checkpoint = load_checkpoint(

            path=paths["last_checkpoint"],

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            scaler=scaler,

            model_name=model_name,

            experiment=experiment,

            train_loader=train_loader,

            settings=settings,

            device=device,

        )

        start_epoch = checkpoint["epoch"] + 1

        best_iou = checkpoint["best_iou"]

        best_epoch = checkpoint["best_epoch"]

        epochs_without_improvement = checkpoint[

            "epochs_without_improvement"

        ]

        history = checkpoint["history"]
        del checkpoint

        logger.info(

            "Resuming at epoch %s",

            start_epoch,

        )

        logger.info(

            "Previous best IoU: %.6f",

            best_iou,

        )

    total_epochs = (

        1

        if args.smoke_test

        else args.epochs

    )

    max_batches = (

        3

        if args.smoke_test

        else None

    )

    training_start = time.perf_counter()

    stop_reason = "maximum_epochs"

    # %% Main training loop

    for epoch in range(

        start_epoch,

        total_epochs + 1,

    ):

        logger.info(

            "Epoch %s/%s",

            epoch,

            total_epochs,

        )

        current_lr = optimizer.param_groups[0]["lr"]

        # %% Training

        train_results = train_one_epoch(

            model=model,

            dataloader=train_loader,

            criterion=criterion,

            optimizer=optimizer,

            scaler=scaler,

            device=device,

            epoch=epoch,

            total_epochs=total_epochs,

            amp_enabled=amp_enabled,

            max_batches=max_batches,

        )

        logger.info("Optimizer updates: %s | AMP skipped: %s | Peak GPU memory: %.3f GiB",
                    train_results["optimizer_steps"], train_results["skipped_optimizer_steps"],
                    train_results["peak_gpu_memory_gib"])

        # %% Validation

        val_results = validate_one_epoch(

            model=model,

            dataloader=val_loader,

            criterion=criterion,

            device=device,

            epoch=epoch,

            total_epochs=total_epochs,

            amp_enabled=amp_enabled,

            max_batches=max_batches,

        )

        val_iou = float(

            val_results["iou"]

        )

        if not math.isfinite(val_iou):

            if args.smoke_test:

                logger.warning(

                    "Smoke test validation IoU is undefined."

                )

            else:

                raise RuntimeError(

                    "Validation IoU is undefined."

                )

        # %% Learning rate scheduling

        if (

            scheduler is not None

            and math.isfinite(val_iou)

        ):

            scheduler.step(val_iou)

        next_lr = optimizer.param_groups[0]["lr"]

        # %% Determine checkpoint improvement

        improved = (

            math.isfinite(val_iou)

            and val_iou > best_iou

        )

        significant_improvement = (

            math.isfinite(val_iou)

            and val_iou > (

                best_iou

                + EARLY_STOPPING_MIN_DELTA

            )

        )

        if improved:

            best_iou = val_iou

            best_epoch = epoch

        if significant_improvement:

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        # %% Record epoch statistics

        row = {

            "epoch": epoch,

            "model": model_name,

            "experiment": experiment,

            "learning_rate": current_lr,

            "next_learning_rate": next_lr,

            "best_val_iou": best_iou,

            "best_epoch": best_epoch,

            "epochs_without_improvement": (
                epochs_without_improvement
            ),

            **{

                f"train_{key}": value

                for key, value in train_results.items()

            },

            **{

                f"val_{key}": value

                for key, value in val_results.items()

            },

        }

        history.append(row)

        # %% Save checkpoints

        checkpoint = build_checkpoint(

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            scaler=scaler,

            model_name=model_name,

            experiment=experiment,

            epoch=epoch,

            best_iou=best_iou,

            best_epoch=best_epoch,

            epochs_without_improvement=(
                epochs_without_improvement
            ),

            history=history,

            train_loader=train_loader,

            settings=settings,

        )

        if improved:

            save_checkpoint(

                checkpoint,

                paths["best_checkpoint"],

            )

            logger.info(

                "[BEST] Validation IoU: %.6f",

                best_iou,

            )

        if SAVE_LAST_CHECKPOINT:

            save_checkpoint(

                checkpoint,

                paths["last_checkpoint"],

            )

        del checkpoint

        export_history(

            history,

            paths["history_csv"],

        )

        # %% Epoch summary

        logger.info(

            "Train Loss: %.6f | Val Loss: %.6f",

            train_results["loss"],

            val_results["loss"],

        )

        logger.info(

            "Train %s",

            format_metrics(train_results),

        )

        logger.info(

            "Val   %s",

            format_metrics(val_results),

        )

        logger.info(

            "Train skipped samples: %s | "

            "Singleton batches: %s",

            train_results["skipped_samples"],

            train_results["singleton_batches"],

        )

        logger.info(

            "Learning rate: %.8f -> %.8f",

            current_lr,

            next_lr,

        )

        logger.info(

            "Epoch duration: %.2f minutes",

            (

                train_results["duration_seconds"]

                + val_results["duration_seconds"]

            ) / 60,

        )

        # %% Early stopping

        if (

            USE_EARLY_STOPPING

            and not args.smoke_test

            and epochs_without_improvement

            >= EARLY_STOPPING_PATIENCE

        ):

            stop_reason = "early_stopping"

            logger.info(

                "Early stopping at epoch %s",

                epoch,

            )

            break

    # %% Export final training figures

    plot_training_history(

        history,

        paths["history_dir"],

        model_name,

        experiment,

    )

    # %% Final experiment summary

    summary = {

        "model": model_name,

        "experiment": experiment,

        "run_name": RUN_NAME,

        "parameters": count_parameters(model),

        "best_epoch": best_epoch,

        "best_val_iou": best_iou,

        "completed_epochs": (

            history[-1]["epoch"]

            if history

            else 0

        ),

        "training_patches": (
            len(train_loader.dataset)
        ),

        "validation_patches": (
            len(val_loader.dataset)
        ),

        "batch_size": batch_size,

        "stop_reason": (

            "smoke_test"

            if args.smoke_test

            else stop_reason

        ),

        "session_duration_minutes": (

            time.perf_counter()

            - training_start

        ) / 60,

        "device": str(device),

        "amp_enabled": amp_enabled,

        "best_checkpoint": str(

            paths["best_checkpoint"]

        ),

        "checkpoint_exists": (

            paths["best_checkpoint"].is_file()

        ),

    }

    if best_epoch > 0:

        best_row = next(

            row

            for row in history

            if row["epoch"] == best_epoch

        )

        for metric in (

            "iou",

            "f1",

            "precision",

            "recall",

            "accuracy",

            "specificity",

        ):

            summary[f"best_val_{metric}"] = (

                best_row[f"val_{metric}"]

            )

    pd.DataFrame([summary]).to_csv(

        paths["summary_csv"],

        index=False,

        encoding="utf-8",

    )

    logger.info("=" * 70)

    logger.info(

        "Best validation IoU: %.6f",

        best_iou,

    )

    logger.info(

        "Best epoch: %s",

        best_epoch,

    )

    logger.info(

        "Training completed: %s",

        stop_reason,

    )

    logger.info("=" * 70)

    # %% Release resources

    for loader in loaders.values():

        loader.dataset.close()

    del train_loader

    del val_loader

    del loaders

    del model

    del optimizer

    del criterion

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()

    for handler in list(logger.handlers):

        handler.close()

        logger.removeHandler(handler)

    return summary


# %% 18. Main workflow

def select_configurations(model: str, experiment: str) -> list[tuple[str, str]]:
    """Select the requested T0 model configurations.

    NOTE: Keep --experiment all as a compatible alias for T0.
    """
    if experiment not in ("T0", "all"):
        raise ValueError(f"Unsupported experiment: {experiment}. Expected T0.")
    if model != "all" and model not in MODEL_NAMES:
        raise ValueError(f"Unknown architecture: {model}")
    names = MODEL_NAMES if model == "all" else (model,)
    return [(name, "T0") for name in names]


def main() -> None:
    """Execute selected training configurations."""

    args = parse_args()
    if LOSS_NAME != "bce_iou":
        raise ValueError("Official training requires LOSS_NAME = 'bce_iou'.")
    if args.verify_losses:
        verify_losses()
        return
    configurations = select_configurations(args.model, args.experiment)

    validate_settings()

    torch.set_num_threads(4)

    set_random_seed()

    print("=" * 75)

    print("ASPRS 2026 GEOCHALLENGE")

    print("STEP 08: MODEL TRAINING")

    print("=" * 75)

    print(f"[INFO] Run: {RUN_NAME}")

    print(f"[INFO] Model: {args.model}")

    print("[INFO] Experiment: T0")

    print(f"[INFO] Epochs: {args.epochs}")

    print(f"[INFO] Batch size override: {args.batch_size if args.batch_size is not None else 'model default'}")

    print(f"[INFO] Workers: {args.workers}")

    print(f"[INFO] Resume: {args.resume}")

    print(f"[INFO] Smoke test: {args.smoke_test}")

    # %% Verify device

    device = select_device(

        gpu_index=args.gpu,

        force_cpu=args.cpu,

    )

    # %% Prepare dataset inventory once

    print("\n[DATASET PREPARATION]")

    pairs, indices, references = (

        prepare_dataset_indices()

    )

    del pairs

    del references

    # %% Select experimental configurations

    total_runs = len(configurations)

    print(

        f"[INFO] Selected configurations: "

        f"{total_runs}"

    )

    summaries = []

    run_number = 0

    # %% Execute independent experiments

    for model_name, experiment in configurations:

        run_number += 1

        print("\n" + "=" * 75)

        print(

            f"[RUN {run_number}/{total_runs}] "

            f"{model_name} | {experiment}"

        )

        summary = train_experiment(

            model_name=model_name,

            experiment=experiment,

            indices=indices,

            device=device,

            args=args,

        )

        summaries.append(summary)


    # %% Export session summary

    output_dir = (

        HISTORY_DIR / "smoke_test"

        if args.smoke_test

        else HISTORY_DIR

    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True,

    )

    timestamp = datetime.now().strftime(

        "%Y%m%d_%H%M%S"

    )

    summary_path = (

        output_dir

        / f"training_session_{timestamp}.csv"

    )

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(

        summary_path,

        index=False,

        encoding="utf-8",

    )

    print("\n[TRAINING SESSION SUMMARY]")

    print(

        summary_df[

            [

                "model",

                "experiment",

                "best_epoch",

                "best_val_iou",

                "completed_epochs",

                "stop_reason",

            ]

        ].to_string(index=False)

    )

    print(

        f"\n[OK] Training summary: {summary_path}"

    )

    print("=" * 75)


# %% 19. Main execution

if __name__ == "__main__":

    main()