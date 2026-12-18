# -*- coding: utf-8 -*-
"""
ASPRS 2026 GeoChallenge - Burnmakers
Module: evaluate.py

Evaluate validation-selected T0 checkpoints on nonoverlapping patches
from the independent official 10 m test set. Pixel references are rasterized
from original MTBS polygons. Invalid observations and padding are excluded.

"""

# %% 01. Imports
import argparse
import gc
import math
import time
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import geopandas as gpd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as cfg
from dataset import (FireDataset, ReferenceStore, build_patch_index,
                     discover_pairs, seed_worker, normalize_event_id)
from metrics import calculate_metrics
from models import create_model, count_parameters


# %% 02. Command line and configuration

def parse_args() -> argparse.Namespace:
    """Parse evaluation settings; preserve the configured threshold."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=[*cfg.MODEL_NAMES, "all"], default="all")
    p.add_argument("--experiment", choices=("T0", "all"), default="T0")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    p.add_argument("--workers", type=int, default=cfg.NUM_WORKERS)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--smoke-test", action="store_true",
                   help="Evaluate first three batches only; separate outputs.")
    a = p.parse_args()
    if a.batch_size < 1 or a.workers < 0:
        p.error("Batch size must be positive; workers must be nonnegative.")
    return a


def select_configurations(model: str, experiment: str) -> list[tuple[str, str]]:
    """Return the selected T0 model configurations."""
    if experiment not in ("T0", "all"):
        raise ValueError(f"Unsupported experiment: {experiment}. Expected T0.")
    if model != "all" and model not in cfg.MODEL_NAMES:
        raise ValueError(f"Unknown architecture: {model}")
    names = cfg.MODEL_NAMES if model == "all" else (model,)
    return [(name, "T0") for name in names]


def select_device(args: argparse.Namespace) -> torch.device:
    """Use a visible CUDA device or explicitly requested CPU."""
    if args.cpu:
        return torch.device("cpu")
    if not torch.cuda.is_available() or not 0 <= args.gpu < torch.cuda.device_count():
        raise RuntimeError("Requested CUDA device unavailable. Use --cpu if intended.")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.zeros(1, device=device)
    return device


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a UTF-8 CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, encoding="utf-8")
    temp.replace(path)


# %% 03. Test inventory and checkpoints

def prepare_evaluation_inventory() -> list[dict]:
    """Discover existing splits, but build patch metadata only for the configured evaluation split."""
    cfg.validate_settings()
    pairs = discover_pairs()
    events = pairs[cfg.EVALUATION_SPLIT]
    references = ReferenceStore(required_event_ids={p["event_id"] for p in events})
    return build_patch_index(events, reference_store=references)


def checkpoint_path(model: str, experiment: str) -> Path:
    return cfg.MODEL_DIR / model / experiment / "best_model.pth"


def restore_model(model_name: str, experiment: str, device: torch.device):
    """Restore the full validation-selected model, without optimizer state use.

    Load trusted locally generated project checkpoints only, including their
    stored training metadata and RNG state.
    """
    path = checkpoint_path(model_name, experiment)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for key, expected in (("model_name", model_name), ("experiment", experiment),
                          ("run_name", cfg.RUN_NAME)):
        if checkpoint[key] != expected:
            raise ValueError(f"Checkpoint {key} mismatch: {path}")
    if checkpoint["epoch"] != checkpoint["best_epoch"]:
        raise ValueError(f"Not the validation-selected best epoch: {path}")
    if not math.isfinite(float(checkpoint["best_iou"])):
        raise ValueError(f"Nonfinite checkpoint validation IoU: {path}")
    settings = checkpoint["settings"]
    for key, expected in (("threshold", cfg.PREDICTION_THRESHOLD),
                          ("loss_name", "bce_iou"),
                          ("bce_weight", cfg.BCE_WEIGHT),
                          ("iou_weight", cfg.IOU_WEIGHT),
                          ("primary_metric", cfg.PRIMARY_METRIC)):
        if settings[key] != expected:
            raise ValueError(f"Checkpoint setting {key} differs from current config.")
    if model_name == "prithvi":
        for key, expected in (("freeze_encoder", cfg.PRITHVI_FREEZE_ENCODER),
                              ("train_decoder", cfg.PRITHVI_TRAIN_DECODER),
                              ("train_head", cfg.PRITHVI_TRAIN_HEAD),
                              ("unfreeze_last_n_blocks", cfg.PRITHVI_UNFREEZE_LAST_N_BLOCKS)):
            if settings[key] != expected:
                raise ValueError(f"Prithvi policy mismatch: {key}")
    model = create_model(model_name, experiment)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    meta = {"best_epoch": int(checkpoint["best_epoch"]),
            "best_val_iou": float(checkpoint["best_iou"]),
            "checkpoint": str(path), **count_parameters(model)}
    del checkpoint
    return model.to(device).eval(), meta


def make_loader(inventory: list[dict], experiment: str, args: argparse.Namespace,
                device: torch.device) -> DataLoader:
    """Build an unaugmented, nonshuffled evaluation loader."""
    dataset = FireDataset(inventory, experiment, cfg.EVALUATION_SPLIT, include_invalid_references=False)
    options = dict(dataset=dataset, batch_size=args.batch_size, shuffle=False,
                   num_workers=args.workers, pin_memory=cfg.PIN_MEMORY and device.type == "cuda",
                   drop_last=False, worker_init_fn=seed_worker,
                   generator=torch.Generator().manual_seed(cfg.RANDOM_SEED))
    if args.workers:
        options.update(multiprocessing_context="spawn", persistent_workers=False,
                       prefetch_factor=cfg.PREFETCH_FACTOR)
    return DataLoader(**options)


# %% 04. Masked statistics
@dataclass
class Counts:
    """Additive pixel counts and soft loss statistics, excluding padded pixels."""
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    scene_pixels: int = 0
    padded_pixels: int = 0
    patches: int = 0
    empty_patches: int = 0
    bce_sum: float = 0.0
    soft_intersection: float = 0.0
    soft_denominator: float = 0.0

    def add(self, other: "Counts") -> None:
        for field in fields(self):
            name = field.name
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def summary(self) -> dict:
        valid = self.tp + self.fp + self.tn + self.fn
        bce = self.bce_sum / valid if valid else float("nan")
        dice = (1 - (2 * self.soft_intersection + cfg.LOSS_EPSILON) /
                (self.soft_denominator + cfg.LOSS_EPSILON)) if valid else float("nan")
        iou_loss = (1 - (self.soft_intersection + cfg.LOSS_EPSILON) /
                    (self.soft_denominator - self.soft_intersection + cfg.LOSS_EPSILON)) if valid else float("nan")
        if cfg.LOSS_NAME != "bce_iou":
            raise ValueError("Official evaluation requires LOSS_NAME = 'bce_iou'.")
        loss = cfg.BCE_WEIGHT * bce + cfg.IOU_WEIGHT * iou_loss
        return {"tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
                **calculate_metrics(self.tp, self.fp, self.tn, self.fn),
                "valid_pixels": valid, "scene_pixels": self.scene_pixels,
                "ignored_pixels": self.scene_pixels - valid,
                "padded_pixels": self.padded_pixels,
                "valid_fraction": valid / self.scene_pixels if self.scene_pixels else float("nan"),
                "patches": self.patches, "empty_patches": self.empty_patches,
                "reference_burned_pixels": self.tp + self.fn,
                "predicted_burned_pixels": self.tp + self.fp,
                "bce_loss": bce, "dice_loss_global": dice,
                "iou_loss_global": iou_loss, "loss_name": cfg.LOSS_NAME,
                "loss_global": loss}


def patch_counts(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                 height: int, width: int) -> Counts:
    """Compute counts for one patch; use only the unpadded spatial footprint."""
    if logits.shape != target.shape or mask.shape != target.shape:
        raise ValueError("Prediction, target and validity mask shapes differ.")
    if not (0 < height <= target.shape[-2] and 0 < width <= target.shape[-1]):
        raise ValueError("Invalid unpadded patch dimensions.")
    c = Counts(scene_pixels=height * width, padded_pixels=target.numel() - height * width,
               patches=1)
    m = mask[..., :height, :width].bool()
    if int(mask.sum().item()) != int(m.sum().item()):
        raise ValueError("Padded pixels must be invalid.")
    z = logits[..., :height, :width][m].float()
    y = target[..., :height, :width][m].float()
    if z.numel() == 0:
        c.empty_patches = 1
        return c
    if not torch.isfinite(z).all().item() or not ((y == 0) | (y == 1)).all().item():
        raise ValueError("Nonfinite valid logits or invalid binary targets.")
    p = z.sigmoid()
    pred = p >= cfg.PREDICTION_THRESHOLD
    truth = y == 1
    c.tp, c.fp, c.tn, c.fn = map(int, torch.stack([
        (pred & truth).sum(), (pred & ~truth).sum(),
        (~pred & ~truth).sum(), (~pred & truth).sum()]).cpu().tolist())
    c.bce_sum = float(F.binary_cross_entropy_with_logits(z, y, reduction="sum").item())
    c.soft_intersection = float((p * y).sum().item())
    c.soft_denominator = float((p.sum() + y.sum()).item())
    return c


def fire_category(area: float) -> str:
    """Classify original vector area using the configured NWCG standard."""
    return cfg.classify_fire_size(area)


def ignition_years(inventory: list[dict]) -> dict[str, int]:
    """Read the ignition year from the original MTBS reference attributes."""
    ref = gpd.read_file(cfg.REFERENCE_URI)
    if "ig_date" not in ref:
        raise KeyError("Original reference does not contain ig_date")
    ref["event_id"] = ref[cfg.REFERENCE_ID_FIELD].map(normalize_event_id)
    wanted = {r["event_id"] for r in inventory}
    ref = ref[ref.event_id.isin(wanted)].copy()
    ref["year"] = pd.to_datetime(ref["ig_date"], errors="coerce", format="mixed").dt.year
    if ref.event_id.duplicated().any() or ref.year.isna().any():
        raise ValueError("Duplicate reference IDs or invalid ignition dates")
    result = dict(zip(ref.event_id, ref.year.astype(int)))
    if wanted - result.keys():
        raise ValueError("Missing reference ignition years")
    return result


def aggregate_events(frame: pd.DataFrame, counts: list[Counts]) -> dict:
    """Return micro metrics and unweighted event macro metrics."""
    total = Counts()
    for c in counts:
        total.add(c)
    result = total.summary()
    result["events"] = len(frame)
    for metric in cfg.EVALUATION_METRICS:
        values = frame[metric].dropna() if metric in frame else pd.Series(dtype=float)
        result[f"macro_{metric}"] = values.mean()
        result[f"median_{metric}"] = values.median()
        result[f"defined_{metric}_events"] = len(values)
    return result


# %% 05. Evaluate a single configuration
@torch.inference_mode()
def evaluate_configuration(model_name: str, experiment: str, inventory: list[dict],
                           args: argparse.Namespace, device: torch.device,
                           output: Path, years: dict[str, int]) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate one checkpoint on all valid evaluation observations."""
    model, metadata = restore_model(model_name, experiment, device)
    loader = make_loader(inventory, experiment, args, device)
    amp = cfg.USE_AMP and not args.no_amp and device.type == "cuda"
    event_meta = {}
    for record in loader.dataset.patch_index:
        event_meta.setdefault(record["event_id"], record)
    counts: dict[str, Counts] = {}
    seen = set()
    forward_seconds = 0.0
    forwarded_patches = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    try:
        for batch_index, batch in enumerate(tqdm(loader, desc=f"{model_name} {experiment}")):
            if args.smoke_test and batch_index >= 3:
                break
            masks = batch["valid_mask"]
            usable = masks.flatten(1).any(1)
            # Keep zero-valid patches in coverage accounting, not model forward.
            logits = torch.zeros_like(batch["label"])
            if usable.any().item():
                images = batch["image"][usable].to(device, non_blocking=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t = time.perf_counter()
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    predictions = model(images)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                forward_seconds += time.perf_counter() - t
                forwarded_patches += int(usable.sum())
                if predictions.shape != batch["label"][usable].shape:
                    raise RuntimeError(f"Unexpected model output: {predictions.shape}")
                logits[usable] = predictions.float().cpu()
                del images, predictions
            for i, event_id in enumerate(batch["event_id"]):
                patch_id = batch["patch_id"][i]
                if patch_id in seen:
                    raise RuntimeError(f"Duplicate evaluated patch: {patch_id}")
                seen.add(patch_id)
                c = patch_counts(logits[i], batch["label"][i], masks[i],
                                 int(batch["height"][i]), int(batch["width"][i]))
                counts.setdefault(event_id, Counts()).add(c)
        if not seen or (not args.smoke_test and len(seen) != len(loader.dataset)):
            raise RuntimeError("Incomplete patch evaluation.")
        if not sum(c.tp + c.fp + c.tn + c.fn for c in counts.values()):
            raise RuntimeError("No valid observations evaluated.")
        duration = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else float("nan")
        common = {"model": model_name, "experiment": experiment, "run_name": cfg.RUN_NAME,
                  "threshold": cfg.PREDICTION_THRESHOLD, "smoke_test": args.smoke_test,
                  "split": cfg.EVALUATION_SPLIT, "independent_test": cfg.HAS_INDEPENDENT_TEST}
        rows = []
        for event_id, c in sorted(counts.items()):
            record = event_meta[event_id]
            area = float(record["fire_area_acres"])
            rows.append({**common, "event_id": event_id, "fire_area_acres": area,
                         "fire_size": fire_category(area), "fire_year": years[event_id],
                         "reference_scene_coverage": record["reference_coverage"], **c.summary()})
        events = pd.DataFrame(rows)
        result = {**common, **metadata, **aggregate_events(events, list(counts.values())),
                  "inventory_patches": len(loader.dataset.inventory_patch_index),
                  "excluded_invalid_reference_patches": loader.dataset.invalid_patch_count,
                  "excluded_invalid_reference_events": len(loader.dataset.invalid_event_ids),
                  "amp": amp, "device": str(device), "batch_size": args.batch_size,
                  "workers": args.workers, "forwarded_patches": forwarded_patches,
                  "forward_seconds": forward_seconds, "evaluation_seconds": duration,
                  "forward_patches_per_second": forwarded_patches / forward_seconds if forward_seconds else float("nan"),
                  "peak_gpu_allocated_gib": peak}
        groups = []
        for category in (*cfg.FIRE_SIZE_CATEGORIES, "Unknown"):
            subset = events[events.fire_size == category]
            if category == "Unknown" and subset.empty:
                continue
            groups.append({**common, "fire_size": category,
                           **aggregate_events(subset, [counts[e] for e in subset.event_id])})
        fire_sizes = pd.DataFrame(groups)
        year_frame = pd.DataFrame([
            {**common, "fire_year": year,
             **aggregate_events(subset, [counts[e] for e in subset.event_id])}
            for year, subset in events.groupby("fire_year")
        ])
        folder = output / model_name / experiment
        save_csv(pd.DataFrame([result]), folder / "global_metrics.csv")
        save_csv(events, folder / "event_metrics.csv")
        save_csv(fire_sizes, folder / "fire_size_metrics.csv")
        save_csv(year_frame, folder / "year_metrics.csv")
        save_csv(pd.DataFrame([{"reference": 0, "predicted_0": result["tn"], "predicted_1": result["fp"]},
                               {"reference": 1, "predicted_0": result["fn"], "predicted_1": result["tp"]}]),
                 folder / "confusion_matrix.csv")
        print(f"[OK] {model_name} {experiment}: IoU={result['iou']:.4f}, F1={result['f1']:.4f}, events={result['events']}")
        return result, events, fire_sizes, year_frame
    finally:
        loader.dataset.close()
        del loader, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# %% 06. Comparisons and figures

def plot_comparisons(summary: pd.DataFrame, events: pd.DataFrame, sizes: pd.DataFrame,
                     output: Path) -> None:
    """Save descriptive figures; no model tuning is performed here."""
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    labels = summary.model + " / " + summary.experiment
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / name, dpi=200, bbox_inches="tight")
        plt.close(fig)
    for metric in ("iou", "f1"):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(labels, summary[metric]); ax.invert_yaxis(); ax.set_xlim(0, 1)
        ax.set_xlabel(f"{cfg.EVALUATION_SPLIT.capitalize()} micro {metric.upper()}")
        save(fig, f"model_{metric}_comparison.png")
    fig, ax = plt.subplots(figsize=(10, 5))
    values = [events[(events.model == r.model) & (events.experiment == r.experiment)].iou.dropna().values
              for r in summary.itertuples()]
    ax.boxplot(values, showfliers=True); ax.set_xticks(range(1, len(labels) + 1), labels, rotation=35, ha="right")
    ax.set_ylabel("Event IoU"); ax.set_ylim(0, 1)
    save(fig, "event_iou_distribution.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    for (m, e), g in events.groupby(["model", "experiment"]):
        g = g[(g.fire_area_acres > 0) & g.iou.notna()]
        ax.scatter(g.fire_area_acres, g.iou, s=10, alpha=.5, label=f"{m} / {e}")
    ax.set_xscale("log"); ax.set_xlabel("Fire area (acres)"); ax.set_ylabel("Event IoU")
    ax.legend(fontsize=7, ncol=2)
    save(fig, "fire_area_vs_iou.png")
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = sizes.assign(label=sizes.model + " / " + sizes.experiment).pivot(index="label", columns="fire_size", values="iou")
    pivot = pivot.reindex(columns=cfg.FIRE_SIZE_CATEGORIES).dropna(axis=1, how="all")
    if not pivot.empty:
        pivot.plot.bar(ax=ax); ax.set_ylim(0, 1); ax.set_ylabel("Micro IoU"); ax.tick_params(axis="x", labelrotation=35)
        save(fig, "fire_size_iou_comparison.png")
    else:
        plt.close(fig)
# %% 07. Main workflow

def main() -> None:
    args = parse_args()
    if cfg.EVALUATION_SPLIT != "test" or not cfg.HAS_INDEPENDENT_TEST:
        raise ValueError("Official evaluation requires an independent test split.")
    if cfg.LOSS_NAME != "bce_iou":
        raise ValueError("Official evaluation requires LOSS_NAME = 'bce_iou'.")
    torch.set_num_threads(4)
    selected = select_configurations(args.model, args.experiment)
    missing = [str(checkpoint_path(m, e)) for m, e in selected if not checkpoint_path(m, e).is_file()]
    if missing:
        raise FileNotFoundError("Missing validation-selected checkpoints:\n" + "\n".join(missing))
    device = select_device(args)
    root = cfg.METRICS_DIR / "patch_evaluation"
    if args.smoke_test:
        root /= "smoke_test"
    output = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"[INFO] Output: {output}")
    print(f"[INFO] Dataset: {cfg.RUN_NAME}; device: {device}; threshold: {cfg.PREDICTION_THRESHOLD}")
    print(f"[INFO] Evaluation split: {cfg.EVALUATION_SPLIT}")
    inventory = prepare_evaluation_inventory()
    inventory_frame = pd.DataFrame([{k: v for k, v in row.items() if k != "reference_wkb"} for row in inventory])
    save_csv(inventory_frame, output / f"{cfg.EVALUATION_SPLIT}_patch_inventory.csv")
    years = ignition_years(inventory)
    results, events, sizes, yearly = [], [], [], []
    for m, e in selected:
        result, event_frame, size_frame, year_frame = evaluate_configuration(m, e, inventory, args, device, output, years)
        results.append(result); events.append(event_frame); sizes.append(size_frame); yearly.append(year_frame)
        save_csv(pd.DataFrame(results), output / "model_comparison.csv")
    summary = pd.DataFrame(results)
    all_events = pd.concat(events, ignore_index=True)
    all_sizes = pd.concat(sizes, ignore_index=True)
    # Verify common counts across architectures for the same evaluation event.
    for key in ("valid_pixels", "scene_pixels", "reference_burned_pixels"):
        if (all_events.groupby("event_id")[key].nunique() > 1).any():
            raise RuntimeError(f"Cross-model evaluation domain mismatch: {key}")
    if not args.smoke_test and any(set(g.event_id) != set(all_events.event_id)
                                   for _, g in all_events.groupby(["model", "experiment"])):
        raise RuntimeError("Cross-model event inventory mismatch.")
    save_csv(all_events, output / "event_comparison.csv")
    save_csv(all_sizes, output / "fire_size_comparison.csv")
    save_csv(pd.concat(yearly, ignore_index=True), output / "year_comparison.csv")
    plot_comparisons(summary, all_events, all_sizes, output)
    print(summary[["model", "experiment", "best_epoch", "iou", "f1", "macro_iou", "valid_fraction"]].to_string(index=False))
    print(f"[OK] Completed {len(selected)} configurations: {output}")


if __name__ == "__main__":
    main()
