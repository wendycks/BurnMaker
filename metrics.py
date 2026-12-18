# -*- coding: utf-8 -*-
"""
ASPRS 2026 GeoChallenge - Burnmakers
Module: metrics.py

Purpose:
    Implement masked binary segmentation metrics
    for the official 10 m Sentinel-2 T0 fire perimeter mapping.

Primary metric:
    Intersection over Union (IoU).

Secondary metric:
    F1 score.

Additional metrics:
    Precision, recall, accuracy and specificity.

"""

# %% 01. Import libraries

import math

import torch

from config import (
    PREDICTION_THRESHOLD,
    PRIMARY_METRIC,
    EVALUATION_METRICS,
)


# %% 02. Safe division

def safe_divide(
    numerator: int | float,
    denominator: int | float,
) -> float:
    """
    Calculate a ratio while handling zero denominators.
    """

    if denominator == 0:
        return float("nan")

    return float(numerator / denominator)


# %% 03. Validate metric inputs

def validate_metric_inputs(
    predictions: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> None:
    """Validate dimensions, dtype and device."""

    if predictions.ndim != 4:
        raise ValueError(
            "Predictions must have shape [B, 1, H, W]."
        )

    if predictions.shape[1] != 1:
        raise ValueError(
            "Binary segmentation requires one channel."
        )

    if predictions.shape != target.shape:
        raise ValueError(
            "Prediction and target shape mismatch."
        )

    if predictions.shape != valid_mask.shape:
        raise ValueError(
            "Prediction and validity mask shape mismatch."
        )

    if valid_mask.dtype != torch.bool:
        raise TypeError(
            "valid_mask must have Boolean dtype."
        )

    if not (
        predictions.device
        == target.device
        == valid_mask.device
    ):
        raise RuntimeError(
            "Metric inputs must be on the same device."
        )


# %% 04. Convert predictions to binary masks

@torch.no_grad()
def predictions_to_binary(
    predictions: torch.Tensor,
    threshold: float = PREDICTION_THRESHOLD,
    from_logits: bool = True,
) -> torch.Tensor:
    """
    Convert raw logits or probabilities into binary masks.

    Returns
    -------
    torch.Tensor
        Boolean prediction mask.
    """

    if not 0.0 < threshold < 1.0:
        raise ValueError(
            "Threshold must be between zero and one."
        )

    predictions = predictions.float()

    if from_logits:

        probabilities = torch.sigmoid(
            predictions
        )

    else:

        probabilities = predictions

    return probabilities >= threshold


# %% 05. Calculate confusion matrix counts

@torch.no_grad()
def calculate_confusion_matrix(
    predictions: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    threshold: float = PREDICTION_THRESHOLD,
    from_logits: bool = True,
) -> dict[str, int]:
    """
    Calculate masked binary confusion matrix counts.

    Returns
    -------
    dict
        tp, fp, tn, fn, valid_pixels,
        ignored_pixels and total_pixels.
    """

    validate_metric_inputs(
        predictions,
        target,
        valid_mask,
    )

    # %% Select valid observations

    valid_predictions = predictions[valid_mask]

    valid_targets = target[valid_mask]

    total_pixels = target.numel()

    valid_pixels = valid_targets.numel()

    ignored_pixels = (
        total_pixels - valid_pixels
    )

    # %% Handle completely invalid observations

    if valid_pixels == 0:

        return {
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "valid_pixels": 0,
            "ignored_pixels": ignored_pixels,
            "total_pixels": total_pixels,
        }

    # %% Convert predictions to binary masks

    pred = predictions_to_binary(
        valid_predictions,
        threshold=threshold,
        from_logits=from_logits,
    )

    truth = valid_targets == 1

    # %% Calculate confusion matrix

    counts = torch.stack([

        (pred & truth).sum(),

        (pred & ~truth).sum(),

        (~pred & ~truth).sum(),

        (~pred & truth).sum(),

    ])

    tp, fp, tn, fn = counts.cpu().tolist()

    return {

        "tp": int(tp),

        "fp": int(fp),

        "tn": int(tn),

        "fn": int(fn),

        "valid_pixels": valid_pixels,

        "ignored_pixels": ignored_pixels,

        "total_pixels": total_pixels,

    }


# %% 06. Calculate metrics from confusion matrix

def calculate_metrics(
    tp: int,
    fp: int,
    tn: int,
    fn: int,
) -> dict[str, float]:
    """
    Calculate binary segmentation metrics.

    """

    if min(tp, fp, tn, fn) < 0:

        raise ValueError(
            "Confusion matrix counts cannot be negative."
        )

    iou = safe_divide(
        tp,
        tp + fp + fn,
    )

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    precision = safe_divide(
        tp,
        tp + fp,
    )

    recall = safe_divide(
        tp,
        tp + fn,
    )

    accuracy = safe_divide(
        tp + tn,
        tp + fp + tn + fn,
    )

    specificity = safe_divide(
        tn,
        tn + fp,
    )

    return {

        "iou": iou,

        "f1": f1,

        "precision": precision,

        "recall": recall,

        "accuracy": accuracy,

        "specificity": specificity,

    }


# %% 07. Dataset level metric accumulator

class SegmentationMetrics:
    """
    Accumulate masked segmentation metrics.

    Usage
    -----
    metrics = SegmentationMetrics()

    for batch in dataloader:

        logits = model(batch["image"])

        metrics.update(
            logits,
            batch["label"],
            batch["valid_mask"],
        )

    results = metrics.compute()
    """

    def __init__(
        self,
        threshold: float = PREDICTION_THRESHOLD,
        from_logits: bool = True,
    ) -> None:

        if not 0.0 < threshold < 1.0:

            raise ValueError(
                "Invalid prediction threshold."
            )

        self.threshold = threshold

        self.from_logits = from_logits

        self.reset()

    # %% 07.1 Reset accumulator

    def reset(self) -> None:
        """Reset all accumulated statistics."""

        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0

        self.valid_pixels = 0

        self.ignored_pixels = 0

        self.total_pixels = 0

        self.num_batches = 0

        self.num_samples = 0

    # %% 07.2 Update accumulator

    @torch.no_grad()
    def update(
        self,
        predictions: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        """Accumulate confusion matrix statistics."""

        counts = calculate_confusion_matrix(

            predictions,

            target,

            valid_mask,

            threshold=self.threshold,

            from_logits=self.from_logits,

        )

        self.tp += counts["tp"]

        self.fp += counts["fp"]

        self.tn += counts["tn"]

        self.fn += counts["fn"]

        self.valid_pixels += counts["valid_pixels"]

        self.ignored_pixels += counts["ignored_pixels"]

        self.total_pixels += counts["total_pixels"]

        self.num_batches += 1

        self.num_samples += target.shape[0]

    # %% 07.3 Retrieve confusion matrix

    def get_confusion_matrix(
        self,
    ) -> dict[str, int]:
        """Return accumulated confusion matrix."""

        return {

            "tp": self.tp,

            "fp": self.fp,

            "tn": self.tn,

            "fn": self.fn,

        }

    # %% 07.4 Calculate accumulated metrics

    def compute(self) -> dict[str, float | int]:
        """
        Calculate metrics across all accumulated batches.

        Returns
        -------
        dict
            Evaluation metrics, confusion matrix counts
            and observation coverage statistics.
        """

        counts = self.get_confusion_matrix()

        results = calculate_metrics(
            **counts
        )

        results.update(
            counts
        )

        results.update({

            "valid_pixels": self.valid_pixels,

            "ignored_pixels": self.ignored_pixels,

            "total_pixels": self.total_pixels,

            "valid_fraction": safe_divide(

                self.valid_pixels,

                self.total_pixels,

            ),

            "reference_burned_fraction": safe_divide(

                self.tp + self.fn,

                self.valid_pixels,

            ),

            "predicted_burned_fraction": safe_divide(

                self.tp + self.fp,

                self.valid_pixels,

            ),

            "num_batches": self.num_batches,

            "num_samples": self.num_samples,

        })

        return results

    # %% 07.5 Retrieve primary metric

    def get_primary_metric(self) -> float:
        """
        Return the configured checkpoint selection metric.
        """

        results = self.compute()

        if PRIMARY_METRIC not in results:

            raise KeyError(
                f"Unknown primary metric: {PRIMARY_METRIC}"
            )

        score = float(
            results[PRIMARY_METRIC]
        )

        if not math.isfinite(score):

            raise RuntimeError(
                f"Primary metric is undefined: "
                f"{PRIMARY_METRIC}"
            )

        return score


# %% 08. Format evaluation results

def format_metrics(
    results: dict,
    prefix: str = "",
) -> str:
    """Format evaluation metrics for console logging."""

    parts = []

    for metric in EVALUATION_METRICS:

        if metric not in results:
            continue

        value = results[metric]

        parts.append(
            f"{prefix}{metric.upper()}: {value:.4f}"
        )

    return " | ".join(parts)


# %% 09. Verification: Known confusion matrix

def verify_known_confusion_matrix() -> None:
    """
    Verify metrics against manually calculated values.

    Expected confusion matrix:
        TP = 2
        FP = 1
        TN = 3
        FN = 2
    """

    target = torch.tensor(
        [1, 1, 1, 1, 0, 0, 0, 0],
        dtype=torch.float32,
    ).reshape(1, 1, 2, 4)

    predictions = torch.tensor(
        [1, 1, 0, 0, 1, 0, 0, 0],
        dtype=torch.float32,
    ).reshape(1, 1, 2, 4)

    valid_mask = torch.ones_like(
        target,
        dtype=torch.bool,
    )

    counts = calculate_confusion_matrix(

        predictions,

        target,

        valid_mask,

        from_logits=False,

    )

    assert counts["tp"] == 2

    assert counts["fp"] == 1

    assert counts["tn"] == 3

    assert counts["fn"] == 2

    results = calculate_metrics(

        tp=counts["tp"],

        fp=counts["fp"],

        tn=counts["tn"],

        fn=counts["fn"],

    )

    assert math.isclose(
        results["iou"],
        2 / 5,
    )

    assert math.isclose(
        results["f1"],
        4 / 7,
    )

    assert math.isclose(
        results["precision"],
        2 / 3,
    )

    assert math.isclose(
        results["recall"],
        2 / 4,
    )

    assert math.isclose(
        results["accuracy"],
        5 / 8,
    )

    assert math.isclose(
        results["specificity"],
        3 / 4,
    )

    print("[OK] Confusion matrix verified.")

    print(format_metrics(results))


# %% 10. Verification: Invalid pixels

def verify_mask_invariance() -> None:
    """Verify ignored pixels cannot affect metrics."""

    predictions = torch.tensor(
        [1, 0, 1, 0],
        dtype=torch.float32,
    ).reshape(1, 1, 2, 2)

    target = predictions.clone()

    valid_mask = torch.tensor(
        [True, True, False, False],
    ).reshape(1, 1, 2, 2)

    original = calculate_confusion_matrix(

        predictions,

        target,

        valid_mask,

        from_logits=False,

    )

    predictions[~valid_mask] = 0

    target[~valid_mask] = 255

    modified = calculate_confusion_matrix(

        predictions,

        target,

        valid_mask,

        from_logits=False,

    )

    assert original == modified

    assert original["valid_pixels"] == 2

    assert original["ignored_pixels"] == 2

    print(
        "[OK] Invalid pixels do not affect metrics."
    )


# %% 11. Verification: Perfect prediction

def verify_perfect_prediction() -> None:
    """Verify perfect binary predictions return IoU = 1."""

    target = torch.zeros(
        1, 1, 32, 32
    )

    target[:, :, 8:24, 8:24] = 1

    logits = torch.where(
        target == 1,
        20.0,
        -20.0,
    )

    valid_mask = torch.ones_like(
        target,
        dtype=torch.bool,
    )

    metrics = SegmentationMetrics()

    metrics.update(

        logits,

        target,

        valid_mask,

    )

    results = metrics.compute()

    for metric in EVALUATION_METRICS:

        assert results[metric] == 1.0

    print(
        "[OK] Perfect prediction metrics equal 1."
    )


# %% 12. Verification: Incorrect prediction

def verify_wrong_prediction() -> None:
    """Verify completely incorrect predictions."""

    target = torch.zeros(
        1, 1, 32, 32
    )

    target[:, :, 8:24, 8:24] = 1

    logits = torch.where(
        target == 1,
        -20.0,
        20.0,
    )

    valid_mask = torch.ones_like(
        target,
        dtype=torch.bool,
    )

    metrics = SegmentationMetrics()

    metrics.update(
        logits,
        target,
        valid_mask,
    )

    results = metrics.compute()

    assert results["iou"] == 0.0

    assert results["f1"] == 0.0

    assert results["accuracy"] == 0.0

    print(
        "[OK] Incorrect prediction metrics equal 0."
    )


# %% 13. Verification: Completely invalid batch

def verify_empty_mask() -> None:
    """Verify fully invalid observations are ignored."""

    logits = torch.randn(
        2, 1, 32, 32
    )

    target = torch.zeros_like(
        logits
    )

    valid_mask = torch.zeros_like(
        logits,
        dtype=torch.bool,
    )

    metrics = SegmentationMetrics()

    metrics.update(
        logits,
        target,
        valid_mask,
    )

    results = metrics.compute()

    assert results["tp"] == 0

    assert results["fp"] == 0

    assert results["tn"] == 0

    assert results["fn"] == 0

    assert results["valid_pixels"] == 0

    assert results["ignored_pixels"] == target.numel()

    assert math.isnan(results["iou"])

    assert math.isnan(results["f1"])

    print(
        "[OK] Fully invalid batch excluded."
    )


# %% 14. Verification: Background observations

def verify_background_patch() -> None:
    """
    Verify valid unburned background is not NoData.
    """

    target = torch.zeros(
        1, 1, 32, 32
    )

    logits = torch.full_like(
        target,
        -20.0,
    )

    valid_mask = torch.ones_like(
        target,
        dtype=torch.bool,
    )

    metrics = SegmentationMetrics()

    metrics.update(
        logits,
        target,
        valid_mask,
    )

    results = metrics.compute()

    assert results["tn"] == target.numel()

    assert results["accuracy"] == 1.0

    assert results["specificity"] == 1.0

    assert math.isnan(results["iou"])


    metrics.reset()

    metrics.update(
        torch.full_like(target, 20.0),
        target,
        valid_mask,
    )

    results = metrics.compute()

    assert results["fp"] == target.numel()

    assert results["iou"] == 0.0

    print(
        "[OK] Background observations handled correctly."
    )


# %% 15. Verification: Global metric accumulation

def verify_global_accumulation() -> None:
    """
    Verify dataset level IoU differs from the arithmetic
    mean of individual patch IoU values.

    Patch A:
        TP = 100, FP = 0, FN = 0
        IoU = 1.0

    Patch B:
        TP = 1, FP = 9, FN = 0
        IoU = 0.1

    Mean patch IoU:
        0.55

    Global IoU:
        101 / 110 = 0.91818
    """

    target_a = torch.ones(
        1, 1, 10, 10
    )

    pred_a = target_a.clone()

    mask_a = torch.ones_like(
        target_a,
        dtype=torch.bool,
    )

    target_b = torch.zeros(
        1, 1, 1, 10
    )

    target_b[..., 0] = 1.0

    pred_b = torch.ones_like(
        target_b
    )

    mask_b = torch.ones_like(
        target_b,
        dtype=torch.bool,
    )

    metrics = SegmentationMetrics(
        from_logits=False
    )

    metrics.update(
        pred_a,
        target_a,
        mask_a,
    )

    metrics.update(
        pred_b,
        target_b,
        mask_b,
    )

    results = metrics.compute()

    expected_iou = 101 / 110

    assert results["tp"] == 101

    assert results["fp"] == 9

    assert math.isclose(

        results["iou"],

        expected_iou,

    )

    print(
        "[OK] Global metric accumulation verified."
    )

    print(
        "Mean patch IoU: 0.550000"
    )

    print(
        f"Global pixel IoU: {results['iou']:.6f}"
    )


# %% 16. Verification: Accumulator reset

def verify_reset() -> None:
    """Verify statistics are reset between epochs."""

    target = torch.ones(
        1, 1, 8, 8
    )

    logits = torch.full_like(
        target,
        20.0,
    )

    valid_mask = torch.ones_like(
        target,
        dtype=torch.bool,
    )

    metrics = SegmentationMetrics()

    metrics.update(
        logits,
        target,
        valid_mask,
    )

    assert metrics.tp == 64

    metrics.reset()

    assert metrics.tp == 0

    assert metrics.fp == 0

    assert metrics.tn == 0

    assert metrics.fn == 0

    assert metrics.valid_pixels == 0

    assert metrics.num_batches == 0

    assert metrics.num_samples == 0

    print(
        "[OK] Metric accumulator reset verified."
    )


# %% 17. Verification: IoU and F1 relationship

def verify_iou_f1_relationship() -> None:
    """
    Verify the mathematical relationship between
    binary IoU and F1.

    F1 = 2 * IoU / (1 + IoU)
    """

    results = calculate_metrics(

        tp=80,

        fp=15,

        tn=200,

        fn=20,

    )

    iou = results["iou"]

    expected_f1 = (
        2.0 * iou
        / (1.0 + iou)
    )

    assert math.isclose(

        results["f1"],

        expected_f1,

    )

    print(
        "[OK] IoU and F1 relationship verified."
    )


# %% 18. Main verification workflow

def main() -> None:
    """Verify masked segmentation metrics."""

    torch.manual_seed(42)

    torch.set_num_threads(4)

    print("=" * 75)

    print("ASPRS 2026 GEOCHALLENGE")

    print("STEP 07: MASKED SEGMENTATION METRICS")

    print("=" * 75)

    print(
        f"[INFO] Primary metric: {PRIMARY_METRIC}"
    )

    print(
        f"[INFO] Threshold: {PREDICTION_THRESHOLD}"
    )

    print(
        "[INFO] Aggregation: Global confusion matrix"
    )

    print(
        "[INFO] Invalid observations: Excluded"
    )

    print(
        "[INFO] Undefined metrics: NaN"
    )

    print("\n[CONFUSION MATRIX VERIFICATION]")

    verify_known_confusion_matrix()

    print("\n[MASK INVARIANCE VERIFICATION]")

    verify_mask_invariance()

    print("\n[PERFECT PREDICTION VERIFICATION]")

    verify_perfect_prediction()

    print("\n[WRONG PREDICTION VERIFICATION]")

    verify_wrong_prediction()

    print("\n[EMPTY MASK VERIFICATION]")

    verify_empty_mask()

    print("\n[BACKGROUND PATCH VERIFICATION]")

    verify_background_patch()

    print("\n[GLOBAL ACCUMULATION VERIFICATION]")

    verify_global_accumulation()

    print("\n[RESET VERIFICATION]")

    verify_reset()

    print("\n[IOU AND F1 RELATIONSHIP]")

    verify_iou_f1_relationship()

    print("\n" + "=" * 75)

    print(
        "[OK] All metric verification tests passed."
    )

    print("=" * 75)


# %% 19. Main execution

if __name__ == "__main__":

    main()
