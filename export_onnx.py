# -*- coding: utf-8 -*-
"""
ASPRS 2026 GeoChallenge - Burnmakers
Module: export_onnx.py

Export the validation-selected checkpoints to ONNX 

Input:  Float32 [1, 10, 256, 256], scaled reflectance, NCHW.
Output: Float32 [1, 1, 256, 256], burned-area probability.

"""

# %% 01. Imports

import argparse
import gc
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import rasterio
from rasterio.windows import Window
import torch
from torch import nn

import config as cfg
from dataset import normalize_reflectance, read_observation, validate_pair
from evaluate import restore_model


# %% 02. Settings

OPSET = 17
INPUT_NAME = "reflectance"
OUTPUT_NAME = "burn_probability"
MAX_ABS_ERROR = 1e-3
MAX_MEAN_ERROR = 1e-4
MAX_CLASS_DISAGREEMENT = 0.001


class ProbabilityModel(nn.Module):
    """Convert trained binary logits to burned-area probabilities."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(image).float())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*cfg.MODEL_NAMES, "all"],
                        default="all")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    return args


# %% 03. Representative validation input

def make_samples(size: int) -> list[tuple[str, np.ndarray, dict]]:
    """Generate one validation patch and two deterministic synthetic inputs."""
    directory = cfg.INPUT_SPLIT_DIRS["val"]
    files = sorted(p for p in directory.rglob("*")
                   if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
                   and "_t0_" in p.stem.lower())
    for path in files:
        with rasterio.open(path) as src:
            validate_pair(src, None)
            h, w = min(size, src.height), min(size, src.width)
            row, col = (src.height - h) // 2, (src.width - w) // 2
            window = Window(col, row, w, h)
            x, valid = read_observation(src, window)
            if valid.mean() < 0.5:
                continue
            x = normalize_reflectance(x)
            x[:, ~valid] = 0
            sample = np.zeros((1, cfg.N_BANDS, size, size), dtype=np.float32)
            sample[0, :, :h, :w] = x
            if not np.isfinite(sample).all():
                raise ValueError("Nonfinite validation reflectance.")
            details = {"source": str(path), "row": row, "col": col,
                       "height": h, "width": w,
                       "valid_fraction": float(valid.mean())}
            break
    else:
        raise RuntimeError("No usable T0 validation patch found.")

    shape = sample.shape
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    return [
        ("validation_patch", sample, details),
        ("synthetic", rng.random(shape, dtype=np.float32), {}),
        ("zeros", np.zeros(shape, dtype=np.float32), {}),
    ]


# %% 04. ENVI README

ENVI_README = """# ASPRS 2026 GeoChallenge: ENVI pixel segmentation

## Input imagery

Use harmonized Sentinel-2 MSI Level-2A surface reflectance
(Google Earth Engine: COPERNICUS/S2_SR_HARMONIZED or equivalent
radiometrically harmonized Sentinel-2 surface reflectance).

Provide ten spectral bands on a common 10 m grid in this order:

B2 B3 B4 B5 B6 B7 B8 B8A B11 B12

Use the first post-containment observation (T0). No SCL or reference
label band is required for ENVI deployment.

The standalone preprocessor.py adapter accepts raw reflectance digital
numbers (scale factor 10000) or reflectance already scaled to [0, 1].
Its default auto mode divides by 10000 when the maximum finite input
value exceeds 1. This is a tile-level heuristic. For consistent scaling
when the raster's units are known, set REFLECTANCE_MODE to "raw" or
"scaled" in preprocessing.py. Harmonization must be ensured upstream.

## Configure ONNX Model in ENVI

| Setting | Value |
| --- | --- |
| Input model | <model>_T0.onnx |
| Input preprocessor | Standalone preprocessor.py |
| Input postprocessor | Standalone postprocessor adapter |
| Model type | Pixel Segmentation |
| Architecture | Selected model architecture |
| Model name | Selected model name, T0 Burn Scars |
| Author | ASPRS 2026 GeoChallenge project |
| Version | 1.0.0 |
| Number of bands | 10 |
| Image width and height | 256 |
| Tile overlap margin | 64 |
| Class names | Unburned, Burned |
| Output model | <model>_T0.envi.onnx |

The ONNX input is Float32 [1, 10, 256, 256], with scaled reflectance
in [0, 1], NCHW layout. The output is Float32 [1, 1, 256, 256]
burned-area probability in [0, 1]. The standalone output adapter
converts p into class probabilities (1-p, p) in the required ENVI
layout. Do not apply a second sigmoid or softmax.

Clouds and shadows are not masked by the deployment adapter because
SCL is not provided. Nonfinite reflectance is replaced with zero;
a separate output NoData mask and polygon refinement are external.

ONNX Runtime CPU parity does not establish ENVI runtime compatibility.
Verify the configured model on the installed ENVI version.
"""


def write_readme(root: Path, results: list[dict]) -> None:
    """Write deployment instructions and numerical verification results."""
    lines = [
        ENVI_README.rstrip(), "", "## Export verification", "",
        "| Model | Status | Max absolute error | Mean absolute error | Max class disagreement |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for result in results:
        def number(key):
            value = result.get(key)
            return "N/A" if value is None else f"{value:.6g}"
        lines.append(
            f"| {result['model']} | {result['status']} | "
            f"{number('max_abs_error')} | {number('max_mean_abs_error')} | "
            f"{number('max_class_disagreement_fraction')} |"
        )
    lines += ["", "Unverified models are not published. Failures are reported in the terminal.", ""]
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")


# %% 05. Numerical verification

def check_probability(value: np.ndarray, expected_shape: tuple) -> None:
    """Verify shape, dtype, finite values and physical probability range."""
    if value.shape != expected_shape or value.dtype != np.float32:
        raise ValueError(f"Unexpected output: {value.shape}, {value.dtype}")
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite output.")
    if (value < 0).any() or (value > 1).any():
        raise ValueError("Output probability is outside [0, 1].")


def compare_output(expected: np.ndarray, actual: np.ndarray) -> dict:
    """Compare probability and thresholded classification, not merely shape."""
    check_probability(expected, expected.shape)
    check_probability(actual, expected.shape)
    error = np.abs(expected - actual)
    threshold = cfg.PREDICTION_THRESHOLD
    mismatch = (expected >= threshold) != (actual >= threshold)
    result = {
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "class_disagreement_fraction": float(mismatch.mean()),
        "probability_min": float(actual.min()),
        "probability_max": float(actual.max()),
    }
    result["passed"] = (
        result["max_abs_error"] <= MAX_ABS_ERROR
        and result["mean_abs_error"] <= MAX_MEAN_ERROR
        and result["class_disagreement_fraction"] <= MAX_CLASS_DISAGREEMENT
    )
    return result


# %% 06. Export one model

def export_model(name: str, root: Path, samples: list, threads: int) -> dict:
    """Export a float32 fixed-shape model, holding it until verification passes."""
    folder = root / name / "T0"
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / f"{name}_T0.onnx"
    temporary = folder / f"{name}_T0.unverified.onnx"
    size = cfg.INFERENCE_PATCH_SIZE
    expected_shape = (1, 1, size, size)

    model, checkpoint = restore_model(name, "T0", torch.device("cpu"))
    wrapper = ProbabilityModel(model).float().eval()
    print(f"[EXPORT] {name}: epoch {checkpoint['best_epoch']}", flush=True)

    with torch.no_grad():
        example = torch.from_numpy(samples[0][1])
        torch.onnx.export(
            wrapper, (example,), str(temporary),
            input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
            opset_version=OPSET, export_params=True,
            do_constant_folding=True, dynamo=False,
        )
    # Path-based ONNX checker avoids reserializing large weights.
    onnx.checker.check_model(str(temporary))

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(temporary), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError("Expected one input and one output.")
    if inputs[0].name != INPUT_NAME or outputs[0].name != OUTPUT_NAME:
        raise RuntimeError("Unexpected ONNX tensor names.")
    if tuple(inputs[0].shape) != (1, cfg.N_BANDS, size, size):
        raise RuntimeError(f"Unexpected input shape: {inputs[0].shape}")
    if tuple(outputs[0].shape) != expected_shape:
        raise RuntimeError(f"Unexpected output shape: {outputs[0].shape}")
    if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
        raise RuntimeError("Expected Float32 ONNX inputs/outputs.")

    checks = []
    for label, array, details in samples:
        with torch.no_grad():
            expected = wrapper(torch.from_numpy(array)).cpu().numpy()
        actual = session.run([OUTPUT_NAME], {INPUT_NAME: array})[0]
        check_probability(expected, expected_shape)
        row = {"sample": label, **details, **compare_output(expected, actual)}
        checks.append(row)
        print(f"[CHECK] {name} | {label} | "
              f"max={row['max_abs_error']:.3g} | "
              f"mean={row['mean_abs_error']:.3g} | "
              f"class mismatch={row['class_disagreement_fraction']:.3%} | "
              f"{'PASS' if row['passed'] else 'FAIL'}", flush=True)
    del session, wrapper, model
    gc.collect()

    passed = all(c["passed"] for c in checks)
    if not passed:
        raise RuntimeError(f"ONNX parity failed: {checks}")
    temporary.replace(target)
    print(f"[OK] {target}", flush=True)
    return {"model": name, "status": "PASS",
            "max_abs_error": max(c["max_abs_error"] for c in checks),
            "max_mean_abs_error": max(c["mean_abs_error"] for c in checks),
            "max_class_disagreement_fraction": max(c["class_disagreement_fraction"] for c in checks)}


# %% 07. Main execution

def main() -> None:
    args = parse_args()
    cfg.validate_settings()
    if tuple(cfg.TEMPORAL_STAGES) != ("t0",):
        raise RuntimeError("This export script targets the official T0 dataset.")
    torch.set_num_threads(args.threads)

    # Disable fused attention fast paths for legacy ONNX export.
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    size = cfg.INFERENCE_PATCH_SIZE
    if size != 256 or cfg.INFERENCE_STRIDE != 128 or cfg.N_BANDS != 10:
        raise ValueError("ENVI resources require 256-pixel patches, stride 128, and 10 bands.")
    samples = make_samples(size)
    selected = cfg.MODEL_NAMES if args.model == "all" else [args.model]
    root = cfg.ONNX_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True, exist_ok=False)
    write_readme(root, [])
    print(f"[INFO] Output: {root}", flush=True)
    print(f"[INFO] CPU, Float32, opset {OPSET}; fixed 1 x {cfg.N_BANDS} x {size} x {size}", flush=True)

    results = []
    for name in selected:
        try:
            results.append(export_model(name, root, samples, args.threads))
        except Exception as exc:
            traceback.print_exc()
            results.append({"model": name, "status": "FAIL",
                            "error": str(exc)})
        finally:
            (root / name / "T0" / f"{name}_T0.unverified.onnx").unlink(missing_ok=True)
            gc.collect()
        write_readme(root, results)
    print("\n[EXPORT SUMMARY]")
    for result in results:
        print(f"{result['model']:15s} {result['status']}")
    print(f"[INFO] Export README: {root / 'README.md'}")
    if any(r["status"] != "PASS" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
