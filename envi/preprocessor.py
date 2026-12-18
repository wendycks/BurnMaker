# -*- coding: utf-8 -*-
"""ENVI input adapter for harmonized Sentinel-2 Level-2A reflectance."""

from typing import Any

import numpy as np


BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
REFLECTANCE_SCALE = 10000.0

# Set to "raw" or "scaled" when the source raster scale is known.
REFLECTANCE_MODE = "auto"


def canonical(name: str) -> str:
    name = str(name).strip().upper().replace(" ", "").replace("_", "")
    if name.startswith("B0"):
        name = "B" + name[2:]
    return name


def preprocessor(
    data: list[np.ndarray],
    metadata: dict[str, Any],
    shared: dict[str, Any],
    **kwargs,
) -> list[np.ndarray]:
    x = np.asarray(data[0], dtype=np.float32)

    if x.ndim != 4 or x.shape[-1] != len(BANDS):
        raise ValueError("Expected NHWC ten-band Sentinel-2 imagery.")

    # Reorder bands when source band names are supplied.
    names = (metadata or {}).get("source_band_names")
    if names is not None:
        names = [canonical(name) for name in names]
        if len(names) != len(BANDS):
            raise ValueError("Expected ten source band names.")
        if any(names.count(band) != 1 for band in BANDS):
            raise ValueError("Missing or ambiguous Sentinel-2 band names.")
        x = x[..., [names.index(band) for band in BANDS]]

    # Convert raw digital numbers to reflectance when required.
    finite = np.isfinite(x)

    if REFLECTANCE_MODE == "raw":
        x = x / REFLECTANCE_SCALE
    elif REFLECTANCE_MODE == "auto":
        if finite.any() and np.max(x[finite]) > 1.0:
            x = x / REFLECTANCE_SCALE
    elif REFLECTANCE_MODE != "scaled":
        raise ValueError("REFLECTANCE_MODE must be auto, raw or scaled.")

    # Replace nonfinite values and restrict reflectance to the training range.
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)

    # NHWC to NCHW for the ten-channel ONNX models.
    return [np.ascontiguousarray(x.transpose(0, 3, 1, 2))]
