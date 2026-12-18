# -*- coding: utf-8 -*-

from typing import Any
import numpy as np


def postprocessor(
    data: list[np.ndarray],
    metadata: dict[str, Any],
    shared: dict[str, Any],
    **kwargs,
) -> list[np.ndarray]:

    p = np.asarray(data[0], dtype=np.float32)

    if p.ndim != 4 or p.shape[1] != 1:
        raise ValueError("Expected NCHW binary probability output.")

    p = np.clip(p, 0.0, 1.0)

    # Convert binary probability to two class probabilities.
    output = np.concatenate([1.0 - p, p], axis=1)

    # Convert NCHW to NHWC.
    output = output.transpose(0, 2, 3, 1)

    return [np.ascontiguousarray(output, dtype=np.float32)]