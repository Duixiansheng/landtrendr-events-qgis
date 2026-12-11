"""NumPy implementation of LandTrendr's spike-dampening stage."""

import numpy as np


def dampen_spikes(values, threshold=0.9):
    """Dampen strongest spikes first, leaving missing observations in place."""
    result = np.array(values, dtype=np.float64, copy=True)
    if result.ndim != 1:
        raise ValueError("Expected one observation series")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    indices = np.flatnonzero(np.isfinite(result))
    if len(indices) < 3 or threshold == 1:
        return result

    series = result[indices]
    while True:
        left, middle, right = series[:-2], series[1:-1], series[2:]
        scale = np.maximum(np.abs(middle - left), np.abs(middle - right))
        difference = np.abs(right - left)
        scores = 1 - np.divide(difference, scale, out=np.ones_like(scale), where=scale > difference)
        offset = int(np.argmax(scores))
        strength = scores[offset]
        if strength == 0:
            break
        midpoint = (left[offset] + right[offset]) / 2
        adjusted = middle[offset] + strength * (midpoint - middle[offset])
        if adjusted == middle[offset]:
            break
        middle[offset] = adjusted
        if strength <= threshold:
            break
    result[indices] = series
    return result
