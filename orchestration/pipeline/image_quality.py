"""
Image quality analysis for VizWiz unanswerable detection.

VizWiz images are taken by blind users — many are blurry, dark, overexposed,
or have the lens covered. This module provides image-level quality metrics
that can predict whether an image is too degraded to answer questions about.

Metrics:
  - Laplacian variance (blur detection)
  - Brightness histogram spread (dark/overexposed)
  - Edge density (featureless/covered lens)
"""

from __future__ import annotations

import cv2
import numpy as np


def laplacian_variance(frame_rgb: np.ndarray) -> float:
    """Compute Laplacian variance as a blur metric.

    Low values indicate blurry images. Typical thresholds:
      < 50:  very blurry
      < 100: moderately blurry
      > 200: sharp
    """
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.var(lap))


def brightness_stats(frame_rgb: np.ndarray) -> dict[str, float]:
    """Compute brightness statistics from grayscale conversion.

    Returns dict with mean, std, pct_dark (fraction of pixels < 30),
    pct_bright (fraction of pixels > 225).
    """
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    total = max(1, gray.size)
    pct_dark = float(np.sum(gray < 30)) / total
    pct_bright = float(np.sum(gray > 225)) / total
    return {
        "mean": mean,
        "std": std,
        "pct_dark": pct_dark,
        "pct_bright": pct_bright,
    }


def edge_density(frame_rgb: np.ndarray) -> float:
    """Compute fraction of edge pixels using Canny detector.

    Very low values (< 0.01) suggest featureless images (covered lens,
    blank surfaces).
    """
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return float(np.count_nonzero(edges)) / max(1, edges.size)


def is_likely_unanswerable(
    frame_rgb: np.ndarray,
    blur_threshold: float = 100.0,
    dark_threshold: float = 40.0,
    bright_threshold: float = 230.0,
    edge_threshold: float = 0.01,
    dark_pct_threshold: float = 0.70,
    bright_pct_threshold: float = 0.70,
) -> tuple[bool, dict[str, float]]:
    """Predict whether an image is too degraded to answer questions about.

    Uses a combination of blur, brightness, and edge density metrics.
    Returns (is_unanswerable, metrics_dict).

    The thresholds are tunable — the tuning harness will sweep them
    on the train set to find optimal values.
    """
    blur = laplacian_variance(frame_rgb)
    bright = brightness_stats(frame_rgb)
    edges = edge_density(frame_rgb)

    metrics = {
        "blur_var": blur,
        "brightness_mean": bright["mean"],
        "brightness_std": bright["std"],
        "pct_dark": bright["pct_dark"],
        "pct_bright": bright["pct_bright"],
        "edge_density": edges,
    }

    # Very blurry AND low edge density — likely unanswerable
    if blur < blur_threshold and edges < edge_threshold:
        return True, metrics

    # Extremely dark image
    if bright["mean"] < dark_threshold and bright["pct_dark"] > dark_pct_threshold:
        return True, metrics

    # Extremely overexposed
    if bright["mean"] > bright_threshold and bright["pct_bright"] > bright_pct_threshold:
        return True, metrics

    # Very low edge density alone (covered lens / blank image)
    if edges < edge_threshold * 0.5:
        return True, metrics

    return False, metrics
