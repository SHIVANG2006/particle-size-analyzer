"""Particle measurement and PSD summary utilities for the Particle Size Analyzer."""

import math

import cv2
import numpy as np
import pandas as pd

METRIC_COLUMNS = [
    "particle_id",
    "area_px",
    "equivalent_diameter_px",
    "aspect_ratio",
    "area_um2",
    "equivalent_diameter_um",
    "circularity",
    "solidity",
]


def compute_metrics(
    contours: list[np.ndarray],
    um_per_px: float = 1.0,
) -> pd.DataFrame:
    """Compute geometric, shape, and calibrated metrics for each contour as a DataFrame.

    Args:
        contours: List of OpenCV contours (1-based particle_id follows list order).
        um_per_px: Spatial calibration factor in micrometers per pixel (> 0).
            Defaults to 1.0 (calibrated values match pixel values).

    Metrics computed per particle:
      - area_px: Contour area in pixels squared (A).
      - equivalent_diameter_px: Diameter of a circle with equal area, 2 * sqrt(A / pi).
      - aspect_ratio: Bounding box width divided by height (w / h).
      - area_um2: Calibrated area in micrometers squared, A * (um_per_px ** 2).
      - equivalent_diameter_um: Calibrated equivalent diameter in micrometers.
      - circularity: 4 * pi * area / perimeter^2, clamped to [0.0, 1.0] (1.0 is a circle).
      - solidity: area / convex_hull_area, clamped to [0.0, 1.0] (1.0 is fully convex).
    """
    if um_per_px <= 0:
        raise ValueError(f"um_per_px must be positive, got {um_per_px}")

    rows = []

    for particle_id, contour in enumerate(contours, start=1):
        area_px = float(cv2.contourArea(contour))
        equivalent_diameter_px = 2.0 * math.sqrt(area_px / math.pi)
        _, _, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0.0
        area_um2 = area_px * (um_per_px**2)
        equivalent_diameter_um = equivalent_diameter_px * um_per_px

        perimeter = float(cv2.arcLength(contour, True))
        if perimeter > 0.0:
            raw_circularity = (4.0 * math.pi * area_px) / (perimeter**2)
            circularity = min(1.0, max(0.0, raw_circularity))
        else:
            circularity = 0.0

        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        if hull_area > 0.0:
            solidity = min(1.0, max(0.0, area_px / hull_area))
        else:
            solidity = 0.0

        rows.append(
            {
                "particle_id": particle_id,
                "area_px": area_px,
                "equivalent_diameter_px": equivalent_diameter_px,
                "aspect_ratio": aspect_ratio,
                "area_um2": area_um2,
                "equivalent_diameter_um": equivalent_diameter_um,
                "circularity": circularity,
                "solidity": solidity,
            }
        )

    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def compute_psd_summary(
    df: pd.DataFrame,
    diameter_col: str | None = None,
) -> dict[str, float | int | str]:
    """Compute Particle Size Distribution (PSD) summary statistics and percentiles.

    Uses ``equivalent_diameter_um`` by default when present, falling back to
    ``equivalent_diameter_px``. Empty DataFrames return zeros cleanly.

    Returns:
        Dictionary with keys: total_count, mean_diameter, median_diameter,
        d10, d50, d90, and diameter_column.
    """
    if diameter_col is None:
        if "equivalent_diameter_um" in df.columns:
            diameter_col = "equivalent_diameter_um"
        elif "equivalent_diameter_px" in df.columns:
            diameter_col = "equivalent_diameter_px"
        else:
            raise ValueError(
                "DataFrame must contain 'equivalent_diameter_um' or "
                "'equivalent_diameter_px' (or specify diameter_col explicitly)."
            )
    elif diameter_col not in df.columns:
        raise ValueError(f"Column {diameter_col!r} not found in DataFrame.")

    if df.empty:
        diameters = np.array([], dtype=float)
    else:
        diameters = df[diameter_col].dropna().to_numpy(dtype=float)

    if diameters.size == 0:
        return {
            "total_count": 0,
            "mean_diameter": 0.0,
            "median_diameter": 0.0,
            "d10": 0.0,
            "d50": 0.0,
            "d90": 0.0,
            "diameter_column": diameter_col,
        }

    d10, d50, d90 = (float(v) for v in np.percentile(diameters, [10, 50, 90]))
    return {
        "total_count": int(diameters.size),
        "mean_diameter": float(np.mean(diameters)),
        "median_diameter": float(np.median(diameters)),
        "d10": d10,
        "d50": d50,
        "d90": d90,
        "diameter_column": diameter_col,
    }
