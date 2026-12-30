"""Particle measurement utilities for the Particle Size Analyzer baseline."""

import math

import cv2
import numpy as np
import pandas as pd

METRIC_COLUMNS = [
    "particle_id",
    "area_px",
    "equivalent_diameter_px",
    "aspect_ratio",
]


def compute_metrics(contours: list[np.ndarray]) -> pd.DataFrame:
    """Compute basic geometric metrics for each contour and return a DataFrame.

    Metrics computed per particle (1-based particle_id matching detect_contours):
      - area_px: Contour area in pixels squared (A).
      - equivalent_diameter_px: Diameter of a circle with the same area, 2 * sqrt(A / pi).
      - aspect_ratio: Bounding box width divided by height (w / h).
    """
    rows = []

    for particle_id, contour in enumerate(contours, start=1):
        area_px = float(cv2.contourArea(contour))
        equivalent_diameter_px = 2.0 * math.sqrt(area_px / math.pi)
        _, _, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0.0

        rows.append(
            {
                "particle_id": particle_id,
                "area_px": area_px,
                "equivalent_diameter_px": equivalent_diameter_px,
                "aspect_ratio": aspect_ratio,
            }
        )

    return pd.DataFrame(rows, columns=METRIC_COLUMNS)
