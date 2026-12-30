"""Contour-based segmentation helpers for the Particle Size Analyzer baseline."""

import cv2
import numpy as np


def detect_contours(
    image: np.ndarray,
    binary_mask: np.ndarray,
    min_area: float = 500,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Detect external contours above min_area and annotate bounding boxes + IDs.

    Args:
        image: Original image (BGR or grayscale) used as the base for annotation.
        binary_mask: Binary mask (objects as white pixels, 255).
        min_area: Minimum contour area in pixels squared to keep (filters noise).

    Returns:
        A tuple of (annotated_image, valid_contours), where particle IDs drawn on
        annotated_image are 1-based and match the order of valid_contours.
    """
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Filter out tiny noise contours
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    # Sort deterministically (top-to-bottom, then left-to-right) for readable IDs
    valid_contours.sort(key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))

    # Draw on a BGR copy so original image is never mutated
    if image.ndim == 2:
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        annotated = image.copy()

    for particle_id, contour in enumerate(valid_contours, start=1):
        x, y, w, h = cv2.boundingRect(contour)

        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Keep label inside the frame if the object touches the top border
        label = f"#{particle_id}"
        text_y = y - 8 if y - 8 >= 15 else y + 20
        cv2.putText(
            annotated,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated, valid_contours
