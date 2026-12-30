"""Day 1 verification script for the OpenCV Particle Size Analyzer baseline."""

from pathlib import Path

import cv2

from core.metrics import compute_metrics
from core.preprocessing import (
    apply_gaussian_blur,
    apply_threshold,
    clean_mask,
    to_grayscale,
)
from core.segmentation import detect_contours

INPUT_PATH = Path("sample_images/clean_coins.jpg")
OUTPUT_PATH = Path("output_clean_coins.jpg")


def main() -> None:
    image = cv2.imread(str(INPUT_PATH))
    if image is None:
        raise FileNotFoundError(f"Could not load image at {INPUT_PATH}")

    # 1. Preprocess: grayscale -> Gaussian blur -> adaptive threshold -> open/close
    gray = to_grayscale(image)
    blurred = apply_gaussian_blur(gray, kernel_size=(5, 5))
    # invert=True because the coins are dark objects on a light background
    binary_mask = apply_threshold(
        blurred,
        method="adaptive",
        invert=True,
        block_size=11,
        c=2,
        adaptive_method="mean",
    )
    cleaned_mask = clean_mask(
        binary_mask,
        kernel_size=(3, 3),
        open_iterations=1,
        close_iterations=1,
    )

    # 2. Segment: detect external contours and draw bounding boxes + particle IDs
    annotated_image, contours = detect_contours(image, cleaned_mask, min_area=1000)

    # 3. Measure: compute area, equivalent diameter, and aspect ratio
    metrics_df = compute_metrics(contours)

    # 4. Report results and save annotated image
    print(f"Detected objects: {len(contours)}")
    print("\nParticle metrics:")
    print(metrics_df.to_string(index=False))
    if not metrics_df.empty:
        print("\nSummary statistics:")
        print(metrics_df[["area_px", "equivalent_diameter_px", "aspect_ratio"]].describe())

    saved = cv2.imwrite(str(OUTPUT_PATH), annotated_image)
    if not saved:
        raise RuntimeError(f"Failed to save annotated image to {OUTPUT_PATH}")
    print(f"\nSaved annotated image to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
