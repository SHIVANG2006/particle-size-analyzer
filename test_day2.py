"""Day 2 verification script for Watershed, YOLOv8-seg, calibration, and PSD stats."""

from pathlib import Path

import cv2

from core.metrics import compute_metrics, compute_psd_summary
from core.preprocessing import (
    apply_gaussian_blur,
    apply_threshold,
    clean_mask,
    to_grayscale,
)
from core.segmentation import segment_watershed, segment_yolo

WATER_COINS_PATH = Path("sample_images/water_coins.jpg")
SEM_SPHERES_PATH = Path("sample_images/sem_spheres.png")
OUTPUT_WATER_COINS = Path("output_water_coins.jpg")


def _print_psd_summary(title: str, summary: dict[str, float | int | str]) -> None:
    print(f"\n=== {title} ===")
    print(f"Particle count : {summary['total_count']}")
    print(f"Diameter column: {summary['diameter_column']}")
    print(
        f"Mean / Median  : {summary['mean_diameter']:.2f} / "
        f"{summary['median_diameter']:.2f}"
    )
    print(
        f"D10 / D50 / D90: {summary['d10']:.2f} / "
        f"{summary['d50']:.2f} / {summary['d90']:.2f}"
    )


def _preprocess_for_watershed(image, invert: bool, open_iterations: int = 1):
    gray = to_grayscale(image)
    blurred = apply_gaussian_blur(gray, kernel_size=(5, 5))
    binary = apply_threshold(blurred, method="otsu", invert=invert)
    return clean_mask(
        binary,
        kernel_size=(3, 3),
        open_iterations=open_iterations,
        close_iterations=1,
    )


def main() -> None:
    # 1. Watershed on touching coins (dark objects on light background)
    coins_image = cv2.imread(str(WATER_COINS_PATH))
    if coins_image is None:
        raise FileNotFoundError(f"Could not load image at {WATER_COINS_PATH}")

    coins_mask = _preprocess_for_watershed(coins_image, invert=True, open_iterations=2)
    coins_annotated, coins_contours = segment_watershed(
        coins_image,
        coins_mask,
        dist_threshold=0.5,
        min_area=200,
    )
    coins_df = compute_metrics(coins_contours, um_per_px=1.0)
    coins_summary = compute_psd_summary(coins_df)
    _print_psd_summary("Watershed: water_coins.jpg", coins_summary)

    # Quick calibration sanity check (um_per_px = 10.0 scales length by 10x, area by 100x)
    cal_df = compute_metrics(coins_contours, um_per_px=10.0)
    if not coins_df.empty:
        assert (cal_df["area_um2"] - coins_df["area_px"] * 100.0).abs().max() < 1e-6
        assert (
            (cal_df["equivalent_diameter_um"] - coins_df["equivalent_diameter_px"] * 10.0)
            .abs()
            .max()
            < 1e-6
        )
        print("Calibration check (um_per_px=10.0): PASSED")

    saved = cv2.imwrite(str(OUTPUT_WATER_COINS), coins_annotated)
    if not saved:
        raise RuntimeError(f"Failed to save annotated image to {OUTPUT_WATER_COINS}")
    print(f"Saved annotated image to: {OUTPUT_WATER_COINS}")

    # 2. Watershed on SEM spheres (bright objects on dark background)
    sem_image = cv2.imread(str(SEM_SPHERES_PATH))
    if sem_image is None:
        raise FileNotFoundError(f"Could not load image at {SEM_SPHERES_PATH}")

    sem_mask = _preprocess_for_watershed(sem_image, invert=False, open_iterations=1)
    _, sem_ws_contours = segment_watershed(
        sem_image,
        sem_mask,
        dist_threshold=0.5,
        min_area=200,
    )
    sem_ws_df = compute_metrics(sem_ws_contours, um_per_px=1.0)
    _print_psd_summary("Watershed: sem_spheres.png", compute_psd_summary(sem_ws_df))

    # 3. YOLO smoke test on SEM spheres (0 detections is expected and handled gracefully)
    _, sem_yolo_contours = segment_yolo(sem_image, conf=0.25)
    sem_yolo_df = compute_metrics(sem_yolo_contours, um_per_px=1.0)
    _print_psd_summary("YOLOv8n-seg: sem_spheres.png", compute_psd_summary(sem_yolo_df))


if __name__ == "__main__":
    main()
