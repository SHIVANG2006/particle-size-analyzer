"""Image preprocessing helpers for the Particle Size Analyzer baseline."""

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR (or BGRA) image to a single-channel grayscale image.

    If the image is already 2D grayscale, a copy is returned unchanged.
    """
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(
    gray: np.ndarray,
    kernel_size: tuple[int, int] = (5, 5),
    sigma: float = 0,
) -> np.ndarray:
    """Smooth high-frequency noise with a Gaussian blur filter."""
    kw, kh = kernel_size
    if kw < 1 or kh < 1 or kw % 2 == 0 or kh % 2 == 0:
        raise ValueError(f"kernel_size must contain positive odd integers, got {kernel_size}")
    return cv2.GaussianBlur(gray, (kw, kh), sigma)


def apply_threshold(
    gray: np.ndarray,
    method: str = "otsu",
    invert: bool = False,
    block_size: int = 11,
    c: int = 2,
    adaptive_method: str = "mean",
) -> np.ndarray:
    """Convert a grayscale image to a binary mask using Otsu or adaptive thresholding.

    Args:
        gray: Single-channel grayscale image.
        method: Either "otsu" (global threshold) or "adaptive" (local threshold).
        invert: Set True for dark objects on a light background (THRESH_BINARY_INV),
            or False for bright objects on a dark background (THRESH_BINARY).
        block_size: Neighborhood size for adaptive thresholding (odd integer >= 3).
        c: Constant subtracted from the local mean/weighted mean in adaptive mode.
        adaptive_method: Either "mean" or "gaussian" when method="adaptive".

    Returns:
        Binary mask (uint8, values 0 and 255) where detected objects are white (255).
    """
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    method_key = method.lower()

    if method_key == "otsu":
        _, binary_mask = cv2.threshold(gray, 0, 255, thresh_type + cv2.THRESH_OTSU)
        return binary_mask

    if method_key == "adaptive":
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError(f"block_size must be an odd integer >= 3, got {block_size}")

        adaptive_key = adaptive_method.lower()
        if adaptive_key == "mean":
            cv_adaptive_method = cv2.ADAPTIVE_THRESH_MEAN_C
        elif adaptive_key == "gaussian":
            cv_adaptive_method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        else:
            raise ValueError(
                f"adaptive_method must be 'mean' or 'gaussian', got {adaptive_method!r}"
            )

        return cv2.adaptiveThreshold(
            gray,
            255,
            cv_adaptive_method,
            thresh_type,
            block_size,
            c,
        )

    raise ValueError(f"method must be 'otsu' or 'adaptive', got {method!r}")


def clean_mask(
    binary_mask: np.ndarray,
    kernel_size: tuple[int, int] = (3, 3),
    open_iterations: int = 1,
    close_iterations: int = 1,
) -> np.ndarray:
    """Clean a binary mask using morphological opening followed by closing.

    Opening removes small isolated foreground noise (speckles).
    Closing fills small holes and bridges narrow breaks inside objects.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    cleaned = binary_mask.copy()

    if open_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_OPEN, kernel, iterations=open_iterations
        )

    if close_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, kernel, iterations=close_iterations
        )

    return cleaned
