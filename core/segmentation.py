"""Segmentation helpers (contour, Watershed, and YOLOv8-seg) for the Particle Size Analyzer."""

import cv2
import numpy as np

# Repeating BGR palette for readable instance mask overlays
_OVERLAY_COLORS = [
    (255, 144, 30),
    (50, 205, 50),
    (0, 165, 255),
    (255, 0, 255),
    (255, 255, 0),
    (0, 215, 255),
    (180, 105, 255),
    (144, 238, 144),
]


def _prepare_bgr_canvas(image: np.ndarray) -> np.ndarray:
    """Return a 3-channel BGR copy so the original image is never mutated."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _sort_contours(contours: list[np.ndarray]) -> list[np.ndarray]:
    """Sort contours top-to-bottom, then left-to-right for deterministic 1-based IDs."""
    return sorted(contours, key=lambda c: (cv2.boundingRect(c)[1], cv2.boundingRect(c)[0]))


def _draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int] = (0, 0, 255),
    font_scale: float = 0.6,
    thickness: int = 2,
) -> None:
    """Draw a label clamped inside the top image boundary."""
    text_y = y - 8 if y - 8 >= 15 else y + 20
    cv2.putText(
        image,
        text,
        (x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_centered_id(
    image: np.ndarray,
    text: str,
    contour: np.ndarray,
    font_scale: float = 0.45,
) -> None:
    """Draw a high-contrast particle ID centered inside the contour."""
    moments = cv2.moments(contour)
    if moments["m00"] > 0:
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
    else:
        x, y, w, h = cv2.boundingRect(contour)
        cx, cy = x + w // 2, y + h // 2

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    origin = (cx - tw // 2, cy + th // 2)

    # Thin dark outline keeps labels legible over both light and dark particles
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def filter_border_contours(
    contours: list[np.ndarray],
    image_shape: tuple[int, ...],
    margin: int = 1,
) -> list[np.ndarray]:
    """Drop contours whose bounding box touches or enters the image border margin.

    Using margin=1 catches both contours touching pixel 0 / edge-1 and Watershed
    contours stopped by the 1-pixel outer ridge at pixel 1 / edge-2.

    Args:
        contours: List of OpenCV contours to filter.
        image_shape: Image shape tuple (height, width[, channels]).
        margin: Border strip width in pixels (>= 0).

    Returns:
        Contours strictly inside the image margin, preserving their original order.
    """
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")

    img_h, img_w = image_shape[:2]
    kept: list[np.ndarray] = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        touches_edge = (
            x <= margin
            or y <= margin
            or (x + w) >= (img_w - margin)
            or (y + h) >= (img_h - margin)
        )
        if not touches_edge:
            kept.append(contour)

    return kept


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

    valid_contours = _sort_contours(
        [c for c in contours if cv2.contourArea(c) >= min_area]
    )
    annotated = _prepare_bgr_canvas(image)

    for particle_id, contour in enumerate(valid_contours, start=1):
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        _draw_label(annotated, f"#{particle_id}", x, y)

    return annotated, valid_contours


def segment_watershed(
    image: np.ndarray,
    binary_mask: np.ndarray,
    dist_threshold: float = 0.5,
    min_area: float = 200,
    kernel_size: tuple[int, int] = (3, 3),
    bg_dilate_iterations: int = 3,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Split touching particles using distance transform + marker-based Watershed.

    Pipeline:
      1. Build sure background via morphological dilation.
      2. Run cv2.distanceTransform and threshold at dist_threshold * max distance
         to locate particle centers (sure foreground).
      3. Mark unknown pixels between sure background and sure foreground as 0.
      4. Apply cv2.watershed to find exact split boundaries (-1).
      5. Extract one external contour per marker region above min_area.

    Args:
        image: Original image (BGR, BGRA, or grayscale).
        binary_mask: Binary foreground mask (particles as non-zero/255 pixels).
        dist_threshold: Fraction of max distance transform used for sure foreground
            markers (between 0 and 1, exclusive). Higher values shrink seed regions
            and split touching objects more aggressively.
        min_area: Minimum contour area in pixels squared to keep.
        kernel_size: Elliptical structuring element size (positive odd integers).
        bg_dilate_iterations: Dilation passes used to define sure background.

    Returns:
        A tuple of (annotated_image, valid_contours) with deterministic 1-based IDs.
    """
    if not (0.0 < dist_threshold < 1.0):
        raise ValueError(
            f"dist_threshold must be strictly between 0 and 1, got {dist_threshold}"
        )
    kw, kh = kernel_size
    if kw < 1 or kh < 1 or kw % 2 == 0 or kh % 2 == 0:
        raise ValueError(
            f"kernel_size must contain positive odd integers, got {kernel_size}"
        )
    if bg_dilate_iterations < 0:
        raise ValueError(
            f"bg_dilate_iterations must be >= 0, got {bg_dilate_iterations}"
        )

    annotated = _prepare_bgr_canvas(image)
    mask = np.where(binary_mask > 0, 255, 0).astype(np.uint8)

    if cv2.countNonZero(mask) == 0:
        return annotated, []

    # Step 1: sure background region (dilated foreground mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))
    sure_bg = cv2.dilate(mask, kernel, iterations=bg_dilate_iterations)

    # Step 2: sure foreground seeds from distance transform peaks
    dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_dist = float(dist_transform.max())
    if max_dist == 0.0:
        return annotated, []

    _, sure_fg = cv2.threshold(
        dist_transform, dist_threshold * max_dist, 255, cv2.THRESH_BINARY
    )
    sure_fg = np.uint8(sure_fg)

    # Step 3: unknown boundary band to be resolved by Watershed
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Step 4: label connected seed components; offset by +1 so background is 1
    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    watershed_input = annotated.copy()
    markers = cv2.watershed(watershed_input, markers)

    # Step 5: extract one contour per particle label (labels >= 2; 1 is background, -1 is boundary)
    valid_contours: list[np.ndarray] = []
    for label in range(2, num_labels + 1):
        instance_mask = np.where(markers == label, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(
            instance_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) >= min_area:
            valid_contours.append(largest)

    valid_contours = _sort_contours(valid_contours)

    for particle_id, contour in enumerate(valid_contours, start=1):
        cv2.drawContours(annotated, [contour], -1, (0, 255, 0), 1)
        _draw_centered_id(annotated, f"#{particle_id}", contour)

    # Highlight interior Watershed boundary ridges in red (skip the 1-px outer image border)
    interior_boundaries = np.zeros_like(mask, dtype=bool)
    interior_boundaries[1:-1, 1:-1] = markers[1:-1, 1:-1] == -1
    annotated[interior_boundaries] = (0, 0, 255)

    return annotated, valid_contours


def segment_yolo(
    image: np.ndarray,
    model_path: str = "yolov8n-seg.pt",
    conf: float = 0.25,
    min_area: float = 0,
    model: object | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Run YOLOv8 instance segmentation and return annotated image + contours.

    Handles zero detections gracefully (returns a copy of the image and an empty
    list of contours without raising errors).

    Args:
        image: Original image (BGR, BGRA, or grayscale).
        model_path: Path or Ultralytics model name (default: "yolov8n-seg.pt").
        conf: Confidence threshold in [0, 1].
        min_area: Minimum contour area in pixels squared to keep.
        model: Optional pre-loaded Ultralytics YOLO model instance for reuse/caching.

    Returns:
        A tuple of (annotated_image, valid_contours) with deterministic 1-based IDs.
    """
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"conf must be between 0 and 1, got {conf}")

    bgr_input = _prepare_bgr_canvas(image)
    annotated = bgr_input.copy()
    img_h, img_w = annotated.shape[:2]

    if model is None:
        # Lazy import keeps OpenCV-only usage fast
        from ultralytics import YOLO

        model = YOLO(model_path)

    results = model.predict(source=bgr_input, conf=conf, verbose=False)
    if not results:
        return annotated, []

    result = results[0]
    if result.masks is None or len(result.masks) == 0:
        return annotated, []

    raw_masks = result.masks.data.cpu().numpy()
    boxes = result.boxes
    confs = boxes.conf.cpu().numpy() if boxes is not None and boxes.conf is not None else None

    detections: list[tuple[np.ndarray, np.ndarray, float | None]] = []
    for idx, raw_mask in enumerate(raw_masks):
        # Resize mask back to original image dimensions for aligned overlays and metrics
        resized_mask = cv2.resize(
            raw_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST
        )
        binary_instance = np.where(resized_mask > 0.5, 255, 0).astype(np.uint8)

        contours, _ = cv2.findContours(
            binary_instance, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < min_area:
            continue

        score = float(confs[idx]) if confs is not None and idx < len(confs) else None
        detections.append((largest, binary_instance, score))

    if not detections:
        return annotated, []

    # Sort detections deterministically so drawn IDs match compute_metrics()
    detections.sort(
        key=lambda item: (cv2.boundingRect(item[0])[1], cv2.boundingRect(item[0])[0])
    )

    overlay = annotated.copy()
    valid_contours: list[np.ndarray] = []

    for particle_id, (contour, instance_mask, score) in enumerate(detections, start=1):
        color = _OVERLAY_COLORS[(particle_id - 1) % len(_OVERLAY_COLORS)]
        overlay[instance_mask == 255] = color
        valid_contours.append(contour)

    # Blend semi-transparent instance masks before drawing crisp borders and labels
    cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0, annotated)

    for particle_id, (contour, _, score) in enumerate(detections, start=1):
        color = _OVERLAY_COLORS[(particle_id - 1) % len(_OVERLAY_COLORS)]
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        label = f"#{particle_id} ({score:.2f})" if score is not None else f"#{particle_id}"
        _draw_label(annotated, label, x, y, color=color)

    return annotated, valid_contours
