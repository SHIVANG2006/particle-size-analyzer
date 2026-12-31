"""Interactive Streamlit dashboard for the Particle Size Analyzer."""

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.metrics import compute_metrics, compute_psd_summary
from core.preprocessing import (
    apply_gaussian_blur,
    apply_threshold,
    clean_mask,
    to_grayscale,
)
from core.segmentation import (
    _OVERLAY_COLORS,
    _draw_centered_id,
    _draw_label,
    _prepare_bgr_canvas,
    detect_contours,
    filter_border_contours,
    segment_watershed,
    segment_yolo,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_images"
DEFAULT_YOLO_WEIGHTS = Path(__file__).resolve().parent / "yolov8n-seg.pt"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}

METHOD_CONTOURS = "Basic Contours"
METHOD_WATERSHED = "Watershed (Touching Particles)"
METHOD_YOLO = "YOLOv8-seg"


@st.cache_resource
def load_yolo_model(model_path: str = "yolov8n-seg.pt"):
    """Load and cache the YOLOv8-seg model so slider changes skip reloading."""
    from ultralytics import YOLO

    return YOLO(model_path)


def list_sample_images(sample_dir: Path) -> list[Path]:
    """Return sorted supported image files inside sample_dir."""
    if not sample_dir.is_dir():
        return []
    return sorted(
        p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )


def load_image_from_path(path: Path) -> np.ndarray | None:
    """Read an image file in BGR format."""
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def load_image_from_upload(uploaded_file) -> np.ndarray | None:
    """Decode an uploaded image buffer into a BGR numpy array."""
    buffer = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def crop_bottom_bar(image: np.ndarray, crop_pct: int) -> np.ndarray:
    """Trim a percentage of rows from the bottom of an image."""
    if crop_pct <= 0:
        return image
    height = image.shape[0]
    keep_rows = max(1, int(round(height * (1.0 - crop_pct / 100.0))))
    return image[:keep_rows, :].copy()


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR/BGRA/grayscale image to RGB for display."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def make_distance_preview(binary_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Return a colorized RGB distance transform map and its maximum value."""
    mask = np.where(binary_mask > 0, 255, 0).astype(np.uint8)
    if cv2.countNonZero(mask) == 0:
        empty = np.zeros((*mask.shape, 3), dtype=np.uint8)
        return empty, 0.0

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist == 0.0:
        empty = np.zeros((*mask.shape, 3), dtype=np.uint8)
        return empty, 0.0

    normalized = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB), max_dist


def _add_percentile_lines(
    fig: go.Figure, d10: float, d50: float, d90: float, unit: str
) -> None:
    """Overlay vertical dashed lines for D10, D50, and D90 on a PSD figure."""
    specs = [
        ("D10", d10, "#1f77b4", "top left"),
        ("D50", d50, "#d62728", "top"),
        ("D90", d90, "#2ca02c", "top right"),
    ]
    for label, value, color, position in specs:
        fig.add_vline(
            x=value,
            line_dash="dash",
            line_color=color,
            line_width=2,
            annotation_text=f"{label}: {value:.2f} {unit}",
            annotation_position=position,
            annotation_font_color=color,
        )


def build_histogram_figure(
    diameters: np.ndarray, d10: float, d50: float, d90: float, unit: str
) -> go.Figure:
    """Create a Plotly histogram of equivalent particle diameters."""
    fig = go.Figure(
        data=[
            go.Histogram(
                x=diameters,
                marker_color="#4c78a8",
                opacity=0.85,
                name="Count",
                hovertemplate=f"Diameter: %{{x:.2f}} {unit}<br>Count: %{{y}}<extra></extra>",
            )
        ]
    )
    _add_percentile_lines(fig, d10, d50, d90, unit)
    fig.update_layout(
        title="Size Distribution Histogram",
        xaxis_title=f"Equivalent Diameter ({unit})",
        yaxis_title="Count",
        bargap=0.05,
        margin=dict(t=60, r=20, b=50, l=50),
    )
    return fig


def build_cumulative_figure(
    diameters: np.ndarray, d10: float, d50: float, d90: float, unit: str
) -> go.Figure:
    """Create a Plotly cumulative size distribution curve."""
    sorted_d = np.sort(diameters)
    cum_pct = np.arange(1, sorted_d.size + 1) / sorted_d.size * 100.0

    fig = go.Figure(
        data=[
            go.Scatter(
                x=sorted_d,
                y=cum_pct,
                mode="lines",
                line=dict(color="#4c78a8", width=2.5),
                name="Cumulative %",
                hovertemplate=f"Diameter: %{{x:.2f}} {unit}<br>Cumulative: %{{y:.1f}}%<extra></extra>",
            )
        ]
    )
    _add_percentile_lines(fig, d10, d50, d90, unit)
    fig.update_layout(
        title="Cumulative Size Distribution",
        xaxis_title=f"Equivalent Diameter ({unit})",
        yaxis_title="Cumulative %",
        yaxis_range=[0, 105],
        margin=dict(t=60, r=20, b=50, l=50),
    )
    return fig


def build_diameter_circularity_figure(
    df: pd.DataFrame, diameter_col: str, unit: str
) -> go.Figure:
    """Create a Plotly scatter plot of equivalent diameter vs. circularity."""
    customdata = np.column_stack(
        [
            df["particle_id"].to_numpy(dtype=float),
            df["solidity"].to_numpy(dtype=float),
        ]
    )
    fig = go.Figure(
        data=[
            go.Scatter(
                x=df[diameter_col],
                y=df["circularity"],
                mode="markers",
                customdata=customdata,
                marker=dict(
                    size=10,
                    color=df["solidity"],
                    colorscale="Viridis",
                    cmin=0.0,
                    cmax=1.0,
                    opacity=0.85,
                    line=dict(width=1, color="rgba(0, 0, 0, 0.35)"),
                    colorbar=dict(title="Solidity"),
                ),
                name="Particles",
                hovertemplate=(
                    "Particle #%{customdata[0]:.0f}<br>"
                    f"Diameter: %{{x:.2f}} {unit}<br>"
                    "Circularity: %{y:.3f}<br>"
                    "Solidity: %{customdata[1]:.3f}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title="Diameter vs. Circularity",
        xaxis_title=f"Equivalent Diameter ({unit})",
        yaxis_title="Circularity",
        yaxis_range=[0.0, 1.05],
        margin=dict(t=60, r=20, b=50, l=50),
    )
    return fig


def render_filtered_annotations(
    image: np.ndarray,
    contours: list[np.ndarray],
    method: str,
) -> np.ndarray:
    """Re-draw only kept contours with contiguous 1-based IDs matching metrics_df."""
    annotated = _prepare_bgr_canvas(image)
    if not contours:
        return annotated

    if method == METHOD_CONTOURS:
        for particle_id, contour in enumerate(contours, start=1):
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            _draw_label(annotated, f"#{particle_id}", x, y)
    elif method == METHOD_WATERSHED:
        for particle_id, contour in enumerate(contours, start=1):
            cv2.drawContours(annotated, [contour], -1, (0, 255, 0), 1)
            _draw_centered_id(annotated, f"#{particle_id}", contour)
    else:
        overlay = annotated.copy()
        for particle_id, contour in enumerate(contours, start=1):
            color = _OVERLAY_COLORS[(particle_id - 1) % len(_OVERLAY_COLORS)]
            cv2.drawContours(overlay, [contour], -1, color, cv2.FILLED)
        cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0, annotated)
        for particle_id, contour in enumerate(contours, start=1):
            color = _OVERLAY_COLORS[(particle_id - 1) % len(_OVERLAY_COLORS)]
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            _draw_label(annotated, f"#{particle_id}", x, y, color=color)

    return annotated


def main() -> None:
    st.set_page_config(page_title="Particle Size Analyzer", layout="wide")

    st.title("Particle Size Analyzer")
    st.caption(
        "Segment particles, apply pixel-to-micron calibration, and inspect size distribution metrics."
    )

    # --- Sidebar controls ---
    with st.sidebar:
        st.header("Input & Settings")

        source = st.radio("Image source", ["Sample image", "Upload image"])
        raw_image: np.ndarray | None = None
        image_stem = "analysis"

        if source == "Sample image":
            sample_files = list_sample_images(SAMPLE_DIR)
            if not sample_files:
                st.warning("No supported images found in sample_images/.")
                st.stop()
            default_sample_idx = next(
                (i for i, p in enumerate(sample_files) if p.name == "water_coins.jpg"),
                0,
            )
            selected_path = st.selectbox(
                "Sample file",
                sample_files,
                index=default_sample_idx,
                format_func=lambda p: p.name,
            )
            raw_image = load_image_from_path(selected_path)
            image_stem = selected_path.stem
        else:
            uploaded = st.file_uploader(
                "Upload image",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is None:
                st.info("Upload a .jpg, .jpeg, or .png image to start.")
                st.stop()
            raw_image = load_image_from_upload(uploaded)
            image_stem = Path(uploaded.name).stem

        if raw_image is None:
            st.error("Could not decode the selected image.")
            st.stop()

        crop_pct = st.slider(
            "Crop bottom bar (%)",
            min_value=0,
            max_value=25,
            value=0,
            step=1,
            help="Trim bottom scale or metadata strips before detection.",
        )

        method = st.selectbox(
            "Method",
            [METHOD_CONTOURS, METHOD_WATERSHED, METHOD_YOLO],
            index=1,
        )

        threshold_method = "otsu"
        invert_mask = True
        min_area = 200
        dist_threshold = 0.5
        confidence = 0.25

        if method in (METHOD_CONTOURS, METHOD_WATERSHED):
            threshold_method = st.radio(
                "Threshold type",
                ["otsu", "adaptive"],
                horizontal=True,
            )
            invert_mask = st.checkbox(
                "Invert mask",
                value=True,
                help=(
                    "Check for dark objects on a light background. "
                    "Uncheck for bright objects on a dark background."
                ),
            )
            min_area = st.slider(
                "Min area (px²)",
                min_value=0,
                max_value=10000,
                value=200,
                step=50,
            )
            if method == METHOD_WATERSHED:
                dist_threshold = st.slider(
                    "Distance threshold",
                    min_value=0.2,
                    max_value=0.8,
                    value=0.5,
                    step=0.05,
                )
        else:
            confidence = st.slider(
                "Confidence",
                min_value=0.1,
                max_value=0.9,
                value=0.25,
                step=0.05,
            )

        st.divider()
        st.subheader("Calibration")
        calibration_mode = st.radio(
            "Calibration mode",
            ["Direct (µm/px)", "Scale bar calculator"],
            horizontal=True,
        )
        if calibration_mode == "Direct (µm/px)":
            um_per_px = st.number_input(
                "µm per pixel",
                min_value=0.0001,
                value=1.0,
                step=0.1,
                format="%.4f",
            )
        else:
            known_um = st.number_input(
                "Known scale bar length (µm)",
                min_value=0.0001,
                value=100.0,
                step=10.0,
                format="%.2f",
            )
            scale_px = st.number_input(
                "Scale bar width (px)",
                min_value=1.0,
                value=100.0,
                step=1.0,
                format="%.1f",
            )
            um_per_px = known_um / scale_px
            st.caption(f"Calculated scale: {um_per_px:.4f} µm/px")

        st.divider()
        st.subheader("Filters")
        exclude_border = st.checkbox(
            "Exclude border particles",
            value=False,
            help="Drop partial particles touching the image edges so they don't skew stats.",
        )
        min_circularity = st.slider(
            "Min circularity",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            help="Filter out irregular or merged shapes below this value (1.0 = circle).",
        )
        diameter_filter_slot = st.container()

    is_px = math.isclose(um_per_px, 1.0)
    unit = "px" if is_px else "µm"
    diameter_col = "equivalent_diameter_px" if is_px else "equivalent_diameter_um"

    # --- Run preprocessing and segmentation ---
    cropped_bgr = crop_bottom_bar(raw_image, crop_pct)
    cleaned_mask: np.ndarray | None = None

    if method in (METHOD_CONTOURS, METHOD_WATERSHED):
        gray = to_grayscale(cropped_bgr)
        blurred = apply_gaussian_blur(gray, kernel_size=(5, 5))
        binary = apply_threshold(
            blurred,
            method=threshold_method,
            invert=invert_mask,
        )
        cleaned_mask = clean_mask(
            binary,
            kernel_size=(3, 3),
            open_iterations=1,
            close_iterations=1,
        )

        if method == METHOD_CONTOURS:
            annotated_bgr, contours = detect_contours(
                cropped_bgr,
                cleaned_mask,
                min_area=min_area,
            )
        else:
            annotated_bgr, contours = segment_watershed(
                cropped_bgr,
                cleaned_mask,
                dist_threshold=dist_threshold,
                min_area=min_area,
            )
    else:
        weights_arg = (
            str(DEFAULT_YOLO_WEIGHTS)
            if DEFAULT_YOLO_WEIGHTS.is_file()
            else "yolov8n-seg.pt"
        )
        yolo_model = load_yolo_model(weights_arg)
        annotated_bgr, contours = segment_yolo(
            cropped_bgr,
            conf=confidence,
            model=yolo_model,
        )

    total_detected = len(contours)
    raw_metrics_df = compute_metrics(contours, um_per_px=um_per_px)

    diameter_range: tuple[float, float] | None = None
    with diameter_filter_slot:
        if not raw_metrics_df.empty:
            raw_diameters = raw_metrics_df[diameter_col].to_numpy(dtype=float)
            slider_min = math.floor(float(raw_diameters.min()) * 100.0) / 100.0
            slider_max = math.ceil(float(raw_diameters.max()) * 100.0) / 100.0
            if slider_max > slider_min:
                span = slider_max - slider_min
                step = 0.01 if span < 5.0 else (0.1 if span < 50.0 else 1.0)
                diameter_range = st.slider(
                    f"Diameter range ({unit})",
                    min_value=float(slider_min),
                    max_value=float(slider_max),
                    value=(float(slider_min), float(slider_max)),
                    step=float(step),
                    key=f"diam_range_{image_stem}_{method}_{unit}_{slider_min:.2f}_{slider_max:.2f}",
                )
            else:
                st.caption(f"Diameter range ({unit}): {slider_min:.2f} {unit} (single value)")

    # Keep a single source of truth for border exclusion, circularity, and diameter range
    kept_border_ids = (
        {id(c) for c in filter_border_contours(contours, cropped_bgr.shape, margin=1)}
        if exclude_border
        else None
    )
    filtered_contours: list[np.ndarray] = []
    for contour, row in zip(contours, raw_metrics_df.itertuples(index=False)):
        if kept_border_ids is not None and id(contour) not in kept_border_ids:
            continue
        if row.circularity < min_circularity:
            continue
        if diameter_range is not None:
            d_val = getattr(row, diameter_col)
            if d_val < diameter_range[0] or d_val > diameter_range[1]:
                continue
        filtered_contours.append(contour)

    removed_count = total_detected - len(filtered_contours)
    # Keep the original render (Watershed red ridges / YOLO scores) when nothing was dropped
    if removed_count == 0:
        display_annotated_bgr = annotated_bgr
    else:
        display_annotated_bgr = render_filtered_annotations(
            cropped_bgr, filtered_contours, method
        )

    metrics_df = compute_metrics(filtered_contours, um_per_px=um_per_px)
    summary = compute_psd_summary(metrics_df, diameter_col=diameter_col)

    # --- Summary metrics row ---
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Count", f"{summary['total_count']}")
    m2.metric("Mean Diameter", f"{summary['mean_diameter']:.2f} {unit}")
    m3.metric("D10", f"{summary['d10']:.2f} {unit}")
    m4.metric("D50 (Median)", f"{summary['d50']:.2f} {unit}")
    m5.metric("D90", f"{summary['d90']:.2f} {unit}")
    if removed_count > 0:
        st.caption(
            f"Showing {len(filtered_contours)} of {total_detected} detected particles "
            f"({removed_count} filtered out)."
        )

    # --- Side-by-side image view ---
    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.subheader("Original (cropped)")
        st.image(bgr_to_rgb(cropped_bgr), width="stretch")
        if crop_pct > 0:
            h, w = cropped_bgr.shape[:2]
            st.caption(f"Cropped size: {w} × {h} px ({crop_pct}% trimmed from bottom)")
    with col_ann:
        st.subheader("Annotated output")
        st.image(bgr_to_rgb(display_annotated_bgr), width="stretch")

    # --- OpenCV pipeline preview ---
    if cleaned_mask is not None:
        with st.expander("Pipeline preview", expanded=False):
            if method == METHOD_WATERSHED:
                p_col1, p_col2 = st.columns(2)
                with p_col1:
                    st.caption("Cleaned binary mask")
                    st.image(cleaned_mask, width="stretch")
                with p_col2:
                    dist_rgb, max_dist = make_distance_preview(cleaned_mask)
                    cutoff = dist_threshold * max_dist
                    st.caption(
                        f"Distance transform map (marker cutoff: {dist_threshold:.2f} × max = {cutoff:.1f} px)"
                    )
                    st.image(dist_rgb, width="stretch")
            else:
                st.caption("Cleaned binary mask")
                st.image(cleaned_mask, width="stretch")

    # --- Zero-detection handling, PSD charts, and table/export ---
    if total_detected == 0:
        if method == METHOD_YOLO:
            st.info(
                "No objects detected with YOLOv8-seg. Pre-trained YOLOv8-seg uses COCO "
                "classes, so try lowering Confidence or switching to Watershed "
                "(Touching Particles) for microscopic images."
            )
        elif method == METHOD_WATERSHED:
            st.info(
                "No particles detected with the current settings. "
                "Try adjusting Threshold type, Invert mask, Min area, or Distance threshold."
            )
        else:
            st.info(
                "No particles detected with the current settings. "
                "Try adjusting Threshold type, Invert mask, or Min area."
            )
        return

    if metrics_df.empty:
        st.info(
            f"All {total_detected} detected particles were removed by the active filters. "
            "Try unchecking Exclude border particles, lowering Min circularity, or widening Diameter range."
        )
        return

    diameters = metrics_df[diameter_col].to_numpy(dtype=float)

    st.subheader("Particle Size Distribution")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            build_histogram_figure(
                diameters, summary["d10"], summary["d50"], summary["d90"], unit
            ),
            width="stretch",
        )
    with chart_col2:
        st.plotly_chart(
            build_cumulative_figure(
                diameters, summary["d10"], summary["d50"], summary["d90"], unit
            ),
            width="stretch",
        )
    st.plotly_chart(
        build_diameter_circularity_figure(metrics_df, diameter_col, unit),
        width="stretch",
    )

    with st.expander("Per-particle measurements", expanded=False):
        st.dataframe(metrics_df, width="stretch", hide_index=True)
        csv_bytes = metrics_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV",
            data=csv_bytes,
            file_name=f"{image_stem}_particles.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
