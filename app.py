"""Interactive Streamlit dashboard for the Particle Size Analyzer."""

import math
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.metrics import compute_metrics, compute_psd_summary
from core.preprocessing import (
    apply_gaussian_blur,
    apply_threshold,
    clean_mask,
    to_grayscale,
)
from core.segmentation import detect_contours, segment_watershed, segment_yolo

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
            selected_path = st.selectbox(
                "Sample file",
                sample_files,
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
        um_per_px = st.number_input(
            "µm per pixel",
            min_value=0.0001,
            value=1.0,
            step=0.1,
            format="%.4f",
        )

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

    metrics_df = compute_metrics(contours, um_per_px=um_per_px)
    summary = compute_psd_summary(metrics_df, diameter_col=diameter_col)

    # --- Summary metrics row ---
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Count", f"{summary['total_count']}")
    m2.metric("Mean Diameter", f"{summary['mean_diameter']:.2f} {unit}")
    m3.metric("D10", f"{summary['d10']:.2f} {unit}")
    m4.metric("D50 (Median)", f"{summary['d50']:.2f} {unit}")
    m5.metric("D90", f"{summary['d90']:.2f} {unit}")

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
        st.image(bgr_to_rgb(annotated_bgr), width="stretch")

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
    if metrics_df.empty:
        st.info(
            "No particles detected with the current settings. "
            "Try adjusting threshold type, Invert mask, Min area, or Confidence."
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
