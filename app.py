"""Interactive Streamlit dashboard for the Particle Size Analyzer."""

import html
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.metrics import METRIC_COLUMNS, compute_metrics, compute_psd_summary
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
ALL_METHODS = [METHOD_CONTOURS, METHOD_WATERSHED, METHOD_YOLO]

DEFAULT_THRESHOLD_METHOD = "otsu"
DEFAULT_INVERT_MASK = True
DEFAULT_MIN_AREA = 200
DEFAULT_DIST_THRESHOLD = 0.5
DEFAULT_CONFIDENCE = 0.25

# Palette matched to .streamlit/config.toml
BG_BASE = "#0E1117"
PANEL_BG = "#161B22"
PANEL_BORDER = "#30363D"
ACCENT_TEAL = "#14B8A6"
ACCENT_TEAL_LIGHT = "#2DD4BF"
TEXT_PRIMARY = "#E6EDF3"
TEXT_MUTED = "#94A3B8"
GRID_COLOR = "rgba(148, 163, 184, 0.16)"
ZERO_LINE_COLOR = "rgba(148, 163, 184, 0.28)"
SOLIDITY_COLORSCALE = [
    [0.0, "#334155"],
    [0.4, "#0F766E"],
    [0.75, "#14B8A6"],
    [1.0, "#99F6E4"],
]

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2rem;
}
h1 {
    margin-bottom: 0.15rem;
}
.status-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem 1.35rem;
    padding: 0.5rem 0.85rem;
    margin: 0.35rem 0 0.9rem 0;
    background-color: #161B22;
    border: 1px solid #30363D;
    border-radius: 0.5rem;
    font-size: 0.86rem;
    color: #94A3B8;
}
.status-item strong {
    color: #E6EDF3;
    font-weight: 600;
}
.status-dot {
    display: inline-block;
    width: 0.45rem;
    height: 0.45rem;
    border-radius: 999px;
    background-color: #14B8A6;
    margin-right: 0.4rem;
    vertical-align: middle;
}
[data-testid="stMetric"] {
    padding: 0.15rem 0.1rem;
}
[data-testid="stMetricLabel"] p {
    color: #94A3B8;
    font-size: 0.82rem;
    font-weight: 500;
}
[data-testid="stMetricValue"] {
    color: #E6EDF3;
    font-size: 1.42rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}
</style>
"""


@st.cache_resource
def load_yolo_model(model_path: str = "yolov8n-seg.pt"):
    """Load and cache the YOLOv8-seg model so slider changes skip reloading."""
    from ultralytics import YOLO

    return YOLO(model_path)


def get_yolo_weights_arg() -> str:
    """Return local YOLOv8-seg weights path when present, else model name."""
    if DEFAULT_YOLO_WEIGHTS.is_file():
        return str(DEFAULT_YOLO_WEIGHTS)
    return "yolov8n-seg.pt"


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
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def encode_image_png(image_bgr: np.ndarray) -> bytes:
    """Encode an OpenCV BGR image into PNG bytes for download."""
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode annotated image as PNG.")
    return encoded.tobytes()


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


def _apply_slate_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    yaxis_range: list[float] | None = None,
    bargap: float | None = None,
) -> go.Figure:
    """Apply consistent dark slate styling with transparent backgrounds."""
    yaxis_cfg: dict[str, object] = dict(
        title=yaxis_title,
        gridcolor=GRID_COLOR,
        zerolinecolor=ZERO_LINE_COLOR,
        linecolor=PANEL_BORDER,
        tickfont=dict(color=TEXT_MUTED),
    )
    if yaxis_range is not None:
        yaxis_cfg["range"] = yaxis_range

    layout_kwargs: dict[str, object] = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_PRIMARY),
        title=dict(text=title, font=dict(color=TEXT_PRIMARY, size=15), x=0.0, xanchor="left"),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=GRID_COLOR,
            zerolinecolor=ZERO_LINE_COLOR,
            linecolor=PANEL_BORDER,
            tickfont=dict(color=TEXT_MUTED),
        ),
        yaxis=yaxis_cfg,
        hoverlabel=dict(
            bgcolor=PANEL_BG,
            bordercolor=PANEL_BORDER,
            font=dict(color=TEXT_PRIMARY),
        ),
        margin=dict(t=56, r=20, b=48, l=52),
    )
    if bargap is not None:
        layout_kwargs["bargap"] = bargap

    fig.update_layout(**layout_kwargs)
    return fig


def _add_percentile_lines(
    fig: go.Figure, d10: float, d50: float, d90: float, unit: str
) -> None:
    """Overlay vertical dashed lines for D10, D50, and D90 on a PSD figure."""
    specs = [
        ("D10", d10, "#94A3B8", "top left"),
        ("D50", d50, "#F59E0B", "top"),
        ("D90", d90, "#38BDF8", "top right"),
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
            annotation_bgcolor="rgba(14, 17, 23, 0.78)",
        )


def build_histogram_figure(
    diameters: np.ndarray,
    d10: float,
    d50: float,
    d90: float,
    unit: str,
    title: str = "Size Distribution Histogram",
) -> go.Figure:
    """Create a Plotly histogram of equivalent particle diameters."""
    fig = go.Figure(
        data=[
            go.Histogram(
                x=diameters,
                marker=dict(
                    color=ACCENT_TEAL,
                    line=dict(color=BG_BASE, width=1),
                ),
                opacity=0.88,
                name="Count",
                hovertemplate=f"Diameter: %{{x:.2f}} {unit}<br>Count: %{{y}}<extra></extra>",
            )
        ]
    )
    _add_percentile_lines(fig, d10, d50, d90, unit)
    return _apply_slate_layout(
        fig,
        title=title,
        xaxis_title=f"Equivalent Diameter ({unit})",
        yaxis_title="Count",
        bargap=0.06,
    )


def build_cumulative_figure(
    diameters: np.ndarray,
    d10: float,
    d50: float,
    d90: float,
    unit: str,
    title: str = "Cumulative Size Distribution",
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
                line=dict(color=ACCENT_TEAL_LIGHT, width=2.5),
                fill="tozeroy",
                fillcolor="rgba(20, 184, 166, 0.12)",
                name="Cumulative %",
                hovertemplate=f"Diameter: %{{x:.2f}} {unit}<br>Cumulative: %{{y:.1f}}%<extra></extra>",
            )
        ]
    )
    _add_percentile_lines(fig, d10, d50, d90, unit)
    return _apply_slate_layout(
        fig,
        title=title,
        xaxis_title=f"Equivalent Diameter ({unit})",
        yaxis_title="Cumulative %",
        yaxis_range=[0, 105],
    )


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
                    colorscale=SOLIDITY_COLORSCALE,
                    cmin=0.0,
                    cmax=1.0,
                    opacity=0.9,
                    line=dict(width=1, color="rgba(14, 17, 23, 0.7)"),
                    colorbar=dict(
                        title=dict(text="Solidity", font=dict(color=TEXT_PRIMARY)),
                        tickfont=dict(color=TEXT_MUTED),
                    ),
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
    return _apply_slate_layout(
        fig,
        title="Diameter vs. Circularity",
        xaxis_title=f"Equivalent Diameter ({unit})",
        yaxis_title="Circularity",
        yaxis_range=[0.0, 1.05],
    )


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


def run_segmentation(
    image_bgr: np.ndarray,
    method: str,
    *,
    threshold_method: str,
    invert_mask: bool,
    min_area: int,
    dist_threshold: float,
    confidence: float,
    yolo_model: object | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray | None]:
    """Run preprocessing (when needed) and the requested segmentation method."""
    if method in (METHOD_CONTOURS, METHOD_WATERSHED):
        gray = to_grayscale(image_bgr)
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
                image_bgr,
                cleaned_mask,
                min_area=min_area,
            )
        else:
            annotated_bgr, contours = segment_watershed(
                image_bgr,
                cleaned_mask,
                dist_threshold=dist_threshold,
                min_area=min_area,
            )
        return annotated_bgr, contours, cleaned_mask

    model = yolo_model if yolo_model is not None else load_yolo_model(get_yolo_weights_arg())
    annotated_bgr, contours = segment_yolo(
        image_bgr,
        conf=confidence,
        model=model,
    )
    return annotated_bgr, contours, None


def apply_particle_filters(
    contours: list[np.ndarray],
    raw_metrics_df: pd.DataFrame,
    image_shape: tuple[int, ...],
    *,
    exclude_border: bool,
    min_circularity: float,
    diameter_col: str,
    diameter_range: tuple[float, float] | None,
) -> tuple[list[np.ndarray], int]:
    """Apply border, circularity, and diameter range filters consistently."""
    kept_border_ids = (
        {id(c) for c in filter_border_contours(contours, image_shape, margin=1)}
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

    removed_count = len(contours) - len(filtered_contours)
    return filtered_contours, removed_count


def compute_mean_circularity(metrics_df: pd.DataFrame) -> float:
    """Return mean circularity for a metrics DataFrame, or 0.0 when empty."""
    if metrics_df.empty:
        return 0.0
    return float(metrics_df["circularity"].mean())


def format_status_bar(
    image: np.ndarray | None,
    crop_pct: int,
    method: str,
    um_per_px: float,
    unit: str,
) -> str:
    """Build compact HTML metadata strip displayed below the page title."""
    if image is None:
        dims_text = "No image loaded"
    else:
        h, w = image.shape[:2]
        dims_text = f"{w} × {h} px"
        if crop_pct > 0:
            dims_text += f" (cropped {crop_pct}%)"

    safe_dims = html.escape(dims_text)
    safe_method = html.escape(method)
    safe_scale = html.escape(f"{um_per_px:.4f} µm/px ({unit})")

    return (
        '<div class="status-bar">'
        f'<span class="status-item"><span class="status-dot"></span>Image: <strong>{safe_dims}</strong></span>'
        f'<span class="status-item">Method: <strong>{safe_method}</strong></span>'
        f'<span class="status-item">Scale: <strong>{safe_scale}</strong></span>'
        "</div>"
    )


def render_kpi_cards(summary: dict[str, float | int | str], unit: str) -> None:
    """Render five bordered KPI metric cards."""
    cards = [
        ("Total Count", f"{summary['total_count']}"),
        ("Mean Diameter", f"{summary['mean_diameter']:.2f} {unit}"),
        ("D10", f"{summary['d10']:.2f} {unit}"),
        ("D50 (Median)", f"{summary['d50']:.2f} {unit}"),
        ("D90", f"{summary['d90']:.2f} {unit}"),
    ]
    columns = st.columns(len(cards))
    for col, (label, value) in zip(columns, cards):
        with col:
            with st.container(border=True):
                st.metric(label, value)


def _unique_label(name: str, seen: dict[str, int]) -> str:
    """Deduplicate repeated batch filenames while leaving unique names unchanged."""
    count = seen.get(name, 0) + 1
    seen[name] = count
    if count == 1:
        return name
    stem = Path(name).stem
    suffix = Path(name).suffix
    return f"{stem} ({count}){suffix}"


def _format_filter_note(
    exclude_border: bool,
    min_circularity: float,
    diameter_range: tuple[float, float] | None,
    unit: str,
) -> str:
    """Summarize active filters for benchmark and batch status captions."""
    parts: list[str] = []
    if exclude_border:
        parts.append("border excluded")
    if min_circularity > 0.0:
        parts.append(f"circularity ≥ {min_circularity:.2f}")
    if diameter_range is not None:
        parts.append(f"diameter {diameter_range[0]:.2f}–{diameter_range[1]:.2f} {unit}")
    return ", ".join(parts) if parts else "none"


def main() -> None:
    st.set_page_config(page_title="Particle Size Analyzer", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.title("Particle Size Analyzer")
    st.caption(
        "Segment particles, apply pixel-to-micron calibration, and inspect size distribution metrics."
    )
    status_slot = st.empty()

    sample_files = list_sample_images(SAMPLE_DIR)

    # --- Sidebar controls ---
    with st.sidebar:
        st.header("Controls")

        raw_image: np.ndarray | None = None
        image_stem = "analysis"
        image_notice: tuple[str, str] | None = None

        with st.expander("Image & Crop", expanded=True):
            source = st.radio("Image source", ["Sample image", "Upload image"])

            if source == "Sample image":
                if not sample_files:
                    image_notice = ("warning", "No supported images found in sample_images/.")
                else:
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
                    if raw_image is None:
                        image_notice = ("error", f"Could not decode {selected_path.name}.")
            else:
                uploaded = st.file_uploader(
                    "Upload image",
                    type=["jpg", "jpeg", "png"],
                )
                if uploaded is None:
                    image_notice = ("info", "Upload a .jpg, .jpeg, or .png image to start.")
                else:
                    raw_image = load_image_from_upload(uploaded)
                    image_stem = Path(uploaded.name).stem
                    if raw_image is None:
                        image_notice = ("error", f"Could not decode {uploaded.name}.")

            crop_pct = st.slider(
                "Crop bottom bar (%)",
                min_value=0,
                max_value=25,
                value=0,
                step=1,
                help="Trim bottom scale or metadata strips before detection.",
            )

        with st.expander("Segmentation", expanded=True):
            method = st.selectbox(
                "Method",
                ALL_METHODS,
                index=1,
            )

            threshold_method = DEFAULT_THRESHOLD_METHOD
            invert_mask = DEFAULT_INVERT_MASK
            min_area = DEFAULT_MIN_AREA
            dist_threshold = DEFAULT_DIST_THRESHOLD
            confidence = DEFAULT_CONFIDENCE

            if method in (METHOD_CONTOURS, METHOD_WATERSHED):
                threshold_method = st.radio(
                    "Threshold type",
                    ["otsu", "adaptive"],
                    horizontal=True,
                )
                invert_mask = st.checkbox(
                    "Invert mask",
                    value=DEFAULT_INVERT_MASK,
                    help=(
                        "Check for dark objects on a light background. "
                        "Uncheck for bright objects on a dark background."
                    ),
                )
                min_area = st.slider(
                    "Min area (px²)",
                    min_value=0,
                    max_value=10000,
                    value=DEFAULT_MIN_AREA,
                    step=50,
                )
                if method == METHOD_WATERSHED:
                    dist_threshold = st.slider(
                        "Distance threshold",
                        min_value=0.2,
                        max_value=0.8,
                        value=DEFAULT_DIST_THRESHOLD,
                        step=0.05,
                    )
            else:
                confidence = st.slider(
                    "Confidence",
                    min_value=0.1,
                    max_value=0.9,
                    value=DEFAULT_CONFIDENCE,
                    step=0.05,
                )

        with st.expander("Calibration", expanded=False):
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

        with st.expander("Filters", expanded=False):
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

    # --- Single-image preprocessing and segmentation ---
    cropped_bgr: np.ndarray | None = None
    annotated_bgr: np.ndarray | None = None
    display_annotated_bgr: np.ndarray | None = None
    cleaned_mask: np.ndarray | None = None
    contours: list[np.ndarray] = []
    filtered_contours: list[np.ndarray] = []
    metrics_df = pd.DataFrame(columns=METRIC_COLUMNS)
    summary = compute_psd_summary(metrics_df, diameter_col=diameter_col)
    total_detected = 0
    removed_count = 0
    diameter_range: tuple[float, float] | None = None
    shared_diameter_range: tuple[float, float] | None = None

    if raw_image is not None:
        cropped_bgr = crop_bottom_bar(raw_image, crop_pct)
        annotated_bgr, contours, cleaned_mask = run_segmentation(
            cropped_bgr,
            method,
            threshold_method=threshold_method,
            invert_mask=invert_mask,
            min_area=min_area,
            dist_threshold=dist_threshold,
            confidence=confidence,
        )
        total_detected = len(contours)
        raw_metrics_df = compute_metrics(contours, um_per_px=um_per_px)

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
                    if diameter_range[0] > slider_min or diameter_range[1] < slider_max:
                        shared_diameter_range = diameter_range
                else:
                    st.caption(f"Diameter range ({unit}): {slider_min:.2f} {unit} (single value)")

        filtered_contours, removed_count = apply_particle_filters(
            contours,
            raw_metrics_df,
            cropped_bgr.shape,
            exclude_border=exclude_border,
            min_circularity=min_circularity,
            diameter_col=diameter_col,
            diameter_range=diameter_range,
        )
        # Keep the original render (Watershed red ridges / YOLO scores) when nothing was dropped
        if removed_count == 0:
            display_annotated_bgr = annotated_bgr
        else:
            display_annotated_bgr = render_filtered_annotations(
                cropped_bgr, filtered_contours, method
            )

        metrics_df = compute_metrics(filtered_contours, um_per_px=um_per_px)
        summary = compute_psd_summary(metrics_df, diameter_col=diameter_col)
    else:
        with diameter_filter_slot:
            st.caption("Load an image to set diameter range.")

    status_slot.markdown(
        format_status_bar(cropped_bgr, crop_pct, method, um_per_px, unit),
        unsafe_allow_html=True,
    )

    tab_single, tab_compare, tab_batch = st.tabs(
        ["Single Image", "Compare Methods", "Batch Analysis"]
    )

    # --- Tab 1: Single Image ---
    with tab_single:
        if cropped_bgr is None or display_annotated_bgr is None:
            level, msg = image_notice or ("info", "Select or upload an image in the sidebar.")
            if level == "warning":
                st.warning(msg)
            elif level == "error":
                st.error(msg)
            else:
                st.info(msg)
        else:
            render_kpi_cards(summary, unit)
            if removed_count > 0:
                st.caption(
                    f"Showing {len(filtered_contours)} of {total_detected} detected particles "
                    f"({removed_count} filtered out)."
                )

            col_orig, col_ann = st.columns(2)
            with col_orig:
                with st.container(border=True):
                    st.subheader("Original (cropped)")
                    st.image(bgr_to_rgb(cropped_bgr), width="stretch")
                    if crop_pct > 0:
                        h, w = cropped_bgr.shape[:2]
                        st.caption(f"Cropped size: {w} × {h} px ({crop_pct}% trimmed from bottom)")
            with col_ann:
                with st.container(border=True):
                    st.subheader("Annotated output")
                    st.image(bgr_to_rgb(display_annotated_bgr), width="stretch")
                    st.download_button(
                        label="Download Annotated PNG",
                        data=encode_image_png(display_annotated_bgr),
                        file_name=f"{image_stem}_annotated.png",
                        mime="image/png",
                        key="download_annotated_png",
                    )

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
            elif metrics_df.empty:
                st.info(
                    f"All {total_detected} detected particles were removed by the active filters. "
                    "Try unchecking Exclude border particles, lowering Min circularity, or widening Diameter range."
                )
            else:
                diameters = metrics_df[diameter_col].to_numpy(dtype=float)

                st.subheader("Particle Size Distribution")
                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    with st.container(border=True):
                        st.plotly_chart(
                            build_histogram_figure(
                                diameters, summary["d10"], summary["d50"], summary["d90"], unit
                            ),
                            width="stretch",
                            theme=None,
                            key="single_hist",
                        )
                with chart_col2:
                    with st.container(border=True):
                        st.plotly_chart(
                            build_cumulative_figure(
                                diameters, summary["d10"], summary["d50"], summary["d90"], unit
                            ),
                            width="stretch",
                            theme=None,
                            key="single_cum",
                        )
                with st.container(border=True):
                    st.plotly_chart(
                        build_diameter_circularity_figure(metrics_df, diameter_col, unit),
                        width="stretch",
                        theme=None,
                        key="single_scatter",
                    )

                with st.expander("Per-particle measurements", expanded=False):
                    st.dataframe(metrics_df, width="stretch", hide_index=True)
                    csv_bytes = metrics_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download CSV",
                        data=csv_bytes,
                        file_name=f"{image_stem}_particles.csv",
                        mime="text/csv",
                        key="download_single_csv",
                    )

    # --- Tab 2: Compare Methods ---
    with tab_compare:
        if cropped_bgr is None:
            level, msg = image_notice or ("info", "Select or upload an image to compare methods.")
            if level == "warning":
                st.warning(msg)
            elif level == "error":
                st.error(msg)
            else:
                st.info(msg)
        else:
            st.write(
                "Run Basic Contours, Watershed (Touching Particles), and YOLOv8-seg side by side "
                "on the current image."
            )
            filter_note = _format_filter_note(
                exclude_border, min_circularity, shared_diameter_range, unit
            )
            if method == METHOD_YOLO:
                param_note = (
                    f"Contours/Watershed use default preprocessing ({threshold_method}, "
                    f"invert={invert_mask}, min area={min_area} px², dist={dist_threshold:.2f}). "
                    f"YOLOv8-seg confidence={confidence:.2f}. "
                )
            elif method == METHOD_CONTOURS:
                param_note = (
                    f"Watershed uses default distance threshold={dist_threshold:.2f}; "
                    f"YOLOv8-seg uses default confidence={confidence:.2f}. "
                )
            else:
                param_note = f"YOLOv8-seg uses default confidence={confidence:.2f}. "

            st.caption(
                param_note
                + f"Active filters: {filter_note}. "
                "YOLOv8-seg weights are cached before timing so Runtime (ms) measures inference."
            )

            compare_signature = (
                image_stem,
                cropped_bgr.shape,
                crop_pct,
                threshold_method,
                invert_mask,
                min_area,
                round(dist_threshold, 4),
                round(confidence, 4),
                round(um_per_px, 8),
                exclude_border,
                round(min_circularity, 6),
                shared_diameter_range,
            )

            if st.button("Run comparison", type="primary", key="run_comparison_btn"):
                with st.spinner("Running all three segmentation methods..."):
                    yolo_model = load_yolo_model(get_yolo_weights_arg())
                    comparison_items = []
                    for cmp_method in ALL_METHODS:
                        t0 = time.perf_counter()
                        cmp_annotated, cmp_contours, _ = run_segmentation(
                            cropped_bgr,
                            cmp_method,
                            threshold_method=threshold_method,
                            invert_mask=invert_mask,
                            min_area=min_area,
                            dist_threshold=dist_threshold,
                            confidence=confidence,
                            yolo_model=yolo_model,
                        )
                        runtime_ms = (time.perf_counter() - t0) * 1000.0

                        cmp_raw_df = compute_metrics(cmp_contours, um_per_px=um_per_px)
                        cmp_kept, cmp_removed = apply_particle_filters(
                            cmp_contours,
                            cmp_raw_df,
                            cropped_bgr.shape,
                            exclude_border=exclude_border,
                            min_circularity=min_circularity,
                            diameter_col=diameter_col,
                            diameter_range=shared_diameter_range,
                        )
                        cmp_display = (
                            cmp_annotated
                            if cmp_removed == 0
                            else render_filtered_annotations(cropped_bgr, cmp_kept, cmp_method)
                        )
                        cmp_df = compute_metrics(cmp_kept, um_per_px=um_per_px)
                        cmp_summary = compute_psd_summary(cmp_df, diameter_col=diameter_col)

                        comparison_items.append(
                            {
                                "method": cmp_method,
                                "annotated_bgr": cmp_display,
                                "detected": len(cmp_contours),
                                "kept": len(cmp_kept),
                                "mean_diameter": float(cmp_summary["mean_diameter"]),
                                "d50": float(cmp_summary["d50"]),
                                "mean_circularity": compute_mean_circularity(cmp_df),
                                "runtime_ms": runtime_ms,
                            }
                        )

                st.session_state["comparison_results"] = {
                    "signature": compare_signature,
                    "unit": unit,
                    "items": comparison_items,
                }

            stored_cmp = st.session_state.get("comparison_results")
            if stored_cmp is None:
                st.info("Click Run comparison to benchmark all three methods on the current image.")
            else:
                if stored_cmp["signature"] != compare_signature:
                    st.caption("Settings changed since the last run. Click Run comparison to update.")

                cmp_unit = stored_cmp["unit"]
                cmp_items = stored_cmp["items"]

                vis_cols = st.columns(3)
                for col, item in zip(vis_cols, cmp_items):
                    with col:
                        with st.container(border=True):
                            st.markdown(f"**{item['method']}**")
                            count_text = (
                                f"{item['kept']} particles"
                                if item["kept"] == item["detected"]
                                else f"{item['kept']}/{item['detected']} kept"
                            )
                            st.caption(f"{item['runtime_ms']:.1f} ms · {count_text}")
                            st.image(bgr_to_rgb(item["annotated_bgr"]), width="stretch")

                mean_col = f"Mean Diameter ({cmp_unit})"
                d50_col = f"D50 ({cmp_unit})"
                bench_df = pd.DataFrame(
                    [
                        {
                            "Method": item["method"],
                            "Count": item["kept"],
                            mean_col: item["mean_diameter"],
                            d50_col: item["d50"],
                            "Mean Circularity": item["mean_circularity"],
                            "Runtime (ms)": item["runtime_ms"],
                        }
                        for item in cmp_items
                    ]
                )
                with st.container(border=True):
                    st.subheader("Method Benchmark")
                    st.dataframe(
                        bench_df,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Count": st.column_config.NumberColumn(format="%d"),
                            mean_col: st.column_config.NumberColumn(format="%.2f"),
                            d50_col: st.column_config.NumberColumn(format="%.2f"),
                            "Mean Circularity": st.column_config.NumberColumn(format="%.3f"),
                            "Runtime (ms)": st.column_config.NumberColumn(format="%.1f"),
                        },
                    )

    # --- Tab 3: Batch Analysis ---
    with tab_batch:
        st.write(
            "Select multiple sample images or upload images to pool particle measurements "
            "using the active method, calibration, and filters."
        )

        with st.container(border=True):
            b_col1, b_col2 = st.columns(2)
            with b_col1:
                batch_samples = st.multiselect(
                    "Sample images",
                    options=sample_files,
                    default=[],
                    format_func=lambda p: p.name,
                    key="batch_sample_select",
                )
            with b_col2:
                batch_uploads = st.file_uploader(
                    "Upload images",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    key="batch_upload_files",
                )

        batch_entries: list[tuple[str, str, object]] = []
        seen_names: dict[str, int] = {}
        for sample_path in batch_samples:
            label = _unique_label(sample_path.name, seen_names)
            batch_entries.append(("sample", label, sample_path))
        for uploaded_file in batch_uploads or []:
            label = _unique_label(uploaded_file.name, seen_names)
            batch_entries.append(("upload", label, uploaded_file))

        batch_filter_note = _format_filter_note(
            exclude_border, min_circularity, shared_diameter_range, unit
        )
        st.caption(
            f"Active settings: {method} · {um_per_px:.4f} µm/px ({unit}) · "
            f"crop {crop_pct}% · filters: {batch_filter_note}."
        )

        entry_sig = tuple(
            (kind, label, obj.name if kind == "sample" else getattr(obj, "size", 0))
            for kind, label, obj in batch_entries
        )
        batch_signature = (
            entry_sig,
            crop_pct,
            method,
            threshold_method,
            invert_mask,
            min_area,
            round(dist_threshold, 4),
            round(confidence, 4),
            round(um_per_px, 8),
            exclude_border,
            round(min_circularity, 6),
            shared_diameter_range,
        )

        if st.button(
            "Run batch analysis",
            type="primary",
            disabled=not batch_entries,
            key="run_batch_btn",
        ):
            with st.spinner(f"Processing {len(batch_entries)} image(s) with {method}..."):
                batch_yolo = (
                    load_yolo_model(get_yolo_weights_arg())
                    if method == METHOD_YOLO
                    else None
                )
                pooled_frames: list[pd.DataFrame] = []
                summary_rows: list[dict[str, object]] = []
                gallery_items: list[dict[str, object]] = []
                decode_warnings: list[str] = []
                total_batch_detected = 0
                total_batch_kept = 0
                total_batch_removed = 0

                for kind, label, source_obj in batch_entries:
                    img = (
                        load_image_from_path(source_obj)
                        if kind == "sample"
                        else load_image_from_upload(source_obj)
                    )
                    if img is None:
                        decode_warnings.append(f"Could not decode {label}; skipped.")
                        summary_rows.append(
                            {
                                "Image": label,
                                "Detected": 0,
                                "Kept": 0,
                                "mean_diameter": 0.0,
                                "d50": 0.0,
                                "mean_circularity": 0.0,
                                "Status": "Decode error",
                            }
                        )
                        continue

                    batch_cropped = crop_bottom_bar(img, crop_pct)
                    b_annotated, b_contours, _ = run_segmentation(
                        batch_cropped,
                        method,
                        threshold_method=threshold_method,
                        invert_mask=invert_mask,
                        min_area=min_area,
                        dist_threshold=dist_threshold,
                        confidence=confidence,
                        yolo_model=batch_yolo,
                    )
                    b_raw_df = compute_metrics(b_contours, um_per_px=um_per_px)
                    b_kept, b_removed = apply_particle_filters(
                        b_contours,
                        b_raw_df,
                        batch_cropped.shape,
                        exclude_border=exclude_border,
                        min_circularity=min_circularity,
                        diameter_col=diameter_col,
                        diameter_range=shared_diameter_range,
                    )
                    b_display = (
                        b_annotated
                        if b_removed == 0
                        else render_filtered_annotations(batch_cropped, b_kept, method)
                    )
                    b_df = compute_metrics(b_kept, um_per_px=um_per_px)
                    b_summary = compute_psd_summary(b_df, diameter_col=diameter_col)

                    total_batch_detected += len(b_contours)
                    total_batch_kept += len(b_kept)
                    total_batch_removed += b_removed

                    if len(b_contours) == 0:
                        status_label = "0 detected"
                    elif b_df.empty:
                        status_label = "All filtered"
                    else:
                        status_label = "OK"
                        frame_with_source = b_df.copy()
                        frame_with_source.insert(0, "source_image", label)
                        pooled_frames.append(frame_with_source)

                    summary_rows.append(
                        {
                            "Image": label,
                            "Detected": len(b_contours),
                            "Kept": len(b_kept),
                            "mean_diameter": float(b_summary["mean_diameter"]),
                            "d50": float(b_summary["d50"]),
                            "mean_circularity": compute_mean_circularity(b_df),
                            "Status": status_label,
                        }
                    )
                    gallery_items.append(
                        {
                            "label": label,
                            "annotated_bgr": b_display,
                            "detected": len(b_contours),
                            "kept": len(b_kept),
                            "status": status_label,
                        }
                    )

                pooled_df = (
                    pd.concat(pooled_frames, ignore_index=True)
                    if pooled_frames
                    else pd.DataFrame(columns=["source_image", *METRIC_COLUMNS])
                )

            st.session_state["batch_results"] = {
                "signature": batch_signature,
                "unit": unit,
                "diameter_col": diameter_col,
                "image_count": len(batch_entries),
                "summary_rows": summary_rows,
                "gallery_items": gallery_items,
                "pooled_df": pooled_df,
                "warnings": decode_warnings,
                "total_detected": total_batch_detected,
                "total_kept": total_batch_kept,
                "total_removed": total_batch_removed,
            }

        stored_batch = st.session_state.get("batch_results")
        if stored_batch is None:
            st.info("Select sample images or upload files above, then click Run batch analysis.")
        else:
            for warning_msg in stored_batch["warnings"]:
                st.warning(warning_msg)
            if stored_batch["signature"] != batch_signature:
                st.caption(
                    "Selection or settings changed since the last run. "
                    "Click Run batch analysis to update."
                )

            b_unit = stored_batch["unit"]
            b_diam_col = stored_batch["diameter_col"]
            pooled_df = stored_batch["pooled_df"]
            pooled_summary = compute_psd_summary(pooled_df, diameter_col=b_diam_col)

            render_kpi_cards(pooled_summary, b_unit)
            caption_parts = [
                f"{stored_batch['image_count']} image(s) processed",
                f"{stored_batch['total_kept']} of {stored_batch['total_detected']} particles kept",
            ]
            if stored_batch["total_removed"] > 0:
                caption_parts.append(f"{stored_batch['total_removed']} filtered out")
            st.caption(" · ".join(caption_parts))

            if not pooled_df.empty:
                pooled_diameters = pooled_df[b_diam_col].to_numpy(dtype=float)
                st.subheader("Combined Particle Size Distribution")
                bp_col1, bp_col2 = st.columns(2)
                with bp_col1:
                    with st.container(border=True):
                        st.plotly_chart(
                            build_histogram_figure(
                                pooled_diameters,
                                pooled_summary["d10"],
                                pooled_summary["d50"],
                                pooled_summary["d90"],
                                b_unit,
                                title="Pooled Size Distribution Histogram",
                            ),
                            width="stretch",
                            theme=None,
                            key="batch_hist",
                        )
                with bp_col2:
                    with st.container(border=True):
                        st.plotly_chart(
                            build_cumulative_figure(
                                pooled_diameters,
                                pooled_summary["d10"],
                                pooled_summary["d50"],
                                pooled_summary["d90"],
                                b_unit,
                                title="Pooled Cumulative Size Distribution",
                            ),
                            width="stretch",
                            theme=None,
                            key="batch_cum",
                        )
            else:
                st.info("No particles remained across the selected images with the current settings.")

            b_mean_col = f"Mean Diameter ({b_unit})"
            b_d50_col = f"D50 ({b_unit})"
            per_image_df = pd.DataFrame(
                [
                    {
                        "Image": row["Image"],
                        "Detected": row["Detected"],
                        "Kept": row["Kept"],
                        b_mean_col: row["mean_diameter"],
                        b_d50_col: row["d50"],
                        "Mean Circularity": row["mean_circularity"],
                        "Status": row["Status"],
                    }
                    for row in stored_batch["summary_rows"]
                ]
            )
            with st.container(border=True):
                st.subheader("Per-Image Summary")
                st.dataframe(
                    per_image_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Detected": st.column_config.NumberColumn(format="%d"),
                        "Kept": st.column_config.NumberColumn(format="%d"),
                        b_mean_col: st.column_config.NumberColumn(format="%.2f"),
                        b_d50_col: st.column_config.NumberColumn(format="%.2f"),
                        "Mean Circularity": st.column_config.NumberColumn(format="%.3f"),
                    },
                )

            if not pooled_df.empty:
                pooled_csv = pooled_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Pooled CSV",
                    data=pooled_csv,
                    file_name="batch_particles_pooled.csv",
                    mime="text/csv",
                    key="download_batch_csv",
                )
                with st.expander("Pooled per-particle measurements", expanded=False):
                    st.dataframe(pooled_df, width="stretch", hide_index=True)

            gallery_items = stored_batch["gallery_items"]
            if gallery_items:
                st.subheader("Annotated Output Gallery")
                for start_idx in range(0, len(gallery_items), 3):
                    row_items = gallery_items[start_idx : start_idx + 3]
                    g_cols = st.columns(3)
                    for col, item in zip(g_cols, row_items):
                        with col:
                            with st.container(border=True):
                                st.markdown(f"**{item['label']}**")
                                st.caption(
                                    f"{item['kept']}/{item['detected']} kept · {item['status']}"
                                )
                                st.image(bgr_to_rgb(item["annotated_bgr"]), width="stretch")


if __name__ == "__main__":
    main()
