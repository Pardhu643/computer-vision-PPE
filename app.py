"""Automated Workplace PPE Compliance Monitor - Streamlit Dashboard."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.detector import PPEComplianceEngine
from src.reporter import export_csv, export_pdf
from src.ui import inject_custom_css, render_landing_page, render_top_navbar

ASSETS_DIR = Path("assets")
VIOLATIONS_DIR = Path("violations_log")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

st.set_page_config(
    page_title="Automated Workplace PPE Compliance Monitor",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading YOLOv8 PPE & Person tracking models...")
def get_engine() -> PPEComplianceEngine:
    """Load and cache the PPEComplianceEngine across Streamlit reruns."""
    return PPEComplianceEngine(
        ppe_weights_path="models/best.pt",
        person_weights_path="models/yolov8n.pt",
        log_dir=VIOLATIONS_DIR,
        cooldown_seconds=10.0,
    )


def _set_input_source(mode_opt: str) -> None:
    """Sync input source selection across main viewport pills and sidebar radio."""
    st.session_state.input_source = mode_opt
    st.session_state.sidebar_input_source_radio = mode_opt


def _init_session_state() -> None:
    """Initialize UI session metrics and stream state flags."""
    defaults: dict[str, Any] = {
        "active_page": "Home",
        "input_source": "Image Upload",
        "sidebar_input_source_radio": "Image Upload",
        "frames_analyzed": 0,
        "compliant_obs": 0,
        "total_obs": 0,
        "latest_stats": {
            "total_workers": 0,
            "compliant_count": 0,
            "violation_count": 0,
            "compliance_rate": 100.0,
            "inference_ms": 0.0,
        },
        "video_running": False,
        "webcam_running": False,
        "last_video_bytes": None,
        "last_image_sig": None,
        "last_annotated_rgb": None,
        "last_image_stats": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _list_assets(extensions: set[str]) -> list[Path]:
    """Return sorted sample asset paths matching allowed extensions."""
    if not ASSETS_DIR.exists():
        return []
    return sorted(p for p in ASSETS_DIR.iterdir() if p.is_file() and p.suffix.lower() in extensions)


def _update_session_metrics(stats: dict[str, Any]) -> None:
    """Update cumulative session counters and latest frame telemetry."""
    st.session_state.frames_analyzed += 1
    st.session_state.compliant_obs += int(stats.get("compliant_count", 0))
    st.session_state.total_obs += int(stats.get("total_workers", 0))
    st.session_state.latest_stats = stats


def _overall_compliance_rate() -> float:
    """Compute cumulative session compliance percentage."""
    total_obs = st.session_state.total_obs
    if total_obs <= 0:
        return float(st.session_state.latest_stats.get("compliance_rate", 100.0))
    return (st.session_state.compliant_obs / total_obs) * 100.0


def _render_kpis(
    kpi_slots: tuple[Any, Any, Any, Any],
    stats: dict[str, Any],
    total_violations: int,
) -> None:
    """Populate the 4 top KPI cards in place."""
    slot_workers, slot_rate, slot_viols, slot_latency = kpi_slots
    latency_ms = float(stats.get("inference_ms", 0.0))
    fps = (1000.0 / latency_ms) if latency_ms > 0 else 0.0
    latency_label = f"{latency_ms:.0f} ms / {fps:.1f} FPS" if latency_ms > 0 else "0 ms / 0.0 FPS"

    slot_workers.metric("Active Workers", int(stats.get("total_workers", 0)))
    slot_rate.metric("Compliance Rate (%)", f"{_overall_compliance_rate():.1f}%")
    slot_viols.metric("Total Violations Logged", total_violations)
    slot_latency.metric("Inference Latency (ms / FPS)", latency_label)


def _render_evidence_feed(evidence_slot: Any, violations_list: list[dict[str, Any]]) -> None:
    """Render the latest captured violation snapshots inside the right-hand feed."""
    with evidence_slot.container():
        if not violations_list:
            st.info("No violations captured yet. Evidence snapshots will appear here.")
            return

        for item in reversed(violations_list[-15:]):
            img_path = Path(str(item.get("image_path", "")))
            with st.container(border=True):
                st.markdown(
                    f"**Worker `{item.get('worker_id', '-')}`** &nbsp;|&nbsp; "
                    f":red[**Missing: {item.get('missing_gear', 'PPE')}**]"
                )
                st.caption(
                    f"Time: {item.get('timestamp', '')} • "
                    f"Confidence: {float(item.get('confidence', 0.0)):.0%}"
                )
                if img_path.exists():
                    st.image(str(img_path), width="stretch")


def _clear_all_logs(engine: PPEComplianceEngine) -> None:
    """Clear in-memory violation log, saved snapshots, and session counters."""
    engine.clear_log()
    if VIOLATIONS_DIR.exists():
        for snap in VIOLATIONS_DIR.glob("violation_*.jpg"):
            snap.unlink(missing_ok=True)
    st.session_state.frames_analyzed = 0
    st.session_state.compliant_obs = 0
    st.session_state.total_obs = 0
    zero_stats = {
        "total_workers": 0,
        "compliant_count": 0,
        "violation_count": 0,
        "compliance_rate": 100.0,
        "inference_ms": 0.0,
    }
    st.session_state.latest_stats = zero_stats
    if st.session_state.last_image_sig is not None:
        st.session_state.last_image_stats = zero_stats


def _render_image_mode(
    left_col: Any,
    kpi_slots: tuple[Any, Any, Any, Any],
    evidence_slot: Any,
    engine: PPEComplianceEngine,
    conf_threshold: float,
    require_helmet: bool,
    require_vest: bool,
) -> None:
    """Handle Image Upload & sample inspection inside the left viewport."""
    with left_col:
        sample_images = _list_assets(IMAGE_EXTENSIONS)
        up_col, smp_col = st.columns([1.35, 1.15])
        with up_col:
            uploaded = st.file_uploader(
                "Upload Image",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                key="img_upload",
            )
        with smp_col:
            sample_name = st.selectbox(
                "Or select sample",
                options=["None"] + [p.name for p in sample_images],
                key="img_sample",
            )

        pil_img: Image.Image | None = None
        img_sig: str | None = None
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            img_sig = f"upload:{uploaded.name}:{uploaded.size}:{conf_threshold}:{require_helmet}:{require_vest}"
        elif sample_name != "None":
            sample_path = ASSETS_DIR / sample_name
            pil_img = Image.open(sample_path).convert("RGB")
            img_sig = f"sample:{sample_name}:{conf_threshold}:{require_helmet}:{require_vest}"

        if pil_img is None:
            st.info("Upload a workplace image or choose a sample from `assets/` to analyze PPE compliance.")
            return

        rgb_np = np.array(pil_img)
        bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

        if st.session_state.last_image_sig != img_sig or st.session_state.last_annotated_rgb is None:
            annotated_bgr, stats, _ = engine.process_frame(
                bgr_np,
                conf_threshold=conf_threshold,
                require_helmet=require_helmet,
                require_vest=require_vest,
                use_tracking=False,
            )
            _update_session_metrics(stats)
            st.session_state.last_image_sig = img_sig
            st.session_state.last_image_stats = stats
            st.session_state.last_annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        else:
            stats = st.session_state.last_image_stats

        st.image(
            st.session_state.last_annotated_rgb,
            caption="Processed PPE Compliance Output",
            width="stretch",
        )

    _render_kpis(kpi_slots, stats, len(engine.violation_log))
    _render_evidence_feed(evidence_slot, engine.violation_log)


def _render_video_mode(
    left_col: Any,
    kpi_slots: tuple[Any, Any, Any, Any],
    evidence_slot: Any,
    engine: PPEComplianceEngine,
    conf_threshold: float,
    require_helmet: bool,
    require_vest: bool,
) -> None:
    """Handle Video Upload & tracked frame-by-frame processing inside the left viewport."""
    with left_col:
        sample_videos = _list_assets(VIDEO_EXTENSIONS)
        up_col, smp_col = st.columns([1.35, 1.15])
        with up_col:
            uploaded = st.file_uploader(
                "Upload Video",
                type=["mp4", "avi", "mov", "mkv"],
                key="vid_upload",
            )
        with smp_col:
            sample_name = st.selectbox(
                "Or select video",
                options=["None"] + [p.name for p in sample_videos],
                key="vid_sample",
            )

        ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 2])
        with ctrl1:
            start_clicked = st.button(
                "Start",
                type="primary",
                disabled=st.session_state.video_running,
                width="stretch",
                key="vid_start",
            )
        with ctrl2:
            stop_clicked = st.button(
                "Stop",
                disabled=not st.session_state.video_running,
                width="stretch",
                key="vid_stop",
            )
        with ctrl3:
            frame_stride = st.slider("Frame Stride", min_value=1, max_value=8, value=2, key="vid_stride")

        if start_clicked:
            engine.reset_tracker()
            st.session_state.video_running = True
            st.rerun()
        if stop_clicked:
            st.session_state.video_running = False
            st.rerun()

        video_slot = st.empty()
        progress_slot = st.empty()

        if not st.session_state.video_running:
            if st.session_state.last_video_bytes is not None:
                st.download_button(
                    label="Download Annotated Video (.mp4)",
                    data=st.session_state.last_video_bytes,
                    file_name="ppe_annotated_video.mp4",
                    mime="video/mp4",
                )
            else:
                st.info("Upload a video and click **Start** to run ByteTrack PPE compliance monitoring.")
            return

        video_path: Path | None = None
        temp_in: Path | None = None
        if uploaded is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
            tmp.write(uploaded.read())
            tmp.close()
            temp_in = Path(tmp.name)
            video_path = temp_in
        elif sample_name != "None":
            video_path = ASSETS_DIR / sample_name

        if video_path is None:
            st.session_state.video_running = False
            st.warning("Please upload a video file before clicking Start.")
            return

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            st.session_state.video_running = False
            st.error("Unable to open the selected video file.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        out_tmp.close()
        out_path = Path(out_tmp.name)
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, fps / frame_stride),
            (width, height),
        )

        frame_idx = 0
        try:
            while st.session_state.video_running and cap.isOpened():
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if (frame_idx - 1) % frame_stride != 0:
                    continue

                annotated_bgr, stats, new_viols = engine.process_frame(
                    frame_bgr,
                    conf_threshold=conf_threshold,
                    require_helmet=require_helmet,
                    require_vest=require_vest,
                    use_tracking=True,
                )
                _update_session_metrics(stats)
                writer.write(annotated_bgr)

                video_slot.image(
                    cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Frame {frame_idx}/{total_frames or '?'}",
                    width="stretch",
                )
                _render_kpis(kpi_slots, stats, len(engine.violation_log))
                if new_viols or frame_idx <= frame_stride:
                    _render_evidence_feed(evidence_slot, engine.violation_log)
                if total_frames > 0:
                    progress_slot.progress(min(1.0, frame_idx / total_frames))
        finally:
            cap.release()
            writer.release()
            st.session_state.video_running = False
            if out_path.exists() and out_path.stat().st_size > 0:
                st.session_state.last_video_bytes = out_path.read_bytes()
            out_path.unlink(missing_ok=True)
            if temp_in is not None:
                temp_in.unlink(missing_ok=True)

        st.rerun()


def _render_webcam_mode(
    left_col: Any,
    kpi_slots: tuple[Any, Any, Any, Any],
    evidence_slot: Any,
    engine: PPEComplianceEngine,
    conf_threshold: float,
    require_helmet: bool,
    require_vest: bool,
) -> None:
    """Handle Live Webcam monitoring via Browser Camera (cloud-safe) or Local OpenCV stream."""
    with left_col:
        cam_mode = st.radio(
            "Webcam Capture Method",
            options=["Browser Camera (Cloud & Local)", "Local OpenCV Stream (Local PC Only)"],
            horizontal=True,
            key="webcam_capture_method",
        )

        if cam_mode == "Browser Camera (Cloud & Local)":
            st.caption(
                "Uses your browser's camera directly over HTTPS (works on Streamlit Cloud and localhost)."
            )
            cam_photo = st.camera_input("Capture live webcam frame", key="browser_cam_input")
            if cam_photo is None:
                st.info("Allow camera permission in your browser and click **Take Photo** to analyze.")
                return

            rgb_np = np.array(Image.open(cam_photo).convert("RGB"))
            bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
            photo_id = getattr(cam_photo, "file_id", cam_photo.size)
            cam_sig = f"cam:{photo_id}:{conf_threshold}:{require_helmet}:{require_vest}"

            if st.session_state.last_image_sig != cam_sig or st.session_state.last_annotated_rgb is None:
                annotated_bgr, stats, _ = engine.process_frame(
                    bgr_np,
                    conf_threshold=conf_threshold,
                    require_helmet=require_helmet,
                    require_vest=require_vest,
                    use_tracking=False,
                )
                _update_session_metrics(stats)
                st.session_state.last_image_sig = cam_sig
                st.session_state.last_image_stats = stats
                st.session_state.last_annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            else:
                stats = st.session_state.last_image_stats

            st.image(
                st.session_state.last_annotated_rgb,
                caption="Webcam PPE Compliance Output",
                width="stretch",
            )
            _render_kpis(kpi_slots, stats, len(engine.violation_log))
            _render_evidence_feed(evidence_slot, engine.violation_log)
            return

        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            start_cam = st.button(
                "Start",
                type="primary",
                disabled=st.session_state.webcam_running,
                width="stretch",
                key="cam_start",
            )
        with c2:
            stop_cam = st.button(
                "Stop",
                disabled=not st.session_state.webcam_running,
                width="stretch",
                key="cam_stop",
            )
        with c3:
            cam_idx = int(st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1))

        if start_cam:
            engine.reset_tracker()
            st.session_state.webcam_running = True
            st.rerun()
        if stop_cam:
            st.session_state.webcam_running = False
            st.rerun()

        cam_slot = st.empty()
        if not st.session_state.webcam_running:
            st.info(
                "Click **Start** for continuous local OpenCV camera streaming "
                "(when running locally on your PC)."
            )
            return

        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            st.session_state.webcam_running = False
            st.error(
                f"Cannot open local server webcam at index {cam_idx}. "
                "If viewing on Streamlit Cloud, switch above to **Browser Camera (Cloud & Local)**."
            )
            return

        first_frame = True
        try:
            while st.session_state.webcam_running:
                ok, frame_bgr = cap.read()
                if not ok:
                    st.warning("Camera frame read failed. Stopping webcam stream.")
                    st.session_state.webcam_running = False
                    break

                annotated_bgr, stats, new_viols = engine.process_frame(
                    frame_bgr,
                    conf_threshold=conf_threshold,
                    require_helmet=require_helmet,
                    require_vest=require_vest,
                    use_tracking=True,
                )
                _update_session_metrics(stats)

                cam_slot.image(
                    cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
                    width="stretch",
                )
                _render_kpis(kpi_slots, stats, len(engine.violation_log))
                if new_viols or first_frame:
                    _render_evidence_feed(evidence_slot, engine.violation_log)
                    first_frame = False
                time.sleep(0.01)
        finally:
            cap.release()


def _render_export_buttons(
    container: Any,
    csv_bytes: bytes,
    pdf_bytes: bytes,
    key_prefix: str,
    side_by_side: bool = False,
) -> None:
    """Render one-click CSV and PDF audit report download buttons."""
    with container:
        if side_by_side:
            col_csv, col_pdf = st.columns(2)
            col_csv.download_button(
                label="Download CSV Log",
                data=csv_bytes,
                file_name="ppe_violations_log.csv",
                mime="text/csv",
                width="stretch",
                key=f"{key_prefix}_csv",
            )
            col_pdf.download_button(
                label="Download PDF Audit Report",
                data=pdf_bytes,
                file_name="workplace_safety_compliance_audit_report.pdf",
                mime="application/pdf",
                width="stretch",
                key=f"{key_prefix}_pdf",
            )
        else:
            st.download_button(
                label="Download CSV Log",
                data=csv_bytes,
                file_name="ppe_violations_log.csv",
                mime="text/csv",
                width="stretch",
                key=f"{key_prefix}_csv",
            )
            st.download_button(
                label="Download PDF Audit Report",
                data=pdf_bytes,
                file_name="workplace_safety_compliance_audit_report.pdf",
                mime="application/pdf",
                width="stretch",
                key=f"{key_prefix}_pdf",
            )


def _render_audit_page(engine: PPEComplianceEngine, csv_bytes: bytes, pdf_bytes: bytes) -> None:
    """Render dedicated Audit & Incident History view."""
    st.markdown(
        '<div class="monitor-header-pill">AUDIT ARCHIVE &bull; STRUCTURED COMPLIANCE LOG</div>',
        unsafe_allow_html=True,
    )
    st.title("Automated Workplace PPE Compliance Monitor")

    kpi_cols = st.columns(4)
    kpi_slots = tuple(col.empty() for col in kpi_cols)
    _render_kpis(kpi_slots, st.session_state.latest_stats, len(engine.violation_log))

    st.divider()
    exp_col, clr_col = st.columns([3, 1])
    with exp_col:
        _render_export_buttons(st.container(), csv_bytes, pdf_bytes, key_prefix="audit_page", side_by_side=True)
    with clr_col:
        if st.button("Clear Violation Log", width="stretch", key="audit_clear_btn"):
            _clear_all_logs(engine)
            st.rerun()

    st.subheader("Recorded Violation Incidents")
    if not engine.violation_log:
        st.info("No violations recorded yet. Switch to **Live Monitor** to inspect images, videos, or webcam feeds.")
        return

    df = pd.DataFrame(engine.violation_log)
    st.dataframe(df.iloc[::-1], width="stretch", hide_index=True)

    snap_paths = [
        Path(str(item.get("image_path", "")))
        for item in reversed(engine.violation_log)
        if item.get("image_path") and Path(str(item["image_path"])).exists()
    ]
    if snap_paths:
        st.subheader(f"Snapshot Evidence Archive ({len(snap_paths)})")
        cols = st.columns(3)
        for idx, snap in enumerate(snap_paths[:12]):
            cols[idx % 3].image(str(snap), caption=snap.name, width="stretch")


def main() -> None:
    """Render the Automated Workplace PPE Compliance Monitor application."""
    _init_session_state()
    inject_custom_css()
    engine = get_engine()

    with st.sidebar:
        st.header("Monitor Controls")
        source_options = ["Image Upload", "Video Upload", "Live Webcam"]
        input_source = st.radio(
            "Input Source",
            options=source_options,
            key="sidebar_input_source_radio",
        )
        if input_source != st.session_state.input_source:
            st.session_state.input_source = input_source
            st.session_state.active_page = "Live Monitor"
            st.rerun()
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.25,
            max_value=0.85,
            value=0.45,
            step=0.05,
        )
        st.subheader("Required PPE")
        require_helmet = st.toggle("Enforce Hardhat / Helmet", value=True)
        require_vest = st.toggle(
            "Enforce Safety Vest",
            value=engine.supports_vest,
            help="Enforce high-visibility safety vest detection on tracked workers.",
        )
        if require_vest and not engine.supports_vest:
            st.caption("Note: Loaded weights do not include a vest class; vest enforcement is standby.")

        st.divider()
        if st.button("Clear Violation Log", width="stretch"):
            _clear_all_logs(engine)
            st.rerun()

        st.subheader("Audit Exports")
        sidebar_export_slot = st.empty()

    input_source = st.session_state.input_source

    nav_target = render_top_navbar(st.session_state.active_page)
    if nav_target is not None and nav_target != st.session_state.active_page:
        st.session_state.active_page = nav_target
        st.rerun()

    rules_active = [
        name
        for name, enabled in (("Hardhat / Helmet", require_helmet), ("Safety Vest", require_vest))
        if enabled
    ]
    rules_str = ", ".join(rules_active) if rules_active else "None"

    if st.session_state.active_page == "Home":
        summary_for_landing = {
            "compliance_rate": round(_overall_compliance_rate(), 1),
            "total_violations": len(engine.violation_log),
            "frames_analyzed": st.session_state.frames_analyzed,
        }
        landing_target = render_landing_page(summary_for_landing)
        if landing_target is not None:
            st.session_state.active_page = landing_target
            st.rerun()
    elif st.session_state.active_page == "Audit":
        summary_stats = {
            "compliance_rate": round(_overall_compliance_rate(), 1),
            "total_violations": len(engine.violation_log),
            "active_workers": st.session_state.latest_stats.get("total_workers", 0),
            "frames_analyzed": st.session_state.frames_analyzed,
            "required_rules": rules_str,
        }
        _render_audit_page(engine, export_csv(engine.violation_log), export_pdf(engine.violation_log, summary_stats))
    else:
        st.markdown(
            '<div class="monitor-header-pill">LIVE COMPLIANCE WORKSPACE &bull; YOLOv8 + BYTETRACK</div>',
            unsafe_allow_html=True,
        )
        st.title("Automated Workplace PPE Compliance Monitor")

        kpi_cols = st.columns(4)
        kpi_slots = tuple(col.empty() for col in kpi_cols)
        _render_kpis(kpi_slots, st.session_state.latest_stats, len(engine.violation_log))

        st.divider()

        left_col, right_col = st.columns([0.65, 0.35], gap="large")
        with left_col:
            m_cols = st.columns(3)
            for idx, mode_opt in enumerate(("Image Upload", "Video Upload", "Live Webcam")):
                with m_cols[idx]:
                    st.button(
                        mode_opt,
                        type="primary" if input_source == mode_opt else "secondary",
                        width="stretch",
                        key=f"main_mode_{idx}",
                        on_click=_set_input_source,
                        args=(mode_opt,),
                    )

        with right_col:
            st.subheader("Violation Evidence Feed")
            scroll_box = st.container(height=540)
            with scroll_box:
                evidence_slot = st.empty()
            _render_evidence_feed(evidence_slot, engine.violation_log)

        if input_source == "Image Upload":
            st.session_state.video_running = False
            st.session_state.webcam_running = False
            _render_image_mode(
                left_col,
                kpi_slots,
                evidence_slot,
                engine,
                conf_threshold,
                require_helmet,
                require_vest,
            )
        elif input_source == "Video Upload":
            st.session_state.webcam_running = False
            _render_video_mode(
                left_col,
                kpi_slots,
                evidence_slot,
                engine,
                conf_threshold,
                require_helmet,
                require_vest,
            )
        else:
            st.session_state.video_running = False
            _render_webcam_mode(
                left_col,
                kpi_slots,
                evidence_slot,
                engine,
                conf_threshold,
                require_helmet,
                require_vest,
            )

    summary_stats = {
        "compliance_rate": round(_overall_compliance_rate(), 1),
        "total_violations": len(engine.violation_log),
        "active_workers": st.session_state.latest_stats.get("total_workers", 0),
        "frames_analyzed": st.session_state.frames_analyzed,
        "required_rules": rules_str,
    }
    csv_bytes = export_csv(engine.violation_log)
    pdf_bytes = export_pdf(engine.violation_log, summary_stats)

    _render_export_buttons(sidebar_export_slot.container(), csv_bytes, pdf_bytes, key_prefix="sidebar")

    if st.session_state.active_page == "Live Monitor":
        st.divider()
        st.subheader("Compliance Audit Export")
        _render_export_buttons(st.container(), csv_bytes, pdf_bytes, key_prefix="bottom", side_by_side=True)


if __name__ == "__main__":
    main()
