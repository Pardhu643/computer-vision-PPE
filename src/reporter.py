"""Violation reporting module for CSV export and fpdf2 PDF audit report generation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fpdf import FPDF
from PIL import Image

LOG_COLUMNS = [
    "timestamp",
    "worker_id",
    "missing_gear",
    "confidence",
    "image_path",
]


def _latin1_safe(text: object) -> str:
    """Sanitize text for core FPDF Helvetica font (Latin-1)."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


def export_csv(violations_list: list[dict[str, Any]]) -> bytes:
    """Convert violation records into UTF-8 CSV bytes for Streamlit download."""
    if not violations_list:
        df = pd.DataFrame(columns=LOG_COLUMNS)
    else:
        df = pd.DataFrame(violations_list)
        for col in LOG_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        df = df[LOG_COLUMNS]
    return df.to_csv(index=False).encode("utf-8")


def export_pdf(
    violations_list: list[dict[str, Any]],
    summary_stats: dict[str, Any] | None = None,
) -> bytes:
    """Generate a formatted Workplace Safety Compliance Audit Report PDF via fpdf2."""
    stats = summary_stats or {}
    total_violations = int(stats.get("total_violations", len(violations_list)))
    compliance_rate = float(stats.get("compliance_rate", 100.0))
    frames_analyzed = int(stats.get("frames_analyzed", 0))
    active_workers = int(stats.get("active_workers", 0))
    required_rules = stats.get("required_rules", "Helmet")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(20, 32, 50)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(
        0,
        14,
        _latin1_safe("Workplace Safety Compliance Audit Report"),
        ln=True,
        fill=True,
        align="C",
    )

    pdf.ln(3)
    pdf.set_text_color(65, 65, 65)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        _latin1_safe(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"),
        ln=True,
    )
    pdf.cell(0, 6, _latin1_safe(f"Enforced PPE Policy: {required_rules}"), ln=True)
    pdf.ln(4)

    # Summary KPIs
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(20, 32, 50)
    pdf.cell(0, 8, "Compliance Summary", ln=True)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 30, 30)
    kpi_rows = [
        ("Overall Compliance Rate", f"{compliance_rate:.1f}%"),
        ("Total Violations Logged", str(total_violations)),
        ("Last Active Worker Count", str(active_workers)),
        ("Total Frames / Images Analyzed", str(frames_analyzed)),
    ]
    for label, val in kpi_rows:
        pdf.cell(90, 7, _latin1_safe(label), border=1)
        pdf.cell(50, 7, _latin1_safe(val), border=1, ln=True)

    # Structured Incidents Table
    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(20, 32, 50)
    pdf.cell(0, 8, "Recorded PPE Violation Incidents", ln=True)

    if not violations_list:
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(0, 7, "No PPE compliance violations were recorded during this audit.", ln=True)
    else:
        col_widths = [44, 28, 52, 26, 40]
        headers = ["Timestamp", "Worker ID", "Missing Gear", "Confidence", "Snapshot File"]
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(230, 236, 244)
        pdf.set_text_color(20, 32, 50)
        for w, h in zip(col_widths, headers):
            pdf.cell(w, 7, h, border=1, fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(30, 30, 30)
        for item in violations_list:
            img_name = Path(str(item.get("image_path", ""))).name or "-"
            cells = [
                str(item.get("timestamp", ""))[:19],
                str(item.get("worker_id", ""))[:14],
                str(item.get("missing_gear", ""))[:26],
                f"{float(item.get('confidence', 0.0)):.2f}",
                img_name[:20],
            ]
            for w, val in zip(col_widths, cells):
                pdf.cell(w, 6.5, _latin1_safe(val), border=1)
            pdf.ln()

        # Embedded Thumbnail Snapshots (up to 10 most recent violations)
        recent_with_images = [
            v
            for v in reversed(violations_list)
            if v.get("image_path") and Path(str(v["image_path"])).exists()
        ][:10]

        if recent_with_images:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(20, 32, 50)
            pdf.cell(
                0,
                8,
                f"Violation Snapshot Evidence (Latest {len(recent_with_images)})",
                ln=True,
            )
            pdf.ln(3)

            col_x = [10, 108]
            thumb_w = 88
            row_start_y = pdf.get_y()
            max_row_bottom = row_start_y

            for idx, item in enumerate(recent_with_images):
                col_idx = idx % 2
                if col_idx == 0 and idx > 0:
                    pdf.set_y(max_row_bottom + 6)
                    if pdf.get_y() > 215:
                        pdf.add_page()
                    row_start_y = pdf.get_y()
                    max_row_bottom = row_start_y

                x_pos = col_x[col_idx]
                pdf.set_xy(x_pos, row_start_y)
                pdf.set_font("Helvetica", "B", 8.5)
                pdf.set_text_color(35, 35, 35)
                caption = (
                    f"{item.get('timestamp', '')} | ID: {item.get('worker_id', '')} | "
                    f"Missing: {item.get('missing_gear', '')}"
                )
                pdf.cell(thumb_w, 5, _latin1_safe(caption[:50]), ln=False)

                img_y = row_start_y + 6
                img_path_str = str(item["image_path"])
                try:
                    with Image.open(img_path_str) as im:
                        w_px, h_px = im.size
                    thumb_h = thumb_w * (h_px / max(1, w_px))
                except Exception:
                    thumb_h = 56.0
                if img_y + thumb_h > 275:
                    pdf.add_page()
                    row_start_y = pdf.get_y()
                    pdf.set_xy(x_pos, row_start_y)
                    pdf.cell(thumb_w, 5, _latin1_safe(caption[:50]), ln=False)
                    img_y = row_start_y + 6
                    max_row_bottom = img_y
                pdf.image(img_path_str, x=x_pos, y=img_y, w=thumb_w)
                max_row_bottom = max(max_row_bottom, img_y + thumb_h)

    raw = pdf.output()
    return bytes(raw) if isinstance(raw, (bytes, bytearray)) else str(raw).encode("latin-1")
