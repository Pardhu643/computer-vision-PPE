"""Dribbble-inspired UI theme, CSS effects, and Landing Page components for SafeGUARD."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

ASSETS_DIR = Path("assets")


@st.cache_data(show_spinner=False)
def _image_to_data_uri(image_path: str, max_width: int = 900) -> str:
    """Encode a local asset image as a compressed JPEG base64 data URI."""
    path = Path(image_path)
    if not path.exists():
        return ""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.width > max_width:
            new_h = int(rgb.height * (max_width / rgb.width))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=84, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def inject_custom_css() -> None:
    """Inject global typography, glassmorphism, bento cards, animations, and Dribbble color tokens."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400;1,500&display=swap');

:root {
    --bg-canvas: #FFFFFF;
    --bg-surface: #F5F5F5;
    --bg-dark: #000000;
    --bg-pill-dark: #0D0E0E;
    --sage-slate: #60635F;
    --sage-soft: #7B847E;
    --botanical-olive: #A9B483;
    --warm-amber: #C67D3E;
    --text-primary: #111111;
    --text-muted: #6B7280;
    --border-light: #E5E7EB;
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: var(--bg-canvas);
    color: var(--text-primary);
}

#MainMenu,
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stAppDeployButton"],
.stAppDeployButton {
    display: none !important;
}

header.stAppHeader,
[data-testid="stAppHeader"],
[data-testid="stHeader"] {
    background: transparent !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
    box-shadow: none !important;
    pointer-events: none !important;
}

[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"],
header.stAppHeader button {
    pointer-events: auto !important;
}

.stMainBlockContainer,
div[data-testid="stMainBlockContainer"],
.block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1360px !important;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #F5F5F5 !important;
    border-right: 1px solid #E5E7EB !important;
}
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-weight: 500 !important;
    letter-spacing: -0.02em;
    color: #111111 !important;
}

/* Pill Buttons & Micro-Interactions */
.stButton > button,
.stDownloadButton > button {
    border-radius: 9999px !important;
    font-weight: 500 !important;
    font-size: 0.86rem !important;
    padding: 0.55rem 1.25rem !important;
    transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.24s ease,
                background-color 0.2s ease !important;
}

.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
    background-color: #0D0E0E !important;
    color: #FFFFFF !important;
    border: 1px solid #0D0E0E !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #262928 !important;
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(13, 14, 14, 0.18);
}

.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background-color: #FFFFFF !important;
    color: #111111 !important;
    border: 1px solid #E5E7EB !important;
}
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
    border-color: #60635F !important;
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(96, 99, 95, 0.12);
}

/* KPI Metric Cards ("Best Seller" #F5F5F5 Rounded Tile Aesthetic) */
div[data-testid="stMetric"] {
    background: #F5F5F5;
    border: 1px solid #EAEAEA;
    border-radius: 18px;
    padding: 1.15rem 1.3rem !important;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    animation: fadeUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 28px rgba(17, 17, 17, 0.06);
}
div[data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6B7280 !important;
}
div[data-testid="stMetricValue"] {
    font-size: clamp(1.2rem, 1.45vw, 1.5rem) !important;
    font-weight: 500 !important;
    letter-spacing: -0.02em;
    color: #111111 !important;
}

/* Animations */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes softPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.55; transform: scale(1.22); }
}

/* Top Floating Brand Pill Bar */
.brand-mark {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 1.25rem;
    color: #111111;
    letter-spacing: -0.02em;
    padding: 0.35rem 0;
}
.brand-cross {
    width: 32px;
    height: 32px;
    border-radius: 10px;
    background: #0D0E0E;
    color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 600;
    font-size: 1.05rem;
}
.brand-italic {
    font-style: italic;
    font-weight: 400;
}

/* Hero Banner */
.hero-shell {
    position: relative;
    border-radius: 24px;
    overflow: hidden;
    min-height: 490px;
    padding: 2.6rem 3rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: linear-gradient(125deg, #4B504C 0%, #60635F 44%, #8E765E 75%, #B87B49 100%);
    color: #FFFFFF;
    box-shadow: 0 24px 60px rgba(17, 17, 17, 0.14);
    animation: fadeUp 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.hero-bg-photo {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center 22%;
    opacity: 0.34;
    mix-blend-mode: luminosity;
    pointer-events: none;
}
.hero-scrim {
    position: absolute;
    inset: 0;
    background: linear-gradient(95deg, rgba(44, 49, 46, 0.88) 0%, rgba(96, 99, 95, 0.62) 55%, rgba(198, 125, 62, 0.32) 100%);
    pointer-events: none;
}
.hero-inner {
    position: relative;
    z-index: 2;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 410px;
}
.hero-top-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    width: fit-content;
    padding: 7px 15px;
    border-radius: 9999px;
    background: rgba(255, 255, 255, 0.14);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.24);
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #A9B483;
    animation: softPulse 1.8s infinite ease-in-out;
}
.hero-title {
    font-size: clamp(2.4rem, 4.4vw, 4.1rem);
    font-weight: 300;
    line-height: 1.06;
    letter-spacing: -0.03em;
    margin: 1.4rem 0 0.85rem 0;
    text-transform: uppercase;
}
.hero-cross-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.18);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.28);
    font-size: 1.5rem;
    font-weight: 400;
    vertical-align: middle;
    margin-right: 10px;
}
.hero-sub {
    max-width: 500px;
    font-size: 0.96rem;
    line-height: 1.55;
    color: rgba(255, 255, 255, 0.82);
    font-weight: 300;
}
.hero-bottom-row {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1.5rem;
    margin-top: 2rem;
}
.trust-cluster {
    display: flex;
    align-items: center;
    gap: 14px;
}
.avatar-stack {
    display: flex;
}
.avatar-stack img {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    object-fit: cover;
    border: 2px solid rgba(255, 255, 255, 0.85);
    margin-left: -10px;
}
.avatar-stack img:first-child { margin-left: 0; }
.trust-metric { font-size: 1.45rem; font-weight: 500; line-height: 1.1; }
.trust-caption { font-size: 0.78rem; color: rgba(255, 255, 255, 0.75); }

.glass-cta-group {
    display: inline-flex;
    align-items: center;
    gap: 8px;
}
.glass-pill-label {
    padding: 0.72rem 1.45rem;
    border-radius: 9999px;
    background: rgba(255, 255, 255, 0.16);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #FFFFFF;
    font-size: 0.86rem;
    font-weight: 500;
}
.glass-circle-arrow {
    width: 42px;
    height: 42px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.18);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.28);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    font-size: 1rem;
}

/* Section Headers */
.section-heading {
    font-size: clamp(1.75rem, 2.8vw, 2.45rem);
    font-weight: 400;
    letter-spacing: -0.025em;
    color: #111111;
    margin: 2.6rem 0 1.25rem 0;
}
.section-heading-center {
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-size: 1.65rem;
    font-weight: 400;
    margin: 2.8rem 0 1.4rem 0;
}

/* Asymmetric Bento Grid */
.bento-grid-top {
    display: grid;
    grid-template-columns: 1fr 1fr 2fr;
    gap: 18px;
    margin-bottom: 18px;
}
.bento-grid-bottom {
    display: grid;
    grid-template-columns: 1fr 1fr 1.15fr;
    gap: 18px;
}
@media (max-width: 900px) {
    .bento-grid-top, .bento-grid-bottom {
        grid-template-columns: 1fr;
    }
}
.bento-card {
    position: relative;
    border-radius: 18px;
    padding: 1.45rem;
    min-height: 225px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease;
    animation: fadeUp 0.6s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.bento-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 36px rgba(17, 17, 17, 0.09);
}
.bento-light { background: #F5F5F5; color: #111111; }
.bento-sage {
    background: linear-gradient(135deg, #60635F 0%, #7B847E 55%, #A9B483 100%);
    color: #FFFFFF;
}
.bento-olive {
    background: linear-gradient(145deg, #A9B483 0%, #8C9867 100%);
    color: #FFFFFF;
}
.bento-outline {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    color: #111111;
}
.bento-title {
    font-size: 1.05rem;
    font-weight: 500;
    letter-spacing: -0.01em;
}
.bento-desc {
    font-size: 0.85rem;
    line-height: 1.48;
    opacity: 0.82;
    max-width: 90%;
    margin-top: 0.5rem;
}
.bento-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 1.25rem;
}
.bento-tag {
    font-size: 0.75rem;
    padding: 4px 11px;
    border-radius: 9999px;
    background: rgba(17, 17, 17, 0.06);
}
.bento-sage .bento-tag,
.bento-olive .bento-tag {
    background: rgba(255, 255, 255, 0.2);
}
.circle-next {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: #FFFFFF;
    color: #111111;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
}
.bento-outline .circle-next {
    background: #F5F5F5;
}

/* Full-Bleed Black Editorial Marquee Band */
.dark-band {
    background: #000000;
    color: #FFFFFF;
    border-radius: 24px;
    padding: 3.2rem 2.2rem;
    margin: 2.8rem 0;
    text-align: center;
}
.marquee-line {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 14px;
    font-size: clamp(1.35rem, 2.6vw, 2.25rem);
    font-weight: 300;
    letter-spacing: -0.02em;
    margin: 0.65rem 0;
}
.marquee-thumb {
    width: 62px;
    height: 40px;
    border-radius: 10px;
    object-fit: cover;
    border: 1px solid rgba(255, 255, 255, 0.25);
}
.marquee-pill {
    padding: 5px 18px;
    border-radius: 9999px;
    border: 1px solid rgba(255, 255, 255, 0.42);
    font-size: clamp(1rem, 1.8vw, 1.45rem);
    font-weight: 300;
}
.marquee-ruled {
    border-top: 1px solid rgba(255, 255, 255, 0.22);
    border-bottom: 1px solid rgba(255, 255, 255, 0.22);
    padding: 4px 14px;
}

/* Best-Seller Style 4-Card Row */
.spec-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 18px;
}
@media (max-width: 900px) {
    .spec-grid { grid-template-columns: repeat(2, 1fr); }
}
.spec-card-tile {
    background: #F5F5F5;
    border-radius: 16px;
    padding: 1.8rem 1.25rem;
    min-height: 155px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.spec-card-tile:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 30px rgba(0, 0, 0, 0.06);
}
.spec-big-num {
    font-size: 2.3rem;
    font-weight: 300;
    color: #111111;
    letter-spacing: -0.03em;
}
.spec-sub-pill {
    margin-top: 8px;
    font-size: 0.74rem;
    padding: 3px 10px;
    border-radius: 9999px;
    background: #FFFFFF;
    color: #60635F;
    border: 1px solid #E5E7EB;
}
.spec-meta { padding: 0.65rem 0.2rem 0 0.2rem; }
.spec-name { font-size: 0.92rem; color: #4B5563; font-weight: 400; }
.spec-val { font-size: 1rem; color: #111111; font-weight: 600; margin-top: 2px; }

/* Dark Dual Showcase + 50/50 Feature Split */
.showcase-wrap {
    background: #000000;
    color: #FFFFFF;
    border-radius: 24px;
    padding: 2.6rem;
    margin: 2.6rem 0;
}
.showcase-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-top: 1.4rem;
}
@media (max-width: 800px) {
    .showcase-grid { grid-template-columns: 1fr; }
}
.showcase-card {
    position: relative;
    border-radius: 16px;
    overflow: hidden;
    height: 300px;
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.showcase-card img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center 20%;
    transition: transform 0.45s ease;
}
.showcase-card:hover img { transform: scale(1.04); }
.showcase-overlay {
    position: absolute;
    inset: 0;
    background: linear-gradient(180deg, rgba(0, 0, 0, 0.08) 35%, rgba(0, 0, 0, 0.82) 100%);
    padding: 1.35rem;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
}
.showcase-title { font-size: 1.2rem; font-weight: 500; }
.showcase-caption { font-size: 0.84rem; color: rgba(255, 255, 255, 0.78); margin-top: 4px; }

/* Two-Tone About Section & CTA Banner */
.about-split {
    display: grid;
    grid-template-columns: 1fr 1.6fr;
    gap: 2rem;
    align-items: start;
    margin: 2.6rem 0;
}
@media (max-width: 800px) {
    .about-split { grid-template-columns: 1fr; }
}
.about-prefix { font-size: 2.2rem; font-weight: 300; color: #9CA3AF; line-height: 1.08; }
.about-brand { font-size: 2.35rem; font-weight: 400; color: #111111; line-height: 1.1; }
.about-copy { font-size: 0.94rem; line-height: 1.65; color: #4B5563; }

.cta-banner {
    border-radius: 24px;
    padding: 3.4rem 2rem;
    text-align: center;
    color: #FFFFFF;
    background: linear-gradient(125deg, #272B29 0%, #60635F 55%, #8F6741 100%);
    margin: 2.4rem 0 1.8rem 0;
}
.cta-banner h2 {
    font-size: clamp(1.9rem, 3.2vw, 2.8rem);
    font-weight: 300;
    letter-spacing: -0.02em;
    margin: 0 0 0.7rem 0;
}
.cta-banner p {
    color: rgba(255, 255, 255, 0.8);
    max-width: 560px;
    margin: 0 auto 1.4rem auto;
    font-size: 0.94rem;
}

/* Dark Footer */
.site-footer {
    background: #000000;
    color: #FFFFFF;
    border-radius: 24px;
    padding: 2.6rem 2.6rem 1.8rem 2.6rem;
    margin-top: 2rem;
}
.footer-grid {
    display: grid;
    grid-template-columns: 1.6fr 1fr 1fr 1fr;
    gap: 2rem;
}
@media (max-width: 850px) {
    .footer-grid { grid-template-columns: 1fr; }
}
.footer-col-title {
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgba(255, 255, 255, 0.55);
    margin-bottom: 0.75rem;
}
.footer-item {
    font-size: 0.86rem;
    color: rgba(255, 255, 255, 0.84);
    margin-bottom: 0.42rem;
}
.footer-divider {
    border-top: 1px solid rgba(255, 255, 255, 0.15);
    margin: 1.8rem 0 1rem 0;
}
.footer-bottom {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
    font-size: 0.78rem;
    color: rgba(255, 255, 255, 0.56);
}

/* Monitor Workspace Frame */
.monitor-header-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #F5F5F5;
    border: 1px solid #E5E7EB;
    padding: 5px 14px;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 500;
    color: #60635F;
    margin-bottom: 0.65rem;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_top_navbar(active_page: str) -> str | None:
    """Render the Dribbble-style floating pill navbar and return newly clicked page if any."""
    nav_left, nav_center, nav_right = st.columns([1.3, 2.4, 1.2], vertical_alignment="center")

    with nav_left:
        st.markdown(
            '<div class="brand-mark"><span class="brand-cross">+</span>'
            '<span>Safe<span class="brand-italic">GUARD</span></span></div>',
            unsafe_allow_html=True,
        )

    clicked_page: str | None = None
    with nav_center:
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button(
                "Overview",
                type="primary" if active_page == "Home" else "secondary",
                width="stretch",
                key="nav_home",
            ):
                clicked_page = "Home"
        with c2:
            if st.button(
                "Live Monitor",
                type="primary" if active_page == "Live Monitor" else "secondary",
                width="stretch",
                key="nav_monitor",
            ):
                clicked_page = "Live Monitor"
        with c3:
            if st.button(
                "Audit & Reports",
                type="primary" if active_page == "Audit" else "secondary",
                width="stretch",
                key="nav_audit",
            ):
                clicked_page = "Audit"

    with nav_right:
        if st.button("Start Monitoring ->", type="primary", width="stretch", key="nav_cta"):
            clicked_page = "Live Monitor"

    return clicked_page


def render_landing_page(summary: dict[str, Any]) -> str | None:
    """Render the Dribbble-inspired landing page; return target page if CTA clicked."""
    compliant_uri = _image_to_data_uri(str(ASSETS_DIR / "compliant_worker.jpg"), max_width=1024)
    crew_uri = _image_to_data_uri(str(ASSETS_DIR / "missing_ppe_workers.jpg"), max_width=1024)
    compliant_thumb = _image_to_data_uri(str(ASSETS_DIR / "compliant_worker.jpg"), max_width=240)
    crew_thumb = _image_to_data_uri(str(ASSETS_DIR / "missing_ppe_workers.jpg"), max_width=240)

    hero_img_tag = f'<img class="hero-bg-photo" src="{crew_uri}" alt="Construction Site"/>' if crew_uri else ""
    avatar_tags = ""
    if compliant_thumb and crew_thumb:
        avatar_tags = (
            f'<div class="avatar-stack">'
            f'<img src="{compliant_thumb}" alt="Compliant Worker"/>'
            f'<img src="{crew_thumb}" alt="Field Crew"/>'
            f"</div>"
        )

    hero_html = f"""
<div class="hero-shell">
  {hero_img_tag}
  <div class="hero-scrim"></div>
  <div class="hero-inner">
    <div>
      <div class="hero-top-pill">
        <span class="live-dot"></span>
        <span>YOLOv8 + ByteTrack • Real-Time PPE Telemetry</span>
      </div>
      <h1 class="hero-title">
        ADVANCED PPE,<br/>
        <span class="hero-cross-badge">+</span>SAFER<br/>
        WORKPLACE
      </h1>
      <p class="hero-sub">
        Automated personal protective equipment detection, persistent multi-object worker tracking,
        and spatial containment geometry for zero-blind-spot industrial safety compliance.
      </p>
    </div>
    <div class="hero-bottom-row">
      <div class="trust-cluster">
        {avatar_tags}
        <div>
          <div class="trust-metric">10 Classes</div>
          <div class="trust-caption">Hardhat, Safety Vest, Mask &amp; Person Tracking</div>
        </div>
      </div>
      <div class="glass-cta-group">
        <span class="glass-pill-label">Explore Compliance Engine</span>
        <span class="glass-circle-arrow">&#8599;</span>
      </div>
    </div>
  </div>
</div>
"""
    st.markdown(hero_html, unsafe_allow_html=True)

    cta_col1, cta_col2, _ = st.columns([1.2, 1.2, 2.6])
    target_page: str | None = None
    with cta_col1:
        if st.button("Launch Live Monitor ->", type="primary", width="stretch", key="hero_launch"):
            target_page = "Live Monitor"
    with cta_col2:
        if st.button("View Audit Reports", type="secondary", width="stretch", key="hero_audit"):
            target_page = "Audit"

    # Section 2: Asymmetric Bento Grid
    st.markdown('<h2 class="section-heading">Our Safety Capabilities</h2>', unsafe_allow_html=True)
    bento_html = """
<div class="bento-grid-top">
  <div class="bento-card bento-light">
    <div>
      <div class="bento-title">Hardhat Detection</div>
      <div class="bento-desc">Verifies Hardhat presence inside the upper 40% worker head zone and flags NO-Hardhat detections immediately.</div>
    </div>
    <div class="bento-footer">
      <span class="bento-tag">Head Zone Geometry</span>
      <span class="circle-next">&gt;</span>
    </div>
  </div>
  <div class="bento-card bento-light">
    <div>
      <div class="bento-title">Safety Vest Check</div>
      <div class="bento-desc">Confirms high-visibility vest containment across each worker torso region to prevent unequipped entry.</div>
    </div>
    <div class="bento-footer">
      <span class="bento-tag">Torso Containment</span>
      <span class="circle-next">&gt;</span>
    </div>
  </div>
  <div class="bento-card bento-sage">
    <div>
      <div class="bento-title">ByteTrack Worker Tracking</div>
      <div class="bento-desc">Assigns persistent worker track IDs across video streams and live camera feeds using lapx linear assignment, preventing duplicate frame spam.</div>
    </div>
    <div class="bento-footer">
      <span class="bento-tag">Persistent IDs • 10s Cooldown</span>
      <span class="circle-next">&gt;</span>
    </div>
  </div>
</div>
<div class="bento-grid-bottom">
  <div class="bento-card bento-light">
    <div>
      <div class="bento-title">Spatial Overlap Logic</div>
      <div class="bento-desc">Combines direct violation boxes with &gt;35% intersection-over-PPE-area containment geometry.</div>
    </div>
    <div class="bento-footer">
      <span class="bento-tag">Hybrid Rules</span>
      <span class="circle-next">&gt;</span>
    </div>
  </div>
  <div class="bento-card bento-olive">
    <div>
      <div class="bento-title">Evidence Capture</div>
      <div class="bento-desc">Saves annotated JPEG frames with worker ID, missing gear, confidence, and timestamps into violations_log/.</div>
    </div>
    <div class="bento-footer">
      <span class="bento-tag">Auto Snapshots</span>
      <span class="circle-next">&gt;</span>
    </div>
  </div>
  <div class="bento-card bento-outline">
    <div>
      <div class="bento-title">Audit-Ready Exports</div>
      <div class="bento-desc">Generate structured CSV incident tables and formatted fpdf2 PDF compliance reports with embedded thumbnails.</div>
    </div>
    <div class="bento-footer">
      <span class="bento-tag">CSV + fpdf2 PDF</span>
      <span class="circle-next">&gt;</span>
    </div>
  </div>
</div>
"""
    st.markdown(bento_html, unsafe_allow_html=True)

    # Section 3: Full-Bleed Black Editorial Marquee Band
    thumb1 = f'<img class="marquee-thumb" src="{compliant_thumb}" alt="Compliant"/>' if compliant_thumb else ""
    thumb2 = f'<img class="marquee-thumb" src="{crew_thumb}" alt="Crew"/>' if crew_thumb else ""
    dark_band_html = f"""
<div class="dark-band">
  <div class="marquee-line">
    <span>Real-Time Detection</span> {thumb1} <span>Zero Blind Spots</span> <span>Safer Sites</span>
  </div>
  <div class="marquee-line">
    <span>Track Every Worker</span> {thumb2} <span class="marquee-pill">Spatial Containment</span> <span>Instant Alerts</span>
  </div>
  <div class="marquee-line">
    <span class="marquee-pill">Audit Ready</span> <span class="marquee-ruled">Compliance That Scales</span> {thumb1}
  </div>
</div>
"""
    st.markdown(dark_band_html, unsafe_allow_html=True)

    # Section 4: 4-Column Telemetry / Module Grid ("BEST SELLER" Pattern)
    st.markdown('<h2 class="section-heading-center">CORE TELEMETRY &amp; SPECS</h2>', unsafe_allow_html=True)
    spec_html = f"""
<div class="spec-grid">
  <div>
    <div class="spec-card-tile">
      <div class="spec-big-num">{summary.get('compliance_rate', 100.0):.1f}%</div>
      <div class="spec-sub-pill">Session Compliance</div>
    </div>
    <div class="spec-meta">
      <div class="spec-name">Live Compliance Rate</div>
      <div class="spec-val">{summary.get('frames_analyzed', 0)} frames analyzed</div>
    </div>
  </div>
  <div>
    <div class="spec-card-tile">
      <div class="spec-big-num">0.35</div>
      <div class="spec-sub-pill">IoA Threshold</div>
    </div>
    <div class="spec-meta">
      <div class="spec-name">Spatial Containment</div>
      <div class="spec-val">Head 40% &amp; Torso Zones</div>
    </div>
  </div>
  <div>
    <div class="spec-card-tile">
      <div class="spec-big-num">10s</div>
      <div class="spec-sub-pill">Per Track ID</div>
    </div>
    <div class="spec-meta">
      <div class="spec-name">Evidence Cooldown</div>
      <div class="spec-val">{summary.get('total_violations', 0)} logged alerts</div>
    </div>
  </div>
  <div>
    <div class="spec-card-tile">
      <div class="spec-big-num">3</div>
      <div class="spec-sub-pill">Input Modes</div>
    </div>
    <div class="spec-meta">
      <div class="spec-name">Image, Video &amp; Webcam</div>
      <div class="spec-val">CSV &amp; PDF Audit Ready</div>
    </div>
  </div>
</div>
"""
    st.markdown(spec_html, unsafe_allow_html=True)

    # Section 5: Full-Bleed Black Dual Visual Showcase
    card1_img = f'<img src="{compliant_uri}" alt="Compliant Worker"/>' if compliant_uri else ""
    card2_img = f'<img src="{crew_uri}" alt="Missing PPE Crew"/>' if crew_uri else ""
    showcase_html = f"""
<div class="showcase-wrap">
  <h2 style="font-size:2.1rem;font-weight:300;letter-spacing:-0.025em;margin:0;">Your workforce, our priority</h2>
  <p style="color:rgba(255,255,255,0.72);font-size:0.92rem;max-width:600px;margin:0.5rem 0 0 0;">
    Tested on real industrial scenes with verified hardhat, safety vest, and worker bounding-box association.
  </p>
  <div class="showcase-grid">
    <div class="showcase-card">
      {card1_img}
      <div class="showcase-overlay">
        <div class="showcase-title">&#10022; Compliant Worker Verification</div>
        <div class="showcase-caption">Confirmed Hardhat &amp; Safety Vest containment triggers green COMPLIANT framing.</div>
      </div>
    </div>
    <div class="showcase-card">
      {card2_img}
      <div class="showcase-overlay">
        <div class="showcase-title">&#10022; Automated Violation Capture</div>
        <div class="showcase-caption">Missing gear triggers red alert framing, HUD banner, and timestamped snapshot evidence.</div>
      </div>
    </div>
  </div>
</div>
"""
    st.markdown(showcase_html, unsafe_allow_html=True)

    # Section 6: Two-Tone About + CTA Banner + Footer
    about_html = """
<div class="about-split">
  <div>
    <div class="about-prefix">About</div>
    <div class="about-brand">SafeGUARD</div>
  </div>
  <div class="about-copy">
    <p>
      Built as an end-to-end Computer Vision safety compliance system, SafeGUARD pairs pre-trained
      <strong>YOLOv8 PPE weights</strong> with <strong>ByteTrack multi-object tracking</strong> and anatomical
      bounding-box containment geometry to verify worker protection in real time.
    </p>
    <p>
      Every flagged non-compliance event is deduplicated per worker ID, archived as annotated visual evidence
      in <code>violations_log/</code>, and compiled into one-click CSV logs and formatted PDF audit reports.
    </p>
  </div>
</div>
<div class="cta-banner">
  <h2>Monitor Every Zone With Clarity.</h2>
  <p>Inspect static site photos, track recorded construction footage, or stream live webcam compliance telemetry.</p>
</div>
"""
    st.markdown(about_html, unsafe_allow_html=True)

    b_col1, b_col2, b_col3 = st.columns([1.4, 1.2, 1.4])
    with b_col2:
        if st.button("Open Live Compliance Monitor ->", type="primary", width="stretch", key="landing_bottom_cta"):
            target_page = "Live Monitor"

    footer_html = """
<div class="site-footer">
  <div class="footer-grid">
    <div>
      <div style="font-size:1.3rem;margin-bottom:0.65rem;"><strong>+</strong> Safe<span class="brand-italic">GUARD</span></div>
      <div style="font-size:0.84rem;color:rgba(255,255,255,0.68);line-height:1.55;max-width:290px;">
        Automated Workplace PPE Compliance Monitor powered by Ultralytics YOLOv8, ByteTrack, OpenCV, and Streamlit.
      </div>
    </div>
    <div>
      <div class="footer-col-title">Capabilities</div>
      <div class="footer-item">Hardhat Verification</div>
      <div class="footer-item">Safety Vest Detection</div>
      <div class="footer-item">ByteTrack Worker IDs</div>
      <div class="footer-item">Violation Snapshots</div>
    </div>
    <div>
      <div class="footer-col-title">Pipeline</div>
      <div class="footer-item">YOLOv8 PPE Model</div>
      <div class="footer-item">Spatial Containment (&gt;0.35)</div>
      <div class="footer-item">10s Track Cooldown</div>
      <div class="footer-item">fpdf2 Audit Engine</div>
    </div>
    <div>
      <div class="footer-col-title">Workspace</div>
      <div class="footer-item">Image Upload Mode</div>
      <div class="footer-item">Video Stream Tracking</div>
      <div class="footer-item">Live Webcam Feed</div>
      <div class="footer-item">CSV &amp; PDF Exports</div>
    </div>
  </div>
  <div class="footer-divider"></div>
  <div class="footer-bottom">
    <span>&copy; 2026 SafeGUARD PPE Compliance Monitor // Computer Vision System</span>
    <span>YOLOv8 &bull; ByteTrack &bull; OpenCV &bull; Streamlit</span>
  </div>
</div>
"""
    st.markdown(footer_html, unsafe_allow_html=True)
    return target_page
