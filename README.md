# Automated Workplace PPE Compliance Monitor

An end-to-end Computer Vision web application for automated Personal Protective Equipment (PPE) compliance monitoring on construction and industrial sites, built with **Ultralytics YOLOv8**, **ByteTrack**, **OpenCV**, **fpdf2**, and **Streamlit**.

https://ppe-cv.streamlit.app/

---

## 1. Problem Statement

Construction sites, manufacturing floors, and industrial yards experience high rates of preventable workplace injuries caused by non-compliance with mandatory PPE policies—most critically safety helmets (hardhats) and high-visibility safety vests. Manual safety supervision does not scale across continuous multi-camera video feeds and suffers from observer fatigue.

This project addresses three core computer vision and engineering challenges:
1. **Multi-class Worker & Gear Localization:** Simultaneously detecting workers alongside worn PPE (`Hardhat`, `Safety Vest`) and explicit non-compliance indicators (`NO-Hardhat`, `NO-Safety Vest`).
2. **Spatial Worker-to-PPE Association:** Accurately binding detected gear to the correct individual worker rather than treating detections as isolated boxes in crowded scenes.
3. **Stream Deduplication & Audit Reporting:** Assigning persistent worker IDs across video frames (`ByteTrack`) with cooldown-based evidence capture to avoid alert flooding, while producing downloadable CSV logs and formatted PDF safety audit reports.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Input Sources<br/>Image / Video / Live Webcam"] --> B["PPEComplianceEngine<br/>(src/detector.py)"]
    B --> C["YOLOv8 Inference<br/>predict() or track(bytetrack.yaml)"]
    C --> D["Dynamic Class Mapping<br/>person, helmet, no_helmet, vest, no_vest"]
    D --> E["Hybrid Compliance Engine<br/>Direct NO-* Overlap + Spatial Containment"]
    E --> F["Annotated Frame + HUD<br/>Green (COMPLIANT) / Red (VIOLATION)"]
    E --> G["Cooldown Evidence Logger<br/>10s per track_id -> violations_log/"]
    F --> H["Streamlit Dashboard<br/>(app.py)"]
    G --> H
    G --> I["Audit Reporting<br/>(src/reporter.py)"]
    I --> J["CSV Log & fpdf2 PDF Report"]
```

```text
+-------------------+      +--------------------------------------------+      +-----------------------+
| Input Sources     | ---> | PPEComplianceEngine (src/detector.py)      | ---> | Streamlit UI (app.py) |
| - Image Upload    |      | 1. YOLOv8 (predict / ByteTrack track)    |      | - Top KPI Metrics     |
| - Video Upload    |      | 2. Head (top 40%) & Torso Zone Geometry  |      | - 65% Live Viewport   |
| - Live Webcam     |      | 3. Cooldown Deduplication (10s / track_id) |      | - 35% Evidence Feed   |
+-------------------+      +--------------------------------------------+      +-----------------------+
                                                 |                                          |
                                                 v                                          v
                           +--------------------------------------------+      +-----------------------+
                           | Evidence Storage (violations_log/*.jpg)    | ---> | Reporter (reporter.py)|
                           +--------------------------------------------+      | - export_csv()        |
                                                                               | - export_pdf() (fpdf2)|
                                                                               +-----------------------+
```

---

## 3. Computer Vision Pipeline

### A. YOLOv8 Object Detection (`models/best.pt`)
The detector uses pre-trained YOLOv8 weights from Hugging Face Hub (`Hansung-Cho/yolov8-ppe-detection`) loaded via `huggingface_hub` and `ultralytics.YOLO`:
- **Model Classes (`model.names`):** `{0: 'Hardhat', 1: 'Mask', 2: 'NO-Hardhat', 3: 'NO-Mask', 4: 'NO-Safety Vest', 5: 'Person', 6: 'Safety Cone', 7: 'Safety Vest', 8: 'machinery', 9: 'vehicle'}`
- **Dynamic Case-Insensitive Mapping:** Raw class labels are normalized through `CLASS_ALIASES` into canonical categories (`person`, `helmet`, `no_helmet`, `vest`, `no_vest`). If a PPE-only weight file without a `person` class is supplied, `PPEComplianceEngine` falls back automatically to `models/yolov8n.pt` (`person` class `0`).

### B. ByteTrack Multi-Object Tracking (`lapx`)
- In **Image Upload** mode (`use_tracking=False`), inference runs via `model.predict()`.
- In **Video Upload** and **Live Webcam** modes (`use_tracking=True`), inference runs via `model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf_threshold)`, using `lapx` for linear assignment to preserve worker `track_id`s across frames.
- A per-`track_id` cooldown (`cooldown_seconds=10`) prevents logging duplicate snapshots when the same non-compliant worker remains in frame across consecutive frames.

### C. Hybrid Spatial Bounding-Box Containment Geometry
For each detected/tracked worker bounding box $(x_1, y_1, x_2, y_2)$ of height $H = y_2 - y_1$, two anatomical sub-regions are constructed:
- **Head Zone (Upper 40%):** $(x_1, \max(0, y_1 - 0.10 H),\ x_2,\ y_1 + 0.40 H)$ — includes a 10% top margin to capture hardhats extending slightly above the person box.
- **Torso Zone:** $(x_1,\ y_1 + 0.15 H,\ x_2,\ y_1 + 0.72 H)$.

Containment between a PPE/violation box $B_{\text{ppe}}$ and a target zone $B_{\text{zone}}$ is measured as:

$$\text{Containment}(B_{\text{ppe}}, B_{\text{zone}}) = \frac{\text{Area}(B_{\text{ppe}} \cap B_{\text{zone}})}{\text{Area}(B_{\text{ppe}})}$$

A worker is classified as `VIOLATION: Missing [Gear]` if **either** an explicit non-compliance detection (`NO-Hardhat` / `NO-Safety Vest`) overlaps the worker (`Containment > 0.35`) **or** the required gear (`Hardhat` / `Safety Vest`) fails the `> 0.35` spatial containment check inside its anatomical zone. Otherwise, the worker is marked `COMPLIANT`.

---

## 4. Project Structure

```text
helmet-detection/
├── app.py                  # Streamlit dashboard (Image, Video, Webcam, KPIs, Evidence Feed)
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── src/
│   ├── __init__.py
│   ├── detector.py         # PPEComplianceEngine (YOLOv8, ByteTrack, spatial compliance, capture)
│   └── reporter.py         # export_csv() and export_pdf() (fpdf2 audit report)
├── models/
│   ├── best.pt             # Downloaded YOLOv8 PPE weights (Hansung-Cho/yolov8-ppe-detection)
│   └── yolov8n.pt          # Optional COCO person weights fallback
├── assets/
│   ├── compliant_worker.jpg       # Sample compliant worker (hardhat + safety vest)
│   └── missing_ppe_workers.jpg    # Sample construction crew with missing PPE violations
└── violations_log/         # Auto-created directory for saved violation snapshots
```

---

## 5. Setup & Run Instructions

### Prerequisites
- Python 3.10+
- Windows / Linux / macOS (webcam mode requires an attached camera device)

### Installation (Virtual Environment)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

*(On Linux/macOS: `source .venv/bin/activate` before `pip install -r requirements.txt`.)*

### Launch the Streamlit Application

```powershell
streamlit run app.py
```

Or invoke directly through the virtual environment:

```powershell
.venv\Scripts\streamlit.exe run app.py
```

### Usage Tips
1. Select **Image Upload**, **Video Upload**, or **Live Webcam** in the sidebar.
2. Adjust the **Confidence Threshold** (`0.25`–`0.85`, default `0.45`) and toggle **Enforce Hardhat / Helmet** or **Enforce Safety Vest**.
3. Inspect real-time detections in the main viewport alongside captured evidence cards in the **Violation Evidence Feed**.
4. Export session results at any time using **Download CSV Log** or **Download PDF Audit Report**.
