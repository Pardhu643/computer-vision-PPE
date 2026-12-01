"""Core CV detection, ByteTrack tracking, spatial compliance, and evidence capture."""

from __future__ import annotations

import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(tempfile.gettempdir()) / "ultralytics_ppe_cfg"),
)

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

PPE_REPO_ID = "Hansung-Cho/yolov8-ppe-detection"
PPE_WEIGHTS_FILENAME = "best.pt"

# Exact verified labels from Hansung-Cho/yolov8-ppe-detection:
# {0: 'Hardhat', 1: 'Mask', 2: 'NO-Hardhat', 3: 'NO-Mask', 4: 'NO-Safety Vest',
#  5: 'Person', 6: 'Safety Cone', 7: 'Safety Vest', 8: 'machinery', 9: 'vehicle'}
PPE_CATEGORIES: frozenset[str] = frozenset(
    {
        "helmet",
        "no_helmet",
        "vest",
        "no_vest",
        "mask",
        "no_mask",
        "glove",
        "no_glove",
        "goggles",
        "no_goggles",
        "shoes",
        "no_shoes",
    }
)
CLASS_ALIASES: dict[str, str] = {
    "person": "person",
    "worker": "person",
    "helmet": "helmet",
    "hardhat": "helmet",
    "hard_hat": "helmet",
    "hard hat": "helmet",
    "no_helmet": "no_helmet",
    "no-helmet": "no_helmet",
    "no helmet": "no_helmet",
    "no_hardhat": "no_helmet",
    "no-hardhat": "no_helmet",
    "vest": "vest",
    "safety_vest": "vest",
    "safety vest": "vest",
    "safety-vest": "vest",
    "no_vest": "no_vest",
    "no-vest": "no_vest",
    "no vest": "no_vest",
    "no_safety_vest": "no_vest",
    "no-safety-vest": "no_vest",
    "glove": "glove",
    "no_glove": "no_glove",
    "goggles": "goggles",
    "no_goggles": "no_goggles",
    "mask": "mask",
    "no_mask": "no_mask",
    "shoes": "shoes",
    "no_shoes": "no_shoes",
}

COLOR_COMPLIANT = (72, 199, 64)   # Green (BGR)
COLOR_VIOLATION = (56, 56, 235)   # Red (BGR)
COLOR_PPE_BOX = (230, 175, 45)    # Cyan-blue (BGR)
COLOR_BANNER_BG = (24, 28, 36)    # Dark slate (BGR)
COLOR_ALERT_BG = (38, 38, 175)    # Deep red banner (BGR)
COLOR_WHITE = (255, 255, 255)


def ensure_ppe_weights(weights_path: str | Path = "models/best.pt") -> Path:
    """Return local path to YOLOv8 PPE weights, downloading from HF Hub if missing."""
    target = Path(weights_path)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=PPE_REPO_ID,
        filename=PPE_WEIGHTS_FILENAME,
        local_dir=str(target.parent),
    )
    downloaded_path = Path(downloaded)
    if downloaded_path != target and downloaded_path.exists():
        downloaded_path.replace(target)
    return target


def _normalize_label(raw_label: object) -> str:
    """Map raw model class label case-insensitively to a canonical category."""
    key = str(raw_label).strip().lower()
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    normalized = key.replace("-", "_").replace(" ", "_")
    return CLASS_ALIASES.get(normalized, normalized)


def _containment_ratio(
    inner_box: tuple[int, int, int, int],
    outer_box: tuple[int, int, int, int],
) -> float:
    """Compute intersection area divided by inner_box area."""
    ix1, iy1, ix2, iy2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box

    inter_x1 = max(ix1, ox1)
    inter_y1 = max(iy1, oy1)
    inter_x2 = min(ix2, ox2)
    inter_y2 = min(iy2, oy2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
    inner_area = float(max(1, (ix2 - ix1) * (iy2 - iy1)))
    return inter_area / inner_area


def _draw_label_pill(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    bg_color: tuple[int, int, int],
    font_scale: float = 0.52,
    min_y: int = 38,
) -> None:
    """Draw a high-contrast text badge anchored above origin, keeping clear of the top HUD banner."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    pad_x, pad_y = 6, 4
    pill_h = th + 2 * pad_y
    top = y - pill_h
    if top < min_y:
        top = min(max(min_y, y + 2), max(min_y, frame.shape[0] - pill_h))
    bottom = min(frame.shape[0], top + pill_h)
    left = max(0, x)
    right = min(frame.shape[1], left + tw + 2 * pad_x)
    cv2.rectangle(frame, (left, top), (right, bottom), bg_color, -1)
    cv2.putText(
        frame,
        text,
        (left + pad_x, bottom - pad_y - max(0, baseline // 2)),
        font,
        font_scale,
        COLOR_WHITE,
        thickness,
        cv2.LINE_AA,
    )


class PPEComplianceEngine:
    """YOLOv8 PPE detection, ByteTrack worker tracking, spatial compliance, and violation capture."""

    def __init__(
        self,
        ppe_weights_path: str | Path = "models/best.pt",
        person_weights_path: str | Path | None = "models/yolov8n.pt",
        log_dir: str | Path = "violations_log",
        cooldown_seconds: float = 10.0,
        containment_threshold: float = 0.35,
        tracker_config: str = "bytetrack.yaml",
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = float(cooldown_seconds)
        self.containment_threshold = float(containment_threshold)
        self.tracker_config = tracker_config

        resolved_ppe = ensure_ppe_weights(ppe_weights_path)
        self.ppe_model = YOLO(str(resolved_ppe))
        self.ppe_class_map: dict[int, str] = {
            int(k): _normalize_label(v) for k, v in self.ppe_model.names.items()
        }
        self.supported_categories: set[str] = set(self.ppe_class_map.values())
        self.supports_helmet: bool = (
            "helmet" in self.supported_categories or "no_helmet" in self.supported_categories
        )
        self.supports_vest: bool = (
            "vest" in self.supported_categories or "no_vest" in self.supported_categories
        )

        self.person_model: YOLO | None = None
        if "person" not in self.supported_categories and person_weights_path is not None:
            p_path = Path(person_weights_path)
            if p_path.exists():
                self.person_model = YOLO(str(p_path))

        self.violation_log: list[dict[str, Any]] = []
        self._last_violation_time: dict[int, float] = {}

    def reset_tracker(self) -> None:
        """Reset ByteTrack state on loaded models for a fresh video/webcam stream."""
        for model in (self.ppe_model, self.person_model):
            if model is not None and getattr(model, "predictor", None) is not None:
                model.predictor.trackers = []

    def clear_log(self) -> None:
        """Reset in-memory violation log and cooldown history."""
        self.violation_log.clear()
        self._last_violation_time.clear()

    def _run_model(
        self,
        model: YOLO,
        frame: np.ndarray,
        conf_threshold: float,
        use_tracking: bool,
        classes: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute Ultralytics predict or ByteTrack tracking and return normalized detections."""
        kwargs: dict[str, Any] = {
            "conf": conf_threshold,
            "verbose": False,
        }
        if classes is not None:
            kwargs["classes"] = classes

        if use_tracking:
            results = model.track(frame, persist=True, tracker=self.tracker_config, **kwargs)
        else:
            results = model.predict(frame, **kwargs)

        detections: list[dict[str, Any]] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return detections

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy().astype(int).tolist()
        confs = boxes.conf.cpu().numpy().tolist()
        clss = boxes.cls.cpu().numpy().astype(int).tolist()
        tids = (
            boxes.id.cpu().numpy().astype(int).tolist()
            if boxes.id is not None
            else [None] * len(xyxy)
        )

        names = model.names
        for box, conf, cls_id, tid in zip(xyxy, confs, clss, tids):
            category = _normalize_label(names.get(cls_id, cls_id))
            detections.append(
                {
                    "bbox": (box[0], box[1], box[2], box[3]),
                    "category": category,
                    "raw_label": str(names.get(cls_id, cls_id)),
                    "confidence": float(conf),
                    "track_id": tid,
                }
            )
        return detections

    def _evaluate_worker_compliance(
        self,
        person: dict[str, Any],
        ppe_detections: list[dict[str, Any]],
        require_helmet: bool,
        require_vest: bool,
    ) -> dict[str, Any]:
        """Evaluate hybrid compliance (direct no_* + spatial containment) for one person."""
        px1, py1, px2, py2 = person["bbox"]
        person_h = max(1, py2 - py1)

        # Head/upper 40% zone (with slight top margin for protruding hardhats) and torso zone.
        head_zone = (px1, max(0, int(py1 - 0.10 * person_h)), px2, int(py1 + 0.40 * person_h))
        torso_zone = (px1, int(py1 + 0.15 * person_h), px2, int(py1 + 0.72 * person_h))

        has_helmet = False
        has_vest = False
        explicit_no_helmet_conf = 0.0
        explicit_no_vest_conf = 0.0

        for det in ppe_detections:
            cat = det["category"]
            d_box = det["bbox"]
            d_conf = det["confidence"]

            if cat == "no_helmet":
                if _containment_ratio(d_box, head_zone) > self.containment_threshold or _containment_ratio(d_box, person["bbox"]) > self.containment_threshold:
                    explicit_no_helmet_conf = max(explicit_no_helmet_conf, d_conf)
            elif cat == "helmet":
                if _containment_ratio(d_box, head_zone) > self.containment_threshold:
                    has_helmet = True
            elif cat == "no_vest":
                if _containment_ratio(d_box, torso_zone) > self.containment_threshold or _containment_ratio(d_box, person["bbox"]) > self.containment_threshold:
                    explicit_no_vest_conf = max(explicit_no_vest_conf, d_conf)
            elif cat == "vest":
                if _containment_ratio(d_box, torso_zone) > self.containment_threshold:
                    has_vest = True

        missing_gear: list[str] = []
        violation_confs: list[float] = []

        if require_helmet and self.supports_helmet:
            if explicit_no_helmet_conf > 0.0 or not has_helmet:
                missing_gear.append("Helmet")
                violation_confs.append(
                    explicit_no_helmet_conf if explicit_no_helmet_conf > 0.0 else person["confidence"]
                )

        if require_vest and self.supports_vest:
            if explicit_no_vest_conf > 0.0 or not has_vest:
                missing_gear.append("Vest")
                violation_confs.append(
                    explicit_no_vest_conf if explicit_no_vest_conf > 0.0 else person["confidence"]
                )

        is_compliant = len(missing_gear) == 0
        confidence = max(violation_confs) if violation_confs else person["confidence"]
        return {
            "track_id": person["track_id"],
            "bbox": person["bbox"],
            "is_compliant": is_compliant,
            "missing_gear": missing_gear,
            "confidence": round(float(confidence), 3),
        }

    def _record_violation_evidence(
        self,
        annotated_frame: np.ndarray,
        worker_evals: list[dict[str, Any]],
        use_tracking: bool,
    ) -> list[dict[str, Any]]:
        """Capture deduplicated violation snapshots and append records to memory."""
        now_mono = time.monotonic()
        now_dt = datetime.now()
        ts_display = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        ts_file = now_dt.strftime("%Y%m%d_%H%M%S_%f")

        new_violations: list[dict[str, Any]] = []
        for idx, worker in enumerate(worker_evals):
            if worker["is_compliant"]:
                continue

            track_id = worker["track_id"]
            if use_tracking and track_id is not None:
                last_ts = self._last_violation_time.get(track_id)
                if last_ts is not None and (now_mono - last_ts) < self.cooldown_seconds:
                    continue
                self._last_violation_time[track_id] = now_mono

            id_suffix = f"id{track_id}" if track_id is not None else f"idNA_{idx}"
            snapshot_path = self.log_dir / f"violation_{ts_file}_{id_suffix}.jpg"
            cv2.imwrite(str(snapshot_path), annotated_frame)

            record = {
                "timestamp": ts_display,
                "worker_id": track_id if track_id is not None else f"Worker-{idx + 1}",
                "missing_gear": ", ".join(worker["missing_gear"]),
                "confidence": worker["confidence"],
                "image_path": str(snapshot_path),
            }
            self.violation_log.append(record)
            new_violations.append(record)

        return new_violations

    def _draw_annotations(
        self,
        frame: np.ndarray,
        worker_evals: list[dict[str, Any]],
        ppe_detections: list[dict[str, Any]],
        compliant_count: int,
        violation_count: int,
        require_helmet: bool = True,
        require_vest: bool = True,
    ) -> np.ndarray:
        """Render color-coded worker boxes, PPE boxes, and compliance/alert header."""
        canvas = frame.copy()

        active_ppe_cats: set[str] = set()
        if require_helmet:
            active_ppe_cats.update(("helmet", "no_helmet"))
        if require_vest:
            active_ppe_cats.update(("vest", "no_vest"))

        for det in ppe_detections:
            if det["category"] not in active_ppe_cats:
                continue
            dx1, dy1, dx2, dy2 = det["bbox"]
            is_viol = det["category"].startswith("no_")
            color = COLOR_VIOLATION if is_viol else COLOR_PPE_BOX
            cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), color, 2)
            _draw_label_pill(
                canvas,
                f"{det['raw_label']} {det['confidence']:.2f}",
                (dx1, dy2 + 20),
                color,
                font_scale=0.45,
            )

        for worker in worker_evals:
            x1, y1, x2, y2 = worker["bbox"]
            tid = worker["track_id"]
            id_prefix = f"ID {tid} | " if tid is not None else ""
            if worker["is_compliant"]:
                color = COLOR_COMPLIANT
                label = f"{id_prefix}COMPLIANT"
            else:
                color = COLOR_VIOLATION
                label = f"{id_prefix}VIOLATION: Missing {', '.join(worker['missing_gear'])}"

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            _draw_label_pill(canvas, label, (x1, y1), color)

        banner_color = COLOR_ALERT_BG if violation_count > 0 else COLOR_BANNER_BG
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 36), banner_color, -1)
        total = compliant_count + violation_count
        rate = (compliant_count / total) * 100.0 if total > 0 else 100.0
        status_prefix = "ALERT: PPE VIOLATION" if violation_count > 0 else "STATUS: ALL COMPLIANT"
        banner_text = (
            f"{status_prefix}  |  Workers: {total}  |  Compliant: {compliant_count}  |  "
            f"Violations: {violation_count}  |  Rate: {rate:.0f}%"
        )
        cv2.putText(
            canvas,
            banner_text,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )
        return canvas

    def process_frame(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.45,
        require_helmet: bool = True,
        require_vest: bool = True,
        use_tracking: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]]:
        """Run detection/tracking, spatial compliance, and violation snapshot capture."""
        t0 = time.perf_counter()

        ppe_raw = self._run_model(
            self.ppe_model,
            frame,
            conf_threshold=conf_threshold,
            use_tracking=use_tracking and self.person_model is None,
        )

        if self.person_model is not None:
            persons = self._run_model(
                self.person_model,
                frame,
                conf_threshold=conf_threshold,
                use_tracking=use_tracking,
                classes=[0],
            )
            ppe_detections = [d for d in ppe_raw if d["category"] in PPE_CATEGORIES]
        else:
            persons = [d for d in ppe_raw if d["category"] == "person"]
            ppe_detections = [d for d in ppe_raw if d["category"] in PPE_CATEGORIES]

        worker_evals = [
            self._evaluate_worker_compliance(
                person=p,
                ppe_detections=ppe_detections,
                require_helmet=require_helmet,
                require_vest=require_vest,
            )
            for p in persons
        ]

        # Fallback: catch unassociated explicit violations (e.g., close-up headshots with no full person box).
        for det in ppe_detections:
            cat = det["category"]
            if cat == "no_helmet" and require_helmet and self.supports_helmet:
                covered = any(
                    _containment_ratio(det["bbox"], w["bbox"]) > self.containment_threshold
                    for w in worker_evals
                )
                if not covered:
                    worker_evals.append(
                        {
                            "track_id": det["track_id"],
                            "bbox": det["bbox"],
                            "is_compliant": False,
                            "missing_gear": ["Helmet"],
                            "confidence": round(float(det["confidence"]), 3),
                        }
                    )
            elif cat == "no_vest" and require_vest and self.supports_vest:
                covered = any(
                    _containment_ratio(det["bbox"], w["bbox"]) > self.containment_threshold
                    for w in worker_evals
                )
                if not covered:
                    worker_evals.append(
                        {
                            "track_id": det["track_id"],
                            "bbox": det["bbox"],
                            "is_compliant": False,
                            "missing_gear": ["Vest"],
                            "confidence": round(float(det["confidence"]), 3),
                        }
                    )

        total_workers = len(worker_evals)
        compliant_count = sum(1 for w in worker_evals if w["is_compliant"])
        violation_count = total_workers - compliant_count
        compliance_rate = (compliant_count / total_workers) * 100.0 if total_workers > 0 else 100.0

        annotated_frame = self._draw_annotations(
            frame=frame,
            worker_evals=worker_evals,
            ppe_detections=ppe_detections,
            compliant_count=compliant_count,
            violation_count=violation_count,
            require_helmet=require_helmet,
            require_vest=require_vest,
        )

        new_violations = self._record_violation_evidence(
            annotated_frame=annotated_frame,
            worker_evals=worker_evals,
            use_tracking=use_tracking,
        )

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        frame_stats = {
            "total_workers": total_workers,
            "compliant_count": compliant_count,
            "violation_count": violation_count,
            "compliance_rate": round(compliance_rate, 1),
            "inference_ms": inference_ms,
            "workers": worker_evals,
            "ppe_detections": ppe_detections,
        }
        return annotated_frame, frame_stats, new_violations
