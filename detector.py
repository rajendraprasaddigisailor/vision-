from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DEFAULT_MATCH_THRESHOLD = 0.42
DEFAULT_MATCH_MARGIN = 0.04
DEFAULT_VOTE_REQUIRED = 3
DEFAULT_VOTE_WINDOW = 8
MIN_RECOG_FACE_WIDTH = 60.0
MIN_RECOG_DET_SCORE = 0.70
MIN_RECOG_BLUR_VAR = 30.0
from scipy.optimize import linear_sum_assignment
import onnxruntime as ort

# Keep OpenCV's internal worker pool bounded so it does not contend with ONNX Runtime & FFmpeg
cv2.setNumThreads(2)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _hungarian_match(
    cost_matrix: np.ndarray,
    invalid_cost: float = 1e5,
    dummy_cost: float = 10.0,
) -> list[tuple[int, int]]:
    """Solve 1-to-1 rectangular assignment safely via Hungarian algorithm with dummy unmatched slots."""
    if cost_matrix.size == 0:
        return []
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []

    padded = np.full((n_rows, n_cols + n_rows), invalid_cost * 10.0, dtype=np.float64)
    padded[:, :n_cols] = cost_matrix
    for r in range(n_rows):
        padded[r, n_cols + r] = dummy_cost

    row_ind, col_ind = linear_sum_assignment(padded)
    matches: list[tuple[int, int]] = []
    for r, c in zip(row_ind, col_ind):
        if c < n_cols and cost_matrix[r, c] < invalid_cost:
            matches.append((int(r), int(c)))
    return matches


def _iou(box_a: list[int] | np.ndarray, box_b: list[int] | np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter) / float(area_a + area_b - inter)


def _nms_boxes(boxes: list[list[int]], scores: list[float], iou_threshold: float = 0.55) -> list[int]:
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    while order:
        curr = order.pop(0)
        keep.append(curr)
        order = [idx for idx in order if _iou(boxes[curr], boxes[idx]) < iou_threshold]
    return keep


class PersonDetector:
    """RF-DETR ONNX person detector wrapper."""

    def __init__(self, model_path: str | Path, num_threads: int = 16, max_infer_width: int = 960) -> None:
        self.model_path = str(model_path)
        self.max_infer_width = max_infer_width
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Person detection ONNX model not found: {self.model_path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(0, int(num_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        available = set(ort.get_available_providers())
        if "CUDAExecutionProvider" in available:
            preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            preferred = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=preferred,
        )
        self.active_provider = self.session.get_providers()[0]
        print(f"[Startup] PersonDetector ONNX provider: {self.active_provider}", flush=True)
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_h = int(input_shape[2]) if len(input_shape) >= 4 else 512
        self.input_w = int(input_shape[3]) if len(input_shape) >= 4 else 512
        self._lock = threading.Lock()

        # Warm up ONNX runtime buffers once at startup
        dummy = np.zeros((1, 3, self.input_h, self.input_w), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})

    def detect(self, frame_bgr: np.ndarray, conf_threshold: float = 0.55, nms_iou: float = 0.55) -> list[dict[str, Any]]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        work = frame_bgr
        if w > self.max_infer_width:
            scale = self.max_infer_width / float(w)
            work = cv2.resize(
                frame_bgr,
                (self.max_infer_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_LINEAR,
            )

        resized_bgr = cv2.resize(work, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        img_norm = (rgb.astype(np.float32) * (1.0 / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
        tensor = np.ascontiguousarray(img_norm.transpose(2, 0, 1)[None, ...])

        with self._lock:
            dets, labels = self.session.run(None, {self.input_name: tensor})

        # labels shape: [1, N, 2]; class 0 corresponds to "-m-01g317" (Person)
        logits = labels[0, :, 0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        boxes_raw = dets[0]

        candidates: list[list[int]] = []
        scores: list[float] = []
        for i in range(len(probs)):
            score = float(probs[i])
            if score < conf_threshold:
                continue
            cx, cy, bw, bh = boxes_raw[i]
            x1 = max(0, min(w - 1, int(round((float(cx) - float(bw) * 0.5) * w))))
            y1 = max(0, min(h - 1, int(round((float(cy) - float(bh) * 0.5) * h))))
            x2 = max(0, min(w, int(round((float(cx) + float(bw) * 0.5) * w))))
            y2 = max(0, min(h, int(round((float(cy) + float(bh) * 0.5) * h))))
            if (x2 - x1) < 16 or (y2 - y1) < 16:
                continue
            candidates.append([x1, y1, x2, y2])
            scores.append(score)

        kept = _nms_boxes(candidates, scores, iou_threshold=nms_iou)
        return [
            {"bbox": candidates[idx], "score": scores[idx]}
            for idx in kept
        ]


class FaceEngine:
    """OpenCV YuNet face detector + SFace face recognizer."""

    def __init__(
        self,
        yunet_path: str | Path,
        sface_path: str | Path,
        det_score_threshold: float = 0.55,
    ) -> None:
        self.yunet_path = str(yunet_path)
        self.sface_path = str(sface_path)
        if not os.path.exists(self.yunet_path):
            raise FileNotFoundError(f"YuNet model not found: {self.yunet_path}")
        if not os.path.exists(self.sface_path):
            raise FileNotFoundError(f"SFace model not found: {self.sface_path}")

        self.detector = cv2.FaceDetectorYN.create(
            self.yunet_path,
            "",
            (320, 320),
            det_score_threshold,
            0.3,
            5000,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(self.sface_path, "")
        self._lock = threading.Lock()

    def _detect_raw(self, image_bgr: np.ndarray, min_dim: int = 180, max_dim: int = 960) -> np.ndarray | None:
        if image_bgr is None or image_bgr.size == 0:
            return None
        h, w = image_bgr.shape[:2]
        if h < 16 or w < 16:
            return None

        scale = 1.0
        longest = max(h, w)
        shortest = min(h, w)
        if longest > max_dim:
            scale = max_dim / float(longest)
        elif shortest < min_dim:
            scale = min(3.0, min_dim / float(shortest))

        if abs(scale - 1.0) > 1e-3:
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            work = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        else:
            nw, nh = w, h
            work = image_bgr

        with self._lock:
            self.detector.setInputSize((nw, nh))
            _, faces = self.detector.detect(work)

        if faces is None or len(faces) == 0:
            return None

        mapped = faces.copy()
        if abs(scale - 1.0) > 1e-3:
            mapped[:, :14] /= scale
        return mapped

    def _extract_face_item(
        self,
        frame_bgr: np.ndarray,
        row: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> dict[str, Any]:
        """Compute quality checks and SFace embedding on a full-resolution face detection row."""
        fh, fw = frame_bgr.shape[:2]
        fx, fy, fbw, fbh = row[:4]
        det_score = float(row[14])
        face_width = float(fbw)

        abs_x = int(round(offset_x + fx))
        abs_y = int(round(offset_y + fy))
        abs_box = [
            max(0, abs_x),
            max(0, abs_y),
            min(fw, int(round(offset_x + fx + fbw))),
            min(fh, int(round(offset_y + fy + fbh))),
        ]

        # Crop tight local region on full-res frame; upscale 2x bicubic for small faces (< 80 px).
        pad = int(max(32.0, max(fbw, fbh) * 0.6))
        cx1 = max(0, abs_box[0] - pad)
        cy1 = max(0, abs_box[1] - pad)
        cx2 = min(fw, abs_box[2] + pad)
        cy2 = min(fh, abs_box[3] + pad)
        local_crop = frame_bgr[cy1:cy2, cx1:cx2]
        if local_crop.size == 0:
            return {
                "face_box": abs_box,
                "det_score": det_score,
                "face_width": face_width,
                "blur_var": 0.0,
                "quality_ok": False,
                "reject_reason": "too small",
                "embedding": None,
            }

        local_row = row.copy()
        local_row[0] = (offset_x + fx) - cx1
        local_row[1] = (offset_y + fy) - cy1
        local_row[4:14:2] = (row[4:14:2] + offset_x) - cx1
        local_row[5:14:2] = (row[5:14:2] + offset_y) - cy1

        if face_width < 80.0:
            lc_h, lc_w = local_crop.shape[:2]
            work_crop = cv2.resize(local_crop, (lc_w * 2, lc_h * 2), interpolation=cv2.INTER_CUBIC)
            work_row = local_row.copy()
            work_row[:14] *= 2.0
        else:
            work_crop = local_crop
            work_row = local_row

        with self._lock:
            aligned = self.recognizer.alignCrop(work_crop, work_row)
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        reject_reason = ""
        if face_width < MIN_RECOG_FACE_WIDTH:
            reject_reason = "too small"
        elif lap_var < MIN_RECOG_BLUR_VAR:
            reject_reason = "blurry"
        elif det_score < MIN_RECOG_DET_SCORE:
            reject_reason = "low detection score"

        quality_ok = reject_reason == ""
        feat_vec: np.ndarray | None = None
        if quality_ok:
            with self._lock:
                feat = self.recognizer.feature(aligned)
            feat_vec = feat.astype(np.float32)

        return {
            "face_box": abs_box,
            "det_score": det_score,
            "face_width": face_width,
            "blur_var": lap_var,
            "quality_ok": quality_ok,
            "reject_reason": reject_reason,
            "embedding": feat_vec,
        }

    def detect_and_embed_crop(
        self,
        frame_bgr: np.ndarray,
        person_bbox: list[int],
    ) -> list[dict[str, Any]]:
        """Detect faces in upper 40% of person box (full-res), upscale small faces 2x bicubic, and embed."""
        fh, fw = frame_bgr.shape[:2]
        px1, py1, px2, py2 = person_bbox
        pw = max(1, px2 - px1)
        ph = max(1, py2 - py1)

        cx1 = max(0, int(px1 - pw * 0.10))
        cy1 = max(0, int(py1 - ph * 0.08))
        cx2 = min(fw, int(px2 + pw * 0.10))
        cy2 = min(fh, int(py1 + ph * 0.42))
        if (cy2 - cy1) < 40:
            cy2 = min(fh, py2)

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        faces = self._detect_raw(crop, min_dim=200, max_dim=800)
        if faces is None or len(faces) == 0:
            return []

        results = [self._extract_face_item(frame_bgr, row, offset_x=cx1, offset_y=cy1) for row in faces]
        results.sort(
            key=lambda item: (
                bool(item["quality_ok"]),
                (item["face_box"][2] - item["face_box"][0]) * (item["face_box"][3] - item["face_box"][1]),
            ),
            reverse=True,
        )
        return results

    def detect_all_faces(
        self,
        frame_bgr: np.ndarray,
        person_boxes: list[list[int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Detect faces across full-res upper-head person crops (or full frame if person_boxes is None)."""
        fh, fw = frame_bgr.shape[:2]
        raw_hits: list[tuple[np.ndarray, int, int]] = []

        if person_boxes is not None:
            if not person_boxes:
                return []
            # Inspect the upper head/shoulder crop of each detected person box at full resolution.
            # This runs 3-5x faster than scanning the empty 4K room and avoids shrinking occluded/distant faces.
            for pb in person_boxes:
                px1, py1, px2, py2 = pb
                pw = max(1, px2 - px1)
                ph = max(1, py2 - py1)
                cx1 = max(0, int(round(px1 - pw * 0.06)))
                cy1 = max(0, int(round(py1 - ph * 0.06)))
                cx2 = min(fw, int(round(px2 + pw * 0.06)))
                cy2 = min(fh, int(round(py1 + ph * 0.48)))
                if (cx2 - cx1) < 20 or (cy2 - cy1) < 20:
                    continue
                sub = self._detect_raw(frame_bgr[cy1:cy2, cx1:cx2], min_dim=180, max_dim=480)
                if sub is not None:
                    for sr in sub:
                        raw_hits.append((sr, cx1, cy1))
        else:
            full_faces = self._detect_raw(frame_bgr, min_dim=240, max_dim=960)
            if full_faces is not None:
                for row in full_faces:
                    fbw = float(row[2])
                    if fbw < 80.0:
                        fx, fy, _, fbh = row[:4]
                        rx1 = max(0, int(round(fx - fbw * 0.5)))
                        ry1 = max(0, int(round(fy - fbh * 0.5)))
                        rx2 = min(fw, int(round(fx + fbw * 1.5)))
                        ry2 = min(fh, int(round(fy + fbh * 1.5)))
                        refined = self._detect_raw(frame_bgr[ry1:ry2, rx1:rx2], min_dim=160, max_dim=640)
                        if refined is not None and len(refined) > 0:
                            best_ref = max(refined, key=lambda r: float(r[14]) * float(r[2]) * float(r[3]))
                            raw_hits.append((best_ref, rx1, ry1))
                            continue
                    raw_hits.append((row, 0, 0))

        if not raw_hits:
            return []

        items = [self._extract_face_item(frame_bgr, r, offset_x=ox, offset_y=oy) for r, ox, oy in raw_hits]
        items.sort(
            key=lambda it: (
                bool(it["quality_ok"]),
                it["det_score"] * max(1, (it["face_box"][2] - it["face_box"][0]) * (it["face_box"][3] - it["face_box"][1])),
            ),
            reverse=True,
        )
        unique: list[dict[str, Any]] = []
        for it in items:
            if all(_iou(it["face_box"], kept["face_box"]) < 0.45 for kept in unique):
                unique.append(it)
        return unique

    def detect_all_faces_for_registration(
        self,
        frame_bgr: np.ndarray,
        person_detections: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Find all faces in an image (combining full-frame pass and person-crop passes)."""
        fh, fw = frame_bgr.shape[:2]
        candidates: list[dict[str, Any]] = []

        # 1. Full-frame pass (good for close-ups / uploaded portraits)
        full_faces = self._detect_raw(frame_bgr, min_dim=320, max_dim=1280)
        if full_faces is not None:
            for row in full_faces:
                with self._lock:
                    aligned = self.recognizer.alignCrop(frame_bgr, row)
                    feat = self.recognizer.feature(aligned)
                fx, fy, fbw, fbh = row[:4]
                candidates.append(
                    {
                        "face_box": [
                            max(0, int(round(fx))),
                            max(0, int(round(fy))),
                            min(fw, int(round(fx + fbw))),
                            min(fh, int(round(fy + fbh))),
                        ],
                        "det_score": float(row[14]),
                        "embedding": feat.astype(np.float32),
                    }
                )

        # 2. High-res person crops (good for distant people in 4K RTSP streams)
        if person_detections:
            for det in person_detections:
                for face_item in self.detect_and_embed_crop(frame_bgr, det["bbox"]):
                    candidates.append(face_item)

        if not candidates:
            return []

        # Deduplicate overlapping faces keeping highest detection score / size
        candidates.sort(key=lambda c: c["det_score"], reverse=True)
        unique: list[dict[str, Any]] = []
        for cand in candidates:
            if all(_iou(cand["face_box"], u["face_box"]) < 0.45 for u in unique):
                unique.append(cand)
        return unique

    def cosine_similarity(self, feat_a: np.ndarray, feat_b: np.ndarray) -> float:
        a = np.asarray(feat_a, dtype=np.float32).reshape(1, -1)
        b = np.asarray(feat_b, dtype=np.float32).reshape(1, -1)
        with self._lock:
            return float(self.recognizer.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))


def sanitize_name(name: str) -> str:
    """Sanitize person name for safe folder creation (letters, numbers, _, -)."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_-")
    if not cleaned:
        raise ValueError("Name must contain at least one letter or number.")
    return cleaned


class FaceRegistry:
    """Persistent registered persons store backed by JSON + registered_faces/ + legacy data/faces/."""

    def __init__(
        self,
        data_dir: str | Path,
        face_engine: FaceEngine,
        registered_faces_dir: str | Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.faces_dir = self.data_dir / "faces"
        self.registered_faces_dir = (
            Path(registered_faces_dir)
            if registered_faces_dir is not None
            else self.data_dir.parent / "registered_faces"
        )
        self.registry_file = self.data_dir / "registry.json"
        self.face_engine = face_engine
        self._lock = threading.RLock()
        self.version = 0
        self.persons: dict[str, dict[str, Any]] = {}
        self._emb_matrix: np.ndarray | None = None
        self._emb_meta: list[tuple[str, str]] = []

        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.registered_faces_dir.mkdir(parents=True, exist_ok=True)
        self._load()

    def _rebuild_index(self) -> None:
        vecs: list[np.ndarray] = []
        meta: list[tuple[str, str]] = []
        for pid, p in self.persons.items():
            pname = p["name"]
            for sample in p.get("samples", []):
                emb = sample.get("embedding")
                if not emb:
                    continue
                arr = np.asarray(emb, dtype=np.float32).ravel()
                norm = float(np.linalg.norm(arr))
                if norm > 1e-8:
                    vecs.append(arr / norm)
                    meta.append((pid, pname))
        if vecs:
            self._emb_matrix = np.vstack(vecs).astype(np.float32)
            self._emb_meta = meta
        else:
            self._emb_matrix = None
            self._emb_meta = []

    def _load(self) -> None:
        with self._lock:
            if not self.registry_file.exists():
                self.persons = {}
                self._rebuild_index()
                return
            try:
                raw = json.loads(self.registry_file.read_text(encoding="utf-8"))
                self.persons = raw.get("persons", {})
            except Exception:
                self.persons = {}
            self._rebuild_index()

    def _save(self) -> None:
        with self._lock:
            payload_text = json.dumps({"persons": self.persons}, indent=2)
            tmp = self.registry_file.with_suffix(".tmp")
            tmp.write_text(payload_text, encoding="utf-8")
            replaced = False
            for _ in range(5):
                try:
                    tmp.replace(self.registry_file)
                    replaced = True
                    break
                except PermissionError:
                    time.sleep(0.03)
            if not replaced:
                self.registry_file.write_text(payload_text, encoding="utf-8")
                try:
                    tmp.unlink()
                except OSError:
                    pass
            self.version += 1
            self._rebuild_index()

    def _get_safe_name(self, p: dict[str, Any]) -> str:
        if p.get("safe_name"):
            return str(p["safe_name"])
        try:
            return sanitize_name(p["name"])
        except ValueError:
            return str(p["id"])

    def _resolve_person_id(self, identifier: str) -> str | None:
        if identifier in self.persons:
            return identifier
        ident_lower = identifier.strip().lower()
        for pid, p in self.persons.items():
            if self._get_safe_name(p).lower() == ident_lower:
                return pid
            if p["name"].strip().lower() == ident_lower:
                return pid
        return None

    def _sample_url(self, safe_name: str, sample: dict[str, Any]) -> str | None:
        if sample.get("registered_file"):
            return f"/registered_faces/{safe_name}/{sample['registered_file']}"
        if sample.get("image_file"):
            return f"/api/faces/{sample['image_file']}"
        return None

    def _person_thumbnail_url(self, p: dict[str, Any]) -> str | None:
        safe_name = self._get_safe_name(p)
        profile_path = self.registered_faces_dir / safe_name / "profile.jpg"
        if profile_path.exists():
            return f"/registered_faces/{safe_name}/profile.jpg?v={self.version}"
        samples = p.get("samples", [])
        if samples:
            return self._sample_url(safe_name, samples[0])
        return None

    def _find_or_create_person(self, name: str, person_id: str | None = None) -> tuple[str, str]:
        clean_name = name.strip()
        if not clean_name and not person_id:
            raise ValueError("Person name cannot be empty.")

        target_id = person_id
        if target_id and target_id not in self.persons:
            target_id = self._resolve_person_id(target_id)
        if not target_id:
            clean_lower = clean_name.lower()
            try:
                cand_safe = sanitize_name(clean_name).lower()
            except ValueError:
                cand_safe = ""
            for pid, p in self.persons.items():
                if p["name"].strip().lower() == clean_lower or (
                    cand_safe and self._get_safe_name(p).lower() == cand_safe
                ):
                    target_id = pid
                    clean_name = p["name"]
                    break

        if not target_id:
            target_id = uuid.uuid4().hex[:10]

        now_iso = datetime.now().isoformat(timespec="seconds")
        if target_id not in self.persons:
            safe_name = sanitize_name(clean_name)
            self.persons[target_id] = {
                "id": target_id,
                "name": clean_name,
                "safe_name": safe_name,
                "created_at": now_iso,
                "samples": [],
            }
        else:
            p = self.persons[target_id]
            if not p.get("safe_name"):
                p["safe_name"] = self._get_safe_name(p)
            clean_name = p["name"]

        safe_name = self.persons[target_id]["safe_name"]
        return target_id, safe_name

    def list_persons(self) -> list[dict[str, Any]]:
        with self._lock:
            items = []
            for pid, p in self.persons.items():
                samples = p.get("samples", [])
                safe_name = self._get_safe_name(p)
                previews: list[str] = []
                for s in samples[:5]:
                    url = self._sample_url(safe_name, s)
                    if url:
                        previews.append(url)
                items.append(
                    {
                        "id": pid,
                        "name": p["name"],
                        "safe_name": safe_name,
                        "created_at": p.get("created_at"),
                        "sample_count": len(samples),
                        "thumbnail_url": self._person_thumbnail_url(p),
                        "preview_thumbnails": previews,
                    }
                )
            items.sort(key=lambda x: x["name"].lower())
            return items

    def get_best_sharpness(self, name: str) -> float:
        with self._lock:
            pid = self._resolve_person_id(name)
            if not pid:
                return -1.0
            best = -1.0
            for s in self.persons[pid].get("samples", []):
                best = max(best, float(s.get("sharpness", 0.0)))
            return best

    def add_registered_sample(
        self,
        name: str,
        aligned_bgr: np.ndarray,
        embedding: np.ndarray,
        sharpness: float,
        sample_index: int,
        update_profile: bool = False,
        person_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            target_id, safe_name = self._find_or_create_person(name, person_id=person_id)
            person_dir = self.registered_faces_dir / safe_name
            person_dir.mkdir(parents=True, exist_ok=True)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            fname = f"{ts}_{sample_index}.jpg"
            cv2.imwrite(str(person_dir / fname), aligned_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])

            profile_path = person_dir / "profile.jpg"
            if update_profile or not profile_path.exists():
                cv2.imwrite(str(profile_path), aligned_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])

            now_iso = datetime.now().isoformat(timespec="seconds")
            sample_id = uuid.uuid4().hex[:10]
            vec = np.asarray(embedding, dtype=np.float32).flatten().tolist()
            self.persons[target_id]["samples"].append(
                {
                    "id": sample_id,
                    "registered_file": fname,
                    "embedding": vec,
                    "sharpness": round(float(sharpness), 2),
                    "added_at": now_iso,
                }
            )
            self._save()
            return {
                "id": target_id,
                "name": self.persons[target_id]["name"],
                "safe_name": safe_name,
                "filename": fname,
                "photo_url": f"/registered_faces/{safe_name}/{fname}",
                "sample_count": len(self.persons[target_id]["samples"]),
                "thumbnail_url": self._person_thumbnail_url(self.persons[target_id]),
            }

    def register_face(
        self,
        name: str,
        frame_bgr: np.ndarray,
        face_box: list[int],
        embedding: np.ndarray,
        person_id: str | None = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name and not person_id:
            raise ValueError("Person name cannot be empty.")

        with self._lock:
            target_id, safe_name = self._find_or_create_person(clean_name, person_id=person_id)
            person_dir = self.registered_faces_dir / safe_name
            person_dir.mkdir(parents=True, exist_ok=True)

            fh, fw = frame_bgr.shape[:2]
            x1, y1, x2, y2 = face_box
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            pad_x = int(bw * 0.3)
            pad_y = int(bh * 0.3)
            tx1 = max(0, x1 - pad_x)
            ty1 = max(0, y1 - pad_y)
            tx2 = min(fw, x2 + pad_x)
            ty2 = min(fh, y2 + pad_y)
            crop = frame_bgr[ty1:ty2, tx1:tx2]
            if crop.size > 0:
                crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size > 0 else np.zeros((16, 16), dtype=np.uint8)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            sample_id = uuid.uuid4().hex[:10]
            fname = f"{ts}_{sample_id[:4]}.jpg"
            cv2.imwrite(str(person_dir / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])

            profile_path = person_dir / "profile.jpg"
            if not profile_path.exists():
                cv2.imwrite(str(profile_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])

            now_iso = datetime.now().isoformat(timespec="seconds")
            vec = np.asarray(embedding, dtype=np.float32).flatten().tolist()
            self.persons[target_id]["samples"].append(
                {
                    "id": sample_id,
                    "registered_file": fname,
                    "embedding": vec,
                    "sharpness": round(sharpness, 2),
                    "added_at": now_iso,
                }
            )
            self._save()
            return {
                "id": target_id,
                "name": self.persons[target_id]["name"],
                "safe_name": safe_name,
                "sample_count": len(self.persons[target_id]["samples"]),
                "thumbnail_url": self._person_thumbnail_url(self.persons[target_id]),
            }

    def list_person_photos(self, identifier: str) -> dict[str, Any]:
        with self._lock:
            pid = self._resolve_person_id(identifier)
            if not pid:
                raise KeyError("Person not found.")
            p = self.persons[pid]
            safe_name = self._get_safe_name(p)
            photos = []
            for sample in p.get("samples", []):
                fname = sample.get("registered_file") or sample.get("image_file")
                url = self._sample_url(safe_name, sample)
                if not fname or not url:
                    continue
                photos.append(
                    {
                        "sample_id": sample.get("id"),
                        "filename": fname,
                        "url": url,
                        "added_at": sample.get("added_at"),
                        "sharpness": sample.get("sharpness"),
                    }
                )
            return {
                "id": pid,
                "name": p["name"],
                "safe_name": safe_name,
                "profile_url": self._person_thumbnail_url(p),
                "photos": photos,
            }

    def delete_person_photo(self, identifier: str, filename: str) -> dict[str, Any]:
        with self._lock:
            pid = self._resolve_person_id(identifier)
            if not pid:
                raise KeyError("Person not found.")
            p = self.persons[pid]
            safe_name = self._get_safe_name(p)
            samples = p.get("samples", [])
            kept: list[dict[str, Any]] = []
            removed_sample: dict[str, Any] | None = None
            for s in samples:
                sname = s.get("registered_file") or s.get("image_file")
                if removed_sample is None and sname == filename:
                    removed_sample = s
                else:
                    kept.append(s)

            if removed_sample is None:
                raise FileNotFoundError("Photo not found for this person.")

            p["samples"] = kept
            if removed_sample.get("registered_file"):
                fpath = self.registered_faces_dir / safe_name / removed_sample["registered_file"]
                if fpath.exists():
                    try:
                        fpath.unlink()
                    except OSError:
                        pass
            if removed_sample.get("image_file"):
                fpath = self.faces_dir / removed_sample["image_file"]
                if fpath.exists():
                    try:
                        fpath.unlink()
                    except OSError:
                        pass

            # Refresh profile.jpg from sharpest remaining sample
            person_dir = self.registered_faces_dir / safe_name
            profile_path = person_dir / "profile.jpg"
            best_file = None
            best_sharp = -1.0
            for s in kept:
                rf = s.get("registered_file")
                if rf and (person_dir / rf).exists():
                    sh = float(s.get("sharpness", 0.0))
                    if sh >= best_sharp:
                        best_sharp = sh
                        best_file = person_dir / rf
            if best_file is not None:
                try:
                    shutil.copyfile(best_file, profile_path)
                except OSError:
                    pass
            elif profile_path.exists():
                try:
                    profile_path.unlink()
                except OSError:
                    pass

            self._save()
            return {
                "ok": True,
                "id": pid,
                "name": p["name"],
                "safe_name": safe_name,
                "sample_count": len(kept),
            }

    def delete_person(self, person_id: str) -> bool:
        with self._lock:
            pid = self._resolve_person_id(person_id)
            if not pid:
                return False
            p = self.persons.pop(pid)
            safe_name = self._get_safe_name(p)
            for sample in p.get("samples", []):
                if sample.get("image_file"):
                    fpath = self.faces_dir / sample["image_file"]
                    if fpath.exists():
                        try:
                            fpath.unlink()
                        except OSError:
                            pass
            person_dir = self.registered_faces_dir / safe_name
            if person_dir.exists():
                shutil.rmtree(person_dir, ignore_errors=True)
            self._save()
            return True

    def match_embedding_detailed(
        self,
        query_embedding: np.ndarray | None,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
        margin: float = DEFAULT_MATCH_MARGIN,
    ) -> dict[str, Any]:
        """Match query embedding using per-person top-3 average and margin check."""
        with self._lock:
            if query_embedding is None or self._emb_matrix is None or len(self._emb_meta) == 0:
                return {
                    "matched": False,
                    "person_id": None,
                    "person_name": None,
                    "best_score": 0.0,
                    "second_score": 0.0,
                    "effective_threshold": float(threshold),
                }

            q = np.asarray(query_embedding, dtype=np.float32).ravel()
            q_norm = float(np.linalg.norm(q))
            if q_norm <= 1e-8:
                return {
                    "matched": False,
                    "person_id": None,
                    "person_name": None,
                    "best_score": 0.0,
                    "second_score": 0.0,
                    "effective_threshold": float(threshold),
                }

            sims = self._emb_matrix @ (q / q_norm)
            by_person: dict[str, tuple[str, list[float]]] = {}
            for idx, sim_val in enumerate(sims):
                pid, pname = self._emb_meta[idx]
                if pid not in by_person:
                    by_person[pid] = (pname, [])
                by_person[pid][1].append(float(sim_val))

            if not by_person:
                return {
                    "matched": False,
                    "person_id": None,
                    "person_name": None,
                    "best_score": 0.0,
                    "second_score": 0.0,
                    "effective_threshold": float(threshold),
                }

            ranked: list[tuple[float, str, str]] = []
            for pid, (pname, scores) in by_person.items():
                top3 = sorted(scores, reverse=True)[:3]
                avg_top3 = float(sum(top3) / len(top3))
                ranked.append((avg_top3, pid, pname))
            ranked.sort(key=lambda item: item[0], reverse=True)

            best_score_raw, best_pid, best_name = ranked[0]
            best_score = max(0.0, float(best_score_raw))
            second_score = max(0.0, float(ranked[1][0])) if len(ranked) >= 2 else 0.0

            num_persons = len(ranked)
            reject_reason = ""
            if num_persons == 1:
                effective_threshold = float(threshold) + float(margin)
                if best_score >= effective_threshold:
                    accepted = True
                else:
                    accepted = False
                    reject_reason = "below threshold"
            else:
                effective_threshold = float(threshold)
                if best_score < effective_threshold:
                    accepted = False
                    reject_reason = "below threshold"
                elif (best_score - second_score) < float(margin):
                    accepted = False
                    reject_reason = "margin too small"
                else:
                    accepted = True

            return {
                "matched": bool(accepted),
                "person_id": best_pid if accepted else None,
                "person_name": best_name if accepted else None,
                "candidate_name": best_name,
                "best_score": best_score,
                "second_score": second_score,
                "effective_threshold": effective_threshold,
                "reject_reason": reject_reason,
            }

    def match_embedding(
        self,
        query_embedding: np.ndarray | None,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
        margin: float = DEFAULT_MATCH_MARGIN,
    ) -> tuple[str | None, str | None, float]:
        res = self.match_embedding_detailed(query_embedding, threshold=threshold, margin=margin)
        return res["person_id"], res["person_name"], float(res["best_score"])


def parse_zone_polygon(raw: str | list[Any] | None) -> list[list[float]]:
    """Parse optional ZONE_POLYGON JSON/string into [[x, y], ...] points (empty = whole frame)."""
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            data = json.loads(text)
        except Exception as exc:
            raise ValueError("ZONE_POLYGON must be a JSON list of [x, y] points, e.g. [[0.1,0.1],[0.9,0.1],[0.9,0.9],[0.1,0.9]]") from exc
    elif isinstance(raw, list):
        data = raw
    else:
        raise ValueError("Invalid ZONE_POLYGON format.")

    if not data:
        return []
    if not isinstance(data, list) or len(data) < 3:
        raise ValueError("ZONE_POLYGON must have at least 3 [x, y] points (or be empty for whole frame).")

    pts: list[list[float]] = []
    for item in data:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Each ZONE_POLYGON point must be [x, y].")
        pts.append([float(item[0]), float(item[1])])
    return pts


def resolve_zone_pixels(zone_points: list[list[float]], frame_w: int, frame_h: int) -> np.ndarray | None:
    if not zone_points or len(zone_points) < 3 or frame_w <= 0 or frame_h <= 0:
        return None
    normalized = all(0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0 for p in zone_points)
    if normalized:
        scaled = [[p[0] * frame_w, p[1] * frame_h] for p in zone_points]
    else:
        scaled = zone_points
    return np.array(scaled, dtype=np.int32).reshape(-1, 1, 2)


def box_center_in_zone(
    bbox: list[int],
    zone_points: list[list[float]],
    frame_w: int,
    frame_h: int,
) -> bool:
    poly = resolve_zone_pixels(zone_points, frame_w, frame_h)
    if poly is None:
        return True
    cx = (bbox[0] + bbox[2]) * 0.5
    cy = (bbox[1] + bbox[3]) * 0.5
    return cv2.pointPolygonTest(poly, (cx, cy), False) >= 0


def compute_torso_hsv_hist(frame_bgr: np.ndarray | None, bbox: list[int]) -> np.ndarray | None:
    """Compute a normalized 2D H-S histogram of the person's torso as a tracking tie-breaker."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    tx1 = max(0, int(round(x1 + bw * 0.20)))
    tx2 = min(fw, int(round(x2 - bw * 0.20)))
    ty1 = max(0, int(round(y1 + bh * 0.25)))
    ty2 = min(fh, int(round(y1 + bh * 0.70)))
    if (tx2 - tx1) < 8 or (ty2 - ty1) < 8:
        return None
    crop = frame_bgr[ty1:ty2, tx1:tx2]
    if max(crop.shape[:2]) > 64:
        scale = 64.0 / float(max(crop.shape[:2]))
        crop = cv2.resize(
            crop,
            (max(8, int(round(crop.shape[1] * scale))), max(8, int(round(crop.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist.astype(np.float32)


@dataclass
class PersonTrack:
    track_id: int
    bbox: list[int]
    det_score: float
    status: str = "verifying"  # "authorized" | "verifying" | "unauthorized"
    locked: bool = False
    person_id: str | None = None
    person_name: str | None = None
    face_score: float = 0.0
    second_score: float = 0.0
    face_box: list[int] | None = None
    face_status: str = "no_face"  # "matched" | "unmatched" | "unverified" | "verifying" | "no_face" | "tracked"
    last_auth_time: float = 0.0
    last_good_own_face_time: float = 0.0
    unauth_since: float | None = None
    unverified_since: float | None = None
    first_seen: float = field(default_factory=time.monotonic)
    consecutive_unmatched: int = 0
    consecutive_clear_stranger: int = 0
    consecutive_stranger_locked: int = 0
    contradictory_other_pid: str | None = None
    contradictory_other_votes: int = 0
    vote_history: deque[tuple[str | None, str | None, float]] = field(default_factory=lambda: deque(maxlen=12))
    last_seen: float = field(default_factory=time.monotonic)
    vx: float = 0.0
    vy: float = 0.0
    torso_hist: np.ndarray | None = None
    last_hsv_dist: float = 0.0
    consecutive_hsv_mismatch: int = 0
    face_width: float = 0.0
    debug_face_width: float = 0.0
    debug_face_det: float = 0.0
    debug_blur_var: float = 0.0
    debug_best_name: str = ""
    debug_reject_reason: str = ""
    track_event: str = ""
    vote_count: int = 0
    matched_det_idx: int = -1
    face_quality_ok: bool = False


class PersonTracker:
    """Stable multi-person identity tracker with Hungarian assignment, HSV cue, and lock safety."""

    def __init__(
        self,
        auth_grace_seconds: float = 60.0,
        max_track_age: float = 8.0,
        relink_max_seconds: float = 20.0,
        vote_required: int = DEFAULT_VOTE_REQUIRED,
        vote_window: int = DEFAULT_VOTE_WINDOW,
    ) -> None:
        self.auth_grace_seconds = max(60.0, float(auth_grace_seconds))
        self.max_track_age = max(8.0, float(max_track_age))
        self.relink_max_seconds = max(20.0, float(relink_max_seconds))
        self.vote_window = max(3, min(12, int(vote_window)))
        self.vote_required = max(1, min(self.vote_window, int(vote_required)))
        self._next_id = 1
        self._tracks: dict[int, PersonTrack] = {}
        self._lost_tracks: dict[int, PersonTrack] = {}
        self._last_registry_version = -1
        self.last_events: list[str] = []

    def reset(self) -> None:
        self._tracks.clear()
        self._lost_tracks.clear()
        self.last_events.clear()

    def get_active_ids(self) -> set[int]:
        return set(self._tracks.keys())

    def _drop_lock(self, track: PersonTrack, reason: str, now: float) -> None:
        old_name = track.person_name or "unknown"
        track.locked = False
        track.person_id = None
        track.person_name = None
        track.status = "verifying"
        track.face_status = "verifying"
        track.last_auth_time = 0.0
        track.last_good_own_face_time = 0.0
        track.unverified_since = now
        track.unauth_since = None
        track.consecutive_unmatched = 0
        track.consecutive_clear_stranger = 0
        track.consecutive_stranger_locked = 0
        track.contradictory_other_pid = None
        track.contradictory_other_votes = 0
        track.vote_history.clear()
        track.vote_count = 0
        track.debug_reject_reason = f"lock dropped ({reason})"
        ev = f"lock dropped: track_id={track.track_id} prev_name={old_name} reason={reason}"
        track.track_event = ev
        self.last_events.append(ev)

    def update(
        self,
        detections: list[dict[str, Any]],
        registry_version: int,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        now: float | None = None,
        frame_bgr: np.ndarray | None = None,
    ) -> list[PersonTrack]:
        if now is None:
            now = time.monotonic()
        self.last_events = []

        if registry_version != self._last_registry_version:
            for t in list(self._tracks.values()) + list(self._lost_tracks.values()):
                t.status = "verifying"
                t.locked = False
                t.person_id = None
                t.person_name = None
                t.last_auth_time = 0.0
                t.last_good_own_face_time = 0.0
                t.consecutive_unmatched = 0
                t.consecutive_clear_stranger = 0
                t.consecutive_stranger_locked = 0
                t.contradictory_other_pid = None
                t.contradictory_other_votes = 0
                t.vote_history.clear()
                t.unauth_since = None
                t.unverified_since = now
            self._last_registry_version = registry_version

        # Archive expired active tracks into _lost_tracks for 20s re-linking.
        stale_ids = [tid for tid, t in self._tracks.items() if (now - t.last_seen) > self.max_track_age]
        for tid in stale_ids:
            expired_track = self._tracks.pop(tid)
            self._lost_tracks[tid] = expired_track
            self.last_events.append(
                f"track expired: track_id={tid} name={expired_track.person_name or expired_track.status} age_s={now - expired_track.last_seen:.1f}"
            )

        # Drop lost tracks older than relink_max_seconds (20s).
        dead_lost = [tid for tid, t in self._lost_tracks.items() if (now - t.last_seen) > self.relink_max_seconds]
        for tid in dead_lost:
            self._lost_tracks.pop(tid, None)

        det_hists = [
            compute_torso_hsv_hist(frame_bgr, det["bbox"]) if frame_bgr is not None else None
            for det in detections
        ]

        # Pass 1: Global Hungarian 1-to-1 matching against active tracks
        # using IoU + velocity-predicted distance + HSV torso color histogram.
        invalid_cost = 1e6
        matched_det_to_tid: dict[int, int] = {}
        matched_pair_hsv: dict[int, float] = {}
        active_tids = list(self._tracks.keys())
        if detections and active_tids:
            cost_mat = np.full((len(detections), len(active_tids)), invalid_cost, dtype=np.float64)
            hsv_mat = np.full((len(detections), len(active_tids)), 0.35, dtype=np.float64)
            for det_idx, det in enumerate(detections):
                bbox = det["bbox"]
                dcx = (bbox[0] + bbox[2]) * 0.5
                dcy = (bbox[1] + bbox[3]) * 0.5
                ddiag = max(40.0, math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]))
                dhist = det_hists[det_idx]

                for t_col, tid in enumerate(active_tids):
                    track = self._tracks[tid]
                    dt = min(5.0, max(0.0, now - track.last_seen))
                    pred_dx = track.vx * dt
                    pred_dy = track.vy * dt
                    tb = track.bbox
                    pred_bbox = [
                        tb[0] + pred_dx,
                        tb[1] + pred_dy,
                        tb[2] + pred_dx,
                        tb[3] + pred_dy,
                    ]
                    pcx = (pred_bbox[0] + pred_bbox[2]) * 0.5
                    pcy = (pred_bbox[1] + pred_bbox[3]) * 0.5
                    tdiag = max(40.0, math.hypot(tb[2] - tb[0], tb[3] - tb[1]))

                    iou = max(_iou(bbox, pred_bbox), _iou(bbox, tb))
                    norm_dist = math.hypot(dcx - pcx, dcy - pcy) / max(40.0, 0.5 * (ddiag + tdiag))
                    if iou < 0.08 and norm_dist > 0.70:
                        continue

                    if dhist is not None and track.torso_hist is not None:
                        hsv_dist = float(cv2.compareHist(dhist, track.torso_hist, cv2.HISTCMP_BHATTACHARYYA))
                    else:
                        hsv_dist = 0.35

                    # Avoid stealing a track when clothes strongly mismatch AND a recently lost track matches well.
                    if hsv_dist > 0.65 and dhist is not None and self._lost_tracks:
                        has_lost_match = any(
                            (now - lt.last_seen) <= self.relink_max_seconds
                            and lt.torso_hist is not None
                            and float(cv2.compareHist(dhist, lt.torso_hist, cv2.HISTCMP_BHATTACHARYYA)) <= 0.40
                            and (math.hypot(dcx - (lt.bbox[0] + lt.bbox[2]) * 0.5, dcy - (lt.bbox[1] + lt.bbox[3]) * 0.5) / ddiag) <= 1.35
                            for lt in self._lost_tracks.values()
                        )
                        if has_lost_match:
                            continue

                    hsv_mat[det_idx, t_col] = hsv_dist
                    cost_mat[det_idx, t_col] = (
                        (1.0 - iou) * 0.42
                        + min(1.0, norm_dist) * 0.30
                        + min(1.0, max(0.0, hsv_dist)) * 0.28
                    )

            for r_idx, c_idx in _hungarian_match(cost_mat, invalid_cost=1e5, dummy_cost=10.0):
                tid = active_tids[c_idx]
                matched_det_to_tid[r_idx] = tid
                matched_pair_hsv[r_idx] = float(hsv_mat[r_idx, c_idx])

        # Pass 2: Global Hungarian re-linking of unmatched detections to recently lost tracks (within 20s).
        unmatched_det_indices = [i for i in range(len(detections)) if i not in matched_det_to_tid]
        lost_tids = list(self._lost_tracks.keys())
        relinked_det_indices: set[int] = set()
        if unmatched_det_indices and lost_tids:
            relink_cost = np.full((len(unmatched_det_indices), len(lost_tids)), invalid_cost, dtype=np.float64)
            relink_hsv = np.full((len(unmatched_det_indices), len(lost_tids)), 0.30, dtype=np.float64)
            for row_i, det_idx in enumerate(unmatched_det_indices):
                bbox = detections[det_idx]["bbox"]
                dcx = (bbox[0] + bbox[2]) * 0.5
                dcy = (bbox[1] + bbox[3]) * 0.5
                ddiag = max(40.0, math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]))
                dhist = det_hists[det_idx]

                for col_j, tid in enumerate(lost_tids):
                    lost_t = self._lost_tracks[tid]
                    gap = now - lost_t.last_seen
                    if gap > self.relink_max_seconds:
                        continue
                    tb = lost_t.bbox
                    lcx = (tb[0] + tb[2]) * 0.5 + lost_t.vx * min(2.0, gap)
                    lcy = (tb[1] + tb[3]) * 0.5 + lost_t.vy * min(2.0, gap)
                    tdiag = max(40.0, math.hypot(tb[2] - tb[0], tb[3] - tb[1]))
                    norm_dist = math.hypot(dcx - lcx, dcy - lcy) / max(60.0, 0.5 * (ddiag + tdiag))
                    if norm_dist > 1.35:
                        continue

                    if dhist is not None and lost_t.torso_hist is not None:
                        hsv_dist = float(cv2.compareHist(dhist, lost_t.torso_hist, cv2.HISTCMP_BHATTACHARYYA))
                        if hsv_dist > 0.52:
                            continue
                    else:
                        if norm_dist > 0.70:
                            continue
                        hsv_dist = 0.30

                    bonus = -0.05 if lost_t.locked else 0.0
                    relink_hsv[row_i, col_j] = hsv_dist
                    relink_cost[row_i, col_j] = max(0.0, norm_dist * 0.40 + hsv_dist * 0.60 + bonus)

            for r_idx, c_idx in _hungarian_match(relink_cost, invalid_cost=1e5, dummy_cost=10.0):
                det_idx = unmatched_det_indices[r_idx]
                tid = lost_tids[c_idx]
                lost_t = self._lost_tracks.pop(tid)
                self._tracks[tid] = lost_t
                matched_det_to_tid[det_idx] = tid
                matched_pair_hsv[det_idx] = float(relink_hsv[r_idx, c_idx])
                relinked_det_indices.add(det_idx)

        active_tracks: list[PersonTrack] = []
        for det_idx, det in enumerate(detections):
            bbox = det["bbox"]
            dhist = det_hists[det_idx]
            dcx = (bbox[0] + bbox[2]) * 0.5
            dcy = (bbox[1] + bbox[3]) * 0.5
            best_tid = matched_det_to_tid.get(det_idx)

            max_other_iou = 0.0
            for other_idx, other_det in enumerate(detections):
                if other_idx != det_idx:
                    max_other_iou = max(max_other_iou, _iou(bbox, other_det["bbox"]))

            if best_tid is None:
                track = PersonTrack(
                    track_id=self._next_id,
                    bbox=bbox,
                    det_score=det["score"],
                    first_seen=now,
                    unverified_since=now,
                    last_seen=now,
                    torso_hist=dhist if max_other_iou <= 0.30 else None,
                    track_event="new track id",
                    matched_det_idx=det_idx,
                )
                self._next_id += 1
                self._tracks[track.track_id] = track
                self.last_events.append(f"new track id={track.track_id}")
            else:
                track = self._tracks[best_tid]
                old_cx = (track.bbox[0] + track.bbox[2]) * 0.5
                old_cy = (track.bbox[1] + track.bbox[3]) * 0.5
                old_bw = max(1.0, float(track.bbox[2] - track.bbox[0]))
                jump_px = math.hypot(dcx - old_cx, dcy - old_cy)

                dt_vel = max(0.05, now - track.last_seen)
                if dt_vel <= 5.0:
                    raw_vx = max(-600.0, min(600.0, (dcx - old_cx) / dt_vel))
                    raw_vy = max(-600.0, min(600.0, (dcy - old_cy) / dt_vel))
                    track.vx = 0.65 * track.vx + 0.35 * raw_vx
                    track.vy = 0.65 * track.vy + 0.35 * raw_vy

                track.bbox = bbox
                track.det_score = det["score"]
                track.last_seen = now
                track.matched_det_idx = det_idx

                if jump_px > 0.6 * old_bw:
                    self.last_events.append(
                        f"track {track.track_id} center moved {jump_px:.1f} px in one update (ratio={jump_px / old_bw:.2f}x width)"
                    )

                if det_idx in relinked_det_indices:
                    track.track_event = "relinked lost track"
                    self.last_events.append(
                        f"relinked track id={track.track_id} (locked={track.person_name or 'none'})"
                    )
                else:
                    track.track_event = ""

                # Lock safety check 1: Drop lock if box center jumped > 1.5x box width in a single update
                if track.locked and jump_px > 1.5 * old_bw:
                    self._drop_lock(track, f"box jump {jump_px:.0f}px > 1.5x width", now)

                # Lock safety check 2: Drop lock if torso color histogram changed strongly on clean non-overlapping view
                pair_hsv = matched_pair_hsv.get(det_idx, 0.0)
                track.last_hsv_dist = pair_hsv
                if dhist is not None and track.torso_hist is not None and max_other_iou <= 0.30:
                    if pair_hsv >= 0.65:
                        track.consecutive_hsv_mismatch += 1
                    else:
                        track.consecutive_hsv_mismatch = 0
                    if track.locked and (pair_hsv >= 0.72 or track.consecutive_hsv_mismatch >= 2):
                        self._drop_lock(track, f"torso color changed strongly (hsv={pair_hsv:.2f})", now)
                        track.torso_hist = dhist
                    elif track.consecutive_hsv_mismatch == 0:
                        blended = 0.85 * track.torso_hist + 0.15 * dhist
                        cv2.normalize(blended, blended, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
                        track.torso_hist = blended
                elif track.torso_hist is None and dhist is not None and max_other_iou <= 0.30:
                    track.torso_hist = dhist

            face_eval_performed = bool(det.get("face_eval_performed", True))
            if not face_eval_performed:
                # Intermediate RF-DETR-only cycle (between 1/sec face checks): keep existing lock/status intact
                # unless lock safety above already dropped it!
                if track.status == "authorized" and not track.locked:
                    track.status = "verifying"
                active_tracks.append(track)
                continue

            has_face = det.get("face_box") is not None
            quality_ok = bool(det.get("quality_ok", True))
            face_width = float(det.get("face_width", 80.0 if has_face else 0.0))
            is_clear_good_face = has_face and quality_ok and face_width >= 80.0
            raw_matched_pid = det.get("matched_person_id") if quality_ok else None
            raw_matched_name = det.get("matched_person_name") if quality_ok else None
            face_matched = raw_matched_pid is not None

            track.face_box = det.get("face_box")
            track.face_quality_ok = bool(has_face and quality_ok)
            track.face_width = face_width if has_face else 0.0
            track.face_score = float(det.get("face_score", 0.0))
            track.second_score = float(det.get("second_score", 0.0))
            track.debug_face_width = face_width if has_face else 0.0
            track.debug_face_det = float(det.get("face_det_score", 0.0))
            track.debug_blur_var = float(det.get("blur_var", 0.0))
            track.debug_best_name = str(det.get("candidate_name") or raw_matched_name or "")
            raw_reason = str(det.get("reject_reason") or "")
            req_thresh = float(det.get("required_threshold", match_threshold))

            # Locked identity safety & maintenance
            if track.locked and track.person_id is not None and track.person_name is not None:
                if raw_matched_pid == track.person_id:
                    track.vote_history.append((raw_matched_pid, raw_matched_name, track.face_score))
                    track.contradictory_other_votes = 0
                    track.contradictory_other_pid = None
                    track.consecutive_stranger_locked = 0
                    track.consecutive_unmatched = 0
                    track.last_auth_time = now
                    if quality_ok:
                        track.last_good_own_face_time = now
                    track.status = "authorized"
                    track.face_status = "matched"
                    track.debug_reject_reason = "accepted"
                    track.unauth_since = None
                    active_tracks.append(track)
                    continue
                elif is_clear_good_face and raw_matched_pid is not None and raw_matched_pid != track.person_id:
                    # 3 consecutive clear good faces (>= 80px) matching ANOTHER registered person -> drop lock!
                    track.consecutive_stranger_locked = 0
                    if track.contradictory_other_pid == raw_matched_pid:
                        track.contradictory_other_votes += 1
                    else:
                        track.contradictory_other_pid = raw_matched_pid
                        track.contradictory_other_votes = 1

                    if track.contradictory_other_votes >= 3:
                        self._drop_lock(track, f"3 consecutive good faces matched {raw_matched_name}", now)
                        track.vote_history.append((raw_matched_pid, raw_matched_name, track.face_score))
                    else:
                        track.status = "authorized"
                        track.face_status = "tracked"
                        track.debug_reject_reason = f"locked hold ({raw_reason or 'other registered'} {track.contradictory_other_votes}/3)"
                        track.unauth_since = None
                        active_tracks.append(track)
                        continue
                elif is_clear_good_face and raw_matched_pid is None:
                    # 3 consecutive clear good faces (>= 80px) clearly matching NOBODY -> drop lock!
                    track.contradictory_other_votes = 0
                    track.contradictory_other_pid = None
                    track.consecutive_stranger_locked += 1
                    if track.consecutive_stranger_locked >= 3:
                        self._drop_lock(track, f"3 consecutive good stranger faces (score={track.face_score:.2f})", now)
                        track.vote_history.append((None, None, track.face_score))
                        track.consecutive_clear_stranger = 3
                    else:
                        track.status = "authorized"
                        track.face_status = "tracked"
                        track.debug_reject_reason = f"locked hold ({raw_reason or 'unmatched'} {track.consecutive_stranger_locked}/3)"
                        track.unauth_since = None
                        active_tracks.append(track)
                        continue
                else:
                    # Side profile (<80px), poor quality, or no face -> keep lock safely up to grace period
                    track.contradictory_other_votes = 0
                    track.contradictory_other_pid = None
                    track.consecutive_stranger_locked = 0
                    track.status = "authorized"
                    track.face_status = "tracked"
                    track.unauth_since = None
                    if not has_face:
                        track.debug_reject_reason = "locked hold (no face)"
                    elif not quality_ok:
                        track.debug_reject_reason = f"locked hold ({raw_reason or 'low quality'})"
                    else:
                        track.debug_reject_reason = f"locked hold ({raw_reason or 'small face'})"
                    active_tracks.append(track)
                    continue

            # Track is NOT locked: record good quality votes
            if has_face and quality_ok:
                if face_matched:
                    track.vote_history.append((raw_matched_pid, raw_matched_name, track.face_score))
                    track.consecutive_clear_stranger = 0
                else:
                    track.vote_history.append((None, None, track.face_score))
                    if face_width >= 80.0:
                        track.consecutive_clear_stranger += 1

            recent_votes = list(track.vote_history)[-self.vote_window :]
            vote_scores: dict[tuple[str, str], list[float]] = {}
            for v_pid, v_name, v_score in recent_votes:
                if v_pid is not None and v_name is not None:
                    vote_scores.setdefault((v_pid, v_name), []).append(float(v_score))

            winner_pid: str | None = None
            winner_name: str | None = None
            winner_votes = 0
            if vote_scores:
                best_pair, scores_list = max(
                    vote_scores.items(),
                    key=lambda kv: (len(kv[1]), sum(kv[1]) / len(kv[1])),
                )
                winner_votes = len(scores_list)
                winner_avg = sum(scores_list) / float(winner_votes)
                if winner_votes >= self.vote_required and winner_avg >= req_thresh:
                    winner_pid, winner_name = best_pair

            track.vote_count = winner_votes

            if face_matched and winner_pid is not None:
                # Lock registered identity onto this track
                track.status = "authorized"
                track.locked = True
                track.person_id = winner_pid
                track.person_name = winner_name
                track.face_status = "matched"
                track.debug_reject_reason = "accepted"
                track.last_auth_time = now
                track.last_good_own_face_time = now
                track.unauth_since = None
                track.unverified_since = None
                track.consecutive_unmatched = 0
                track.consecutive_clear_stranger = 0
                track.consecutive_stranger_locked = 0
            else:
                if track.unverified_since is None:
                    track.unverified_since = now
                frame_age = now - (track.unverified_since or track.first_seen)

                if face_matched:
                    track.face_status = "verifying"
                    base_reason = f"not enough votes ({winner_votes}/{self.vote_required})"
                elif has_face and not quality_ok:
                    track.face_status = "unverified"
                    base_reason = f"low quality ({raw_reason or 'blur/size'})"
                elif has_face:
                    track.face_status = "unmatched"
                    base_reason = raw_reason or "below threshold"
                else:
                    track.face_status = "no_face"
                    base_reason = "no face"

                # Turn UNAUTHORIZED only after >=5 consecutive clear good faces (>=80px) or >=10s unverified in frame.
                if track.consecutive_clear_stranger >= 5 or frame_age >= 10.0:
                    track.status = "unauthorized"
                    track.person_id = None
                    track.person_name = None
                    track.debug_reject_reason = (
                        f"5+ non-matching faces ({base_reason})"
                        if track.consecutive_clear_stranger >= 5
                        else f"10s unverified timeout ({base_reason})"
                    )
                    if track.unauth_since is None:
                        track.unauth_since = now
                else:
                    track.status = "verifying"
                    track.person_id = None
                    track.person_name = None
                    track.debug_reject_reason = base_reason
                    track.unauth_since = None

            active_tracks.append(track)

        # Neighbor safety rule: never show a registered name on a track with no own good face > 20s
        # while another unlocked track beside it currently has a good unknown face.
        for track in active_tracks:
            if not (track.locked and track.status == "authorized"):
                continue
            no_own_secs = now - (track.last_good_own_face_time or track.last_auth_time or now)
            if no_own_secs <= 20.0:
                continue
            tcx = (track.bbox[0] + track.bbox[2]) * 0.5
            tcy = (track.bbox[1] + track.bbox[3]) * 0.5
            tbw = max(40.0, float(track.bbox[2] - track.bbox[0]))
            for other in active_tracks:
                if other.track_id == track.track_id or other.locked:
                    continue
                has_good_unknown_face = (
                    other.face_box is not None
                    and other.face_quality_ok
                    and other.face_width >= 60.0
                    and other.person_id is None
                )
                if not has_good_unknown_face:
                    continue
                ocx = (other.bbox[0] + other.bbox[2]) * 0.5
                ocy = (other.bbox[1] + other.bbox[3]) * 0.5
                obw = max(40.0, float(other.bbox[2] - other.bbox[0]))
                neighbor_dist = math.hypot(tcx - ocx, tcy - ocy)
                if neighbor_dist <= 2.5 * max(tbw, obw):
                    self._drop_lock(
                        track,
                        f"no own good face for {no_own_secs:.1f}s beside unlocked unknown track {other.track_id}",
                        now,
                    )
                    break

        return active_tracks
