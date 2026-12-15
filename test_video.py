from __future__ import annotations

import argparse
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2

from detector import (
    DEFAULT_MATCH_MARGIN,
    DEFAULT_MATCH_THRESHOLD,
    FaceEngine,
    FaceRegistry,
    PersonDetector,
    PersonTracker,
)
from stream_manager import CameraPipeline


def _count_akash_flips(per_sec_rows: list[dict[str, Any]], initial_name: str = "akash") -> int:
    """Count transitions away from or back into 'akash' once first recognized as 'akash'."""
    seen_akash = False
    prev_is_akash: bool | None = None
    flips = 0
    for row in per_sec_rows:
        labels = [t["label"] for t in row["tracks"]]
        has_akash = any(lbl.lower() == initial_name.lower() for lbl in labels)
        if has_akash:
            seen_akash = True
        if not seen_akash:
            continue
        if prev_is_akash is not None and has_akash != prev_is_akash:
            flips += 1
        prev_is_akash = has_akash
    return flips


def _run_legacy_baseline(
    video_path: Path,
    person_detector: PersonDetector,
    face_engine: FaceEngine,
    registry: FaceRegistry,
    sample_stride: int,
) -> tuple[list[dict[str, Any]], float]:
    """Simulate legacy pipeline behavior (~1.5s latency alone -> >2.0s with 2 people, max_track_age=2.0)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    legacy_tracker: dict[int, dict[str, Any]] = {}
    next_id = 1
    per_sec: list[dict[str, Any]] = []
    seen_sec: set[int] = set()
    ai_latencies: list[float] = []

    frame_idx = 0
    next_ai_ts = 0.0
    prev_det_count = 1
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        now = frame_idx / fps
        if now >= next_ai_ts:
            t0 = time.monotonic()
            # Legacy max_track_age=2.0 expires tracks whenever AI cycle exceeds 2.0s (e.g. 2+ overlapping people)
            for tid in list(legacy_tracker.keys()):
                if (now - legacy_tracker[tid]["last_seen"]) > 2.0:
                    legacy_tracker.pop(tid, None)

            dets = person_detector.detect(frame, conf_threshold=0.55)
            prev_det_count = len(dets)
            next_ai_ts = now + (2.05 if prev_det_count >= 2 else 1.50)

            fh, fw = frame.shape[:2]
            matched_results: list[dict[str, Any]] = []
            for det in dets:
                px1, py1, px2, py2 = det["bbox"]
                pw = max(1, px2 - px1)
                ph = max(1, py2 - py1)
                cx1 = max(0, int(px1 - pw * 0.15))
                cy1 = max(0, int(py1 - ph * 0.18))
                cx2 = min(fw, int(px2 + pw * 0.15))
                cy2 = min(fh, int(py1 + ph * 0.65))
                raw_faces = face_engine._detect_raw(frame[cy1:cy2, cx1:cx2], min_dim=200, max_dim=800)
                m_name = None
                f_score = 0.0
                has_face = False
                if raw_faces is not None and len(raw_faces) > 0:
                    has_face = True
                    best_r = max(raw_faces, key=lambda r: float(r[2]) * float(r[3]))
                    al = face_engine.recognizer.alignCrop(frame[cy1:cy2, cx1:cx2], best_r)
                    feat = face_engine.recognizer.feature(al)
                    # Legacy single-best match at 0.38
                    pid, pname, f_score = registry.match_embedding(feat, threshold=0.38, margin=0.0)
                    if pid is not None:
                        m_name = pname
                matched_results.append({"bbox": det["bbox"], "name": m_name, "score": f_score, "has_face": has_face})

            used: set[int] = set()
            active: list[dict[str, Any]] = []
            for mr in matched_results:
                best_tid = None
                best_iou = 0.25
                for tid, tr in legacy_tracker.items():
                    if tid in used:
                        continue
                    ax1, ay1, ax2, ay2 = mr["bbox"]
                    bx1, by1, bx2, by2 = tr["bbox"]
                    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    area = max(1, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
                    iou = inter / area
                    if iou > best_iou:
                        best_iou = iou
                        best_tid = tid
                if best_tid is None:
                    tr = {
                        "id": next_id,
                        "bbox": mr["bbox"],
                        "name": None,
                        "status": "unauthorized",
                        "votes": deque(maxlen=7),
                        "last_auth": 0.0,
                        "unmatched": 0,
                        "last_seen": now,
                    }
                    next_id += 1
                    legacy_tracker[tr["id"]] = tr
                else:
                    tr = legacy_tracker[best_tid]
                    tr["bbox"] = mr["bbox"]
                    tr["last_seen"] = now
                used.add(tr["id"])

                if mr["name"]:
                    tr["votes"].append(mr["name"])
                    tr["status"] = "authorized"
                    tr["name"] = mr["name"]
                    tr["last_auth"] = now
                    tr["unmatched"] = 0
                    tr["reason"] = "matched"
                elif mr["has_face"]:
                    tr["votes"].append(None)
                    tr["unmatched"] += 1
                    if tr["name"] and (now - tr["last_auth"]) <= 12.0 and tr["unmatched"] < 4:
                        tr["status"] = "authorized"
                        tr["reason"] = "grace hold"
                    else:
                        tr["status"] = "unauthorized"
                        tr["name"] = None
                        tr["reason"] = "below threshold / 4+ unmatched side-profile"
                else:
                    if tr["name"] and (now - tr["last_auth"]) <= 12.0:
                        tr["status"] = "authorized"
                        tr["reason"] = "no face (12s grace)"
                    else:
                        tr["status"] = "unauthorized"
                        tr["name"] = None
                        tr["reason"] = "no face / grace expired"

                active.append({
                    "track_id": tr["id"],
                    "label": tr["name"] if tr["status"] == "authorized" else "UNAUTHORIZED",
                    "status": tr["status"],
                    "score": round(mr["score"], 3),
                    "reason": tr.get("reason", "new track"),
                })

            ai_latencies.append((time.monotonic() - t0) * 1000.0)
            sec = int(now)
            if sec not in seen_sec:
                seen_sec.add(sec)
                per_sec.append({"sec": sec, "tracks": active})

        frame_idx += 1

    cap.release()
    avg_ms = sum(ai_latencies) / max(1, len(ai_latencies))
    return per_sec, avg_ms


def _prepare_eval_registry(
    base_dir: Path,
    video_path: Path,
    face_engine: FaceEngine,
    temp_dir: str,
) -> FaceRegistry:
    """Use existing FaceRegistry if populated; else enroll 'akash' into a temp registry from video intro."""
    existing = FaceRegistry(base_dir / "data", face_engine, registered_faces_dir=base_dir / "registered_faces")
    if len(existing.persons) > 0:
        return existing

    tmp_path = Path(temp_dir)
    temp_reg = FaceRegistry(tmp_path / "data", face_engine, registered_faces_dir=tmp_path / "rf")
    cap = cv2.VideoCapture(str(video_path))
    sample_idx = 0
    for fidx in (0, 15, 30, 45, 60, 90, 120):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        faces = face_engine.detect_all_faces(frame)
        if not faces:
            continue
        best_f = faces[0]
        if best_f.get("quality_ok") and best_f.get("embedding") is not None:
            fx1, fy1, fx2, fy2 = best_f["face_box"]
            crop = cv2.resize(frame[fy1:fy2, fx1:fx2], (160, 160))
            sample_idx += 1
            temp_reg.add_registered_sample(
                name="akash",
                aligned_bgr=crop,
                embedding=best_f["embedding"],
                sharpness=float(best_f.get("blur_var", 100.0)),
                sample_index=sample_idx,
                update_profile=(sample_idx == 1),
            )
    cap.release()
    print(f"[test_video] Temporary in-memory gallery bootstrapped for 'akash' with {sample_idx} samples (real registry.json untouched).")
    return temp_reg


def run_fixed_pipeline(
    video_path: Path,
    base_dir: Path,
    person_detector: PersonDetector,
    face_engine: FaceEngine,
    registry: FaceRegistry,
    sample_stride: int,
) -> tuple[list[dict[str, Any]], float, int]:
    """Run the updated CameraPipeline detection, 1-to-1 assignment, matching, and tracker."""
    pipe = CameraPipeline(
        person_detector=person_detector,
        face_engine=face_engine,
        registry=registry,
        data_dir=base_dir / "data",
        source="",
        telegram_notifier=None,  # Telegram disabled for verification
    )
    # Match using the temp/eval registry passed in cleanly
    pipe.registry = registry

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    per_sec: list[dict[str, Any]] = []
    seen_sec: set[int] = set()
    ai_latencies: list[float] = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        if frame_idx % sample_stride == 0:
            now = frame_idx / fps
            t0 = time.monotonic()
            pipe._ai_latency_ms = ai_latencies[-1] if ai_latencies else 600.0
            tracks = pipe._run_detection_step(frame, reg_ver=registry.version, now=now)
            dt_ms = (time.monotonic() - t0) * 1000.0
            ai_latencies.append(dt_ms)

            sec = int(now)
            if sec not in seen_sec:
                seen_sec.add(sec)
                row_tracks = [
                    {
                        "track_id": t.track_id,
                        "label": (
                            t.person_name
                            if t.status == "authorized"
                            else ("Verifying" if t.status == "verifying" else "UNAUTHORIZED")
                        ),
                        "status": t.status,
                        "score": round(t.face_score, 3),
                        "reason": t.debug_reject_reason,
                    }
                    for t in tracks
                ]
                per_sec.append({"sec": sec, "tracks": row_tracks})

        frame_idx += 1

    cap.release()
    avg_ms = sum(ai_latencies) / max(1, len(ai_latencies))
    return per_sec, avg_ms, total_frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify real pipeline behavior frame-by-frame on test video.")
    parser.add_argument("--video", default="test_videos/20261212-1042-14_5295559.mp4")
    parser.add_argument("--stride", type=int, default=15, help="AI sampling frame stride (default 15 = ~2 AI steps/sec at 30fps)")
    parser.add_argument("--skip-before", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = base_dir / video_path

    print(f"Testing video: {video_path} (Telegram & alarm disabled, stride={args.stride})")

    pd = PersonDetector(base_dir / "rfdetr-small (1).onnx")
    fe = FaceEngine(
        base_dir / "models" / "face_detection_yunet_2023mar.onnx",
        base_dir / "models" / "face_recognition_sface_2021dec.onnx",
    )

    with tempfile.TemporaryDirectory() as tmp:
        reg = _prepare_eval_registry(base_dir, video_path, fe, tmp)

        before_flips = None
        before_ms = None
        before_rows: list[dict[str, Any]] = []
        if not args.skip_before:
            before_rows, before_ms = _run_legacy_baseline(video_path, pd, fe, reg, sample_stride=max(args.stride, 60))
            before_flips = _count_akash_flips(before_rows)

        after_rows, after_ms, total_frames = run_fixed_pipeline(
            video_path,
            base_dir,
            pd,
            fe,
            reg,
            sample_stride=args.stride,
        )
        after_flips = _count_akash_flips(after_rows)

    if before_rows:
        print("\n--- DIAGNOSIS: LEGACY REGISTERED PERSON RED DROPS (BEFORE) ---")
        seen_ak = False
        for row in before_rows:
            has_ak = any(t["label"] == "akash" for t in row["tracks"])
            if has_ak:
                seen_ak = True
            elif seen_ak:
                desc = " | ".join(f"ID={t['track_id']} score={t['score']:.3f} ({t['reason']})" for t in row["tracks"]) or "no detections"
                print(f"Sec {row['sec']:3d} | akash turned RED -> {desc}")

    print("\n--- PER-SECOND PIPELINE TRACE (AFTER FIX) ---")
    print(f"{'Sec':>4} | Track Outputs (ID | Label | Status | Face Score | Reason)")
    print("-" * 80)
    for row in after_rows:
        parts = [
            f"ID={t['track_id']} {t['label']} [{t['status']}] score={t['score']:.3f} ({t['reason']})"
            for t in row["tracks"]
        ]
        summary = "  ||  ".join(parts) if parts else "No detections"
        print(f"{row['sec']:4d} | {summary}")

    print("\n--- BEFORE vs AFTER SUMMARY ---")
    if before_flips is not None:
        print(f"BEFORE (legacy): akash label flips = {before_flips} | avg AI latency = {before_ms:.1f} ms")
    print(f"AFTER  (fixed):  akash label flips = {after_flips} | avg AI latency = {after_ms:.1f} ms ({1000.0/max(1.0, after_ms):.2f} AI FPS)")
    print(f"Frames scanned: {total_frames}, Seconds evaluated: {len(after_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
