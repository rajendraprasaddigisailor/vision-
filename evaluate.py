from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from detector import (
    DEFAULT_MATCH_MARGIN,
    DEFAULT_MATCH_THRESHOLD,
    MIN_RECOG_BLUR_VAR,
    MIN_RECOG_DET_SCORE,
    MIN_RECOG_FACE_WIDTH,
    FaceEngine,
    FaceRegistry,
)


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _iter_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.name.lower() != "profile.jpg"
    )


def _extract_probe(
    face_engine: FaceEngine,
    img_path: Path,
    apply_quality_gate: bool = True,
    skip_size_for_thumbnails: bool = False,
) -> dict[str, Any]:
    frame = cv2.imread(str(img_path))
    if frame is None or frame.size == 0:
        return {"ok": False, "reason": "unreadable", "embedding": None}

    faces = face_engine._detect_raw(frame, min_dim=200, max_dim=1280)
    if faces is None or len(faces) == 0:
        return {"ok": False, "reason": "no_face", "embedding": None}

    # Pick largest detected face in the test photo
    row = max(faces, key=lambda r: float(r[2]) * float(r[3]))
    face_w = float(row[2])
    det_score = float(row[14])

    with face_engine._lock:
        aligned = face_engine.recognizer.alignCrop(frame, row)
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        feat = face_engine.recognizer.feature(aligned).astype(np.float32)

    is_aligned_thumb = skip_size_for_thumbnails and max(frame.shape[:2]) <= 180
    quality_ok = True
    reason = ""
    if not is_aligned_thumb and face_w < MIN_RECOG_FACE_WIDTH:
        quality_ok = False
        reason = f"too_small ({face_w:.0f}px)"
    elif det_score < MIN_RECOG_DET_SCORE:
        quality_ok = False
        reason = f"low_det ({det_score:.2f})"
    elif lap_var < MIN_RECOG_BLUR_VAR:
        quality_ok = False
        reason = f"blurry ({lap_var:.0f})"

    if apply_quality_gate and not quality_ok:
        return {"ok": False, "reason": reason, "embedding": None, "det_score": det_score, "face_width": face_w, "blur_var": lap_var}

    return {
        "ok": True,
        "reason": reason or "ok",
        "embedding": feat,
        "det_score": det_score,
        "face_width": face_w,
        "blur_var": lap_var,
    }


def _score_samples_by_person(
    registry: FaceRegistry,
    query_embedding: np.ndarray,
    exclude_name: str | None = None,
    exclude_sample_index: int | None = None,
    mode: str = "top3",
) -> list[tuple[float, str]]:
    """Compute per-person similarity scores (excluding optional leave-one-out sample)."""
    q = np.asarray(query_embedding, dtype=np.float32).ravel()
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-8:
        return []
    q_unit = q / q_norm

    by_person: dict[str, list[float]] = {}
    for p in registry.persons.values():
        pname = p["name"]
        sims: list[float] = []
        for idx, sample in enumerate(p.get("samples", [])):
            if exclude_name and pname.lower() == exclude_name.lower() and idx == exclude_sample_index:
                continue
            emb = sample.get("embedding")
            if not emb:
                continue
            arr = np.asarray(emb, dtype=np.float32).ravel()
            norm = float(np.linalg.norm(arr))
            if norm > 1e-8:
                sims.append(float(np.dot(arr / norm, q_unit)))
        if sims:
            by_person[pname] = sims

    ranked: list[tuple[float, str]] = []
    for pname, sims in by_person.items():
        if mode == "single_best":
            score = max(sims)
        else:
            top3 = sorted(sims, reverse=True)[:3]
            score = sum(top3) / float(len(top3))
        ranked.append((max(0.0, float(score)), pname))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def _decide(ranked: list[tuple[float, str]], threshold: float, margin: float, single_person_bonus: bool = True) -> str | None:
    if not ranked:
        return None
    best_score, best_name = ranked[0]
    second_score = ranked[1][0] if len(ranked) >= 2 else 0.0
    if len(ranked) == 1:
        eff_thresh = threshold + (margin if single_person_bonus else 0.0)
        return best_name if best_score >= eff_thresh else None
    if best_score >= threshold and (best_score - second_score) >= margin:
        return best_name
    return None


def evaluate_dataset(
    registry: FaceRegistry,
    registered_probes: list[tuple[str, dict[str, Any]]],
    stranger_probes: list[tuple[str, dict[str, Any]]],
    threshold: float,
    margin: float,
    mode: str = "top3",
    single_person_bonus: bool = True,
) -> dict[str, Any]:
    correct = 0
    false_rejects = 0
    misidentified = 0
    false_accepts = 0

    for expected_name, probe in registered_probes:
        if not probe.get("ok") or probe.get("embedding") is None:
            false_rejects += 1
            continue
        ranked = _score_samples_by_person(
            registry,
            probe["embedding"],
            exclude_name=probe.get("loo_name"),
            exclude_sample_index=probe.get("loo_idx"),
            mode=mode,
        )
        pred = _decide(ranked, threshold, margin, single_person_bonus=single_person_bonus)
        if pred is not None and pred.lower() == expected_name.lower():
            correct += 1
        else:
            false_rejects += 1
            if pred is not None:
                misidentified += 1

    for _, probe in stranger_probes:
        if not probe.get("ok") or probe.get("embedding") is None:
            continue
        ranked = _score_samples_by_person(registry, probe["embedding"], mode=mode)
        pred = _decide(ranked, threshold, margin, single_person_bonus=single_person_bonus)
        if pred is not None:
            false_accepts += 1

    return {
        "threshold": threshold,
        "margin": margin,
        "total_registered": len(registered_probes),
        "total_strangers": len(stranger_probes),
        "correct": correct,
        "false_rejects": false_rejects,
        "misidentified": misidentified,
        "false_accepts": false_accepts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate face recognition thresholds and margins.")
    parser.add_argument("--test-dir", default="test_images", help="Root folder with registered/<name>/*.jpg and strangers/*.jpg")
    parser.add_argument("--registry-dir", default="data", help="Data directory containing registry.json")
    parser.add_argument("--registered-faces", default="registered_faces", help="Directory with registered_faces/<name>/")
    parser.add_argument("--self-eval-fallback", action="store_true", help="Also include registered_faces/ leave-one-out and data/alerts/ stranger crops if test_images is missing/empty")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    fe = FaceEngine(
        base_dir / "models" / "face_detection_yunet_2023mar.onnx",
        base_dir / "models" / "face_recognition_sface_2021dec.onnx",
    )
    registry = FaceRegistry(base_dir / args.registry_dir, fe, registered_faces_dir=base_dir / args.registered_faces)

    test_root = Path(args.test_dir)
    if not test_root.is_absolute():
        test_root = base_dir / test_root

    reg_dir = test_root / "registered"
    stranger_dir = test_root / "strangers"

    registered_files: list[tuple[str, Path, int | None]] = []
    if reg_dir.exists():
        for person_dir in sorted(p for p in reg_dir.iterdir() if p.is_dir()):
            for img in _iter_images(person_dir):
                registered_files.append((person_dir.name, img, None))

    stranger_files: list[Path] = _iter_images(stranger_dir)

    if args.self_eval_fallback and not registered_files:
        for p in registry.persons.values():
            pname = p["name"]
            for idx, sample in enumerate(p.get("samples", [])):
                rf = sample.get("registered_file")
                if rf:
                    fp = registry.registered_faces_dir / registry._get_safe_name(p) / rf
                    if fp.is_file():
                        registered_files.append((pname, fp, idx))

    if args.self_eval_fallback and not stranger_files:
        alerts_dir = (base_dir / args.registry_dir) / "alerts"
        if alerts_dir.exists():
            stranger_files.extend(sorted(alerts_dir.glob("ev_*_person.jpg"))[:20])

    if not registered_files and not stranger_files:
        print(f"No evaluation images found under '{test_root}'.")
        print(f"Expected folders:\n  {reg_dir / '<name>' / '*.jpg'}\n  {stranger_dir / '*.jpg'}")
        print("Tip: run with --self-eval-fallback to test stored embeddings & alert snapshots.")
        return 1

    strict_reg: list[tuple[str, dict[str, Any]]] = []
    legacy_reg: list[tuple[str, dict[str, Any]]] = []
    for pname, fp, loo_idx in registered_files:
        sp = _extract_probe(fe, fp, apply_quality_gate=True, skip_size_for_thumbnails=(loo_idx is not None))
        lp = _extract_probe(fe, fp, apply_quality_gate=False)
        if loo_idx is not None:
            sp["loo_name"] = pname
            sp["loo_idx"] = loo_idx
            lp["loo_name"] = pname
            lp["loo_idx"] = loo_idx
        strict_reg.append((pname, sp))
        legacy_reg.append((pname, lp))

    strict_str: list[tuple[str, dict[str, Any]]] = [(fp.name, _extract_probe(fe, fp, apply_quality_gate=True)) for fp in stranger_files]
    legacy_str: list[tuple[str, dict[str, Any]]] = [(fp.name, _extract_probe(fe, fp, apply_quality_gate=False)) for fp in stranger_files]

    print(f"\nLoaded {len(registry.persons)} registered person(s) | Test probes: {len(strict_reg)} registered, {len(strict_str)} strangers")

    # Legacy vs Strict headline comparison
    before = evaluate_dataset(registry, legacy_reg, legacy_str, threshold=0.38, margin=0.0, mode="single_best", single_person_bonus=False)
    after = evaluate_dataset(registry, strict_reg, strict_str, threshold=DEFAULT_MATCH_THRESHOLD, margin=DEFAULT_MATCH_MARGIN, mode="top3", single_person_bonus=True)
    print("\n--- BEFORE vs AFTER ---")
    print(f"BEFORE (legacy thresh=0.38, single-best, margin=0.00, no quality gate): Correct={before['correct']}/{before['total_registered']} | FalseReject={before['false_rejects']} | FalseAccept={before['false_accepts']}/{before['total_strangers']}")
    print(f"AFTER  (strict thresh={DEFAULT_MATCH_THRESHOLD:.2f}, top-3 avg, margin={DEFAULT_MATCH_MARGIN:.2f}, quality gate): Correct={after['correct']}/{after['total_registered']} | FalseReject={after['false_rejects']} | FalseAccept={after['false_accepts']}/{after['total_strangers']}")

    thresholds = [round(0.30 + 0.05 * i, 2) for i in range(11)]
    margins = [0.00, 0.03, 0.05, 0.08, 0.10]

    print(f"\n--- Per-Threshold Results (Top-3 Avg, Margin={DEFAULT_MATCH_MARGIN:.2f}) ---")
    print(f"{'Threshold':>9} | {'Correct':>9} | {'FalseReject':>11} | {'FalseAccept':>11}")
    print("-" * 50)
    for th in thresholds:
        row = evaluate_dataset(registry, strict_reg, strict_str, threshold=th, margin=DEFAULT_MATCH_MARGIN)
        print(f"{th:9.2f} | {row['correct']:4d}/{row['total_registered']:<4d} | {row['false_rejects']:11d} | {row['false_accepts']:11d}")

    best_rec: dict[str, Any] | None = None
    for th in thresholds:
        for mg in margins:
            res = evaluate_dataset(registry, strict_reg, strict_str, threshold=th, margin=mg)
            key = (
                res["false_accepts"],
                res["false_rejects"],
                abs(th - DEFAULT_MATCH_THRESHOLD) + abs(mg - DEFAULT_MATCH_MARGIN),
            )
            if best_rec is None or key < best_rec["_key"]:
                best_rec = {**res, "_key": key}

    if best_rec:
        print(
            f"\nRecommended settings: MATCH_THRESHOLD={best_rec['threshold']:.2f}, "
            f"MATCH_MARGIN={best_rec['margin']:.2f} "
            f"(Correct={best_rec['correct']}/{best_rec['total_registered']}, "
            f"FalseReject={best_rec['false_rejects']}, FalseAccept={best_rec['false_accepts']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
