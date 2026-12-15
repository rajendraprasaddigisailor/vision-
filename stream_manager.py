from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import os
import re
import socket
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Generator
from urllib.parse import unquote, urlparse, urlunparse

import cv2
import numpy as np
from dotenv import load_dotenv

from detector import (
    DEFAULT_MATCH_MARGIN,
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_UNVERIFIED_TO_UNAUTH_SECONDS,
    DEFAULT_VOTE_REQUIRED,
    DEFAULT_VOTE_WINDOW,
    FaceEngine,
    FaceRegistry,
    PersonDetector,
    PersonTrack,
    PersonTracker,
    _hungarian_match,
    _iou,
    box_center_in_zone,
    parse_zone_polygon,
    resolve_zone_pixels,
    sanitize_name,
)
from telegram_notifier import TelegramNotifier


logger = logging.getLogger("sentinelops.pipeline")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


DEFAULT_RTSP_URL = ""


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 10,
    gap_len: int = 6,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for (ax, ay), (bx, by) in [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]:
        dist = math.hypot(bx - ax, by - ay)
        if dist < 1:
            continue
        dx = (bx - ax) / dist
        dy = (by - ay) / dist
        pos = 0.0
        step = float(dash_len + gap_len)
        while pos < dist:
            end = min(dist, pos + dash_len)
            sx = int(round(ax + dx * pos))
            sy = int(round(ay + dy * pos))
            ex = int(round(ax + dx * end))
            ey = int(round(ay + dy * end))
            cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
            pos += step


def normalize_register_zone(raw: Any) -> dict[str, float] | None:
    """Validate and normalize a rectangular registration zone {x1, y1, x2, y2} in [0, 1]."""
    if raw is None or raw == "" or raw == {} or raw == []:
        return None
    if isinstance(raw, dict):
        if raw.get("reset") is True:
            return None
        if "register_zone" in raw and len(raw) == 1:
            return normalize_register_zone(raw.get("register_zone"))
        if "zone" in raw and len(raw) == 1:
            return normalize_register_zone(raw.get("zone"))
        if not all(k in raw for k in ("x1", "y1", "x2", "y2")):
            raise ValueError("register_zone must include x1, y1, x2, and y2.")
        vals = [raw["x1"], raw["y1"], raw["x2"], raw["y2"]]
    elif isinstance(raw, (list, tuple)) and len(raw) == 4:
        vals = list(raw)
    else:
        raise ValueError("Invalid register_zone format.")

    try:
        nums = [float(v) for v in vals]
    except (TypeError, ValueError) as exc:
        raise ValueError("register_zone coordinates must be numbers.") from exc

    if not all(math.isfinite(v) for v in nums):
        raise ValueError("register_zone coordinates must be finite numbers.")

    x1 = max(0.0, min(1.0, nums[0]))
    y1 = max(0.0, min(1.0, nums[1]))
    x2 = max(0.0, min(1.0, nums[2]))
    y2 = max(0.0, min(1.0, nums[3]))
    nx1, nx2 = min(x1, x2), max(x1, x2)
    ny1, ny2 = min(y1, y2), max(y1, y2)

    if (nx2 - nx1) < 0.04 or (ny2 - ny1) < 0.04:
        raise ValueError("Registration zone is too small (minimum 4% width and height).")

    return {
        "x1": round(nx1, 4),
        "y1": round(ny1, 4),
        "x2": round(nx2, 4),
        "y2": round(ny2, 4),
    }


def _resolve_zone_rect(frame_w: int, frame_h: int, zone: dict[str, float]) -> tuple[int, int, int, int]:
    zx1 = max(0, min(frame_w - 2, int(round(zone["x1"] * frame_w))))
    zy1 = max(0, min(frame_h - 2, int(round(zone["y1"] * frame_h))))
    zx2 = max(zx1 + 2, min(frame_w, int(round(zone["x2"] * frame_w))))
    zy2 = max(zy1 + 2, min(frame_h, int(round(zone["y2"] * frame_h))))
    return zx1, zy1, zx2, zy2


def _draw_corner_box(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    corner = max(12, min(28, int(min(x2 - x1, y2 - y1) * 0.2)))
    ct = thickness + 2
    # Top-left
    cv2.line(img, (x1, y1), (x1 + corner, y1), color, ct)
    cv2.line(img, (x1, y1), (x1, y1 + corner), color, ct)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - corner, y1), color, ct)
    cv2.line(img, (x2, y1), (x2, y1 + corner), color, ct)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + corner, y2), color, ct)
    cv2.line(img, (x1, y2), (x1, y2 - corner), color, ct)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - corner, y2), color, ct)
    cv2.line(img, (x2, y2), (x2, y2 - corner), color, ct)


def _draw_label_pill(
    img: np.ndarray,
    x1: int,
    y1: int,
    text: str,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x = 10
    pad_y = 6
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2 + baseline // 2
    ih, iw = img.shape[:2]

    rx1 = max(0, min(iw - box_w, x1))
    ry2 = max(box_h, y1)
    ry1 = max(0, ry2 - box_h)
    rx2 = min(iw, rx1 + box_w)

    cv2.rectangle(img, (rx1, ry1), (rx2, ry2), bg_color, -1)
    cv2.putText(
        img,
        text,
        (rx1 + pad_x, ry2 - pad_y - baseline // 2),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _crop_person_bgr(
    frame_bgr: np.ndarray,
    box: list[int] | tuple[int, ...] | None = None,
    pad_ratio: float = 0.10,
    min_short_side: int = 300,
    max_long_side: int = 1280,
) -> np.ndarray:
    """Crop full person box with padding and ensure a clear >= min_short_side output."""
    fh, fw = frame_bgr.shape[:2]
    if box is None:
        crop = frame_bgr.copy()
    else:
        x1 = max(0, min(fw - 1, int(round(box[0]))))
        y1 = max(0, min(fh - 1, int(round(box[1]))))
        x2 = max(x1 + 1, min(fw, int(round(box[2]))))
        y2 = max(y1 + 1, min(fh, int(round(box[3]))))
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        px = max(4, int(round(bw * pad_ratio)))
        py = max(4, int(round(bh * pad_ratio)))
        cx1 = max(0, x1 - px)
        cy1 = max(0, y1 - py)
        cx2 = min(fw, x2 + px)
        cy2 = min(fh, y2 + py)

        # If the padded box is still small, expand context padding before upscaling.
        if min(cx2 - cx1, cy2 - cy1) < min_short_side:
            big_pad = max(pad_ratio, 0.25)
            px = max(px, int(round(bw * big_pad)))
            py = max(py, int(round(bh * big_pad)))
            cx1 = max(0, x1 - px)
            cy1 = max(0, y1 - py)
            cx2 = min(fw, x2 + px)
            cy2 = min(fh, y2 + py)

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = frame_bgr.copy()

    ch, cw = crop.shape[:2]
    short_side = min(ch, cw)
    if short_side < min_short_side and short_side > 0:
        scale = float(min_short_side) / float(short_side)
        nw = max(min_short_side, int(round(cw * scale)))
        nh = max(min_short_side, int(round(ch * scale)))
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
        ch, cw = crop.shape[:2]

    long_side = max(ch, cw)
    if max_long_side > 0 and long_side > max_long_side:
        scale = float(max_long_side) / float(long_side)
        nw = max(16, int(round(cw * scale)))
        nh = max(16, int(round(ch * scale)))
        if min(nw, nh) >= min_short_side:
            crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    return crop


def _encode_person_crop_jpg(
    frame_bgr: np.ndarray,
    box: list[int] | tuple[int, ...] | None,
    pad_ratio: float = 0.10,
    min_short_side: int = 300,
) -> bytes:
    crop = _crop_person_bgr(frame_bgr, box, pad_ratio=pad_ratio, min_short_side=min_short_side)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes() if ok else b""


def _encode_thumbnail_b64(frame_bgr: np.ndarray, box: list[int] | None = None, size: int = 180) -> str:
    crop = _crop_person_bgr(frame_bgr, box, pad_ratio=0.10, min_short_side=0, max_long_side=size)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def mask_rtsp_url(source: str) -> str:
    src = (source or "").strip()
    if not src:
        return "(not configured)"
    if src.isdigit():
        return f"Webcam ({src})"
    return re.sub(
        r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:/?#\s]+:)([^@\s]+)(@)",
        r"\1****\3",
        src,
    )


def _rtsp_probe_reason(source: str, masked: str, stage: str, elapsed_s: float) -> str:
    """Best-effort short RTSP/HTTP probe on failure to distinguish timeout, auth, refused, or open error."""
    parsed = urlparse(source)
    host = parsed.hostname
    if not host:
        return f"Unable to open stream (invalid URL): {masked}"
    scheme = (parsed.scheme or "").lower()
    default_port = 554 if scheme.startswith("rtsp") else (443 if scheme == "https" else 80)
    port = parsed.port or default_port

    sock: socket.socket | None = None
    try:
        sock = socket.create_connection((host, port), timeout=1.6)
        sock.settimeout(1.6)
        if scheme.startswith("rtsp"):
            clean_netloc = f"{host}:{port}" if parsed.port else host
            path_part = parsed.path or "/"
            req_uri = urlunparse((parsed.scheme, clean_netloc, path_part, parsed.params, parsed.query, ""))

            def _send_describe(auth_header: str | None = None, cseq: int = 1) -> tuple[str, str]:
                lines = [
                    f"DESCRIBE {req_uri} RTSP/1.0",
                    f"CSeq: {cseq}",
                    "Accept: application/sdp",
                    "User-Agent: SentinelOps/1.0",
                ]
                if auth_header:
                    lines.append(f"Authorization: {auth_header}")
                lines.append("")
                lines.append("")
                sock.sendall("\r\n".join(lines).encode("ascii", errors="ignore"))
                raw = sock.recv(2048).decode("latin1", errors="ignore")
                first = raw.splitlines()[0].strip() if raw.splitlines() else ""
                return first, raw

            first_line, raw_resp = _send_describe(None, cseq=1)
            if " 401 " in first_line or first_line.endswith(" 401"):
                user = unquote(parsed.username or "")
                pwd = unquote(parsed.password or "")
                if not user and not pwd:
                    return f"Authentication failed (credentials missing) for {masked}"
                www_match = re.search(r"WWW-Authenticate:\s*(.+)", raw_resp, flags=re.IGNORECASE)
                www_val = www_match.group(1).strip() if www_match else ""
                auth_hdr = ""
                if "digest" in www_val.lower():
                    realm_m = re.search(r'realm="([^"]*)"', www_val, flags=re.IGNORECASE)
                    nonce_m = re.search(r'nonce="([^"]*)"', www_val, flags=re.IGNORECASE)
                    realm = realm_m.group(1) if realm_m else ""
                    nonce = nonce_m.group(1) if nonce_m else ""
                    ha1 = hashlib.md5(f"{user}:{realm}:{pwd}".encode("utf-8")).hexdigest()
                    ha2 = hashlib.md5(f"DESCRIBE:{req_uri}".encode("utf-8")).hexdigest()
                    resp_hash = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode("utf-8")).hexdigest()
                    auth_hdr = (
                        f'Digest username="{user}", realm="{realm}", nonce="{nonce}", '
                        f'uri="{req_uri}", response="{resp_hash}"'
                    )
                else:
                    tok = base64.b64encode(f"{user}:{pwd}".encode("utf-8")).decode("ascii")
                    auth_hdr = f"Basic {tok}"
                first2, _ = _send_describe(auth_hdr, cseq=2)
                if " 401 " in first2 or " 403 " in first2:
                    return f"Authentication failed (401/403) for {masked}"
                if " 404 " in first2:
                    return f"Unable to open stream (404 path not found) at {masked}"
            elif " 403 " in first_line:
                return f"Authentication failed (403 Forbidden) for {masked}"
            elif " 404 " in first_line:
                return f"Unable to open stream (404 path not found) at {masked}"
            elif " 5" in first_line:
                return f"Camera server error ({first_line}) at {masked}"

        if stage == "read" or elapsed_s >= 4.0:
            return f"Timeout receiving stream data from {masked}"
        return f"Unable to open stream at {masked}"
    except socket.gaierror:
        return f"Unable to resolve camera host ({host}) for {masked}"
    except (TimeoutError, socket.timeout):
        return f"Timeout connecting to camera at {masked}"
    except ConnectionRefusedError:
        return f"Unable to open stream (connection refused) at {masked}"
    except OSError as exc:
        err_detail = exc.strerror or type(exc).__name__
        return f"Unable to open stream ({err_detail}) at {masked}"
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


def diagnose_stream_failure(source: str, stage: str = "open", elapsed_s: float = 0.0) -> str:
    clean = (source or "").strip()
    masked = mask_rtsp_url(clean)
    if not clean:
        return "Camera source not configured (PERSON_CAM_SOURCE missing or empty in .env)."
    if clean.isdigit():
        return f"Unable to open local webcam {masked} (disconnected or busy)."
    if clean.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return _rtsp_probe_reason(clean, masked, stage=stage, elapsed_s=elapsed_s)
    if not os.path.exists(clean):
        return f"Unable to open stream file (not found): {masked}"
    return f"Unable to open video source ({stage}): {masked}"


def _mask_camera_label(source: str) -> str:
    src = (source or "").strip()
    if not src:
        return "Camera"
    if src.isdigit():
        return f"Webcam {src}"
    m = re.match(r"^[a-z]+://(?:[^/@]+@)?([^:/?#]+)", src, flags=re.IGNORECASE)
    if m:
        return f"Camera {m.group(1)}"
    return Path(src).name or "Camera"


class CameraPipeline:
    """Manages RTSP/camera capture, background AI inference, live annotations, and alerts."""

    def __init__(
        self,
        person_detector: PersonDetector,
        face_engine: FaceEngine,
        registry: FaceRegistry,
        data_dir: str | Path,
        source: str = DEFAULT_RTSP_URL,
        telegram_notifier: TelegramNotifier | None = None,
    ) -> None:
        self.person_detector = person_detector
        self.face_engine = face_engine
        self.registry = registry
        self.data_dir = Path(data_dir)
        self.alerts_dir = self.data_dir / "alerts"
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        self.settings_file = self.data_dir / "settings.json"
        self._settings_lock = threading.RLock()
        self.telegram_notifier = telegram_notifier

        load_dotenv(dotenv_path=self.data_dir.parent / ".env", override=False)
        env_source = os.environ.get("PERSON_CAM_SOURCE", "").strip()
        self.source = (source or "").strip() or env_source
        self.person_conf_threshold = 0.55
        self.face_match_threshold = DEFAULT_MATCH_THRESHOLD
        self.face_match_margin = DEFAULT_MATCH_MARGIN
        self.display_max_width = 1280
        self.infer_frame_skip = 1
        self.zone_points: list[list[float]] = []
        self.zone_raw: str = ""
        self.register_zone: dict[str, float] | None = None
        self._telegram_enabled = True
        self.debug_recognition = False
        self.debug_overlay = False
        self.debug_identity_log = False
        self._last_face_eval_ts = 0.0
        self._last_face_owners: list[tuple[tuple[float, float], int]] = []
        self._last_face_visible: dict[int, bool] = {}
        try:
            self.alert_repeat_seconds = max(
                5.0,
                min(3600.0, float(os.environ.get("ALERT_REPEAT_SECONDS", "60") or 60)),
            )
        except (TypeError, ValueError):
            self.alert_repeat_seconds = 60.0
        try:
            self.unverified_to_unauth_seconds = max(
                3.0,
                min(120.0, float(os.environ.get("UNVERIFIED_TO_UNAUTH_SECONDS", str(DEFAULT_UNVERIFIED_TO_UNAUTH_SECONDS)) or DEFAULT_UNVERIFIED_TO_UNAUTH_SECONDS)),
            )
        except (TypeError, ValueError):
            self.unverified_to_unauth_seconds = DEFAULT_UNVERIFIED_TO_UNAUTH_SECONDS

        self._load_settings()

        self._tracker = PersonTracker(
            auth_grace_seconds=60.0,
            max_track_age=10.0,
            relink_max_seconds=60.0,
            vote_required=DEFAULT_VOTE_REQUIRED,
            vote_window=DEFAULT_VOTE_WINDOW,
            unverified_to_unauth_seconds=self.unverified_to_unauth_seconds,
        )
        self._last_debug_log_ts = 0.0
        self._last_debug_state: dict[int, tuple[str, str | None]] = {}
        self._running = False
        self._generation = 0

        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_id = 0
        self._latest_frame_ts = 0.0
        self._latest_frame_dt = datetime.now()
        self._frame_size = (0, 0)

        self._state_lock = threading.Lock()
        self._tracks: list[PersonTrack] = []
        self._tracks_version = 0
        self._stream_status = "disconnected"
        self._stream_error = ""
        self._stream_fps = 0.0
        self._failed_attempts = 0
        self._next_retry_seconds = 0.0
        self._ai_fps = 0.0
        self._ai_latency_ms = 0.0

        self._lifecycle_lock = threading.Lock()
        self._reconnect_event = threading.Event()
        self._active_cap_lock = threading.Lock()
        self._active_cap: cv2.VideoCapture | None = None

        if not self.source:
            env_path = self.data_dir.parent / ".env"
            msg = (
                f"PERSON_CAM_SOURCE is missing or empty. Set PERSON_CAM_SOURCE=rtsp://user:pass@ip:554/... "
                f"in {env_path} or enter Stream URL in Settings."
            )
            logger.warning(msg)
            self._stream_error = msg
        else:
            logger.info("Camera source configured: %s", mask_rtsp_url(self.source))

        self._jpeg_cache_lock = threading.Lock()
        self._jpeg_cache_key: tuple[int, int, str, Any] | None = None
        self._jpeg_cache_bytes: bytes | None = None

        self.events_file = self.data_dir / "events.json"
        self._events_lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=80)
        self._unauth_track_alerts: dict[int, dict[str, Any]] = {}
        self._recent_lost_unauth_alerts: list[dict[str, Any]] = []
        self._alert_counter = 0
        self._tg_track_alerts: dict[int, dict[str, Any]] = {}
        self._cleanup_authorized_events_on_startup()

        self._capture_cache_lock = threading.Lock()
        self._capture_cache: dict[str, tuple[np.ndarray, list[dict[str, Any]]]] = {}
        self._capture_order: deque[str] = deque(maxlen=12)

        self._capture_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None
        self._face_zoom_thread: threading.Thread | None = None
        self._bg_face_lock = threading.Lock()
        self._bg_face_results: dict[int, dict[str, Any]] = {}
        self._bg_track_last_ts: dict[int, float] = {}

        self._reg_lock = threading.RLock()
        self._reg_session_seq = 0
        self._reg_cancel_event = threading.Event()
        self._reg_thread: threading.Thread | None = None
        self._reg_det_lock = threading.Lock()
        self._reg_detector: Any = None
        self._reg_recognizer: Any = None
        self._reg_preview_lock = threading.Lock()
        self._reg_preview_zoom = 1.0
        self._reg_preview_auto_follow = False
        self._reg_modal_open = False
        self._reg_show_zone = True
        self._reg_use_full_frame = False
        self._reg_smooth_crop: tuple[float, float, float, float] | None = None
        self._reg_last_valid_target: tuple[float, float, float, float] | None = None
        self._reg_last_valid_ts = 0.0
        self._reg_last_analysis_fid = -1
        self._reg_last_analysis: dict[str, Any] = {
            "face_size_px": 0,
            "message": "Set registration zone first",
            "face_box": None,
            "person_box": None,
            "multiple_similar": False,
            "multiple_in_zone": False,
            "zone_px": None,
        }
        self._reg_state: dict[str, Any] = {
            "active": False,
            "status": "idle",
            "name": "",
            "safe_name": "",
            "count": 0,
            "target": 30,
            "message": "",
            "thumbnails": [],
            "face_size_px": 0,
        }

    def start(self) -> None:
        with self._lifecycle_lock:
            if not self.source:
                logger.warning(
                    "PERSON_CAM_SOURCE is missing or empty. Set PERSON_CAM_SOURCE in %s or configure in Settings.",
                    self.data_dir.parent / ".env",
                )
            if self._running:
                return
            self._running = True
            self._reconnect_event.clear()
            if self._capture_thread is None or not self._capture_thread.is_alive():
                self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True, name="RTSPCapture")
                self._capture_thread.start()
            if self._inference_thread is None or not self._inference_thread.is_alive():
                self._inference_thread = threading.Thread(target=self._inference_loop, daemon=True, name="AIPipeline")
                self._inference_thread.start()
            if self._face_zoom_thread is None or not self._face_zoom_thread.is_alive():
                self._face_zoom_thread = threading.Thread(target=self._face_zoom_loop, daemon=True, name="FaceZoomWorker")
                self._face_zoom_thread.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._running = False
            self._reg_cancel_event.set()
            with self._state_lock:
                self._generation += 1
            self._reconnect_event.set()

    def set_source(self, new_source: str) -> str:
        clean = new_source.strip()
        if not clean:
            raise ValueError("Stream source cannot be empty.")
        masked = mask_rtsp_url(clean)
        with self._state_lock:
            self.source = clean
            self._stream_status = "connecting"
            self._stream_error = ""
            self._failed_attempts = 0
            self._next_retry_seconds = 0.0
            self._tracks = []
            self._generation += 1
        with self._frame_lock:
            self._latest_frame = None
            self._latest_frame_id += 1
        with self._bg_face_lock:
            self._bg_face_results.clear()
            self._bg_track_last_ts.clear()
        self._tracker.reset()
        self._reconnect_event.set()
        logger.info("Stream source updated to %s (attempting connection)", masked)
        return masked

    def reconnect(self) -> dict[str, Any]:
        with self._state_lock:
            self._generation += 1
            self._failed_attempts = 0
            self._next_retry_seconds = 0.0
            if not self.source:
                msg = (
                    f"PERSON_CAM_SOURCE is missing or empty. Set PERSON_CAM_SOURCE in "
                    f"{self.data_dir.parent / '.env'} or configure Stream URL in Settings."
                )
                self._stream_status = "disconnected"
                self._stream_error = msg
            else:
                self._stream_status = "connecting"
                self._stream_error = f"Reconnecting to {mask_rtsp_url(self.source)}..."
            res = {
                "stream_status": self._stream_status,
                "stream_error": self._stream_error,
                "masked_source": mask_rtsp_url(self.source),
            }
        self._reconnect_event.set()
        logger.info("Manual reconnect requested for %s", res["masked_source"])
        return res

    def _load_settings(self) -> None:
        with self._settings_lock:
            env_zone = os.environ.get("ZONE_POLYGON", "").strip()
            if env_zone:
                try:
                    self.zone_points = parse_zone_polygon(env_zone)
                    self.zone_raw = env_zone
                except ValueError:
                    pass
            if not self.settings_file.exists():
                return
            try:
                data = json.loads(self.settings_file.read_text(encoding="utf-8"))
                if "person_conf_threshold" in data:
                    self.person_conf_threshold = max(0.2, min(0.95, float(data["person_conf_threshold"])))
                if "face_match_threshold" in data:
                    self.face_match_threshold = max(0.30, min(0.80, float(data["face_match_threshold"])))
                if "face_match_margin" in data:
                    self.face_match_margin = max(0.0, min(0.30, float(data["face_match_margin"])))
                if "zone_polygon" in data:
                    raw_zone = str(data.get("zone_polygon") or "").strip()
                    self.zone_points = parse_zone_polygon(raw_zone)
                    self.zone_raw = raw_zone
                if "telegram_enabled" in data and data["telegram_enabled"] is not None:
                    self._telegram_enabled = bool(data["telegram_enabled"])
                if "debug_recognition" in data and data["debug_recognition"] is not None:
                    self.debug_recognition = bool(data["debug_recognition"])
                if "debug_overlay" in data and data["debug_overlay"] is not None:
                    self.debug_overlay = bool(data["debug_overlay"])
                if "debug_identity_log" in data and data["debug_identity_log"] is not None:
                    self.debug_identity_log = bool(data["debug_identity_log"])
                if "alert_repeat_seconds" in data and data["alert_repeat_seconds"] is not None:
                    self.alert_repeat_seconds = max(5.0, min(3600.0, float(data["alert_repeat_seconds"])))
                if "unverified_to_unauth_seconds" in data and data["unverified_to_unauth_seconds"] is not None:
                    self.unverified_to_unauth_seconds = max(3.0, min(120.0, float(data["unverified_to_unauth_seconds"])))
                if "register_zone" in data:
                    try:
                        self.register_zone = normalize_register_zone(data.get("register_zone"))
                    except ValueError:
                        self.register_zone = None
                if self.telegram_notifier is not None:
                    self.telegram_notifier.configure(
                        enabled=self._telegram_enabled,
                        repeat_seconds=data.get("telegram_repeat_seconds"),
                        notify_left=data.get("telegram_notify_left"),
                    )
            except Exception:
                pass

    def _save_settings(self) -> None:
        with self._settings_lock:
            payload: dict[str, Any] = {
                "person_conf_threshold": self.person_conf_threshold,
                "face_match_threshold": self.face_match_threshold,
                "face_match_margin": self.face_match_margin,
                "zone_polygon": self.zone_raw,
                "telegram_enabled": self._telegram_enabled,
                "debug_recognition": self.debug_recognition,
                "debug_overlay": self.debug_overlay,
                "debug_identity_log": self.debug_identity_log,
                "alert_repeat_seconds": int(round(self.alert_repeat_seconds)),
                "unverified_to_unauth_seconds": int(round(self.unverified_to_unauth_seconds)),
                "register_zone": self.register_zone,
            }
            if self.telegram_notifier is not None:
                tg = self.telegram_notifier.get_status()
                payload["telegram_enabled"] = bool(tg["enabled"])
                payload["telegram_repeat_seconds"] = tg["repeat_seconds"]
                payload["telegram_notify_left"] = tg["notify_left"]
            try:
                self.settings_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except OSError:
                pass

    def get_telegram_enabled(self) -> bool:
        with self._settings_lock:
            if self.telegram_notifier is not None:
                return bool(self.telegram_notifier.enabled)
            return self._telegram_enabled

    def set_thresholds(
        self,
        person_conf: float | None = None,
        face_match: float | None = None,
        debug_recognition: bool | None = None,
        debug_overlay: bool | None = None,
        debug_identity_log: bool | None = None,
        alert_repeat_seconds: float | None = None,
        unverified_to_unauth_seconds: float | None = None,
    ) -> None:
        with self._settings_lock:
            if person_conf is not None:
                self.person_conf_threshold = max(0.2, min(0.95, float(person_conf)))
            if face_match is not None:
                self.face_match_threshold = max(0.30, min(0.80, float(face_match)))
            if debug_recognition is not None:
                self.debug_recognition = bool(debug_recognition)
            if debug_overlay is not None:
                self.debug_overlay = bool(debug_overlay)
            if debug_identity_log is not None:
                self.debug_identity_log = bool(debug_identity_log)
            if alert_repeat_seconds is not None:
                self.alert_repeat_seconds = max(5.0, min(3600.0, float(alert_repeat_seconds)))
            if unverified_to_unauth_seconds is not None:
                self.unverified_to_unauth_seconds = max(3.0, min(120.0, float(unverified_to_unauth_seconds)))
                if hasattr(self, "_tracker") and self._tracker is not None:
                    self._tracker.unverified_to_unauth_seconds = float(self.unverified_to_unauth_seconds)
            self._save_settings()
        with self._jpeg_cache_lock:
            self._jpeg_cache_key = None

    def set_zone_polygon(self, raw_zone: str | list[Any] | None) -> str:
        pts = parse_zone_polygon(raw_zone)
        with self._settings_lock:
            self.zone_points = pts
            self.zone_raw = json.dumps(pts) if pts else ""
            self._save_settings()
            return self.zone_raw

    def get_register_zone(self) -> dict[str, float] | None:
        with self._settings_lock:
            return dict(self.register_zone) if self.register_zone is not None else None

    def set_register_zone(self, raw_zone: Any) -> dict[str, float] | None:
        normalized = normalize_register_zone(raw_zone)
        with self._settings_lock:
            self.register_zone = normalized
            self._save_settings()
        with self._reg_preview_lock:
            self._reg_smooth_crop = None
            self._reg_last_valid_target = None
            self._reg_last_analysis_fid = -1
            self._reg_last_analysis = {
                "face_size_px": 0,
                "message": "Stand in front of the camera" if normalized is not None else "Set registration zone first",
                "face_box": None,
                "person_box": None,
                "multiple_similar": False,
                "multiple_in_zone": False,
                "zone_px": None,
            }
        with self._jpeg_cache_lock:
            self._jpeg_cache_key = None
        return dict(normalized) if normalized is not None else None

    def set_telegram_settings(
        self,
        enabled: bool | None = None,
        repeat_seconds: int | None = None,
        notify_left: bool | None = None,
    ) -> dict[str, Any]:
        with self._settings_lock:
            if enabled is not None:
                self._telegram_enabled = bool(enabled)
            if self.telegram_notifier is None:
                self._save_settings()
                return {"enabled": self._telegram_enabled}
            self.telegram_notifier.configure(
                enabled=enabled,
                repeat_seconds=repeat_seconds,
                notify_left=notify_left,
            )
            self._save_settings()
            return self.telegram_notifier.get_status()

    def _release_active_cap(self) -> None:
        with self._active_cap_lock:
            if self._active_cap is not None:
                try:
                    self._active_cap.release()
                except Exception:
                    pass
                self._active_cap = None

    @staticmethod
    def _backoff_seconds(failed_attempts: int) -> float:
        # 2s, 4s, 8s, 16s, capped at 30s
        if failed_attempts <= 0:
            return 2.0
        return min(30.0, float(2 ** min(5, failed_attempts)))

    def _preflight_source(self, src: str) -> str | None:
        """Fast 2s TCP reachability check so offline cameras fail fast instead of blocking C++ FFmpeg for 30s."""
        clean = (src or "").strip()
        if not clean.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            return None
        parsed = urlparse(clean)
        host = parsed.hostname
        if not host:
            return f"Unable to open stream (invalid URL): {mask_rtsp_url(clean)}"
        scheme = (parsed.scheme or "").lower()
        default_port = 554 if scheme.startswith("rtsp") else (443 if scheme == "https" else 80)
        port = parsed.port or default_port
        masked = mask_rtsp_url(clean)
        try:
            with socket.create_connection((host, port), timeout=2.0):
                return None
        except socket.gaierror:
            return f"Unable to resolve camera host ({host}) for {masked}"
        except (TimeoutError, socket.timeout):
            return f"Timeout connecting to camera at {masked}"
        except ConnectionRefusedError:
            return f"Unable to open stream (connection refused) at {masked}"
        except OSError as exc:
            err_detail = exc.strerror or type(exc).__name__
            return f"Unable to open stream ({err_detail}) at {masked}"

    def _open_capture(self, src: str) -> cv2.VideoCapture:
        if src.isdigit():
            return cv2.VideoCapture(int(src))
        if src.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|stimeout;5000000|rw_timeout;5000000|timeout;5000000|fflags;nobuffer|flags;low_delay"
            )
            params: list[int] = []
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000])
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        return cv2.VideoCapture(src)

    def _capture_loop(self) -> None:
        while self._running:
            self._reconnect_event.clear()
            with self._state_lock:
                gen = self._generation
                src = self.source

            if not src:
                self._release_active_cap()
                msg = (
                    f"PERSON_CAM_SOURCE is missing or empty. Set PERSON_CAM_SOURCE in "
                    f"{self.data_dir.parent / '.env'} or Settings."
                )
                with self._state_lock:
                    self._stream_status = "disconnected"
                    self._stream_error = msg
                    self._stream_fps = 0.0
                self._reconnect_event.wait(timeout=5.0)
                continue

            is_file = (
                not src.isdigit()
                and not src.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
                and os.path.isfile(src)
            )
            masked_src = mask_rtsp_url(src)

            with self._state_lock:
                self._stream_status = "connecting"
                if not self._stream_error:
                    self._stream_error = f"Connecting to {masked_src}..."

            self._release_active_cap()
            preflight_err = self._preflight_source(src)
            with self._state_lock:
                gen_changed = (not self._running) or (gen != self._generation)
            if gen_changed:
                continue
            if preflight_err is not None:
                with self._state_lock:
                    self._failed_attempts += 1
                    attempts = self._failed_attempts
                    delay = self._backoff_seconds(attempts)
                    self._next_retry_seconds = delay
                    self._stream_status = "reconnecting"
                    self._stream_error = f"{preflight_err} (attempt {attempts}, retry in {int(delay)}s)"
                    self._stream_fps = 0.0
                logger.warning(
                    "Camera stream failed [attempt=%d, retry_in=%.0fs]: %s",
                    attempts,
                    delay,
                    preflight_err,
                )
                self._reconnect_event.wait(timeout=delay)
                continue

            attempt_t0 = time.monotonic()
            cap = self._open_capture(src)

            # Abort immediately if stop/reconnect/set_source invalidated this generation while opening
            with self._state_lock:
                gen_changed = (not self._running) or (gen != self._generation)
            if gen_changed:
                try:
                    cap.release()
                except Exception:
                    pass
                continue

            with self._active_cap_lock:
                self._active_cap = cap

            if not cap.isOpened():
                self._release_active_cap()
                elapsed_s = time.monotonic() - attempt_t0
                reason = diagnose_stream_failure(src, stage="open", elapsed_s=elapsed_s)
                with self._state_lock:
                    self._failed_attempts += 1
                    attempts = self._failed_attempts
                    delay = self._backoff_seconds(attempts)
                    self._next_retry_seconds = delay
                    self._stream_status = "reconnecting"
                    self._stream_error = f"{reason} (attempt {attempts}, retry in {int(delay)}s)"
                    self._stream_fps = 0.0
                logger.warning(
                    "Camera stream failed [attempt=%d, retry_in=%.0fs]: %s",
                    attempts,
                    delay,
                    reason,
                )
                self._reconnect_event.wait(timeout=delay)
                continue

            got_first_frame = False
            fps_counter = 0
            fps_window_start = time.monotonic()
            retry_delay = 0.0

            try:
                while self._running:
                    with self._state_lock:
                        if gen != self._generation:
                            break
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if is_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            time.sleep(0.03)
                            continue
                        with self._state_lock:
                            if not self._running or gen != self._generation:
                                break
                        reason = diagnose_stream_failure(src, stage="read", elapsed_s=time.monotonic() - attempt_t0)
                        with self._state_lock:
                            self._failed_attempts += 1
                            attempts = self._failed_attempts
                            retry_delay = self._backoff_seconds(attempts)
                            self._next_retry_seconds = retry_delay
                            self._stream_status = "reconnecting"
                            self._stream_error = f"{reason} (attempt {attempts}, retry in {int(retry_delay)}s)"
                            self._stream_fps = 0.0
                        logger.warning(
                            "Camera stream interrupted [attempt=%d, retry_in=%.0fs]: %s",
                            attempts,
                            retry_delay,
                            reason,
                        )
                        break

                    if not got_first_frame:
                        got_first_frame = True
                        with self._state_lock:
                            self._failed_attempts = 0
                            self._next_retry_seconds = 0.0
                            self._stream_status = "connected"
                            self._stream_error = ""
                        logger.info("Camera stream connected: %s", masked_src)

                    now = time.monotonic()
                    now_dt = datetime.now()
                    fh, fw = frame.shape[:2]
                    with self._frame_lock:
                        self._latest_frame = frame
                        self._latest_frame_id += 1
                        self._latest_frame_ts = now
                        self._latest_frame_dt = now_dt
                        self._frame_size = (fw, fh)

                    fps_counter += 1
                    elapsed = now - fps_window_start
                    if elapsed >= 1.0:
                        with self._state_lock:
                            self._stream_fps = round(fps_counter / elapsed, 1)
                        fps_counter = 0
                        fps_window_start = now

                    if is_file:
                        time.sleep(0.033)
            finally:
                self._release_active_cap()

            with self._state_lock:
                should_backoff = self._running and (gen == self._generation)
            if should_backoff and retry_delay > 0.0:
                self._reconnect_event.wait(timeout=retry_delay)

    @staticmethod
    def assign_faces_to_persons(
        person_dets: list[dict[str, Any]],
        faces: list[dict[str, Any]],
    ) -> list[dict[str, Any] | None]:
        """Assign each detected face 1-to-1 globally (Hungarian) inside the full person box."""
        assigned: list[dict[str, Any] | None] = [None] * len(person_dets)
        if not person_dets or not faces:
            return assigned

        invalid_cost = 1e6
        cost_mat = np.full((len(person_dets), len(faces)), invalid_cost, dtype=np.float64)
        for p_idx, det in enumerate(person_dets):
            x1, y1, x2, y2 = det["bbox"]
            pw = max(1.0, float(x2 - x1))
            ph = max(1.0, float(y2 - y1))
            is_wide_or_lying = pw >= ph * 0.85
            ref_x = (x1 + x2) * 0.5
            ref_y = (y1 + y2) * 0.5 if is_wide_or_lying else (y1 + ph * 0.22)

            for f_idx, face in enumerate(faces):
                fx1, fy1, fx2, fy2 = face["face_box"]
                fcx = (fx1 + fx2) * 0.5
                fcy = (fy1 + fy2) * 0.5
                # Accept any face center inside the full person box (supports lying, bending, crouching)
                if not (x1 <= fcx <= x2 and y1 <= fcy <= y2):
                    continue
                norm_dist = math.hypot((fcx - ref_x) / pw, (fcy - ref_y) / ph)
                lower_penalty = 0.25 if (not is_wide_or_lying and fcy > (y1 + ph * 0.52)) else 0.0
                cost_mat[p_idx, f_idx] = norm_dist + lower_penalty

        for p_idx, f_idx in _hungarian_match(cost_mat, invalid_cost=1e5, dummy_cost=10.0):
            assigned[p_idx] = faces[f_idx]
        return assigned

    def _run_detection_step(
        self,
        frame: np.ndarray,
        reg_ver: int,
        now: float,
        force_face_eval: bool = False,
    ) -> list[PersonTrack]:
        """Run 960px person detection + 1/sec full-res 1-to-1 face recognition + Hungarian tracker update."""
        fh, fw = frame.shape[:2]
        if fw > 960:
            det_scale = 960.0 / float(fw)
            det_h = max(1, int(round(fh * det_scale)))
            det_frame = cv2.resize(frame, (960, det_h), interpolation=cv2.INTER_LINEAR)
            person_dets = self.person_detector.detect(det_frame, conf_threshold=self.person_conf_threshold)
            inv_x = float(fw) / 960.0
            inv_y = float(fh) / float(det_h)
            for det in person_dets:
                bx1, by1, bx2, by2 = det["bbox"]
                det["bbox"] = [
                    max(0, min(fw - 1, int(round(bx1 * inv_x)))),
                    max(0, min(fh - 1, int(round(by1 * inv_y)))),
                    max(0, min(fw, int(round(bx2 * inv_x)))),
                    max(0, min(fh, int(round(by2 * inv_y)))),
                ]
        else:
            person_dets = self.person_detector.detect(frame, conf_threshold=self.person_conf_threshold)

        if self.zone_points:
            person_dets = [
                det for det in person_dets if box_center_in_zone(det["bbox"], self.zone_points, fw, fh)
            ]

        with self._state_lock:
            prev_tracks = list(self._tracks)
        face_due = force_face_eval or (self._last_face_eval_ts <= 0.0) or (now - self._last_face_eval_ts) >= 1.0
        if not face_due and person_dets:
            for det in person_dets:
                if not any(_iou(det["bbox"], t.bbox) >= 0.25 for t in prev_tracks):
                    face_due = True
                    break

        if face_due and person_dets:
            all_faces = self.face_engine.detect_all_faces(
                frame,
                person_boxes=[det["bbox"] for det in person_dets],
            )
            face_assignments = self.assign_faces_to_persons(person_dets, all_faces)
            self._last_face_eval_ts = now
        else:
            face_assignments = [None] * len(person_dets)

        enriched: list[dict[str, Any]] = []
        with self._bg_face_lock:
            bg_snap = {tid: res for tid, res in self._bg_face_results.items() if (now - float(res.get("ts", 0.0))) <= 2.5}

        consumed_bg_tids: list[int] = []
        for det, assigned_face in zip(person_dets, face_assignments):
            matched_pid = None
            matched_name = None
            cand_name = ""
            best_sim = 0.0
            second_sim = 0.0
            best_face_box = None
            face_width = 0.0
            face_det_score = 0.0
            blur_var = 0.0
            reject_reason = "no face"
            quality_ok = False
            rot_angle = 0
            aligned_crop = None
            eval_used = bool(face_due)
            req_thresh = self.face_match_threshold

            if face_due and assigned_face is not None:
                best_face_box = assigned_face["face_box"]
                face_width = float(assigned_face.get("face_width", 0.0))
                face_det_score = float(assigned_face.get("det_score", 0.0))
                blur_var = float(assigned_face.get("blur_var", 0.0))
                quality_ok = bool(assigned_face.get("quality_ok", False))
                reject_reason = str(assigned_face.get("reject_reason", ""))
                rot_angle = int(assigned_face.get("rotation_angle", 0))
                aligned_crop = assigned_face.get("aligned_crop")
                if quality_ok and assigned_face.get("embedding") is not None:
                    res = self.registry.match_embedding_detailed(
                        assigned_face["embedding"],
                        threshold=self.face_match_threshold,
                        margin=self.face_match_margin,
                    )
                    matched_pid = res["person_id"]
                    matched_name = res["person_name"]
                    cand_name = str(res.get("candidate_name") or "")
                    best_sim = res["best_score"]
                    second_sim = res["second_score"]
                    req_thresh = res["effective_threshold"]
                    reject_reason = str(res.get("reject_reason") or "")
            elif bg_snap and prev_tracks:
                # Merge cached background zoom/rotation face analysis when foreground missed it
                best_prev_tid = None
                best_overlap = 0.0
                for pt in prev_tracks:
                    if pt.track_id not in bg_snap:
                        continue
                    ov = _iou(det["bbox"], pt.bbox)
                    if ov > best_overlap:
                        best_overlap = ov
                        best_prev_tid = pt.track_id
                if best_prev_tid is not None and best_overlap >= 0.15:
                    bg = bg_snap[best_prev_tid]
                    consumed_bg_tids.append(best_prev_tid)
                    eval_used = True
                    assigned_face = bg
                    best_face_box = bg.get("face_box")
                    face_width = float(bg.get("face_width", 0.0))
                    face_det_score = float(bg.get("face_det_score", 0.0))
                    blur_var = float(bg.get("blur_var", 0.0))
                    quality_ok = bool(bg.get("quality_ok", False))
                    reject_reason = str(bg.get("reject_reason", "no face"))
                    rot_angle = int(bg.get("rotation_angle", 0))
                    aligned_crop = bg.get("aligned_crop")
                    matched_pid = bg.get("matched_person_id")
                    matched_name = bg.get("matched_person_name")
                    cand_name = str(bg.get("candidate_name") or "")
                    best_sim = float(bg.get("face_score", 0.0))
                    second_sim = float(bg.get("second_score", 0.0))
                    req_thresh = float(bg.get("required_threshold", self.face_match_threshold))

            enriched.append(
                {
                    "bbox": det["bbox"],
                    "score": det["score"],
                    "face_eval_performed": eval_used,
                    "matched_person_id": matched_pid,
                    "matched_person_name": matched_name,
                    "candidate_name": cand_name,
                    "face_score": best_sim,
                    "second_score": second_sim,
                    "face_width": face_width,
                    "face_det_score": face_det_score,
                    "blur_var": blur_var,
                    "quality_ok": quality_ok if assigned_face is not None else True,
                    "reject_reason": reject_reason,
                    "required_threshold": req_thresh,
                    "face_box": best_face_box,
                    "rotation_angle": rot_angle,
                    "aligned_crop": aligned_crop,
                }
            )

        if consumed_bg_tids:
            with self._bg_face_lock:
                for ctid in consumed_bg_tids:
                    self._bg_face_results.pop(ctid, None)

        self._tracker.max_track_age = max(10.0, 4.0 * max(0.0, self._ai_latency_ms / 1000.0))
        self._tracker.unverified_to_unauth_seconds = float(self.unverified_to_unauth_seconds)
        return self._tracker.update(
            enriched,
            registry_version=reg_ver,
            match_threshold=self.face_match_threshold,
            now=now,
            frame_bgr=frame,
        )

    def _face_zoom_loop(self) -> None:
        """Background worker running multi-angle zoom (0/90/180/270/45/315 deg, >=160px) 1x/sec per unlocked track."""
        while self._running:
            time.sleep(0.12)
            with self._frame_lock:
                frame = self._latest_frame
            if frame is None:
                continue
            with self._state_lock:
                unlocked = [t for t in self._tracks if not t.locked]
                active_ids = {t.track_id for t in self._tracks}
            if not unlocked:
                continue

            now = time.monotonic()
            with self._bg_face_lock:
                for stale_tid in [tid for tid in self._bg_track_last_ts if tid not in active_ids]:
                    self._bg_track_last_ts.pop(stale_tid, None)
                    self._bg_face_results.pop(stale_tid, None)

            due_tracks = []
            for t in unlocked:
                last_run = self._bg_track_last_ts.get(t.track_id, 0.0)
                if (now - last_run) >= 1.0:
                    due_tracks.append((t.track_id, list(t.bbox)))
                    self._bg_track_last_ts[t.track_id] = now

            for tid, bbox in due_tracks:
                if not self._running:
                    break
                hit = self.face_engine.detect_face_zoom_and_rotate(
                    frame,
                    bbox,
                    min_target_face_px=160,
                    angles=(0, 90, 180, 270, 45, 315),
                )
                if hit is None:
                    continue
                matched_pid = None
                matched_name = None
                cand_name = ""
                best_sim = 0.0
                second_sim = 0.0
                req_thresh = self.face_match_threshold
                reject_reason = str(hit.get("reject_reason") or "")
                if hit.get("quality_ok") and hit.get("embedding") is not None:
                    res = self.registry.match_embedding_detailed(
                        hit["embedding"],
                        threshold=self.face_match_threshold,
                        margin=self.face_match_margin,
                    )
                    matched_pid = res["person_id"]
                    matched_name = res["person_name"]
                    cand_name = str(res.get("candidate_name") or "")
                    best_sim = float(res["best_score"])
                    second_sim = float(res["second_score"])
                    req_thresh = float(res["effective_threshold"])
                    reject_reason = str(res.get("reject_reason") or "")

                with self._bg_face_lock:
                    self._bg_face_results[tid] = {
                        "ts": time.monotonic(),
                        "face_box": hit.get("face_box"),
                        "face_width": float(hit.get("face_width", 0.0)),
                        "face_det_score": float(hit.get("det_score", 0.0)),
                        "blur_var": float(hit.get("blur_var", 0.0)),
                        "quality_ok": bool(hit.get("quality_ok", False)),
                        "reject_reason": reject_reason,
                        "matched_person_id": matched_pid,
                        "matched_person_name": matched_name,
                        "candidate_name": cand_name,
                        "face_score": best_sim,
                        "second_score": second_sim,
                        "required_threshold": req_thresh,
                        "rotation_angle": int(hit.get("rotation_angle", 0)),
                        "aligned_crop": hit.get("aligned_crop"),
                    }

    def manual_confirm_track(self, track_id: int, person_id: str) -> dict[str, Any]:
        """Operator session override: bind a registered person onto a live track with 'M' badge."""
        persons = {p["id"]: p for p in self.registry.list_persons()}
        person = persons.get(person_id)
        if person is None:
            raise ValueError("Selected registered person not found.")
        pname = str(person["name"])
        with self._state_lock:
            track = self._tracker.manual_confirm(track_id, person_id, pname, now=time.monotonic())
            if track is None:
                raise LookupError(f"Track #{track_id} is no longer active.")
            self._tracks_version += 1
        logger.info("manually confirmed by operator: track_id=%d name=%s", track_id, pname)
        return {"ok": True, "track_id": track_id, "person_id": person_id, "person_name": pname}

    def _emit_recognition_debug(self, tracks: list[PersonTrack], now: float) -> None:
        if not (self.debug_recognition or self.debug_overlay or self.debug_identity_log):
            self._last_debug_state.clear()
            self._last_face_owners = []
            self._last_face_visible.clear()
            return

        for ev_msg in self._tracker.last_events:
            logger.info("[DEBUG_IDENTITY] event=%s", ev_msg)

        new_owners: list[tuple[tuple[float, float], int]] = []
        for t in tracks:
            if t.face_box is not None:
                fcx = (t.face_box[0] + t.face_box[2]) * 0.5
                fcy = (t.face_box[1] + t.face_box[3]) * 0.5
                new_owners.append(((fcx, fcy), t.track_id))
                for (pfcx, pfcy), prev_tid in self._last_face_owners:
                    if prev_tid != t.track_id and math.hypot(fcx - pfcx, fcy - pfcy) <= max(45.0, t.face_width * 0.8):
                        logger.warning(
                            "[DEBUG_IDENTITY] face for track %d changed owner (prev_track=%d -> track=%d at fc=(%.0f, %.0f))",
                            t.track_id,
                            prev_tid,
                            t.track_id,
                            fcx,
                            fcy,
                        )
                        break
        self._last_face_owners = new_owners

        active_ids = {t.track_id for t in tracks}
        for stale_tid in [tid for tid in self._last_debug_state if tid not in active_ids]:
            self._last_debug_state.pop(stale_tid, None)
            self._last_face_visible.pop(stale_tid, None)

        periodic_due = (now - self._last_debug_log_ts) >= 1.0
        if periodic_due:
            self._last_debug_log_ts = now

        for t in tracks:
            face_vis = t.face_box is not None
            prev_vis = self._last_face_visible.get(t.track_id)
            if prev_vis is True and not face_vis:
                logger.info(
                    "[DEBUG_IDENTITY] face lost (track_id=%d, status=%s, name=%s)",
                    t.track_id,
                    t.status,
                    t.person_name or "-",
                )
            self._last_face_visible[t.track_id] = face_vis

            curr_state = (t.status, t.person_name)
            prev_state = self._last_debug_state.get(t.track_id)
            changed = prev_state != curr_state
            self._last_debug_state[t.track_id] = curr_state

            if changed:
                if t.status == "authorized" and t.person_name:
                    method = getattr(t, "auth_method", "face")
                    if method == "appearance":
                        logger.info(
                            "[DEBUG_IDENTITY] identified by appearance as %s (track_id=%d, sim=%.3f)",
                            t.person_name,
                            t.track_id,
                            getattr(t, "appearance_score", 0.0),
                        )
                    else:
                        logger.info(
                            "[DEBUG_IDENTITY] recognized as %s by face (track_id=%d, score=%.3f, face_w=%.1f)",
                            t.person_name,
                            t.track_id,
                            t.face_score,
                            t.debug_face_width,
                        )
                elif prev_state is not None and prev_state[0] == "authorized" and t.status != "authorized":
                    logger.info(
                        "[DEBUG_IDENTITY] identity lost on track_id=%d (%s -> %s, reason=%s)",
                        t.track_id,
                        prev_state[1] or prev_state[0],
                        t.status,
                        t.debug_reject_reason or "-",
                    )

            if not (periodic_due or changed):
                continue

            fc_str = (
                f"({int(round((t.face_box[0] + t.face_box[2]) * 0.5))},{int(round((t.face_box[1] + t.face_box[3]) * 0.5))})"
                if t.face_box is not None
                else "none"
            )
            disp_name = t.person_name or ("Verifying" if t.status == "verifying" else "UNAUTHORIZED")
            best_name = t.debug_best_name or "-"
            lock_note = ""
            if t.locked and t.status == "authorized" and not face_vis:
                lock_note = f" | name kept by lock ({t.debug_reject_reason})"
            elif t.locked and t.status == "authorized" and t.face_status == "tracked":
                lock_note = f" | name kept by lock ({t.debug_reject_reason})"
            logger.info(
                "[DEBUG_IDENTITY] id=%d track_id=%d status=%s locked_name=%s name=%s face_found=%s face_visible=%s "
                "face_width=%.1f rot=%ddeg best_name=%s best_score=%.3f second_score=%.3f box=%s face_center=%s reason=%s%s",
                t.track_id,
                t.track_id,
                t.status,
                t.person_name if (t.locked and t.person_name) else "-",
                disp_name,
                "yes" if face_vis else "no",
                "yes" if face_vis else "no",
                t.debug_face_width,
                int(getattr(t, "face_rot_angle", 0)),
                best_name,
                t.face_score,
                t.second_score,
                t.bbox,
                fc_str,
                t.debug_reject_reason or "-",
                lock_note,
            )

    def _inference_loop(self) -> None:
        last_processed_id = -1
        ai_timestamps: deque[float] = deque(maxlen=6)

        while self._running:
            with self._frame_lock:
                fid = self._latest_frame_id
                ready = (
                    self._latest_frame is not None
                    and (last_processed_id < 0 or (fid - last_processed_id) >= self.infer_frame_skip)
                )
                frame = self._latest_frame if ready else None
                frame_cap_mono = self._latest_frame_ts
                frame_cap_dt = self._latest_frame_dt

            if frame is None:
                time.sleep(0.03)
                continue

            last_processed_id = fid
            t0 = time.monotonic()
            reg_ver = self.registry.version
            tracks = self._run_detection_step(frame, reg_ver=reg_ver, now=t0)
            now = time.monotonic()
            self._emit_recognition_debug(tracks, now)
            latency_ms = (now - t0) * 1000.0
            ai_timestamps.append(now)
            if len(ai_timestamps) >= 2:
                span = max(0.001, ai_timestamps[-1] - ai_timestamps[0])
                real_fps = round((len(ai_timestamps) - 1) / span, 1)
            else:
                real_fps = round(1000.0 / max(1.0, latency_ms), 1)

            with self._state_lock:
                self._tracks = tracks
                self._tracks_version += 1
                self._ai_latency_ms = round(latency_ms, 1)
                self._ai_fps = real_fps

            self._record_track_events(frame, tracks)
            self._process_telegram_alerts(
                frame,
                tracks,
                now=now,
                capture_dt=frame_cap_dt,
                capture_mono_ts=frame_cap_mono,
            )
            time.sleep(0.005)

    @staticmethod
    def _track_visual_style(track: PersonTrack) -> tuple[str, tuple[int, int, int]] | None:
        if track.status == "authorized":
            method = getattr(track, "auth_method", "face")
            if method == "appearance":
                label = f"{track.person_name} ~" if track.person_name else "Authorized ~"
                return label, (165, 210, 45)
            if method == "manual":
                label = f"{track.person_name} M" if track.person_name else "Authorized M"
                return label, (110, 205, 50)
            return str(track.person_name or "Authorized"), (129, 185, 16)
        if track.status == "unauthorized":
            return "UNAUTHORIZED", (68, 68, 239)
        return None

    def _encode_alert_frame(self, frame_bgr: np.ndarray, tracks: list[PersonTrack]) -> bytes:
        fh, fw = frame_bgr.shape[:2]
        max_w = 960
        if fw > max_w:
            scale = max_w / float(fw)
            disp = cv2.resize(frame_bgr, (max_w, max(1, int(round(fh * scale)))), interpolation=cv2.INTER_LINEAR)
        else:
            scale = 1.0
            disp = frame_bgr.copy()

        for track in tracks:
            vis = self._track_visual_style(track)
            if vis is None:
                # Do not draw any box, corner marks, or label for verifying / unverified tracks.
                continue
            label, color = vis
            x1 = int(round(track.bbox[0] * scale))
            y1 = int(round(track.bbox[1] * scale))
            x2 = int(round(track.bbox[2] * scale))
            y2 = int(round(track.bbox[3] * scale))
            _draw_corner_box(disp, x1, y1, x2, y2, color, thickness=2)
            _draw_label_pill(disp, x1, y1, label, color)

        ok, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else b""

    def _process_telegram_alerts(
        self,
        frame_bgr: np.ndarray,
        tracks: list[PersonTrack],
        now: float | None = None,
        capture_dt: datetime | None = None,
        capture_mono_ts: float | None = None,
    ) -> None:
        if self.telegram_notifier is None:
            return
        if now is None:
            now = time.monotonic()

        cap_dt = capture_dt or datetime.now()
        cap_mono = capture_mono_ts if (capture_mono_ts is not None and capture_mono_ts > 0.0) else now
        active_ids = self._tracker.get_active_ids()
        cam_label = _mask_camera_label(self.source)
        dt = datetime.now()

        # Check tracks that left the frame
        for tid in list(self._tg_track_alerts.keys()):
            if tid not in active_ids:
                info = self._tg_track_alerts.pop(tid)
                if (
                    info.get("alerted")
                    and self.telegram_notifier.enabled
                    and self.telegram_notifier.notify_left
                ):
                    left_msg = f"✅ Unauthorized person left ({dt.strftime('%Y-%m-%d')}, {dt.strftime('%H:%M:%S')}, {cam_label})"
                    self.telegram_notifier.enqueue_message(left_msg)

        if not self.telegram_notifier.is_configured:
            return

        tg_enabled = self.telegram_notifier.enabled
        repeat_sec = max(5, int(self.telegram_notifier.repeat_seconds))
        jpg_cache: bytes | None = None

        for track in tracks:
            if track.status != "unauthorized":
                # Never send anything for registered persons
                self._tg_track_alerts.pop(track.track_id, None)
                continue

            if track.unauth_since is None or (now - track.unauth_since) < 3.0:
                continue

            info = self._tg_track_alerts.setdefault(
                track.track_id,
                {"last_sent": 0.0, "alerted": False},
            )
            if (not info["alerted"]) or ((now - info["last_sent"]) >= repeat_sec):
                if jpg_cache is None:
                    jpg_cache = self._encode_alert_frame(frame_bgr, tracks)
                if jpg_cache:
                    self._save_telegram_snapshot(jpg_cache, track.track_id, cap_dt)
                    if not tg_enabled or not self.telegram_notifier.enabled:
                        logger.info("Telegram paused, alert not sent")
                        info["last_sent"] = now
                        info["alerted"] = True
                        continue
                    crop_jpg = (
                        _encode_person_crop_jpg(frame_bgr, track.bbox, pad_ratio=0.10, min_short_side=300)
                        if self.telegram_notifier.send_crop
                        else None
                    )
                    caption = f"🚨 UNAUTHORIZED PERSON DETECTED ({cam_label})"
                    if self.telegram_notifier.enqueue_photo(
                        jpg_cache,
                        caption=caption,
                        capture_dt=cap_dt,
                        capture_mono_ts=cap_mono,
                        camera_label=cam_label,
                        crop_jpg=crop_jpg,
                    ):
                        info["last_sent"] = now
                        info["alerted"] = True

    def _save_telegram_snapshot(self, jpg_bytes: bytes, track_id: int, dt: datetime) -> None:
        try:
            snap_path = self.alerts_dir / f"tg_{dt.strftime('%Y%m%d_%H%M%S')}_{track_id}.jpg"
            snap_path.write_bytes(jpg_bytes)
            existing = sorted(self.alerts_dir.glob("tg_*.jpg"), key=lambda p: p.stat().st_mtime)
            for old in existing[:-50]:
                try:
                    old.unlink()
                except OSError:
                    pass
        except OSError:
            pass

    def _save_event_images(self, ev_id: str, person_jpg: bytes, frame_jpg: bytes) -> tuple[str, str]:
        crop_url = ""
        frame_url = ""
        try:
            if person_jpg:
                crop_name = f"{ev_id}_person.jpg"
                (self.alerts_dir / crop_name).write_bytes(person_jpg)
                crop_url = f"/api/alerts/{crop_name}"
            if frame_jpg:
                frame_name = f"{ev_id}_frame.jpg"
                (self.alerts_dir / frame_name).write_bytes(frame_jpg)
                frame_url = f"/api/alerts/{frame_name}"

            existing = sorted(self.alerts_dir.glob("ev_*.jpg"), key=lambda p: p.stat().st_mtime)
            for old in existing[:-200]:
                try:
                    old.unlink()
                except OSError:
                    pass
        except OSError:
            pass
        return crop_url, frame_url

    def _unlink_event_images(self, event: dict[str, Any]) -> None:
        ev_id = str(event.get("id") or "").strip()
        names: set[str] = set()
        if ev_id:
            names.add(f"{ev_id}_person.jpg")
            names.add(f"{ev_id}_frame.jpg")
        for key in ("crop_url", "frame_url"):
            val = str(event.get(key) or "")
            if val.startswith("/api/alerts/"):
                names.add(os.path.basename(val))
        for fname in names:
            try:
                p = self.alerts_dir / fname
                if p.is_file():
                    p.unlink()
            except OSError:
                pass

    def _save_events_disk(self) -> None:
        try:
            payload = {"events": [e for e in self._events if e.get("status") == "unauthorized"]}
            self.events_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _cleanup_authorized_events_on_startup(self) -> None:
        """Load unauthorized events only and delete any old authorized events and their saved images."""
        with self._events_lock:
            kept: list[dict[str, Any]] = []
            removed: list[dict[str, Any]] = []
            if self.events_file.exists():
                try:
                    raw = json.loads(self.events_file.read_text(encoding="utf-8"))
                    items = raw.get("events", raw) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
                    for item in items:
                        if isinstance(item, dict) and item.get("status") == "unauthorized":
                            kept.append(item)
                        elif isinstance(item, dict):
                            removed.append(item)
                except Exception:
                    pass

            for ev in list(self._events):
                if ev.get("status") != "unauthorized":
                    removed.append(ev)

            for ev in removed:
                self._unlink_event_images(ev)

            self._events = deque(kept[:80], maxlen=80)
            valid_ids = {str(e.get("id") or "") for e in self._events if e.get("id")}

            # Remove orphaned ev_*.jpg files on disk that do not belong to any kept unauthorized event
            for p in self.alerts_dir.glob("ev_*.jpg"):
                stem = p.stem
                ev_prefix = stem.rsplit("_", 1)[0] if ("_" in stem and (stem.endswith("_person") or stem.endswith("_frame"))) else stem
                if ev_prefix not in valid_ids:
                    try:
                        p.unlink()
                    except OSError:
                        pass

            if self.events_file.exists() or kept:
                self._save_events_disk()

    def _record_track_events(self, frame_bgr: np.ndarray, tracks: list[PersonTrack]) -> None:
        now_mono = time.monotonic()
        active_ids = {t.track_id for t in tracks}
        alert_frame_jpg_cache: bytes | None = None
        events_changed = False

        with self._events_lock:
            # Archive recently disappeared alerted tracks for 20s proximity dedup
            stale = [tid for tid in self._unauth_track_alerts if tid not in active_ids]
            for tid in stale:
                info = self._unauth_track_alerts.pop(tid)
                self._recent_lost_unauth_alerts.append(
                    {
                        "track_id": tid,
                        "bbox": list(info["bbox"]),
                        "last_alert_mono": float(info["last_alert_mono"]),
                        "lost_mono": float(info.get("last_seen_mono") or now_mono),
                    }
                )
            self._recent_lost_unauth_alerts = [
                rec
                for rec in self._recent_lost_unauth_alerts
                if (now_mono - float(rec["lost_mono"])) <= 20.0
            ]

            for track in tracks:
                # Never create events, thumbnails, or saved images for authorized or verifying tracks
                if track.status != "unauthorized":
                    self._unauth_track_alerts.pop(track.track_id, None)
                    continue

                existing = self._unauth_track_alerts.get(track.track_id)
                if existing is not None:
                    existing["bbox"] = list(track.bbox)
                    existing["last_seen_mono"] = now_mono

                # Existing 3-second rule before firing an alert
                if track.unauth_since is None or (now_mono - track.unauth_since) < 3.0:
                    continue

                if existing is not None:
                    if (now_mono - float(existing["last_alert_mono"])) <= self.alert_repeat_seconds:
                        continue
                else:
                    # Do not create a duplicate event if a lost track was re-created within 20s at ~same position
                    tx1, ty1, tx2, ty2 = track.bbox
                    tcx = (tx1 + tx2) * 0.5
                    tcy = (ty1 + ty2) * 0.5
                    tdiag = max(60.0, math.hypot(tx2 - tx1, ty2 - ty1))
                    matched_idx: int | None = None
                    for idx, prev in enumerate(self._recent_lost_unauth_alerts):
                        if (now_mono - float(prev["lost_mono"])) > 20.0:
                            continue
                        px1, py1, px2, py2 = prev["bbox"]
                        pcx = (px1 + px2) * 0.5
                        pcy = (py1 + py2) * 0.5
                        pdiag = max(60.0, math.hypot(px2 - px1, py2 - py1))
                        cdist = math.hypot(tcx - pcx, tcy - pcy)
                        max_dist = max(120.0, 0.75 * max(tdiag, pdiag))
                        if _iou(track.bbox, prev["bbox"]) >= 0.12 or cdist <= max_dist:
                            matched_idx = idx
                            break
                    if matched_idx is not None:
                        prev = self._recent_lost_unauth_alerts.pop(matched_idx)
                        inherited_last = float(prev["last_alert_mono"])
                        self._unauth_track_alerts[track.track_id] = {
                            "last_alert_mono": inherited_last,
                            "bbox": list(track.bbox),
                            "last_seen_mono": now_mono,
                        }
                        if (now_mono - inherited_last) <= self.alert_repeat_seconds:
                            continue

                self._unauth_track_alerts[track.track_id] = {
                    "last_alert_mono": now_mono,
                    "bbox": list(track.bbox),
                    "last_seen_mono": now_mono,
                }
                self._alert_counter += 1
                ev_id = f"ev_{int(time.time())}_{self._alert_counter}"

                if track.face_status == "unmatched":
                    detail = "Unrecognized face"
                elif track.face_status == "unverified":
                    detail = "Low-quality face (unverified)"
                elif track.face_status == "verifying":
                    detail = "Verifying identity (needs 3/8 votes)"
                else:
                    detail = "No verified face detected"

                # Full-person head-to-body crop (no face box)
                person_jpg = _encode_person_crop_jpg(frame_bgr, track.bbox, pad_ratio=0.10, min_short_side=300)
                if alert_frame_jpg_cache is None:
                    alert_frame_jpg_cache = self._encode_alert_frame(frame_bgr, tracks)
                crop_url, frame_url = self._save_event_images(ev_id, person_jpg, alert_frame_jpg_cache)
                thumb_b64 = _encode_thumbnail_b64(frame_bgr, track.bbox, size=180)

                event = {
                    "id": ev_id,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "iso_time": datetime.now().isoformat(timespec="seconds"),
                    "status": "unauthorized",
                    "label": "Unauthorized Person",
                    "detail": detail,
                    "track_id": track.track_id,
                    "confidence": round(track.det_score, 2),
                    "face_score": round(track.face_score, 3),
                    "second_score": round(track.second_score, 3),
                    "thumbnail": thumb_b64 or crop_url,
                    "crop_url": crop_url or thumb_b64,
                    "frame_url": frame_url or crop_url or thumb_b64,
                }
                self._events.appendleft(event)
                events_changed = True

            if events_changed:
                self._save_events_disk()

    def get_status(self) -> dict[str, Any]:
        with self._frame_lock:
            fw, fh = self._frame_size
        inv_w = 1.0 / float(max(1, fw))
        inv_h = 1.0 / float(max(1, fh))
        with self._state_lock:
            tracks_snapshot = []
            for t in self._tracks:
                method = getattr(t, "auth_method", "face")
                if t.status == "authorized":
                    if method == "appearance":
                        disp_name = f"{t.person_name} ~"
                    elif method == "manual":
                        disp_name = f"{t.person_name} M"
                    else:
                        disp_name = t.person_name
                else:
                    disp_name = "Verifying" if t.status == "verifying" else "Unauthorized"
                tracks_snapshot.append(
                    {
                        "track_id": t.track_id,
                        "status": t.status,
                        "name": disp_name,
                        "auth_method": method,
                        "det_score": round(t.det_score, 2),
                        "face_score": round(t.face_score, 3),
                        "second_score": round(t.second_score, 3),
                        "face_status": t.face_status,
                        "rot_angle": int(getattr(t, "face_rot_angle", 0)),
                        "bbox_norm": [
                            round(t.bbox[0] * inv_w, 4),
                            round(t.bbox[1] * inv_h, 4),
                            round(t.bbox[2] * inv_w, 4),
                            round(t.bbox[3] * inv_h, 4),
                        ] if fw > 0 and fh > 0 else [0.0, 0.0, 0.0, 0.0],
                    }
                )
            auth_count = sum(1 for t in self._tracks if t.status == "authorized")
            unauth_count = sum(1 for t in self._tracks if t.status == "unauthorized")
            verifying_count = sum(1 for t in self._tracks if t.status == "verifying")
            return {
                "source": self.source,
                "masked_source": mask_rtsp_url(self.source),
                "stream_status": self._stream_status,
                "stream_error": self._stream_error,
                "failed_attempts": self._failed_attempts,
                "next_retry_seconds": self._next_retry_seconds,
                "stream_fps": self._stream_fps,
                "ai_fps": self._ai_fps,
                "ai_latency_ms": self._ai_latency_ms,
                "resolution": f"{self._frame_size[0]}x{self._frame_size[1]}" if self._frame_size[0] else "—",
                "person_conf_threshold": self.person_conf_threshold,
                "face_match_threshold": self.face_match_threshold,
                "face_match_margin": self.face_match_margin,
                "debug_recognition": self.debug_recognition,
                "debug_overlay": self.debug_overlay,
                "debug_identity_log": self.debug_identity_log,
                "alert_repeat_seconds": int(round(self.alert_repeat_seconds)),
                "unverified_to_unauth_seconds": int(round(self.unverified_to_unauth_seconds)),
                "total_persons": len(self._tracks),
                "authorized_count": auth_count,
                "unauthorized_count": unauth_count,
                "verifying_count": verifying_count,
                "tracks": tracks_snapshot,
                "registered_count": len(self.registry.persons),
                "zone_polygon": self.zone_raw,
                "register_zone": self.get_register_zone(),
                "telegram": self.telegram_notifier.get_status() if self.telegram_notifier else {
                    "configured": False,
                    "enabled": False,
                    "status": "not_configured",
                    "bot_username": "",
                    "last_error": "",
                    "sent_count": 0,
                    "last_alert_time": "",
                    "repeat_seconds": 10,
                    "notify_left": False,
                },
            }

    def get_events(self, filter_status: str = "unauthorized") -> list[dict[str, Any]]:
        filt = (filter_status or "unauthorized").strip().lower()
        if filt == "authorized":
            return []
        with self._events_lock:
            return [e for e in self._events if e.get("status") == "unauthorized"]

    def clear_events(self) -> None:
        with self._events_lock:
            for ev in list(self._events):
                self._unlink_event_images(ev)
            self._events.clear()
            self._unauth_track_alerts.clear()
            self._recent_lost_unauth_alerts.clear()
            for p in self.alerts_dir.glob("ev_*.jpg"):
                try:
                    p.unlink()
                except OSError:
                    pass
            if self.events_file.exists():
                self._save_events_disk()

    def _render_annotated_jpeg(self) -> bytes | None:
        with self._frame_lock:
            fid = self._latest_frame_id
            frame = self._latest_frame
            orig_w, orig_h = self._frame_size

        with self._state_lock:
            tracks = list(self._tracks)
            tver = self._tracks_version
            status = self._stream_status
            err = self._stream_error

        reg_zone = self.get_register_zone()
        with self._reg_preview_lock:
            show_reg_zone = bool(reg_zone is not None and self._reg_modal_open and self._reg_show_zone)

        overlay_key = (
            show_reg_zone,
            (reg_zone["x1"], reg_zone["y1"], reg_zone["x2"], reg_zone["y2"]) if show_reg_zone else None,
            self.zone_raw,
            self.debug_overlay,
        )
        cache_key = (fid if frame is not None else -1, tver, status, overlay_key)
        with self._jpeg_cache_lock:
            if self._jpeg_cache_key == cache_key and self._jpeg_cache_bytes is not None:
                return self._jpeg_cache_bytes

        if frame is None or orig_w <= 0:
            canvas = np.zeros((540, 960, 3), dtype=np.uint8)
            canvas[:] = (15, 23, 42)
            msg = "Connecting to RTSP Camera..." if status == "connecting" else (err or "Waiting for camera stream...")
            cv2.putText(canvas, msg, (48, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (210, 220, 235), 2, cv2.LINE_AA)
            disp = canvas
        else:
            if orig_w > self.display_max_width:
                scale = self.display_max_width / float(orig_w)
                disp_w = self.display_max_width
                disp_h = max(1, int(round(orig_h * scale)))
                disp = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
            else:
                scale = 1.0
                disp = frame.copy()

            if self.zone_points:
                poly_px = resolve_zone_pixels(self.zone_points, disp.shape[1], disp.shape[0])
                if poly_px is not None:
                    cv2.polylines(disp, [poly_px], isClosed=True, color=(245, 180, 60), thickness=2, lineType=cv2.LINE_AA)

            if show_reg_zone and reg_zone is not None:
                rzx1, rzy1, rzx2, rzy2 = _resolve_zone_rect(disp.shape[1], disp.shape[0], reg_zone)
                zone_color = (248, 189, 56)  # Sky cyan (BGR)
                _draw_dashed_rect(disp, (rzx1, rzy1), (rzx2, rzy2), color=zone_color, thickness=1, dash_len=10, gap_len=6)
                tag_y = max(18, rzy1 - 6)
                cv2.putText(
                    disp,
                    "REG ZONE",
                    (rzx1 + 2, tag_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    zone_color,
                    1,
                    cv2.LINE_AA,
                )

            for track in tracks:
                x1 = int(round(track.bbox[0] * scale))
                y1 = int(round(track.bbox[1] * scale))
                x2 = int(round(track.bbox[2] * scale))
                y2 = int(round(track.bbox[3] * scale))

                vis = self._track_visual_style(track)
                if vis is not None:
                    label, color = vis
                    _draw_corner_box(disp, x1, y1, x2, y2, color, thickness=2)
                    _draw_label_pill(disp, x1, y1, label, color)
                elif self.debug_overlay:
                    cv2.rectangle(disp, (x1, y1), (x2, y2), (40, 190, 245), 1, cv2.LINE_AA)

                if self.debug_overlay:
                    pxc = int(round((x1 + x2) * 0.5))
                    pyc = int(round(y1 + (y2 - y1) * 0.30))
                    cand = track.debug_best_name or track.person_name or "-"
                    dbg_txt = (
                        f"ID:{track.track_id} {cand} s1:{track.face_score:.2f} "
                        f"s2:{track.second_score:.2f} fw:{int(round(track.debug_face_width))}px rot:{int(getattr(track, 'face_rot_angle', 0))}deg"
                    )
                    ty = min(disp.shape[0] - 8, y2 + 16) if track.status in ("authorized", "unauthorized") else max(18, y1 - 8)
                    cv2.putText(disp, dbg_txt, (max(4, x1), max(16, ty)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(disp, dbg_txt, (max(4, x1), max(16, ty)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 235, 110), 1, cv2.LINE_AA)
                    if track.face_box is not None:
                        fx1 = int(round(track.face_box[0] * scale))
                        fy1 = int(round(track.face_box[1] * scale))
                        fx2 = int(round(track.face_box[2] * scale))
                        fy2 = int(round(track.face_box[3] * scale))
                        cv2.rectangle(disp, (fx1, fy1), (fx2, fy2), (245, 215, 45), 2, cv2.LINE_AA)
                        fxc = int(round((fx1 + fx2) * 0.5))
                        fyc = int(round((fy1 + fy2) * 0.5))
                        cv2.line(disp, (fxc, fyc), (pxc, pyc), (245, 215, 45), 2, cv2.LINE_AA)

        ok, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return None
        jpg = buf.tobytes()
        with self._jpeg_cache_lock:
            self._jpeg_cache_key = cache_key
            self._jpeg_cache_bytes = jpg
        return jpg

    def generate_mjpeg(self) -> Generator[bytes, None, None]:
        while self._running:
            jpg = self._render_annotated_jpeg()
            if jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )
            time.sleep(0.05)  # ~20 FPS smooth UI streaming

    def _cache_capture(self, frame_bgr: np.ndarray, faces: list[dict[str, Any]]) -> dict[str, Any]:
        capture_id = uuid.uuid4().hex[:12]
        with self._capture_cache_lock:
            if len(self._capture_order) == self._capture_order.maxlen:
                oldest = self._capture_order.popleft()
                self._capture_cache.pop(oldest, None)
            self._capture_order.append(capture_id)
            self._capture_cache[capture_id] = (frame_bgr, faces)

        face_previews = []
        for idx, face in enumerate(faces):
            pid, pname, sim = self.registry.match_embedding(face["embedding"], threshold=self.face_match_threshold)
            face_previews.append(
                {
                    "face_index": idx,
                    "det_score": round(face["det_score"], 2),
                    "thumbnail": _encode_thumbnail_b64(frame_bgr, face["face_box"], size=180),
                    "matched_name": pname,
                    "matched_score": round(sim, 2) if pname else None,
                }
            )
        return {
            "capture_id": capture_id,
            "face_count": len(face_previews),
            "faces": face_previews,
            "frame_preview": _encode_thumbnail_b64(frame_bgr, None, size=640),
        }

    def capture_live_faces(self) -> dict[str, Any]:
        with self._frame_lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
        if frame is None:
            raise RuntimeError("No camera frame available yet. Wait for the stream to connect.")

        person_dets = self.person_detector.detect(frame, conf_threshold=max(0.35, self.person_conf_threshold - 0.1))
        faces = self.face_engine.detect_all_faces_for_registration(frame, person_detections=person_dets)
        return self._cache_capture(frame, faces)

    def detect_uploaded_faces(self, image_bytes: bytes) -> dict[str, Any]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Unsupported or corrupted image file.")
        person_dets = self.person_detector.detect(frame, conf_threshold=0.4)
        faces = self.face_engine.detect_all_faces_for_registration(frame, person_detections=person_dets)
        return self._cache_capture(frame, faces)

    def register_from_capture(
        self,
        capture_id: str,
        face_index: int,
        name: str,
        person_id: str | None = None,
    ) -> dict[str, Any]:
        with self._capture_cache_lock:
            cached = self._capture_cache.get(capture_id)
        if cached is None:
            raise KeyError("Captured frame expired. Please capture or upload again.")
        frame_bgr, faces = cached
        if face_index < 0 or face_index >= len(faces):
            raise IndexError("Selected face index is invalid.")

        face = faces[face_index]
        return self.registry.register_face(
            name=name,
            frame_bgr=frame_bgr,
            face_box=face["face_box"],
            embedding=face["embedding"],
            person_id=person_id,
        )

    def register_uploaded_batch(self, name: str, images_b64: list[str]) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Person name cannot be empty.")
        sanitize_name(clean_name)

        if not images_b64 or len(images_b64) < 3 or len(images_b64) > 10:
            raise ValueError("Please upload between 3 and 10 photos.")

        detector = cv2.FaceDetectorYN.create(
            self.face_engine.yunet_path,
            "",
            (320, 320),
            0.78,
            0.3,
            5000,
        )
        recognizer = cv2.FaceRecognizerSF.create(self.face_engine.sface_path, "")

        accepted: list[tuple[np.ndarray, np.ndarray, float]] = []
        rejected: list[str] = []

        for idx, raw_b64 in enumerate(images_b64, start=1):
            payload = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
            try:
                img_bytes = base64.b64decode(payload, validate=False)
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            except Exception:
                frame = None

            if frame is None or frame.size == 0:
                rejected.append(f"Photo {idx}: Unreadable image")
                continue

            fh, fw = frame.shape[:2]
            detector.setInputSize((fw, fh))
            _, raw_faces = detector.detect(frame)

            valid_faces: list[np.ndarray] = []
            if raw_faces is not None and len(raw_faces) > 0:
                for row in raw_faces:
                    if float(row[14]) >= 0.78 and float(row[2]) >= 35.0 and float(row[3]) >= 35.0:
                        valid_faces.append(row)

            if len(valid_faces) == 0:
                rejected.append(f"Photo {idx}: No face detected")
                continue
            if len(valid_faces) > 1:
                rejected.append(f"Photo {idx}: Only one person please")
                continue

            row = valid_faces[0]
            face_w = float(row[2])
            score = float(row[14])
            if face_w < 80.0:
                rejected.append(f"Photo {idx}: Face too small (move closer)")
                continue
            if score < 0.90:
                rejected.append(f"Photo {idx}: Face score too low ({score:.2f} < 0.90)")
                continue

            aligned = recognizer.alignCrop(frame, row)
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if lap_var < 60.0:
                rejected.append(f"Photo {idx}: Too blurry")
                continue

            feat = recognizer.feature(aligned)
            accepted.append((aligned, feat, lap_var))

        if len(accepted) < 3:
            detail = "; ".join(rejected[:4])
            raise ValueError(
                f"Only {len(accepted)} of {len(images_b64)} photos passed quality checks (need at least 3). {detail}"
            )

        best_sharpness = self.registry.get_best_sharpness(clean_name)
        last_saved: dict[str, Any] = {}
        for sample_idx, (aligned, feat, lap_var) in enumerate(accepted, start=1):
            update_prof = lap_var > best_sharpness
            if update_prof:
                best_sharpness = lap_var
            last_saved = self.registry.add_registered_sample(
                name=clean_name,
                aligned_bgr=aligned,
                embedding=feat,
                sharpness=lap_var,
                sample_index=sample_idx,
                update_profile=update_prof,
            )

        return {
            "ok": True,
            "saved_count": len(accepted),
            "rejected_count": len(rejected),
            "rejected": rejected,
            "person": last_saved,
        }

    def _get_reg_face_engines(self) -> tuple[Any, Any]:
        with self._reg_det_lock:
            if self._reg_detector is None:
                self._reg_detector = cv2.FaceDetectorYN.create(
                    self.face_engine.yunet_path,
                    "",
                    (320, 320),
                    0.72,
                    0.3,
                    5000,
                )
            if self._reg_recognizer is None:
                self._reg_recognizer = cv2.FaceRecognizerSF.create(self.face_engine.sface_path, "")
            return self._reg_detector, self._reg_recognizer

    def _detect_yunet_crop(
        self,
        detector: Any,
        crop_bgr: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
        min_dim: int = 240,
        max_dim: int = 1280,
    ) -> list[np.ndarray]:
        if crop_bgr is None or crop_bgr.size == 0:
            return []
        ch, cw = crop_bgr.shape[:2]
        long_side = max(cw, ch)
        short_side = min(cw, ch)
        scale = 1.0
        if long_side > max_dim:
            scale = float(max_dim) / float(long_side)
        elif 0 < short_side < min_dim:
            scale = min(4.0, float(min_dim) / float(short_side))

        if abs(scale - 1.0) > 1e-3:
            nw = max(32, int(round(cw * scale)))
            nh = max(32, int(round(ch * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            work = cv2.resize(crop_bgr, (nw, nh), interpolation=interp)
        else:
            nw, nh = cw, ch
            work = crop_bgr

        with self._reg_det_lock:
            detector.setInputSize((nw, nh))
            _, faces = detector.detect(work)

        if faces is None or len(faces) == 0:
            return []

        mapped: list[np.ndarray] = []
        for row in faces:
            r = row.copy()
            r[:14] /= scale
            r[0] += offset_x
            r[1] += offset_y
            r[4:14:2] += offset_x
            r[5:14:2] += offset_y
            mapped.append(r)
        return mapped

    def _analyze_reg_frame(
        self,
        frame_bgr: np.ndarray,
        person_boxes: list[list[int]] | None = None,
        compute_aligned: bool = True,
        zone_norm: dict[str, float] | None = None,
        use_full_frame: bool | None = None,
    ) -> dict[str, Any]:
        """Detect primary person & full-res face strictly inside the active registration area."""
        with self._reg_preview_lock:
            eff_use_full = self._reg_use_full_frame if use_full_frame is None else bool(use_full_frame)
        full_norm = {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}
        if zone_norm is not None:
            reg_zone = zone_norm
            is_full_mode = (zone_norm == full_norm)
        elif eff_use_full:
            reg_zone = full_norm
            is_full_mode = True
        else:
            reg_zone = self.get_register_zone()
            is_full_mode = False

        if reg_zone is None:
            return {
                "face_box": None,
                "person_box": None,
                "zone_px": None,
                "face_size_px": 0,
                "multiple_similar": False,
                "multiple_in_zone": False,
                "score": 0.0,
                "lap_var": 0.0,
                "aligned": None,
                "message": "Set registration zone first",
                "sample_ok": False,
            }

        fh, fw = frame_bgr.shape[:2]
        zx1, zy1, zx2, zy2 = _resolve_zone_rect(fw, fh, reg_zone)
        zw = max(1, zx2 - zx1)
        zh = max(1, zy2 - zy1)
        zone_crop = frame_bgr[zy1:zy2, zx1:zx2]
        if zone_crop.size == 0:
            return {
                "face_box": None,
                "person_box": None,
                "zone_px": [zx1, zy1, zx2, zy2],
                "face_size_px": 0,
                "multiple_similar": False,
                "multiple_in_zone": False,
                "score": 0.0,
                "lap_var": 0.0,
                "aligned": None,
                "message": "Set registration zone first",
                "sample_ok": False,
            }

        # Ignore any person box whose center is outside the registration zone.
        zone_boxes: list[list[int]] = []
        for pb in (person_boxes or []):
            pcx = (pb[0] + pb[2]) * 0.5
            pcy = (pb[1] + pb[3]) * 0.5
            if zx1 <= pcx <= zx2 and zy1 <= pcy <= zy2:
                zone_boxes.append(
                    [
                        max(zx1, int(round(pb[0]))),
                        max(zy1, int(round(pb[1]))),
                        min(zx2, int(round(pb[2]))),
                        min(zy2, int(round(pb[3]))),
                    ]
                )

        detector, recognizer = self._get_reg_face_engines()

        # Run face detection ONLY on the zone crop (upscaling small crops, offsetting back to full-frame coords).
        candidates: list[np.ndarray] = []
        coarse = self._detect_yunet_crop(
            detector,
            zone_crop,
            offset_x=zx1,
            offset_y=zy1,
            min_dim=360,
            max_dim=1280,
        )
        if coarse and max(zw, zh) > 1280:
            refined: list[np.ndarray] = []
            for cr in coarse:
                fx, fy, fbw, fbh = cr[:4]
                rx1 = max(zx1, int(fx - fbw * 0.6))
                ry1 = max(zy1, int(fy - fbh * 0.6))
                rx2 = min(zx2, int(fx + fbw * 1.6))
                ry2 = min(zy2, int(fy + fbh * 1.6))
                sub = self._detect_yunet_crop(
                    detector,
                    frame_bgr[ry1:ry2, rx1:rx2],
                    offset_x=rx1,
                    offset_y=ry1,
                    min_dim=240,
                    max_dim=900,
                )
                refined.extend(sub if sub else [cr])
            candidates = refined
        else:
            candidates = coarse

        # Ensure wide views (> 1280 px) check all in-zone upper-body person boxes too so multiple faces are caught
        if zone_boxes and max(zw, zh) > 1280:
            for pb in zone_boxes:
                px1, py1, px2, py2 = pb
                pw = max(1, px2 - px1)
                ph = max(1, py2 - py1)
                cx1 = max(zx1, int(px1 - pw * 0.12))
                cy1 = max(zy1, int(py1 - ph * 0.15))
                cx2 = min(zx2, int(px2 + pw * 0.12))
                cy2 = min(zy2, int(py1 + ph * 0.65))
                if (cy2 - cy1) < 40:
                    cy2 = min(zy2, int(py2 + ph * 0.10))
                if cx2 > cx1 and cy2 > cy1:
                    candidates.extend(
                        self._detect_yunet_crop(
                            detector,
                            frame_bgr[cy1:cy2, cx1:cx2],
                            offset_x=cx1,
                            offset_y=cy1,
                            min_dim=240,
                            max_dim=900,
                        )
                    )

        # Deduplicate & keep ONLY valid candidates whose centers fall inside the registration zone
        valid_faces: list[np.ndarray] = []
        candidates.sort(key=lambda r: (float(r[2]) * float(r[3]), float(r[14])), reverse=True)
        for row in candidates:
            if float(row[14]) < 0.72 or float(row[2]) < 28.0 or float(row[3]) < 28.0:
                continue
            fcx = float(row[0]) + float(row[2]) * 0.5
            fcy = float(row[1]) + float(row[3]) * 0.5
            if not (zx1 <= fcx <= zx2 and zy1 <= fcy <= zy2):
                continue
            box = [int(round(row[0])), int(round(row[1])), int(round(row[0] + row[2])), int(round(row[1] + row[3]))]
            is_dup = False
            for kept in valid_faces:
                kbox = [int(round(kept[0])), int(round(kept[1])), int(round(kept[0] + kept[2])), int(round(kept[1] + kept[3]))]
                kcx = float(kept[0]) + float(kept[2]) * 0.5
                kcy = float(kept[1]) + float(kept[3]) * 0.5
                cdist = math.hypot(fcx - kcx, fcy - kcy)
                if _iou(box, kbox) >= 0.35 or cdist < 0.45 * min(float(row[2]), float(kept[2])):
                    is_dup = True
                    break
            if not is_dup:
                valid_faces.append(row)

        zone_cx, zone_cy = (zx1 + zx2) * 0.5, (zy1 + zy2) * 0.5

        def _face_rank(row: np.ndarray) -> tuple[float, float]:
            area = float(row[2]) * float(row[3])
            cx = float(row[0]) + float(row[2]) * 0.5
            cy = float(row[1]) + float(row[3]) * 0.5
            dist = math.hypot(cx - zone_cx, cy - zone_cy)
            return (-area, dist)

        valid_faces.sort(key=_face_rank)

        primary_person: list[int] | None = None
        if zone_boxes:
            zone_boxes.sort(
                key=lambda b: (
                    -((b[2] - b[0]) * (b[3] - b[1])),
                    math.hypot((b[0] + b[2]) * 0.5 - zone_cx, (b[1] + b[3]) * 0.5 - zone_cy),
                )
            )
            primary_person = zone_boxes[0]

        if not valid_faces:
            msg = "Look at the camera" if primary_person is not None else "Stand in front of the camera"
            return {
                "face_box": None,
                "person_box": primary_person,
                "zone_px": [zx1, zy1, zx2, zy2],
                "face_size_px": 0,
                "multiple_similar": False,
                "multiple_in_zone": False,
                "score": 0.0,
                "lap_var": 0.0,
                "aligned": None,
                "message": msg,
                "sample_ok": False,
            }

        primary_row = valid_faces[0]
        fx1 = max(zx1, int(round(primary_row[0])))
        fy1 = max(zy1, int(round(primary_row[1])))
        fx2 = min(zx2, int(round(primary_row[0] + primary_row[2])))
        fy2 = min(zy2, int(round(primary_row[1] + primary_row[3])))
        face_w = float(primary_row[2])
        face_px = int(round(face_w))
        score = float(primary_row[14])

        # Accept a sample ONLY when exactly one face is in the zone.
        multiple_in_zone = len(valid_faces) > 1

        # Associate nearest containing in-zone person box if any
        for pb in zone_boxes:
            cx = (fx1 + fx2) * 0.5
            cy = (fy1 + fy2) * 0.5
            if pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[3]:
                primary_person = pb
                break

        aligned = None
        lap_var = 0.0
        if compute_aligned:
            with self._reg_det_lock:
                aligned = recognizer.alignCrop(frame_bgr, primary_row)
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        sample_ok = False
        if multiple_in_zone:
            msg = "Only one person please" if is_full_mode else "Only one person in the zone please"
        elif face_w < 80.0:
            msg = f"Face too small — Move closer ({face_px} px)"
        elif score < 0.90:
            msg = f"Look at the camera ({face_px} px)"
        elif compute_aligned and lap_var < 60.0:
            msg = f"Too blurry — hold still ({face_px} px)"
        else:
            sample_ok = True
            msg = f"Hold steady ({face_px} px)"

        return {
            "face_box": [fx1, fy1, fx2, fy2],
            "face_row": primary_row,
            "person_box": primary_person,
            "zone_px": [zx1, zy1, zx2, zy2],
            "face_size_px": face_px,
            "multiple_similar": multiple_in_zone,
            "multiple_in_zone": multiple_in_zone,
            "score": score,
            "lap_var": lap_var,
            "aligned": aligned,
            "message": msg,
            "sample_ok": sample_ok,
        }

    def set_register_preview_config(
        self,
        zoom: float | None = None,
        auto_follow: bool | None = None,
        modal_open: bool | None = None,
        show_zone: bool | None = None,
        use_full_frame: bool | None = None,
    ) -> dict[str, Any]:
        invalidate_live_cache = False
        with self._reg_preview_lock:
            if zoom is not None:
                self._reg_preview_zoom = max(1.0, min(4.0, float(zoom)))
            if auto_follow is not None:
                new_follow = bool(auto_follow)
                if new_follow != self._reg_preview_auto_follow:
                    self._reg_preview_auto_follow = new_follow
                    self._reg_smooth_crop = None
            if modal_open is not None:
                new_modal = bool(modal_open)
                if new_modal != self._reg_modal_open:
                    self._reg_modal_open = new_modal
                    invalidate_live_cache = True
            if show_zone is not None:
                new_show = bool(show_zone)
                if new_show != self._reg_show_zone:
                    self._reg_show_zone = new_show
                    invalidate_live_cache = True
            if use_full_frame is not None:
                new_full = bool(use_full_frame)
                if new_full != self._reg_use_full_frame:
                    self._reg_use_full_frame = new_full
                    self._reg_smooth_crop = None
                    self._reg_last_valid_target = None
                    self._reg_last_analysis_fid = -1
            cfg = {
                "zoom": round(self._reg_preview_zoom, 2),
                "auto_follow": self._reg_preview_auto_follow,
                "modal_open": self._reg_modal_open,
                "show_zone": self._reg_show_zone,
                "use_full_frame": self._reg_use_full_frame,
            }
        if invalidate_live_cache:
            with self._jpeg_cache_lock:
                self._jpeg_cache_key = None
        return cfg

    def render_register_full_snapshot_jpeg(self) -> bytes | None:
        """Render clean uncropped full camera snapshot for Registration Zone selection."""
        with self._frame_lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
            orig_w, orig_h = self._frame_size

        with self._state_lock:
            cam_status = self._stream_status
            err = self._stream_error

        if frame is None or orig_w <= 0:
            canvas = np.zeros((540, 960, 3), dtype=np.uint8)
            canvas[:] = (15, 23, 42)
            msg = "Connecting..." if cam_status == "connecting" else (err or "Camera offline")
            cv2.putText(canvas, msg, (48, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (210, 220, 235), 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 86])
            return buf.tobytes() if ok else None

        if orig_w > 1280:
            scale = 1280.0 / float(orig_w)
            dw = 1280
            dh = max(1, int(round(orig_h * scale)))
            disp = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
        else:
            disp = frame
        ok, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return buf.tobytes() if ok else None

    def render_register_preview_jpeg(
        self,
        zoom: float | None = None,
        auto_follow: bool | None = None,
        use_full_frame: bool | None = None,
    ) -> bytes | None:
        if zoom is not None or auto_follow is not None or use_full_frame is not None:
            self.set_register_preview_config(zoom=zoom, auto_follow=auto_follow, use_full_frame=use_full_frame)

        out_w, out_h = 640, 480
        saved_zone = self.get_register_zone()
        with self._reg_preview_lock:
            eff_use_full = self._reg_use_full_frame

        if eff_use_full:
            reg_zone = {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}
        elif saved_zone is not None:
            reg_zone = saved_zone
        else:
            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            canvas[:] = (15, 23, 42)
            cv2.putText(
                canvas,
                "Set registration zone first",
                (108, 224),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (226, 232, 240),
                2,
                cv2.LINE_AA,
            )
            ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 84])
            return buf.tobytes() if ok else None

        with self._frame_lock:
            fid = self._latest_frame_id
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
            orig_w, orig_h = self._frame_size

        with self._state_lock:
            cam_status = self._stream_status
            err = self._stream_error
            person_boxes = [list(t.bbox) for t in self._tracks]

        if frame is None or orig_w <= 0:
            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            canvas[:] = (15, 23, 42)
            msg = "Connecting..." if cam_status == "connecting" else (err or "Camera offline")
            cv2.putText(canvas, msg, (36, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (210, 220, 235), 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
            return buf.tobytes() if ok else None

        fh, fw = frame.shape[:2]
        zx1, zy1, zx2, zy2 = _resolve_zone_rect(fw, fh, reg_zone)
        zone_frame = frame[zy1:zy2, zx1:zx2]
        zw = max(2, zone_frame.shape[1])
        zh = max(2, zone_frame.shape[0])

        with self._reg_preview_lock:
            need_analyze = (
                fid != self._reg_last_analysis_fid
                or self._reg_last_analysis.get("zone_px") != [zx1, zy1, zx2, zy2]
            )
            cached_analysis = self._reg_last_analysis

        if need_analyze:
            analysis = self._analyze_reg_frame(
                frame,
                person_boxes=person_boxes,
                compute_aligned=True,
                zone_norm=reg_zone,
            )
            with self._reg_preview_lock:
                self._reg_last_analysis_fid = fid
                self._reg_last_analysis = {
                    k: v for k, v in analysis.items() if k not in ("aligned", "face_row")
                }
        else:
            analysis = cached_analysis

        now = time.monotonic()
        face_box = analysis.get("face_box")
        person_box = analysis.get("person_box")

        # Express face & person strictly in zone-local coords [0..zw, 0..zh]
        local_face: list[int] | None = None
        if face_box is not None:
            fcx = (face_box[0] + face_box[2]) * 0.5
            fcy = (face_box[1] + face_box[3]) * 0.5
            if zx1 <= fcx <= zx2 and zy1 <= fcy <= zy2:
                local_face = [
                    max(0, min(zw - 1, face_box[0] - zx1)),
                    max(0, min(zh - 1, face_box[1] - zy1)),
                    max(1, min(zw, face_box[2] - zx1)),
                    max(1, min(zh, face_box[3] - zy1)),
                ]

        local_person: list[int] | None = None
        if person_box is not None:
            pcx = (person_box[0] + person_box[2]) * 0.5
            pcy = (person_box[1] + person_box[3]) * 0.5
            if zx1 <= pcx <= zx2 and zy1 <= pcy <= zy2:
                local_person = [
                    max(0, min(zw - 1, person_box[0] - zx1)),
                    max(0, min(zh - 1, person_box[1] - zy1)),
                    max(1, min(zw, person_box[2] - zx1)),
                    max(1, min(zh, person_box[3] - zy1)),
                ]

        with self._reg_preview_lock:
            eff_zoom = self._reg_preview_zoom
            eff_follow = self._reg_preview_auto_follow

            # Zoom/Auto-follow crop stays STRICTLY inside zone [0..zw, 0..zh]
            fit_scale = min(out_w / float(zw), out_h / float(zh))
            base_w = min(float(zw), (out_w / fit_scale) / eff_zoom)
            base_h = min(float(zh), (out_h / fit_scale) / eff_zoom)
            center_cx, center_cy = zw * 0.5, zh * 0.5

            if not eff_follow:
                target_cx, target_cy, target_w, target_h = center_cx, center_cy, base_w, base_h
            elif local_face is not None:
                lfx1, lfy1, lfx2, lfy2 = local_face
                fw_px = max(20.0, float(lfx2 - lfx1))
                fh_px = max(20.0, float(lfy2 - lfy1))
                desired_w = min(float(zw), max(96.0, (3.0 * fw_px) / eff_zoom))
                desired_h = min(float(zh), desired_w * (out_h / float(out_w)))
                target_cx = (lfx1 + lfx2) * 0.5
                target_cy = lfy1 + fh_px * 0.58
                target_w, target_h = desired_w, desired_h
                self._reg_last_valid_target = (target_cx, target_cy, target_w, target_h)
                self._reg_last_valid_ts = now
            elif local_person is not None:
                lpx1, lpy1, lpx2, lpy2 = local_person
                pw_px = max(40.0, float(lpx2 - lpx1))
                ph_px = max(40.0, float(lpy2 - lpy1))
                desired_w = min(float(zw), max(120.0, (pw_px * 0.95) / eff_zoom))
                desired_h = min(float(zh), desired_w * (out_h / float(out_w)))
                target_cx = (lpx1 + lpx2) * 0.5
                target_cy = lpy1 + ph_px * 0.24
                target_w, target_h = desired_w, desired_h
                self._reg_last_valid_target = (target_cx, target_cy, target_w, target_h)
                self._reg_last_valid_ts = now
            elif self._reg_last_valid_target is not None and (now - self._reg_last_valid_ts) < 0.9:
                tcx, tcy, tw_prev, th_prev = self._reg_last_valid_target
                target_cx = min(float(zw), max(0.0, tcx))
                target_cy = min(float(zh), max(0.0, tcy))
                target_w = min(float(zw), max(40.0, tw_prev))
                target_h = min(float(zh), max(30.0, th_prev))
            else:
                target_cx, target_cy, target_w, target_h = center_cx, center_cy, base_w, base_h

            if not eff_follow or self._reg_smooth_crop is None:
                scx, scy, sw, sh = target_cx, target_cy, target_w, target_h
            else:
                scx, scy, sw, sh = self._reg_smooth_crop
                scx += 0.22 * (target_cx - scx)
                scy += 0.22 * (target_cy - scy)
                sw += 0.18 * (target_w - sw)
                sh += 0.18 * (target_h - sh)
            self._reg_smooth_crop = (scx, scy, sw, sh)

        crop_w = max(2, min(zw, int(round(sw))))
        crop_h = max(2, min(zh, int(round(sh))))
        cx1 = max(0, min(zw - crop_w, int(round(scx - crop_w * 0.5))))
        cy1 = max(0, min(zh - crop_h, int(round(scy - crop_h * 0.5))))
        sub = zone_frame[cy1 : cy1 + crop_h, cx1 : cx1 + crop_w]

        # Fit proportionally inside 640x480 (4:3) canvas with dark padding; NEVER outside the zone.
        disp = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        disp[:] = (15, 23, 42)
        disp_scale = min(out_w / float(crop_w), out_h / float(crop_h))
        dw = max(1, min(out_w, int(round(crop_w * disp_scale))))
        dh = max(1, min(out_h, int(round(crop_h * disp_scale))))
        pad_x = (out_w - dw) // 2
        pad_y = (out_h - dh) // 2
        interp = cv2.INTER_AREA if crop_w >= dw else cv2.INTER_CUBIC
        resized = cv2.resize(sub, (dw, dh), interpolation=interp)
        disp[pad_y : pad_y + dh, pad_x : pad_x + dw] = resized

        # Draw ONLY a simple green rectangle around the face inside the zone.
        if local_face is not None:
            sx = dw / float(max(1, crop_w))
            sy = dh / float(max(1, crop_h))
            gx1 = max(pad_x + 2, int(round(pad_x + (local_face[0] - cx1) * sx)))
            gy1 = max(pad_y + 2, int(round(pad_y + (local_face[1] - cy1) * sy)))
            gx2 = min(pad_x + dw - 3, int(round(pad_x + (local_face[2] - cx1) * sx)))
            gy2 = min(pad_y + dh - 3, int(round(pad_y + (local_face[3] - cy1) * sy)))
            if gx2 > gx1 and gy2 > gy1:
                cv2.rectangle(disp, (gx1, gy1), (gx2, gy2), (34, 197, 94), 2, cv2.LINE_AA)

        ok, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None

    def generate_register_preview_mjpeg(
        self,
        zoom: float | None = None,
        auto_follow: bool | None = None,
        use_full_frame: bool | None = None,
    ) -> Generator[bytes, None, None]:
        if zoom is not None or auto_follow is not None or use_full_frame is not None:
            self.set_register_preview_config(zoom=zoom, auto_follow=auto_follow, use_full_frame=use_full_frame)
        while self._running:
            jpg = self.render_register_preview_jpeg()
            if jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )
            time.sleep(0.05)

    def start_auto_register(
        self,
        name: str,
        target: int = 30,
        use_full_frame: bool | None = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Person name cannot be empty.")
        with self._reg_preview_lock:
            session_use_full = self._reg_use_full_frame if use_full_frame is None else bool(use_full_frame)
            if use_full_frame is not None:
                self._reg_use_full_frame = session_use_full
        if not session_use_full and self.get_register_zone() is None:
            raise ValueError("Set registration zone first")
        safe_name = sanitize_name(clean_name)

        # Cancel any prior active auto-registration session cleanly
        old_thread: threading.Thread | None = None
        with self._reg_lock:
            self._reg_cancel_event.set()
            old_thread = self._reg_thread

        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=2.0)

        with self._reg_lock:
            self._reg_session_seq += 1
            session_id = self._reg_session_seq
            self._reg_cancel_event = threading.Event()
            cancel_ev = self._reg_cancel_event
            self._reg_state = {
                "active": True,
                "status": "capturing",
                "name": clean_name,
                "safe_name": safe_name,
                "count": 0,
                "target": int(target),
                "message": "Look straight at the camera",
                "thumbnails": [],
                "face_size_px": 0,
            }
            worker = threading.Thread(
                target=self._auto_register_worker,
                args=(session_id, clean_name, safe_name, int(target), cancel_ev, session_use_full),
                daemon=True,
                name=f"AutoRegister-{safe_name}",
            )
            self._reg_thread = worker
            worker.start()
            return dict(self._reg_state)

    def get_auto_register_status(self) -> dict[str, Any]:
        reg_zone = self.get_register_zone()
        with self._reg_preview_lock:
            preview_info = dict(self._reg_last_analysis)
            zoom = round(self._reg_preview_zoom, 2)
            auto_follow = self._reg_preview_auto_follow
            modal_open = self._reg_modal_open
            show_zone = self._reg_show_zone
            use_full_frame = self._reg_use_full_frame

        with self._state_lock:
            stream_status = self._stream_status
            stream_error = self._stream_error
            failed_attempts = self._failed_attempts
            next_retry = self._next_retry_seconds
            masked_src = mask_rtsp_url(self.source)

        with self._reg_lock:
            active = bool(self._reg_state["active"])
            if reg_zone is None and not use_full_frame and not active:
                preview_msg = "Set registration zone first"
                face_px = 0
            else:
                preview_msg = str(preview_info.get("message") or "Stand in front of the camera")
                face_px = self._reg_state.get("face_size_px", 0) if active else preview_info.get("face_size_px", 0)
            return {
                "active": active,
                "status": self._reg_state["status"],
                "name": self._reg_state["name"],
                "safe_name": self._reg_state["safe_name"],
                "count": self._reg_state["count"],
                "target": self._reg_state["target"],
                "message": self._reg_state["message"],
                "thumbnails": list(self._reg_state["thumbnails"]),
                "face_size_px": int(face_px or 0),
                "preview_message": preview_msg,
                "zoom": zoom,
                "auto_follow": auto_follow,
                "register_zone": reg_zone,
                "has_zone": reg_zone is not None,
                "use_full_frame": use_full_frame,
                "modal_open": modal_open,
                "show_zone": show_zone,
                "stream_status": stream_status,
                "stream_error": stream_error,
                "masked_source": masked_src,
                "failed_attempts": failed_attempts,
                "next_retry_seconds": next_retry,
            }

    def cancel_auto_register(self) -> dict[str, Any]:
        with self._reg_lock:
            self._reg_cancel_event.set()
            if self._reg_state.get("active"):
                self._reg_state["active"] = False
                self._reg_state["status"] = "cancelled"
                self._reg_state["message"] = "Registration cancelled."
            return self.get_auto_register_status()

    def _update_reg_message(self, session_id: int, message: str, face_size_px: int | None = None) -> None:
        with self._reg_lock:
            if self._reg_session_seq == session_id and self._reg_state.get("active"):
                self._reg_state["message"] = message
                if face_size_px is not None:
                    self._reg_state["face_size_px"] = int(face_size_px)

    def _finish_reg_session(self, session_id: int, status: str, message: str) -> None:
        with self._reg_lock:
            if self._reg_session_seq == session_id:
                self._reg_state["active"] = False
                self._reg_state["status"] = status
                self._reg_state["message"] = message

    def _auto_register_worker(
        self,
        session_id: int,
        name: str,
        safe_name: str,
        target: int,
        cancel_ev: threading.Event,
        use_full_frame: bool = False,
    ) -> None:
        try:
            _, recognizer = self._get_reg_face_engines()
        except Exception as exc:
            self._finish_reg_session(session_id, "error", f"Face engine initialization failed: {exc}")
            return

        best_sharpness = self.registry.get_best_sharpness(name)
        last_fid = -1
        last_accept_ts = 0.0
        last_face_seen_ts = time.monotonic()
        offline_since: float | None = None
        count = 0

        while self._running and not cancel_ev.is_set():
            now = time.monotonic()

            with self._state_lock:
                cam_status = self._stream_status
                person_boxes = [list(t.bbox) for t in self._tracks]

            with self._frame_lock:
                fid = self._latest_frame_id
                frame = self._latest_frame.copy() if (self._latest_frame is not None and fid != last_fid) else None

            if cam_status != "connected" or (frame is None and self._latest_frame is None):
                if offline_since is None:
                    offline_since = now
                if (now - offline_since) >= 15.0 or (now - last_face_seen_ts) >= 30.0:
                    self._finish_reg_session(
                        session_id,
                        "error",
                        "Camera is offline. Please check the stream connection and try again.",
                    )
                    return
                self._update_reg_message(session_id, "Waiting for live camera stream...", face_size_px=0)
                time.sleep(0.15)
                continue

            offline_since = None

            if frame is None:
                if (now - last_face_seen_ts) >= 30.0:
                    self._finish_reg_session(
                        session_id,
                        "error",
                        "No face captured for 30 seconds. Please look directly at the camera.",
                    )
                    return
                time.sleep(0.04)
                continue

            reg_zone = {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0} if use_full_frame else self.get_register_zone()
            if reg_zone is None:
                self._finish_reg_session(
                    session_id,
                    "error",
                    "Set registration zone first",
                )
                return

            last_fid = fid
            analysis = self._analyze_reg_frame(
                frame,
                person_boxes=person_boxes,
                compute_aligned=True,
                zone_norm=reg_zone,
            )
            with self._reg_preview_lock:
                self._reg_last_analysis_fid = fid
                self._reg_last_analysis = {
                    k: v for k, v in analysis.items() if k not in ("aligned", "face_row")
                }

            face_px = int(analysis["face_size_px"])
            if analysis["face_box"] is not None:
                last_face_seen_ts = now

            if not analysis["sample_ok"]:
                self._update_reg_message(session_id, analysis["message"], face_size_px=face_px)
            elif (now - last_accept_ts) < 0.4:
                self._update_reg_message(session_id, f"Hold steady ({face_px} px)", face_size_px=face_px)
            else:
                aligned = analysis["aligned"]
                lap_var = float(analysis["lap_var"])
                with self._reg_det_lock:
                    feat = recognizer.feature(aligned)

                count += 1
                update_prof = lap_var > best_sharpness
                if update_prof:
                    best_sharpness = lap_var
                saved = self.registry.add_registered_sample(
                    name=name,
                    aligned_bgr=aligned,
                    embedding=feat,
                    sharpness=lap_var,
                    sample_index=count,
                    update_profile=update_prof,
                )
                last_accept_ts = time.monotonic()

                with self._reg_lock:
                    if self._reg_session_seq != session_id or cancel_ev.is_set():
                        return
                    self._reg_state["count"] = count
                    self._reg_state["face_size_px"] = face_px
                    self._reg_state["thumbnails"].append(saved["photo_url"])
                    self._reg_state["message"] = f"Captured {count} / {target} ({face_px} px)"

                if count >= target:
                    self._finish_reg_session(
                        session_id,
                        "done",
                        f"Registered successfully, {target} photos saved",
                    )
                    return

            if (time.monotonic() - last_face_seen_ts) >= 30.0:
                self._finish_reg_session(
                    session_id,
                    "error",
                    "No valid face seen for 30 seconds. Registration stopped.",
                )
                return

            time.sleep(0.03)

        if cancel_ev.is_set():
            self._finish_reg_session(session_id, "cancelled", "Registration cancelled.")
