from __future__ import annotations

import logging
import os
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv


logger = logging.getLogger("sentinelops.telegram")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _redact(text: str, token: str, chat_id: str) -> str:
    cleaned = str(text)
    if token:
        cleaned = cleaned.replace(token, "***")
    if chat_id:
        cleaned = cleaned.replace(chat_id, "***")
    cleaned = re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot***", cleaned)
    return cleaned


class TelegramNotifier:
    """Background-queued Telegram photo & message sender with HTTP 429 retry."""

    def __init__(
        self,
        env_path: str | Path,
        enabled: bool = True,
        repeat_seconds: int | None = None,
        notify_left: bool = False,
        send_crop: bool | None = None,
        request_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.env_path = Path(env_path)
        env_loaded = load_dotenv(dotenv_path=self.env_path, override=False)
        if self.env_path.exists():
            logger.info("Loaded .env file from %s (loaded=%s)", self.env_path, env_loaded)
        else:
            logger.info(".env file not found at %s; reading process environment", self.env_path)

        self._token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self._chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        self._configured = bool(self._token and self._chat_id)
        self._request = request_fn or requests.request

        env_cooldown_raw = os.environ.get("TELEGRAM_COOLDOWN", "").strip()
        try:
            env_cooldown = int(env_cooldown_raw) if env_cooldown_raw else 30
        except ValueError:
            env_cooldown = 30
        effective_cooldown = repeat_seconds if repeat_seconds is not None else env_cooldown

        if send_crop is None:
            raw_send_crop = os.environ.get("TELEGRAM_SEND_CROP", "0").strip().lower()
            effective_send_crop = raw_send_crop in {"1", "true", "yes", "on"}
        else:
            effective_send_crop = bool(send_crop)

        self._enabled = bool(enabled)
        self.repeat_seconds = max(5, int(effective_cooldown))
        self.notify_left = bool(notify_left)
        self.send_crop = effective_send_crop

        self._lock = threading.RLock()
        self._status = "not_configured" if not self._configured else "checking"
        self._bot_username = ""
        self._last_error = ""
        self._sent_count = 0
        self._last_alert_time = ""

        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=40)
        self._running = False
        self._worker: threading.Thread | None = None

    @property
    def is_configured(self) -> bool:
        return self._configured

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="TelegramWorker")
        self._worker.start()

    def stop(self) -> None:
        self._running = False
        try:
            self._queue.put_nowait({"type": "_stop"})
        except queue.Full:
            pass

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        with self._lock:
            self._enabled = bool(value)

    def drain_queue(self) -> int:
        dropped = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item.get("type") == "_stop":
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    pass
                self._queue.task_done()
                break
            dropped += 1
            self._queue.task_done()
        if dropped > 0:
            logger.info("Telegram paused, dropped %d pending alert(s) from queue", dropped)
        return dropped

    def configure(
        self,
        enabled: bool | None = None,
        repeat_seconds: int | None = None,
        notify_left: bool | None = None,
    ) -> None:
        should_drain = False
        with self._lock:
            if enabled is not None:
                self._enabled = bool(enabled)
                if not self._enabled:
                    should_drain = True
            if repeat_seconds is not None:
                self.repeat_seconds = max(5, int(repeat_seconds))
            if notify_left is not None:
                self.notify_left = bool(notify_left)
        if should_drain:
            self.drain_queue()

    def _api_call(
        self,
        http_method: str,
        tg_method: str,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        timeout: int = 15,
    ) -> tuple[bool, dict[str, Any] | None, int | None, str]:
        if not self._configured:
            return False, None, None, "Telegram bot token or chat ID not configured in .env"

        url = f"https://api.telegram.org/bot{self._token}/{tg_method}"
        try:
            resp = self._request(http_method, url, data=data, files=files, timeout=timeout)
            status_code = int(getattr(resp, "status_code", 0))
            try:
                body = resp.json()
            except Exception:
                body = {}

            if status_code == 429:
                retry_after = int((body.get("parameters") or {}).get("retry_after") or 5)
                desc = str(body.get("description") or "Too Many Requests")
                return False, {"retry_after": retry_after}, 429, _redact(desc, self._token, self._chat_id)

            if status_code >= 400 or not body.get("ok", False):
                desc = str(body.get("description") or getattr(resp, "text", "") or f"HTTP {status_code}")
                return False, body, status_code, _redact(desc, self._token, self._chat_id)

            return True, body, status_code, ""
        except Exception as exc:
            return False, None, None, _redact(str(exc), self._token, self._chat_id)

    def check_connection(self) -> dict[str, Any]:
        if not self._configured:
            with self._lock:
                self._status = "not_configured"
                self._last_error = ""
            logger.info("Telegram: not configured")
            return self.get_status()

        ok, body, code, err = self._api_call("GET", "getMe", timeout=15)
        with self._lock:
            if ok and body:
                username = str((body.get("result") or {}).get("username") or "bot")
                self._status = "connected"
                self._bot_username = username
                self._last_error = ""
                logger.info("Telegram: OK (@%s)", username)
            else:
                self._status = "error"
                self._last_error = f"HTTP {code}: {err}" if code else err
                logger.error("Telegram getMe failed: %s", self._last_error)
        return self.get_status()

    def enqueue_photo(
        self,
        jpg_bytes: bytes,
        caption: str = "",
        capture_dt: datetime | None = None,
        capture_mono_ts: float | None = None,
        camera_label: str = "",
        crop_jpg: bytes | None = None,
    ) -> bool:
        if not self._configured:
            return False
        if not self.enabled:
            logger.info("Telegram paused, alert not sent")
            return False
        item = {
            "type": "photo",
            "jpg": jpg_bytes,
            "caption": caption,
            "capture_dt": capture_dt or datetime.now(),
            "capture_mono_ts": capture_mono_ts if capture_mono_ts is not None else time.monotonic(),
            "camera_label": camera_label,
            "crop_jpg": crop_jpg,
        }
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            logger.warning("Telegram alert queue full; dropping oldest alert frame")
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
                return True
            except queue.Full:
                return False

    def enqueue_message(self, text: str) -> bool:
        if not self._configured:
            return False
        if not self.enabled:
            logger.info("Telegram paused, alert not sent")
            return False
        try:
            self._queue.put_nowait({"type": "message", "text": text})
            return True
        except queue.Full:
            return False

    def send_test(self) -> tuple[bool, str]:
        if not self._configured:
            return False, "Telegram not configured in .env"
        is_enabled = self.enabled
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        paused_note = " (alerts currently PAUSED)" if not is_enabled else ""
        text = f"✅ SentinelOps Manual Test Telegram ({now_str}){paused_note} — sent manually from Settings."
        ok, _, code, err = self._api_call(
            "POST",
            "sendMessage",
            data={"chat_id": self._chat_id, "text": text},
            timeout=15,
        )
        with self._lock:
            if ok:
                self._status = "connected"
                self._last_error = ""
                self._sent_count += 1
                self._last_alert_time = datetime.now().strftime("%H:%M:%S")
                if is_enabled:
                    return True, "Manual test Telegram sent successfully"
                return True, "Manual test Telegram sent (automatic alerts remain PAUSED)"
            self._status = "error"
            self._last_error = f"HTTP {code}: {err}" if code else err
            logger.error("Telegram test send failed: %s", self._last_error)
            return False, self._last_error

    def _build_photo_caption(self, item: dict[str, Any]) -> str:
        cap_dt: datetime = item.get("capture_dt") or datetime.now()
        cap_mono: float = float(item.get("capture_mono_ts") or time.monotonic())
        sent_dt = datetime.now()
        delay_s = max(0.0, time.monotonic() - cap_mono)
        delay_ms = int(round(delay_s * 1000))
        cam = item.get("camera_label") or "Camera"
        header = item.get("caption") or f"🚨 UNAUTHORIZED PERSON DETECTED, {cap_dt.strftime('%Y-%m-%d')}, {cap_dt.strftime('%H:%M:%S')}, {cam}"
        return (
            f"{header}\n"
            f"Capture Date: {cap_dt.strftime('%Y-%m-%d')}\n"
            f"Capture Time: {cap_dt.strftime('%H:%M:%S.%f')[:-3]}\n"
            f"Telegram Sent Time: {sent_dt.strftime('%H:%M:%S.%f')[:-3]}\n"
            f"Alert Processing Delay: {delay_s:.2f}s ({delay_ms} ms)"
        )

    def _send_with_retry(self, item: dict[str, Any]) -> None:
        item_type = item.get("type")
        if not self.enabled:
            logger.info("Telegram paused, alert not sent")
            self.drain_queue()
            return
        if item_type == "photo":
            caption = self._build_photo_caption(item)
            ok, code, err = self._send_call_with_retry(
                "sendPhoto",
                data={"chat_id": self._chat_id, "caption": caption},
                files={"photo": ("unauthorized.jpg", item["jpg"], "image/jpeg")},
            )
            if ok:
                with self._lock:
                    self._status = "connected"
                    self._last_error = ""
                    self._sent_count += 1
                    self._last_alert_time = datetime.now().strftime("%H:%M:%S")
                crop_jpg = item.get("crop_jpg")
                if self.send_crop and crop_jpg:
                    if not self.enabled:
                        logger.info("Telegram paused, alert not sent")
                        self.drain_queue()
                        return
                    crop_ok, crop_code, crop_err = self._send_call_with_retry(
                        "sendPhoto",
                        data={"chat_id": self._chat_id, "caption": "Person crop"},
                        files={"photo": ("person_crop.jpg", crop_jpg, "image/jpeg")},
                    )
                    if not crop_ok:
                        logger.warning(
                            "Telegram crop photo failed: %s",
                            f"HTTP {crop_code}: {crop_err}" if crop_code else crop_err,
                        )
                return
        elif item_type == "message":
            ok, code, err = self._send_call_with_retry(
                "sendMessage",
                data={"chat_id": self._chat_id, "text": item["text"]},
            )
            if ok:
                with self._lock:
                    self._status = "connected"
                    self._last_error = ""
                    self._sent_count += 1
                    self._last_alert_time = datetime.now().strftime("%H:%M:%S")
                return
        else:
            return

        with self._lock:
            self._status = "error"
            self._last_error = f"HTTP {code}: {err}" if code else err
        logger.error("Telegram send failed: %s", self._last_error)

    def _send_call_with_retry(
        self,
        tg_method: str,
        data: dict[str, Any],
        files: dict[str, Any] | None = None,
    ) -> tuple[bool, int | None, str]:
        for attempt in range(2):
            ok, body, code, err = self._api_call("POST", tg_method, data=data, files=files, timeout=15)
            if ok:
                return True, code, ""
            if code == 429 and attempt == 0 and body:
                retry_after = min(60, max(1, int(body.get("retry_after", 5))))
                logger.warning("Telegram HTTP 429 (%s). Retrying after %ss", err, retry_after)
                time.sleep(retry_after)
                continue
            return False, code, err
        return False, None, "Retry failed"

    def _worker_loop(self) -> None:
        while self._running:
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item.get("type") == "_stop":
                return
            try:
                if not self.enabled:
                    logger.info("Telegram paused, alert not sent")
                    self.drain_queue()
                else:
                    self._send_with_retry(item)
            except Exception as exc:
                safe_err = _redact(str(exc), self._token, self._chat_id)
                logger.error("Telegram worker error: %s", safe_err)
            finally:
                self._queue.task_done()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "configured": self._configured,
                "enabled": self._enabled,
                "status": self._status,
                "bot_username": self._bot_username,
                "last_error": self._last_error,
                "sent_count": self._sent_count,
                "last_alert_time": self._last_alert_time,
                "repeat_seconds": self.repeat_seconds,
                "notify_left": self.notify_left,
                "send_crop": self.send_crop,
            }
