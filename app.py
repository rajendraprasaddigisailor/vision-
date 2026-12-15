from __future__ import annotations

import argparse
import asyncio
import os
import re
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from detector import FaceEngine, FaceRegistry, PersonDetector
from stream_manager import CameraPipeline, DEFAULT_RTSP_URL
from telegram_notifier import TelegramNotifier


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REGISTERED_FACES_DIR = BASE_DIR / "registered_faces"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=False)

PERSON_ONNX_PATH = Path(os.environ.get("PERSON_MODEL_PATH", str(BASE_DIR / "rfdetr-small (1).onnx")))
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"


def _create_pipeline(
    initial_source: str = DEFAULT_RTSP_URL,
) -> tuple[FaceRegistry, TelegramNotifier, CameraPipeline]:
    telegram_notifier = TelegramNotifier(env_path=ENV_PATH)
    person_detector = PersonDetector(PERSON_ONNX_PATH)
    face_engine = FaceEngine(YUNET_PATH, SFACE_PATH)
    registry = FaceRegistry(DATA_DIR, face_engine, registered_faces_dir=REGISTERED_FACES_DIR)
    pipeline = CameraPipeline(
        person_detector=person_detector,
        face_engine=face_engine,
        registry=registry,
        data_dir=DATA_DIR,
        source=initial_source,
        telegram_notifier=telegram_notifier,
    )
    return registry, telegram_notifier, pipeline


INITIAL_SOURCE = os.environ.get("PERSON_CAM_SOURCE", DEFAULT_RTSP_URL)
registry, telegram_notifier, pipeline = _create_pipeline(INITIAL_SOURCE)


@asynccontextmanager
async def lifespan(_: FastAPI):
    telegram_notifier.start()
    threading.Thread(target=telegram_notifier.check_connection, daemon=True, name="TelegramGetMe").start()
    pipeline.start()
    try:
        yield
    finally:
        pipeline.stop()
        telegram_notifier.stop()


app = FastAPI(title="RTSP Person Detection & Face Access Control", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class StreamSourceRequest(BaseModel):
    source: str = Field(..., min_length=1)


class ThresholdsRequest(BaseModel):
    person_conf_threshold: float | None = None
    face_match_threshold: float | None = None
    debug_recognition: bool | None = None
    debug_overlay: bool | None = None
    debug_identity_log: bool | None = None
    alert_repeat_seconds: float | None = None
    unverified_to_unauth_seconds: float | None = None


class TelegramSettingsRequest(BaseModel):
    enabled: bool | None = None
    repeat_seconds: int | None = None
    notify_left: bool | None = None


class TelegramEnabledRequest(BaseModel):
    enabled: bool


class ZoneSettingsRequest(BaseModel):
    zone_polygon: str | list[Any] | None = None


class RegisterFaceRequest(BaseModel):
    capture_id: str = Field(..., min_length=1)
    face_index: int = Field(0, ge=0)
    name: str = Field("", max_length=120)
    person_id: str | None = None


class RegisterStartRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    use_full_frame: bool | None = None


class ManualConfirmRequest(BaseModel):
    person_id: str = Field(..., min_length=1, max_length=120)


class RegisterPreviewConfigRequest(BaseModel):
    zoom: float | None = Field(None, ge=1.0, le=4.0)
    auto_follow: bool | None = None
    modal_open: bool | None = None
    show_zone: bool | None = None
    use_full_frame: bool | None = None


class RegisterUploadBatchRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    images: list[str] = Field(..., min_length=3, max_length=10)


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    return StreamingResponse(
        pipeline.generate_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    return pipeline.get_status()


@app.post("/api/stream/source")
def update_stream_source(payload: StreamSourceRequest) -> dict[str, Any]:
    try:
        masked = pipeline.set_source(payload.source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "source": pipeline.source, "masked_source": masked}


@app.post("/api/stream/reconnect")
def reconnect_stream() -> dict[str, Any]:
    status = pipeline.reconnect()
    return {"ok": True, **status}


@app.post("/api/settings/thresholds")
def update_thresholds(payload: ThresholdsRequest) -> dict[str, Any]:
    pipeline.set_thresholds(
        person_conf=payload.person_conf_threshold,
        face_match=payload.face_match_threshold,
        debug_recognition=payload.debug_recognition,
        debug_overlay=payload.debug_overlay,
        debug_identity_log=payload.debug_identity_log,
        alert_repeat_seconds=payload.alert_repeat_seconds,
        unverified_to_unauth_seconds=payload.unverified_to_unauth_seconds,
    )
    return {
        "ok": True,
        "person_conf_threshold": pipeline.person_conf_threshold,
        "face_match_threshold": pipeline.face_match_threshold,
        "debug_recognition": pipeline.debug_recognition,
        "debug_overlay": pipeline.debug_overlay,
        "debug_identity_log": pipeline.debug_identity_log,
        "alert_repeat_seconds": int(round(pipeline.alert_repeat_seconds)),
        "unverified_to_unauth_seconds": int(round(pipeline.unverified_to_unauth_seconds)),
    }


@app.get("/api/telegram/enabled")
def get_telegram_enabled() -> dict[str, Any]:
    return {
        "enabled": pipeline.get_telegram_enabled(),
        "telegram": telegram_notifier.get_status(),
    }


@app.post("/api/telegram/enabled")
def set_telegram_enabled(payload: TelegramEnabledRequest) -> dict[str, Any]:
    tg = pipeline.set_telegram_settings(enabled=payload.enabled)
    return {
        "ok": True,
        "enabled": bool(tg.get("enabled", payload.enabled)),
        "telegram": tg,
    }


@app.post("/api/settings/telegram")
def update_telegram_settings(payload: TelegramSettingsRequest) -> dict[str, Any]:
    tg = pipeline.set_telegram_settings(
        enabled=payload.enabled,
        repeat_seconds=payload.repeat_seconds,
        notify_left=payload.notify_left,
    )
    return {"ok": True, "telegram": tg}


@app.post("/api/test_telegram")
@app.post("/api/settings/telegram/test")
async def test_telegram_alert() -> dict[str, Any]:
    ok, msg = await asyncio.to_thread(telegram_notifier.send_test)
    status = telegram_notifier.get_status()
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg, "telegram": status}


@app.post("/api/settings/zone")
def update_zone_settings(payload: ZoneSettingsRequest) -> dict[str, Any]:
    try:
        zone_raw = pipeline.set_zone_polygon(payload.zone_polygon)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "zone_polygon": zone_raw}


@app.get("/api/persons")
def list_persons() -> dict[str, Any]:
    return {"persons": registry.list_persons()}


@app.delete("/api/persons/{person_id}")
def delete_person(person_id: str) -> dict[str, Any]:
    removed = registry.delete_person(person_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Person not found.")
    return {"ok": True}


@app.post("/api/faces/capture-live")
def capture_live_faces() -> dict[str, Any]:
    try:
        return pipeline.capture_live_faces()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/faces/detect-upload")
async def detect_upload_faces(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image upload.")
    try:
        return await asyncio.to_thread(pipeline.detect_uploaded_faces, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/faces/register")
def register_face(payload: RegisterFaceRequest) -> dict[str, Any]:
    try:
        person = pipeline.register_from_capture(
            capture_id=payload.capture_id,
            face_index=payload.face_index,
            name=payload.name,
            person_id=payload.person_id,
        )
        return {"ok": True, "person": person}
    except (KeyError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/faces/{filename}")
def get_face_thumbnail(filename: str) -> FileResponse:
    safe_name = os.path.basename(filename)
    path = registry.faces_dir / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Face image not found.")
    return FileResponse(path)


@app.post("/api/register/start")
def start_auto_register(payload: RegisterStartRequest) -> dict[str, Any]:
    try:
        return pipeline.start_auto_register(
            payload.name,
            target=30,
            use_full_frame=payload.use_full_frame,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/register/status")
def get_auto_register_status() -> dict[str, Any]:
    return pipeline.get_auto_register_status()


@app.get("/api/register/zone")
def get_register_zone() -> dict[str, Any]:
    return {"ok": True, "register_zone": pipeline.get_register_zone()}


@app.post("/api/register/zone")
def set_register_zone(payload: Any = Body(default=None)) -> dict[str, Any]:
    try:
        zone = pipeline.set_register_zone(payload)
        return {"ok": True, "register_zone": zone}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/register/preview")
def get_register_preview(
    zoom: float | None = None,
    follow: int | None = None,
    snapshot: int = 0,
    full: int = 0,
    full_view: int | None = None,
):
    auto_follow = None if follow is None else bool(follow)
    use_full_frame = None if full_view is None else bool(full_view)
    if snapshot:
        jpg = (
            pipeline.render_register_full_snapshot_jpeg()
            if full
            else pipeline.render_register_preview_jpeg(
                zoom=zoom,
                auto_follow=auto_follow,
                use_full_frame=use_full_frame,
            )
        )
        if not jpg:
            raise HTTPException(status_code=503, detail="Preview frame unavailable.")
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )
    return StreamingResponse(
        pipeline.generate_register_preview_mjpeg(
            zoom=zoom,
            auto_follow=auto_follow,
            use_full_frame=use_full_frame,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.post("/api/register/preview-config")
def update_register_preview_config(payload: RegisterPreviewConfigRequest) -> dict[str, Any]:
    cfg = pipeline.set_register_preview_config(
        zoom=payload.zoom,
        auto_follow=payload.auto_follow,
        modal_open=payload.modal_open,
        show_zone=payload.show_zone,
        use_full_frame=payload.use_full_frame,
    )
    return {"ok": True, **cfg}


@app.post("/api/register/cancel")
def cancel_auto_register() -> dict[str, Any]:
    return pipeline.cancel_auto_register()


@app.post("/api/register/upload-batch")
async def register_upload_batch(payload: RegisterUploadBatchRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(pipeline.register_uploaded_batch, payload.name, payload.images)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_safe_segment(segment: str, pattern: str, label: str) -> str:
    if not re.fullmatch(pattern, segment) or ".." in segment:
        raise HTTPException(status_code=403, detail=f"Invalid {label}.")
    return segment


@app.get("/registered_faces/{name}/{filename}")
def get_registered_face_photo(name: str, filename: str) -> FileResponse:
    safe_dir = _validate_safe_segment(name, r"[A-Za-z0-9_-]+", "folder name")
    safe_file = _validate_safe_segment(filename, r"[A-Za-z0-9_.-]+", "filename")
    if not safe_file.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(status_code=403, detail="Unsupported file type.")

    root_dir = registry.registered_faces_dir.resolve()
    person_dir = (root_dir / safe_dir).resolve()
    if not person_dir.is_relative_to(root_dir) or person_dir == root_dir:
        raise HTTPException(status_code=403, detail="Access denied.")

    target = (person_dir / safe_file).resolve()
    if not target.is_relative_to(person_dir) or not target.is_file():
        raise HTTPException(status_code=404, detail="Photo not found.")
    return FileResponse(target, headers={"Cache-Control": "no-cache"})


@app.get("/api/people/{name}/photos")
def list_person_photos(name: str) -> dict[str, Any]:
    try:
        return registry.list_person_photos(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/people/{name}/photos/{filename}")
def delete_person_photo(name: str, filename: str) -> dict[str, Any]:
    safe_file = _validate_safe_segment(filename, r"[A-Za-z0-9_.-]+", "filename")
    try:
        return registry.delete_person_photo(name, safe_file)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/alerts/{filename}")
def get_alert_image(filename: str) -> FileResponse:
    safe_file = _validate_safe_segment(filename, r"[A-Za-z0-9_.-]+", "filename")
    if not safe_file.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(status_code=403, detail="Unsupported file type.")
    alerts_root = pipeline.alerts_dir.resolve()
    target = (alerts_root / safe_file).resolve()
    if not target.is_relative_to(alerts_root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Alert image not found.")
    return FileResponse(target, headers={"Cache-Control": "no-cache"})


@app.get("/api/events")
def list_events(filter: str = "unauthorized") -> dict[str, Any]:
    return {"events": pipeline.get_events(filter_status=filter)}


@app.delete("/api/events")
def clear_events() -> dict[str, Any]:
    pipeline.clear_events()
    return {"ok": True}


@app.post("/api/tracks/{track_id}/manual_confirm")
def manual_confirm_track(track_id: int, payload: ManualConfirmRequest) -> dict[str, Any]:
    try:
        return pipeline.manual_confirm_track(track_id=track_id, person_id=payload.person_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _open_browser_later(url: str) -> None:
    time.sleep(1.2)
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="RTSP Person Detection & Face Access Control UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
