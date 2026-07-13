"""
Safe City Vision — web POC server.

Upload a traffic video, run ANPR detection in the background, and stream
progress back to the browser.

Usage (from project root):
    uvicorn src.server:app --reload --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import shutil
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from anpr import AnprEngine, run  # noqa: E402
from database import SightingsDB  # noqa: E402

UPLOAD_DIR = ROOT / "uploads"
OUTPUT_DIR = ROOT / "output"
DATA_DIR = ROOT / "data"
WEIGHTS = ROOT / "models" / "license_plate_yolo11.pt"
FRONTEND_DIR = ROOT / "frontend"
DB_PATH = DATA_DIR / "sightings.db"

# Speed-tuned defaults for the web POC (tune in anpr.py CLI for max quality).
DETECT_EVERY = 2       # run YOLO every 2nd frame
OCR_EVERY = 6          # OCR every 6th frame
IMGSZ = 480            # smaller inference = faster
MAX_OCR_PER_FRAME = 2  # cap slow EasyOCR calls per OCR frame
PREVIEW_MAX_WIDTH = 960
PREVIEW_JPEG_QUALITY = 72

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_DIRECTIONS = {"departing", "arriving", "passing"}

_engine: AnprEngine | None = None
_engine_lock = threading.Lock()
_db = SightingsDB(DB_PATH)
_sighting_throttle: dict[tuple[str, str], int] = {}


class LiveFrameBuffer:
    """Thread-safe store for the latest annotated preview frame."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.frame_num: int = 0

    def push(self, jpeg: bytes, frame_num: int) -> None:
        with self._lock:
            self.jpeg = jpeg
            self.frame_num = frame_num

    def get(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self.jpeg, self.frame_num


def _encode_preview_frame(frame: np.ndarray) -> bytes:
    """Downscale and JPEG-encode a frame for live browser preview."""
    h, w = frame.shape[:2]
    if w > PREVIEW_MAX_WIDTH:
        scale = PREVIEW_MAX_WIDTH / w
        frame = cv2.resize(
            frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY],
    )
    return buf.tobytes() if ok else b""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _engine
    if WEIGHTS.exists():
        print("[server] Pre-loading models (one-time, speeds up every upload)...")
        _engine = AnprEngine(str(WEIGHTS))
    else:
        print(f"[server] Weights missing at {WEIGHTS} — uploads will fail until fixed.")
    yield
    _engine = None


app = FastAPI(title="Safe City Vision", version="0.1.0", lifespan=lifespan)

_jobs: dict[str, dict] = {}
_live_buffers: dict[str, LiveFrameBuffer] = {}
_jobs_lock = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_job(job_id: str) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _peek_job(job_id: str) -> dict | None:
    with _jobs_lock:
        return _jobs.get(job_id)


def _update_job(job_id: str, **fields) -> None:
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(fields)


def _get_live_buffer(job_id: str) -> LiveFrameBuffer:
    with _jobs_lock:
        if job_id not in _live_buffers:
            _live_buffers[job_id] = LiveFrameBuffer()
        return _live_buffers[job_id]


def _process_video(
    job_id: str,
    source: Path,
    output: Path,
    location_name: str,
    camera_id: str,
    direction: str,
    source_filename: str,
) -> None:
    _update_job(job_id, status="processing", started_at=_utc_now(), error=None)
    live_buffer = _get_live_buffer(job_id)
    _db.start_session(job_id, location_name, camera_id, direction, source_filename)

    def on_progress(data: dict) -> None:
        _update_job(job_id, progress=data)

    def on_frame(frame: np.ndarray, frame_num: int) -> None:
        jpeg = _encode_preview_frame(frame)
        if jpeg:
            live_buffer.push(jpeg, frame_num)

    def on_sighting(data: dict) -> None:
        plate = data["plate_number"]
        frame_num = data["frame_number"]
        key = (job_id, plate)
        last_frame = _sighting_throttle.get(key, 0)
        if last_frame and frame_num - last_frame < 10:
            return
        _sighting_throttle[key] = frame_num
        _db.record_sighting(
            job_id=job_id,
            plate_number=plate,
            location_name=location_name,
            camera_id=camera_id,
            direction=direction,
            source_filename=source_filename,
            frame_number=frame_num,
            video_timestamp_s=data["video_timestamp_s"],
            confidence=data["confidence"],
        )

    try:
        with _engine_lock:
            engine = _engine
        if engine is None:
            raise RuntimeError("Models not loaded. Restart the server after placing weights.")

        summary = run(
            source=str(source),
            weights=str(WEIGHTS),
            out_path=str(output),
            conf=0.35,
            ocr_every=OCR_EVERY,
            no_ocr=False,
            on_progress=on_progress,
            on_frame=on_frame,
            on_sighting=on_sighting,
            engine=engine,
            imgsz=IMGSZ,
            detect_every=DETECT_EVERY,
            max_ocr_per_frame=MAX_OCR_PER_FRAME,
        )
        _db.finish_session(job_id)
        _update_job(
            job_id,
            status="completed",
            finished_at=_utc_now(),
            summary=summary,
            progress={**_get_job(job_id).get("progress", {}), "percent": 100},
        )
    except Exception as exc:  # noqa: BLE001
        _db.finish_session(job_id)
        _update_job(
            job_id,
            status="failed",
            finished_at=_utc_now(),
            error=str(exc),
        )


async def _mjpeg_stream(job_id: str):
    """Yield multipart JPEG frames for live browser preview."""
    buffer = _get_live_buffer(job_id)
    last_sent = -1
    idle_ticks = 0

    while True:
        job = _peek_job(job_id)
        if job is None:
            break

        jpeg, frame_num = buffer.get()
        if jpeg and frame_num != last_sent:
            last_sent = frame_num
            idle_ticks = 0
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
        else:
            idle_ticks += 1

        status = job.get("status")
        if status in ("completed", "failed"):
            # Send the final frame once more, then close the stream.
            if idle_ticks > 6:
                break

        await asyncio.sleep(0.04)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "weights_present": WEIGHTS.exists(),
        "weights_path": str(WEIGHTS),
        "models_loaded": _engine is not None,
        "device": _engine.device_name if _engine else None,
        "speed_profile": {
            "detect_every": DETECT_EVERY,
            "ocr_every": OCR_EVERY,
            "imgsz": IMGSZ,
            "max_ocr_per_frame": MAX_OCR_PER_FRAME,
        },
    }


@app.post("/api/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    location: str = Form(...),
    camera_id: str = Form(""),
    direction: str = Form("departing"),
) -> dict:
    if not WEIGHTS.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Model weights not found at {WEIGHTS}. Run: python src/get_weights.py",
        )

    location_name = location.strip()
    if not location_name:
        raise HTTPException(status_code=400, detail="Location is required.")

    direction = direction.strip().lower()
    if direction not in ALLOWED_DIRECTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Direction must be one of: {', '.join(sorted(ALLOWED_DIRECTIONS))}",
        )

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{suffix}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}",
        )

    job_id = uuid.uuid4().hex[:12]
    source = UPLOAD_DIR / f"{job_id}{suffix}"
    output = OUTPUT_DIR / f"{job_id}_annotated.mp4"

    with source.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    job = {
        "id": job_id,
        "status": "queued",
        "filename": file.filename,
        "location": location_name,
        "camera_id": camera_id.strip(),
        "direction": direction,
        "created_at": _utc_now(),
        "started_at": None,
        "finished_at": None,
        "progress": {"frame": 0, "total": 0, "percent": 0, "plate_hits": 0, "unique_plates": [], "fps": 0},
        "summary": None,
        "error": None,
    }
    with _jobs_lock:
        _jobs[job_id] = job
        _live_buffers[job_id] = LiveFrameBuffer()

    background_tasks.add_task(
        _process_video,
        job_id,
        source,
        output,
        location_name,
        camera_id.strip(),
        direction,
        file.filename or "unknown",
    )
    return {
        "job_id": job_id,
        "filename": file.filename,
        "location": location_name,
        "direction": direction,
    }


@app.get("/api/police/sightings")
def police_search_sightings(
    plate: str | None = Query(None, description="Partial or full plate number"),
    location: str | None = Query(None, description="Location name filter"),
    direction: str | None = Query(None, description="departing, arriving, or passing"),
    from_time: str | None = Query(None, alias="from", description="ISO start time"),
    to_time: str | None = Query(None, alias="to", description="ISO end time"),
    limit: int = Query(200, ge=1, le=500),
) -> dict:
    rows = _db.search_sightings(
        plate=plate,
        location=location,
        direction=direction,
        from_time=from_time,
        to_time=to_time,
        limit=limit,
    )
    return {"count": len(rows), "sightings": rows}


@app.get("/api/police/stats")
def police_stats() -> dict:
    return _db.get_stats()


@app.get("/api/police/locations")
def police_locations() -> dict:
    return {"locations": _db.list_locations()}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    return _get_job(job_id)


@app.get("/api/jobs/{job_id}/stream")
async def job_stream(job_id: str) -> StreamingResponse:
    """MJPEG stream of annotated frames as they are processed."""
    _get_job(job_id)
    return StreamingResponse(
        _mjpeg_stream(job_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str) -> FileResponse:
    job = _get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Video not ready yet")

    path = OUTPUT_DIR / f"{job_id}_annotated.mp4"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output file missing")

    return FileResponse(path, media_type="video/mp4", filename=f"safe-city-{job_id}.mp4")


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
