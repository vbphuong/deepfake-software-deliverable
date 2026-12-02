#!/usr/bin/env python3
"""
main.py
-------
FastAPI application for respiratory-speech synchrony deepfake detection.

Endpoints
---------
GET  /            → redirect to /docs
GET  /api/health  → health check
POST /api/detect  → upload a video file and receive a detection result
"""

import logging
import os
import tempfile
import traceback
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

import audio_utils
import inference
import shoulder_detector

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_DURATION_S = 30.0          # Only process first 30 s
MIN_DURATION_S = 10.0          # Warn if shorter
MAX_UPLOAD_MB = 500            # Reject files larger than 500 MB
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ---------------------------------------------------------------------------
# Lifespan — load models once on startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — loading models …")
    try:
        inference.load_models()
        logger.info("Models ready.")
    except Exception as exc:  # noqa: BLE001
        logger.error("Model loading failed: %s", exc)
        logger.error("Full traceback:\n%s", traceback.format_exc())
        # Continue anyway so /api/health can report the failure.
    yield
    logger.info("Shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Deepfake Detection API",
    description=(
        "Detects deepfake videos using respiratory-speech synchrony analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

_extra_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        *_extra_origins,
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_private_network=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------
class DetectResponse(BaseModel):
    score: float
    label: str
    confidence: float
    duration_s: float
    warning: Optional[str]
    segments_analyzed: int


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.get("/api/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        models_loaded=inference._MODEL is not None,
    )


@app.post("/api/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)):
    """
    Upload a video file and receive a deepfake detection result.

    - **file**: Video file (mp4, avi, mov, mkv, webm). Maximum 500 MB.
    """
    # ---- Validate extension ----
    filename = file.filename or "upload.mp4"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported file type '{ext}'. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
        )

    # ---- Save upload to a temp file ----
    video_path: Optional[str] = None
    audio_path: Optional[str] = None

    try:
        tmp_fd, video_path = tempfile.mkstemp(suffix=ext)
        os.close(tmp_fd)

        # Stream upload to disk
        chunk_size = 1024 * 1024  # 1 MB
        total_bytes = 0
        max_bytes = MAX_UPLOAD_MB * 1024 * 1024

        with open(video_path, "wb") as fout:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"File exceeds maximum allowed size of {MAX_UPLOAD_MB} MB."
                        ),
                    )
                fout.write(chunk)

        logger.info("Uploaded %s → %s (%.1f MB)", filename, video_path,
                    total_bytes / 1e6)

        # ---- Get duration ----
        dur_s = audio_utils.get_video_duration(video_path)
        if dur_s <= 0:
            dur_s = MAX_DURATION_S  # best-effort fallback
        effective_dur = min(dur_s, MAX_DURATION_S)

        # ---- Extract audio ----
        try:
            audio_path = audio_utils.extract_audio_to_wav(
                video_path, max_duration_s=effective_dur
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        # ---- Detect shoulder boxes ----
        box_l, box_r = shoulder_detector.detect_shoulder_boxes(video_path)

        # ---- Run inference ----
        if inference._MODEL is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Detection models are not loaded. "
                    "Check server logs for startup errors."
                ),
            )

        try:
            result = inference.detect_video(
                video_path=video_path,
                audio_path=audio_path,
                dur_s=effective_dur,
                box_l=box_l,
                box_r=box_r,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return DetectResponse(
            score=result["score"],
            label=result["label"],
            confidence=result["confidence"],
            duration_s=round(effective_dur, 2),
            warning=result.get("warning"),
            segments_analyzed=result.get("segments_analyzed", 0),
        )

    finally:
        _safe_remove(video_path)
        _safe_remove(audio_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_remove(path: Optional[str]) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError as exc:
            logger.warning("Could not remove temp file %s: %s", path, exc)
