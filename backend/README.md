# Deepfake Detection — Backend

FastAPI backend for respiratory-speech synchrony deepfake detection.

## Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.11+ |
| ffmpeg | any recent |
| ffprobe | bundled with ffmpeg |

## Setup

### 1. Create and activate a virtual environment

```bash
cd deepfake-detection/backend
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install the `respsync` package

```bash
# From the project root
pip install -e Multimodal-Deepfake/
```

> [!IMPORTANT]
> The `respsync` package must be importable. If the above command does not
> work, check `Multimodal-Deepfake/pyproject.toml` for the correct install
> path.

### 4. Verify checkpoints exist

```
checkpoint/ssl_pose_sym/best_model.pt
checkpoint/ssl_pose_sym/config.json
checkpoint/mil_M-mean/best_model.pt
checkpoint/mil_M-mean/config.json
```

## Running

```bash
./run.sh
```

Or manually:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at **http://localhost:8000**.
Interactive docs: **http://localhost:8000/docs**

## API Reference

### `GET /api/health`

Returns model load status.

```json
{ "status": "ok", "models_loaded": true }
```

### `POST /api/detect`

Upload a video file (multipart/form-data, field name `file`).

**Accepted formats:** mp4, avi, mov, mkv, webm  
**Maximum size:** 500 MB  
**Maximum processed duration:** 30 s

**Response:**

```json
{
  "score": 0.87,
  "label": "DEEPFAKE",
  "confidence": 0.87,
  "duration_s": 15.3,
  "warning": null,
  "segments_analyzed": 12
}
```

`score` ranges from 0 (definitely real) to 1 (definitely deepfake).

## Potential Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: respsync` | Run `pip install -e Multimodal-Deepfake/` |
| `ffmpeg not found` | Install ffmpeg via `brew install ffmpeg` |
| `mediapipe` import error | Install via `pip install mediapipe==0.10.14`; detector falls back to default boxes |
| CUDA OOM | Detection runs on CPU by default; CUDA is used only when available |
| Video shorter than 10 s | A warning is returned; detection still runs |
