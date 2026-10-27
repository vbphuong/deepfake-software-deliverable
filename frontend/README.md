# Deepfake Detection — Frontend

Next.js 14 frontend for the respiratory-speech synchrony deepfake detector.

## Prerequisites

| Tool | Version |
|------|---------|
| Node.js | 18+ |
| npm / pnpm / yarn | any |

## Setup

```bash
cd deepfake-detection/frontend
npm install
```

## Running (development)

Make sure the backend is running first on port 8000, then:

```bash
npm run dev
```

Open **http://localhost:3000** in your browser.

## Building for production

```bash
npm run build
npm start
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend URL |

Edit `frontend/.env.local` to change the backend URL.

## Features

- Drag-and-drop video upload (MP4, MOV, AVI, MKV, WebM)
- Live upload progress bar
- Processing indicator while the backend runs inference
- Result card with:
  - REAL / DEEPFAKE label with colour coding
  - Deepfake score gauge (0 = real, 100 = deepfake)
  - Confidence bar
  - Segments analysed, duration
  - Warning messages (e.g., video too short)
  - Score interpretation guide
- Error handling with retry

## Project structure

```
frontend/
  app/
    globals.css      Global styles + Tailwind base
    layout.tsx       Root layout with metadata
    page.tsx         Main page (state machine: idle → uploading → processing → done/error)
  components/
    VideoUploader.tsx  Drag-and-drop uploader with video preview
    ResultCard.tsx     Detection result display
    ProgressBar.tsx    Upload/processing indicator
  lib/
    api.ts           XHR-based API client with progress tracking
```
