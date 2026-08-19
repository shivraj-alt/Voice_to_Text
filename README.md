# Real-Time Speech-to-Text + Medical JSON Extraction

A production-quality, browser-based real-time speech-to-text application, with a
"Generate JSON" step that feeds the transcript into a medical text extractor and
returns structured JSON.

- **Backend** (`backend/`, port 8000): single FastAPI process serving both pipelines —
  WebSocket/REST speech-to-text (Faster-Whisper Small, DeepFilterNet2, Silero VAD)
  and `/extract` for medical JSON extraction (Qwen2.5-3B-Instruct, 4-bit quantized
  on GPU / float32 fallback on CPU). Both models load at startup.
- **Frontend**: React + TypeScript + Vite, raw PCM streaming via AudioWorklet. Below
  the transcript (live mic and file upload tabs) is a "Generate JSON" button that
  calls `/extract` and renders the structured JSON.

---

## 1. One design decision, disclosed up front

The original spec described `MediaRecorder → 250ms chunks`. This implementation instead
captures **raw PCM audio via the Web Audio API's `AudioWorklet`**, still delivered to the
server in ~250ms chunks. Reason: `MediaRecorder` emits compressed Opus/WebM container
fragments that are not independently decodable mid-stream and add encoder latency —
that fights directly against low-latency streaming and clean, VAD-alignable chunk
boundaries. Raw PCM via `AudioWorklet` is the standard technique production real-time
ASR systems use. Everything downstream (250ms chunking, overlap, WebSocket streaming,
partial/final transcript events) works exactly as specified.

**On accuracy**: no ASR system, including this one, is 100% accurate on all audio.
This pipeline is built to *maximize* accuracy (denoising, VAD-gated inference, overlap
to avoid word-clipping, beam search on finalized segments) but word-error-rate will
still depend on your microphone, accent, background noise, and domain vocabulary.

---

## 2. Requirements

- Python 3.11
- Node.js 18+
- `ffmpeg` installed and on `PATH` (used to decode uploaded audio files)
- **Optional but strongly recommended**: an NVIDIA GPU with CUDA + cuDNN for real-time
  low-latency performance. CPU works (int8 quantized) but partial-transcript latency
  will be noticeably higher.

## 3. Backend setup (one process, both pipelines)

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: for GPU inference, install a CUDA-matching torch build first, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cu121
# then `pip install -r requirements.txt` again (it will skip the already-satisfied torch).

uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On first startup:
- Whisper Small is downloaded automatically via Hugging Face Hub and cached under
  `~/.cache/stt-app/models` (configurable via `STT_MODEL_CACHE_DIR`).
- Silero VAD and DeepFilterNet2 weights are downloaded and cached by their respective
  libraries on first use.
- Qwen2.5-3B-Instruct (~6GB) downloads and caches via Hugging Face Hub (no token
  required, public model) for the `/extract` endpoint. Uses 4-bit quantization if a
  CUDA GPU is present, otherwise falls back to a slower full-precision CPU load.
- The server logs which device (`cuda` or `cpu`) each model landed on. If Whisper or
  Silero VAD fail to load, the server **exits immediately with a clear error** rather
  than starting in a broken state. If DeepFilterNet2 or the extraction model fail to
  load, the server logs a warning and continues without that feature (denoising off,
  or `/extract` returning 500) rather than failing hard.

Check `http://localhost:8000/health` (STT) and `http://localhost:8000/extract-health`
(extraction) for live status.

## 4. Frontend setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The Vite dev server proxies `/api`, `/health`, `/ws`,
and `/extract-api` all to the backend on port 8000 (see `vite.config.ts`) — no CORS
configuration needed in development.

For production, `npm run build` outputs static files in `frontend/dist/`; serve them
from any static host or behind the same reverse proxy as the backend.

## 5. Configuration

All backend settings are environment-variable overridable with an `STT_` prefix (see
`backend/app/config.py`), e.g.:

```bash
export STT_WHISPER_DEVICE=cpu          # force CPU even if a GPU is present
export STT_VAD_MIN_SILENCE_MS=800      # wait longer before finalizing a segment
export STT_ENABLE_DENOISING=false      # disable DeepFilterNet2
```

## 6. Architecture

```
backend/app/
  domain/          entities, enums, protocol/event types — no framework deps
  infrastructure/  Whisper (CTranslate2), Silero VAD, DeepFilterNet2 — model singletons
  medical_extraction/  extractor.py, model.py (Qwen2.5-3B), schemas.py, routes.py (/extract)
  application/      streaming_service.py   per-session pipeline orchestration
                     transcription_service.py  file upload orchestration
                     session_manager.py     active-session registry
  presentation/    websocket_routes.py (live protocol), rest_routes.py (upload/health)
  utils/           audio_utils.py (resampling/decoding), logger.py
  config.py        all tunables in one place
  main.py          FastAPI app + eager startup model loading

frontend/src/
  services/        audioRecorder.ts (AudioWorklet capture), websocketClient.ts (protocol + reconnect)
  hooks/           useWebSocketAudio.ts — single hook owning all live-session state
  components/      Recorder, MicSelector, TranscriptPanel, UploadPanel, ConnectionStatus, ErrorToast
  public/pcm-worklet-processor.js   real-time audio thread PCM chunker
```

### Audio pipeline (live)

```
mic → AudioWorklet (250ms PCM frames) → WebSocket (binary)
   → resample to 16kHz → DeepFilterNet2 → Silero VAD
   → overlap buffer → Whisper Small (greedy partial / beam-search final)
   → partial/final transcript events → WebSocket (JSON) → React UI
```

### WebSocket protocol

```
Client → Server   {"type":"init","sample_rate":48000}   (required first message)
Client → Server   <binary Int16LE PCM chunk>
Client → Server   {"type":"ping"} | {"type":"stop"}

Server → Client   {"type":"ready", "device": "cuda"|"cpu", ...}
Server → Client   {"type":"partial", "text": "..."}
Server → Client   {"type":"final", "text": "...", "start_ms":.., "end_ms":.., "confidence":..}
Server → Client   {"type":"vad_status", "speaking": true|false}
Server → Client   {"type":"error", "message": "..."}
Server → Client   {"type":"pong"}
```

The frontend reconnects automatically with exponential backoff (capped at 8s) on any
unexpected disconnect, and sends a heartbeat ping every 15s.

## 7. Error handling coverage

| Scenario | Behavior |
|---|---|
| Microphone permission denied | Toast with a clear, actionable message; recording never starts |
| No microphone found | Same as above, distinct message |
| Model fails to load at startup | Server exits with a clear log; nothing starts in a broken state |
| GPU unavailable | Automatic fallback to CPU (int8), logged clearly |
| DeepFilterNet2 fails to load | Warning logged; pipeline continues without denoising |
| WebSocket disconnects mid-session | Auto-reconnect with backoff; UI shows connection status |
| Unsupported upload format | 400 response with the list of allowed extensions |
| Corrupt/undecodable audio file | ffmpeg error is caught and surfaced as a clean message |
| Upload exceeds size limit | 400 response before the full file is buffered to disk |

## 8. Testing this yourself

- `backend/app/*.py` all import-clean and are syntax-verified.
- `frontend`: `npm run build` and `npx tsc -b` both pass with zero errors/warnings.
- Full end-to-end verification (real mic audio → real transcript) requires your local
  browser + microphone + the model weights, which can't be exercised in the sandbox
  this code was authored in — run the app locally per the steps above to verify audio
  quality and latency on your own hardware.
