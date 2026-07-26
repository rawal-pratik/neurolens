# NeuroLens

**Predict which parts of your brain respond to a piece of text, audio, or video — and watch it happen on a rotating 3D cortical surface.**

NeuroLens takes a sentence, an audio clip, or a video file, predicts the resulting pattern of brain activity across ~20K cortical vertices, and renders it live on an interactive 3D brain mesh. A built-in LLM narrator then explains *why* your brain would respond that way, in plain language. It's not a real brain scan — it's a model prediction, clearly labeled as such throughout.

## How it works

1. **Input** — type a sentence, or upload an audio/video file
2. **Prediction** — the backend predicts vertex-level brain activation over time, using either:
   - **TRIBE v2**, a real multimodal brain-encoding model (text via LLaMA features, audio via Wav2Vec-BERT, video via V-JEPA2), or
   - a **mock predictor** — a keyword/heuristic-driven fallback that needs no GPU or model download, so the app runs out of the box
3. **Region mapping** — vertex activations are summarized into 22 named cortical regions across 9 functional networks (Visual, Auditory, Language, Default Mode, etc.), each with a Gaussian spatial profile on the `fsaverage5` cortical mesh
4. **Visualization** — the 3D brain (React Three Fiber) lights up by region and network, with a scrubbable timeline synced to the input
5. **Explanation** — the top activated regions and the input text are sent to an LLM (via OpenRouter, with a chain of free-tier model fallbacks) to generate a short, plain-language narrative; a template-based explanation is used if no LLM is reachable

## Features

- **Multimodal input** — text, audio (mp3/wav/ogg/flac/aac/m4a/wma/webm), and video (mp4/avi/mov/mkv/webm/wmv/flv/m4v)
- **Real cortical geometry** — uses the actual `fsaverage5` surface mesh (via `nilearn`) for anatomically-positioned 3D rendering, not a generic sphere
- **22 regions / 9 networks** — Visual, Auditory, Language, Frontoparietal, Dorsal & Ventral Attention, Default Mode, Limbic, Somatomotor, each network color-coded
- **Timestep scrubbing** — activation is predicted per ~2-second window (TR), so you can step through how the brain response evolves as the input unfolds
- **Dual prediction modes** — a real neuroscience model (TRIBE v2) when available, or a fast, dependency-light mock predictor for demos and development
- **LLM narration with graceful degradation** — tries several free OpenRouter models in sequence and falls back to a deterministic template if all are unavailable
- **Region + network atlas endpoint** — query the full region/network catalog independent of any prediction

## Architecture

```
┌─────────────────────────┐        REST/JSON        ┌───────────────────────────┐
│  Next.js + React Three   │ ───────────────────────▶ │  FastAPI backend           │
│  Fiber frontend :3000    │ ◀─────────────────────── │  :8000                    │
│  (3D brain, timeline,    │                          │                           │
│   region panel, LLM      │                          │  MockPredictor  ──┐       │
│   explanation panel)     │                          │  or TRIBE v2      ├─▶ ROI │
└─────────────────────────┘                          │  (text/audio/video)│ Mapper │
                                                       │                   │       │
                                                       │  OpenRouter LLM ──┘       │
                                                       │  (explanations)           │
                                                       └───────────────────────────┘
```

## Getting Started

### Backend

```bash
cd neurolens
pip install -r requirements.txt

# Optional: enable LLM-generated explanations
export OPENROUTER_API_KEY="your-key-here"

python run.py
# API now running at http://localhost:8000
```

By default the backend runs in **mock mode** (`NEUROLENS_USE_MOCK=true`), which needs no GPU and no model download. To use the real TRIBE v2 model instead:

```bash
export NEUROLENS_USE_MOCK=false
export TRIBE_CHECKPOINT=./tribe_model
export TRIBE_CACHE=./cache
export NEUROLENS_DEVICE=auto   # or "cpu" / "cuda"
```

### Frontend

```bash
cd neurolens/frontend
npm install
npm run dev
# App now running at http://localhost:3000
```

Point the frontend at a non-default API URL with `NEXT_PUBLIC_API_URL`.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Liveness + current mode (`mock` / `tribe-v2`) |
| `POST` | `/api/predict/text` | Predict brain activation from a text string |
| `POST` | `/api/predict/audio` | Predict brain activation from an uploaded audio file |
| `POST` | `/api/predict/video` | Predict brain activation from an uploaded video file |
| `GET` | `/api/predict/{prediction_id}/timestep/{t}` | Vertex activations for a single timestep of a cached prediction |
| `POST` | `/api/explain` | Generate an LLM plain-language explanation for a set of activated regions |
| `GET` | `/api/brain/mesh` | Cortical surface mesh (vertices + faces) for the 3D viewer |
| `GET` | `/api/atlas/regions` | Full catalog of the 22 regions, 9 networks, and network colors |

Example request:

```bash
curl -X POST http://localhost:8000/api/predict/text \
  -H "Content-Type: application/json" \
  -d '{"text": "The waves crashed loudly against the rocks as she remembered her childhood by the sea."}'
```

## Project Structure

```
neurolens/
├── backend/
│   ├── app.py               # FastAPI app: routes, response assembly
│   ├── config.py            # Env-driven settings (mock/real mode, TRIBE paths, OpenRouter)
│   ├── predictor.py         # Mock predictors (text/audio/video) — keyword & heuristic driven
│   ├── tribe_predictor.py   # Real TRIBE v2 model wrapper (text/audio/video)
│   ├── roi_mapper.py        # 22-region brain atlas + vertex ↔ region conversion
│   ├── explainer.py         # LLM explanation generation (OpenRouter, multi-model fallback)
│   └── schemas.py           # Pydantic request/response models
├── frontend/
│   ├── app/
│   │   ├── page.tsx              # Main UI: input, brain viewer, timeline, region panel
│   │   ├── components/
│   │   │   ├── BrainViewer.tsx   # 3D cortical mesh (React Three Fiber)
│   │   │   ├── InputPanel.tsx    # Text/audio/video input controls
│   │   │   ├── RegionPanel.tsx   # Ranked region activation list
│   │   │   ├── Timeline.tsx      # Per-timestep scrubber
│   │   │   ├── Explanation.tsx   # LLM narrative panel
│   │   │   └── ColorLegend.tsx   # Network color key
│   │   └── lib/api.ts            # Typed fetch client for the backend
│   └── public/brain_lh.obj, brain_rh.obj   # Cortical surface meshes
├── run.py                   # Backend entry point (uvicorn)
└── requirements.txt
```

## Tech Stack

**Backend:** Python · FastAPI · NumPy · nilearn/nibabel (cortical surface geometry) · httpx · OpenRouter
**Frontend:** Next.js · React · React Three Fiber / drei · Three.js · TypeScript · Tailwind CSS
**Model:** TRIBE v2 (multimodal brain-encoding: LLaMA text features, Wav2Vec-BERT audio, V-JEPA2 video) with a lightweight mock fallback

## Disclaimer

NeuroLens produces **model predictions**, not real fMRI data or a medical diagnostic tool. Every explanation generated by the app explicitly notes this. It's an exploratory/educational visualization of computational neuroscience encoding models.
