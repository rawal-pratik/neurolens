from uuid import uuid4

import logging
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .explainer import generate_explanation
from .predictor import MockAudioPredictor, MockPredictor, MockVideoPredictor
from .roi_mapper import NETWORK_COLORS, ROIMapper
from .schemas import (
    ExplainRequest,
    ExplainResponse,
    PredictionResponse,
    RegionActivation,
    SegmentInfo,
    TextPredictRequest,
    TimestepResponse,
)

logger = logging.getLogger("neurolens.app")

app = FastAPI(title="NeuroLens API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize mock components (always available as fallback)
roi_mapper = ROIMapper()
predictor = MockPredictor()
audio_predictor = MockAudioPredictor()
video_predictor = MockVideoPredictor()

# In-memory cache for per-timestep retrieval
_prediction_store: dict[str, np.ndarray] = {}

# Cached brain mesh (loaded once on first request)
_mesh_cache: dict | None = None


# ── Health ──────────────────────────────────────────────────────────────────


@app.get("/api/health")
async def health():
    mode = "mock" if settings.use_mock else "tribe-v2"
    resp = {"status": "ok", "mode": mode}
    if not settings.use_mock:
        from .tribe_predictor import is_tribe_available
        resp["tribe_available"] = is_tribe_available()
    return resp


# ── Prediction ──────────────────────────────────────────────────────────────


def _store_prediction(activations: np.ndarray) -> str:
    """Store activations in cache and return prediction ID."""
    prediction_id = str(uuid4())
    _prediction_store[prediction_id] = activations
    while len(_prediction_store) > settings.max_cached_predictions:
        oldest_key = next(iter(_prediction_store))
        del _prediction_store[oldest_key]
    return prediction_id


def _build_response(
    prediction_id: str,
    modality: str,
    activations: np.ndarray,
    segments: list,
    media_duration: float | None = None,
) -> PredictionResponse:
    """Build a PredictionResponse from activations and segments.

    Works for both mock (segments as str list) and TRIBE (segments as dict list).
    """
    n_timesteps = activations.shape[0]
    n_vertices = activations.shape[1]
    mean_activations = activations.mean(axis=0)

    # ROI breakdown — only works when n_vertices matches our ROI mapper
    if n_vertices == settings.n_vertices:
        regions = roi_mapper.vertices_to_regions(mean_activations)
        region_timeseries = roi_mapper.vertices_to_region_timeseries(activations)
    else:
        # TRIBE v2 outputs ~20242 vertices; use HCP ROI labels if available
        regions, region_timeseries = _tribe_roi_breakdown(activations, mean_activations)

    timeline = [round(float(activations[t].mean()), 4) for t in range(n_timesteps)]

    # Normalize segments to SegmentInfo
    segment_infos = []
    for i, seg in enumerate(segments):
        if isinstance(seg, dict):
            segment_infos.append(SegmentInfo(**seg))
        elif isinstance(seg, str):
            segment_infos.append(SegmentInfo(
                index=i,
                text=seg,
                start_time=i * settings.tr_duration,
                end_time=(i + 1) * settings.tr_duration,
            ))
        else:
            segment_infos.append(SegmentInfo(
                index=i, text=str(seg),
                start_time=i * 1.0, end_time=(i + 1) * 1.0,
            ))

    return PredictionResponse(
        prediction_id=prediction_id,
        modality=modality,
        n_timesteps=n_timesteps,
        n_vertices=n_vertices,
        vertex_activations=[round(float(v), 4) for v in mean_activations],
        regions=[RegionActivation(**r) for r in regions],
        region_timeseries=region_timeseries,
        timeline=timeline,
        segments=segment_infos,
        media_duration=media_duration,
    )


def _tribe_roi_breakdown(
    activations: np.ndarray, mean_activations: np.ndarray
) -> tuple[list[dict], dict[str, list[float]]]:
    """Extract ROI info from TRIBE v2 vertex-level predictions using HCP labels."""
    try:
        from tribev2.utils import get_hcp_labels
        labels = get_hcp_labels(mesh="fsaverage5", hemi="both")
    except Exception:
        # Fallback: use our mock ROI mapper on truncated/padded data
        n_mock = settings.n_vertices
        n_real = mean_activations.shape[0]
        if n_real >= n_mock:
            regions = roi_mapper.vertices_to_regions(mean_activations[:n_mock])
            region_timeseries = roi_mapper.vertices_to_region_timeseries(activations[:, :n_mock])
        else:
            padded = np.zeros(n_mock)
            padded[:n_real] = mean_activations
            regions = roi_mapper.vertices_to_regions(padded)
            padded_ts = np.zeros((activations.shape[0], n_mock))
            padded_ts[:, :n_real] = activations
            region_timeseries = roi_mapper.vertices_to_region_timeseries(padded_ts)
        return regions, region_timeseries

    # Group vertices by HCP ROI label
    roi_means = {}
    for label_name, vertex_indices in labels.items():
        vals = mean_activations[vertex_indices]
        roi_means[label_name] = float(vals.mean())

    # Sort by activation, take top 30
    sorted_rois = sorted(roi_means.items(), key=lambda x: -x[1])[:30]

    # Map HCP labels to approximate Yeo networks
    network_map = {
        "V1": "Visual", "V2": "Visual", "V3": "Visual", "V4": "Visual", "MT": "Visual", "FFC": "Visual",
        "A1": "Auditory", "STSd": "Auditory", "STSv": "Auditory", "RI": "Auditory",
        "44": "Language", "45": "Language", "IFSa": "Language", "STV": "Language",
        "TPOJ": "DMN", "PGi": "DMN", "PGs": "DMN", "PCC": "DMN", "RSC": "DMN",
        "8C": "Frontoparietal", "p9-46v": "Frontoparietal", "IPS1": "Frontoparietal",
        "TE1a": "Ventral Stream", "TE2a": "Ventral Stream", "TF": "Ventral Stream",
    }

    regions = []
    for label, activation in sorted_rois:
        network = "Other"
        for prefix, net in network_map.items():
            if label.startswith(prefix):
                network = net
                break
        # Determine hemisphere from label or vertex indices
        hemi = "bilateral"
        n_per_hemi = mean_activations.shape[0] // 2
        indices = labels[label]
        if indices.max() < n_per_hemi:
            hemi = "left"
        elif indices.min() >= n_per_hemi:
            hemi = "right"

        regions.append({
            "name": label,
            "network": network,
            "hemisphere": hemi,
            "activation": round(float(activation), 4),
            "function": f"{network} processing",
        })

    # Build timeseries for each ROI
    region_timeseries = {}
    for label, _ in sorted_rois:
        indices = labels[label]
        ts = [round(float(activations[t, indices].mean()), 4) for t in range(activations.shape[0])]
        region_timeseries[label] = ts

    return regions, region_timeseries


@app.post("/api/predict/text", response_model=PredictionResponse)
async def predict_text(request: TextPredictRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if settings.use_mock:
        activations, segments = predictor.predict(text)
        prediction_id = _store_prediction(activations)
        return _build_response(prediction_id, "text", activations, segments)
    else:
        try:
            from .tribe_predictor import tribe_predict_text
            activations, segments, duration = tribe_predict_text(
                text,
                checkpoint_dir=settings.tribe_checkpoint,
                cache_folder=settings.tribe_cache_folder,
                device=settings.device,
            )
            prediction_id = _store_prediction(activations)
            return _build_response(prediction_id, "text", activations, segments, duration)
        except Exception as e:
            logger.error("TRIBE v2 text prediction failed: %s", e)
            raise HTTPException(status_code=500, detail=f"Model error: {e}")


@app.get("/api/predict/{prediction_id}/timestep/{t}", response_model=TimestepResponse)
async def get_timestep(prediction_id: str, t: int):
    if prediction_id not in _prediction_store:
        raise HTTPException(status_code=404, detail="Prediction not found or expired")

    activations = _prediction_store[prediction_id]
    if t < 0 or t >= activations.shape[0]:
        raise HTTPException(
            status_code=400,
            detail=f"Timestep must be between 0 and {activations.shape[0] - 1}",
        )

    return TimestepResponse(
        timestep=t,
        vertex_activations=[round(float(v), 4) for v in activations[t]],
    )


# ── Audio/Video Upload Prediction ──────────────────────────────────────────

AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a", ".wma", ".webm"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv", ".flv", ".m4v"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB


@app.post("/api/predict/audio", response_model=PredictionResponse)
async def predict_audio(file: UploadFile):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = ("." + file.filename.rsplit(".", 1)[-1].lower()) if "." in file.filename else ""
    if ext not in AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format. Accepted: {', '.join(sorted(AUDIO_EXTENSIONS))}",
        )

    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 100 MB)")
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    if settings.use_mock:
        activations, segments, duration = audio_predictor.predict(file_bytes, file.filename)
    else:
        try:
            from .tribe_predictor import tribe_predict_audio
            activations, segments, duration = tribe_predict_audio(
                file_bytes, file.filename,
                checkpoint_dir=settings.tribe_checkpoint,
                cache_folder=settings.tribe_cache_folder,
                device=settings.device,
            )
        except Exception as e:
            logger.error("TRIBE v2 audio prediction failed: %s", e)
            raise HTTPException(status_code=500, detail=f"Model error: {e}")

    prediction_id = _store_prediction(activations)
    return _build_response(prediction_id, "audio", activations, segments, duration)


@app.post("/api/predict/video", response_model=PredictionResponse)
async def predict_video(file: UploadFile):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = ("." + file.filename.rsplit(".", 1)[-1].lower()) if "." in file.filename else ""
    if ext not in VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format. Accepted: {', '.join(sorted(VIDEO_EXTENSIONS))}",
        )

    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 100 MB)")
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    if settings.use_mock:
        activations, segments, duration = video_predictor.predict(file_bytes, file.filename)
    else:
        try:
            from .tribe_predictor import tribe_predict_video
            activations, segments, duration = tribe_predict_video(
                file_bytes, file.filename,
                checkpoint_dir=settings.tribe_checkpoint,
                cache_folder=settings.tribe_cache_folder,
                device=settings.device,
            )
        except Exception as e:
            logger.error("TRIBE v2 video prediction failed: %s", e)
            raise HTTPException(status_code=500, detail=f"Model error: {e}")

    prediction_id = _store_prediction(activations)
    return _build_response(prediction_id, "video", activations, segments, duration)


# ── Brain Mesh ──────────────────────────────────────────────────────────────


@app.post("/api/explain", response_model=ExplainResponse)
async def explain_prediction(request: ExplainRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    if not request.regions:
        raise HTTPException(status_code=400, detail="Regions cannot be empty")

    regions_dicts = [r.model_dump() for r in request.regions]
    explanation, model_used = await generate_explanation(text, regions_dicts)
    return ExplainResponse(explanation=explanation, model=model_used)


# ── Brain Mesh (nilearn) ───────────────────────────────────────────────────


@app.get("/api/brain/mesh")
async def get_brain_mesh():
    global _mesh_cache
    if _mesh_cache is not None:
        return _mesh_cache

    try:
        from nilearn.datasets import fetch_surf_fsaverage
        from nilearn.surface import load_surf_mesh
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="nilearn is not installed. Run: pip install nilearn nibabel",
        )

    fsaverage5 = fetch_surf_fsaverage(mesh="fsaverage5")

    def _load(path):
        result = load_surf_mesh(path)
        try:
            return np.asarray(result.coordinates).tolist(), np.asarray(result.faces).tolist()
        except AttributeError:
            return np.asarray(result[0]).tolist(), np.asarray(result[1]).tolist()

    lh_v, lh_f = _load(fsaverage5["infl_left"])
    rh_v, rh_f = _load(fsaverage5["infl_right"])

    _mesh_cache = {
        "left": {"vertices": lh_v, "faces": lh_f},
        "right": {"vertices": rh_v, "faces": rh_f},
    }
    return _mesh_cache


# ── Atlas / Regions ─────────────────────────────────────────────────────────


@app.get("/api/atlas/regions")
async def get_atlas_regions():
    return {
        "regions": roi_mapper.get_regions(),
        "networks": list(NETWORK_COLORS.keys()),
        "network_colors": NETWORK_COLORS,
    }
