"""Real TRIBE v2 model predictor for NeuroLens.

Wraps the TribeModel from tribev2 to produce brain activations
from text, audio, or video files. Falls back to mock predictors
if tribev2 is not installed or if the model fails to load.
"""

import logging
import tempfile
from pathlib import Path

import numpy as np

logger = logging.getLogger("neurolens.tribe")

# Lazy-loaded model instance
_tribe_model = None
_tribe_load_error: str | None = None


def _get_tribe_model(
    checkpoint_dir: str = "./tribe_model",
    cache_folder: str = "./cache",
    device: str = "auto",
):
    """Load the TRIBE v2 model (singleton, first call downloads ~1 GB)."""
    global _tribe_model, _tribe_load_error

    if _tribe_model is not None:
        return _tribe_model
    if _tribe_load_error is not None:
        raise RuntimeError(_tribe_load_error)

    try:
        from tribev2 import TribeModel

        logger.info("Loading TRIBE v2 from %s (cache: %s)...", checkpoint_dir, cache_folder)
        _tribe_model = TribeModel.from_pretrained(
            checkpoint_dir=checkpoint_dir,
            cache_folder=cache_folder,
            device=device,
        )
        logger.info("TRIBE v2 loaded successfully on %s", device)
        return _tribe_model
    except Exception as e:
        _tribe_load_error = f"Failed to load TRIBE v2: {type(e).__name__}: {e}"
        logger.error(_tribe_load_error)
        raise RuntimeError(_tribe_load_error) from e


def is_tribe_available() -> bool:
    """Check if tribev2 package is importable."""
    try:
        import tribev2  # noqa: F401
        return True
    except ImportError:
        return False


def _build_text_events(text: str, word_duration: float = 0.3) -> "pd.DataFrame":
    """Construct an events DataFrame for text, bypassing WhisperX.

    Creates Word events with context for LLaMA feature extraction
    and a Text event for aggregation, following the schema that
    TribeModel.predict() expects.
    """
    import pandas as pd

    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    sentences = [s + "." for s in sentences]  # re-add periods
    if not sentences:
        sentences = [text]

    word_events = []
    global_t = 0.0
    seq_id = 0

    for sent_idx, sentence in enumerate(sentences):
        words = sentence.split()
        # Context: include ±1 sentence
        ctx_start = max(0, sent_idx - 1)
        ctx_end = min(len(sentences), sent_idx + 2)
        context = " ".join(sentences[ctx_start:ctx_end])

        for word in words:
            word_events.append({
                "type": "Word",
                "text": word,
                "start": global_t,
                "duration": word_duration,
                "stop": global_t + word_duration,
                "language": "english",
                "sequence_id": seq_id,
                "sentence": sentence,
                "context": context,
                "timeline": "default",
                "subject": "default",
            })
            global_t += word_duration
        seq_id += 1

    word_df = pd.DataFrame(word_events)
    text_event = pd.DataFrame([{
        "type": "Text",
        "text": text,
        "start": 0.0,
        "stop": global_t,
        "duration": global_t,
        "language": "english",
        "timeline": "default",
        "subject": "default",
    }])

    return pd.concat([text_event, word_df], ignore_index=True)


def tribe_predict_text(
    text: str,
    checkpoint_dir: str = "./tribe_model",
    cache_folder: str = "./cache",
    device: str = "auto",
) -> tuple[np.ndarray, list[dict], float]:
    """Predict brain activations from text using TRIBE v2.

    Constructs a word-level events DataFrame directly (bypassing
    gTTS + WhisperX) and runs model inference.

    Returns:
        activations: (n_timesteps, n_vertices) array
        segments: list of segment dicts with text/time info
        duration: total duration in seconds
    """
    model = _get_tribe_model(checkpoint_dir=checkpoint_dir, cache_folder=cache_folder, device=device)

    events = _build_text_events(text)
    logger.info("Text events: %d rows (%d words)", len(events), len(events) - 1)
    preds, segs = model.predict(events, verbose=True)

    return _format_output(preds, segs)


def _build_media_events(filepath: str, event_type: str = "Audio") -> "pd.DataFrame":
    """Construct an events DataFrame for audio/video, bypassing WhisperX.

    Uses the audio_only=True path in get_audio_and_text_events to chunk
    the media without running WhisperX transcription. The model will use
    only the audio/video feature extractors (Wav2Vec-BERT / V-JEPA2).
    """
    import pandas as pd
    from tribev2.demo_utils import get_audio_and_text_events

    event = {
        "type": event_type,
        "filepath": str(filepath),
        "start": 0,
        "timeline": "default",
        "subject": "default",
    }
    # audio_only=True skips WhisperX (ExtractWordsFromAudio)
    return get_audio_and_text_events(pd.DataFrame([event]), audio_only=True)


def tribe_predict_audio(
    file_bytes: bytes,
    filename: str,
    checkpoint_dir: str = "./tribe_model",
    cache_folder: str = "./cache",
    device: str = "auto",
) -> tuple[np.ndarray, list[dict], float]:
    """Predict brain activations from an audio file using TRIBE v2.

    Bypasses WhisperX by using audio_only=True — the model uses only
    the Wav2Vec-BERT audio features (no text transcription needed).

    Returns:
        activations: (n_timesteps, n_vertices) array
        segments: list of segment dicts
        duration: total duration in seconds
    """
    model = _get_tribe_model(checkpoint_dir=checkpoint_dir, cache_folder=cache_folder, device=device)

    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(file_bytes)
        audio_path = f.name

    try:
        events = _build_media_events(audio_path, event_type="Audio")
        logger.info("Audio events: %d rows", len(events))
        preds, segs = model.predict(events, verbose=True)
    finally:
        Path(audio_path).unlink(missing_ok=True)

    return _format_output(preds, segs)


def tribe_predict_video(
    file_bytes: bytes,
    filename: str,
    checkpoint_dir: str = "./tribe_model",
    cache_folder: str = "./cache",
    device: str = "auto",
) -> tuple[np.ndarray, list[dict], float]:
    """Predict brain activations from a video file using TRIBE v2.

    Bypasses WhisperX by using audio_only=True — the model uses
    audio (Wav2Vec-BERT) and video (V-JEPA2) features without text.

    Returns:
        activations: (n_timesteps, n_vertices) array
        segments: list of segment dicts
        duration: total duration in seconds
    """
    model = _get_tribe_model(checkpoint_dir=checkpoint_dir, cache_folder=cache_folder, device=device)

    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(file_bytes)
        video_path = f.name

    try:
        events = _build_media_events(video_path, event_type="Video")
        logger.info("Video events: %d rows", len(events))
        preds, segs = model.predict(events, verbose=True)
    finally:
        Path(video_path).unlink(missing_ok=True)

    return _format_output(preds, segs)


def _format_output(
    preds: np.ndarray, segs: list
) -> tuple[np.ndarray, list[dict], float]:
    """Convert TRIBE v2 outputs to NeuroLens format.

    TRIBE outputs:
        preds: (n_timesteps, n_vertices) — raw predicted activations
        segs: list of Segment objects with .ns_events, .start, .duration

    NeuroLens needs:
        activations: (n_timesteps, n_vertices) normalized to [0, 1]
        segments: list of dicts with index, text, start_time, end_time
        duration: float (seconds)
    """
    n_timesteps = preds.shape[0]

    # Normalize to [0, 1]
    activations = preds.copy()
    activations -= activations.min()
    vmax = activations.max()
    if vmax > 0:
        activations /= vmax

    # Build segment info from TRIBE Segment objects
    segments = []
    for i, seg in enumerate(segs):
        # Extract label from segment events
        label = _segment_label(seg, i)
        start_time = getattr(seg, "start", i * 1.0)
        end_time = start_time + getattr(seg, "duration", 1.0)
        segments.append({
            "index": i,
            "text": label,
            "start_time": round(float(start_time), 2),
            "end_time": round(float(end_time), 2),
        })

    duration = segments[-1]["end_time"] if segments else 0.0
    return activations, segments, duration


def _segment_label(seg, idx: int) -> str:
    """Extract a human-readable label from a TRIBE Segment object.

    Only includes words whose start time falls within the segment window,
    filtering out carried-over words and the full-text Text event.
    """
    try:
        events = seg.ns_events
        seg_start = getattr(seg, "start", 0.0)
        seg_stop = seg_start + getattr(seg, "duration", 1.0)

        if events:
            # Only keep Word events that *started* within this segment
            words = []
            for e in events:
                etype = getattr(e, "type", getattr(e, "__class__", type(e)).__name__)
                if etype == "Word" and hasattr(e, "text") and e.text:
                    e_start = getattr(e, "start", None)
                    if e_start is not None and e_start >= seg_start:
                        words.append(e.text)
            if words:
                return " ".join(words)

            # Fallback: any non-Text event types
            types = set()
            for e in events:
                etype = getattr(e, "type", getattr(e, "__class__", type(e)).__name__)
                if etype != "Text":
                    types.add(etype)
            if types:
                return f"[{', '.join(types)}]"
    except Exception:
        pass
    return f"TR {idx}"
