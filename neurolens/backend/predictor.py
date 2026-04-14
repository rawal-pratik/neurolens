"""Mock predictor that generates brain-like activations from text analysis.

Uses keyword detection to boost activations in relevant brain regions,
producing realistic-looking fMRI patterns without requiring GPU or TRIBE v2.
Will be swapped for real TribeModel in Phase 4.
"""

import re

import numpy as np

from .roi_mapper import BRAIN_REGIONS, ROIMapper

# Keyword categories that trigger specific brain networks
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "visual": [
        "see", "look", "watch", "bright", "dark", "color", "red", "blue",
        "green", "yellow", "image", "picture", "scene", "view", "gaze",
        "eye", "light", "shadow", "shape", "pattern", "face", "beautiful",
        "appear", "visible", "sight", "stare", "vivid", "glow", "sky",
        "white", "black", "purple", "orange", "pink", "landscape",
    ],
    "auditory": [
        "hear", "listen", "sound", "music", "voice", "loud", "quiet",
        "noise", "ring", "tone", "sing", "melody", "whisper", "shout",
        "echo", "rhythm", "bang", "crash", "silence", "song", "audio",
        "speech", "acoustic", "thunder", "humming",
    ],
    "language": [
        "word", "speak", "read", "write", "say", "tell", "story",
        "sentence", "language", "meaning", "understand", "explain",
        "describe", "name", "called", "definition", "phrase", "grammar",
        "vocabulary", "text", "book", "article", "poem", "narrative",
        "translate", "express", "communicate",
    ],
    "emotion": [
        "love", "hate", "fear", "happy", "sad", "angry", "joy", "pain",
        "feel", "emotion", "heart", "cry", "laugh", "disgust", "surprise",
        "anxious", "calm", "excited", "nervous", "scared", "delight",
        "grief", "hope", "despair", "passion", "rage", "terror", "bliss",
        "proud", "shame", "guilt", "lonely", "grateful",
    ],
    "social": [
        "friend", "family", "people", "person", "he", "she", "they",
        "together", "group", "relationship", "trust", "betray", "community",
        "conversation", "argue", "agree", "help", "share", "cooperate",
        "compete", "leader", "team", "society", "child", "parent",
        "partner", "husband", "wife", "neighbor", "colleague",
    ],
    "motor": [
        "run", "walk", "grab", "push", "pull", "move", "jump", "throw",
        "catch", "hand", "foot", "body", "touch", "reach", "climb",
        "dance", "swim", "kick", "hit", "hold", "lift", "carry",
        "squeeze", "press", "stretch", "bend", "wave",
    ],
    "cognitive": [
        "think", "reason", "decide", "plan", "remember", "forget", "know",
        "believe", "calculate", "solve", "analyze", "consider", "compare",
        "evaluate", "judge", "logic", "strategy", "problem", "question",
        "answer", "hypothesis", "theory", "evidence", "conclude",
        "understand", "learn", "study", "focus", "concentrate",
    ],
    "spatial": [
        "left", "right", "above", "below", "near", "far", "place",
        "location", "map", "navigate", "direction", "north", "south",
        "east", "west", "distance", "space", "position", "between",
        "inside", "outside", "around", "through", "toward", "behind",
    ],
    "memory": [
        "remember", "recall", "past", "childhood", "nostalgia", "memory",
        "forgotten", "reminisce", "history", "ago", "once", "before",
        "memories", "flashback", "remind", "yesterday", "ancient",
    ],
    "self_referential": [
        "i", "me", "my", "myself", "own", "personal", "identity",
        "self", "mine", "want", "need", "wish", "prefer", "opinion",
    ],
}

# Map keyword categories to brain region names
CATEGORY_TO_REGION_NAMES: dict[str, list[str]] = {
    "visual": [
        "V1 (Primary Visual)",
        "V2/V3 (Extrastriate)",
        "MT/V5 (Motion Area)",
        "Fusiform Face Area",
    ],
    "auditory": [
        "A1 (Primary Auditory)",
        "Superior Temporal Gyrus",
    ],
    "language": [
        "Broca's Area (IFG)",
        "Wernicke's Area (pSTG)",
        "Angular Gyrus",
    ],
    "emotion": [
        "OFC (Orbitofrontal)",
        "Anterior Insula",
        "Temporal Pole",
        "Temporal Fusiform Cortex",
    ],
    "social": [
        "TPJ (Temporoparietal Junction)",
        "mPFC (Medial Prefrontal)",
        "Temporal Pole",
        "Superior Temporal Gyrus",
    ],
    "motor": [
        "M1 (Primary Motor)",
        "S1 (Primary Somatosensory)",
        "SMA (Supplementary Motor)",
    ],
    "cognitive": [
        "DLPFC (Dorsolateral Prefrontal)",
        "Intraparietal Sulcus",
        "Frontal Eye Fields",
    ],
    "spatial": [
        "Intraparietal Sulcus",
        "PCC/Precuneus",
        "Frontal Eye Fields",
    ],
    "memory": [
        "PCC/Precuneus",
        "mPFC (Medial Prefrontal)",
        "Angular Gyrus",
        "Temporal Pole",
    ],
    "self_referential": [
        "mPFC (Medial Prefrontal)",
        "PCC/Precuneus",
        "Temporal Pole",
    ],
}


class MockPredictor:
    """Generates brain-like vertex activations from text using keyword heuristics."""

    def __init__(self, n_vertices: int = 20484, words_per_tr: int = 5):
        self.n_vertices = n_vertices
        self.words_per_tr = words_per_tr
        self.roi_mapper = ROIMapper(n_vertices_per_hemi=n_vertices // 2)

        # Precompute category → region index mapping
        region_names = [r["name"] for r in BRAIN_REGIONS]
        self.category_to_indices: dict[str, list[int]] = {}
        for cat, names in CATEGORY_TO_REGION_NAMES.items():
            self.category_to_indices[cat] = [
                region_names.index(n) for n in names if n in region_names
            ]

        # Pre-build keyword sets for fast lookup
        self._keyword_sets = {
            cat: set(kw.lower() for kw in kws)
            for cat, kws in CATEGORY_KEYWORDS.items()
        }

    def _analyze_segment(self, text: str) -> dict[str, float]:
        """Score a text segment by keyword category density (0-1)."""
        words = set(re.findall(r"\b\w+\b", text.lower()))
        scores = {}
        for category, keyword_set in self._keyword_sets.items():
            matches = len(words & keyword_set)
            scores[category] = min(matches / 2.0, 1.0)
        return scores

    def _segment_text(self, text: str) -> list[str]:
        """Split text into TR-length segments (~words_per_tr words each)."""
        words = text.split()
        segments = []
        for i in range(0, len(words), self.words_per_tr):
            segment = " ".join(words[i : i + self.words_per_tr])
            if segment.strip():
                segments.append(segment)
        return segments if segments else [text[:50] or "empty"]

    def predict(self, text: str) -> tuple[np.ndarray, list[str]]:
        """
        Predict brain activations from text.

        Returns:
            activations: (n_timesteps, n_vertices) array, values in [0, 1]
            segments: list of text segments corresponding to each timestep
        """
        segments = self._segment_text(text)
        n_timesteps = len(segments)
        n_regions = len(BRAIN_REGIONS)

        # Step 1: Compute per-region weights for each timestep
        region_weights = np.ones((n_timesteps, n_regions)) * 0.1  # baseline

        for t, segment in enumerate(segments):
            scores = self._analyze_segment(segment)

            for category, score in scores.items():
                if score > 0 and category in self.category_to_indices:
                    for idx in self.category_to_indices[category]:
                        region_weights[t, idx] += score * 0.8

            # Language regions always get some activation for text input
            for idx in self.category_to_indices.get("language", []):
                region_weights[t, idx] += 0.3

        # Step 2: Temporal smoothing (simulate hemodynamic response)
        hrf_kernel = np.array([0.1, 0.3, 0.6, 1.0, 0.8, 0.5, 0.2])
        hrf_kernel /= hrf_kernel.sum()

        if n_timesteps >= len(hrf_kernel):
            for r in range(n_regions):
                region_weights[:, r] = np.convolve(
                    region_weights[:, r], hrf_kernel, mode="same"
                )

        # Step 3: Convert region weights to vertex activations
        activations = np.zeros((n_timesteps, self.n_vertices))
        for t in range(n_timesteps):
            activations[t] = self.roi_mapper.regions_to_vertices(region_weights[t])

        # Step 4: Add realistic noise
        rng = np.random.RandomState(abs(hash(text)) % (2**31))
        activations += rng.randn(*activations.shape) * 0.03

        # Step 5: Normalize to [0, 1]
        activations = np.clip(activations, 0, None)
        vmax = activations.max()
        if vmax > 0:
            activations /= vmax

        return activations, segments


class MockAudioPredictor:
    """Generates brain-like activations from audio file properties.

    Uses file size to estimate duration and creates plausible temporal patterns
    emphasising auditory, language, and emotion networks.
    """

    def __init__(self, n_vertices: int = 20484, tr_duration: float = 2.0):
        self.n_vertices = n_vertices
        self.tr_duration = tr_duration
        self.roi_mapper = ROIMapper(n_vertices_per_hemi=n_vertices // 2)

        region_names = [r["name"] for r in BRAIN_REGIONS]
        self.category_to_indices: dict[str, list[int]] = {}
        for cat, names in CATEGORY_TO_REGION_NAMES.items():
            self.category_to_indices[cat] = [
                region_names.index(n) for n in names if n in region_names
            ]

    def predict(
        self, file_bytes: bytes, filename: str, duration: float | None = None
    ) -> tuple[np.ndarray, list[dict], float]:
        """Predict brain activations from audio.

        Returns (activations, segments, duration).
        """
        if duration is None:
            duration = max(2.0, len(file_bytes) / 16000)
        duration = min(duration, 120.0)

        n_timesteps = max(2, int(duration / self.tr_duration))
        n_regions = len(BRAIN_REGIONS)
        rng = np.random.RandomState(abs(hash(file_bytes[:256])) % (2**31))

        region_weights = np.ones((n_timesteps, n_regions)) * 0.08
        for t in range(n_timesteps):
            phase = t / max(1, n_timesteps - 1)
            for idx in self.category_to_indices.get("auditory", []):
                region_weights[t, idx] += 0.7 + 0.2 * np.sin(phase * np.pi)
            for idx in self.category_to_indices.get("language", []):
                region_weights[t, idx] += 0.4 + 0.15 * rng.rand()
            for idx in self.category_to_indices.get("emotion", []):
                region_weights[t, idx] += 0.3 * (0.5 + 0.5 * np.sin(phase * 2 * np.pi))
            for idx in self.category_to_indices.get("motor", []):
                region_weights[t, idx] += 0.2 * (0.5 + 0.5 * np.sin(phase * 4 * np.pi))
            for idx in self.category_to_indices.get("memory", []):
                region_weights[t, idx] += 0.15 + 0.1 * rng.rand()

        hrf_kernel = np.array([0.1, 0.3, 0.6, 1.0, 0.8, 0.5, 0.2])
        hrf_kernel /= hrf_kernel.sum()
        if n_timesteps >= len(hrf_kernel):
            for r in range(n_regions):
                region_weights[:, r] = np.convolve(region_weights[:, r], hrf_kernel, mode="same")

        activations = np.zeros((n_timesteps, self.n_vertices))
        for t in range(n_timesteps):
            activations[t] = self.roi_mapper.regions_to_vertices(region_weights[t])
        activations += rng.randn(*activations.shape) * 0.03
        activations = np.clip(activations, 0, None)
        vmax = activations.max()
        if vmax > 0:
            activations /= vmax

        segments = []
        for i in range(n_timesteps):
            t_start = i * self.tr_duration
            t_end = min((i + 1) * self.tr_duration, duration)
            segments.append({
                "index": i,
                "text": f"Audio [{t_start:.1f}s – {t_end:.1f}s]",
                "start_time": t_start,
                "end_time": t_end,
            })
        return activations, segments, duration


class MockVideoPredictor:
    """Generates brain-like activations from video file properties.

    Simulates strong visual + auditory engagement with scene-change dynamics.
    """

    def __init__(self, n_vertices: int = 20484, tr_duration: float = 2.0):
        self.n_vertices = n_vertices
        self.tr_duration = tr_duration
        self.roi_mapper = ROIMapper(n_vertices_per_hemi=n_vertices // 2)

        region_names = [r["name"] for r in BRAIN_REGIONS]
        self.category_to_indices: dict[str, list[int]] = {}
        for cat, names in CATEGORY_TO_REGION_NAMES.items():
            self.category_to_indices[cat] = [
                region_names.index(n) for n in names if n in region_names
            ]

    def predict(
        self, file_bytes: bytes, filename: str, duration: float | None = None
    ) -> tuple[np.ndarray, list[dict], float]:
        """Predict brain activations from video.

        Returns (activations, segments, duration).
        """
        if duration is None:
            duration = max(2.0, len(file_bytes) / (2 * 1024 * 1024))
        duration = min(duration, 120.0)

        n_timesteps = max(2, int(duration / self.tr_duration))
        n_regions = len(BRAIN_REGIONS)
        rng = np.random.RandomState(abs(hash(file_bytes[:256])) % (2**31))

        # Simulate scene changes
        n_scenes = max(1, n_timesteps // 3)
        scene_boundaries = sorted(
            rng.choice(range(1, max(2, n_timesteps)), size=min(n_scenes, n_timesteps - 1), replace=False)
        )
        scene_types = rng.choice(
            ["action", "dialogue", "scenery", "closeup", "transition"],
            size=n_scenes + 1,
        )

        region_weights = np.ones((n_timesteps, n_regions)) * 0.08
        current_scene = 0
        for t in range(n_timesteps):
            if current_scene < len(scene_boundaries) and t >= scene_boundaries[current_scene]:
                current_scene += 1
            scene = scene_types[min(current_scene, len(scene_types) - 1)]

            for idx in self.category_to_indices.get("visual", []):
                region_weights[t, idx] += 0.75 + 0.15 * rng.rand()
            for idx in self.category_to_indices.get("auditory", []):
                region_weights[t, idx] += 0.5 + 0.1 * rng.rand()

            if scene == "action":
                for idx in self.category_to_indices.get("motor", []):
                    region_weights[t, idx] += 0.5
                for idx in self.category_to_indices.get("spatial", []):
                    region_weights[t, idx] += 0.35
            elif scene == "dialogue":
                for idx in self.category_to_indices.get("language", []):
                    region_weights[t, idx] += 0.55
                for idx in self.category_to_indices.get("social", []):
                    region_weights[t, idx] += 0.45
            elif scene == "scenery":
                for idx in self.category_to_indices.get("spatial", []):
                    region_weights[t, idx] += 0.45
                for idx in self.category_to_indices.get("memory", []):
                    region_weights[t, idx] += 0.2
            elif scene == "closeup":
                for idx in self.category_to_indices.get("emotion", []):
                    region_weights[t, idx] += 0.45
                for idx in self.category_to_indices.get("social", []):
                    region_weights[t, idx] += 0.4
            elif scene == "transition":
                for idx in self.category_to_indices.get("cognitive", []):
                    region_weights[t, idx] += 0.3

        hrf_kernel = np.array([0.1, 0.3, 0.6, 1.0, 0.8, 0.5, 0.2])
        hrf_kernel /= hrf_kernel.sum()
        if n_timesteps >= len(hrf_kernel):
            for r in range(n_regions):
                region_weights[:, r] = np.convolve(region_weights[:, r], hrf_kernel, mode="same")

        activations = np.zeros((n_timesteps, self.n_vertices))
        for t in range(n_timesteps):
            activations[t] = self.roi_mapper.regions_to_vertices(region_weights[t])
        activations += rng.randn(*activations.shape) * 0.03
        activations = np.clip(activations, 0, None)
        vmax = activations.max()
        if vmax > 0:
            activations /= vmax

        current_scene = 0
        segments = []
        for i in range(n_timesteps):
            if current_scene < len(scene_boundaries) and i >= scene_boundaries[current_scene]:
                current_scene += 1
            scene = scene_types[min(current_scene, len(scene_types) - 1)]
            t_start = i * self.tr_duration
            t_end = min((i + 1) * self.tr_duration, duration)
            segments.append({
                "index": i,
                "text": f"Video [{t_start:.1f}s – {t_end:.1f}s] ({scene})",
                "start_time": t_start,
                "end_time": t_end,
            })
        return activations, segments, duration
