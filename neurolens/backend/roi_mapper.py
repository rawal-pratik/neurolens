"""Brain region definitions and vertex-level mapping for NeuroLens.

Defines 22 cortical regions across 7 Yeo networks + auditory/language,
each with a Gaussian spatial profile on the fsaverage5 mesh (~20K vertices).
"""

import numpy as np


# 22 cortical regions with approximate vertex centers on fsaverage5
# lh_center/rh_center: center vertex index per hemisphere (0-10241)
# spread: Gaussian width controlling region extent
BRAIN_REGIONS = [
    # --- Visual (occipital, low vertex indices) ---
    {
        "name": "V1 (Primary Visual)",
        "network": "Visual",
        "function": "Primary visual processing — edges, orientation, contrast",
        "hemisphere": "bilateral",
        "lh_center": 300,
        "rh_center": 300,
        "spread": 500,
    },
    {
        "name": "V2/V3 (Extrastriate)",
        "network": "Visual",
        "function": "Complex visual feature integration — texture, shape, color",
        "hemisphere": "bilateral",
        "lh_center": 800,
        "rh_center": 800,
        "spread": 600,
    },
    {
        "name": "MT/V5 (Motion Area)",
        "network": "Visual",
        "function": "Visual motion perception and speed processing",
        "hemisphere": "bilateral",
        "lh_center": 1300,
        "rh_center": 1300,
        "spread": 400,
    },
    {
        "name": "Fusiform Face Area",
        "network": "Visual",
        "function": "Face and object category recognition",
        "hemisphere": "bilateral",
        "lh_center": 1800,
        "rh_center": 1800,
        "spread": 350,
    },
    # --- Auditory (superior temporal, mid-low indices) ---
    {
        "name": "A1 (Primary Auditory)",
        "network": "Auditory",
        "function": "Basic sound processing — pitch, tone, frequency analysis",
        "hemisphere": "bilateral",
        "lh_center": 2500,
        "rh_center": 2500,
        "spread": 400,
    },
    {
        "name": "Superior Temporal Gyrus",
        "network": "Auditory",
        "function": "Speech perception, voice identity, auditory scene analysis",
        "hemisphere": "bilateral",
        "lh_center": 3000,
        "rh_center": 3000,
        "spread": 500,
    },
    # --- Language (left-lateralized) ---
    {
        "name": "Broca's Area (IFG)",
        "network": "Language",
        "function": "Speech production, syntax processing, verbal working memory",
        "hemisphere": "left",
        "lh_center": 7500,
        "rh_center": None,
        "spread": 400,
    },
    {
        "name": "Wernicke's Area (pSTG)",
        "network": "Language",
        "function": "Language comprehension, phonological processing",
        "hemisphere": "left",
        "lh_center": 3500,
        "rh_center": None,
        "spread": 450,
    },
    {
        "name": "Angular Gyrus",
        "network": "Language",
        "function": "Semantic integration, reading comprehension, conceptual thought",
        "hemisphere": "left",
        "lh_center": 4200,
        "rh_center": None,
        "spread": 400,
    },
    # --- Frontoparietal / Executive ---
    {
        "name": "DLPFC (Dorsolateral Prefrontal)",
        "network": "Frontoparietal",
        "function": "Executive control, working memory, planning, decision-making",
        "hemisphere": "bilateral",
        "lh_center": 8000,
        "rh_center": 8000,
        "spread": 500,
    },
    # --- Dorsal Attention ---
    {
        "name": "Intraparietal Sulcus",
        "network": "Dorsal Attention",
        "function": "Spatial attention, visuomotor integration, numerosity",
        "hemisphere": "bilateral",
        "lh_center": 5000,
        "rh_center": 5000,
        "spread": 450,
    },
    {
        "name": "Frontal Eye Fields",
        "network": "Dorsal Attention",
        "function": "Voluntary eye movements, visual search, attentional control",
        "hemisphere": "bilateral",
        "lh_center": 7000,
        "rh_center": 7000,
        "spread": 350,
    },
    # --- Ventral Attention / Salience ---
    {
        "name": "TPJ (Temporoparietal Junction)",
        "network": "Ventral Attention",
        "function": "Social cognition, theory of mind, attention reorienting",
        "hemisphere": "right",
        "lh_center": None,
        "rh_center": 4500,
        "spread": 450,
    },
    {
        "name": "Anterior Insula",
        "network": "Ventral Attention",
        "function": "Salience detection, interoception, empathy, risk awareness",
        "hemisphere": "bilateral",
        "lh_center": 6500,
        "rh_center": 6500,
        "spread": 350,
    },
    # --- Default Mode Network ---
    {
        "name": "mPFC (Medial Prefrontal)",
        "network": "Default Mode",
        "function": "Self-referential thought, social evaluation, future simulation",
        "hemisphere": "bilateral",
        "lh_center": 9200,
        "rh_center": 9200,
        "spread": 500,
    },
    {
        "name": "PCC/Precuneus",
        "network": "Default Mode",
        "function": "Autobiographical memory, spatial imagery, consciousness",
        "hemisphere": "bilateral",
        "lh_center": 9800,
        "rh_center": 9800,
        "spread": 500,
    },
    {
        "name": "Temporal Pole",
        "network": "Default Mode",
        "function": "Social and emotional knowledge, narrative comprehension",
        "hemisphere": "bilateral",
        "lh_center": 2100,
        "rh_center": 2100,
        "spread": 350,
    },
    # --- Limbic ---
    {
        "name": "OFC (Orbitofrontal)",
        "network": "Limbic",
        "function": "Reward evaluation, emotional regulation, value-based decisions",
        "hemisphere": "bilateral",
        "lh_center": 8800,
        "rh_center": 8800,
        "spread": 400,
    },
    {
        "name": "Temporal Fusiform Cortex",
        "network": "Limbic",
        "function": "Visual-emotional integration, category-specific recognition",
        "hemisphere": "bilateral",
        "lh_center": 1500,
        "rh_center": 1500,
        "spread": 350,
    },
    # --- Somatomotor ---
    {
        "name": "M1 (Primary Motor)",
        "network": "Somatomotor",
        "function": "Voluntary movement execution and fine motor control",
        "hemisphere": "bilateral",
        "lh_center": 5800,
        "rh_center": 5800,
        "spread": 400,
    },
    {
        "name": "S1 (Primary Somatosensory)",
        "network": "Somatomotor",
        "function": "Touch, pressure, temperature, and proprioception processing",
        "hemisphere": "bilateral",
        "lh_center": 5500,
        "rh_center": 5500,
        "spread": 400,
    },
    {
        "name": "SMA (Supplementary Motor)",
        "network": "Somatomotor",
        "function": "Motor sequence planning, bimanual coordination",
        "hemisphere": "bilateral",
        "lh_center": 6200,
        "rh_center": 6200,
        "spread": 350,
    },
]


NETWORK_COLORS = {
    "Visual": "#781286",
    "Auditory": "#E69422",
    "Language": "#4DAF4A",
    "Frontoparietal": "#FFFF33",
    "Dorsal Attention": "#377EB8",
    "Ventral Attention": "#FF7F00",
    "Default Mode": "#E41A1C",
    "Limbic": "#A65628",
    "Somatomotor": "#984EA3",
}


class ROIMapper:
    """Maps between vertex-level activations and region-level summaries."""

    def __init__(self, n_vertices_per_hemi: int = 10242):
        self.n_hemi = n_vertices_per_hemi
        self.n_vertices = n_vertices_per_hemi * 2
        self.profiles = self._build_profiles()

    def _build_profiles(self) -> list[np.ndarray]:
        """Build Gaussian spatial profiles for each brain region."""
        profiles = []
        indices = np.arange(self.n_hemi)

        for region in BRAIN_REGIONS:
            profile = np.zeros(self.n_vertices)
            spread = region["spread"]

            # Left hemisphere
            if region["lh_center"] is not None:
                lh = np.exp(-0.5 * ((indices - region["lh_center"]) / spread) ** 2)
                profile[: self.n_hemi] = lh

            # Right hemisphere
            if region["rh_center"] is not None:
                rh = np.exp(-0.5 * ((indices - region["rh_center"]) / spread) ** 2)
                profile[self.n_hemi :] = rh

            # Normalize peak to 1
            pmax = profile.max()
            if pmax > 0:
                profile /= pmax

            profiles.append(profile)

        return profiles

    def regions_to_vertices(self, region_weights: np.ndarray) -> np.ndarray:
        """Convert per-region weights (22,) to vertex-level activations (n_vertices,)."""
        vertex_activations = np.zeros(self.n_vertices)
        for weight, profile in zip(region_weights, self.profiles):
            vertex_activations += weight * profile
        return vertex_activations

    def vertices_to_regions(self, vertex_activations: np.ndarray) -> list[dict]:
        """Compute per-region activation from vertex array. Returns sorted list.

        Uses weighted mean (profile as weights) instead of simple mean over mask,
        then re-normalises the 22 regional values to span [0, 1] so the brain
        shows a full range of activations rather than everything converging to
        the global mean.
        """
        # 1. Compute raw weighted-mean activation per region
        raw = np.zeros(len(BRAIN_REGIONS))
        for i, (region, profile) in enumerate(zip(BRAIN_REGIONS, self.profiles)):
            mask = profile > 0.05          # wider mask, profile-weighted
            if mask.any():
                weights = profile[mask]
                raw[i] = float(np.average(vertex_activations[mask], weights=weights))
            else:
                raw[i] = 0.0

        # 2. Re-normalise across regions to span [0, 1]
        rmin, rmax = raw.min(), raw.max()
        if rmax - rmin > 1e-9:
            normed = (raw - rmin) / (rmax - rmin)
        else:
            normed = np.full_like(raw, 0.5)

        # 3. Apply power curve to spread out the middle range
        normed = np.power(normed, 0.6)

        results = []
        for i, region in enumerate(BRAIN_REGIONS):
            results.append(
                {
                    "name": region["name"],
                    "network": region["network"],
                    "hemisphere": region["hemisphere"],
                    "activation": round(float(normed[i]), 4),
                    "function": region["function"],
                }
            )
        return sorted(results, key=lambda x: x["activation"], reverse=True)

    def vertices_to_region_timeseries(
        self, activations: np.ndarray
    ) -> dict[str, list[float]]:
        """Compute per-region timeseries from (T, V) activation matrix.

        Uses profile-weighted means and per-timestep re-normalisation.
        """
        T = activations.shape[0]
        n_regions = len(BRAIN_REGIONS)
        raw = np.zeros((T, n_regions))

        for j, (region, profile) in enumerate(zip(BRAIN_REGIONS, self.profiles)):
            mask = profile > 0.05
            if mask.any():
                weights = profile[mask]
                for t in range(T):
                    raw[t, j] = np.average(activations[t, mask], weights=weights)

        # Re-normalise per timestep across regions
        for t in range(T):
            rmin, rmax = raw[t].min(), raw[t].max()
            if rmax - rmin > 1e-9:
                raw[t] = (raw[t] - rmin) / (rmax - rmin)
            else:
                raw[t] = 0.5
            raw[t] = np.power(raw[t], 0.6)

        timeseries = {}
        for j, region in enumerate(BRAIN_REGIONS):
            timeseries[region["name"]] = [round(float(raw[t, j]), 4) for t in range(T)]
        return timeseries

    def get_regions(self) -> list[dict]:
        """Return region metadata (no activations)."""
        return [
            {
                "name": r["name"],
                "network": r["network"],
                "hemisphere": r["hemisphere"],
                "function": r["function"],
            }
            for r in BRAIN_REGIONS
        ]
