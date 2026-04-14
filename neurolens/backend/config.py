import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    # Model settings
    use_mock: bool = field(
        default_factory=lambda: os.environ.get("NEUROLENS_USE_MOCK", "true").lower() == "true"
    )
    model_path: str = "./cache"
    device: str = field(
        default_factory=lambda: os.environ.get("NEUROLENS_DEVICE", "auto")
    )

    # TRIBE v2 settings
    tribe_checkpoint: str = field(
        default_factory=lambda: os.environ.get("TRIBE_CHECKPOINT", "./tribe_model")
    )
    tribe_cache_folder: str = field(
        default_factory=lambda: os.environ.get("TRIBE_CACHE", "./cache")
    )

    # Brain geometry
    n_vertices: int = 20484  # fsaverage5: 10242 per hemisphere
    n_vertices_per_hemi: int = 10242

    # Temporal settings
    tr_duration: float = 2.0  # seconds per timestep
    words_per_tr: int = 5  # ~natural speech rate

    # LLM explanation (OpenRouter)
    openrouter_api_key: str = field(
        default_factory=lambda: os.environ.get("OPENROUTER_API_KEY", "")
    )
    openrouter_model: str = "google/gemma-3-27b-it:free"

    # Server
    cors_origins: list[str] = field(
        default_factory=lambda: ["http://localhost:3000"]
    )
    host: str = "0.0.0.0"
    port: int = 8000

    # Cache
    max_cached_predictions: int = 20


settings = Settings()
