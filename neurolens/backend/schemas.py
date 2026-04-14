from pydantic import BaseModel


class TextPredictRequest(BaseModel):
    text: str


class RegionActivation(BaseModel):
    name: str
    network: str
    hemisphere: str
    activation: float
    function: str


class SegmentInfo(BaseModel):
    index: int
    text: str
    start_time: float
    end_time: float


class PredictionResponse(BaseModel):
    prediction_id: str
    modality: str  # "text", "audio", or "video"
    n_timesteps: int
    n_vertices: int
    vertex_activations: list[float]  # temporal mean, length = n_vertices
    regions: list[RegionActivation]  # sorted by activation (descending)
    region_timeseries: dict[str, list[float]]  # region_name -> per-timestep values
    timeline: list[float]  # global engagement per timestep
    segments: list[SegmentInfo]
    media_duration: float | None = None  # seconds, for audio/video


class TimestepResponse(BaseModel):
    timestep: int
    vertex_activations: list[float]


class BrainMeshHemisphere(BaseModel):
    vertices: list[list[float]]  # [[x, y, z], ...]
    faces: list[list[int]]  # [[i, j, k], ...]


class BrainMeshResponse(BaseModel):
    left: BrainMeshHemisphere
    right: BrainMeshHemisphere


class RegionInfo(BaseModel):
    name: str
    network: str
    hemisphere: str
    function: str


class AtlasResponse(BaseModel):
    regions: list[RegionInfo]
    networks: list[str]
    network_colors: dict[str, str]


class ExplainRequest(BaseModel):
    text: str
    regions: list[RegionActivation]


class ExplainResponse(BaseModel):
    explanation: str
    model: str = "fallback"
