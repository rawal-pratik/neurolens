export interface RegionActivation {
  name: string;
  network: string;
  hemisphere: string;
  activation: number;
  function: string;
}

export interface SegmentInfo {
  index: number;
  text: string;
  start_time: number;
  end_time: number;
}

export interface PredictionResponse {
  prediction_id: string;
  modality: "text" | "audio" | "video";
  n_timesteps: number;
  n_vertices: number;
  vertex_activations: number[];
  regions: RegionActivation[];
  region_timeseries: Record<string, number[]>;
  timeline: number[];
  segments: SegmentInfo[];
  media_duration?: number;
}

export interface TimestepResponse {
  timestep: number;
  vertex_activations: number[];
}

export interface BrainMeshHemisphere {
  vertices: number[][];
  faces: number[][];
}

export interface BrainMeshResponse {
  left: BrainMeshHemisphere;
  right: BrainMeshHemisphere;
}

export interface RegionInfo {
  name: string;
  network: string;
  hemisphere: string;
  function: string;
}

export interface AtlasResponse {
  regions: RegionInfo[];
  networks: string[];
  network_colors: Record<string, string>;
}

export interface ExplainResponse {
  explanation: string;
}
