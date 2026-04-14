const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

import type {
  AtlasResponse,
  BrainMeshResponse,
  ExplainResponse,
  PredictionResponse,
  RegionActivation,
  TimestepResponse,
} from "./types";

export async function predictText(text: string): Promise<PredictionResponse> {
  const res = await fetch(`${API_BASE}/api/predict/text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) throw new Error(`Prediction failed: ${res.statusText}`);
  return res.json();
}

export async function predictAudio(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE}/api/predict/audio`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

export async function predictVideo(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE}/api/predict/video`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

export async function getTimestep(
  predictionId: string,
  t: number
): Promise<TimestepResponse> {
  const res = await fetch(
    `${API_BASE}/api/predict/${predictionId}/timestep/${t}`
  );
  if (!res.ok) throw new Error(`Timestep fetch failed: ${res.statusText}`);
  return res.json();
}

export async function getBrainMesh(): Promise<BrainMeshResponse> {
  const res = await fetch(`${API_BASE}/api/brain/mesh`);
  if (!res.ok) throw new Error(`Mesh fetch failed: ${res.statusText}`);
  return res.json();
}

export async function getAtlasRegions(): Promise<AtlasResponse> {
  const res = await fetch(`${API_BASE}/api/atlas/regions`);
  if (!res.ok) throw new Error(`Atlas fetch failed: ${res.statusText}`);
  return res.json();
}

export async function getExplanation(
  text: string,
  regions: RegionActivation[]
): Promise<ExplainResponse> {
  const res = await fetch(`${API_BASE}/api/explain`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, regions }),
  });
  if (!res.ok) throw new Error(`Explanation failed: ${res.statusText}`);
  return res.json();
}
