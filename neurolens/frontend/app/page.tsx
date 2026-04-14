"use client";

import { useState, useMemo, lazy, Suspense } from "react";
import InputPanel from "./components/InputPanel";
import RegionPanel from "./components/RegionPanel";
import Timeline from "./components/Timeline";
import ColorLegend from "./components/ColorLegend";
import Explanation from "./components/Explanation";
import { predictText, predictAudio, predictVideo, getExplanation } from "./lib/api";
import type { PredictionResponse, RegionActivation } from "./lib/types";

const BrainViewer = lazy(() => import("./components/BrainViewer"));

/** Convert region array to name→activation map for the brain viewer */
function toRegionMap(regions: RegionActivation[]): Record<string, number> {
  const map: Record<string, number> = {};
  for (const r of regions) {
    map[r.name] = r.activation;
  }
  return map;
}

export default function Home() {
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [currentTimestep, setCurrentTimestep] = useState(0);
  const [currentRegions, setCurrentRegions] = useState<RegionActivation[]>([]);
  const [explanation, setExplanation] = useState<string | null>(null);
  const [isExplaining, setIsExplaining] = useState(false);
  const [highlightedNetwork, setHighlightedNetwork] = useState<string | null>(
    null
  );
  const [inputLabel, setInputLabel] = useState<string>("");

  // Region activation map for the 3D viewer
  const regionActivations = useMemo(
    () => toRegionMap(currentRegions),
    [currentRegions]
  );

  /** Shared logic after any modality prediction returns */
  function handlePredictionResult(result: PredictionResponse, label: string) {
    setPrediction(result);
    setCurrentTimestep(0);
    setCurrentRegions(result.regions);
    setInputLabel(label);
  }

  async function handleSubmitText(text: string) {
    setIsLoading(true);
    setError(null);
    setExplanation(null);
    try {
      const result = await predictText(text);
      handlePredictionResult(result, text);

      // Fire explanation request (non-blocking)
      setIsExplaining(true);
      getExplanation(text, result.regions)
        .then((resp) => setExplanation(resp.explanation))
        .catch(() => setExplanation(null))
        .finally(() => setIsExplaining(false));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setIsLoading(false);
    }
  }

  async function handleSubmitFile(file: File, mode: "audio" | "video") {
    setIsLoading(true);
    setError(null);
    setExplanation(null);
    try {
      const result =
        mode === "audio" ? await predictAudio(file) : await predictVideo(file);
      const label = `[${mode}] ${file.name}`;
      handlePredictionResult(result, label);

      // Build a text description for the LLM explainer
      const explainText = `${mode === "audio" ? "Audio" : "Video"} file "${file.name}" (${
        result.media_duration?.toFixed(1) ?? "?"
      }s). Top regions: ${result.regions
        .slice(0, 5)
        .map((r) => `${r.name} (${(r.activation * 100).toFixed(0)}%)`)
        .join(", ")}`;
      setIsExplaining(true);
      getExplanation(explainText, result.regions)
        .then((resp) => setExplanation(resp.explanation))
        .catch(() => setExplanation(null))
        .finally(() => setIsExplaining(false));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setIsLoading(false);
    }
  }

  async function handleTimestepChange(t: number) {
    if (!prediction) return;
    setCurrentTimestep(t);

    // Compute per-region activation for this timestep from region_timeseries
    const tsRegions: RegionActivation[] = prediction.regions.map((r) => {
      const ts = prediction.region_timeseries[r.name];
      return {
        ...r,
        activation: ts && ts[t] !== undefined ? ts[t] : r.activation,
      };
    });
    // Re-sort by activation descending
    tsRegions.sort((a, b) => b.activation - a.activation);
    setCurrentRegions(tsRegions);
  }

  return (
    <main className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="border-b border-neutral-800 px-6 py-3 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center text-white text-sm font-bold">
            N
          </div>
          <h1 className="text-lg font-semibold text-white tracking-tight">
            NeuroLens
          </h1>
          <span className="text-xs text-neutral-600 ml-1">
            Brain Response Explorer
          </span>
        </div>
        <span className="text-[10px] text-neutral-600 font-mono">
          powered by TRIBE v2
        </span>
      </header>

      {/* Input area */}
      <div className="px-6 py-4 border-b border-neutral-800 shrink-0">
        <InputPanel
          onSubmitText={handleSubmitText}
          onSubmitFile={handleSubmitFile}
          isLoading={isLoading}
        />
        {error && (
          <p className="text-red-400 text-xs mt-2">{error}</p>
        )}
      </div>

      {/* Main content */}
      <div className="flex-1 flex min-h-0">
        {/* Left: 3D Brain + Timeline */}
        <div className="flex-1 flex flex-col min-w-0 p-4 gap-4 overflow-y-auto">
          {/* Brain viewer */}
          <div className="relative h-[45vh] min-h-[250px] max-h-[450px]">
            <Suspense
              fallback={
                <div className="w-full h-full flex items-center justify-center text-neutral-600 text-sm">
                  Loading 3D viewer...
                </div>
              }
            >
              <BrainViewer
                regionActivations={regionActivations}
                autoRotate={!prediction}
              />
            </Suspense>
            <ColorLegend className="absolute bottom-3 left-3 right-3 max-w-xs" />

            {/* Stats overlay */}
            {prediction && (
              <div className="absolute top-3 left-3 flex gap-3">
                <span className="text-[10px] font-mono text-neutral-500 bg-black/50 px-2 py-1 rounded">
                  {prediction.modality}
                </span>
                <span className="text-[10px] font-mono text-neutral-500 bg-black/50 px-2 py-1 rounded">
                  {prediction.n_vertices.toLocaleString()} vertices
                </span>
                <span className="text-[10px] font-mono text-neutral-500 bg-black/50 px-2 py-1 rounded">
                  {prediction.n_timesteps} timesteps
                </span>
                {prediction.media_duration && (
                  <span className="text-[10px] font-mono text-neutral-500 bg-black/50 px-2 py-1 rounded">
                    {prediction.media_duration.toFixed(1)}s
                  </span>
                )}
              </div>
            )}
          </div>

          {/* Timeline + Explanation */}
          {prediction && (
            <div className="shrink-0 flex flex-col gap-3">
              <Timeline
                timeline={prediction.timeline}
                segments={prediction.segments}
                currentTimestep={currentTimestep}
                onTimestepChange={handleTimestepChange}
              />
              <Explanation
                explanation={explanation}
                isLoading={isExplaining}
              />
            </div>
          )}
        </div>

        {/* Right: Region panel */}
        <div className="w-80 border-l border-neutral-800 p-4 overflow-hidden flex flex-col">
          {prediction ? (
            <RegionPanel
              regions={currentRegions}
              highlightedNetwork={highlightedNetwork}
              onNetworkHover={setHighlightedNetwork}
            />
          ) : (
            <div className="flex-1 flex items-center justify-center">
              <p className="text-neutral-600 text-sm text-center leading-relaxed px-4">
                Enter text, upload audio, or upload video to see predicted brain region activations
              </p>
            </div>
          )}
        </div>
      </div>
    </main>
  );
}
