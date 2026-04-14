"use client";

import { useRef, useEffect } from "react";
import type { SegmentInfo } from "../lib/types";

interface TimelineProps {
  timeline: number[];
  segments: SegmentInfo[];
  currentTimestep: number;
  onTimestepChange: (t: number) => void;
}

export default function Timeline({
  timeline,
  segments,
  currentTimestep,
  onTimestepChange,
}: TimelineProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const maxVal = Math.max(...timeline, 0.001);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || timeline.length === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.scale(dpr, dpr);

    const barW = w / timeline.length;
    const pad = Math.max(1, barW * 0.1);

    ctx.clearRect(0, 0, w, h);

    for (let i = 0; i < timeline.length; i++) {
      const norm = timeline[i] / maxVal;
      const barH = Math.max(2, norm * (h - 4));
      const x = i * barW + pad / 2;
      const y = h - barH - 2;

      const isCurrent = i === currentTimestep;

      // Gradient fill
      const grad = ctx.createLinearGradient(x, y + barH, x, y);
      if (isCurrent) {
        grad.addColorStop(0, "#3b82f6");
        grad.addColorStop(1, "#60a5fa");
      } else {
        grad.addColorStop(0, "rgba(120, 18, 134, 0.7)");
        grad.addColorStop(1, "rgba(120, 18, 134, 0.3)");
      }
      ctx.fillStyle = grad;

      ctx.beginPath();
      ctx.roundRect(x, y, barW - pad, barH, 2);
      ctx.fill();
    }
  }, [timeline, currentTimestep, maxVal]);

  function handleClick(e: React.MouseEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current;
    if (!canvas || timeline.length === 0) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const idx = Math.floor((x / rect.width) * timeline.length);
    if (idx >= 0 && idx < timeline.length) {
      onTimestepChange(idx);
    }
  }

  const seg = segments[currentTimestep];

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-neutral-400 uppercase tracking-wider">
          Engagement Timeline
        </h3>
        <div className="flex items-center gap-3">
          <button
            onClick={() => onTimestepChange(Math.max(0, currentTimestep - 1))}
            disabled={currentTimestep <= 0}
            className="text-neutral-400 hover:text-white disabled:opacity-30 text-sm px-1"
          >
            ◀
          </button>
          <span className="text-xs font-mono text-neutral-400">
            {currentTimestep + 1} / {timeline.length}
          </span>
          <button
            onClick={() =>
              onTimestepChange(
                Math.min(timeline.length - 1, currentTimestep + 1)
              )
            }
            disabled={currentTimestep >= timeline.length - 1}
            className="text-neutral-400 hover:text-white disabled:opacity-30 text-sm px-1"
          >
            ▶
          </button>
        </div>
      </div>
      <canvas
        ref={canvasRef}
        className="w-full h-16 cursor-pointer rounded-lg"
        style={{ backgroundColor: "rgba(255,255,255,0.03)" }}
        onClick={handleClick}
      />
      {seg && (
        <p className="text-xs text-neutral-500 italic truncate">
          &ldquo;{seg.text}&rdquo;
        </p>
      )}
    </div>
  );
}
