"use client";

import type { RegionActivation } from "../lib/types";

const NETWORK_COLORS: Record<string, string> = {
  Visual: "#781286",
  Auditory: "#E69422",
  Language: "#4DAF4A",
  Frontoparietal: "#FFFF33",
  "Dorsal Attention": "#377EB8",
  "Ventral Attention": "#FF7F00",
  "Default Mode": "#E41A1C",
  Limbic: "#A65628",
  Somatomotor: "#984EA3",
};

interface RegionPanelProps {
  regions: RegionActivation[];
  highlightedNetwork: string | null;
  onNetworkHover: (network: string | null) => void;
}

export default function RegionPanel({
  regions,
  highlightedNetwork,
  onNetworkHover,
}: RegionPanelProps) {
  const maxAct = regions.length > 0 ? regions[0].activation : 1;

  return (
    <div className="flex flex-col gap-1 overflow-y-auto max-h-full pr-1">
      <h3 className="text-sm font-semibold text-neutral-400 uppercase tracking-wider mb-1">
        Region Activation
      </h3>
      {regions.map((r) => {
        const pct = maxAct > 0 ? (r.activation / maxAct) * 100 : 0;
        const color = NETWORK_COLORS[r.network] || "#888";
        const dimmed =
          highlightedNetwork !== null && highlightedNetwork !== r.network;

        return (
          <div
            key={r.name}
            className={`rounded-lg px-3 py-2 transition-opacity ${
              dimmed ? "opacity-30" : "opacity-100"
            }`}
            style={{ backgroundColor: "rgba(255,255,255,0.04)" }}
            onMouseEnter={() => onNetworkHover(r.network)}
            onMouseLeave={() => onNetworkHover(null)}
          >
            <div className="flex items-center justify-between mb-1">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className="w-2.5 h-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: color }}
                />
                <span className="text-xs font-medium text-neutral-200 truncate">
                  {r.name}
                </span>
              </div>
              <span className="text-xs font-mono text-neutral-400 ml-2 shrink-0">
                {(r.activation * 100).toFixed(0)}%
              </span>
            </div>
            {/* Bar */}
            <div className="h-1.5 rounded-full bg-neutral-800 overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-500"
                style={{ width: `${pct}%`, backgroundColor: color }}
              />
            </div>
            {/* Function tooltip */}
            <p className="text-[10px] text-neutral-500 mt-1 leading-tight">
              {r.function}
            </p>
          </div>
        );
      })}
    </div>
  );
}
