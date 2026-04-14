"use client";

interface ExplanationProps {
  explanation: string | null;
  isLoading: boolean;
}

export default function Explanation({ explanation, isLoading }: ExplanationProps) {
  if (isLoading) {
    return (
      <div className="rounded-xl p-4" style={{ backgroundColor: "rgba(255,255,255,0.03)" }}>
        <h3 className="text-sm font-semibold text-neutral-400 uppercase tracking-wider mb-2">
          Neural Explanation
        </h3>
        <div className="flex items-center gap-2 text-neutral-500 text-sm">
          <span className="w-3.5 h-3.5 border-2 border-neutral-600 border-t-neutral-300 rounded-full animate-spin" />
          Generating explanation...
        </div>
      </div>
    );
  }

  if (!explanation) return null;

  // Render markdown bold (**text**) as <strong>
  const rendered = explanation.replace(
    /\*\*(.+?)\*\*/g,
    '<strong class="text-neutral-200">$1</strong>'
  );

  return (
    <div className="rounded-xl p-4" style={{ backgroundColor: "rgba(255,255,255,0.03)" }}>
      <h3 className="text-sm font-semibold text-neutral-400 uppercase tracking-wider mb-2">
        Neural Explanation
      </h3>
      <p
        className="text-sm text-neutral-400 leading-relaxed"
        dangerouslySetInnerHTML={{ __html: rendered }}
      />
      <p className="text-[10px] text-neutral-600 mt-2 italic">
        Model prediction — not a real brain scan
      </p>
    </div>
  );
}
