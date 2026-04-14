interface ColorLegendProps {
  className?: string;
}

export default function ColorLegend({ className = "" }: ColorLegendProps) {
  return (
    <div className={`flex items-center gap-2 ${className}`}>
      <span className="text-[10px] text-neutral-500">Low</span>
      <div
        className="h-2 flex-1 rounded-full"
        style={{
          background:
            "linear-gradient(to right, #3a3a45, #20598a, #33c078, #f0d020, #e64a19)",
        }}
      />
      <span className="text-[10px] text-neutral-500">High</span>
    </div>
  );
}
