"use client";

import { useState, useRef } from "react";

type InputMode = "text" | "audio" | "video";

const SAMPLE_TEXTS: { label: string; text: string }[] = [
  {
    label: "Visual scene",
    text: "The sun dipped below the horizon, painting the sky in brilliant shades of orange and deep purple. A lone sailboat drifted across the glassy water, its white sail catching the last golden rays of light. The distant mountains stood dark against the colorful sky.",
  },
  {
    label: "Emotional story",
    text: "She held the letter in trembling hands, reading the words her late father had written years ago. Tears blurred her vision as memories of their last conversation flooded back — the laughter, the unspoken love, the goodbye she never got to say. Her heart ached with grief, yet a warmth of gratitude slowly bloomed inside her.",
  },
  {
    label: "Action sequence",
    text: "He sprinted down the narrow alley, his feet pounding against the wet pavement. A loud crash echoed behind him as he leaped over a fallen crate and grabbed the fire escape ladder. His muscles burned as he climbed, pulling himself onto the rooftop just as the door below burst open.",
  },
  {
    label: "Abstract thinking",
    text: "Consider whether consciousness is an emergent property of complex information processing. If we built a machine that perfectly simulated every neuron in a human brain, would it experience subjective awareness? The hard problem of consciousness suggests there may be something fundamentally beyond computation.",
  },
];

const AUDIO_ACCEPT = ".mp3,.wav,.ogg,.flac,.aac,.m4a,.wma,.webm";
const VIDEO_ACCEPT = ".mp4,.avi,.mov,.mkv,.webm,.wmv,.flv,.m4v";

interface InputPanelProps {
  onSubmitText: (text: string) => void;
  onSubmitFile: (file: File, mode: "audio" | "video") => void;
  isLoading: boolean;
}

export default function InputPanel({
  onSubmitText,
  onSubmitFile,
  isLoading,
}: InputPanelProps) {
  const [mode, setMode] = useState<InputMode>("text");
  const [text, setText] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  function handleTextSubmit() {
    const t = text.trim();
    if (t) onSubmitText(t);
  }

  function handleFileSubmit() {
    if (selectedFile && (mode === "audio" || mode === "video")) {
      onSubmitFile(selectedFile, mode);
    }
  }

  function handleFileSelect(file: File | undefined) {
    if (!file) return;
    setSelectedFile(file);
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFileSelect(file);
  }

  function formatFileSize(bytes: number): string {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  const tabs: { key: InputMode; label: string; icon: string }[] = [
    { key: "text", label: "Text", icon: "T" },
    { key: "audio", label: "Audio", icon: "♪" },
    { key: "video", label: "Video", icon: "▶" },
  ];

  return (
    <div className="flex flex-col gap-3">
      {/* Mode Tabs */}
      <div className="flex gap-1 bg-neutral-900 rounded-lg p-1 w-fit">
        {tabs.map((tab) => (
          <button
            key={tab.key}
            onClick={() => {
              setMode(tab.key);
              setSelectedFile(null);
            }}
            className={`px-4 py-1.5 rounded-md text-sm font-medium transition flex items-center gap-1.5 ${
              mode === tab.key
                ? "bg-neutral-700 text-white"
                : "text-neutral-500 hover:text-neutral-300"
            }`}
          >
            <span className="text-xs">{tab.icon}</span>
            {tab.label}
          </button>
        ))}
      </div>

      {/* Text Input */}
      {mode === "text" && (
        <>
          <textarea
            className="w-full h-32 rounded-xl bg-neutral-900 border border-neutral-700 px-4 py-3 text-sm text-neutral-200 placeholder-neutral-600 resize-none focus:outline-none focus:border-neutral-500 transition"
            placeholder="Paste an article, story, or any text here..."
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey))
                handleTextSubmit();
            }}
          />

          <div className="flex items-center gap-2 flex-wrap">
            <button
              onClick={handleTextSubmit}
              disabled={isLoading || !text.trim()}
              className="px-5 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-500 disabled:opacity-40 disabled:cursor-not-allowed transition"
            >
              {isLoading ? <LoadingSpinner label="Predicting..." /> : "Analyze Brain Response"}
            </button>

            <span className="text-xs text-neutral-600">or try:</span>
            {SAMPLE_TEXTS.map((s) => (
              <button
                key={s.label}
                onClick={() => {
                  setText(s.text);
                  onSubmitText(s.text);
                }}
                disabled={isLoading}
                className="px-3 py-1 rounded-full border border-neutral-700 text-xs text-neutral-400 hover:border-neutral-500 hover:text-neutral-200 disabled:opacity-40 transition"
              >
                {s.label}
              </button>
            ))}
          </div>
        </>
      )}

      {/* Audio / Video Uploader */}
      {(mode === "audio" || mode === "video") && (
        <>
          <div
            className={`rounded-xl border-2 border-dashed px-6 py-8 flex flex-col items-center gap-3 transition cursor-pointer ${
              dragOver
                ? "border-blue-500 bg-blue-500/10"
                : selectedFile
                ? "border-neutral-600 bg-neutral-900"
                : "border-neutral-700 bg-neutral-900 hover:border-neutral-500"
            }`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept={mode === "audio" ? AUDIO_ACCEPT : VIDEO_ACCEPT}
              className="hidden"
              onChange={(e) => handleFileSelect(e.target.files?.[0])}
            />

            {selectedFile ? (
              <div className="flex items-center gap-3">
                <span className="text-2xl">
                  {mode === "audio" ? "🎵" : "🎬"}
                </span>
                <div>
                  <p className="text-sm text-neutral-200 font-medium">
                    {selectedFile.name}
                  </p>
                  <p className="text-xs text-neutral-500">
                    {formatFileSize(selectedFile.size)}
                  </p>
                </div>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedFile(null);
                  }}
                  className="ml-2 text-neutral-500 hover:text-neutral-300 text-sm"
                >
                  ✕
                </button>
              </div>
            ) : (
              <>
                <span className="text-3xl text-neutral-600">
                  {mode === "audio" ? "🎵" : "🎬"}
                </span>
                <p className="text-sm text-neutral-400">
                  Drop a {mode} file here, or{" "}
                  <span className="text-blue-400">browse</span>
                </p>
                <p className="text-xs text-neutral-600">
                  {mode === "audio"
                    ? "MP3, WAV, OGG, FLAC, AAC, M4A (max 100 MB)"
                    : "MP4, AVI, MOV, MKV, WebM (max 100 MB)"}
                </p>
              </>
            )}
          </div>

          <button
            onClick={handleFileSubmit}
            disabled={isLoading || !selectedFile}
            className="px-5 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-500 disabled:opacity-40 disabled:cursor-not-allowed transition w-fit"
          >
            {isLoading ? (
              <LoadingSpinner label="Processing..." />
            ) : (
              `Analyze ${mode === "audio" ? "Audio" : "Video"} Response`
            )}
          </button>
        </>
      )}
    </div>
  );
}

function LoadingSpinner({ label }: { label: string }) {
  return (
    <span className="flex items-center gap-2">
      <span className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
      {label}
    </span>
  );
}
