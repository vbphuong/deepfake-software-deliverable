"use client";

import { useState } from "react";
import VideoUploader from "@/components/VideoUploader";
import ResultCard, { DetectResult } from "@/components/ResultCard";
import ProgressBar from "@/components/ProgressBar";
import { detectVideo } from "@/lib/api";
import { Card, StatusBadge } from "@/components/ui";

type Stage = "idle" | "uploading" | "processing" | "done" | "error";

type HistoryEntry = {
  id: number;
  fileName: string;
  result: DetectResult;
  timestamp: Date;
};

export default function DetectPage() {
  const [stage, setStage] = useState<Stage>("idle");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<DetectResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [historyCounter, setHistoryCounter] = useState(0);

  const handleFile = async (file: File) => {
    setSelectedFile(file);
    setResult(null);
    setError(null);
    setStage("uploading");
    setProgress(0);

    try {
      const data = await detectVideo(file, (pct) => {
        if (pct < 100) {
          setStage("uploading");
        } else {
          setStage("processing");
        }
        setProgress(pct);
      });

      setResult(data);
      setStage("done");

      // Add to history (keep last 5)
      setHistoryCounter((c) => {
        const newId = c + 1;
        setHistory((prev) =>
          [
            {
              id: newId,
              fileName: file.name,
              result: data,
              timestamp: new Date(),
            },
            ...prev,
          ].slice(0, 5)
        );
        return newId;
      });
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : "An unknown error occurred.";
      setError(message);
      setStage("error");
    }
  };

  const handleReset = () => {
    setStage("idle");
    setProgress(0);
    setResult(null);
    setError(null);
    setSelectedFile(null);
  };

  const isLoading = stage === "uploading" || stage === "processing";

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 py-8">
      {/* Page header */}
      <div className="mb-8">
        <div className="flex items-center gap-2 mb-2">
          <span className="section-label">Workspace</span>
          <span className="w-1 h-1 rounded-full bg-content-muted" />
          <StatusBadge variant="warn" size="sm" showDot>
            Research Preview
          </StatusBadge>
        </div>
        <h1 className="text-2xl font-bold text-content-heading">
          Deepfake Detection
        </h1>
        <p className="mt-1 text-sm text-content-muted">
          Upload a video to analyse respiratory-speech synchrony with our SSL+MIL model.
        </p>
      </div>

      {/* Workspace: 2-column layout */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6 items-start">
        {/* Left: Input + Preview (60%) */}
        <div className="lg:col-span-3 flex flex-col gap-5">
          <Card className="p-6">
            <h2 className="text-sm font-semibold text-content-heading mb-4">
              Upload Video
            </h2>
            <VideoUploader
              onFileSelected={handleFile}
              disabled={isLoading}
              currentFile={selectedFile}
            />
          </Card>

          {/* Progress state */}
          {isLoading && (
            <div className="animate-fade-in">
              <ProgressBar progress={progress} stage={stage as "uploading" | "processing"} />
            </div>
          )}

          {/* Error state */}
          {stage === "error" && error && (
            <Card className="p-5 border-status-fake-border bg-status-fake-bg animate-slide-up">
              <div className="flex items-start gap-3">
                <div className="w-8 h-8 rounded-full bg-status-fake-accent/10 flex items-center justify-center shrink-0">
                  <svg
                    width="16"
                    height="16"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="#EF4444"
                    strokeWidth="2"
                    strokeLinecap="round"
                  >
                    <circle cx="12" cy="12" r="10" />
                    <path d="M12 8v4M12 16h.01" />
                  </svg>
                </div>
                <div className="flex-1">
                  <h3 className="text-sm font-semibold text-status-fake-text mb-0.5">
                    Detection failed
                  </h3>
                  <p className="text-sm text-status-fake-text/80">{error}</p>
                </div>
              </div>
              <button
                onClick={handleReset}
                className="mt-4 btn-secondary text-xs py-2"
              >
                Try again
              </button>
            </Card>
          )}

          {/* How it works — shown only in idle state */}
          {stage === "idle" && (
            <Card className="p-6 animate-fade-in">
              <h2 className="text-sm font-semibold text-content-heading mb-4">
                How it works
              </h2>
              <ol className="space-y-4">
                {[
                  {
                    step: "01",
                    title: "Upload your video",
                    desc: "Select MP4, MOV, AVI, MKV, or WebM. Max 500 MB — the first 30 s is analysed.",
                    color: "bg-brand/8 text-brand",
                  },
                  {
                    step: "02",
                    title: "Signal extraction",
                    desc: "The model extracts 10 Hz respiratory signals from shoulder motion + audio track.",
                    color: "bg-purple-50 text-purple-600",
                  },
                  {
                    step: "03",
                    title: "AI verdict",
                    desc: "SSL+MIL model scores respiratory-speech coupling. Score near 0 = real, near 1 = deepfake.",
                    color: "bg-emerald-50 text-emerald-600",
                  },
                ].map(({ step, title, desc, color }) => (
                  <li key={step} className="flex items-start gap-4">
                    <span
                      className={[
                        "w-8 h-8 rounded-lg flex items-center justify-center text-xs font-bold shrink-0 font-mono",
                        color,
                      ].join(" ")}
                    >
                      {step}
                    </span>
                    <div>
                      <p className="text-sm font-semibold text-content-heading">
                        {title}
                      </p>
                      <p className="text-xs text-content-muted mt-0.5 leading-relaxed">
                        {desc}
                      </p>
                    </div>
                  </li>
                ))}
              </ol>
            </Card>
          )}
        </div>

        {/* Right: Results panel (40%) */}
        <div className="lg:col-span-2 flex flex-col gap-5">
          {/* Result card */}
          {stage === "done" && result ? (
            <div className="animate-slide-up">
              <ResultCard result={result} onReset={handleReset} />
            </div>
          ) : (
            <Card className="p-6">
              {/* Empty state */}
              <div className="flex flex-col items-center justify-center py-12 text-center gap-3">
                <div className="w-14 h-14 rounded-2xl bg-surface-subtle border border-[#E2E8F0] flex items-center justify-center">
                  <svg
                    width="22"
                    height="22"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="#94A3B8"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <path d="M9 17H5a2 2 0 01-2-2V5a2 2 0 012-2h11a2 2 0 012 2v3" />
                    <path d="M13 21l9-9-3-3-9 9v3h3z" />
                  </svg>
                </div>
                <div>
                  <p className="text-sm font-semibold text-content-heading">
                    {isLoading ? "Analysing…" : "Awaiting input"}
                  </p>
                  <p className="text-xs text-content-muted mt-1">
                    {isLoading
                      ? "Results will appear here once complete."
                      : "Upload a video to see the detection result."}
                  </p>
                </div>
              </div>
            </Card>
          )}

          {/* History log */}
          {history.length > 0 && (
            <Card className="p-5">
              <h2 className="text-sm font-semibold text-content-heading mb-3">
                Recent analyses
              </h2>
              <ul className="space-y-2">
                {history.map((entry) => (
                  <li
                    key={entry.id}
                    className="flex items-center justify-between gap-3 py-2 border-b border-[#F1F5F9] last:border-0"
                  >
                    <div className="flex-1 min-w-0">
                      <p className="text-xs font-medium text-content-heading truncate">
                        {entry.fileName}
                      </p>
                      <p className="text-[11px] text-content-muted font-mono">
                        {entry.timestamp.toLocaleTimeString()}
                      </p>
                    </div>
                    <StatusBadge
                      variant={entry.result.label === "REAL" ? "real" : "fake"}
                      size="sm"
                      showDot
                    >
                      {entry.result.label}
                    </StatusBadge>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
