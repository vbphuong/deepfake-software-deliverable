"use client";

import { useState } from "react";
import VideoUploader from "@/components/VideoUploader";
import ResultCard, { DetectResult } from "@/components/ResultCard";
import ProgressBar from "@/components/ProgressBar";
import { detectVideo } from "@/lib/api";

type Stage = "idle" | "uploading" | "processing" | "done" | "error";

export default function HomePage() {
  const [stage, setStage] = useState<Stage>("idle");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<DetectResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);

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

  return (
    <main className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="border-b border-gray-800 px-6 py-4">
        <div className="max-w-4xl mx-auto flex items-center gap-3">
          <span className="text-2xl" aria-hidden="true">🔍</span>
          <div>
            <h1 className="text-xl font-bold tracking-tight">
              Deepfake Detector
            </h1>
            <p className="text-xs text-gray-400">
              Respiratory-speech synchrony analysis
            </p>
          </div>
          <span className="ml-auto text-xs bg-indigo-900/50 text-indigo-300 border border-indigo-700 rounded-full px-3 py-1">
            Research Preview
          </span>
        </div>
      </header>

      {/* Body */}
      <div className="flex-1 flex flex-col items-center px-4 py-10 gap-8 max-w-4xl mx-auto w-full">
        {/* Uploader */}
        <section className="w-full">
          <VideoUploader
            onFileSelected={handleFile}
            disabled={stage === "uploading" || stage === "processing"}
            currentFile={selectedFile}
          />
        </section>

        {/* Progress */}
        {(stage === "uploading" || stage === "processing") && (
          <section className="w-full">
            <ProgressBar
              progress={progress}
              stage={stage}
            />
          </section>
        )}

        {/* Result */}
        {stage === "done" && result && (
          <section className="w-full">
            <ResultCard result={result} onReset={handleReset} />
          </section>
        )}

        {/* Error */}
        {stage === "error" && error && (
          <section className="w-full bg-red-950/50 border border-red-700 rounded-xl p-6">
            <div className="flex items-start gap-3">
              <span className="text-red-400 text-xl mt-0.5">⚠️</span>
              <div className="flex-1">
                <h2 className="font-semibold text-red-300 mb-1">
                  Detection failed
                </h2>
                <p className="text-sm text-red-200">{error}</p>
              </div>
            </div>
            <button
              onClick={handleReset}
              className="mt-4 px-4 py-2 text-sm bg-red-800 hover:bg-red-700 rounded-lg transition-colors"
            >
              Try again
            </button>
          </section>
        )}

        {/* How it works */}
        {stage === "idle" && (
          <section className="w-full grid sm:grid-cols-3 gap-4 mt-4">
            {[
              {
                icon: "🎥",
                title: "Upload video",
                desc: "Select an MP4, MOV, AVI, or MKV file. Max 500 MB, first 30 s analysed.",
              },
              {
                icon: "🫁",
                title: "Signal analysis",
                desc: "The model extracts 10 Hz respiratory-speech synchrony signals from shoulders and audio.",
              },
              {
                icon: "🧠",
                title: "AI verdict",
                desc: "A two-stage SSL+MIL model predicts whether breathing and speech are naturally coupled.",
              },
            ].map((item) => (
              <div
                key={item.title}
                className="bg-gray-800/60 border border-gray-700 rounded-xl p-5"
              >
                <div className="text-3xl mb-3">{item.icon}</div>
                <h3 className="font-semibold text-sm mb-1">{item.title}</h3>
                <p className="text-xs text-gray-400 leading-relaxed">
                  {item.desc}
                </p>
              </div>
            ))}
          </section>
        )}
      </div>

      {/* Footer */}
      <footer className="border-t border-gray-800 px-6 py-4 text-center text-xs text-gray-500">
        COS40006 Research Project — Swinburne University of Technology
      </footer>
    </main>
  );
}
