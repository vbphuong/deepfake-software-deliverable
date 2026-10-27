"use client";

import { DetectResponse } from "@/lib/api";

export type DetectResult = DetectResponse;

interface Props {
  result: DetectResult;
  onReset: () => void;
}

function ConfidenceBar({ value }: { value: number }) {
  const pct = Math.round(value * 100);
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-xs text-gray-400">
        <span>Confidence</span>
        <span className="font-mono font-medium text-gray-200">{pct}%</span>
      </div>
      <div className="h-2.5 w-full rounded-full bg-gray-700 overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-700"
          style={{
            width: `${pct}%`,
            background: `linear-gradient(to right, #6366f1, ${pct > 50 ? "#ef4444" : "#22c55e"})`,
          }}
        />
      </div>
    </div>
  );
}

function ScoreGauge({ score }: { score: number }) {
  const pct = Math.round(score * 100);
  // Colour transitions from green (real) to red (deepfake)
  const hue = Math.round((1 - score) * 120); // 120=green → 0=red
  const colour = `hsl(${hue}, 70%, 55%)`;

  return (
    <div className="flex flex-col items-center gap-1">
      <div
        className="text-5xl font-black tabular-nums"
        style={{ color: colour }}
      >
        {pct}
      </div>
      <div className="text-xs text-gray-400">Deepfake score (0 = real)</div>
    </div>
  );
}

export default function ResultCard({ result, onReset }: Props) {
  const isDeepfake = result.label === "DEEPFAKE";

  const labelColour = isDeepfake
    ? "text-red-400 border-red-700 bg-red-950/40"
    : "text-green-400 border-green-700 bg-green-950/40";

  const cardBorder = isDeepfake ? "border-red-800" : "border-green-800";

  return (
    <div
      className={`w-full rounded-2xl border-2 ${cardBorder} bg-gray-800/60 p-6 space-y-6`}
    >
      {/* Header */}
      <div className="flex items-start justify-between gap-4">
        <div className="space-y-1">
          <p className="text-xs uppercase tracking-widest text-gray-400 font-medium">
            Detection result
          </p>
          <div
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl border text-2xl font-black tracking-wide ${labelColour}`}
          >
            <span aria-hidden="true">{isDeepfake ? "🚨" : "✅"}</span>
            {result.label}
          </div>
        </div>

        <ScoreGauge score={result.score} />
      </div>

      {/* Confidence bar */}
      <ConfidenceBar value={result.confidence} />

      {/* Stats grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-sm">
        <Stat
          label="Raw score"
          value={result.score.toFixed(3)}
          mono
        />
        <Stat
          label="Duration analysed"
          value={`${result.duration_s.toFixed(1)} s`}
        />
        <Stat
          label="Segments analysed"
          value={String(result.segments_analyzed)}
        />
      </div>

      {/* Warning */}
      {result.warning && (
        <div className="flex items-start gap-3 bg-yellow-950/40 border border-yellow-700 rounded-xl p-4">
          <span className="text-yellow-400 text-lg shrink-0">⚠️</span>
          <p className="text-sm text-yellow-200">{result.warning}</p>
        </div>
      )}

      {/* Interpretation note */}
      <div className="bg-gray-700/40 rounded-xl p-4 text-xs text-gray-400 leading-relaxed">
        <strong className="text-gray-300">How to interpret:</strong> A score
        near <span className="text-green-400 font-semibold">0</span> means
        natural respiratory-speech coupling (likely real). A score near{" "}
        <span className="text-red-400 font-semibold">1</span> indicates broken
        coupling (likely deepfake). Scores near 0.5 are uncertain.
      </div>

      {/* Reset button */}
      <button
        onClick={onReset}
        className="w-full py-2.5 rounded-xl bg-gray-700 hover:bg-gray-600 transition-colors text-sm font-medium"
      >
        Analyse another video
      </button>
    </div>
  );
}

function Stat({
  label,
  value,
  mono = false,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div className="bg-gray-700/50 rounded-lg px-3 py-2.5">
      <p className="text-xs text-gray-400 mb-0.5">{label}</p>
      <p className={`text-sm font-semibold text-gray-100 ${mono ? "font-mono" : ""}`}>
        {value}
      </p>
    </div>
  );
}
