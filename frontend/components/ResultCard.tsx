"use client";

import { DetectResponse } from "@/lib/api";

// ── Type alias preserved ─────────────────────────────────────────────
export type DetectResult = DetectResponse;

interface Props {
  result: DetectResult;
  onReset: () => void;
}

// ── Sub-components ───────────────────────────────────────────────────
function ConfidenceBar({ value, isDeepfake }: { value: number; isDeepfake: boolean }) {
  const pct = Math.round(value * 100);
  return (
    <div className="space-y-1.5">
      <div className="flex justify-between text-xs text-content-muted">
        <span>Confidence</span>
        <span className={["font-mono font-semibold", isDeepfake ? "text-status-fake-accent" : "text-status-real-accent"].join(" ")}>
          {pct}%
        </span>
      </div>
      <div className="h-2 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-700"
          style={{
            width: `${pct}%`,
            backgroundColor: isDeepfake ? "#EF4444" : "#10B981",
          }}
        />
      </div>
    </div>
  );
}

function ScoreGauge({ score }: { score: number }) {
  const pct = Math.round(score * 100);
  // 120 = green (real) → 0 = red (deepfake)
  const hue = Math.round((1 - score) * 120);
  const colour = `hsl(${hue}, 60%, 42%)`;

  return (
    <div className="flex flex-col items-center gap-0.5">
      <div
        className="text-4xl font-black tabular-nums font-mono leading-none"
        style={{ color: colour }}
      >
        {pct}
      </div>
      <div className="text-[11px] text-content-muted">/ 100 deepfake score</div>
    </div>
  );
}

// ── Main component (all rendering logic preserved) ───────────────────
export default function ResultCard({ result, onReset }: Props) {
  const isDeepfake = result.label === "DEEPFAKE";

  const headerBg = isDeepfake
    ? "bg-status-fake-bg border-status-fake-border"
    : "bg-status-real-bg border-status-real-border";

  const labelColor = isDeepfake
    ? "text-status-fake-text"
    : "text-status-real-text";

  return (
    <div className="w-full bg-white border border-[#E2E8F0] rounded-xl shadow-card space-y-5 overflow-hidden">
      {/* Verdict header */}
      <div className={["p-5 border-b", headerBg].join(" ")}>
        <p className="section-label mb-2">Detection result</p>
        <div className="flex items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <span
                className={[
                  "w-2.5 h-2.5 rounded-full shrink-0",
                  isDeepfake ? "bg-status-fake-accent" : "bg-status-real-accent",
                ].join(" ")}
              />
              <span className={["text-2xl font-black tracking-wide", labelColor].join(" ")}>
                {result.label}
              </span>
            </div>
            <p className="text-xs text-content-muted">
              {isDeepfake
                ? "Respiratory-speech coupling anomaly detected."
                : "Natural respiratory-speech coupling detected."}
            </p>
          </div>
          <ScoreGauge score={result.score} />
        </div>
      </div>

      <div className="px-5 pb-5 space-y-5">
        {/* Confidence bar */}
        <ConfidenceBar value={result.confidence} isDeepfake={isDeepfake} />

        {/* Stats grid */}
        <div className="grid grid-cols-3 gap-3">
          <Stat label="Raw score" value={result.score.toFixed(3)} mono />
          <Stat label="Duration" value={`${result.duration_s.toFixed(1)} s`} />
          <Stat label="Segments" value={String(result.segments_analyzed)} mono />
        </div>

        {/* Warning (preserved logic) */}
        {result.warning && (
          <div className="flex items-start gap-3 bg-status-warn-bg border border-status-warn-border rounded-xl p-4">
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="#F59E0B"
              strokeWidth="2"
              strokeLinecap="round"
              className="shrink-0 mt-0.5"
            >
              <path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z" />
              <line x1="12" y1="9" x2="12" y2="13" />
              <line x1="12" y1="17" x2="12.01" y2="17" />
            </svg>
            <p className="text-xs text-status-warn-text leading-relaxed">{result.warning}</p>
          </div>
        )}

        {/* Interpretation note (preserved content) */}
        <div className="bg-surface-subtle rounded-xl border border-[#E2E8F0] p-4 text-xs text-content-muted leading-relaxed">
          <strong className="text-content-body">How to interpret: </strong>
          A score near{" "}
          <span className="text-status-real-accent font-semibold">0</span> means
          natural respiratory-speech coupling (likely real). A score near{" "}
          <span className="text-status-fake-accent font-semibold">1</span> indicates
          broken coupling (likely deepfake). Scores near 0.5 are uncertain.
        </div>

        {/* Reset button (preserved callback) */}
        <button
          onClick={onReset}
          className="btn-secondary w-full justify-center"
        >
          Analyse another video
        </button>
      </div>
    </div>
  );
}

// ── Stat sub-component ───────────────────────────────────────────────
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
    <div className="bg-surface-subtle rounded-lg border border-[#E2E8F0] px-3 py-2.5">
      <p className="text-[11px] text-content-muted mb-0.5">{label}</p>
      <p className={["text-sm font-semibold text-content-heading", mono ? "font-mono" : ""].join(" ")}>
        {value}
      </p>
    </div>
  );
}
