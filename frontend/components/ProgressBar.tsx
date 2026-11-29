"use client";

// ── Props interface preserved ─────────────────────────────────────────
interface Props {
  progress: number; // 0–100
  stage: "uploading" | "processing";
}

export default function ProgressBar({ progress, stage }: Props) {
  const isProcessing = stage === "processing";

  return (
    <div className="w-full bg-white border border-[#E2E8F0] rounded-xl shadow-card p-5">
      {/* Header row */}
      <div className="flex items-center gap-3 mb-4">
        {/* Spinner */}
        <div className="w-8 h-8 rounded-lg bg-brand/8 flex items-center justify-center shrink-0">
          <svg
            className="animate-spin h-4 w-4 text-brand"
            xmlns="http://www.w3.org/2000/svg"
            fill="none"
            viewBox="0 0 24 24"
            aria-hidden="true"
          >
            <circle
              className="opacity-25"
              cx="12"
              cy="12"
              r="10"
              stroke="currentColor"
              strokeWidth="4"
            />
            <path
              className="opacity-75"
              fill="currentColor"
              d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"
            />
          </svg>
        </div>

        <div className="flex-1">
          <p className="font-semibold text-sm text-content-heading">
            {isProcessing ? "Analysing video…" : "Uploading…"}
          </p>
          <p className="text-xs text-content-muted mt-0.5">
            {isProcessing
              ? "Extracting respiratory-speech synchrony signals. This may take 30–90 s."
              : `${progress}% uploaded`}
          </p>
        </div>

        {/* Progress percentage (upload only) */}
        {!isProcessing && (
          <span className="text-sm font-semibold text-brand font-mono">
            {progress}%
          </span>
        )}
      </div>

      {/* Progress track */}
      <div className="h-1.5 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
        {isProcessing ? (
          /* Indeterminate animation while server processes */
          <div className="h-full w-1/3 rounded-full bg-brand animate-slide-indeterminate" />
        ) : (
          <div
            className="h-full rounded-full bg-brand transition-all duration-300"
            style={{ width: `${progress}%` }}
          />
        )}
      </div>

      {/* Steps indicator */}
      <ol className="mt-4 flex items-center gap-0">
        {[
          { label: "Upload", done: true },
          { label: "Extract signals", done: isProcessing },
          { label: "Score", done: false },
        ].map((step, i) => (
          <li key={step.label} className="flex items-center">
            <span
              className={[
                "w-6 h-6 rounded-full flex items-center justify-center text-[10px] font-bold shrink-0 transition-colors",
                step.done
                  ? "bg-brand text-white"
                  : "bg-[#F1F5F9] border border-[#E2E8F0] text-content-muted",
              ].join(" ")}
            >
              {step.done ? (
                <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="3" strokeLinecap="round">
                  <path d="M20 6L9 17l-5-5" />
                </svg>
              ) : (
                i + 1
              )}
            </span>
            <span
              className={[
                "ml-1.5 text-xs mr-4",
                step.done ? "text-content-body font-medium" : "text-content-muted",
              ].join(" ")}
            >
              {step.label}
            </span>
            {i < 2 && (
              <span className="w-6 h-px bg-[#E2E8F0] mr-4 shrink-0" />
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
