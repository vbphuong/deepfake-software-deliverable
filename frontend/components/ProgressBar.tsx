"use client";

interface Props {
  progress: number;   // 0–100
  stage: "uploading" | "processing";
}

export default function ProgressBar({ progress, stage }: Props) {
  const isProcessing = stage === "processing";

  return (
    <div className="w-full bg-gray-800 rounded-xl border border-gray-700 p-5">
      <div className="flex items-center gap-3 mb-4">
        {/* Spinner */}
        <svg
          className="animate-spin h-5 w-5 text-indigo-400 shrink-0"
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

        <div>
          <p className="font-medium text-sm text-gray-100">
            {isProcessing ? "Analysing video…" : "Uploading…"}
          </p>
          <p className="text-xs text-gray-400">
            {isProcessing
              ? "Extracting respiratory-speech synchrony signals. This may take 30–90 s."
              : `${progress}% uploaded`}
          </p>
        </div>
      </div>

      {/* Progress track */}
      <div className="h-2 w-full rounded-full bg-gray-700 overflow-hidden">
        {isProcessing ? (
          /* Indeterminate animation while server processes */
          <div className="h-full w-1/3 rounded-full bg-indigo-500 animate-[slide_1.5s_ease-in-out_infinite]" />
        ) : (
          <div
            className="h-full rounded-full bg-indigo-500 transition-all duration-300"
            style={{ width: `${progress}%` }}
          />
        )}
      </div>

      {/* Steps */}
      <ol className="mt-4 flex gap-0 text-xs">
        {[
          { label: "Upload", done: true },
          { label: "Extract signals", done: isProcessing },
          { label: "Score", done: false },
        ].map((step, i) => (
          <li key={step.label} className="flex items-center gap-1.5 mr-4">
            <span
              className={[
                "w-5 h-5 rounded-full flex items-center justify-center shrink-0 text-[10px] font-bold",
                step.done
                  ? "bg-indigo-600 text-white"
                  : "bg-gray-700 text-gray-500",
              ].join(" ")}
            >
              {i + 1}
            </span>
            <span className={step.done ? "text-gray-300" : "text-gray-600"}>
              {step.label}
            </span>
          </li>
        ))}
      </ol>

      <style jsx>{`
        @keyframes slide {
          0%   { transform: translateX(-100%); }
          50%  { transform: translateX(200%); }
          100% { transform: translateX(400%); }
        }
      `}</style>
    </div>
  );
}
