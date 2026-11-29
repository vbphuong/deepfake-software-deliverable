"use client";

import { useCallback, useRef, useState } from "react";

interface Props {
  onFileSelected: (file: File) => void;
  disabled?: boolean;
  currentFile: File | null;
}

const ACCEPTED_TYPES = [
  "video/mp4",
  "video/quicktime",
  "video/x-msvideo",
  "video/x-matroska",
  "video/webm",
];
const ACCEPTED_EXT = [".mp4", ".mov", ".avi", ".mkv", ".webm"];

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function VideoUploader({
  onFileSelected,
  disabled = false,
  currentFile,
}: Props) {
  const [isDragging, setIsDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [typeError, setTypeError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // ── Core logic preserved ─────────────────────────────────────────
  const processFile = useCallback(
    (file: File) => {
      const ext = "." + file.name.split(".").pop()?.toLowerCase();
      if (!ACCEPTED_TYPES.includes(file.type) && !ACCEPTED_EXT.includes(ext)) {
        setTypeError(
          `Unsupported format. Please upload: ${ACCEPTED_EXT.join(", ")}`
        );
        return;
      }
      setTypeError(null);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(file));
      onFileSelected(file);
    },
    [onFileSelected, previewUrl]
  );

  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (!disabled) setIsDragging(true);
  };
  const onDragLeave = () => setIsDragging(false);
  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    const file = e.dataTransfer.files[0];
    if (file) processFile(file);
  };
  const onInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) processFile(file);
    e.target.value = "";
  };
  // ─────────────────────────────────────────────────────────────────

  return (
    <div className="w-full">
      {/* Drop zone */}
      <div
        role="button"
        tabIndex={disabled ? -1 : 0}
        aria-label="Upload video"
        onClick={() => !disabled && inputRef.current?.click()}
        onKeyDown={(e) =>
          e.key === "Enter" && !disabled && inputRef.current?.click()
        }
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
        className={[
          "relative w-full rounded-xl border-2 border-dashed transition-all duration-200",
          "flex flex-col items-center justify-center gap-3 p-8 min-h-[200px] text-center",
          "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand",
          isDragging
            ? "border-brand bg-brand/5 drop-active"
            : "border-[#E2E8F0] bg-surface-subtle hover:border-brand/40 hover:bg-brand/[0.02]",
          disabled ? "opacity-50 pointer-events-none" : "cursor-pointer",
        ].join(" ")}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED_EXT.join(",")}
          className="hidden"
          onChange={onInputChange}
          disabled={disabled}
        />

        {currentFile ? (
          /* File selected state */
          <div className="flex flex-col items-center gap-2">
            <div className="w-12 h-12 rounded-xl bg-brand/8 flex items-center justify-center">
              <svg
                width="22"
                height="22"
                viewBox="0 0 24 24"
                fill="none"
                stroke="#2563EB"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <rect x="2" y="2" width="20" height="20" rx="2.18" ry="2.18" />
                <path d="M10 15l5-3-5-3v6z" />
              </svg>
            </div>
            <p className="font-semibold text-sm text-content-heading break-all max-w-xs">
              {currentFile.name}
            </p>
            <p className="text-xs text-content-muted font-mono">
              {formatBytes(currentFile.size)}
            </p>
            {!disabled && (
              <p className="text-xs text-brand/70 mt-0.5">
                Click or drag to replace
              </p>
            )}
          </div>
        ) : (
          /* Empty state */
          <div className="flex flex-col items-center gap-2">
            <div className="w-12 h-12 rounded-xl bg-surface-subtle border border-[#E2E8F0] flex items-center justify-center">
              <svg
                width="22"
                height="22"
                viewBox="0 0 24 24"
                fill="none"
                stroke={isDragging ? "#2563EB" : "#94A3B8"}
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </div>
            <p className="text-sm font-semibold text-content-heading">
              {isDragging ? "Drop the video here!" : "Drag & drop a video"}
            </p>
            <p className="text-sm text-content-muted">
              or{" "}
              <span className="text-brand font-medium underline underline-offset-2">
                browse files
              </span>
            </p>
            <p className="text-xs text-content-muted mt-1">
              MP4 · MOV · AVI · MKV · WebM &mdash; max 500 MB
            </p>
          </div>
        )}
      </div>

      {/* Inline type error (replaces alert()) */}
      {typeError && (
        <p className="mt-2 text-xs text-status-fake-accent flex items-center gap-1.5">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
            <circle cx="12" cy="12" r="10" />
            <path d="M12 8v4M12 16h.01" />
          </svg>
          {typeError}
        </p>
      )}

      {/* Video preview (preserved logic) */}
      {previewUrl && !disabled && (
        <div className="mt-4 rounded-xl overflow-hidden border border-[#E2E8F0] bg-surface-subtle shadow-sm">
          <video
            src={previewUrl}
            controls
            className="w-full max-h-64 object-contain"
          />
        </div>
      )}
    </div>
  );
}
