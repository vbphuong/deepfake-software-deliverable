"use client";

import { useCallback, useRef, useState } from "react";

interface Props {
  onFileSelected: (file: File) => void;
  disabled?: boolean;
  currentFile: File | null;
}

const ACCEPTED_TYPES = ["video/mp4", "video/quicktime", "video/x-msvideo", "video/x-matroska", "video/webm"];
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
  const inputRef = useRef<HTMLInputElement>(null);

  const processFile = useCallback(
    (file: File) => {
      // Validate type
      const ext = "." + file.name.split(".").pop()?.toLowerCase();
      if (!ACCEPTED_TYPES.includes(file.type) && !ACCEPTED_EXT.includes(ext)) {
        alert(
          `Unsupported file type. Please upload one of: ${ACCEPTED_EXT.join(", ")}`
        );
        return;
      }

      // Generate object URL for preview
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(file));

      onFileSelected(file);
    },
    [onFileSelected, previewUrl]
  );

  /* ---- drag handlers ---- */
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
    // Reset input so the same file can be re-selected
    e.target.value = "";
  };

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
          "relative w-full rounded-2xl border-2 border-dashed transition-all duration-200 cursor-pointer",
          "flex flex-col items-center justify-center gap-3 p-8 min-h-[220px] text-center",
          isDragging
            ? "border-indigo-400 bg-indigo-950/40 drop-active"
            : "border-gray-600 bg-gray-800/40 hover:border-indigo-500 hover:bg-gray-800/70",
          disabled ? "opacity-50 pointer-events-none" : "",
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
            <span className="text-4xl">🎬</span>
            <p className="font-medium text-gray-200 break-all max-w-sm">
              {currentFile.name}
            </p>
            <p className="text-sm text-gray-400">
              {formatBytes(currentFile.size)}
            </p>
            {!disabled && (
              <p className="text-xs text-gray-500 mt-1">
                Click or drag to replace
              </p>
            )}
          </div>
        ) : (
          /* Empty state */
          <div className="flex flex-col items-center gap-2">
            <span className="text-5xl opacity-70">📁</span>
            <p className="text-lg font-medium text-gray-200">
              {isDragging ? "Drop it here!" : "Drag & drop a video"}
            </p>
            <p className="text-sm text-gray-400">
              or{" "}
              <span className="text-indigo-400 underline underline-offset-2">
                browse files
              </span>
            </p>
            <p className="text-xs text-gray-500 mt-1">
              MP4, MOV, AVI, MKV, WebM · max 500 MB
            </p>
          </div>
        )}
      </div>

      {/* Video preview */}
      {previewUrl && !disabled && (
        <div className="mt-4 rounded-xl overflow-hidden border border-gray-700 bg-black">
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
