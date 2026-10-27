/**
 * api.ts
 * ------
 * API client for the deepfake detection backend.
 */

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface DetectResponse {
  score: number;
  label: "REAL" | "DEEPFAKE";
  confidence: number;
  duration_s: number;
  warning: string | null;
  segments_analyzed: number;
}

/**
 * Upload a video file and return the detection result.
 *
 * @param file        Video File object from the browser.
 * @param onProgress  Optional callback receiving upload percentage (0-100).
 */
export async function detectVideo(
  file: File,
  onProgress?: (pct: number) => void
): Promise<DetectResponse> {
  const formData = new FormData();
  formData.append("file", file);

  return new Promise<DetectResponse>((resolve, reject) => {
    const xhr = new XMLHttpRequest();

    // Track upload progress
    if (onProgress) {
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable) {
          const pct = Math.round((event.loaded / event.total) * 100);
          onProgress(pct);
        }
      });

      // When upload completes, signal 100% so UI can switch to "processing"
      xhr.upload.addEventListener("load", () => {
        onProgress(100);
      });
    }

    xhr.addEventListener("load", () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const data: DetectResponse = JSON.parse(xhr.responseText);
          resolve(data);
        } catch {
          reject(new Error("Invalid JSON response from server."));
        }
      } else {
        // Try to parse error detail from FastAPI
        try {
          const errData = JSON.parse(xhr.responseText);
          const detail =
            typeof errData.detail === "string"
              ? errData.detail
              : JSON.stringify(errData.detail);
          reject(new Error(detail));
        } catch {
          reject(
            new Error(
              `Server returned ${xhr.status}: ${xhr.statusText}`
            )
          );
        }
      }
    });

    xhr.addEventListener("error", () => {
      reject(
        new Error(
          "Network error — make sure the backend is running at " + API_BASE
        )
      );
    });

    xhr.addEventListener("timeout", () => {
      reject(new Error("Request timed out. The video may be too large."));
    });

    xhr.open("POST", `${API_BASE}/api/detect`);
    // Allow up to 10 minutes for large/slow videos
    xhr.timeout = 600_000;
    xhr.send(formData);
  });
}

/** Simple health check. */
export async function checkHealth(): Promise<{
  status: string;
  models_loaded: boolean;
}> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) {
    throw new Error(`Health check failed with status ${res.status}`);
  }
  return res.json();
}
