export interface Prediction {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
  latency_ms: number;
}

export interface Health {
  status: "ok" | "degraded";
  model_loaded: boolean;
  version: string;
}

export interface ModelInfo {
  model_version: string;
  class_names: string[];
  image_size: number;
  threshold: number;
  test_metrics: Record<string, number | null> | null;
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// Empty base = same origin. nginx (production) and Vite (development) both proxy /api.
const BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}/api/v1${path}`, init);
  } catch {
    throw new ApiError("Cannot reach the classifier service.", 0);
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      /* body was not JSON */
    }
    throw new ApiError(detail, res.status);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>("/health"),
  model: () => request<ModelInfo>("/model"),
  predict: (file: File, signal?: AbortSignal) => {
    const form = new FormData();
    form.append("file", file);
    return request<Prediction>("/predict", { method: "POST", body: form, signal });
  },
};

export const MAX_UPLOAD_MB = 5;
export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/bmp", "image/webp"];

/** Client-side check before upload; the server enforces the same rules. */
export function validateFile(file: File): string | null {
  if (!ACCEPTED_TYPES.includes(file.type)) return "Use a JPEG, PNG, BMP or WebP image.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `Images must be under ${MAX_UPLOAD_MB} MB.`;
  return null;
}
