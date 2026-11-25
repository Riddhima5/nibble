import type {
  CompareResponse,
  FoodInfo,
  HealthResponse,
  ModelKey,
  ModelsResponse,
  PredictResponse,
} from "../types/api";

export const API_URL = (import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000").replace(
  /\/+$/,
  "",
);

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** Turn any failure into a short, friendly message. */
export function friendlyError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 0) {
      return "We couldn't reach the Nibble server. Is the backend running?";
    }
    return err.message;
  }
  if (err instanceof DOMException && err.name === "AbortError") return "Request cancelled.";
  return "Something went wrong. Please try again.";
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError("Server unreachable", 0);
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail) && body.detail[0]?.msg) {
        const loc = body.detail[0].loc?.slice(-1)[0];
        detail = `${loc ? `${loc}: ` : ""}${body.detail[0].msg}`;
      }
    } catch {
      /* non-JSON error body: keep the generic message */
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export function getHealth(signal?: AbortSignal) {
  return request<HealthResponse>("/api/health", { signal });
}

export function getModels(signal?: AbortSignal) {
  return request<ModelsResponse>("/api/models", { signal });
}

export function predict(
  file: File | Blob,
  model: ModelKey,
  plateDiameterCm?: number,
  signal?: AbortSignal,
) {
  const form = new FormData();
  form.append("file", file, file instanceof File ? file.name : "photo.jpg");
  form.append("model", model);
  if (plateDiameterCm) form.append("plate_diameter_cm", String(plateDiameterCm));
  return request<PredictResponse>("/api/predict", { method: "POST", body: form, signal });
}

export function compare(file: File | Blob, plateDiameterCm?: number, signal?: AbortSignal) {
  const form = new FormData();
  form.append("file", file, file instanceof File ? file.name : "photo.jpg");
  if (plateDiameterCm) form.append("plate_diameter_cm", String(plateDiameterCm));
  return request<CompareResponse>("/api/compare", { method: "POST", body: form, signal });
}

let foodsPromise: Promise<FoodInfo[]> | null = null;

/** Forget the cached food table (used by tests). */
export function clearFoodsCache() {
  foodsPromise = null;
}

/** The nutrition table, fetched once per page load. */
export function getFoods(): Promise<FoodInfo[]> {
  foodsPromise ??= request<FoodInfo[]>("/api/foods").catch((err) => {
    foodsPromise = null; // allow a retry later
    throw err;
  });
  return foodsPromise;
}
