import type { ModelKey, PredictResponse } from "../types/api";

const PIXEL =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

export function mockPrediction(overrides: Partial<PredictResponse> = {}): PredictResponse {
  return {
    model: "deeplabv3plus",
    inference_ms: 142,
    width: 800,
    height: 600,
    mask_png_base64: PIXEL,
    overlay_png_base64: PIXEL,
    items: [
      {
        class_id: 66,
        name: "rice",
        color: "#f4a261",
        category: "grain",
        pixel_fraction: 0.31,
        area_cm2: 112.4,
        est_grams: 180,
        kcal_per_100g: 130,
        est_kcal: 234,
        confidence: 0.87,
      },
      {
        class_id: 52,
        name: "sauce",
        color: "#2a9d8f",
        category: "sauce_curry",
        pixel_fraction: 0.12,
        area_cm2: 60.1,
        est_grams: 63,
        kcal_per_100g: 110,
        est_kcal: 69,
        confidence: 0.64,
      },
      {
        class_id: 24,
        name: "egg",
        color: "#fee440",
        category: "egg",
        pixel_fraction: 0.07,
        area_cm2: 25.3,
        est_grams: 31,
        kcal_per_100g: 155,
        est_kcal: 48,
        confidence: 0.21, // below 30 %: "uncertain", not counted by default
      },
    ],
    total_kcal: 351, // server total includes every item
    plate_detected: true,
    px_per_cm: 20,
    scale_method: "plate",
    assumptions: ["Plate detected (hough); its diameter is assumed to be 26 cm."],
    demo_mode: false,
    ...overrides,
  };
}

export function forModel(model: ModelKey, total: number, ms: number): PredictResponse {
  const base = mockPrediction({ model, total_kcal: total, inference_ms: ms, demo_mode: true });
  return { ...base, items: [{ ...base.items[0], est_kcal: total }] };
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

export function imageFile(name = "plate.jpg", type = "image/jpeg", bytes = 1024): File {
  return new File([new Uint8Array(bytes)], name, { type });
}
