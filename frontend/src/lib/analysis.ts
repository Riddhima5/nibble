import type { HistoryEntry } from "../hooks/useHistory";
import type { AnalysisView, FoodItem, PredictResponse } from "../types/api";
import { base64Png, downscale } from "./image";
import { summarize } from "./uncertainty";

export function toView(
  response: PredictResponse,
  imageSrc: string,
  sample?: { id: string; label: string },
): AnalysisView {
  // The overlay PNG is not kept: the UI recomposes it from photo + mask on a canvas.
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const { mask_png_base64, overlay_png_base64, ...result } = response;
  return { imageSrc, maskSrc: base64Png(mask_png_base64), result, ...(sample ? { sample } : {}) };
}

const HISTORY_SIDE = 480;

/** Shrink the photo and mask so 20 entries fit comfortably in localStorage. */
export async function toHistoryEntry(view: AnalysisView): Promise<HistoryEntry> {
  const { width, height } = view.result;
  const scale = Math.min(1, HISTORY_SIDE / Math.max(width, height));
  const w = Math.max(1, Math.round(width * scale));
  const h = Math.max(1, Math.round(height * scale));
  const [imageSrc, maskSrc, thumb] = await Promise.all([
    downscale(view.imageSrc, HISTORY_SIDE, { width: w, height: h, quality: 0.78 }),
    downscale(view.maskSrc, HISTORY_SIDE, {
      width: w,
      height: h,
      type: "image/png",
      pixelated: true,
    }),
    downscale(view.imageSrc, 160, { quality: 0.7 }),
  ]);
  return {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    createdAt: new Date().toISOString(),
    model: view.result.model,
    totalKcal: summarize(view.result.items).total, // same default as the results view
    thumb,
    imageSrc,
    maskSrc,
    result: view.result,
    ...(view.sample ? { sample: view.sample } : {}),
  };
}

/** A history entry with the user's corrected items (and the matching total). */
export function withItems(entry: HistoryEntry, items: FoodItem[]): HistoryEntry {
  return {
    ...entry,
    totalKcal: summarize(items).total,
    result: { ...entry.result, items },
  };
}
