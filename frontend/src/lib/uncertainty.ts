import type { FoodItem } from "../types/api";

/** Items the model is less sure about than this are flagged and left out of the total. */
export const UNCERTAIN_BELOW = 0.3;

export function isUncertain(item: FoodItem): boolean {
  return item.confidence < UNCERTAIN_BELOW;
}

/** Share of the detected food (not of the whole photo) that each item covers, 0..1. */
export function plateShares(items: FoodItem[]): Map<number, number> {
  const foodPixels = items.reduce((sum, it) => sum + it.pixel_fraction, 0);
  return new Map(
    items.map((it) => [it.class_id, foodPixels > 0 ? it.pixel_fraction / foodPixels : 0]),
  );
}

export interface CalorieSummary {
  /** Items counted in the total. */
  counted: FoodItem[];
  /** Low-confidence items (counted only when includeUncertain is true). */
  uncertain: FoodItem[];
  total: number;
}

export function summarize(items: FoodItem[], includeUncertain = false): CalorieSummary {
  const uncertain = items.filter(isUncertain);
  const counted = includeUncertain ? items : items.filter((it) => !isUncertain(it));
  return { counted, uncertain, total: counted.reduce((sum, it) => sum + it.est_kcal, 0) };
}
