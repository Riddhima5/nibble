import type { FoodItem } from "../types/api";
import { itemKey } from "./labels";

/** Items the model is less sure about than this are flagged and left out of the total. */
export const UNCERTAIN_BELOW = 0.3;

/** Low confidence that this is food at all: excluded from the total unless the user opts in. */
export function isUncertain(item: FoodItem): boolean {
  return !item.user_label && item.confidence < UNCERTAIN_BELOW;
}

/** Probably food, but the model couldn't decide which: counted, with a "check label" tag. */
export function isAmbiguous(item: FoodItem): boolean {
  return !item.user_label && Boolean(item.ambiguous);
}

export function isRemoved(item: FoodItem): boolean {
  return item.user_label === "removed";
}

/** Share of the detected food (not of the whole photo) that each item covers, 0..1.
 * Keyed by itemKey(). */
export function plateShares(items: FoodItem[]): Map<number, number> {
  const kept = items.filter((it) => !isRemoved(it));
  const foodPixels = kept.reduce((sum, it) => sum + it.pixel_fraction, 0);
  return new Map(
    items.map((it) => [
      itemKey(it),
      foodPixels > 0 && !isRemoved(it) ? it.pixel_fraction / foodPixels : 0,
    ]),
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
  const present = items.filter((it) => !isRemoved(it));
  const uncertain = present.filter(isUncertain);
  const counted = includeUncertain ? present : present.filter((it) => !isUncertain(it));
  return { counted, uncertain, total: counted.reduce((sum, it) => sum + it.est_kcal, 0) };
}
