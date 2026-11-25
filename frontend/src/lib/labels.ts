import type { AlternativeLabel, FoodInfo, FoodItem } from "../types/api";

/**
 * Portion for a food covering `areaCm2` - the same rules as backend/app/nutrition/calories.py:
 * liquids are one fixed serving, everything else is area x thickness x density, capped at the
 * food's typical maximum.
 */
export function estimatePortion(food: FoodInfo, areaCm2: number) {
  let grams = food.serving_g ?? areaCm2 * food.avg_thickness_cm * food.density_g_per_cm3;
  const capped = grams > food.max_grams;
  if (capped) grams = food.max_grams;
  return {
    est_grams: Math.round(grams),
    est_kcal: Math.round((grams * food.kcal_per_100g) / 100),
    portion_basis: (food.serving_g ? "serving" : "area") as "serving" | "area",
    capped,
  };
}

/** Stable identity of an item: the model's original class (unique per result). */
export function itemKey(item: FoodItem): number {
  return (item.original ?? item).class_id;
}

/** The model's own prediction for this item (before any user change). */
export function modelPrediction(item: FoodItem): FoodItem {
  return item.original ?? item;
}

/** Labels the model suggested for this item: its pick first, then the alternatives. */
export function suggestions(item: FoodItem): { class_id: number; name: string; p?: number }[] {
  const base = modelPrediction(item);
  return [
    { class_id: base.class_id, name: base.name, p: base.label_probability },
    ...(base.alternatives ?? []).map((a) => ({
      class_id: a.class_id,
      name: a.name,
      p: a.probability,
    })),
  ];
}

export type LabelChoice = { type: "food"; classId: number } | { type: "remove" };

/**
 * Apply the user's choice. The mask colour is kept so the canvas highlight still matches the
 * pixels; only the label, portion and calories change.
 */
export function relabel(item: FoodItem, choice: LabelChoice, foods: FoodInfo[]): FoodItem {
  const base = modelPrediction(item);
  if (choice.type === "remove") return { ...base, user_label: "removed", original: base };
  if (choice.classId === base.class_id) return base; // back to the model's own label

  const alt: AlternativeLabel | undefined = base.alternatives?.find(
    (a) => a.class_id === choice.classId,
  );
  if (alt) {
    // server-computed portion (also includes any whole-photo cap)
    return {
      ...base,
      class_id: alt.class_id,
      name: alt.name,
      category: alt.category,
      kcal_per_100g: alt.kcal_per_100g,
      est_grams: alt.est_grams,
      est_kcal: alt.est_kcal,
      portion_basis: alt.portion_basis ?? "area",
      capped: alt.capped ?? false,
      user_label: "corrected",
      original: base,
    };
  }
  const food = foods.find((f) => f.class_id === choice.classId);
  if (!food) return item;
  return {
    ...base,
    class_id: food.class_id,
    name: food.name,
    category: food.category,
    kcal_per_100g: food.kcal_per_100g,
    ...estimatePortion(food, base.area_cm2),
    user_label: "corrected",
    original: base,
  };
}

export function choiceValue(item: FoodItem): string {
  return item.user_label === "removed" ? "remove" : String(item.class_id);
}

export function parseChoice(value: string): LabelChoice {
  return value === "remove" ? { type: "remove" } : { type: "food", classId: Number(value) };
}
