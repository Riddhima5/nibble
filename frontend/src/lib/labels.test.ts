import { describe, expect, it } from "vitest";
import { mockPrediction } from "../test/fixtures";
import type { FoodInfo, FoodItem } from "../types/api";
import { withItems } from "./analysis";
import { estimatePortion, itemKey, modelPrediction, relabel, suggestions } from "./labels";
import { summarize } from "./uncertainty";

// Rows copied from backend/app/nutrition/food_db.json
export const FOODS: FoodInfo[] = [
  {
    class_id: 49,
    name: "sausage",
    category: "meat",
    kcal_per_100g: 301,
    avg_thickness_cm: 2.0,
    density_g_per_cm3: 1.05,
    serving_g: null,
    max_grams: 400,
  },
  {
    class_id: 12,
    name: "milkshake",
    category: "drink",
    kcal_per_100g: 112,
    avg_thickness_cm: 6.0,
    density_g_per_cm3: 1.0,
    serving_g: 250,
    max_grams: 500,
  },
  {
    class_id: 66,
    name: "rice",
    category: "grain",
    kcal_per_100g: 130,
    avg_thickness_cm: 2.0,
    density_g_per_cm3: 0.8,
    serving_g: null,
    max_grams: 450,
  },
  {
    class_id: 70,
    name: "potato",
    category: "vegetable",
    kcal_per_100g: 87,
    avg_thickness_cm: 2.5,
    density_g_per_cm3: 0.75,
    serving_g: null,
    max_grams: 300,
  },
];
const food = (id: number) => FOODS.find((f) => f.class_id === id)!;

function chickenItem(): FoodItem {
  return {
    class_id: 48,
    name: "chicken duck",
    color: "#e76f51",
    category: "meat",
    pixel_fraction: 0.2,
    area_cm2: 100,
    est_grams: 314,
    kcal_per_100g: 239,
    est_kcal: 750,
    confidence: 0.32,
    label_probability: 0.32,
    ambiguous: true,
    alternatives: [
      {
        class_id: 47,
        name: "pork",
        category: "meat",
        probability: 0.23,
        est_grams: 158,
        kcal_per_100g: 242,
        est_kcal: 382,
      },
      {
        class_id: 46,
        name: "steak",
        category: "meat",
        probability: 0.09,
        est_grams: 158,
        kcal_per_100g: 271,
        est_kcal: 428,
      },
    ],
  };
}

describe("estimatePortion matches the backend's calories.py", () => {
  // expected values printed by backend estimate_item() for the same inputs
  it.each([
    [49, 100, 210, 632, "area", false],
    [12, 37, 250, 280, "serving", false],
    [66, 1000, 450, 585, "area", true],
    [70, 50.5, 95, 82, "area", false],
  ])("class %i, %f cm2 -> %i g / %i kcal", (id, area, grams, kcal, basis, capped) => {
    expect(estimatePortion(food(id), area)).toEqual({
      est_grams: grams,
      est_kcal: kcal,
      portion_basis: basis,
      capped,
    });
  });
});

describe("relabel", () => {
  it("switches to a suggested alternative using the server's numbers", () => {
    const item = relabel(chickenItem(), { type: "food", classId: 47 }, FOODS);
    expect(item).toMatchObject({
      class_id: 47,
      name: "pork",
      est_kcal: 382,
      user_label: "corrected",
    });
    expect(item.color).toBe("#e76f51"); // mask colour kept so highlighting still works
    expect(itemKey(item)).toBe(48);
    expect(modelPrediction(item).name).toBe("chicken duck");
  });

  it("switches to any other food and recomputes the portion", () => {
    const item = relabel(chickenItem(), { type: "food", classId: 49 }, FOODS);
    expect(item).toMatchObject({
      name: "sausage",
      est_grams: 210,
      est_kcal: 632,
      user_label: "corrected",
    });
  });

  it("keeps the model's suggestions on offer after a change", () => {
    const changed = relabel(chickenItem(), { type: "food", classId: 49 }, FOODS);
    expect(suggestions(changed).map((s) => s.name)).toEqual(["chicken duck", "pork", "steak"]);
    // and choosing the model's label again restores the original item
    expect(relabel(changed, { type: "food", classId: 48 }, FOODS)).toEqual(chickenItem());
  });

  it("marks an item as not food and leaves it out of the total", () => {
    const rice = mockPrediction().items[0];
    const removed = relabel(rice, { type: "remove" }, FOODS);
    expect(removed.user_label).toBe("removed");
    const items = [removed, mockPrediction().items[1]];
    expect(summarize(items).total).toBe(69); // only the sauce
  });

  it("treats a user-confirmed label as certain", () => {
    const egg = mockPrediction().items[2]; // confidence 0.21 -> uncertain
    expect(summarize([egg]).total).toBe(0);
    const fixed = relabel(egg, { type: "food", classId: 70 }, FOODS);
    expect(summarize([fixed]).total).toBe(fixed.est_kcal);
  });
});

describe("withItems", () => {
  it("stores corrected items and the matching total in a history entry", () => {
    const result = mockPrediction();
    const items = [relabel(result.items[0], { type: "remove" }, FOODS), ...result.items.slice(1)];
    const entry = withItems(
      {
        id: "x",
        createdAt: "",
        model: "unet",
        totalKcal: 303,
        thumb: "",
        imageSrc: "",
        maskSrc: "",
        result,
      },
      items,
    );
    expect(entry.totalKcal).toBe(69);
    expect(entry.result.items[0].user_label).toBe("removed");
  });
});
