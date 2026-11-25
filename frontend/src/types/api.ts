export type ModelKey = "unet" | "attention_unet" | "deeplabv3plus";

export const MODEL_OPTIONS: { key: ModelKey; label: string; blurb: string }[] = [
  { key: "deeplabv3plus", label: "DeepLabV3+", blurb: "Multi-scale context, sharp edges" },
  { key: "attention_unet", label: "Attention U-Net", blurb: "Pretrained encoder + attention" },
  { key: "unet", label: "U-Net", blurb: "Baseline, trained from scratch" },
];

export const MODEL_LABELS: Record<ModelKey, string> = {
  unet: "U-Net",
  attention_unet: "Attention U-Net",
  deeplabv3plus: "DeepLabV3+",
};

export interface FoodItem {
  class_id: number;
  name: string;
  color: string;
  category: string;
  pixel_fraction: number;
  area_cm2: number;
  est_grams: number;
  kcal_per_100g: number;
  est_kcal: number;
  confidence: number;
  /** "serving" = fixed serving for drinks/soups instead of area x depth */
  portion_basis?: "area" | "serving";
  /** true if the portion was limited by a per-item or per-photo cap */
  capped?: boolean;
  /** average probability of this label over the item's pixels */
  label_probability?: number;
  /** the best alternative is nearly as likely as this label */
  ambiguous?: boolean;
  /** other foods the model considered for the same pixels, most likely first */
  alternatives?: AlternativeLabel[];
  /** set in the browser when the user changes or removes the label */
  user_label?: "corrected" | "removed";
  /** the model's original prediction, kept when the user changes the label */
  original?: FoodItem;
}

export interface AlternativeLabel {
  class_id: number;
  name: string;
  category: string;
  probability: number;
  est_grams: number;
  kcal_per_100g: number;
  est_kcal: number;
  portion_basis?: "area" | "serving";
  capped?: boolean;
}

/** One row of the nutrition table (GET /api/foods). */
export interface FoodInfo {
  class_id: number;
  name: string;
  category: string;
  kcal_per_100g: number;
  avg_thickness_cm: number;
  density_g_per_cm3: number;
  serving_g: number | null;
  max_grams: number;
}

export interface PredictResponse {
  model: ModelKey;
  inference_ms: number;
  width: number;
  height: number;
  mask_png_base64: string;
  overlay_png_base64: string;
  items: FoodItem[];
  total_kcal: number;
  plate_detected: boolean;
  px_per_cm: number;
  scale_method: "plate" | "image_width";
  assumptions: string[];
  demo_mode: boolean;
}

export interface CompareResponse {
  results: PredictResponse[];
  total_ms: number;
}

export interface ModelStatus {
  key: ModelKey;
  loaded: boolean;
  demo_mode: boolean;
  reason: string | null;
}

export interface HealthResponse {
  status: "ok";
  device: string;
  demo_mode: boolean;
  models: ModelStatus[];
}

export interface ModelInfo {
  key: ModelKey;
  name: string;
  description: string;
  params: number;
  input_size: number;
  demo_mode: boolean;
  metrics: { miou: number | null; pixel_acc: number | null; avg_inference_ms: number | null };
  runtime_avg_inference_ms: number | null;
}

export interface ModelsResponse {
  models: ModelInfo[];
  metrics_source: string | null;
  /** trained model with the highest test mIoU (the UI default) */
  recommended_model?: ModelKey;
}

/** What the UI needs to show a result again (also what History stores). */
export interface AnalysisView {
  imageSrc: string; // data URL or object URL of the photo
  maskSrc: string; // data URL of the RGBA class mask
  result: Omit<PredictResponse, "mask_png_base64" | "overlay_png_base64">;
  /** Set when the photo is one of the built-in demo samples. */
  sample?: { id: string; label: string };
}
