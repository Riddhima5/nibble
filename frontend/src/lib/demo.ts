/**
 * Sample photos for "Try a demo". They come from the FoodSeg103 *test* split (images the
 * models never trained on) and were picked with backend/scripts/pick_demo_images.py.
 * The model always runs live on them: nothing is cached or precomputed.
 */
export interface DemoSample {
  id: string;
  src: string;
  label: string;
}

export const DEMO_SAMPLES: DemoSample[] = [
  { id: "demo1", src: "/demo/demo1.jpg", label: "Steak & salad" },
  { id: "demo2", src: "/demo/demo2.jpg", label: "Pork & carrots" },
  { id: "demo3", src: "/demo/demo3.jpg", label: "Chicken & rice" },
  { id: "demo4", src: "/demo/demo4.jpg", label: "Meatloaf, mash & corn" },
  { id: "demo5", src: "/demo/demo5.jpg", label: "Chicken & carrots" },
  { id: "demo6", src: "/demo/demo6.jpg", label: "Steak, corn & muffin" },
  { id: "demo7", src: "/demo/demo7.jpg", label: "Ribs, beans & corn" },
];

export const SAMPLE_BADGE = "Sample photo from the FoodSeg103 test set";

/** Download a sample as a File, so it goes through exactly the same upload path. */
export async function fetchDemoFile(sample: DemoSample): Promise<File> {
  const res = await fetch(sample.src);
  if (!res.ok) throw new Error(`Could not load ${sample.src}`);
  const blob = await res.blob();
  return new File([blob], `${sample.id}.jpg`, { type: blob.type || "image/jpeg" });
}

let preloaded = false;

/** Warm the browser cache so the first demo click is instant. */
export function preloadDemoImages(): void {
  if (preloaded || typeof Image === "undefined") return;
  preloaded = true;
  for (const sample of DEMO_SAMPLES) {
    const img = new Image();
    img.decoding = "async";
    img.src = sample.src;
  }
}
