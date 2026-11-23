export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const ACCEPT_ATTR = ACCEPTED_TYPES.join(",");

/** Returns a friendly error message, or null if the file looks fine. */
export function validateImageFile(file: File): string | null {
  const ext = file.name.toLowerCase().split(".").pop() ?? "";
  const typeOk = ACCEPTED_TYPES.includes(file.type) || ["jpg", "jpeg", "png", "webp"].includes(ext);
  if (!typeOk) {
    return "That doesn't look like a JPEG, PNG or WebP photo. Try another file?";
  }
  if (file.size === 0) return "That file is empty.";
  if (file.size > MAX_UPLOAD_BYTES) {
    const mb = (file.size / 1024 / 1024).toFixed(1);
    return `That photo is ${mb} MB. The limit is 10 MB, so try a smaller one.`;
  }
  return null;
}

export function base64Png(b64: string): string {
  return `data:image/png;base64,${b64}`;
}

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image"));
    img.src = src;
  });
}

/**
 * Redraw an image at most `maxSide` px on its longer side.
 * `pixelated` keeps exact colours (needed for class masks).
 */
export async function downscale(
  src: string,
  maxSide: number,
  { type = "image/jpeg", quality = 0.82, pixelated = false, width = 0, height = 0 } = {},
): Promise<string> {
  const img = await loadImage(src);
  const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
  const w = width || Math.max(1, Math.round(img.naturalWidth * scale));
  const h = height || Math.max(1, Math.round(img.naturalHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return src;
  ctx.imageSmoothingEnabled = !pixelated;
  ctx.drawImage(img, 0, 0, w, h);
  return canvas.toDataURL(type, quality);
}

export function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}
