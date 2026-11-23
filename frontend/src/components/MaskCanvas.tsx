import { useEffect, useRef, useState } from "react";
import { hexToRgb, loadImage } from "../lib/image";

interface Props {
  imageSrc: string;
  maskSrc: string;
  /** Mask opacity, 0..1 */
  opacity: number;
  /** Class colour to emphasise (others are dimmed), or null. */
  highlight: string | null;
  label: string;
  className?: string;
}

interface Layers {
  width: number;
  height: number;
  base: Uint8ClampedArray;
  mask: Uint8ClampedArray;
}

/**
 * Draws the photo with the class mask blended on top. Rendering on a canvas (instead of using
 * the server's pre-blended overlay) lets us change opacity live and highlight one class.
 */
export function MaskCanvas({ imageSrc, maskSrc, opacity, highlight, label, className }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [layers, setLayers] = useState<Layers | null>(null);

  // Decode both images into pixel arrays at the mask's resolution.
  useEffect(() => {
    let cancelled = false;
    Promise.all([loadImage(imageSrc), loadImage(maskSrc)])
      .then(([img, mask]) => {
        if (cancelled) return;
        const width = mask.naturalWidth;
        const height = mask.naturalHeight;
        const scratch = document.createElement("canvas");
        scratch.width = width;
        scratch.height = height;
        const ctx = scratch.getContext("2d", { willReadFrequently: true });
        if (!ctx || !width || !height) return;
        ctx.drawImage(img, 0, 0, width, height);
        const base = ctx.getImageData(0, 0, width, height).data;
        ctx.clearRect(0, 0, width, height);
        ctx.imageSmoothingEnabled = false; // keep exact class colours
        ctx.drawImage(mask, 0, 0, width, height);
        const maskData = ctx.getImageData(0, 0, width, height).data;
        setLayers({ width, height, base, mask: maskData });
      })
      .catch(() => setLayers(null));
    return () => {
      cancelled = true;
    };
  }, [imageSrc, maskSrc]);

  // Composite whenever opacity / highlight change.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !layers) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const { width, height, base, mask } = layers;
    canvas.width = width;
    canvas.height = height;
    const out = ctx.createImageData(width, height);
    const o = out.data;
    const hl = highlight ? hexToRgb(highlight) : null;
    const hlAlpha = Math.max(opacity, 0.7);
    for (let i = 0; i < o.length; i += 4) {
      const isFood = mask[i + 3] > 0;
      const matches =
        hl !== null &&
        isFood &&
        mask[i] === hl[0] &&
        mask[i + 1] === hl[1] &&
        mask[i + 2] === hl[2];
      let a = 0;
      let dim = 1;
      if (hl) {
        if (matches) a = hlAlpha;
        else dim = 0.35; // fade everything except the highlighted class
      } else if (isFood) {
        a = opacity;
      }
      o[i] = (base[i] * (1 - a) + mask[i] * a) * dim;
      o[i + 1] = (base[i + 1] * (1 - a) + mask[i + 1] * a) * dim;
      o[i + 2] = (base[i + 2] * (1 - a) + mask[i + 2] * a) * dim;
      o[i + 3] = 255;
    }
    ctx.putImageData(out, 0, 0);
  }, [layers, opacity, highlight]);

  return (
    <canvas
      ref={canvasRef}
      role="img"
      aria-label={label}
      data-testid="mask-canvas"
      className={`h-auto w-full rounded-2xl bg-stone-200 dark:bg-stone-800 ${className ?? ""}`}
    />
  );
}
