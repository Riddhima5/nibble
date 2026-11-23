export const fmtInt = (n: number) => Math.round(n).toLocaleString("en-US");

export const fmtPct = (fraction: number, digits = 0) => `${(fraction * 100).toFixed(digits)}%`;

export function fmtParams(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return String(n);
}

export function fmtDate(iso: string): string {
  return new Date(iso).toLocaleString(undefined, {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function capitalize(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Optional plate diameter field: empty -> undefined (server default), else 10-60 cm. */
export function parsePlateCm(raw: string): number | undefined | "invalid" {
  if (!raw.trim()) return undefined;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 10 || n > 60) return "invalid";
  return n;
}
