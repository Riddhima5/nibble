import { useId } from "react";

/** A cookie/plate with a bite taken out of the top-right edge. */
export function LogoMark({ size = 36, className = "" }: { size?: number; className?: string }) {
  const maskId = useId();
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      aria-hidden="true"
      className={className}
      focusable="false"
    >
      <defs>
        <mask id={maskId}>
          <rect width="64" height="64" fill="#fff" />
          <circle cx="54" cy="14" r="9" fill="#000" />
          <circle cx="58" cy="25" r="7" fill="#000" />
          <circle cx="47" cy="6" r="7" fill="#000" />
        </mask>
      </defs>
      <g mask={`url(#${maskId})`}>
        <circle cx="32" cy="32" r="28" fill="#EA8212" />
        <circle cx="32" cy="32" r="20" fill="#FBD48C" />
        <circle cx="24" cy="28" r="2.6" fill="#A04D0D" />
        <circle cx="36" cy="40" r="2.6" fill="#A04D0D" />
        <circle cx="38" cy="25" r="2.2" fill="#A04D0D" />
      </g>
    </svg>
  );
}

export function Logo({ size = 36 }: { size?: number }) {
  return (
    <span className="inline-flex items-center gap-2">
      <LogoMark size={size} />
      <span
        className="text-2xl font-semibold tracking-tight text-stone-900 dark:text-stone-50"
        style={{ fontFamily: "var(--font-display)" }}
      >
        nibble
      </span>
    </span>
  );
}
