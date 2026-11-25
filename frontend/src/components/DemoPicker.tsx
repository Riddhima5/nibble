import { useId, useState } from "react";
import { DEMO_SAMPLES, type DemoSample } from "../lib/demo";

interface Props {
  onPick: (sample: DemoSample) => void;
  disabled?: boolean;
}

/** "Try a demo" button that reveals the sample photos as clickable thumbnails. */
export function DemoPicker({ onPick, disabled = false }: Props) {
  const [open, setOpen] = useState(false);
  const panelId = useId();
  return (
    <div className="flex flex-col items-center gap-3">
      <button
        type="button"
        className="btn-secondary"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-controls={panelId}
        disabled={disabled}
      >
        <span aria-hidden="true">✨</span> Try a demo
      </button>
      {open && (
        <div id={panelId} className="w-full">
          <p className="muted mb-2 text-center text-sm">
            Pick a sample photo from the FoodSeg103 test set. The model runs on it live.
          </p>
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-4" aria-label="Sample photos">
            {DEMO_SAMPLES.map((s) => (
              <li key={s.id}>
                <button
                  type="button"
                  onClick={() => onPick(s)}
                  disabled={disabled}
                  className="group w-full overflow-hidden rounded-2xl border border-stone-200 bg-white text-left transition hover:border-saffron-500 disabled:opacity-60 dark:border-stone-700 dark:bg-stone-900"
                >
                  <img
                    src={s.src}
                    alt={`Sample photo: ${s.label}`}
                    className="aspect-[4/3] w-full object-cover transition group-hover:scale-105"
                    loading="eager"
                  />
                  <span className="block px-3 py-2 text-sm font-medium">{s.label}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export function SampleBadge({ text }: { text: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-xs font-medium text-sky-900 dark:bg-sky-900/50 dark:text-sky-100">
      <span aria-hidden="true">🧾</span>
      {text}
    </span>
  );
}
