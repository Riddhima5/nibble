import { useHealth } from "../hooks/useHealth";
import { MODEL_LABELS } from "../types/api";

export function DemoBanner({ compact = false }: { compact?: boolean }) {
  return (
    <div
      role="status"
      className={`flex items-start gap-3 rounded-2xl border border-amber-300 bg-amber-50 text-amber-950 dark:border-amber-700 dark:bg-amber-950/60 dark:text-amber-100 ${compact ? "px-3 py-2 text-sm" : "px-4 py-3"}`}
    >
      <span aria-hidden="true" className="text-lg leading-6">
        🧪
      </span>
      <p>
        <strong className="font-semibold">Demo mode — trained weights not loaded.</strong>{" "}
        {!compact && (
          <span>
            Foods are guessed from colour clusters, so labels and calories are illustrative only.
          </span>
        )}
      </p>
    </div>
  );
}

/** App-wide notice: demo mode, or the server can't be reached. */
export function ServerNotice() {
  const { health, unreachable } = useHealth();
  if (unreachable) {
    return (
      <div
        role="alert"
        className="rounded-2xl border border-red-300 bg-red-50 px-4 py-3 text-red-900 dark:border-red-800 dark:bg-red-950/60 dark:text-red-100"
      >
        <strong className="font-semibold">Can't reach the Nibble server.</strong> Start the backend
        (see the README) and refresh this page.
      </div>
    );
  }
  if (!health?.demo_mode) return null;
  const demoModels = health.models.filter((m) => m.demo_mode).map((m) => MODEL_LABELS[m.key]);
  return (
    <div
      role="status"
      className="flex flex-wrap items-center gap-x-2 gap-y-1 rounded-2xl border border-amber-300 bg-amber-50 px-4 py-3 text-amber-950 dark:border-amber-700 dark:bg-amber-950/60 dark:text-amber-100"
    >
      <span aria-hidden="true">🧪</span>
      <strong className="font-semibold">Demo mode — trained weights not loaded</strong>
      <span className="text-sm">
        ({demoModels.length === 3 ? "all models" : demoModels.join(", ")}). Results are
        illustrative.
      </span>
    </div>
  );
}
