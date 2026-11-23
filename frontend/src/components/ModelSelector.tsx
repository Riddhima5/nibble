import { MODEL_OPTIONS, type ModelKey } from "../types/api";

interface Props {
  value: ModelKey;
  onChange: (key: ModelKey) => void;
  disabled?: boolean;
  /** Trained model with the best test mIoU (from /api/models), if known. */
  recommended?: ModelKey | null;
}

export function ModelSelector({ value, onChange, disabled, recommended = null }: Props) {
  const badgeFor = recommended ?? "deeplabv3plus";
  return (
    <fieldset disabled={disabled}>
      <legend className="mb-2 text-sm font-semibold">Model</legend>
      <div className="grid gap-2 sm:grid-cols-3">
        {MODEL_OPTIONS.map((m) => {
          const checked = m.key === value;
          return (
            <label
              key={m.key}
              className={`flex cursor-pointer flex-col rounded-2xl border px-4 py-3 transition has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-saffron-600 ${
                checked
                  ? "border-saffron-500 bg-saffron-50 dark:border-saffron-400 dark:bg-saffron-950/40"
                  : "border-stone-200 hover:border-stone-300 dark:border-stone-700 dark:hover:border-stone-600"
              }`}
            >
              <span className="flex items-center gap-2">
                <input
                  type="radio"
                  name="model"
                  value={m.key}
                  checked={checked}
                  onChange={() => onChange(m.key)}
                  className="accent-saffron-700"
                />
                <span className="font-semibold">{m.label}</span>
                {m.key === badgeFor && (
                  <span className="ml-auto whitespace-nowrap rounded-full bg-saffron-200 px-2 py-0.5 text-xs font-medium text-saffron-950">
                    {recommended ? "Best mIoU" : "Default"}
                  </span>
                )}
              </span>
              <span className="muted mt-1 pl-6 text-sm">{m.blurb}</span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}
