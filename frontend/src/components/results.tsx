import { useId, type ReactNode } from "react";
import { capitalize, fmtInt, fmtPct } from "../lib/format";
import {
  choiceValue,
  itemKey,
  modelPrediction,
  parseChoice,
  suggestions,
  type LabelChoice,
} from "../lib/labels";
import {
  isAmbiguous,
  isRemoved,
  isUncertain,
  plateShares,
  UNCERTAIN_BELOW,
} from "../lib/uncertainty";
import type { FoodInfo, FoodItem } from "../types/api";

type Highlight = { highlight: string | null; onHighlight: (color: string | null) => void };

interface TotalCardProps {
  total: number;
  count: number;
  uncertainCount: number;
  includeUncertain: boolean;
  onIncludeUncertainChange: (value: boolean) => void;
}

export function TotalCard({
  total,
  count,
  uncertainCount,
  includeUncertain,
  onIncludeUncertainChange,
}: TotalCardProps) {
  const toggleId = useId();
  return (
    <div className="card flex flex-col justify-center bg-gradient-to-br from-saffron-100 to-saffron-50 text-center dark:from-saffron-950 dark:to-stone-900">
      <p className="text-sm font-semibold uppercase tracking-wide text-saffron-900 dark:text-saffron-200">
        Total estimate
      </p>
      <p className="mt-1 text-6xl font-bold tabular-nums" data-testid="total-kcal">
        {fmtInt(total)}
        <span className="ml-1 text-2xl font-semibold">kcal</span>
      </p>
      <p className="muted mt-1 text-sm">
        across {count} food {count === 1 ? "item" : "items"}
        {uncertainCount > 0 && !includeUncertain && <> · {uncertainCount} uncertain not counted</>}
      </p>
      {uncertainCount > 0 && (
        <label
          htmlFor={toggleId}
          className="mx-auto mt-4 inline-flex cursor-pointer items-center gap-2 text-sm font-medium"
        >
          <input
            id={toggleId}
            type="checkbox"
            checked={includeUncertain}
            onChange={(e) => onIncludeUncertainChange(e.target.checked)}
            className="h-4 w-4 accent-saffron-700"
          />
          Include uncertain items
        </label>
      )}
    </div>
  );
}

export function Swatch({ color, muted = false }: { color: string; muted?: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-block h-3.5 w-3.5 shrink-0 rounded-full ring-2 ring-white dark:ring-stone-900 ${
        muted ? "opacity-40" : ""
      }`}
      style={{ backgroundColor: color }}
    />
  );
}

function Tag({ children, title }: { children: ReactNode; title?: string }) {
  return (
    <span
      className="rounded-full bg-stone-200 px-2 py-0.5 text-xs font-medium text-stone-700 dark:bg-stone-700 dark:text-stone-200"
      title={title}
    >
      {children}
    </span>
  );
}

export function UncertainTag() {
  return <Tag title={`Model confidence below ${UNCERTAIN_BELOW * 100}%`}>uncertain</Tag>;
}

function CheckLabelTag() {
  return (
    <span
      className="rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-900 dark:bg-amber-900/60 dark:text-amber-100"
      title="The model was torn between similar foods. Pick the right one from the list."
    >
      check label
    </span>
  );
}

/** Small tags explaining the state of one item. */
function ItemTags({ item }: { item: FoodItem }) {
  if (isRemoved(item)) return <Tag>not food</Tag>;
  if (item.user_label === "corrected") {
    return <Tag title="You changed this label">changed from {modelPrediction(item).name}</Tag>;
  }
  return (
    <>
      {isUncertain(item) && <UncertainTag />}
      {isAmbiguous(item) && <CheckLabelTag />}
    </>
  );
}

export function Legend({ items, highlight, onHighlight }: { items: FoodItem[] } & Highlight) {
  return (
    <ul className="flex flex-wrap gap-2" aria-label="Detected foods (hover or focus to highlight)">
      {items.map((it) => {
        const muted = isUncertain(it) || isRemoved(it);
        return (
          <li key={itemKey(it)}>
            <button
              type="button"
              onMouseEnter={() => onHighlight(it.color)}
              onMouseLeave={() => onHighlight(null)}
              onFocus={() => onHighlight(it.color)}
              onBlur={() => onHighlight(null)}
              aria-pressed={highlight === it.color}
              className={`flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm font-medium transition ${
                highlight === it.color
                  ? "border-stone-900 bg-stone-900 text-white dark:border-stone-100 dark:bg-stone-100 dark:text-stone-900"
                  : muted
                    ? "border-dashed border-stone-300 bg-white text-stone-500 hover:border-stone-400 dark:border-stone-600 dark:bg-stone-900 dark:text-stone-400"
                    : "border-stone-200 bg-white hover:border-stone-400 dark:border-stone-700 dark:bg-stone-900"
              }`}
            >
              <Swatch color={it.color} muted={muted} />
              <span className={isRemoved(it) ? "line-through" : ""}>{capitalize(it.name)}</span>
              {isUncertain(it) && <span className="sr-only"> (uncertain)</span>}
              {isRemoved(it) && <span className="sr-only"> (not food)</span>}
            </button>
          </li>
        );
      })}
    </ul>
  );
}

interface LabelSelectProps {
  item: FoodItem;
  foods: FoodInfo[];
  onRelabel: (key: number, choice: LabelChoice) => void;
}

/** The food name as a dropdown: model suggestions, every other food, or "not food". */
function LabelSelect({ item, foods, onRelabel }: LabelSelectProps) {
  const suggested = suggestions(item);
  const suggestedIds = new Set(suggested.map((s) => s.class_id));
  const others = foods.filter((f) => !suggestedIds.has(f.class_id));
  return (
    <select
      aria-label={`Food label (model said ${modelPrediction(item).name})`}
      value={choiceValue(item)}
      onChange={(e) => onRelabel(itemKey(item), parseChoice(e.target.value))}
      className="max-w-[12rem] cursor-pointer truncate rounded-lg border border-stone-200 bg-white py-1 pl-2 pr-7 font-medium hover:border-stone-400 focus:border-saffron-500 dark:border-stone-700 dark:bg-stone-900 dark:hover:border-stone-500"
    >
      <optgroup label="Model's suggestions">
        {suggested.map((s) => (
          <option key={s.class_id} value={s.class_id}>
            {capitalize(s.name)}
            {s.p ? ` (${fmtPct(s.p)})` : ""}
          </option>
        ))}
      </optgroup>
      {others.length > 0 && (
        <optgroup label="Other foods">
          {others.map((f) => (
            <option key={f.class_id} value={f.class_id}>
              {capitalize(f.name)}
            </option>
          ))}
        </optgroup>
      )}
      <optgroup label="Not food">
        <option value="remove">Not food (remove)</option>
      </optgroup>
    </select>
  );
}

interface ItemsTableProps extends Highlight {
  items: FoodItem[];
  includeUncertain: boolean;
  /** Full food list for "Other foods"; without it only the model's suggestions are offered. */
  foods?: FoodInfo[];
  /** Enables label editing. */
  onRelabel?: (key: number, choice: LabelChoice) => void;
}

export function ItemsTable({
  items,
  includeUncertain,
  foods = [],
  onRelabel,
  highlight,
  onHighlight,
}: ItemsTableProps) {
  const shares = plateShares(items);
  return (
    <div className="-mx-2 overflow-x-auto">
      <table className="w-full min-w-[32rem] text-left text-sm">
        <caption className="sr-only">Estimated portion and calories per detected food</caption>
        <thead>
          <tr className="muted border-b border-stone-200 dark:border-stone-700">
            <th scope="col" className="px-2 py-2 font-medium">
              Food
            </th>
            <th scope="col" className="px-2 py-2 text-right font-medium">
              <abbr title="Share of the detected food pixels" className="no-underline">
                Plate share
              </abbr>
            </th>
            <th scope="col" className="px-2 py-2 text-right font-medium">
              Grams
            </th>
            <th scope="col" className="px-2 py-2 text-right font-medium">
              kcal
            </th>
            <th scope="col" className="px-2 py-2 text-right font-medium">
              Confidence
            </th>
          </tr>
        </thead>
        <tbody>
          {items.map((it) => {
            const unsure = isUncertain(it);
            const removed = isRemoved(it);
            const excluded = removed || (unsure && !includeUncertain);
            return (
              <tr
                key={itemKey(it)}
                onMouseEnter={() => onHighlight(it.color)}
                onMouseLeave={() => onHighlight(null)}
                data-uncertain={unsure || undefined}
                data-removed={removed || undefined}
                className={`border-b border-stone-100 last:border-0 dark:border-stone-800 ${
                  highlight === it.color ? "bg-saffron-50 dark:bg-saffron-950/40" : ""
                } ${unsure || removed ? "text-stone-500 dark:text-stone-400" : ""}`}
              >
                <th scope="row" className="px-2 py-2.5 font-medium">
                  <span className="flex flex-wrap items-center gap-2">
                    <Swatch color={it.color} muted={unsure || removed} />
                    {onRelabel ? (
                      <LabelSelect item={it} foods={foods} onRelabel={onRelabel} />
                    ) : (
                      capitalize(it.name)
                    )}
                    <ItemTags item={it} />
                  </span>
                </th>
                <td className="px-2 py-2.5 text-right tabular-nums">
                  {removed ? "—" : fmtPct(shares.get(itemKey(it)) ?? 0)}
                </td>
                <td className="px-2 py-2.5 text-right tabular-nums">
                  {removed ? (
                    "—"
                  ) : (
                    <>
                      ~{fmtInt(it.est_grams)} g
                      {it.portion_basis === "serving" && (
                        <span className="muted block text-xs">1 serving</span>
                      )}
                      {it.capped && it.portion_basis !== "serving" && (
                        <span className="muted block text-xs">capped</span>
                      )}
                    </>
                  )}
                </td>
                <td
                  className={`px-2 py-2.5 text-right tabular-nums ${
                    excluded ? "line-through decoration-stone-400" : "font-semibold"
                  }`}
                  title={excluded ? "Not counted in the total" : undefined}
                >
                  {fmtInt(it.est_kcal)}
                  {excluded && <span className="sr-only"> (not counted)</span>}
                </td>
                <td className="px-2 py-2.5 text-right tabular-nums">
                  {it.user_label ? (
                    <span className="muted text-xs">set by you</span>
                  ) : (
                    fmtPct(it.confidence)
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function CoverageNote() {
  return (
    <p className="muted flex gap-2 rounded-2xl border border-stone-200 px-4 py-3 text-sm dark:border-stone-700">
      <span aria-hidden="true">ℹ️</span>
      <span>
        Nibble is trained on FoodSeg103, which covers mostly Western and East Asian dishes. Results
        on Indian dishes may be inaccurate.
      </span>
    </p>
  );
}

export function Assumptions({ items }: { items: string[] }) {
  return (
    <details className="card group">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-2 font-semibold">
        <span>
          <span aria-hidden="true">🔍 </span>How we estimated this
        </span>
        <span aria-hidden="true" className="transition group-open:rotate-180">
          ▾
        </span>
      </summary>
      <ol className="mt-4 list-decimal space-y-2 pl-5 text-sm">
        {items.map((a) => (
          <li key={a}>{a}</li>
        ))}
        <li>
          Items the model is less than {UNCERTAIN_BELOW * 100}% confident about are marked
          "uncertain" and left out of the total unless you include them.
        </li>
        <li>
          The model can mix up similar foods. Use the food dropdown in the table to correct a label
          or mark something as not food; grams and calories update to match.
        </li>
      </ol>
      <p className="muted mt-4 text-xs">
        Formula: grams = area (cm²) × typical thickness (cm) × density (g/cm³); kcal = grams × kcal
        per 100 g ÷ 100. Drinks and soups count as one serving. All values are rough estimates, not
        medical advice.
      </p>
    </details>
  );
}
