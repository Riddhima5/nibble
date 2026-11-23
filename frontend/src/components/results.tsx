import { Pie, PieChart, Tooltip } from "recharts";
import { capitalize, fmtInt, fmtPct } from "../lib/format";
import type { FoodItem } from "../types/api";

type Highlight = { highlight: string | null; onHighlight: (color: string | null) => void };

export function TotalCard({ total, count }: { total: number; count: number }) {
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
      </p>
    </div>
  );
}

function Swatch({ color }: { color: string }) {
  return (
    <span
      aria-hidden="true"
      className="inline-block h-3.5 w-3.5 shrink-0 rounded-full ring-2 ring-white dark:ring-stone-900"
      style={{ backgroundColor: color }}
    />
  );
}

export function Legend({ items, highlight, onHighlight }: { items: FoodItem[] } & Highlight) {
  return (
    <ul className="flex flex-wrap gap-2" aria-label="Detected foods (hover or focus to highlight)">
      {items.map((it) => (
        <li key={it.class_id}>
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
                : "border-stone-200 bg-white hover:border-stone-400 dark:border-stone-700 dark:bg-stone-900"
            }`}
          >
            <Swatch color={it.color} />
            {capitalize(it.name)}
          </button>
        </li>
      ))}
    </ul>
  );
}

export function ItemsTable({ items, highlight, onHighlight }: { items: FoodItem[] } & Highlight) {
  return (
    <div className="-mx-2 overflow-x-auto">
      <table className="w-full min-w-[28rem] text-left text-sm">
        <caption className="sr-only">Estimated portion and calories per detected food</caption>
        <thead>
          <tr className="muted border-b border-stone-200 dark:border-stone-700">
            <th scope="col" className="px-2 py-2 font-medium">
              Food
            </th>
            <th scope="col" className="px-2 py-2 text-right font-medium">
              Area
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
          {items.map((it) => (
            <tr
              key={it.class_id}
              onMouseEnter={() => onHighlight(it.color)}
              onMouseLeave={() => onHighlight(null)}
              className={`border-b border-stone-100 last:border-0 dark:border-stone-800 ${
                highlight === it.color ? "bg-saffron-50 dark:bg-saffron-950/40" : ""
              }`}
            >
              <th scope="row" className="px-2 py-2.5 font-medium">
                <span className="flex items-center gap-2">
                  <Swatch color={it.color} />
                  {capitalize(it.name)}
                </span>
              </th>
              <td className="px-2 py-2.5 text-right tabular-nums">{it.area_cm2.toFixed(0)} cm²</td>
              <td className="px-2 py-2.5 text-right tabular-nums">~{fmtInt(it.est_grams)} g</td>
              <td className="px-2 py-2.5 text-right font-semibold tabular-nums">
                {fmtInt(it.est_kcal)}
              </td>
              <td className="px-2 py-2.5 text-right tabular-nums">{fmtPct(it.confidence)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

interface TooltipPayload {
  payload?: { payload: FoodItem }[];
  active?: boolean;
}

function DonutTooltip({ active, payload }: TooltipPayload) {
  const it = payload?.[0]?.payload;
  if (!active || !it) return null;
  return (
    <div className="rounded-xl border border-stone-200 bg-white px-3 py-2 text-sm shadow-lg dark:border-stone-700 dark:bg-stone-900">
      <p className="flex items-center gap-2 font-semibold">
        <Swatch color={it.color} />
        {capitalize(it.name)}
      </p>
      <p className="tabular-nums">
        {fmtInt(it.est_kcal)} kcal · ~{fmtInt(it.est_grams)} g
      </p>
    </div>
  );
}

export function CalorieDonut({
  items,
  total,
  highlight,
  onHighlight,
}: { items: FoodItem[]; total: number } & Highlight) {
  const data = items
    .filter((it) => it.est_kcal > 0)
    .map((it) => ({
      ...it,
      fill: it.color,
      fillOpacity: highlight && highlight !== it.color ? 0.3 : 1,
    }));
  if (!data.length) {
    return <p className="muted text-sm">No measurable calories to chart.</p>;
  }
  const summary = data
    .map((it) => `${it.name} ${fmtPct(total ? it.est_kcal / total : 0)}`)
    .join(", ");
  return (
    <figure className="flex flex-col items-center">
      <div className="relative" aria-hidden="true">
        <PieChart width={220} height={220}>
          <Pie
            data={data}
            dataKey="est_kcal"
            nameKey="name"
            innerRadius={62}
            outerRadius={100}
            stroke="var(--donut-gap, #fff)"
            strokeWidth={2}
            isAnimationActive={false}
            onMouseEnter={(_, i) => onHighlight(data[i]?.color ?? null)}
            onMouseLeave={() => onHighlight(null)}
          />
          <Tooltip content={<DonutTooltip />} />
        </PieChart>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-2xl font-bold tabular-nums">{fmtInt(total)}</span>
          <span className="muted text-xs">kcal</span>
        </div>
      </div>
      <figcaption className="sr-only">Calorie share by food: {summary}.</figcaption>
    </figure>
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
      </ol>
      <p className="muted mt-4 text-xs">
        Formula: grams = area (cm²) × typical thickness (cm) × density (g/cm³); kcal = grams × kcal
        per 100 g ÷ 100. All values are rough estimates, not medical advice.
      </p>
    </details>
  );
}
