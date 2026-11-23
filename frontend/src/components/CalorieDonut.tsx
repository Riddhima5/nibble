import { Pie, PieChart, Tooltip } from "recharts";
import { capitalize, fmtInt, fmtPct } from "../lib/format";
import type { FoodItem } from "../types/api";
import { Swatch } from "./results";

type Highlight = { highlight: string | null; onHighlight: (color: string | null) => void };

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

export default function CalorieDonut({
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
