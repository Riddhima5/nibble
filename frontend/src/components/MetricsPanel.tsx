import { Bar, BarChart, CartesianGrid, Legend, Tooltip, XAxis, YAxis } from "recharts";
import { ResponsiveContainer } from "recharts";
import { fmtParams, fmtPct } from "../lib/format";
import type { ModelInfo } from "../types/api";

function inferenceMs(m: ModelInfo): number | null {
  return m.runtime_avg_inference_ms ?? m.metrics.avg_inference_ms;
}

const axisTick = { fill: "currentColor", fontSize: 12 };
const tooltipStyle = {
  contentStyle: {
    borderRadius: 12,
    border: "1px solid rgb(214 211 209)",
    background: "var(--donut-gap)",
    color: "inherit",
  },
  cursor: { fill: "rgba(120,113,108,0.12)" },
};

export function MetricsPanel({
  models,
  metricsSource,
}: {
  models: ModelInfo[];
  metricsSource: string | null;
}) {
  const hasAccuracy = models.some((m) => m.metrics.miou !== null || m.metrics.pixel_acc !== null);
  const accuracyData = models.map((m) => ({
    name: m.name,
    mIoU: m.metrics.miou !== null ? +(m.metrics.miou * 100).toFixed(1) : null,
    "Pixel accuracy": m.metrics.pixel_acc !== null ? +(m.metrics.pixel_acc * 100).toFixed(1) : null,
  }));
  const speedData = models
    .map((m) => ({ name: m.name, ms: inferenceMs(m) }))
    .filter((d) => d.ms !== null);

  return (
    <section aria-labelledby="metrics-title" className="space-y-5">
      <div>
        <h2 id="metrics-title" className="text-2xl font-bold">
          How the models stack up
        </h2>
        <p className="muted text-sm">
          {metricsSource
            ? `Accuracy from ${metricsSource} (FoodSeg103 test split).`
            : "No metrics.json yet. Add backend/weights/metrics.json to show mIoU and pixel accuracy."}{" "}
          Inference time is the live average measured by the server, if available.
        </p>
      </div>

      <div className="card -mx-1 overflow-x-auto">
        <table className="w-full min-w-[34rem] text-left text-sm">
          <caption className="sr-only">Model metrics</caption>
          <thead>
            <tr className="muted border-b border-stone-200 dark:border-stone-700">
              <th scope="col" className="px-2 py-2 font-medium">
                Model
              </th>
              <th scope="col" className="px-2 py-2 text-right font-medium">
                mIoU
              </th>
              <th scope="col" className="px-2 py-2 text-right font-medium">
                Pixel acc.
              </th>
              <th scope="col" className="px-2 py-2 text-right font-medium">
                Params
              </th>
              <th scope="col" className="px-2 py-2 text-right font-medium">
                Input
              </th>
              <th scope="col" className="px-2 py-2 text-right font-medium">
                Avg inference
              </th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => {
              const ms = inferenceMs(m);
              return (
                <tr
                  key={m.key}
                  className="border-b border-stone-100 last:border-0 dark:border-stone-800"
                >
                  <th scope="row" className="px-2 py-2.5 font-medium">
                    {m.name}
                    {m.demo_mode && (
                      <span className="ml-2 rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-900 dark:bg-amber-900/60 dark:text-amber-100">
                        demo
                      </span>
                    )}
                  </th>
                  <td className="px-2 py-2.5 text-right tabular-nums">
                    {m.metrics.miou !== null ? fmtPct(m.metrics.miou, 1) : "—"}
                  </td>
                  <td className="px-2 py-2.5 text-right tabular-nums">
                    {m.metrics.pixel_acc !== null ? fmtPct(m.metrics.pixel_acc, 1) : "—"}
                  </td>
                  <td className="px-2 py-2.5 text-right tabular-nums">{fmtParams(m.params)}</td>
                  <td className="px-2 py-2.5 text-right tabular-nums">
                    {m.input_size}×{m.input_size}
                  </td>
                  <td className="px-2 py-2.5 text-right tabular-nums">
                    {ms !== null ? `${Math.round(ms)} ms` : "—"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        {hasAccuracy && (
          <figure className="card">
            <figcaption className="mb-3 font-semibold">Accuracy (%)</figcaption>
            <div className="h-64 text-stone-600 dark:text-stone-400" aria-hidden="true">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={accuracyData}
                  barGap={2}
                  margin={{ top: 4, right: 8, left: -16, bottom: 0 }}
                >
                  <CartesianGrid vertical={false} stroke="currentColor" strokeOpacity={0.15} />
                  <XAxis dataKey="name" tick={axisTick} tickLine={false} axisLine={false} />
                  <YAxis domain={[0, 100]} tick={axisTick} tickLine={false} axisLine={false} />
                  <Tooltip {...tooltipStyle} formatter={(v) => `${v}%`} />
                  <Legend iconType="circle" wrapperStyle={{ fontSize: 13 }} />
                  <Bar
                    dataKey="mIoU"
                    fill="var(--color-series-1)"
                    radius={[4, 4, 0, 0]}
                    maxBarSize={36}
                  />
                  <Bar
                    dataKey="Pixel accuracy"
                    fill="var(--color-series-2)"
                    radius={[4, 4, 0, 0]}
                    maxBarSize={36}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </figure>
        )}
        {speedData.length > 0 && (
          <figure className="card">
            <figcaption className="mb-3 font-semibold">
              Average inference time (ms, lower is faster)
            </figcaption>
            <div className="h-64 text-stone-600 dark:text-stone-400" aria-hidden="true">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={speedData} margin={{ top: 4, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="currentColor" strokeOpacity={0.15} />
                  <XAxis dataKey="name" tick={axisTick} tickLine={false} axisLine={false} />
                  <YAxis tick={axisTick} tickLine={false} axisLine={false} />
                  <Tooltip
                    {...tooltipStyle}
                    formatter={(v) => [`${Math.round(Number(v))} ms`, "Avg"]}
                  />
                  <Bar
                    dataKey="ms"
                    name="Avg inference"
                    fill="var(--color-series-1)"
                    radius={[4, 4, 0, 0]}
                    maxBarSize={48}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </figure>
        )}
      </div>
    </section>
  );
}
