import { lazy, Suspense, useEffect, useId, useState } from "react";
import { getFoods } from "../api/client";
import { itemKey, relabel, type LabelChoice } from "../lib/labels";
import { summarize } from "../lib/uncertainty";
import { MODEL_LABELS, type AnalysisView, type FoodInfo, type FoodItem } from "../types/api";
import { DemoBanner } from "./DemoBanner";
import { SampleBadge } from "./DemoPicker";
import { SAMPLE_BADGE } from "../lib/demo";
import { MaskCanvas } from "./MaskCanvas";
import { Assumptions, CoverageNote, ItemsTable, Legend, TotalCard } from "./results";

// Recharts is heavy; load it only once there is something to chart.
const CalorieDonut = lazy(() => import("./CalorieDonut"));

export function NoFoodFound() {
  return (
    <div className="card text-center" role="status">
      <p aria-hidden="true" className="text-5xl">
        🤔
      </p>
      <h3 className="mt-2 text-xl font-semibold">Hmm, no food spotted on this plate</h3>
      <p className="muted mx-auto mt-2 max-w-md">
        Try a brighter, top-down photo with the whole plate in frame, or pick a different model.
      </p>
    </div>
  );
}

interface ResultsViewProps {
  view: AnalysisView;
  /** Called with the edited item list whenever the user changes a label. */
  onItemsChange?: (items: FoodItem[]) => void;
}

export function ResultsView({ view, onItemsChange }: ResultsViewProps) {
  const { result, imageSrc, maskSrc } = view;
  const [opacity, setOpacity] = useState(0.55);
  const [highlight, setHighlight] = useState<string | null>(null);
  const [includeUncertain, setIncludeUncertain] = useState(false);
  const sliderId = useId();
  const [items, setItems] = useState<FoodItem[]>(result.items);
  const [foods, setFoods] = useState<FoodInfo[]>([]);

  // The full food list for "Other foods"; without it, only the model's suggestions are shown.
  useEffect(() => {
    let alive = true;
    getFoods()
      .then((list) => alive && setFoods(list))
      .catch(() => undefined);
    return () => {
      alive = false;
    };
  }, []);

  function handleRelabel(key: number, choice: LabelChoice) {
    const next = items.map((it) => (itemKey(it) === key ? relabel(it, choice, foods) : it));
    setItems(next);
    onItemsChange?.(next);
  }

  const itemNames = items.map((i) => i.name).join(", ");
  const summary = summarize(items, includeUncertain);

  return (
    <section aria-labelledby="results-title" className="space-y-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="results-title" className="text-2xl font-bold">
          Here's what we found
        </h2>
        <p className="muted text-sm">
          {MODEL_LABELS[result.model]} · {result.inference_ms} ms ·{" "}
          {result.plate_detected ? "plate detected" : "no plate detected"}
        </p>
      </div>

      {view.sample && <SampleBadge text={`${SAMPLE_BADGE}: ${view.sample.label}`} />}

      {result.demo_mode && <DemoBanner />}

      <div className="card">
        <div className="grid gap-4 sm:grid-cols-2">
          <figure>
            <img
              src={imageSrc}
              alt="Your original food photo"
              className="h-auto w-full rounded-2xl object-contain"
            />
            <figcaption className="muted mt-2 text-center text-sm">Original</figcaption>
          </figure>
          <figure>
            <MaskCanvas
              imageSrc={imageSrc}
              maskSrc={maskSrc}
              opacity={opacity}
              highlight={highlight}
              label={
                items.length
                  ? `Segmentation overlay showing ${itemNames}`
                  : "Segmentation overlay, no food detected"
              }
            />
            <figcaption className="muted mt-2 text-center text-sm">Segmentation overlay</figcaption>
          </figure>
        </div>
        <div className="mt-4 flex items-center gap-3">
          <label htmlFor={sliderId} className="shrink-0 text-sm font-medium">
            Mask opacity
          </label>
          <input
            id={sliderId}
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="w-full accent-saffron-700"
          />
          <span className="w-10 text-right text-sm tabular-nums">{Math.round(opacity * 100)}%</span>
        </div>
        {items.length > 0 && (
          <div className="mt-4">
            <Legend items={items} highlight={highlight} onHighlight={setHighlight} />
          </div>
        )}
      </div>

      {items.length === 0 ? (
        <NoFoodFound />
      ) : (
        <>
          <div className="grid gap-5 md:grid-cols-[1fr_1.2fr]">
            <TotalCard
              total={summary.total}
              count={summary.counted.length}
              uncertainCount={summary.uncertain.length}
              includeUncertain={includeUncertain}
              onIncludeUncertainChange={setIncludeUncertain}
            />
            <div className="card flex flex-col items-center justify-center">
              <h3 className="mb-2 self-start font-semibold">Calorie breakdown</h3>
              <Suspense fallback={<div className="h-[220px] w-[220px]" aria-hidden="true" />}>
                <CalorieDonut
                  items={summary.counted}
                  total={summary.total}
                  highlight={highlight}
                  onHighlight={setHighlight}
                />
              </Suspense>
            </div>
          </div>
          <div className="card">
            <h3 className="font-semibold">Item by item</h3>
            <p className="muted mb-3 text-sm">
              Wrong food? Pick the right one from the list, or choose "Not food" to remove it.
            </p>
            <ItemsTable
              items={items}
              includeUncertain={includeUncertain}
              foods={foods}
              onRelabel={handleRelabel}
              highlight={highlight}
              onHighlight={setHighlight}
            />
          </div>
        </>
      )}

      <CoverageNote />
      <Assumptions items={result.assumptions} />
    </section>
  );
}
