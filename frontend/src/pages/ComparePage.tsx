import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { compare, friendlyError, getModels } from "../api/client";
import { DemoBanner } from "../components/DemoBanner";
import { DemoPicker, SampleBadge } from "../components/DemoPicker";
import { MaskCanvas } from "../components/MaskCanvas";
import { MetricsPanel } from "../components/MetricsPanel";
import { ErrorNotice, Spinner } from "../components/Spinner";
import { UploadDropzone } from "../components/UploadDropzone";
import { useHealth } from "../hooks/useHealth";
import { useImageFile } from "../hooks/useImageFile";
import { toView } from "../lib/analysis";
import { fetchDemoFile, preloadDemoImages, SAMPLE_BADGE, type DemoSample } from "../lib/demo";
import { capitalize, fmtInt } from "../lib/format";
import { isUncertain, summarize } from "../lib/uncertainty";
import { CoverageNote, UncertainTag } from "../components/results";
import { MODEL_LABELS, type AnalysisView, type ModelsResponse } from "../types/api";

function CompareCard({ view }: { view: AnalysisView }) {
  const { result } = view;
  const summary = summarize(result.items);
  return (
    <article className="card flex flex-col gap-3" aria-labelledby={`cmp-${result.model}`}>
      <h3 id={`cmp-${result.model}`} className="text-lg font-semibold">
        {MODEL_LABELS[result.model]}
      </h3>
      <MaskCanvas
        imageSrc={view.imageSrc}
        maskSrc={view.maskSrc}
        opacity={0.55}
        highlight={null}
        label={`${MODEL_LABELS[result.model]} segmentation overlay`}
      />
      <dl className="grid grid-cols-2 gap-2 text-center">
        <div className="rounded-2xl bg-saffron-50 p-3 dark:bg-saffron-950/40">
          <dt className="muted text-xs">Total</dt>
          <dd className="text-2xl font-bold tabular-nums" data-testid="compare-total">
            {fmtInt(summary.total)} <span className="text-sm font-medium">kcal</span>
          </dd>
          {summary.uncertain.length > 0 && (
            <dd className="muted text-xs">{summary.uncertain.length} uncertain not counted</dd>
          )}
        </div>
        <div className="rounded-2xl bg-stone-100 p-3 dark:bg-stone-800">
          <dt className="muted text-xs">Inference</dt>
          <dd className="text-2xl font-bold tabular-nums">
            {result.inference_ms} <span className="text-sm font-medium">ms</span>
          </dd>
        </div>
      </dl>
      {result.items.length ? (
        <ul
          className="flex flex-wrap gap-1.5"
          aria-label={`Foods found by ${MODEL_LABELS[result.model]}`}
        >
          {result.items.map((it) => {
            const unsure = isUncertain(it);
            return (
              <li
                key={it.class_id}
                className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-sm ${
                  unsure
                    ? "border-dashed border-stone-300 text-stone-500 dark:border-stone-600 dark:text-stone-400"
                    : "border-stone-200 dark:border-stone-700"
                }`}
              >
                <span
                  aria-hidden="true"
                  className={`h-2.5 w-2.5 rounded-full ${unsure ? "opacity-40" : ""}`}
                  style={{ backgroundColor: it.color }}
                />
                {capitalize(it.name)}
                <span className={`muted tabular-nums ${unsure ? "line-through" : ""}`}>
                  {fmtInt(it.est_kcal)}
                </span>
                {unsure && <UncertainTag />}
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="muted text-sm">Hmm, no food spotted.</p>
      )}
    </article>
  );
}

export function ComparePage() {
  const { file, previewUrl, setFile } = useImageFile();
  const [views, setViews] = useState<AnalysisView[] | null>(null);
  const [sample, setSample] = useState<DemoSample | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const loadModels = useCallback((signal?: AbortSignal) => {
    getModels(signal)
      .then(setModels)
      .catch(() => undefined); // the server notice in the layout covers outages
  }, []);

  // Load the metrics again once the server is up (the page may open while it is starting).
  const serverUp = useHealth().health !== null;
  useEffect(() => {
    if (serverUp) loadModels();
  }, [serverUp, loadModels]);

  useEffect(() => {
    const ctrl = new AbortController();
    loadModels(ctrl.signal);
    return () => {
      ctrl.abort();
      abortRef.current?.abort();
    };
  }, [loadModels]);

  useEffect(() => preloadDemoImages(), []);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (!file || !previewUrl) {
      setError("Pick a photo first, then we'll run all three models on it.");
      return;
    }
    await runCompare(file, previewUrl, sample);
  }

  /** Load a sample photo and run all three models on it straight away (live). */
  async function onDemo(picked: DemoSample) {
    setError(null);
    setLoading(true);
    try {
      const demoFile = await fetchDemoFile(picked);
      const url = setFile(demoFile);
      setViews(null);
      setSample(picked);
      if (url) await runCompare(demoFile, url, picked);
    } catch {
      setError("Couldn't load that sample photo. Please try again.");
      setLoading(false);
    }
  }

  async function runCompare(photo: File, imageSrc: string, from: DemoSample | null) {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    setError(null);
    try {
      const res = await compare(photo, undefined, ctrl.signal);
      const tag = from ? { id: from.id, label: from.label } : undefined;
      setViews(res.results.map((r) => toView(r, imageSrc, tag)));
      loadModels(); // refresh live inference averages
    } catch (err) {
      if (!ctrl.signal.aborted) setError(friendlyError(err));
    } finally {
      if (abortRef.current === ctrl) setLoading(false);
    }
  }

  return (
    <div className="space-y-10">
      <header className="text-center">
        <h1 className="text-4xl font-bold tracking-tight">Compare models</h1>
        <p className="muted mx-auto mt-2 max-w-xl">
          One photo, three models: baseline U-Net, Attention U-Net and DeepLabV3+. See how their
          masks, calorie totals and speed differ.
        </p>
      </header>

      <form onSubmit={onSubmit} className="card mx-auto max-w-3xl space-y-5" noValidate>
        <UploadDropzone
          previewUrl={previewUrl}
          onFile={(f) => {
            setFile(f);
            setSample(null);
            setViews(null);
            setError(null);
          }}
          onError={setError}
          disabled={loading}
        />
        <DemoPicker onPick={onDemo} disabled={loading} />
        {error && <ErrorNotice message={error} onDismiss={() => setError(null)} />}
        <div className="flex justify-center">
          <button type="submit" className="btn-primary min-w-56 text-lg" disabled={loading}>
            {loading ? (
              <>
                <Spinner /> Taking three bites…
              </>
            ) : (
              <>
                <span aria-hidden="true">⚖️</span> Compare all three
              </>
            )}
          </button>
        </div>
      </form>

      {views && (
        <section aria-label="Comparison results" className="space-y-4">
          {views[0]?.sample && <SampleBadge text={`${SAMPLE_BADGE}: ${views[0].sample.label}`} />}
          {views.some((v) => v.result.demo_mode) && <DemoBanner compact />}
          <div className="grid gap-5 md:grid-cols-3">
            {views.map((v) => (
              <CompareCard key={v.result.model} view={v} />
            ))}
          </div>
          <CoverageNote />
        </section>
      )}

      {models && <MetricsPanel models={models.models} metricsSource={models.metrics_source} />}
    </div>
  );
}
