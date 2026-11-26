import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { friendlyError, getModels, predict } from "../api/client";
import { LogoMark } from "../components/Logo";
import { DemoPicker } from "../components/DemoPicker";
import { ModelSelector } from "../components/ModelSelector";
import { ResultsView } from "../components/ResultsView";
import { ErrorNotice, Spinner } from "../components/Spinner";
import { UploadDropzone } from "../components/UploadDropzone";
import { useHealth } from "../hooks/useHealth";
import { useHistory } from "../hooks/useHistory";
import { useImageFile } from "../hooks/useImageFile";
import { toHistoryEntry, toView, withItems } from "../lib/analysis";
import { fetchDemoFile, preloadDemoImages, type DemoSample } from "../lib/demo";
import { parsePlateCm } from "../lib/format";
import type { AnalysisView, FoodItem, ModelKey } from "../types/api";

export function AnalyzePage() {
  const { file, previewUrl, setFile } = useImageFile();
  const [model, setModel] = useState<ModelKey>("deeplabv3plus");
  const [recommended, setRecommended] = useState<ModelKey | null>(null);
  const userPickedModel = useRef(false);
  const [plateCm, setPlateCm] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<AnalysisView | null>(null);
  // The demo sample currently loaded as the photo (null for the user's own photo).
  const [sample, setSample] = useState<DemoSample | null>(null);
  const [runId, setRunId] = useState(0); // remounts ResultsView so its UI state resets
  const [searchParams, setSearchParams] = useSearchParams();
  const history = useHistory();
  // History entry of the result on screen, and label edits made before it was saved.
  const savedEntryId = useRef<string | null>(null);
  const pendingItems = useRef<FoodItem[] | null>(null);
  const resultsRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const plateId = useId();
  const plateHintId = useId();

  // Reopen an analysis from History (/?entry=<id>). A fresh analysis takes precedence.
  const entryId = searchParams.get("entry");
  const { get: getEntry } = history;
  const reopened = useMemo<AnalysisView | null>(() => {
    const entry = entryId ? getEntry(entryId) : undefined;
    return entry
      ? {
          imageSrc: entry.imageSrc,
          maskSrc: entry.maskSrc,
          result: entry.result,
          ...(entry.sample ? { sample: entry.sample } : {}),
        }
      : null;
  }, [entryId, getEntry]);
  const shownView = view ?? reopened;
  const missingEntry = Boolean(entryId) && !reopened && !view;

  useEffect(() => () => abortRef.current?.abort(), []);
  useEffect(() => preloadDemoImages(), []);

  // Default to the trained model with the best test mIoU, unless the user already chose one.
  // Re-runs once the server comes up, in case the page was opened while it was starting.
  const serverUp = useHealth().health !== null;
  useEffect(() => {
    const ctrl = new AbortController();
    getModels(ctrl.signal)
      .then((res) => {
        const best = res.recommended_model;
        if (!best) return;
        setRecommended(best);
        if (!userPickedModel.current) setModel(best);
      })
      .catch(() => undefined); // keep the built-in default if the server can't be reached
    return () => ctrl.abort();
  }, [serverUp]);

  /** Keep History in sync when the user corrects labels. */
  function saveCorrections(items: FoodItem[]) {
    pendingItems.current = items;
    const id = view ? savedEntryId.current : entryId;
    if (id) history.update(id, (entry) => withItems(entry, items));
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (!file || !previewUrl) {
      setError("Pick a photo first. Drag one in, choose a file or use your camera.");
      return;
    }
    await runAnalysis(file, previewUrl, sample);
  }

  /** Load a sample photo and analyse it straight away (live, through /api/predict). */
  async function onDemo(picked: DemoSample) {
    setError(null);
    setLoading(true);
    try {
      const demoFile = await fetchDemoFile(picked);
      const url = setFile(demoFile);
      setView(null); // the old result's photo URL has just been revoked
      setSample(picked);
      if (url) await runAnalysis(demoFile, url, picked);
    } catch {
      setError("Couldn't load that sample photo. Please try again.");
      setLoading(false);
    }
  }

  async function runAnalysis(photo: File, imageSrc: string, from: DemoSample | null) {
    const plate = parsePlateCm(plateCm);
    if (plate === "invalid") {
      setError("Plate diameter should be between 10 and 60 cm.");
      setLoading(false);
      return;
    }
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    setError(null);
    try {
      const response = await predict(photo, model, plate, ctrl.signal);
      const next = toView(
        response,
        imageSrc,
        from ? { id: from.id, label: from.label } : undefined,
      );
      setView(next);
      setRunId((r) => r + 1);
      if (entryId) setSearchParams({}, { replace: true });
      requestAnimationFrame(() =>
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }),
      );
      savedEntryId.current = null;
      pendingItems.current = null;
      toHistoryEntry(next)
        .then((entry) => {
          const items = pendingItems.current; // edits made while the entry was being saved
          history.add(items ? withItems(entry, items) : entry);
          savedEntryId.current = entry.id;
        })
        .catch(() => undefined); // history is best-effort
    } catch (err) {
      if (!ctrl.signal.aborted) setError(friendlyError(err));
    } finally {
      if (abortRef.current === ctrl) setLoading(false);
    }
  }

  return (
    <div className="space-y-10">
      <section className="flex flex-col items-center gap-3 pt-2 text-center sm:pt-6">
        <LogoMark size={64} />
        <h1
          className="text-5xl font-semibold tracking-tight sm:text-6xl"
          style={{ fontFamily: "var(--font-display)" }}
        >
          Nibble
        </h1>
        <p className="text-xl font-medium text-saffron-800 dark:text-saffron-300">
          Know what you eat
        </p>
        <p className="muted max-w-xl">
          Snap or upload a photo of your plate. We'll spot each food, estimate the portion and add
          up the calories.
        </p>
      </section>

      <form onSubmit={onSubmit} className="card mx-auto max-w-3xl space-y-6" noValidate>
        <UploadDropzone
          previewUrl={previewUrl}
          onFile={(f) => {
            setFile(f);
            setSample(null);
            setView(null); // the old result's photo URL is about to be revoked
            setError(null);
          }}
          onError={setError}
          disabled={loading}
        />

        <DemoPicker onPick={onDemo} disabled={loading} />

        <ModelSelector
          value={model}
          onChange={(key) => {
            userPickedModel.current = true;
            setModel(key);
          }}
          disabled={loading}
          recommended={recommended}
        />

        <details className="rounded-2xl border border-stone-200 px-4 py-3 dark:border-stone-700">
          <summary className="cursor-pointer text-sm font-semibold">Advanced</summary>
          <div className="mt-3 flex flex-col gap-1">
            <label htmlFor={plateId} className="text-sm font-medium">
              Plate diameter (cm)
            </label>
            <input
              id={plateId}
              type="number"
              inputMode="decimal"
              min={10}
              max={60}
              step={0.5}
              placeholder="26"
              value={plateCm}
              onChange={(e) => setPlateCm(e.target.value)}
              aria-describedby={plateHintId}
              className="w-36 rounded-xl border border-stone-300 bg-white px-3 py-2 dark:border-stone-600 dark:bg-stone-800"
            />
            <p id={plateHintId} className="muted text-xs">
              Used to convert pixels to centimetres. A standard dinner plate is about 26 cm.
            </p>
          </div>
        </details>

        {missingEntry && !error && (
          <ErrorNotice message="That analysis is no longer in your history." />
        )}
        {error && <ErrorNotice message={error} onDismiss={() => setError(null)} />}

        <div className="flex justify-center">
          <button type="submit" className="btn-primary min-w-48 text-lg" disabled={loading}>
            {loading ? (
              <>
                <Spinner /> Taking a bite…
              </>
            ) : (
              <>
                <span aria-hidden="true">🍴</span> Analyze
              </>
            )}
          </button>
        </div>
        <p aria-live="polite" className="sr-only">
          {loading ? "Analyzing your photo" : shownView ? "Results ready" : ""}
        </p>
      </form>

      <div ref={resultsRef} className="scroll-mt-24">
        {shownView && (
          <ResultsView
            key={`${entryId ?? "new"}-${runId}`}
            view={shownView}
            onItemsChange={saveCorrections}
          />
        )}
      </div>
    </div>
  );
}
