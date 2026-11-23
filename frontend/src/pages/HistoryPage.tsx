import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { HISTORY_LIMIT, useHistory } from "../hooks/useHistory";
import { fmtDate, fmtInt } from "../lib/format";
import { MODEL_LABELS } from "../types/api";

export function HistoryPage() {
  const { entries, remove, clear } = useHistory();
  const [confirming, setConfirming] = useState(false);
  const navigate = useNavigate();

  return (
    <div className="space-y-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-4xl font-bold tracking-tight">History</h1>
          <p className="muted mt-1">
            Your last {HISTORY_LIMIT} analyses, saved only in this browser.
          </p>
        </div>
        {entries.length > 0 && (
          <button
            type="button"
            className={confirming ? "btn-primary" : "btn-secondary"}
            onClick={() => {
              if (confirming) {
                clear();
                setConfirming(false);
              } else {
                setConfirming(true);
              }
            }}
            onBlur={() => setConfirming(false)}
          >
            {confirming ? "Tap again to clear everything" : "Clear history"}
          </button>
        )}
      </header>

      {entries.length === 0 ? (
        <div className="card text-center">
          <p aria-hidden="true" className="text-5xl">
            🍽️
          </p>
          <h2 className="mt-2 text-xl font-semibold">Nothing here yet</h2>
          <p className="muted mt-1">Your analyses will show up here after your first bite.</p>
          <Link to="/" className="btn-primary mt-5">
            Analyze a photo
          </Link>
        </div>
      ) : (
        <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {entries.map((e) => (
            <li key={e.id} className="card flex items-center gap-4 !p-3">
              <button
                type="button"
                onClick={() => navigate(`/?entry=${encodeURIComponent(e.id)}`)}
                className="flex flex-1 items-center gap-4 rounded-2xl text-left"
                aria-label={`Reopen ${MODEL_LABELS[e.model]} analysis from ${fmtDate(e.createdAt)}, ${fmtInt(e.totalKcal)} kcal`}
              >
                <img
                  src={e.thumb}
                  alt=""
                  className="h-20 w-20 shrink-0 rounded-xl object-cover"
                  loading="lazy"
                />
                <span className="min-w-0">
                  <span className="block text-2xl font-bold tabular-nums">
                    {fmtInt(e.totalKcal)} <span className="text-sm font-medium">kcal</span>
                  </span>
                  <span className="muted block text-sm">{MODEL_LABELS[e.model]}</span>
                  <span className="muted block text-xs">{fmtDate(e.createdAt)}</span>
                  {e.result.demo_mode && (
                    <span className="mt-1 inline-block rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-900 dark:bg-amber-900/60 dark:text-amber-100">
                      demo
                    </span>
                  )}
                </span>
              </button>
              <button
                type="button"
                onClick={() => remove(e.id)}
                className="self-start rounded-full px-2 py-1 text-lg leading-none text-stone-500 hover:bg-stone-100 hover:text-stone-900 dark:hover:bg-stone-800 dark:hover:text-stone-100"
                aria-label={`Delete analysis from ${fmtDate(e.createdAt)}`}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
