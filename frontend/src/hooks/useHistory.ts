import { useCallback, useEffect, useState } from "react";
import type { AnalysisView, ModelKey } from "../types/api";

export const HISTORY_KEY = "nibble-history";
export const HISTORY_LIMIT = 20;

export interface HistoryEntry extends AnalysisView {
  id: string;
  createdAt: string;
  model: ModelKey;
  totalKcal: number;
  thumb: string;
}

export function readHistory(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

/** Save entries, dropping the oldest ones if the browser storage quota is hit. */
function writeHistory(entries: HistoryEntry[]): HistoryEntry[] {
  let list = entries.slice(0, HISTORY_LIMIT);
  while (list.length) {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(list));
      return list;
    } catch {
      list = list.slice(0, -1);
    }
  }
  try {
    localStorage.removeItem(HISTORY_KEY);
  } catch {
    /* storage unavailable */
  }
  return [];
}

const listeners = new Set<(e: HistoryEntry[]) => void>();

export function useHistory() {
  const [entries, setEntries] = useState<HistoryEntry[]>(readHistory);

  useEffect(() => {
    listeners.add(setEntries);
    return () => {
      listeners.delete(setEntries);
    };
  }, []);

  const publish = (next: HistoryEntry[]) => listeners.forEach((l) => l(next));

  const add = useCallback((entry: HistoryEntry) => {
    publish(writeHistory([entry, ...readHistory().filter((e) => e.id !== entry.id)]));
  }, []);

  const remove = useCallback((id: string) => {
    publish(writeHistory(readHistory().filter((e) => e.id !== id)));
  }, []);

  const clear = useCallback(() => {
    try {
      localStorage.removeItem(HISTORY_KEY);
    } catch {
      /* storage unavailable */
    }
    publish([]);
  }, []);

  const get = useCallback((id: string) => readHistory().find((e) => e.id === id), []);

  /** Replace one entry (e.g. after the user corrected labels). No-op if it is gone. */
  const update = useCallback((id: string, change: (entry: HistoryEntry) => HistoryEntry) => {
    const list = readHistory();
    if (!list.some((e) => e.id === id)) return;
    publish(writeHistory(list.map((e) => (e.id === id ? change(e) : e))));
  }, []);

  return { entries, add, remove, clear, get, update };
}
