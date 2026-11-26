import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { getHealth } from "../api/client";
import type { HealthResponse } from "../types/api";

interface HealthState {
  health: HealthResponse | null;
  unreachable: boolean;
}

/** How often to retry while the API is not reachable (it can take ~1 min to start). */
export const HEALTH_RETRY_MS = 3000;

const HealthContext = createContext<HealthState>({ health: null, unreachable: false });

export function HealthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<HealthState>({ health: null, unreachable: false });

  // Keep retrying until the API answers, so the page recovers by itself when it was opened
  // before the server finished loading the models.
  useEffect(() => {
    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const check = () => {
      getHealth(ctrl.signal)
        .then((health) => setState({ health, unreachable: false }))
        .catch(() => {
          if (ctrl.signal.aborted) return;
          setState({ health: null, unreachable: true });
          timer = setTimeout(check, HEALTH_RETRY_MS);
        });
    };
    check();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, []);

  return <HealthContext.Provider value={state}>{children}</HealthContext.Provider>;
}

// eslint-disable-next-line react-refresh/only-export-components
export function useHealth() {
  return useContext(HealthContext);
}
