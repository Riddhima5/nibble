import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { getHealth } from "../api/client";
import type { HealthResponse } from "../types/api";

interface HealthState {
  health: HealthResponse | null;
  unreachable: boolean;
}

const HealthContext = createContext<HealthState>({ health: null, unreachable: false });

export function HealthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<HealthState>({ health: null, unreachable: false });

  useEffect(() => {
    const ctrl = new AbortController();
    getHealth(ctrl.signal)
      .then((health) => setState({ health, unreachable: false }))
      .catch((err) => {
        if (!ctrl.signal.aborted) setState({ health: null, unreachable: true });
        return err;
      });
    return () => ctrl.abort();
  }, []);

  return <HealthContext.Provider value={state}>{children}</HealthContext.Provider>;
}

// eslint-disable-next-line react-refresh/only-export-components
export function useHealth() {
  return useContext(HealthContext);
}
