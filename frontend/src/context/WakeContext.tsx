import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { ApiError, getApiBase, wakeHealthCheck } from "../api/client";
import type { HealthResponse } from "../api/types";

type WakeState =
  | { phase: "waking"; elapsedMs: number }
  | { phase: "ready"; health: HealthResponse }
  | { phase: "error"; error: ApiError };

const WakeContext = createContext<WakeState>({ phase: "waking", elapsedMs: 0 });

export function WakeProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<WakeState>({ phase: "waking", elapsedMs: 0 });

  useEffect(() => {
    let cancelled = false;
    wakeHealthCheck((elapsedMs) => {
      if (!cancelled) setState({ phase: "waking", elapsedMs });
    })
      .then((result) => {
        if (!cancelled) setState({ phase: "ready", health: result.data as HealthResponse });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError) setState({ phase: "error", error: err });
        else {
          const url = `${getApiBase()}/api/health`;
          setState({
            phase: "error",
            error: new ApiError(`Request failed for ${url} (status no response)`, url, null),
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const value = useMemo(() => state, [state]);
  return <WakeContext.Provider value={value}>{children}</WakeContext.Provider>;
}

export function useWake() {
  return useContext(WakeContext);
}
