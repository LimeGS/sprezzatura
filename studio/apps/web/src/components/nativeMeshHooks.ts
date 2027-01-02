import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { newIdempotencyKey } from "../api/idempotency";
import type { Resource } from "../api/types";

export interface EngineCapabilitiesResponse {
  engine?: {
    cudss_authorized?: boolean;
    surface_cuda_authorized?: boolean;
    surface_cuda_probe_matches?: boolean;
    online_fetch_authorized?: boolean;
    worker_status?: string;
  };
}

export function useEngineCapabilities() {
  const query = useQuery({
    queryKey: ["engine-capabilities"],
    queryFn: () => api<EngineCapabilitiesResponse>("capabilities_v1_capabilities_get"),
    retry: false,
  });
  const engine = query.data?.engine;
  const cudssOk = Boolean(engine?.cudss_authorized);
  const surfCudaOk = Boolean(engine?.surface_cuda_authorized && engine?.surface_cuda_probe_matches);
  const onlineFetchOk = Boolean(engine?.online_fetch_authorized);
  return {
    query,
    cudssOk,
    surfCudaOk,
    onlineFetchOk,
  };
}

export interface IdempotentSubmitRequest<TResult> {
  beforeSubmit?: () => Promise<void>;
  fingerprint: unknown;
  submit: (idempotencyKey: string) => Promise<TResult>;
  onSuccess: (result: TResult) => void;
}

export function useIdempotentNativeSubmit() {
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const alive = useRef(true);
  const submitLock = useRef(false);
  const retryKey = useRef<{ fp: string; key: string } | null>(null);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const resetRetryKey = useCallback(() => {
    retryKey.current = null;
  }, []);

  const run = async <TResult>(request: IdempotentSubmitRequest<TResult>): Promise<TResult | undefined> => {
    if (starting || submitLock.current) return undefined;
    submitLock.current = true;
    setStarting(true);
    setError(null);
    try {
      if (request.beforeSubmit) {
        await request.beforeSubmit();
      }
      const fp = JSON.stringify(request.fingerprint);
      if (retryKey.current?.fp !== fp) {
        retryKey.current = { fp, key: newIdempotencyKey() };
      }
      const result = await request.submit(retryKey.current.key);
      if (alive.current) {
        retryKey.current = null;
        request.onSuccess(result);
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
      return result;
    } catch (reason) {
      if (alive.current) setError(reason);
      return undefined;
    } finally {
      submitLock.current = false;
      if (alive.current) setStarting(false);
    }
  };

  return {
    alive,
    starting,
    error,
    setError,
    resetRetryKey,
    run,
  };
}

export function filterAvailableResources(resources: readonly Resource[] | undefined, kind?: string): Resource[] {
  return (resources ?? []).filter(
    (r) => r.status === "AVAILABLE" && Boolean(r.latest_revision_id) && (!kind || r.kind === kind),
  );
}
