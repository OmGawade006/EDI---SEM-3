import { useEffect, useSyncExternalStore } from 'react';
import { ApiError, getMetadata } from './api';
import type { Metadata } from './types';

interface MetaState {
  data: Metadata | null;
  error: ApiError | null;
  loading: boolean;
  /** true when the last attempt failed with a NETWORK error */
  offline: boolean;
}

let state: MetaState = { data: null, error: null, loading: false, offline: false };
let inflight: Promise<void> | null = null;
const listeners = new Set<() => void>();

function set(next: Partial<MetaState>) {
  state = { ...state, ...next };
  listeners.forEach((l) => l());
}

/** Fetch once and cache module-wide. Pass force to retry (e.g. after going offline). */
export function loadMetadata(force = false): Promise<void> {
  if (inflight) return inflight;
  if (state.data && !force) return Promise.resolve();
  set({ loading: true });
  inflight = getMetadata()
    .then((data) => set({ data, error: null, loading: false, offline: false }))
    .catch((e: unknown) => {
      const err = e instanceof ApiError ? e : new ApiError('UNKNOWN', 0, String(e));
      set({ error: err, loading: false, offline: err.code === 'NETWORK' });
    })
    .finally(() => { inflight = null; });
  return inflight;
}

const subscribe = (l: () => void) => { listeners.add(l); return () => { listeners.delete(l); }; };
const getSnapshot = () => state;

export function useMetadata(): MetaState & { refetch: () => void } {
  const s = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  useEffect(() => { void loadMetadata(); }, []);
  return { ...s, refetch: () => void loadMetadata(true) };
}