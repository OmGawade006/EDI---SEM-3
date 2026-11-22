import { useEffect, useSyncExternalStore } from 'react';
import { ApiError, listPatches } from '@/lib/api';
import type { PatchSummary } from '@/lib/types';

export type PreviewStatus = 'idle' | 'loading' | 'ready' | 'offline' | 'empty' | 'error';
interface State { status: PreviewStatus; patch: PatchSummary | null }

let state: State = { status: 'idle', patch: null };
let inflight: Promise<void> | null = null;
const listeners = new Set<() => void>();

function set(next: State) {
  state = next;
  listeners.forEach((l) => l());
}

/** Fetch the first patch once (module-wide cache). Used by the Problem and Pipeline sections. */
export function loadPreviewPatch(force = false): Promise<void> {
  if (inflight) return inflight;
  if (!force && (state.status === 'ready' || state.status === 'empty')) return Promise.resolve();
  set({ status: 'loading', patch: null });
  inflight = listPatches({ split: 'all', limit: 1 })
    .then((res) => {
      const patch = res.items[0] ?? null;
      set({ status: patch ? 'ready' : 'empty', patch });
    })
    .catch((e: unknown) => {
      const offline = e instanceof ApiError && e.code === 'NETWORK';
      set({ status: offline ? 'offline' : 'error', patch: null });
    })
    .finally(() => { inflight = null; });
  return inflight;
}

const subscribe = (l: () => void) => { listeners.add(l); return () => { listeners.delete(l); }; };
const getSnapshot = () => state;

/** First patch from GET /patches?limit=1, with explicit loading / offline / empty / error states. */
export function usePreviewPatch() {
  const s = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  useEffect(() => { if (state.status === 'idle') void loadPreviewPatch(); }, []);
  return { ...s, retry: () => void loadPreviewPatch(true) };
}
