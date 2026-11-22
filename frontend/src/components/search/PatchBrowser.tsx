import clsx from 'clsx';
import { AnimatePresence, motion } from 'framer-motion';
import { useEffect, useState } from 'react';
import { ApiError, listPatches } from '@/lib/api';
import { useReducedMotion } from '@/lib/reducedMotion';
import type { ModalityId, PatchList, PatchSummary, Season, SplitFilter } from '@/lib/types';
import EmptyState from './EmptyState';
import OfflineBanner from './OfflineBanner';
import PatchCard from './PatchCard';
import {
  BEN19_LABELS, MODALITY_COLOR, MODALITY_SHORT, SEASONS, SPLITS,
} from './searchModel';
import s from './PatchBrowser.module.css';

const PAGE_SIZE = 24;

interface Props {
  selectedId: string | null;
  onSelect: (p: PatchSummary) => void;
  onDetails: (p: PatchSummary, trigger: HTMLElement) => void;
}

type Load =
  | { kind: 'loading' }
  | { kind: 'ready'; data: PatchList }
  | { kind: 'error'; error: ApiError };

/** Query picker: filters, search, s1/s2 thumbnail toggle and a paginated grid. */
export default function PatchBrowser({ selectedId, onSelect, onDetails }: Props) {
  const reduced = useReducedMotion();
  const [split, setSplit] = useState<SplitFilter>('all');
  const [label, setLabel] = useState('');
  const [season, setSeason] = useState<Season | ''>('');
  const [qInput, setQInput] = useState('');
  const [q, setQ] = useState('');
  const [offset, setOffset] = useState(0);
  const [thumb, setThumb] = useState<ModalityId>('s2');
  const [load, setLoad] = useState<Load>({ kind: 'loading' });
  const [reloadKey, setReloadKey] = useState(0);

  // Debounce the substring search; a new query always returns to the first page.
  useEffect(() => {
    const id = window.setTimeout(() => {
      setQ(qInput.trim());
      setOffset(0);
    }, 300);
    return () => window.clearTimeout(id);
  }, [qInput]);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoad({ kind: 'loading' });
    listPatches(
      {
        split, label: label || undefined, season: season || undefined,
        q: q || undefined, limit: PAGE_SIZE, offset,
      },
      ctrl.signal,
    )
      .then((data) => setLoad({ kind: 'ready', data }))
      .catch((e: unknown) => {
        if (e instanceof DOMException && e.name === 'AbortError') return;
        setLoad({ kind: 'error', error: e instanceof ApiError ? e : new ApiError('UNKNOWN', 0, String(e)) });
      });
    return () => ctrl.abort();
  }, [split, label, season, q, offset, reloadKey]);

  const onFilter = <T,>(set: (v: T) => void) => (v: T) => { set(v); setOffset(0); };
  const hasFilters = split !== 'all' || label !== '' || season !== '' || qInput !== '';
  const reset = () => { setSplit('all'); setLabel(''); setSeason(''); setQInput(''); setQ(''); setOffset(0); };

  const total = load.kind === 'ready' ? load.data.total : 0;
  const from = total === 0 ? 0 : offset + 1;
  const to = load.kind === 'ready' ? Math.min(offset + load.data.items.length, total) : 0;

  return (
    <section className={s.browser} aria-label="Patch browser">
      <header className={s.head}>
        <div className={s.toggle} role="radiogroup" aria-label="Thumbnail modality">
          {(['s2', 's1'] as ModalityId[]).map((m) => (
            <label key={m} className={clsx('t-mono', s.toggleItem, thumb === m && s.on)} style={{ '--c': MODALITY_COLOR[m] } as React.CSSProperties}>
              <input
                type="radio" name="thumb-modality" value={m} checked={thumb === m}
                onChange={() => setThumb(m)} className="sr-only"
              />
              <span className={s.swatch} aria-hidden="true" />
              {MODALITY_SHORT[m]}
            </label>
          ))}
        </div>
      </header>

      <div className={s.filters}>
        <label className={s.field}>
          <span className={clsx('t-mono', s.fieldLabel)}>Search id</span>
          <input
            className={s.input} type="search" inputMode="search" placeholder="e.g. 20170613"
            value={qInput} onChange={(e) => setQInput(e.target.value)} autoComplete="off" spellCheck={false}
          />
        </label>
        <label className={s.field}>
          <span className={clsx('t-mono', s.fieldLabel)}>Split</span>
          <select className={s.input} value={split} onChange={(e) => onFilter(setSplit)(e.target.value as SplitFilter)}>
            {SPLITS.map((v) => <option key={v} value={v}>{v}</option>)}
          </select>
        </label>
        <label className={s.field}>
          <span className={clsx('t-mono', s.fieldLabel)}>Season</span>
          <select className={s.input} value={season} onChange={(e) => onFilter(setSeason)(e.target.value as Season | '')}>
            <option value="">any</option>
            {SEASONS.map((v) => <option key={v} value={v}>{v}</option>)}
          </select>
        </label>
        <label className={clsx(s.field, s.wide)}>
          <span className={clsx('t-mono', s.fieldLabel)}>Label (BigEarthNet-19)</span>
          <select className={s.input} value={label} onChange={(e) => onFilter(setLabel)(e.target.value)}>
            <option value="">any</option>
            {BEN19_LABELS.map((v) => <option key={v} value={v}>{v}</option>)}
          </select>
        </label>
      </div>

      <div className={s.status} aria-live="polite">
        <span className="t-mono t-muted">
          {load.kind === 'loading' && 'Loading patches…'}
          {load.kind === 'ready' && (total === 0 ? '0 patches' : `${from}–${to} of ${total.toLocaleString('en')}`)}
          {load.kind === 'error' && 'Unavailable'}
        </span>
        {hasFilters && (
          <button type="button" className={clsx('t-mono', s.link)} onClick={reset}>Clear filters</button>
        )}
      </div>

      <div className={s.body}>
        <AnimatePresence mode="wait" initial={false}>
          {load.kind === 'loading' && (
            <motion.ul
              key="skeleton" className={s.grid} aria-hidden="true"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: reduced ? 0 : 0.15 }}
            >
              {Array.from({ length: 12 }, (_, i) => (
                <li key={i} className={s.skel}><span className={s.skelImg} /><span className={s.skelLine} /><span className={clsx(s.skelLine, s.short)} /></li>
              ))}
            </motion.ul>
          )}

          {load.kind === 'error' && (
            <motion.div key="error" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: reduced ? 0 : 0.2 }}>
              {load.error.code === 'NETWORK' ? (
                <OfflineBanner scope="Patch browser" onRetry={() => setReloadKey((k) => k + 1)} />
              ) : (
                <EmptyState eyebrow={`Error ${load.error.status || ''}`.trim()} title="Could not load patches" motif={false}>
                  <p>{load.error.message}</p>
                  <button type="button" className={clsx('t-mono', s.link)} onClick={() => setReloadKey((k) => k + 1)}>Retry</button>
                </EmptyState>
              )}
            </motion.div>
          )}

          {load.kind === 'ready' && load.data.items.length === 0 && (
            <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: reduced ? 0 : 0.2 }}>
              <EmptyState eyebrow="No matches" title="No patches fit those filters." motif={false}>
                <p>Labels are only filterable once the catalog has been built from the label files.</p>
                {hasFilters && <button type="button" className={clsx('t-mono', s.link)} onClick={reset}>Clear filters</button>}
              </EmptyState>
            </motion.div>
          )}

          {load.kind === 'ready' && load.data.items.length > 0 && (
            <motion.ul
              key={`grid-${thumb}-${split}-${label}-${season}-${q}-${offset}`} className={s.grid}
              initial={{ opacity: 0, y: reduced ? 0 : 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
              transition={{ duration: reduced ? 0 : 0.3, ease: [0.22, 1, 0.36, 1] }}
            >
              {load.data.items.map((p) => (
                <PatchCard
                  key={p.patch_id} patch={p} modality={thumb} selected={p.patch_id === selectedId}
                  onSelect={onSelect} onDetails={onDetails}
                />
              ))}
            </motion.ul>
          )}
        </AnimatePresence>
      </div>

      {load.kind === 'ready' && total > PAGE_SIZE && (
        <nav className={s.pager} aria-label="Pagination">
          <button type="button" className={clsx('t-mono', s.pageBtn)} disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>
            ← Prev
          </button>
          <span className="t-mono t-muted">Page {Math.floor(offset / PAGE_SIZE) + 1} / {Math.ceil(total / PAGE_SIZE)}</span>
          <button type="button" className={clsx('t-mono', s.pageBtn)} disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>
            Next →
          </button>
        </nav>
      )}
    </section>
  );
}
