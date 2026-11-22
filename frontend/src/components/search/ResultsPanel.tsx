import clsx from 'clsx';
import { AnimatePresence, motion } from 'framer-motion';
import { useReducedMotion } from '@/lib/reducedMotion';
import EmptyState from './EmptyState';
import OfflineBanner from './OfflineBanner';
import ResultCard from './ResultCard';
import TracePanel from './TracePanel';
import UploadSummary from './UploadSummary';
import { MODALITY_SHORT, type RunState } from './searchModel';
import s from './ResultsPanel.module.css';

interface Props {
  state: RunState;
  /** Re-run the last request (shown on network / generic errors). */
  onRetry: () => void;
}

/** Right-hand panel. Every state is explicit; real result cards render only for a success response. */
export default function ResultsPanel({ state, onRetry }: Props) {
  const reduced = useReducedMotion();
  const key =
    state.kind === 'error' ? `error-${state.error.code}` :
    state.kind === 'success' ? `success-${state.data.request_id}` :
    state.kind === 'upload_success' ? `upload-${state.data.request_id}` :
    state.kind === 'nlq_success' ? `nlq-${state.data.results.length}-${state.data.results[0]?.patch_id ?? ''}` : state.kind;

  const fade = {
    initial: { opacity: 0, y: reduced ? 0 : 12 },
    animate: { opacity: 1, y: 0 },
    exit: { opacity: 0, y: reduced ? 0 : -8 },
    transition: { duration: reduced ? 0 : 0.35, ease: [0.22, 1, 0.36, 1] as const },
  };

  return (
    <section className={s.panel} aria-label="Results" aria-live="polite" aria-busy={state.kind === 'loading'}>
      <AnimatePresence mode="wait" initial={false}>
        <motion.div key={key} {...fade}>
          {state.kind === 'idle' && (
            <EmptyState eyebrow="Results" title="Pick a patch, then run retrieval.">
              <p>
                Choose a query patch from the archive, select a mode, and run. Ranked matches, score
                breakdowns and evidence will appear here once an index exists.
              </p>
            </EmptyState>
          )}

          {state.kind === 'loading' && (
            <div className={s.loading} aria-label="Running retrieval">
              <p className={clsx('t-mono', s.loadingLabel)}>Running retrievalâ€¦</p>
              {state.upload && <p className={clsx('t-mono', s.loadingLabel)}>Encoding on CPU, ~5–10 s</p>}
              {Array.from({ length: 3 }, (_, i) => (
                <div key={i} className={s.skel}>
                  <span className={s.skelThumb} />
                  <span className={s.skelLines}><i /><i /><i /></span>
                </div>
              ))}
            </div>
          )}

          {state.kind === 'error' && state.error.code === 'INDEX_NOT_BUILT' && (
            <div className={s.stack}>
              <EmptyState eyebrow="503 Â· INDEX_NOT_BUILT" title="No index yet â€” the encoder hasn't been trained.">
                <p>
                  The request was valid and passed validation, but no retrieval index has been built, so there are
                  no matches to show. Nothing is simulated.
                </p>
              </EmptyState>
              {state.error.trace
                ? <TracePanel trace={state.error.trace} />
                : <p className={clsx('t-mono', s.noTrace)}>No trace was returned with this error.</p>}
            </div>
          )}

          {state.kind === 'error' && state.error.code === 'NETWORK' && (
            <OfflineBanner scope="Retrieval" onRetry={onRetry} />
          )}

          {state.kind === 'error' && state.error.code !== 'INDEX_NOT_BUILT' && state.error.code !== 'NETWORK' && (
            <div className={s.stack}>
              <EmptyState
                eyebrow={`${state.error.status || 'Error'} Â· ${state.error.code}`}
                title={state.error.code === 'NOT_IMPLEMENTED' ? 'Not implemented yet.' : 'Retrieval failed.'}
                motif={false}
              >
                <p>{state.error.message}</p>
                <button type="button" className={clsx('t-mono', s.retry)} onClick={onRetry}>Retry</button>
              </EmptyState>
              {state.error.trace && <TracePanel trace={state.error.trace} />}
            </div>
          )}

          {state.kind === 'success' && (
            <div className={s.stack}>
              <header className={s.summary}>
                <p className={clsx('t-mono', s.mode)}>
                  {MODALITY_SHORT[state.data.query.modality]} â†’ {MODALITY_SHORT[state.data.target_modality]} Â·{' '}
                  {state.data.mode === 'cross_modal' ? 'cross-modal' : 'same-modal'}
                </p>
                <p className={clsx('t-mono', s.count)}>
                  {state.data.results.length} result{state.data.results.length === 1 ? '' : 's'} Â· index {state.data.index.version}
                </p>
              </header>
              {state.data.results.length === 0 ? (
                <EmptyState eyebrow="Results" title="No matches passed the filters." motif={false}>
                  <p>The index returned zero results for this query and filter set.</p>
                </EmptyState>
              ) : (
                <ol className={s.list}>
                  <AnimatePresence>
                    {state.data.results.map((r, i) => <ResultCard key={`${r.rank}-${r.patch_id}`} result={r} index={i} queryPatchId={state.data.mode === 'cross_modal' ? state.data.query.patch_id : undefined} query={{ patch_id: state.data.query.patch_id, modality: state.data.query.modality }} />)}
                  </AnimatePresence>
                </ol>
              )}
              <TracePanel trace={state.data.trace} />
            </div>
          )}

          {state.kind === 'upload_success' && (
            <div className={s.stack}>
              <UploadSummary info={state.data.upload} fileNames={state.fileNames} />
              <header className={s.summary}>
                <p className={clsx('t-mono', s.mode)}>
                  {MODALITY_SHORT[state.data.query.modality]} → {MODALITY_SHORT[state.data.target_modality]} ·{' '}
                  {state.data.mode === 'cross_modal' ? 'cross-modal' : 'same-modal'} · uploaded GeoTIFF
                </p>
                <p className={clsx('t-mono', s.count)}>
                  {state.data.results.length} result{state.data.results.length === 1 ? '' : 's'} · index {state.data.index.version}
                </p>
              </header>
              {state.data.results.length === 0 ? (
                <EmptyState eyebrow="Results" title="No matches passed the filters." motif={false}>
                  <p>The index returned zero results for this upload.</p>
                </EmptyState>
              ) : (
                <ol className={s.list}>
                  <AnimatePresence>
                    {state.data.results.map((r, i) => <ResultCard key={`${r.rank}-${r.patch_id}`} result={r} index={i} uploadQuery />)}
                  </AnimatePresence>
                </ol>
              )}
              <TracePanel trace={state.data.trace} />
            </div>
          )}

          {state.kind === 'nlq_success' && (
            <div className={s.stack}>
              <header className={s.summary}>
                <p className={clsx('t-mono', s.mode)}>
                  Text query · {state.data.plan.parser === 'llm' ? 'parsed by Claude' : 'parsed offline (keyword)'}
                </p>
                <p className={clsx('t-mono', s.count)}>
                  {state.data.results.length} result{state.data.results.length === 1 ? '' : 's'} · {state.data.n_candidates} candidates
                </p>
              </header>
              {state.data.plan.summary && <p className={s.planSummary}>{state.data.plan.summary}</p>}
              {state.data.results.length === 0 ? (
                <EmptyState eyebrow="Results" title="No patches matched this plan." motif={false}>
                  <p>No candidate passed the filters. Remove a season, region or excluded class and search again.</p>
                </EmptyState>
              ) : (
                <ol className={s.list}>
                  <AnimatePresence>
                    {state.data.results.map((r, i) => <ResultCard key={`${r.rank}-${r.patch_id}`} result={r} index={i} textQuery />)}
                  </AnimatePresence>
                </ol>
              )}
              <TracePanel trace={{ stages: state.data.trace.stages.map((st) => ({
                name: st.name, status: st.status ?? 'executed', ms: st.ms ?? null, note: st.note ?? null,
              })) }} />
            </div>
          )}
        </motion.div>
      </AnimatePresence>
    </section>
  );
}

