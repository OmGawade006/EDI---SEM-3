import clsx from 'clsx';
import { motion } from 'framer-motion';
import { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { ApiError, explain, getEvaluation, previewUrl } from '@/lib/api';
import { useReducedMotion } from '@/lib/reducedMotion';
import { useLenis } from '@/lib/scroll';
import type {
  ExplainMethod, ExplainResponse, ExplainSide, ExplanationMethodEval, ExplanationsEval, ModalityId,
} from '@/lib/types';
import PreviewImage from './PreviewImage';
import { DEFAULT_VARIANT, MODALITY_COLOR, MODALITY_NAME } from './searchModel';
import s from './ExplainPanel.module.css';

interface Props {
  query: { patch_id: string; modality: ModalityId };
  candidate: { patch_id: string; modality: ModalityId; rank: number };
  onClose: () => void;
}

type View = 'overlay' | 'heatmap' | 'original';
type Run =
  | { kind: 'loading'; since: number }
  | { kind: 'ready'; data: ExplainResponse }
  | { kind: 'error'; error: ApiError };

const FOCUSABLE = 'a[href],button:not([disabled]),input:not([disabled]),select:not([disabled]),[tabindex]:not([tabindex="-1"])';

const METHODS: { id: ExplainMethod; label: string; tag: string; hint: string }[] = [
  { id: 'gradxinput', label: 'Grad x Input', tag: 'Fastest · best on insertion', hint: 'Default and fastest (~10 s on this CPU). One backward pass, gradient times input.' },
  { id: 'integrated_gradients', label: 'Integrated gradients', tag: 'Best on deletion (tested)', hint: 'More robust, slower (~1 min). Accumulates gradients along a path from a mean-image baseline.' },
  { id: 'occlusion', label: 'Occlusion', tag: 'Coarse · region-level', hint: 'Slow (~1 min). Blanks 20 x 20 px tiles and measures the score drop. Coarse, 6 x 6 grid.' },
];

const VIEWS: { id: View; label: string }[] = [
  { id: 'overlay', label: 'Overlay' },
  { id: 'heatmap', label: 'Heatmap' },
  { id: 'original', label: 'Original' },
];

/** Faithfulness evidence comes from GET /evaluation; fetched once per page load, absent block = omitted. */
let explanationsCache: Promise<ExplanationsEval | null> | null = null;
function loadExplanationsEval(): Promise<ExplanationsEval | null> {
  explanationsCache ??= getEvaluation()
    .then((e) => (e.explanations && Array.isArray(e.explanations.methods) ? e.explanations : null))
    .catch(() => { explanationsCache = null; return null; });
  return explanationsCache;
}

function errorCopy(e: ApiError): { title: string; body: string } {
  if (e.code === 'EXPLAINER_UNAVAILABLE') {
    return { title: 'Visual explanations are not available on this server', body: e.message };
  }
  if (e.code === 'NETWORK') return { title: 'Backend unreachable', body: e.message };
  if (e.status === 404) return { title: 'Patch not found', body: e.message };
  return { title: 'Explanation failed', body: e.message };
}

/** `paired_vs_random` is served by GET /evaluation (method minus random baseline) but is not in the shared type. */
interface PairedDelta { value: number | null; ci_low: number | null; ci_high: number | null }
function igVsRandom(block: ExplanationsEval | null): { del: PairedDelta; ins: PairedDelta } | null {
  const ig = block?.methods.find((m) => m.method === 'integrated_gradients') as
    | (ExplanationMethodEval & { paired_vs_random?: { deletion_auc?: PairedDelta; insertion_auc?: PairedDelta } }) | undefined;
  const d = ig?.paired_vs_random?.deletion_auc;
  const i = ig?.paired_vs_random?.insertion_auc;
  return d && i && d.value != null && i.value != null ? { del: d, ins: i } : null;
}
const signed = (v: number | null | undefined) => (v == null || !Number.isFinite(v) ? 'n/a' : `${v >= 0 ? '+' : '-'}${Math.abs(v).toFixed(3)}`);
const ci = (d: PairedDelta) => `[${signed(d.ci_low)}, ${signed(d.ci_high)}]`;

const fmt = (v: number | null | undefined) => (v == null || !Number.isFinite(v) ? 'n/a' : v.toFixed(3));

/** Modal showing where the query and a candidate drove the match score. Saliency maps are not proof of causality. */
export default function ExplainPanel({ query, candidate, onClose }: Props) {
  const reduced = useReducedMotion();
  const lenis = useLenis();
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const [method, setMethod] = useState<ExplainMethod>('gradxinput');
  const [view, setView] = useState<View>('overlay');
  const [runs, setRuns] = useState<Partial<Record<ExplainMethod, Run>>>({});
  const [reloadKey, setReloadKey] = useState(0);
  const [now, setNow] = useState(() => Date.now());
  const [evalBlock, setEvalBlock] = useState<ExplanationsEval | null>(null);

  const run = runs[method];
  const runsRef = useRef(runs);
  runsRef.current = runs;

  useEffect(() => {
    if (runsRef.current[method] !== undefined) return;
    const ctrl = new AbortController();
    setRuns((r) => ({ ...r, [method]: { kind: 'loading', since: Date.now() } }));
    explain(
      { query: { patch_id: query.patch_id, modality: query.modality }, candidate: { patch_id: candidate.patch_id, modality: candidate.modality }, method },
      ctrl.signal,
    )
      .then((data) => setRuns((r) => ({ ...r, [method]: { kind: 'ready', data } })))
      .catch((e: unknown) => {
        if (e instanceof DOMException && e.name === 'AbortError') return;
        setRuns((r) => ({ ...r, [method]: { kind: 'error', error: e instanceof ApiError ? e : new ApiError('UNKNOWN', 0, String(e)) } }));
      });
    return () => {
      ctrl.abort();
      // an aborted in-flight request must be retried when the method is selected again
      setRuns((r) => (r[method]?.kind === 'loading' ? { ...r, [method]: undefined } : r));
    };
  }, [method, reloadKey, query.patch_id, query.modality, candidate.patch_id, candidate.modality]);

  useEffect(() => { void loadExplanationsEval().then(setEvalBlock); }, []);

  // Elapsed-time ticker while computing.
  const loading = run?.kind === 'loading';
  useEffect(() => {
    if (!loading) return;
    const id = window.setInterval(() => setNow(Date.now()), 500);
    return () => window.clearInterval(id);
  }, [loading]);

  const retry = useCallback(() => {
    setRuns((r) => ({ ...r, [method]: undefined }));
    setReloadKey((k) => k + 1);
  }, [method]);

  // Esc closes, Tab is trapped, page scroll paused; focus restored to the opener on close.
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') { e.preventDefault(); onClose(); return; }
      if (e.key !== 'Tab' || !panelRef.current) return;
      const items = Array.from(panelRef.current.querySelectorAll<HTMLElement>(FOCUSABLE));
      if (items.length === 0) return;
      const first = items[0];
      const last = items[items.length - 1];
      const active = document.activeElement;
      if (!panelRef.current.contains(active)) { e.preventDefault(); first.focus(); }
      else if (e.shiftKey && active === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && active === last) { e.preventDefault(); first.focus(); }
    };
    document.addEventListener('keydown', onKey);
    lenis?.stop();
    closeRef.current?.focus();
    return () => {
      document.removeEventListener('keydown', onKey);
      lenis?.start();
      opener?.focus?.();
    };
  }, [onClose, lenis]);

  const onMethodKey = (e: React.KeyboardEvent, i: number) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    const next = METHODS[(i + (e.key === 'ArrowRight' ? 1 : METHODS.length - 1)) % METHODS.length];
    setMethod(next.id);
    (e.currentTarget.parentElement?.querySelector(`[data-m="${next.id}"]`) as HTMLElement | null)?.focus();
  };

  const data = run?.kind === 'ready' ? run.data : null;
  const evalMethod: ExplanationMethodEval | undefined = evalBlock?.methods.find((m) => m.method === method);
  const t = reduced ? { duration: 0 } : { duration: 0.4, ease: [0.22, 1, 0.36, 1] as const };
  const elapsed = run?.kind === 'loading' ? Math.max(0, Math.round((now - run.since) / 1000)) : 0;

  return createPortal(
    <div className={s.root}>
      <motion.div
        className={s.scrim} onClick={onClose} aria-hidden="true"
        initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: reduced ? 0 : 0.25 }}
      />
      <motion.div
        ref={panelRef} className={s.panel} role="dialog" aria-modal="true" aria-labelledby="explain-title" data-lenis-prevent
        initial={{ opacity: 0, y: reduced ? 0 : 24 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: reduced ? 0 : 16 }} transition={t}
      >
        <header className={s.header}>
          <div className={s.titleWrap}>
            <p className={clsx('t-mono', s.kicker)}>Explain match · rank {candidate.rank}</p>
            <h2 id="explain-title" className={s.title}>Where did the match come from?</h2>
          </div>
          <button ref={closeRef} type="button" className={clsx('t-mono', s.close)} onClick={onClose} aria-label="Close explanation">
            Close <kbd>Esc</kbd>
          </button>
        </header>

        <div className={s.scroll}>
          <div className={s.controls}>
            <div role="radiogroup" aria-label="Explanation method" className={s.seg}>
              {METHODS.map((m, i) => (
                <button
                  key={m.id} type="button" role="radio" data-m={m.id} aria-checked={method === m.id}
                  tabIndex={method === m.id ? 0 : -1} title={m.hint}
                  className={clsx('t-mono', s.segBtn, method === m.id && s.segOn)}
                  onClick={() => setMethod(m.id)} onKeyDown={(e) => onMethodKey(e, i)}
                >
                  <span>{m.label}</span>
                  <span className={s.segTag}>{m.tag}</span>
                </button>
              ))}
            </div>
            <div role="radiogroup" aria-label="Image layer" className={s.seg}>
              {VIEWS.map((v) => (
                <button
                  key={v.id} type="button" role="radio" aria-checked={view === v.id}
                  className={clsx('t-mono', s.segBtn, view === v.id && s.segOn)}
                  onClick={() => setView(v.id)}
                >
                  {v.label}
                </button>
              ))}
            </div>
          </div>
          <p className={clsx('t-mono', s.hint)}>{METHODS.find((m) => m.id === method)?.hint}</p>

          <div className={s.figs} aria-busy={loading}>
            <Fig
              role="Query" id={query.patch_id} modality={query.modality} view={view}
              side={data?.query ?? null} loading={loading}
            />
            <Fig
              role="Candidate" id={candidate.patch_id} modality={candidate.modality} view={view}
              side={data?.candidate ?? null} loading={loading}
            />
          </div>

          {view !== 'original' && (
            <div className={s.legend} aria-hidden={false}>
              <span className="t-mono">low</span>
              <i className={s.ramp} aria-hidden="true" />
              <span className="t-mono">high influence</span>
            </div>
          )}

          <div aria-live="polite" className={s.status}>
            {run?.kind === 'loading' && (
              <div className={s.compute} role="status">
                <span className={s.spinner} aria-hidden="true" />
                <p className={clsx('t-mono')}>
                  Computing on CPU{method === 'gradxinput' ? ', about 10 seconds (the first request also loads the models, ~20 s)' : ', about a minute'}{elapsed > 0 ? ` · ${elapsed}s elapsed` : ''}.
                  {method === 'integrated_gradients' || method === 'occlusion' ? ' This method runs many forward passes.' : ''}
                </p>
              </div>
            )}

            {run?.kind === 'error' && (() => {
              const c = errorCopy(run.error);
              return (
                <div className={s.err} role="alert">
                  <p className={clsx('t-mono', s.errCode)}>{run.error.status || 'Error'} · {run.error.code}</p>
                  <p className={s.errTitle}>{c.title}</p>
                  {c.body && c.body !== c.title && <p className={s.muted}>{c.body}</p>}
                  {run.error.code !== 'EXPLAINER_UNAVAILABLE' && (
                    <button type="button" className={clsx('t-mono', s.retry)} onClick={retry}>Retry</button>
                  )}
                </div>
              );
            })()}

            {data && (
              <div className={s.result}>
                <p className={s.reading}>
                  Bright areas raised the match score the most. Match score (cosine){' '}
                  <strong className="t-mono">{fmt(data.score)}</strong>.
                </p>
                <div className={s.regions}>
                  <Regions label="Query top regions" side={data.query} />
                  <Regions label="Candidate top regions" side={data.candidate} />
                </div>
                {data.faithfulness && (
                  <p className={clsx('t-mono', s.pairFaith)}>
                    This pair: deletion AUC {fmt(data.faithfulness.deletion_auc)} · insertion AUC {fmt(data.faithfulness.insertion_auc)}
                  </p>
                )}
                <p className={clsx('t-mono', s.meta)}>
                  {data.runtime_ms >= 1000 ? `${(data.runtime_ms / 1000).toFixed(1)} s` : `${Math.round(data.runtime_ms)} ms`} on this server
                  {data.note ? ` · ${data.note}` : ''}
                </p>
              </div>
            )}
          </div>

          {evalMethod && evalBlock && (
            <section className={s.faith} aria-label="Faithfulness of this method">
              <h3 className={clsx('t-mono', s.faithTitle)}>
                Faithfulness · measured on {evalBlock.n_pairs} test pairs
              </h3>
              <dl className={s.faithGrid}>
                <Metric label="Deletion AUC" note="lower is better" m={evalMethod.deletion_auc} />
                <Metric label="Insertion AUC" note="higher is better" m={evalMethod.insertion_auc} />
              </dl>
              <p className={clsx('t-mono', s.meta)}>Run {evalBlock.run_id} · mean with 95% CI, a property of the method, not of this pair.</p>
            </section>
          )}

          {evalBlock && igVsRandom(evalBlock) && (() => {
            const g = igVsRandom(evalBlock)!;
            return (
              <p className={clsx('t-mono', s.evalNote)}>
                Integrated gradients vs random ({evalBlock.n_pairs} test pairs): deletion AUC {signed(g.del.value)} {ci(g.del)}, insertion AUC {signed(g.ins.value)} {ci(g.ins)}.
              </p>
            );
          })()}

          <p className={s.caveat}>
            Saliency maps show which pixels the model's score is sensitive to. They suggest, not prove, what the
            model used.
          </p>
        </div>
      </motion.div>
    </div>,
    document.body,
  );
}

function Fig({ role, id, modality, view, side, loading }: {
  role: string; id: string; modality: ModalityId; view: View; side: ExplainSide | null; loading: boolean;
}) {
  const color = MODALITY_COLOR[modality];
  const alt = `${role} ${MODALITY_NAME[modality]} patch ${id}`;
  return (
    <figure className={s.fig} style={{ '--c': color } as React.CSSProperties}>
      <div className={s.frame}>
        {view === 'original' || (!side && !loading) ? (
          <PreviewImage className={s.img} src={previewUrl(id, modality, DEFAULT_VARIANT[modality], 256)} alt={`${alt}, original preview`} />
        ) : side ? (
          <img
            className={s.map} src={view === 'heatmap' ? side.heatmap_png : side.overlay_png} alt={`${alt}, ${view === 'heatmap' ? 'influence heatmap' : 'heatmap over preview'}`}
            draggable={false}
          />
        ) : (
          <span className={s.skel} aria-hidden="true" />
        )}
      </div>
      <figcaption className={s.cap}>
        <span className={clsx('t-mono', s.capRole)}><i className={s.sw} aria-hidden="true" />{role} · {MODALITY_NAME[modality]}</span>
        <span className={clsx('t-mono', s.capId)}>{id}</span>
      </figcaption>
    </figure>
  );
}

function Regions({ label, side }: { label: string; side: ExplainSide }) {
  const top = side.top_regions.slice(0, 3);
  if (top.length === 0) return null;
  return (
    <div className={s.regionBlock}>
      <p className={clsx('t-mono', s.regionLabel)}>{label}</p>
      <ul className={s.regionList}>
        {top.map((r) => (
          <li key={`${r.row}-${r.col}`} className="t-mono">row {r.row}, col {r.col} · {(r.share * 100).toFixed(0)}%</li>
        ))}
      </ul>
    </div>
  );
}

function Metric({ label, note, m }: { label: string; note: string; m: { value: number | null; ci_low: number | null; ci_high: number | null } }) {
  return (
    <div className={s.metric}>
      <dt className="t-mono">{label} <span className={s.note}>({note})</span></dt>
      <dd className="t-mono">{fmt(m.value)} <span className={s.note}>[{fmt(m.ci_low)}, {fmt(m.ci_high)}]</span></dd>
    </div>
  );
}

