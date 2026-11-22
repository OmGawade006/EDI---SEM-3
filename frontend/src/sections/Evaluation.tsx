import clsx from 'clsx';
import { useEffect, useRef, useState } from 'react';
import Eyebrow from '@/components/ui/Eyebrow';
import SplitLines from '@/components/ui/SplitLines';
import { getEvaluation } from '@/lib/api';
import { useGSAP } from '@/lib/gsap';
import type { EvaluationResponse, MetricValue } from '@/lib/types';
import { KEY } from '@/three/keyframes';
import Reveal from './Reveal';
import { sceneTrigger } from './sceneScroll';
import s from './Evaluation.module.css';

type Mode = { q: 's1' | 's2'; t: 's1' | 's2' };

const MODES: Mode[] = [
  { q: 's1', t: 's1' }, { q: 's2', t: 's2' }, { q: 's1', t: 's2' }, { q: 's2', t: 's1' },
];
const KS = [5, 10, 20] as const;
type K = (typeof KS)[number];

interface Row {
  id: string;
  label: string;
  sub: string;
  metric: (k: K) => string;
  crossOnly?: boolean;
  fixedK?: boolean;
  /** Heading row rendered above this row. */
  heading?: string;
}

const ROWS: Row[] = [
  {
    id: 'p', label: 'P@K', sub: 'Precision at K', metric: (k) => `precision@${k}`,
    heading: 'Any shared label',
  },
  { id: 'r', label: 'R@K', sub: 'Recall at K', metric: (k) => `recall@${k}` },
  { id: 'f1', label: 'F1@K', sub: 'F1 at K', metric: (k) => `f1@${k}` },
  { id: 'map', label: 'mAP@K', sub: 'Mean average precision', metric: (k) => `map@${k}` },
  { id: 'base', label: 'Base rate', sub: 'Chance level: relevant share of the gallery', metric: () => 'base_rate', fixedK: true },
  { id: 'ndcg', label: 'NDCG@10', sub: 'Normalised discounted cumulative gain', metric: () => 'ndcg@10', fixedK: true },
  {
    id: 'sp', label: 'Strict P@K', sub: 'Precision at K', metric: (k) => `strict_precision@${k}`,
    heading: 'Strict relevance (label Jaccard ≥ 0.5)',
  },
  { id: 'sr', label: 'Strict R@K', sub: 'Recall at K', metric: (k) => `strict_recall@${k}` },
  { id: 'sf1', label: 'Strict F1@K', sub: 'F1 at K', metric: (k) => `strict_f1@${k}` },
  { id: 'smap', label: 'Strict mAP@K', sub: 'Mean average precision', metric: (k) => `strict_map@${k}` },
  {
    id: 'sbase', label: 'Strict base rate', sub: 'Chance level: relevant share of the gallery',
    metric: () => 'strict_base_rate', fixedK: true,
  },
  {
    id: 'pr', label: 'Pair R@K', sub: 'Exact S1/S2 pair in the top K (K = 1, 5, 10)',
    metric: (k) => `pair_recall@${k === 20 ? 10 : k}`, crossOnly: true,
    heading: 'Exact pair',
  },
  { id: 'mrr', label: 'Pair MRR', sub: 'Mean reciprocal rank of the exact pair', metric: () => 'pair_mrr', crossOnly: true, fixedK: true },
];

const fmt = (v: number | null | undefined, d = 3): string | null =>
  v === null || v === undefined || !Number.isFinite(v) ? null : v.toFixed(d);

function formatMetric(m: MetricValue | undefined): { main: string; ci: string | null } | null {
  const v = fmt(m?.value);
  if (v === null) return null;
  const lo = fmt(m?.ci_low);
  const hi = fmt(m?.ci_high);
  return { main: v, ci: lo !== null && hi !== null ? `95% CI ${lo} to ${hi}` : null };
}

function useEvaluation() {
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [offline, setOffline] = useState(false);
  useEffect(() => {
    const ctl = new AbortController();
    getEvaluation(ctl.signal)
      .then((d) => { setData(d); setOffline(false); })
      .catch((e: unknown) => {
        if (e instanceof DOMException && e.name === 'AbortError') return;
        setData(null);
        setOffline(true);
      });
    return () => ctl.abort();
  }, []);
  return { data: data?.available ? data : null, offline };
}

export default function Evaluation() {
  const root = useRef<HTMLElement | null>(null);
  const { data, offline } = useEvaluation();
  const [k, setK] = useState<K>(10);

  useGSAP(() => {
    if (!root.current) return;
    sceneTrigger({ trigger: root.current, start: 'top 50%', end: 'bottom 50%', section: 'evaluation', from: KEY.evalA, to: KEY.evalB });
  }, { scope: root });

  const cell = (row: Row, mode: Mode) => {
    if (row.crossOnly && mode.q === mode.t) return { skip: true as const };
    const found = data?.modes.find((m) => m.query === mode.q && m.target === mode.t);
    return { skip: false as const, val: formatMetric(found?.metrics[row.metric(k)]) };
  };

  const lat = data?.latency?.cached_feature_to_results ?? null;
  const eceText = fmt(data?.confidence?.ece);
  const latText = fmt(lat?.p50_ms, 1);
  const pairs = (m: Mode) => (
    <>
      <span className={m.q === 's1' ? s.s1 : s.s2}>{m.q.toUpperCase()}</span> &rarr;{' '}
      <span className={m.t === 's1' ? s.s1 : s.s2}>{m.t.toUpperCase()}</span>
    </>
  );

  return (
    <section ref={root} id="evaluation" className={s.evaluation} aria-label="Evaluation">
      <div className={clsx('grid', s.head)}>
        <Eyebrow className={s.eyebrow}>Evaluation</Eyebrow>
        <SplitLines
          as="h2"
          className={clsx('t-display', s.title)}
          text={'Claimed only\nonce measured.'}
          stagger={0.12}
        />
        <p className={clsx('t-body', s.lede)}>
          {data
            ? 'Retrieval quality on the held-out test split of a location-grouped partition. Each value carries a 95% bootstrap interval over queries.'
            : 'Retrieval quality will be reported for same-modal and cross-modal search on a location-grouped split. Until a run exists, the cells stay empty.'}
        </p>
      </div>

      <div className={s.wrap}>
        {data ? (
          <dl className={clsx('t-mono', s.run)} aria-label="Evaluation run">
            <div><dt>Run</dt><dd>{data.run_id ?? 'n/a'}</dd></div>
            <div><dt>Encoder</dt><dd>{data.encoder ?? 'n/a'}</dd></div>
            <div><dt>Hardware</dt><dd>{data.hardware ?? 'n/a'}</dd></div>
            {data.split ? <div><dt>Split</dt><dd>{data.split}</dd></div> : null}
          </dl>
        ) : offline ? (
          <p className={clsx('t-mono', s.status)}>Backend offline, no evaluation to show.</p>
        ) : null}

        <div className={s.kbar} role="group" aria-label="Cutoff K">
          <span className="t-mono">K</span>
          {KS.map((v) => (
            <button key={v} type="button" className={clsx(s.kbtn, v === k && s.kon)} aria-pressed={v === k} onClick={() => setK(v)}>
              {v}
            </button>
          ))}
        </div>

        <div className={s.scroller}>
          <table className={s.table}>
            <caption className="sr-only">
              {data ? 'Retrieval metrics by search mode with 95% confidence intervals.' : 'Retrieval metrics by search mode. No values have been measured yet.'}
            </caption>
            <thead>
              <tr className="t-mono">
                <th scope="col">Metric</th>
                {MODES.map((m, i) => (
                  <th key={`${m.q}${m.t}`} scope="col">
                    <span className={s.group}>{i < 2 ? 'Same-modal' : 'Cross-modal'}</span>
                    <span className={s.pairs}>{pairs(m)}</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ROWS.flatMap((r, i) => [
                ...(r.heading
                  ? [(
                    <tr key={`${r.id}-h`} className={s.sectionRow}>
                      <th scope="colgroup" colSpan={MODES.length + 1} className="t-mono">{r.heading}</th>
                    </tr>
                  )]
                  : []),
                <Reveal as="tr" key={r.id} delay={Math.min(i, 3) * 0.04} y={14}>
                  <th scope="row">
                    <span className={s.metric}>{r.fixedK ? r.label : r.label.replace('K', String(r.id === 'pr' && k === 20 ? 10 : k))}</span>
                    <span className={s.metricSub}>{r.sub}</span>
                  </th>
                  {MODES.map((m) => {
                    const c = cell(r, m);
                    return (
                      <td key={`${m.q}${m.t}`}>
                        {c.skip ? (
                          <span className={clsx('t-mono', s.na)}>Not applicable</span>
                        ) : c.val ? (
                          <>
                            <span className={clsx('t-mono', s.val)}>{c.val.main}</span>
                            {c.val.ci ? <span className={clsx('t-mono', s.ci)}>{c.val.ci}</span> : null}
                          </>
                        ) : (
                          <span className={clsx('t-mono', s.nm)}>Not yet measured</span>
                        )}
                      </td>
                    );
                  })}
                </Reveal>,
              ])}
            </tbody>
          </table>
        </div>

        <dl className={clsx('t-mono', s.run, s.extra)} aria-label="Calibration and latency">
          <div>
            <dt>ECE (15 bins)</dt>
            <dd className={eceText ? undefined : s.nm}>{eceText ?? 'Not yet measured'}</dd>
          </div>
          <div>
            <dt>Latency p50 (cached features to results)</dt>
            <dd className={latText ? undefined : s.nm}>{latText ? `${latText} ms` : 'Not yet measured'}</dd>
          </div>
        </dl>

        <div className={s.foot}>
          <p className={clsx('t-body', s.footText)}>
            The original BEN-GE-8K test split is not used: 214 of its 800 test patches have a training patch
            within 1.3 km, which would flatter every number. The split is grouped by location instead.
          </p>
        </div>
      </div>
    </section>
  );
}
