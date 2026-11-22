import clsx from 'clsx';
import { AnimatePresence, motion } from 'framer-motion';
import { useCallback, useState } from 'react';
import { previewUrl } from '@/lib/api';
import { useReducedMotion } from '@/lib/reducedMotion';
import type { ModalityId, SearchResult } from '@/lib/types';
import ExplainPanel from './ExplainPanel';
import PreviewImage from './PreviewImage';
import {
  DEFAULT_VARIANT, MODALITY_COLOR, MODALITY_NAME, clamp01, formatCoord,
} from './searchModel';
import s from './ResultCard.module.css';

interface Props {
  result: SearchResult;
  index: number;
  /** Set for cross-modal searches: a result with this patch_id is the query's exact co-located counterpart. */
  queryPatchId?: string;
  /** The search query (patch + modality); enables the 'Explain match' button. */
  query?: { patch_id: string; modality: ModalityId };
  /** Result of a text (label) query: no calibrated confidence exists, so say so instead of a meter. */
  textQuery?: boolean;
  /** Result of an uploaded GeoTIFF: no dataset patch id, so heatmap explanations are unavailable. */
  uploadQuery?: boolean;
}

/**
 * Built against the success schema of POST /retrieval/search. Rendered only for real results:
 * no result exists until an index is built, and nothing here ever fabricates data.
 */
export default function ResultCard({ result: r, index, queryPatchId, query, textQuery, uploadQuery }: Props) {
  const reduced = useReducedMotion();
  const [explainOpen, setExplainOpen] = useState(false);
  const closeExplain = useCallback(() => setExplainOpen(false), []);
  const color = MODALITY_COLOR[r.modality];
  const exact = queryPatchId !== undefined && r.patch_id === queryPatchId;
  const scores: { key: string; label: string; value: number | null }[] = [
    { key: 'similarity', label: 'Similarity', value: r.scores.similarity },
    { key: 'semantic', label: 'Semantic', value: r.scores.semantic },
    { key: 'fused', label: 'Fused', value: r.scores.fused },
  ];

  return (
    <motion.li
      layout={reduced ? false : 'position'}
      className={s.card}
      style={{ '--c': color } as React.CSSProperties}
      initial={reduced ? false : { opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -8 }}
      transition={{ duration: reduced ? 0 : 0.45, delay: reduced ? 0 : Math.min(index, 8) * 0.05, ease: [0.22, 1, 0.36, 1] }}
      aria-label={`Rank ${r.rank}: ${r.patch_id}`}
    >
      <div className={s.rank} aria-hidden="true">{String(r.rank).padStart(2, '0')}</div>
      <PreviewImage
        className={s.thumb}
        src={previewUrl(r.patch_id, r.modality, DEFAULT_VARIANT[r.modality], 256)}
        alt={`${MODALITY_NAME[r.modality]} preview of result ${r.rank}`}
      />
      <div className={s.main}>
        <header className={s.head}>
          <p className={clsx('t-mono', s.id)}>{r.patch_id}</p>
          {exact && <p className={clsx('t-mono', s.exact)}>Exact counterpart</p>}
          <p className={clsx('t-mono', s.sub)}>
            <i className={s.sw} aria-hidden="true" />{MODALITY_NAME[r.modality]} · {formatCoord(r.lat, r.lon)}
          </p>
        </header>

        <dl className={s.scores}>
          {scores.map(({ key, label, value }) => (
            <div key={key} className={s.score}>
              <dt className="t-mono">{label}</dt>
              <dd>
                {value === null ? (
                  <span className={clsx('t-mono', s.na)}>n/a</span>
                ) : (
                  <>
                    <span className={s.bar} role="meter" aria-label={`${label} score`} aria-valuemin={0} aria-valuemax={1} aria-valuenow={clamp01(value)}>
                      <motion.span
                        className={s.fill}
                        initial={reduced ? false : { scaleX: 0 }}
                        animate={{ scaleX: clamp01(value) }}
                        transition={{ duration: reduced ? 0 : 0.7, delay: reduced ? 0 : 0.15 + index * 0.04, ease: [0.22, 1, 0.36, 1] }}
                      />
                    </span>
                    <span className={clsx('t-mono', s.num)}>{value.toFixed(3)}</span>
                  </>
                )}
              </dd>
            </div>
          ))}
        </dl>

        {!r.confidence && textQuery && (
          <p className={clsx('t-mono', s.confNote)}>Text query — confidence not calibrated</p>
        )}
        {r.confidence && (
          <div className={s.conf}>
            <span className={clsx('t-mono', s.confLabel)}>
              Confidence · {r.confidence.calibrated ? 'calibrated' : 'uncalibrated'}
            </span>
            <span className={s.meter} role="meter" aria-label="Probability relevant" aria-valuemin={0} aria-valuemax={1} aria-valuenow={clamp01(r.confidence.p_relevant)}>
              {Array.from({ length: 10 }, (_, i) => (
                <i key={i} className={clamp01(r.confidence!.p_relevant) * 10 > i ? s.segOn : undefined} />
              ))}
            </span>
            <span className={clsx('t-mono', s.num)}>{(r.confidence.p_relevant * 100).toFixed(0)}%</span>
          </div>
        )}

        {(r.evidence.shared_labels.length > 0 || (r.evidence.predicted_query_labels?.length ?? 0) > 0) && (
          <div className={s.evidence}>
            {r.evidence.shared_labels.length > 0 && (
              <div className={s.chipRow}>
                <span className={clsx('t-mono', s.chipTitle)}>Shared labels</span>
                <ul className={s.chips}>{r.evidence.shared_labels.map((l) => <li key={l} className={clsx(s.chip, s.shared)}>{l}</li>)}</ul>
              </div>
            )}
            {r.evidence.predicted_query_labels && r.evidence.predicted_query_labels.length > 0 && (
              <div className={s.chipRow}>
                <span className={clsx('t-mono', s.chipTitle)}>Predicted query labels</span>
                <ul className={s.chips}>{r.evidence.predicted_query_labels.map((l) => <li key={l} className={s.chip}>{l}</li>)}</ul>
              </div>
            )}
          </div>
        )}

        {r.labels_19 && r.labels_19.length > 0 && (
          <p className={s.labels}>{r.labels_19.join(' · ')}</p>
        )}
        {r.explanation && <p className={s.explain}>{r.explanation}</p>}

        {uploadQuery && (
          <div>
            <button
              type="button" className={clsx('t-mono', s.explainBtn)} aria-disabled="true"
              title="Heatmaps are available for archive patches" style={{ opacity: 0.45, cursor: 'not-allowed' }}
              aria-label={`Explain match for rank ${r.rank} (unavailable: heatmaps are available for archive patches)`}
              onClick={(e) => e.preventDefault()}
            >
              Explain match
            </button>
          </div>
        )}
        {query && (
          <div>
            <button
              type="button" className={clsx('t-mono', s.explainBtn)} onClick={() => setExplainOpen(true)}
              aria-haspopup="dialog" aria-label={`Explain match for rank ${r.rank}`}
            >
              Explain match
            </button>
          </div>
        )}
      </div>
      <AnimatePresence>
        {explainOpen && query && (
          <ExplainPanel
            query={query}
            candidate={{ patch_id: r.patch_id, modality: r.modality, rank: r.rank }}
            onClose={closeExplain}
          />
        )}
      </AnimatePresence>
    </motion.li>
  );
}
