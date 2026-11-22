import clsx from 'clsx';
import { motion } from 'framer-motion';
import { useReducedMotion } from '@/lib/reducedMotion';
import type { Trace, TraceStage } from '@/lib/types';
import s from './TracePanel.module.css';

const GLYPH: Record<TraceStage['status'], string> = { executed: '✓', skipped: '–', failed: '×' };
const WORD: Record<TraceStage['status'], string> = { executed: 'executed', skipped: 'skipped', failed: 'failed' };

interface Props {
  trace: Trace;
  title?: string;
}

/** Pipeline trace as returned by the API (error.detail.trace or a success response). */
export default function TracePanel({ trace, title = 'Pipeline trace' }: Props) {
  const reduced = useReducedMotion();
  return (
    <section className={s.panel} aria-label={title}>
      <h4 className={clsx('t-mono', s.heading)}>{title}</h4>
      <ol className={s.list}>
        {trace.stages.map((st, i) => (
          <motion.li
            key={`${st.name}-${i}`}
            className={clsx(s.row, s[st.status])}
            initial={reduced ? false : { opacity: 0, x: -8 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.35, delay: reduced ? 0 : i * 0.05, ease: [0.22, 1, 0.36, 1] }}
          >
            <span className={s.glyph} aria-hidden="true">{GLYPH[st.status]}</span>
            <span className={clsx('t-mono', s.name)}>{st.name}</span>
            <span className="sr-only">{WORD[st.status]}</span>
            <span className={clsx('t-mono', s.ms)}>{st.ms != null ? `${st.ms.toFixed(1)} ms` : '—'}</span>
            {st.note && <span className={s.note}>{st.note}</span>}
          </motion.li>
        ))}
      </ol>
    </section>
  );
}
