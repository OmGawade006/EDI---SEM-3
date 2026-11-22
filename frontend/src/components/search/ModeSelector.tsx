import clsx from 'clsx';
import type { RetrievalMode } from '@/lib/types';
import {
  FALLBACK_MODES, MODALITY_COLOR, MODALITY_SHORT, modeKey, type ModeValue,
} from './searchModel';
import s from './ModeSelector.module.css';

interface Props {
  /** From /metadata.retrieval_modes; null while loading or offline (support then unknown). */
  modes: RetrievalMode[] | null;
  value: ModeValue;
  onChange: (m: ModeValue) => void;
}

/** Four query x target modes. Unsupported modes are disabled and show the API's reason. */
export default function ModeSelector({ modes, value, onChange }: Props) {
  const list = modes ?? FALLBACK_MODES;
  const current = modeKey(value);
  return (
    <fieldset className={s.set}>
      <legend className={clsx('t-mono', s.legend)}>Retrieval mode</legend>
      <div className={s.grid}>
        {list.map((m) => {
          const key = modeKey({ query: m.query, target: m.target });
          const checked = key === current;
          return (
            <label key={key} className={clsx(s.opt, checked && s.checked, !m.supported && s.disabled)}>
              <input
                className="sr-only" type="radio" name="mode" value={key} checked={checked}
                disabled={!m.supported} onChange={() => onChange({ query: m.query, target: m.target })}
              />
              <span className={clsx('t-mono', s.pair)}>
                <span style={{ color: MODALITY_COLOR[m.query] }}>{MODALITY_SHORT[m.query]}</span>
                <span className={s.arrow} aria-hidden="true">→</span>
                <span style={{ color: MODALITY_COLOR[m.target] }}>{MODALITY_SHORT[m.target]}</span>
              </span>
              <span className={clsx('t-mono', s.kind)}>{m.kind === 'cross_modal' ? 'Cross-modal' : 'Same-modal'}</span>
              {!m.supported && m.reason && <span className={s.reason}>{m.reason}</span>}
            </label>
          );
        })}
      </div>
      {modes === null && (
        <p className={clsx('t-mono', s.hint)}>Mode support unknown until /metadata loads.</p>
      )}
    </fieldset>
  );
}
