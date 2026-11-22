import clsx from 'clsx';
import { AnimatePresence, motion } from 'framer-motion';
import { useId } from 'react';
import { useReducedMotion } from '@/lib/reducedMotion';
import type { ModalityId, NlqPlan, Season } from '@/lib/types';
import { BEN19_LABELS, MODALITY_NAME, SEASONS } from './searchModel';
import s from './PlanChips.module.css';

interface Props {
  plan: NlqPlan;
  onChange: (plan: NlqPlan) => void;
  disabled?: boolean;
}

interface GroupProps {
  label: string;
  items: { key: string; text: string }[];
  onRemove: (key: string) => void;
  options: { value: string; label: string }[];
  onAdd: (value: string) => void;
  emptyText: string;
  tone?: 'include' | 'exclude' | 'neutral';
  disabled?: boolean;
}

/** One chip row: removable chips (animated) plus an "add" dropdown listing what is still available. */
function ChipGroup({ label, items, onRemove, options, onAdd, emptyText, tone = 'neutral', disabled }: GroupProps) {
  const reduced = useReducedMotion();
  const id = useId();
  return (
    <div className={s.group} role="group" aria-labelledby={`${id}-l`}>
      <span id={`${id}-l`} className={clsx('t-mono', s.label)}>{label}</span>
      <ul className={s.chips}>
        <AnimatePresence initial={false}>
          {items.map((it) => (
            <motion.li
              key={it.key}
              layout={reduced ? false : 'position'}
              className={clsx(s.chip, s[tone])}
              initial={reduced ? false : { opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={reduced ? { opacity: 0 } : { opacity: 0, scale: 0.9 }}
              transition={{ duration: reduced ? 0 : 0.18, ease: [0.22, 1, 0.36, 1] }}
            >
              <span className={s.chipText}>{it.text}</span>
              <button
                type="button" className={s.x} disabled={disabled}
                aria-label={`Remove ${label.toLowerCase()}: ${it.text}`}
                onClick={() => onRemove(it.key)}
              >
                <span aria-hidden="true">×</span>
              </button>
            </motion.li>
          ))}
        </AnimatePresence>
        {items.length === 0 && <li className={clsx('t-mono', s.empty)}>{emptyText}</li>}
      </ul>
      {options.length > 0 && (
        <select
          className={clsx('t-mono', s.add)} value="" disabled={disabled}
          aria-label={`Add ${label.toLowerCase()}`}
          onChange={(e) => { if (e.target.value) onAdd(e.target.value); }}
        >
          <option value="">+ Add…</option>
          {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>
      )}
    </div>
  );
}

/** Editable view of a parsed NLQ plan. Every change returns a new plan; nothing is sent until "Search". */
export default function PlanChips({ plan, onChange, disabled }: Props) {
  const modalityId = useId();
  const taken = new Set([...plan.include_classes, ...plan.exclude_classes]);
  const classOptions = BEN19_LABELS.filter((c) => !taken.has(c)).map((c) => ({ value: c, label: c }));
  const seasonOptions = SEASONS.filter((x) => !plan.season.includes(x)).map((x) => ({ value: x, label: x }));
  const cap = (x: string) => x.charAt(0).toUpperCase() + x.slice(1);

  return (
    <div className={s.root}>
      <div className={s.group}>
        <label htmlFor={modalityId} className={clsx('t-mono', s.label)}>Modality</label>
        <select
          id={modalityId} className={clsx('t-mono', s.select)} disabled={disabled}
          value={plan.target_modality ?? ''}
          onChange={(e) => onChange({ ...plan, target_modality: (e.target.value || null) as ModalityId | null })}
        >
          <option value="">Not specified (optical)</option>
          {(Object.keys(MODALITY_NAME) as ModalityId[]).map((m) => <option key={m} value={m}>{MODALITY_NAME[m]}</option>)}
        </select>
      </div>

      <ChipGroup
        label="Seasons" tone="neutral" disabled={disabled}
        items={plan.season.map((x) => ({ key: x, text: cap(x) }))}
        options={seasonOptions.map((o) => ({ ...o, label: cap(o.label) }))}
        emptyText="Any season"
        onRemove={(k) => onChange({ ...plan, season: plan.season.filter((x) => x !== k) })}
        onAdd={(v) => onChange({ ...plan, season: [...plan.season, v as Season] })}
      />

      <ChipGroup
        label="Region" tone="neutral" disabled={disabled}
        items={plan.region ? [{ key: plan.region.name, text: plan.region.name }] : []}
        options={[]}
        emptyText="Anywhere in the dataset"
        onRemove={() => onChange({ ...plan, region: null })}
        onAdd={() => undefined}
      />

      <ChipGroup
        label="Include classes" tone="include" disabled={disabled}
        items={plan.include_classes.map((c) => ({ key: c, text: c }))}
        options={classOptions}
        emptyText="No class required"
        onRemove={(k) => onChange({ ...plan, include_classes: plan.include_classes.filter((c) => c !== k) })}
        onAdd={(v) => onChange({ ...plan, include_classes: [...plan.include_classes, v] })}
      />

      <ChipGroup
        label="Exclude classes" tone="exclude" disabled={disabled}
        items={plan.exclude_classes.map((c) => ({ key: c, text: c }))}
        options={classOptions}
        emptyText="Nothing excluded"
        onRemove={(k) => onChange({ ...plan, exclude_classes: plan.exclude_classes.filter((c) => c !== k) })}
        onAdd={(v) => onChange({ ...plan, exclude_classes: [...plan.exclude_classes, v] })}
      />
    </div>
  );
}
