import clsx from 'clsx';
import type { ComponentStatusValue, SourceStatusValue } from '@/lib/types';
import s from './StatusBadge.module.css';

export type BadgeStatus = ComponentStatusValue | SourceStatusValue;

const LABEL: Record<BadgeStatus, string> = {
  available: 'Available',
  not_built: 'Not built',
  quarantined: 'Quarantined',
  excluded: 'Excluded',
  trusted: 'Trusted',
  unvalidated: 'Unvalidated',
};

const TONE: Record<BadgeStatus, string> = {
  available: s.available,
  trusted: s.available,
  not_built: s.notBuilt,
  unvalidated: s.notBuilt,
  quarantined: s.quarantined,
  excluded: s.excluded,
};

interface Props {
  status: BadgeStatus;
  /** Override the visible label (defaults to a humanised status). */
  label?: string;
  className?: string;
}

/** Status colours are used ONLY here (see SPEC design language). */
export default function StatusBadge({ status, label, className }: Props) {
  return (
    <span className={clsx(s.badge, TONE[status], className)} data-status={status}>
      <span className={s.dot} aria-hidden="true" />
      {label ?? LABEL[status]}
    </span>
  );
}