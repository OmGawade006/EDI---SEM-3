import clsx from 'clsx';
import type { ReactNode } from 'react';
import Eyebrow from '@/components/ui/Eyebrow';
import s from './EmptyState.module.css';

interface Props {
  eyebrow?: string;
  title: string;
  children?: ReactNode;
  /** Decorative concentric squares (the "empty index" motif). */
  motif?: boolean;
  className?: string;
}

/** Designed empty state: eyebrow, h2 title, supporting copy. */
export default function EmptyState({ eyebrow, title, children, motif = true, className }: Props) {
  return (
    <div className={clsx(s.wrap, className)}>
      {motif && (
        <div className={s.motif} aria-hidden="true">
          <i /><i /><i />
        </div>
      )}
      <div className={s.copy}>
        {eyebrow && <Eyebrow as="p" className={s.eyebrow}>{eyebrow}</Eyebrow>}
        <h3 className={clsx('t-h2', s.title)}>{title}</h3>
        {children && <div className={s.body}>{children}</div>}
      </div>
    </div>
  );
}
