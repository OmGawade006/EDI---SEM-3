import clsx from 'clsx';
import s from './ArrowBox.module.css';

/** Square box with an up-right arrow (used by Button and CtaFloating). */
export default function ArrowBox({ className }: { className?: string }) {
  return (
    <span className={clsx(s.box, className)} aria-hidden="true">
      <svg viewBox="0 0 12 12" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="1.25">
        <path d="M2.5 9.5 9.5 2.5M4 2.5h5.5V8" />
      </svg>
    </span>
  );
}