import clsx from 'clsx';
import { API_BASE } from '@/lib/api';
import s from './OfflineBanner.module.css';

interface Props {
  onRetry?: () => void;
  className?: string;
  /** Short context, e.g. "Patch browser". */
  scope?: string;
}

/** Shown whenever an API call fails with code NETWORK. Always states the expected base URL. */
export default function OfflineBanner({ onRetry, className, scope }: Props) {
  return (
    <div className={clsx(s.banner, className)} role="alert">
      <div className={s.text}>
        <p className={clsx(s.title, 't-mono')}>Backend offline{scope ? ` · ${scope}` : ''}</p>
        <p className={s.body}>
          Cannot reach the API. Expected at <code className={s.url}>{API_BASE}</code>. Start the backend
          (or set <code className={s.url}>VITE_API_BASE</code>) and retry.
        </p>
      </div>
      {onRetry && (
        <button type="button" className={clsx(s.retry, 't-mono')} onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}
