import clsx from 'clsx';
import { useState } from 'react';
import s from './PreviewImage.module.css';

interface Props {
  src: string;
  alt: string;
  className?: string;
  /** Mono tag shown when the image cannot be loaded. */
  failText?: string;
}

/** Image with a skeleton while loading and an honest fallback when the backend refuses or is offline. */
export default function PreviewImage({ src, alt, className, failText = 'No preview' }: Props) {
  // Keyed by src so state resets whenever the source changes.
  return <Inner key={src} src={src} alt={alt} className={className} failText={failText} />;
}

function Inner({ src, alt, className, failText }: Props & { failText: string }) {
  const [status, setStatus] = useState<'loading' | 'ready' | 'failed'>('loading');
  return (
    <div className={clsx(s.frame, status === 'loading' && s.loading, className)}>
      {status !== 'failed' && (
        <img
          className={clsx(s.img, status === 'ready' && s.ready)}
          src={src}
          alt={alt}
          loading="lazy"
          decoding="async"
          draggable={false}
          onLoad={() => setStatus('ready')}
          onError={() => setStatus('failed')}
        />
      )}
      {status === 'failed' && (
        <span className={clsx(s.fail, 't-mono')} role="img" aria-label={`${alt} unavailable`}>
          {failText}
        </span>
      )}
    </div>
  );
}
