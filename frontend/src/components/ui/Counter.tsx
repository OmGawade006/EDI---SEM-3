import { useRef } from 'react';
import { gsap, useGSAP } from '@/lib/gsap';
import { prefersReducedMotion } from '@/lib/reducedMotion';

interface Props {
  to: number;
  from?: number;
  decimals?: number;
  duration?: number;
  prefix?: string;
  suffix?: string;
  /** Locale for thousands separators; pass null for none. Default 'en-US'. */
  locale?: string | null;
  /** Zero-pad to this many integer digits (e.g. 3 -> 007). */
  pad?: number;
  start?: string;
  className?: string;
}

/** Number that counts up once when scrolled into view. Final value is the aria-label. */
export default function Counter({
  to, from = 0, decimals = 0, duration = 2, prefix = '', suffix = '',
  locale = 'en-US', pad = 0, start = 'top 88%', className,
}: Props) {
  const ref = useRef<HTMLSpanElement | null>(null);

  const fmt = (n: number) => {
    let out = locale
      ? n.toLocaleString(locale, { minimumFractionDigits: decimals, maximumFractionDigits: decimals })
      : n.toFixed(decimals);
    if (pad) out = out.padStart(pad, '0');
    return `${prefix}${out}${suffix}`;
  };

  useGSAP(() => {
    const el = ref.current;
    if (!el) return;
    if (prefersReducedMotion()) { el.textContent = fmt(to); return; }
    const state = { v: from };
    el.textContent = fmt(from);
    gsap.to(state, {
      v: to, duration, ease: 'power3.out',
      scrollTrigger: { trigger: el, start, once: true },
      onUpdate: () => { el.textContent = fmt(state.v); },
      onComplete: () => { el.textContent = fmt(to); },
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, { scope: ref, dependencies: [to, from, decimals, duration, prefix, suffix, locale, pad, start] });

  return (
    <span
      ref={ref}
      className={className}
      aria-label={fmt(to)}
      style={{ fontVariantNumeric: 'tabular-nums' }}
    >
      {fmt(from)}
    </span>
  );
}