import type { ElementType, ReactNode, Ref } from 'react';
import { useRef } from 'react';
import { gsap, useGSAP } from '@/lib/gsap';
import { prefersReducedMotion } from '@/lib/reducedMotion';

interface Props {
  children: ReactNode;
  as?: ElementType;
  className?: string;
  delay?: number;
  y?: number;
}

/** Fade + rise once when scrolled into view. Reduced motion renders it in place. */
export default function Reveal({ children, as: Tag = 'div', className, delay = 0, y = 22 }: Props) {
  const ref = useRef<HTMLElement | null>(null);

  useGSAP(() => {
    const el = ref.current;
    if (!el || prefersReducedMotion()) return;
    gsap.fromTo(
      el,
      { autoAlpha: 0, y },
      {
        autoAlpha: 1, y: 0, duration: 0.9, delay, ease: 'power3.out',
        scrollTrigger: { trigger: el, start: 'top 92%', once: true },
      },
    );
  }, { scope: ref, dependencies: [delay, y] });

  return <Tag ref={ref as Ref<never>} className={className}>{children}</Tag>;
}
