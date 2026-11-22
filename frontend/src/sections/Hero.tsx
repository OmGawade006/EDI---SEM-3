import clsx from 'clsx';
import { useRef } from 'react';
import Eyebrow from '@/components/ui/Eyebrow';
import SplitLines from '@/components/ui/SplitLines';
import { gsap, useGSAP } from '@/lib/gsap';
import { prefersReducedMotion } from '@/lib/reducedMotion';
import { useMetadata } from '@/lib/useMetadata';
import { KEY } from '@/three/keyframes';
import { sceneTrigger } from './sceneScroll';
import s from './Hero.module.css';

export default function Hero() {
  const root = useRef<HTMLElement | null>(null);
  const content = useRef<HTMLDivElement | null>(null);
  const meta = useMetadata();

  useGSAP(() => {
    const el = root.current;
    if (!el) return;
    sceneTrigger({ trigger: el, start: 'top top', end: 'bottom 50%', section: 'hero', from: KEY.heroA, to: KEY.heroB });
    if (prefersReducedMotion() || !content.current) return;
    gsap.to(content.current, {
      yPercent: -14, autoAlpha: 0, ease: 'none',
      scrollTrigger: { trigger: el, start: 'top top', end: 'bottom 40%', scrub: true },
    });
  }, { scope: root });

  const status = meta.data
    ? { cls: s.on, text: `Archive API online · ${meta.data.dataset.n_patches.toLocaleString('en-US')} patches` }
    : meta.offline
      ? { cls: s.off, text: 'Archive API offline' }
      : meta.error
        ? { cls: s.off, text: 'Archive API error' }
        : { cls: '', text: 'Checking archive API' };

  return (
    <section ref={root} id="hero" className={s.hero} aria-label="Introduction">
      <div ref={content} className={clsx('grid', s.inner)}>
        <Eyebrow className={s.eyebrow}>Cross-modal satellite retrieval</Eyebrow>
        <SplitLines
          as="h1"
          className={clsx('t-display', s.title)}
          text={'One Earth.\nTwo senses.'}
          trigger="intro"
          stagger={0.12}
          duration={1.3}
        />
        <p className={s.sub}>
          Find the same landscape across radar and optical imagery &mdash; and show the evidence for every match.
        </p>
      </div>
      <div className={clsx('t-mono', s.meta)}>
        <span className={status.cls}><i className={s.dot} />{status.text}</span>
        <span>BEN-GE-8K &middot; Sentinel-1 / Sentinel-2</span>
        <span className={s.scroll}>Scroll</span>
      </div>
    </section>
  );
}
