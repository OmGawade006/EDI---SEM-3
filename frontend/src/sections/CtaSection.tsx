import clsx from 'clsx';
import { useRef } from 'react';
import Button from '@/components/ui/Button';
import Eyebrow from '@/components/ui/Eyebrow';
import SplitLines from '@/components/ui/SplitLines';
import { useGSAP } from '@/lib/gsap';
import { KEY } from '@/three/keyframes';
import Reveal from './Reveal';
import { sceneTrigger } from './sceneScroll';
import s from './CtaSection.module.css';

export default function CtaSection() {
  const root = useRef<HTMLElement | null>(null);

  useGSAP(() => {
    if (!root.current) return;
    // The globe pulls back as the section scrolls in.
    sceneTrigger({ trigger: root.current, start: 'top 50%', end: 'bottom bottom', section: 'cta', from: KEY.ctaA, to: KEY.ctaB, holdAfter: true });
  }, { scope: root });

  return (
    <section ref={root} id="cta" className={s.cta} aria-label="Open the console">
      <div className={clsx('grid', s.inner)}>
        <Eyebrow className={s.eyebrow}>Retrieval console</Eyebrow>
        <SplitLines as="h2" className={clsx('t-display', s.title)} text={'Query the\narchive.'} stagger={0.12} />
        <Reveal className={s.row}>
          <Button to="/search" variant="solid" arrow>Open the console</Button>
          <span className={clsx('t-mono', s.hint)}>Pick a patch &middot; choose a mode &middot; inspect the trace</span>
        </Reveal>
      </div>
    </section>
  );
}
