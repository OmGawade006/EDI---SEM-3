import { useEffect, useRef, useState } from 'react';
import { useLocation } from 'react-router-dom';
import { gsap } from '@/lib/gsap';
import { prefersReducedMotion } from '@/lib/reducedMotion';
import { useLenis } from '@/lib/scroll';
import { useScrollStore } from '@/lib/store';
import s from './Preloader.module.css';

// Only the first page load of a session, and only when landing on '/'.
let consumed = false;

/** Mono counter 000 -> 100, then the curtain lifts. Sets store.introDone when finished (or skipped). */
export default function Preloader() {
  const { pathname } = useLocation();
  const setIntroDone = useScrollStore((st) => st.setIntroDone);
  const lenis = useLenis();
  // Pure initializer (StrictMode double-invokes it); `consumed` is flipped in an effect below.
  const [active] = useState(() => !consumed && pathname === '/' && !prefersReducedMotion());
  const [gone, setGone] = useState(!active);
  const root = useRef<HTMLDivElement>(null);
  const num = useRef<HTMLSpanElement>(null);

  useEffect(() => { consumed = true; }, []);
  useEffect(() => { if (!active) setIntroDone(true); }, [active, setIntroDone]);

  useEffect(() => {
    if (!active || !root.current || !num.current) return;
    lenis?.stop();
    const counter = { v: 0 };
    const tl = gsap.timeline({
      onComplete: () => { lenis?.start(); setIntroDone(true); setGone(true); },
    });
    tl.to(counter, {
      v: 100, duration: 2.2, ease: 'power2.inOut',
      onUpdate: () => { if (num.current) num.current.textContent = String(Math.round(counter.v)).padStart(3, '0'); },
    })
      .to(`.${s.content}`, { opacity: 0, duration: 0.3 }, '+=0.15')
      .to(root.current, { yPercent: -100, duration: 1, ease: 'power4.inOut', onStart: () => setIntroDone(true) }, '-=0.05');
    return () => { tl.kill(); lenis?.start(); };
  }, [active, lenis, setIntroDone]);

  if (gone) return null;
  return (
    <div ref={root} className={s.root} role="status" aria-label="Loading">
      <div className={s.content}>
        <span className={s.tag}>XMR/09 - Initialising archive</span>
        <span ref={num} className={s.num}>000</span>
      </div>
    </div>
  );
}