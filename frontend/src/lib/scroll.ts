import { createContext, createElement, useContext, useEffect, useState, type ReactNode } from 'react';
import Lenis from 'lenis';
import { useLocation } from 'react-router-dom';
import { gsap, ScrollTrigger } from './gsap';
import { prefersReducedMotion } from './reducedMotion';

const LenisContext = createContext<Lenis | null>(null);

let instance: Lenis | null = null;

/** Lenis driven by gsap.ticker; ScrollTrigger is updated on every Lenis scroll event. */
export function LenisProvider({ children }: { children: ReactNode }) {
  const [lenis, setLenis] = useState<Lenis | null>(null);
  const { pathname } = useLocation();

  useEffect(() => {
    const reduced = prefersReducedMotion();
    const l = new Lenis({
      lerp: reduced ? 1 : 0.1,
      smoothWheel: !reduced,
      syncTouch: false,
      autoRaf: false,
    });
    instance = l;
    l.on('scroll', ScrollTrigger.update);
    const tick = (time: number) => l.raf(time * 1000);
    gsap.ticker.add(tick);
    gsap.ticker.lagSmoothing(0);
    setLenis(l);

    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = () => {
      l.options.smoothWheel = !mq.matches;
      l.options.lerp = mq.matches ? 1 : 0.1;
    };
    mq.addEventListener('change', onChange);

    return () => {
      mq.removeEventListener('change', onChange);
      gsap.ticker.remove(tick);
      l.destroy();
      instance = null;
      setLenis(null);
    };
  }, []);

  // Reset to top on route change; refresh triggers after the new page mounts.
  useEffect(() => {
    lenis?.scrollTo(0, { immediate: true, force: true });
    window.scrollTo(0, 0);
    const id = window.setTimeout(() => ScrollTrigger.refresh(), 100);
    return () => window.clearTimeout(id);
  }, [pathname, lenis]);

  return createElement(LenisContext.Provider, { value: lenis }, children);
}

export const useLenis = (): Lenis | null => useContext(LenisContext);

type ScrollTarget = number | string | HTMLElement;
interface ScrollToOpts { offset?: number; duration?: number; immediate?: boolean }

/** Programmatic scroll usable outside React. Falls back to native when Lenis is not mounted. */
export function scrollTo(target: ScrollTarget, opts: ScrollToOpts = {}) {
  const immediate = opts.immediate || prefersReducedMotion();
  if (instance) {
    instance.scrollTo(target, { offset: opts.offset, duration: opts.duration, immediate });
    return;
  }
  const el = typeof target === 'string' ? document.querySelector(target) : target;
  if (typeof target === 'number') window.scrollTo({ top: target });
  else if (el instanceof HTMLElement) window.scrollTo({ top: el.offsetTop + (opts.offset ?? 0) });
}