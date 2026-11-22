import { useEffect, useRef, type ElementType } from 'react';
import { gsap, ScrollTrigger, useGSAP } from '@/lib/gsap';
import { prefersReducedMotion } from '@/lib/reducedMotion';
import { useScrollStore } from '@/lib/store';

export interface SplitLinesProps {
  /** Plain text. Use "\n" for forced line breaks. */
  text: string;
  as?: ElementType;
  className?: string;
  /** 'lines' (default) clips and slides each rendered line; 'words' does it per word. */
  mode?: 'lines' | 'words';
  /**
   * scroll: play once when the element enters (default). scrub: tied to scroll position.
   * mount: play immediately. intro: wait for the preloader (store.introDone), then play.
   */
  trigger?: 'scroll' | 'scrub' | 'mount' | 'intro';
  /** ScrollTrigger start/end (scroll and scrub). */
  start?: string;
  end?: string;
  stagger?: number;
  duration?: number;
  delay?: number;
}

/** Wrap each text segment's words, group them into visual lines by offsetTop, return unit elements. */
function split(root: HTMLElement, text: string, mode: 'lines' | 'words'): HTMLElement[] {
  root.textContent = '';
  const units: HTMLElement[] = [];
  const mkInner = (wrapClass: string) => {
    const wrap = document.createElement('span');
    wrap.className = wrapClass;
    wrap.style.display = wrapClass === 'split-line' ? 'block' : 'inline-block';
    const inner = document.createElement('span');
    inner.className = 'split-line__inner';
    wrap.appendChild(inner);
    return { wrap, inner };
  };

  for (const segment of text.split('\n')) {
    const block = document.createElement('span');
    block.style.display = 'block';
    root.appendChild(block);
    const words = segment.split(/\s+/).filter(Boolean);
    const probes = words.map((w, i) => {
      const el = document.createElement('span');
      el.style.display = 'inline-block';
      el.textContent = w;
      block.appendChild(el);
      if (i < words.length - 1) block.appendChild(document.createTextNode(' '));
      return el;
    });

    if (mode === 'words') {
      block.textContent = '';
      words.forEach((w, i) => {
        const { wrap, inner } = mkInner('split-line');
        wrap.style.display = 'inline-block';
        wrap.style.verticalAlign = 'top';
        inner.textContent = w;
        block.appendChild(wrap);
        if (i < words.length - 1) block.appendChild(document.createTextNode(' '));
        units.push(inner);
      });
      continue;
    }

    const lines: string[][] = [];
    let lastTop = Number.NaN;
    probes.forEach((p, i) => {
      if (p.offsetTop !== lastTop) { lines.push([]); lastTop = p.offsetTop; }
      lines[lines.length - 1].push(words[i]);
    });
    block.textContent = '';
    for (const line of lines) {
      const { wrap, inner } = mkInner('split-line');
      inner.textContent = line.join(' ');
      block.appendChild(wrap);
      units.push(inner);
    }
  }
  return units;
}

/**
 * Line/word reveal built on GSAP core + ScrollTrigger (no paid SplitText).
 * Text is exposed to assistive tech via aria-label; the split DOM is aria-hidden.
 */
export default function SplitLines({
  text, as: Tag = 'div', className, mode = 'lines', trigger = 'scroll',
  start = 'top 88%', end = 'bottom 60%', stagger = 0.09, duration = 1.1, delay = 0,
}: SplitLinesProps) {
  const ref = useRef<HTMLElement | null>(null);
  const introDone = useScrollStore((s) => s.introDone);
  const played = useRef(false);
  const rebuild = useRef<(() => void) | null>(null);

  useGSAP(() => {
    const el = ref.current;
    if (!el) return;
    let tween: gsap.core.Tween | null = null;
    let st: ScrollTrigger | null = null;
    let cancelled = false;

    const teardown = () => { tween?.kill(); st?.kill(); tween = null; st = null; };

    const build = () => {
      teardown();
      const units = split(el, text, mode);
      el.style.visibility = 'visible';
      if (prefersReducedMotion()) { gsap.set(units, { yPercent: 0 }); played.current = true; return; }
      if (trigger === 'intro' && !useScrollStore.getState().introDone) {
        gsap.set(units, { yPercent: 115 });
        return; // the introDone effect below plays it
      }
      if (played.current && trigger !== 'scrub') { gsap.set(units, { yPercent: 0 }); return; }
      gsap.set(units, { yPercent: 115 });
      const vars: gsap.TweenVars = { yPercent: 0, duration, ease: 'power4.out', stagger, delay };
      if (trigger === 'scrub') {
        tween = gsap.to(units, {
          ...vars, duration: 1, ease: 'none',
          scrollTrigger: { trigger: el, start, end, scrub: true },
        });
      } else if (trigger === 'scroll') {
        tween = gsap.to(units, {
          ...vars,
          scrollTrigger: { trigger: el, start, once: true, onEnter: () => { played.current = true; } },
        });
      } else if (trigger === 'mount') {
        played.current = true;
        tween = gsap.to(units, vars);
      }
    };

    rebuild.current = build;
    // Wait for webfonts so line breaks are measured with final metrics.
    void document.fonts.ready.then(() => { if (!cancelled) build(); });

    let timer = 0;
    let lastW = el.clientWidth;
    const ro = new ResizeObserver(() => {
      if (el.clientWidth === lastW) return;
      lastW = el.clientWidth;
      window.clearTimeout(timer);
      timer = window.setTimeout(() => { build(); ScrollTrigger.refresh(); }, 200);
    });
    ro.observe(el);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ro.disconnect();
      teardown();
      rebuild.current = null;
    };
  }, { scope: ref, dependencies: [text, mode, trigger, start, end, stagger, duration, delay] });

  // intro mode: play when the preloader finishes.
  useEffect(() => {
    if (trigger !== 'intro' || !introDone || played.current) return;
    const el = ref.current;
    if (!el) return;
    const units = el.querySelectorAll('.split-line__inner');
    if (!units.length) return;
    played.current = true;
    gsap.to(units, { yPercent: 0, duration, ease: 'power4.out', stagger, delay });
  }, [introDone, trigger, duration, stagger, delay]);

  const props = {
    ref: ref as React.Ref<never>,
    className,
    'aria-label': text.replace(/\n/g, ' '),
    // Hidden until split so the unsplit text never flashes; reduced-motion shows at once.
    style: { visibility: 'hidden' as const },
  };
  return <Tag {...props}>{text}</Tag>;
}