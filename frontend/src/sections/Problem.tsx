import clsx from 'clsx';
import { useMemo, useRef, useState } from 'react';
import Eyebrow from '@/components/ui/Eyebrow';
import SplitLines from '@/components/ui/SplitLines';
import { previewUrl } from '@/lib/api';
import { gsap, useGSAP } from '@/lib/gsap';
import { useScrollStore } from '@/lib/store';
import { KEY } from '@/three/keyframes';
import { mixScene, useSceneState } from '@/three/sceneState';
import { patternDataUrl } from './pattern';
import Reveal from './Reveal';
import { sceneTrigger } from './sceneScroll';
import { usePreviewPatch } from './usePreviewPatch';
import s from './Problem.module.css';

/** Pinned split: scroll scrubs a wipe between a real Sentinel-1 composite and a Sentinel-2 RGB preview. */
export default function Problem() {
  const root = useRef<HTMLElement | null>(null);
  const frame = useRef<HTMLDivElement | null>(null);
  const preview = usePreviewPatch();
  const [failed, setFailed] = useState<{ s1: boolean; s2: boolean }>({ s1: false, s2: false });
  const [loaded, setLoaded] = useState<{ s1: boolean; s2: boolean }>({ s1: false, s2: false });

  const patchId = preview.patch?.patch_id ?? null;
  const patterns = useMemo(() => ({ sar: patternDataUrl('sar'), optical: patternDataUrl('optical') }), []);
  const urls = useMemo(
    () => (patchId
      ? { s1: previewUrl(patchId, 's1', 'composite', 512), s2: previewUrl(patchId, 's2', 'rgb', 512) }
      : null),
    [patchId],
  );

  const real = Boolean(urls) && loaded.s1 && loaded.s2 && !failed.s1 && !failed.s2;
  const settled = preview.status !== 'loading' && preview.status !== 'idle';
  const imgsFailed = failed.s1 || failed.s2;
  let caption: string;
  if (real) caption = `Patch ${patchId} · real previews from the archive`;
  else if (!settled) caption = 'Loading preview';
  else if (preview.status === 'offline') caption = `Backend offline · generated pattern, not data`;
  else if (preview.status === 'empty') caption = 'No patches returned · generated pattern, not data';
  else if (urls && !imgsFailed) caption = 'Loading preview';
  else if (urls) caption = 'Preview unavailable · generated pattern, not data';
  else caption = 'Archive error · generated pattern, not data';
  const offlineLike = caption.includes('generated pattern');

  useGSAP(() => {
    const el = root.current;
    const fr = frame.current;
    if (!el || !fr) return;
    const setWipe = (p: number) => fr.style.setProperty('--wipe', `${(p * 100).toFixed(2)}%`);
    const proxy = { p: 0.5 };
    const approach = { trigger: el, start: 'top 50%', end: 'top top' } as const;

    sceneTrigger({ ...approach, section: 'problem', from: KEY.heroB, to: KEY.problemA });

    const mm = gsap.matchMedia();
    mm.add(
      {
        pinned: '(min-width: 768px) and (prefers-reduced-motion: no-preference)',
        flow: '(max-width: 767px) and (prefers-reduced-motion: no-preference)',
        reduced: '(prefers-reduced-motion: reduce)',
      },
      (ctx) => {
        const { pinned, flow } = ctx.conditions as { pinned: boolean; flow: boolean; reduced: boolean };
        if (!pinned && !flow) { setWipe(0.5); return; }
        proxy.p = 0.08;
        setWipe(proxy.p);
        const tl = gsap.timeline({
          scrollTrigger: pinned
            ? {
                trigger: el, start: 'top top', end: '+=150%', pin: true, scrub: true, anticipatePin: 1,
                onToggle: (self) => { if (self.isActive) useScrollStore.getState().setSection('problem'); },
                onUpdate: (self) => {
                  if (self.isActive) {
                    useSceneState.getState().setTargets(mixScene(KEY.problemA, KEY.problemB, self.progress));
                  }
                },
              }
            : { trigger: fr, start: 'top 85%', end: 'bottom 35%', scrub: true },
        });
        tl.to(proxy, { p: 0.92, ease: 'none', onUpdate: () => setWipe(proxy.p) });
      },
    );
    return () => mm.revert();
  }, { scope: root });

  return (
    <section ref={root} id="problem" className={s.problem} aria-label="The problem">
      <div className={clsx('grid', s.head)}>
        <Eyebrow className={s.eyebrow}>The problem</Eyebrow>
        <SplitLines
          as="h2"
          className={clsx('t-display', s.title)}
          text={'Optical sees colour.\nRadar sees structure.'}
          stagger={0.12}
        />
      </div>

      <div className={clsx('grid', s.stage)}>
        <Reveal className={clsx(s.col, s.colSar)}>
          <Eyebrow tone="sar" className={s.tag}><i className={s.sq} />SAR &middot; Sentinel-1 &middot; VV / VH</Eyebrow>
          <p className={s.body}>
            Radar sends its own signal and reads what comes back: surface roughness, moisture and geometry,
            through cloud and in the dark.
          </p>
        </Reveal>

        <div className={s.frameWrap}>
          <div ref={frame} className={s.frame} role="img" aria-label="Wipe comparison between a radar and an optical preview">
            <div className={s.layer}>
              <img className={s.pattern} src={patterns.optical} alt="" draggable={false} />
              {urls && !failed.s2 && (
                <img
                  className={clsx(!loaded.s2 && s.hidden)}
                  src={urls.s2} alt="" draggable={false} crossOrigin="anonymous"
                  onLoad={() => setLoaded((v) => ({ ...v, s2: true }))}
                  onError={() => setFailed((v) => ({ ...v, s2: true }))}
                />
              )}
            </div>
            <div className={clsx(s.layer, s.sar)}>
              <img className={s.pattern} src={patterns.sar} alt="" draggable={false} />
              {urls && !failed.s1 && (
                <img
                  className={clsx(!loaded.s1 && s.hidden)}
                  src={urls.s1} alt="" draggable={false} crossOrigin="anonymous"
                  onLoad={() => setLoaded((v) => ({ ...v, s1: true }))}
                  onError={() => setFailed((v) => ({ ...v, s1: true }))}
                />
              )}
            </div>
            <div className={s.divider}><span className={s.handle} /></div>
          </div>
          <p className={clsx('t-mono', s.caption, offlineLike && s.captionOff)} aria-live="polite">
            {caption}
            {(preview.status === 'offline' || preview.status === 'error') && (
              <button type="button" className={s.retry} onClick={preview.retry}>Retry</button>
            )}
          </p>
        </div>

        <Reveal className={clsx(s.col, s.colOpt)} delay={0.1}>
          <Eyebrow tone="optical" className={s.tag}><i className={s.sq} />Optical &middot; Sentinel-2 &middot; RGB</Eyebrow>
          <p className={s.body}>
            Optical sensors record reflected sunlight: colour, vegetation and water as an eye would see them,
            but only when the sky is clear.
          </p>
        </Reveal>
      </div>
    </section>
  );
}

