import clsx from 'clsx';
import { useEffect, useRef } from 'react';
import Eyebrow from '@/components/ui/Eyebrow';
import StatusBadge from '@/components/ui/StatusBadge';
import { previewUrl } from '@/lib/api';
import { gsap, ScrollTrigger, useGSAP } from '@/lib/gsap';
import { useReducedMotion } from '@/lib/reducedMotion';
import { CHAPTERS, useScrollStore } from '@/lib/store';
import type { ComponentId } from '@/lib/types';
import { useMetadata } from '@/lib/useMetadata';
import { CHAPTER_KEYS, KEY, pipelineAt } from '@/three/keyframes';
import { useSceneState } from '@/three/sceneState';
import { sceneTrigger } from './sceneScroll';
import { usePreviewPatch } from './usePreviewPatch';
import s from './Pipeline.module.css';

interface ChapterCopy {
  text: string;
  components: ComponentId[];
}

/** Honest, mechanism-level copy. Whether each stage exists is shown by the live badge, not claimed here. */
const COPY: ChapterCopy[] = [
  {
    text: 'Pick a 1.2 km patch from the archive as the query, as Sentinel-1 radar or Sentinel-2 optical. Either modality can ask.',
    components: ['catalog'],
  },
  {
    text: 'An encoder maps radar and optical patches into one shared vector space, so the two can be compared directly.',
    components: ['encoder'],
  },
  {
    text: 'The nearest neighbours of the query vector are pulled from an index of the archive.',
    components: ['index'],
  },
  {
    text: 'Candidates are checked against BigEarthNet land-cover labels, and each match receives a confidence estimate.',
    components: ['semantic_verifier', 'confidence'],
  },
  {
    text: 'Every match carries its evidence: the labels it shares with the query and a short written rationale.',
    components: ['explainer'],
  },
  {
    text: 'Scores are fused and the final list is ordered. Nothing is shown as a result until the stages before it exist.',
    components: ['reranker'],
  },
];

function Badges({ ids }: { ids: ComponentId[] }) {
  const meta = useMetadata();
  if (!meta.data) {
    const text = meta.offline
      ? 'Live status unavailable · backend offline'
      : meta.error
        ? 'Live status unavailable · API error'
        : 'Checking live status';
    return <span className={clsx('t-mono', s.unavailable)}>{text}</span>;
  }
  return (
    <>
      {ids.map((id) => {
        const c = meta.data?.components.find((x) => x.id === id);
        return (
          <div key={id} className={s.statusRow}>
            {c ? (
              <>
                <span className={clsx('t-mono', s.compName)}>{c.name}</span>
                <StatusBadge status={c.status} />
                {c.note && <p className={s.note}>{c.note}</p>}
              </>
            ) : (
              <span className={clsx('t-mono', s.unavailable)}>{id.replace(/_/g, ' ')} &middot; not reported by the API</span>
            )}
          </div>
        );
      })}
    </>
  );
}

/** Pinned for six viewports: one chapter per stage. Writes chapter / progress to the store for the HUD. */
export default function Pipeline() {
  const root = useRef<HTMLElement | null>(null);
  const reduced = useReducedMotion();
  const chapterNow = useScrollStore((st) => st.chapter);
  const preview = usePreviewPatch();

  // Show the real patch on the 3D plane when the backend has one; otherwise the plane keeps its generated pattern.
  const patchId = preview.patch?.patch_id ?? null;
  useEffect(() => {
    useSceneState.getState().setPlaneUrl(patchId ? previewUrl(patchId, 's2', 'rgb', 512) : null);
  }, [patchId]);

  useGSAP(() => {
    const el = root.current;
    if (!el) return;
    const store = useScrollStore.getState();
    const chapters = gsap.utils.toArray<HTMLElement>('[data-chapter]', el);

    // Approach: ease the scene from the Problem state into chapter 1 while the section scrolls in.
    sceneTrigger({ trigger: el, start: 'top 50%', end: 'top top', section: 'pipeline', from: KEY.problemB, to: CHAPTER_KEYS[0] });

    const writeChapter = (p: number) => {
      const t = Math.min(0.99999, Math.max(0, p)) * 6;
      const i = Math.min(5, Math.floor(t));
      const cp = t - i;
      useScrollStore.getState().setChapter(i, cp);
      useSceneState.getState().setTargets(pipelineAt(i, cp));
    };
    const hide = () => { useScrollStore.getState().setHudVisible(false); useScrollStore.getState().setChapter(-1, 0); };
    const hud = {
      onEnter: () => useScrollStore.getState().setHudVisible(true),
      onEnterBack: () => useScrollStore.getState().setHudVisible(true),
      onLeave: hide,
      onLeaveBack: hide,
    };

    if (reduced) {
      // Static stack: each chapter drives the HUD/scene while it crosses the middle of the viewport.
      // Adjacent chapters share a boundary, so only the first/last chapter may hide the HUD; otherwise the
      // leave of chapter i+1 (scrolling up) would run after the enter of chapter i and leave the HUD hidden.
      const last = chapters.length - 1;
      chapters.forEach((ch, i) => {
        ScrollTrigger.create({
          trigger: ch, start: 'top 60%', end: 'bottom 60%',
          onToggle: (self) => { if (self.isActive) store.setSection('pipeline'); },
          onUpdate: (self) => {
            if (!self.isActive) return;
            useScrollStore.getState().setChapter(i, self.progress);
            useSceneState.getState().setTargets(pipelineAt(i, self.progress));
          },
          onEnter: hud.onEnter,
          onEnterBack: hud.onEnterBack,
          onLeave: i === last ? hide : undefined,
          onLeaveBack: i === 0 ? hide : undefined,
        });
      });
      return () => { store.setHudVisible(false); store.setChapter(-1, 0); };
    }

    const words = (ch: HTMLElement) => ch.querySelectorAll('[data-word]');
    const items = (ch: HTMLElement) => ch.querySelectorAll('[data-item]');

    // Chapter 1 intro plays when the section approaches, not on the scrub (so it is never an empty pin).
    gsap.set(words(chapters[0]), { yPercent: 105 });
    gsap.set(items(chapters[0]), { autoAlpha: 0, y: 24 });
    ScrollTrigger.create({
      trigger: el, start: 'top 70%', once: true,
      onEnter: () => {
        gsap.to(words(chapters[0]), { yPercent: 0, duration: 1.1, ease: 'power4.out' });
        gsap.to(items(chapters[0]), { autoAlpha: 1, y: 0, duration: 0.9, ease: 'power3.out', stagger: 0.08, delay: 0.25 });
      },
    });

    const tl = gsap.timeline({
      defaults: { ease: 'none' },
      scrollTrigger: {
        trigger: el, start: 'top top', end: '+=600%', pin: true, scrub: true, anticipatePin: 1,
        onToggle: (self) => { if (self.isActive) store.setSection('pipeline'); },
        onUpdate: (self) => { if (self.isActive) writeChapter(self.progress); },
        ...hud,
      },
    });
    chapters.forEach((ch, i) => {
      if (i > 0) {
        gsap.set(ch, { autoAlpha: 0 });
        gsap.set(words(ch), { yPercent: 105 });
        gsap.set(items(ch), { autoAlpha: 0, y: 24 });
        tl.set(ch, { autoAlpha: 1 }, i);
        tl.to(words(ch), { yPercent: 0, duration: 0.18, ease: 'power3.out' }, i + 0.02);
        tl.to(items(ch), { autoAlpha: 1, y: 0, duration: 0.2, stagger: 0.03, ease: 'power2.out' }, i + 0.08);
      }
      if (i < 5) {
        tl.to(words(ch), { yPercent: -105, duration: 0.14, ease: 'power3.in' }, i + 0.84);
        tl.to(items(ch), { autoAlpha: 0, y: -18, duration: 0.12, stagger: 0.015, ease: 'power2.in' }, i + 0.84);
        tl.set(ch, { autoAlpha: 0 }, i + 1);
      }
    });
    tl.set({}, {}, 6); // pad the timeline to exactly six chapter units
  }, { scope: root, dependencies: [reduced] });

  return (
    <section ref={root} id="pipeline" className={clsx(s.pipeline, reduced && s.static)} aria-label="Pipeline">
      <div className={clsx('t-mono', s.label)}>
        <Eyebrow className={s.labelEyebrow}>Pipeline &middot; six stages</Eyebrow>
        <span>Live component status</span>
      </div>

      {COPY.map((c, i) => (
        <div key={CHAPTERS[i]} className={s.chapter} data-chapter={i}>
          <div className={clsx('grid', s.inner)}>
            <p className={clsx('t-mono', s.num, chapterNow === i && s.numNow)}>
              {String(i + 1).padStart(2, '0')} / 06
            </p>
            <div className={s.wordWrap}>
              <h2 className={clsx('t-display', s.word)} data-word>{CHAPTERS[i]}</h2>
            </div>
            <p className={s.text} data-item>{c.text}</p>
            <div className={s.status} data-item>
              <Badges ids={c.components} />
            </div>
            {i === 0 && (
              <p className={clsx('t-mono', s.sceneNote)} data-item>
                Scene patch: {preview.status === 'ready' ? `real archive preview (${patchId})` : 'generated pattern'}
              </p>
            )}
          </div>
        </div>
      ))}
    </section>
  );
}
