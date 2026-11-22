import { lazy, Suspense, useRef } from 'react';
import { ScrollTrigger, useGSAP } from '@/lib/gsap';
import { useScrollStore } from '@/lib/store';
import CtaSection from '@/sections/CtaSection';
import Dataset from '@/sections/Dataset';
import Evaluation from '@/sections/Evaluation';
import Hero from '@/sections/Hero';
import Pipeline from '@/sections/Pipeline';
import Problem from '@/sections/Problem';
import { useSceneState } from '@/three/sceneState';

// three / react-three-fiber load as a separate chunk; the page is fully usable while it loads or if WebGL fails.
const SceneCanvas = lazy(() => import('@/three/SceneCanvas'));

/** Landing: one persistent fixed canvas behind six sections. Footer is rendered by App. */
export default function Landing() {
  const root = useRef<HTMLElement | null>(null);

  useGSAP(() => {
    const el = root.current;
    if (!el) return;

    // Whole-page progress for the scene (read by anything that wants a global 0..1).
    ScrollTrigger.create({
      trigger: el, start: 'top top', end: 'bottom bottom',
      onUpdate: (self) => useScrollStore.getState().setSceneProgress(self.progress),
    });

    // Webfonts and the pin spacers change layout; measure again once fonts are in.
    let cancelled = false;
    void document.fonts.ready.then(() => { if (!cancelled) ScrollTrigger.refresh(); });

    return () => {
      cancelled = true;
      const st = useScrollStore.getState();
      st.setHudVisible(false);
      st.setChapter(-1, 0);
      st.setSceneProgress(0);
      useSceneState.getState().reset();
    };
  }, { scope: root });

  return (
    <>
      <Suspense fallback={null}>
        <SceneCanvas />
      </Suspense>
      {/* Positioned above the fixed canvas (z-index 0) so sections can stay transparent over it. */}
      <main ref={root} style={{ position: 'relative', zIndex: 'var(--z-content)' }}>
        <Hero />
        <Problem />
        <Pipeline />
        <Dataset />
        <Evaluation />
        <CtaSection />
      </main>
    </>
  );
}
