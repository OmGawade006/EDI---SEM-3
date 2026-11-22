import { ScrollTrigger } from '@/lib/gsap';
import { useScrollStore } from '@/lib/store';
import { mixScene, useSceneState, type SceneTargets } from '@/three/sceneState';

export type SectionId = 'hero' | 'problem' | 'pipeline' | 'dataset' | 'evaluation' | 'cta';

interface Opts {
  trigger: Element;
  start: string;
  end: string;
  /** Section id written to the store when this trigger becomes active. */
  section?: SectionId;
  /** Keyframe interpolation (omit when only the section id should be tracked). */
  from?: SceneTargets;
  to?: SceneTargets;
  /** Custom writer: receives the 0..1 progress and returns scene targets. */
  compute?: (p: number) => SceneTargets;
  /**
   * For the last section: when scrolled past (or jumped past) its end, keep the section id and the final
   * keyframe instead of leaving the previous section's state behind.
   */
  holdAfter?: boolean;
}

/**
 * ScrollTrigger that writes the 3D scene targets from the section's scroll progress.
 * Triggers only write while active, and the sections are laid out so active ranges do not overlap.
 * Create it inside `useGSAP` so it is reverted on unmount.
 */
export function sceneTrigger({ trigger, start, end, section, from, to, compute, holdAfter }: Opts): ScrollTrigger {
  return ScrollTrigger.create({
    trigger, start, end,
    onLeave: () => {
      if (!holdAfter) return;
      if (section) useScrollStore.getState().setSection(section);
      const final = compute ? compute(1) : from && to ? to : null;
      if (final) useSceneState.getState().setTargets(final);
    },
    onToggle: (self) => {
      if (self.isActive && section) useScrollStore.getState().setSection(section);
    },
    onUpdate: (self) => {
      if (!self.isActive) return;
      const targets = compute ? compute(self.progress) : from && to ? mixScene(from, to, self.progress) : null;
      if (targets) useSceneState.getState().setTargets(targets);
    },
  });
}
