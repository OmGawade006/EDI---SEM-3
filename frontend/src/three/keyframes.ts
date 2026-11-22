import { mixScene, scene, type SceneTargets } from './sceneState';

/**
 * Scene keyframes per landing section. Sections interpolate A -> B with their scroll progress.
 * Tune the composition here; nothing else in the scene hard-codes layout.
 */
const heroA = scene({ globeX: 0.42, camZ: 7.2, globeRot: 0, satPhase: 0 });
const heroB = scene({ globeX: 0.3, camZ: 6.4, globeRot: 1.2, satPhase: 1.5, globeScale: 1.04 });

const problemA = scene({ ...heroB, globeScale: 1.0 });
const problemB = scene({
  globeX: 0, globeY: 0, globeScale: 0.75, camZ: 8.6, globeRot: 2.0,
  globeOpacity: 0.2, rim: 0.5, satPhase: 2.5, satVis: 0,
});

/** One keyframe per pipeline chapter: QUERY EMBED RETRIEVE VERIFY EXPLAIN RANK. */
export const CHAPTER_KEYS: SceneTargets[] = [
  scene({
    globeX: 0.5, globeScale: 1, camZ: 7.4, globeRot: 2.2, globeOpacity: 0.9, rim: 1, satPhase: 3.0, satVis: 1,
    planeReveal: 1, planeX: 0.2, planeY: 0.02, planeZ: 1, planeRot: -0.38, planeScale: 1, planeTone: 0,
  }),
  scene({
    globeX: 0.52, globeScale: 1, camZ: 7.0, globeRot: 2.8, globeOpacity: 0.9, rim: 1.1, satPhase: 3.8, satVis: 1,
    planeReveal: 0.85, planeX: 0.34, planeY: -0.12, planeZ: 1, planeRot: -0.5, planeScale: 0.55, planeTone: 1,
  }),
  scene({
    globeX: 0.46, globeScale: 1.14, camZ: 6.4, globeRot: 3.6, globeOpacity: 1, rim: 1, satPhase: 4.6, satVis: 1,
    planeReveal: 0, planeX: 0.4, planeY: 0, planeZ: 1, planeRot: -0.4, planeScale: 0.5, planeTone: 1,
  }),
  scene({
    globeX: 0.46, globeY: -0.04, globeScale: 1.1, camX: 0.1, camY: 0.25, camZ: 6.4, globeRot: 4.2, globeOpacity: 1, rim: 1.1,
    satPhase: 5.3, satVis: 1,
    planeReveal: 1, planeX: 0.26, planeY: 0.16, planeZ: 1.1, planeRot: -0.3, planeScale: 0.7, planeTone: 0,
  }),
  scene({
    globeX: 0.5, globeScale: 1.1, camX: -0.1, camY: -0.1, camZ: 5.9, globeRot: 4.8, globeOpacity: 1, rim: 1.2,
    satPhase: 5.9, satVis: 1,
    planeReveal: 0.6, planeX: 0.5, planeY: -0.34, planeZ: 1.2, planeRot: -0.5, planeScale: 0.46, planeTone: 1,
  }),
  scene({
    globeX: 0.48, globeScale: 1.28, camZ: 5.5, globeRot: 5.6, globeOpacity: 1, rim: 1.3, satPhase: 6.5, satVis: 1,
    planeReveal: 0, planeX: 0.5, planeY: -0.3, planeZ: 1.2, planeRot: -0.5, planeScale: 0.4, planeTone: 0,
  }),
];

const smooth = (t: number) => t * t * (3 - 2 * t);

/** Pipeline scene state for chapter i at progress p (0..1): holds, then eases into the next chapter. */
export function pipelineAt(i: number, p: number): SceneTargets {
  const a = CHAPTER_KEYS[Math.min(5, Math.max(0, i))];
  const b = CHAPTER_KEYS[Math.min(5, i + 1)];
  const t = smooth(Math.min(1, Math.max(0, (p - 0.5) / 0.5)));
  return mixScene(a, b, t);
}

const dataA = scene({
  globeX: -0.55, globeY: 0.1, globeScale: 0.8, camZ: 8, globeRot: 3.4, globeOpacity: 0.22, rim: 0.6, satVis: 0, satPhase: 7,
});
const dataB = scene({ ...dataA, globeRot: 4.4, globeY: -0.05, satPhase: 7.6 });

const evalA = scene({ ...dataB, globeX: 0.52, globeScale: 0.62, globeOpacity: 0.14, rim: 0.4, camZ: 9 });
const evalB = scene({ ...evalA, globeRot: 5.2, satPhase: 8.2 });

const ctaA = scene({
  globeX: 0.4, globeY: 0, globeScale: 1, camZ: 7.2, globeRot: 5.2, globeOpacity: 0.7, rim: 1.2, satVis: 1, satPhase: 8.2,
});
/** The globe pulls back. */
const ctaB = scene({
  globeX: 0.42, globeY: 0.02, globeScale: 1, camZ: 12, globeRot: 6.4, globeOpacity: 1, rim: 1.5, satVis: 1, satPhase: 9.2,
});

export const KEY = {
  heroA, heroB, problemA, problemB, dataA, dataB, evalA, evalB, ctaA, ctaB,
} as const;
