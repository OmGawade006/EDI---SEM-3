import { create } from 'zustand';

/**
 * Scene targets written by the landing sections' ScrollTriggers and read by the R3F scene.
 * Positions are expressed relative to the viewport so the composition survives any aspect ratio:
 *   *X  = fraction of the visible half-width at the object's depth  (-1 .. 1)
 *   *Y  = fraction of the visible half-height                        (-1 .. 1)
 * This module must NOT import `three`, so the main bundle can use it without pulling WebGL code.
 */
export interface SceneTargets {
  camX: number;
  camY: number;
  camZ: number;
  globeX: number;
  globeY: number;
  globeScale: number;
  /** Extra globe rotation about Y, radians (scroll driven, on top of the slow idle spin). */
  globeRot: number;
  globeOpacity: number;
  /** Fresnel rim intensity. */
  rim: number;
  /** Satellite orbit phase offset, radians (scroll driven, on top of the idle orbit). */
  satPhase: number;
  satVis: number;
  planeReveal: number;
  planeX: number;
  planeY: number;
  planeZ: number;
  planeRot: number;
  planeScale: number;
  /** 0 = optical (blue) frame, 1 = SAR (amber) frame. */
  planeTone: number;
}

export const SCENE_DEFAULTS: SceneTargets = {
  camX: 0,
  camY: 0,
  camZ: 7.2,
  globeX: 0.42,
  globeY: 0,
  globeScale: 1,
  globeRot: 0,
  globeOpacity: 1,
  rim: 1,
  satPhase: 0,
  satVis: 1,
  planeReveal: 0,
  planeX: 0.2,
  planeY: 0,
  planeZ: 1,
  planeRot: -0.35,
  planeScale: 1,
  planeTone: 0,
};

const KEYS = Object.keys(SCENE_DEFAULTS) as (keyof SceneTargets)[];

/** Build a full keyframe from a partial one. */
export const scene = (p: Partial<SceneTargets>): SceneTargets => ({ ...SCENE_DEFAULTS, ...p });

/** Linear blend between two keyframes. */
export function mixScene(a: SceneTargets, b: SceneTargets, t: number): SceneTargets {
  const k = t < 0 ? 0 : t > 1 ? 1 : t;
  const out = { ...a };
  for (const key of KEYS) out[key] = a[key] + (b[key] - a[key]) * k;
  return out;
}

interface SceneStore {
  targets: SceneTargets;
  /** Preview image shown on the 3D patch plane; null = generated pattern. */
  planeUrl: string | null;
  setTargets: (t: SceneTargets) => void;
  setPlaneUrl: (u: string | null) => void;
  reset: () => void;
}

export const useSceneState = create<SceneStore>((set) => ({
  targets: SCENE_DEFAULTS,
  planeUrl: null,
  setTargets: (targets) => set({ targets }),
  setPlaneUrl: (planeUrl) => set({ planeUrl }),
  reset: () => set({ targets: SCENE_DEFAULTS, planeUrl: null }),
}));

/** Damped, per-frame values used by the scene objects (mutable, not reactive). Written only by the scene rig. */
export const live = {
  ...SCENE_DEFAULTS,
  halfW: 3,
  halfH: 2,
  aspect: 1.5,
  time: 0,
  /** 0..1 fade-in once the preloader is done. */
  intro: 0,
  /** Smoothed pointer, -1..1. */
  px: 0,
  py: 0,
  reduced: false,
};
