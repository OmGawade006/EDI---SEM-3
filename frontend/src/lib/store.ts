import { create } from 'zustand';

export interface ScrollState {
  /** Active pipeline chapter, 0..5 (QUERY..RANK). -1 when outside the pipeline section. */
  chapter: number;
  /** 0..1 progress within the active chapter. */
  chapterProgress: number;
  /** 0..1 progress of the whole landing page / current scene, read by the 3D scene. */
  sceneProgress: number;
  /** Id of the current landing section: hero | problem | pipeline | dataset | evaluation | cta. */
  section: string;
  /** Whether the HUD progress bar should be visible (true while in the pipeline section). */
  hudVisible: boolean;
  /** Preloader finished (or skipped). */
  introDone: boolean;
  setChapter: (chapter: number, chapterProgress: number) => void;
  setSceneProgress: (p: number) => void;
  setSection: (section: string) => void;
  setHudVisible: (v: boolean) => void;
  setIntroDone: (v: boolean) => void;
}

export const CHAPTERS = ['QUERY', 'EMBED', 'RETRIEVE', 'VERIFY', 'EXPLAIN', 'RANK'] as const;

export const useScrollStore = create<ScrollState>((set) => ({
  chapter: -1,
  chapterProgress: 0,
  sceneProgress: 0,
  section: 'hero',
  hudVisible: false,
  introDone: false,
  setChapter: (chapter, chapterProgress) => set({ chapter, chapterProgress }),
  setSceneProgress: (sceneProgress) => set({ sceneProgress }),
  setSection: (section) => set({ section }),
  setHudVisible: (hudVisible) => set({ hudVisible }),
  setIntroDone: (introDone) => set({ introDone }),
}));