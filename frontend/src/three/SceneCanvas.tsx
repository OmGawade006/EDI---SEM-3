import { Component, useEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import type * as THREE from 'three';
import { useReducedMotion } from '@/lib/reducedMotion';
import { useScrollStore } from '@/lib/store';
import DotGlobe from './DotGlobe';
import PatchPlane from './PatchPlane';
import Satellite from './Satellite';
import { live, useSceneState, type SceneTargets } from './sceneState';
import s from './SceneCanvas.module.css';

const FOV = 32;

/** If WebGL cannot start, render nothing: the page is fully usable without the scene. */
class WebglBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  componentDidCatch(error: unknown) { console.warn('[SceneCanvas] WebGL scene disabled:', error); }
  render() { return this.state.failed ? null : this.props.children; }
}

const DAMPED: (keyof SceneTargets)[] = [
  'camX', 'camY', 'camZ', 'globeX', 'globeY', 'globeScale', 'globeRot', 'globeOpacity', 'rim',
  'satPhase', 'satVis', 'planeReveal', 'planeX', 'planeY', 'planeZ', 'planeRot', 'planeScale', 'planeTone',
];

/** Damps the scroll-written targets into `live`, drives the camera and positions the globe group. */
function SceneRig({ reduced }: { reduced: boolean }) {
  const globe = useRef<THREE.Group>(null);
  const ease = useRef({ x: 0, y: 0 });
  const invalidate = useThree((st) => st.invalidate);

  // Pointer parallax (off under reduced motion).
  useEffect(() => {
    if (reduced) { live.px = 0; live.py = 0; return; }
    const onMove = (e: PointerEvent) => {
      live.px = (e.clientX / window.innerWidth) * 2 - 1;
      live.py = -((e.clientY / window.innerHeight) * 2 - 1);
    };
    window.addEventListener('pointermove', onMove, { passive: true });
    return () => window.removeEventListener('pointermove', onMove);
  }, [reduced]);

  // frameloop="demand" under reduced motion: redraw whenever targets or intro change.
  useEffect(() => {
    if (!reduced) return;
    const u1 = useSceneState.subscribe(() => invalidate());
    const u2 = useScrollStore.subscribe((st, prev) => { if (st.introDone !== prev.introDone) invalidate(); });
    const onResize = () => invalidate();
    window.addEventListener('resize', onResize);
    invalidate();
    return () => { u1(); u2(); window.removeEventListener('resize', onResize); };
  }, [reduced, invalidate]);

  useEffect(() => () => { Object.assign(live, { intro: 0, time: 0 }); }, []);

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.1);
    const t = useSceneState.getState().targets;
    live.reduced = reduced;
    const k = (lambda: number) => (reduced ? 1 : 1 - Math.exp(-lambda * dt));

    for (const key of DAMPED) {
      const lambda = key === 'camZ' || key === 'camX' || key === 'camY' ? 3 : key === 'globeRot' || key === 'satPhase' ? 2.5 : 4;
      live[key] += (t[key] - live[key]) * k(lambda);
    }
    live.intro += ((useScrollStore.getState().introDone ? 1 : 0) - live.intro) * k(1.6);
    live.time = reduced ? 2 : live.time + dt;
    const camera = state.camera as THREE.PerspectiveCamera;
    const aspect = state.size.width / Math.max(1, state.size.height);
    if (camera.aspect !== aspect) { camera.aspect = aspect; camera.updateProjectionMatrix(); }

    // live.px/py hold the raw pointer; ease the camera offset toward it.
    ease.current.x += ((reduced ? 0 : live.px) - ease.current.x) * k(2);
    ease.current.y += ((reduced ? 0 : live.py) - ease.current.y) * k(2);
    camera.position.set(live.camX + ease.current.x * 0.14, live.camY + ease.current.y * 0.09, live.camZ);
    camera.lookAt(0, 0, 0);

    live.aspect = aspect;
    live.halfH = Math.tan((FOV * Math.PI) / 360) * live.camZ;
    live.halfW = live.halfH * aspect;

    const g = globe.current;
    if (g) {
      const narrow = aspect < 0.95;
      const fit = Math.min(1, Math.max(0.68, aspect / 1.7));
      const scale = live.globeScale * (narrow ? 0.62 : fit);
      g.position.set(
        narrow ? 0 : live.globeX * live.halfW,
        narrow ? live.halfH * (0.4 + live.globeY) : live.globeY * live.halfH,
        0,
      );
      g.scale.setScalar(scale);
      g.rotation.y = live.globeRot + (reduced ? 0.6 : live.time * 0.05);
      g.rotation.z = 0.12;
    }
  });

  return (
    <>
      <group ref={globe}>
        <DotGlobe />
        <Satellite />
      </group>
      <PatchPlane />
    </>
  );
}

/**
 * One persistent, fixed canvas behind the landing page. Rendering pauses when the tab is hidden and the
 * canvas is removed when the landing page unmounts. Reduced motion renders a static frame on demand.
 */
export default function SceneCanvas() {
  const reduced = useReducedMotion();
  const [host, setHost] = useState<HTMLElement | null>(null);
  const [visible, setVisible] = useState(() => typeof document === 'undefined' || !document.hidden);

  useEffect(() => {
    const el = document.createElement('div');
    el.className = s.host;
    el.setAttribute('aria-hidden', 'true');
    document.body.prepend(el);
    setHost(el);
    return () => { el.remove(); setHost(null); };
  }, []);

  useEffect(() => {
    const onVis = () => setVisible(!document.hidden);
    document.addEventListener('visibilitychange', onVis);
    return () => document.removeEventListener('visibilitychange', onVis);
  }, []);

  if (!host) return null;
  return createPortal(
    <WebglBoundary>
      <Canvas
        dpr={[1, 1.75]}
        frameloop={reduced ? 'demand' : visible ? 'always' : 'never'}
        gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
        camera={{ fov: FOV, near: 0.1, far: 60, position: [0, 0, 7.2] }}
      >
        <SceneRig reduced={reduced} />
      </Canvas>
    </WebglBoundary>,
    host,
  );
}
