import { useEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { live, useSceneState } from './sceneState';
import { planeFragment, planeVertex } from './shaders/globe';

const BASE_SIZE = 1.4;
const OPTICAL = new THREE.Color('#39a7ff');
const SAR = new THREE.Color('#f4b740');

/** Procedural placeholder (value-noise blocks). Shown when there is no preview image; it is not data. */
function makeFallbackTexture(): THREE.CanvasTexture {
  const n = 64;
  const c = document.createElement('canvas');
  c.width = c.height = n;
  const ctx = c.getContext('2d');
  if (ctx) {
    const img = ctx.createImageData(n, n);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const f = Math.sin(x * 0.21) * Math.cos(y * 0.17) * 0.5 + 0.5;
        const g = Math.sin((x + y) * 0.09 + 1.3) * 0.5 + 0.5;
        const v = 0.1 + 0.3 * f * g;
        const i = (y * n + x) * 4;
        img.data[i] = v * 255 * 0.8;
        img.data[i + 1] = v * 255 * 0.9;
        img.data[i + 2] = v * 255;
        img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.magFilter = THREE.NearestFilter;
  return t;
}

/** Plane that can show a preview texture (a real patch preview when the backend is reachable). */
export default function PatchPlane() {
  const url = useSceneState((s) => s.planeUrl);
  const invalidate = useThree((s) => s.invalidate);
  const group = useRef<THREE.Group>(null);

  const fallback = useMemo(makeFallbackTexture, []);
  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: planeVertex,
        fragmentShader: planeFragment,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        uniforms: {
          uTex: { value: fallback },
          uTone: { value: OPTICAL.clone() },
          uReveal: { value: 0 },
          uOpacity: { value: 1 },
        },
      }),
    [fallback],
  );
  const frame = useMemo(() => {
    const h = BASE_SIZE / 2;
    const t = 0.16; // corner tick length
    const s: number[] = [];
    // outline
    s.push(-h, -h, 0, h, -h, 0, h, -h, 0, h, h, 0, h, h, 0, -h, h, 0, -h, h, 0, -h, -h, 0);
    // outer corner ticks
    for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const) {
      s.push(sx * h, sy * h, 0, sx * (h + t), sy * h, 0, sx * h, sy * h, 0, sx * h, sy * (h + t), 0);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(s, 3));
    return g;
  }, []);
  const frameMat = useMemo(
    () => new THREE.LineBasicMaterial({ color: '#39a7ff', transparent: true, opacity: 0 }),
    [],
  );

  // Load the preview image; keep the fallback on any error (CORS, 404, offline).
  useEffect(() => {
    if (!url) {
      material.uniforms.uTex.value = fallback;
      invalidate();
      return;
    }
    let cancelled = false;
    let loaded: THREE.Texture | null = null;
    new THREE.TextureLoader().setCrossOrigin('anonymous').load(
      url,
      (tex) => {
        if (cancelled) { tex.dispose(); return; }
        tex.colorSpace = THREE.SRGBColorSpace;
        loaded = tex;
        material.uniforms.uTex.value = tex;
        invalidate();
      },
      undefined,
      () => { if (!cancelled) material.uniforms.uTex.value = fallback; },
    );
    return () => {
      cancelled = true;
      material.uniforms.uTex.value = fallback;
      loaded?.dispose();
    };
  }, [url, material, fallback, invalidate]);

  useEffect(() => () => { fallback.dispose(); material.dispose(); frame.dispose(); frameMat.dispose(); }, [fallback, material, frame, frameMat]);

  useFrame(() => {
    const g = group.current;
    if (!g) return;
    const reveal = live.planeReveal;
    g.visible = reveal > 0.002 && live.intro > 0.01;
    if (!g.visible) return;
    g.position.set(live.planeX * live.halfW, live.planeY * live.halfH, live.planeZ);
    const bob = live.reduced ? 0 : Math.sin(live.time * 0.7) * 0.02;
    g.rotation.set(-0.06 + bob, live.planeRot, 0);
    g.scale.setScalar(live.planeScale);
    material.uniforms.uReveal.value = reveal;
    material.uniforms.uOpacity.value = live.intro;
    material.uniforms.uTone.value.lerpColors(OPTICAL, SAR, live.planeTone);
    frameMat.color.lerpColors(OPTICAL, SAR, live.planeTone);
    frameMat.opacity = Math.min(1, reveal * 1.4) * 0.9 * live.intro;
  });

  return (
    <group ref={group} visible={false}>
      <mesh material={material}>
        <planeGeometry args={[BASE_SIZE, BASE_SIZE]} />
      </mesh>
      <lineSegments geometry={frame} material={frameMat} />
    </group>
  );
}
