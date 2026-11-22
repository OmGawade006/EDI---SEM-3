import { useEffect, useMemo } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { live } from './sceneState';
import { dotsFragment, dotsVertex, rimFragment, rimVertex } from './shaders/globe';

export const GLOBE_RADIUS = 1.5;
const POINT_CANDIDATES = 30000;

/** Small deterministic PRNG so the globe looks the same on every load. */
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const hash3 = (x: number, y: number, z: number) => {
  const n = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453;
  return n - Math.floor(n);
};
const fade = (t: number) => t * t * (3 - 2 * t);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

function valueNoise(x: number, y: number, z: number) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const fx = fade(x - xi), fy = fade(y - yi), fz = fade(z - zi);
  const c = (dx: number, dy: number, dz: number) => hash3(xi + dx, yi + dy, zi + dz);
  return lerp(
    lerp(lerp(c(0, 0, 0), c(1, 0, 0), fx), lerp(c(0, 1, 0), c(1, 1, 0), fx), fy),
    lerp(lerp(c(0, 0, 1), c(1, 0, 1), fx), lerp(c(0, 1, 1), c(1, 1, 1), fx), fy),
    fz,
  );
}

function fbm(x: number, y: number, z: number) {
  let sum = 0, amp = 0.5, f = 1, norm = 0;
  for (let i = 0; i < 5; i++) {
    sum += amp * valueNoise(x * f, y * f, z * f);
    norm += amp;
    amp *= 0.5;
    f *= 2.03;
  }
  return sum / norm;
}

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/**
 * Fibonacci-sphere dots. A procedural noise field decides "land" density: dense, larger dots on
 * land-like regions, sparse small dots elsewhere. Not geographic data, only a stylised planet.
 */
export function buildGlobeGeometry(radius: number, candidates: number): THREE.BufferGeometry {
  const pos: number[] = [];
  const size: number[] = [];
  const land: number[] = [];
  const seed: number[] = [];
  const rnd = mulberry32(9);
  const golden = Math.PI * (3 - Math.sqrt(5));

  for (let i = 0; i < candidates; i++) {
    const y = 1 - (i / (candidates - 1)) * 2;
    const r = Math.sqrt(1 - y * y);
    const th = golden * i;
    const x = Math.cos(th) * r;
    const z = Math.sin(th) * r;

    const n = fbm(x * 1.5 + 3.1, y * 1.5 - 1.7, z * 1.5 + 0.6);
    const d = smoothstep(0.47, 0.6, n);
    const pole = 1 - 0.5 * Math.pow(Math.abs(y), 4);
    if (rnd() > (0.12 + 0.88 * d) * pole) continue;

    pos.push(x * radius, y * radius, z * radius);
    size.push(0.5 + 0.75 * d);
    land.push(d);
    seed.push(rnd());
  }

  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('aSize', new THREE.Float32BufferAttribute(size, 1));
  g.setAttribute('aLand', new THREE.Float32BufferAttribute(land, 1));
  g.setAttribute('aSeed', new THREE.Float32BufferAttribute(seed, 1));
  return g;
}

const OPTICAL = new THREE.Color('#39a7ff');

/** Dot-matrix globe with a fresnel rim. Group transform is applied by the scene rig. */
export default function DotGlobe() {
  const geometry = useMemo(() => buildGlobeGeometry(GLOBE_RADIUS, POINT_CANDIDATES), []);

  const dotsMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: dotsVertex,
        fragmentShader: dotsFragment,
        transparent: true,
        depthWrite: false,
        uniforms: {
          uTime: { value: 0 },
          uPx: { value: 1 },
          uSize: { value: 1.7 },
          uRef: { value: 7.2 },
          uColor: { value: new THREE.Color('#ffffff') },
          uRimColor: { value: OPTICAL.clone() },
          uOpacity: { value: 1 },
          uRim: { value: 1 },
        },
      }),
    [],
  );

  const rimMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: rimVertex,
        fragmentShader: rimFragment,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        uniforms: {
          uColor: { value: OPTICAL.clone() },
          uOpacity: { value: 1 },
          uRim: { value: 1 },
        },
      }),
    [],
  );

  useEffect(() => () => { geometry.dispose(); dotsMat.dispose(); rimMat.dispose(); }, [geometry, dotsMat, rimMat]);

  useFrame((state) => {
    const o = live.globeOpacity * live.intro;
    dotsMat.uniforms.uTime.value = live.time;
    dotsMat.uniforms.uPx.value = state.gl.getPixelRatio();
    dotsMat.uniforms.uRef.value = live.camZ;
    dotsMat.uniforms.uOpacity.value = o;
    dotsMat.uniforms.uRim.value = live.rim;
    rimMat.uniforms.uOpacity.value = o;
    rimMat.uniforms.uRim.value = live.rim;
  });

  return (
    <group>
      <points geometry={geometry} material={dotsMat} frustumCulled={false} />
      <mesh material={rimMat} renderOrder={1}>
        <sphereGeometry args={[GLOBE_RADIUS * 1.012, 64, 48]} />
      </mesh>
    </group>
  );
}
