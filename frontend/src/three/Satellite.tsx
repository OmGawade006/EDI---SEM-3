import { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { GLOBE_RADIUS } from './DotGlobe';
import { live } from './sceneState';

const ORBIT_R = GLOBE_RADIUS * 1.55;
const SAT_SCALE = 0.19;

type Segs = number[];

/** Edge segments of a box, translated to (cx, cy, cz). */
function boxEdges(w: number, h: number, d: number, cx = 0, cy = 0, cz = 0): Segs {
  const g = new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, d));
  g.translate(cx, cy, cz);
  const out = Array.from(g.attributes.position.array as ArrayLike<number>);
  g.dispose();
  return out;
}

/** Edge segments of a cylinder / frustum whose axis is the local Z axis. */
function cylinderEdges(rTop: number, rBottom: number, len: number, cz: number, radial = 16): Segs {
  const base = new THREE.CylinderGeometry(rTop, rBottom, len, radial, 1, true);
  base.rotateX(Math.PI / 2);
  base.translate(0, 0, cz);
  const g = new THREE.EdgesGeometry(base, 25);
  const out = Array.from(g.attributes.position.array as ArrayLike<number>);
  base.dispose();
  g.dispose();
  return out;
}

/** A flat nx x ny cell grid in the XY plane (outline plus inner lines) centred at (cx, cy). */
function gridXY(w: number, h: number, nx: number, ny: number, cx: number, cy: number, z = 0): Segs {
  const s: Segs = [];
  const x0 = cx - w / 2, x1 = cx + w / 2, y0 = cy - h / 2, y1 = cy + h / 2;
  for (let i = 0; i <= nx; i++) {
    const x = x0 + (w * i) / nx;
    s.push(x, y0, z, x, y1, z);
  }
  for (let j = 0; j <= ny; j++) {
    const y = y0 + (h * j) / ny;
    s.push(x0, y, z, x1, y, z);
  }
  return s;
}

const line = (...v: number[]): Segs => v;

function toGeometry(segs: Segs): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(segs, 3));
  return g;
}

/**
 * Original procedural design, local axes: X = flight direction, Y = orbit normal, Z = nadir.
 *  - bus: box
 *  - two segmented solar wings along +-Y, joined by booms
 *  - optical telescope (blue) pointing at nadir
 *  - flat SAR antenna (amber) on the zenith face, long axis along the flight direction
 *  - small dish on a mast
 */
function buildSatellite() {
  const bus: Segs = [
    ...boxEdges(1.1, 0.7, 0.7),
    ...boxEdges(0.5, 0.5, 0.12, 0, 0, -0.4), // payload deck on the zenith side
  ];
  const wingW = 0.9, wingH = 1.35, boom = 0.35;
  const wings: Segs = [];
  for (const sgn of [1, -1]) {
    const cy = sgn * (0.35 + boom + wingH / 2);
    wings.push(...gridXY(wingW, wingH, 3, 4, 0, cy, 0));
    wings.push(...line(0, sgn * 0.35, 0, 0, sgn * (0.35 + boom), 0)); // boom
  }
  const dish: Segs = [
    ...line(0.35, 0, -0.46, 0.35, 0, -0.78), // mast
    ...cylinderEdges(0.2, 0.02, 0.14, -0.82, 14), // dish cone
  ];
  const optical = [...cylinderEdges(0.2, 0.2, 0.55, 0.62), ...cylinderEdges(0.26, 0.26, 0.06, 0.92)];
  const sar = boxEdges(1.6, 0.26, 0.03, 0, 0, -0.49);
  return {
    white: toGeometry([...bus, ...wings, ...dish]),
    optical: toGeometry(optical),
    sar: toGeometry(sar),
  };
}

const tmp = {
  pos: new THREE.Vector3(),
  tan: new THREE.Vector3(),
  rad: new THREE.Vector3(),
  up: new THREE.Vector3(0, 1, 0),
  nadir: new THREE.Vector3(),
  m: new THREE.Matrix4(),
};

/** Tilted orbit ring plus the wireframe satellite travelling along it. Lives inside the globe group. */
export default function Satellite() {
  const orbit = useRef<THREE.Group>(null);
  const sat = useRef<THREE.Group>(null);

  const { geos, mats, ring, ringMat } = useMemo(() => {
    const g = buildSatellite();
    const mk = (color: string) => new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0 });
    const pts: number[] = [];
    for (let i = 0; i < 160; i++) {
      const a = (i / 160) * Math.PI * 2;
      pts.push(Math.cos(a) * ORBIT_R, 0, Math.sin(a) * ORBIT_R);
    }
    return {
      geos: g,
      mats: { white: mk('#ffffff'), optical: mk('#39a7ff'), sar: mk('#f4b740') },
      ring: toGeometry(pts),
      ringMat: new THREE.LineBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0 }),
    };
  }, []);

  useEffect(() => () => {
    Object.values(geos).forEach((g) => g.dispose());
    Object.values(mats).forEach((m) => m.dispose());
    ring.dispose();
    ringMat.dispose();
  }, [geos, mats, ring, ringMat]);

  useFrame(() => {
    const o = orbit.current, s = sat.current;
    if (!o || !s) return;
    const vis = live.satVis * live.intro;
    o.visible = vis > 0.01;
    if (!o.visible) return;

    const phase = live.time * 0.18 + live.satPhase;
    const c = Math.cos(phase), sn = Math.sin(phase);
    tmp.pos.set(c * ORBIT_R, 0, sn * ORBIT_R);
    tmp.tan.set(-sn, 0, c);
    tmp.rad.set(c, 0, sn);
    tmp.nadir.copy(tmp.rad).negate();
    tmp.m.makeBasis(tmp.tan, tmp.up, tmp.nadir);
    s.position.copy(tmp.pos);
    s.quaternion.setFromRotationMatrix(tmp.m);
    s.scale.setScalar(SAT_SCALE * (0.5 + 0.5 * vis));

    o.rotation.set(0.9, 0, 0.35);
    mats.white.opacity = 0.85 * vis;
    mats.optical.opacity = vis;
    mats.sar.opacity = vis;
    ringMat.opacity = 0.16 * vis;
  });

  return (
    <group ref={orbit}>
      <lineLoop geometry={ring} material={ringMat} />
      <group ref={sat}>
        <lineSegments geometry={geos.white} material={mats.white} />
        <lineSegments geometry={geos.optical} material={mats.optical} />
        <lineSegments geometry={geos.sar} material={mats.sar} />
      </group>
    </group>
  );
}
