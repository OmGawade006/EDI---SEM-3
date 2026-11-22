/**
 * Generated stand-in imagery for when the backend is unreachable. The same underlying landscape is
 * rendered two ways (SAR-like speckle in amber, optical-like smooth tone in blue) so the wipe still
 * reads. It is a pattern, never data; the UI labels it as such.
 */
const cache = new Map<string, string>();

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

export function patternDataUrl(kind: 'sar' | 'optical', size = 120): string {
  const hit = cache.get(kind);
  if (hit) return hit;
  if (typeof document === 'undefined') return '';
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  // Shared base field: coarse random lattice, smoothly interpolated, two octaves.
  const rnd = mulberry32(5);
  const lat = 9;
  const grid = Array.from({ length: (lat + 1) * (lat + 1) }, () => rnd());
  const at = (x: number, y: number) => grid[y * (lat + 1) + x];
  const sm = (t: number) => t * t * (3 - 2 * t);
  const base = (u: number, v: number) => {
    const x = u * lat, y = v * lat;
    const xi = Math.min(lat - 1, Math.floor(x)), yi = Math.min(lat - 1, Math.floor(y));
    const fx = sm(x - xi), fy = sm(y - yi);
    const a = at(xi, yi) * (1 - fx) + at(xi + 1, yi) * fx;
    const b = at(xi, yi + 1) * (1 - fx) + at(xi + 1, yi + 1) * fx;
    return a * (1 - fy) + b * fy;
  };
  const field = (px: number, py: number) => {
    const u = px / size, v = py / size;
    return 0.7 * base(u, v) + 0.3 * base((u * 2.3) % 1, (v * 2.3) % 1);
  };

  const img = ctx.createImageData(size, size);
  const speck = mulberry32(kind === 'sar' ? 11 : 23);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const f = field(x, y);
      let r: number, g: number, b: number;
      if (kind === 'sar') {
        const gx = field(Math.min(size - 1, x + 1), y) - field(Math.max(0, x - 1), y);
        const gy = field(x, Math.min(size - 1, y + 1)) - field(x, Math.max(0, y - 1));
        const structure = Math.min(1, 0.25 + f * 0.5 + Math.hypot(gx, gy) * 6);
        const noise = -Math.log(Math.max(1e-3, speck())) * 0.55; // exponential speckle
        const v = Math.min(1, structure * noise * 0.9);
        r = 244 * v; g = 183 * v; b = 64 * v;
      } else {
        const v = 0.08 + 0.92 * f;
        r = 10 + (57 - 10) * v; g = 22 + (167 - 22) * v; b = 40 + (255 - 40) * v;
        const j = 0.96 + speck() * 0.08;
        r *= j; g *= j; b *= j;
      }
      const i = (y * size + x) * 4;
      img.data[i] = r; img.data[i + 1] = g; img.data[i + 2] = b; img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const url = canvas.toDataURL('image/png');
  cache.set(kind, url);
  return url;
}
