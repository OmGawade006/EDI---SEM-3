/**
 * GLSL for the dot-matrix globe. Kept as TS strings (no glsl loader dependency).
 * Colour output goes through three's <colorspace_fragment> so it matches the renderer output space.
 */

/** Points: world-space facing + fresnel, back hemisphere dimmed, perspective-sized round dots. */
export const dotsVertex = /* glsl */ `
uniform float uTime;
uniform float uPx;
uniform float uSize;
uniform float uRef;
attribute float aSize;
attribute float aLand;
attribute float aSeed;
varying float vFres;
varying float vAlpha;
varying float vLand;

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vec3 n = normalize(mat3(modelMatrix) * position);
  vec3 v = normalize(cameraPosition - wp.xyz);
  float facing = dot(n, v);
  vFres = pow(1.0 - clamp(facing, 0.0, 1.0), 2.4);
  vAlpha = mix(0.07, 1.0, smoothstep(-0.3, 0.3, facing));
  vLand = aLand;

  vec4 mv = viewMatrix * wp;
  gl_Position = projectionMatrix * mv;
  float tw = 0.88 + 0.12 * sin(uTime * 1.1 + aSeed * 60.0);
  gl_PointSize = max(1.0, uSize * uPx * aSize * tw * (uRef / -mv.z));
}
`;

export const dotsFragment = /* glsl */ `
uniform vec3 uColor;
uniform vec3 uRimColor;
uniform float uOpacity;
uniform float uRim;
varying float vFres;
varying float vAlpha;
varying float vLand;

void main() {
  vec2 c = gl_PointCoord - 0.5;
  float d = length(c);
  if (d > 0.5) discard;
  float disc = smoothstep(0.5, 0.28, d);
  vec3 col = mix(uColor, uRimColor, clamp(vFres * uRim * 1.5, 0.0, 1.0));
  float a = disc * vAlpha * uOpacity * (0.26 + 0.74 * vLand + vFres * uRim * 0.5);
  gl_FragColor = vec4(col, clamp(a, 0.0, 1.0));
  #include <colorspace_fragment>
}
`;

/** Rim shell: fresnel only, additive, hugs the silhouette. */
export const rimVertex = /* glsl */ `
varying vec3 vN;
varying vec3 vV;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vN = normalize(mat3(modelMatrix) * normal);
  vV = normalize(cameraPosition - wp.xyz);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const rimFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uOpacity;
uniform float uRim;
varying vec3 vN;
varying vec3 vV;
void main() {
  float f = pow(1.0 - clamp(dot(normalize(vN), normalize(vV)), 0.0, 1.0), 3.4);
  float a = f * uRim * uOpacity * 0.5;
  gl_FragColor = vec4(uColor, clamp(a, 0.0, 1.0));
  #include <colorspace_fragment>
}
`;

/** Patch plane: preview texture with a vertical scan reveal and a faint measurement grid. */
export const planeVertex = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const planeFragment = /* glsl */ `
uniform sampler2D uTex;
uniform vec3 uTone;
uniform float uReveal;
uniform float uOpacity;
varying vec2 vUv;
void main() {
  vec4 tex = texture2D(uTex, vUv);
  float edge = uReveal * 1.04;
  float vis = 1.0 - smoothstep(edge - 0.03, edge, vUv.y);
  float scan = exp(-abs(vUv.y - edge) * 70.0) * step(0.002, uReveal) * (1.0 - step(0.995, uReveal));
  vec2 cell = fract(vUv * 8.0);
  float lines = max(1.0 - smoothstep(0.0, 0.015, cell.x), 1.0 - smoothstep(0.0, 0.015, cell.y));
  vec3 col = tex.rgb * 0.92 + uTone * lines * 0.12 + uTone * scan * 0.9;
  float a = (vis * 0.94 + scan * 0.6) * uOpacity;
  gl_FragColor = vec4(col, clamp(a, 0.0, 1.0));
  #include <colorspace_fragment>
}
`;
