/* Interactive pixel-art valley for the home hero.
 * A vanilla WebGL2 port of the Inkvale PixelScene (hero variant): click the
 * valley to launch a dithered shockwave that advances day -> dusk -> night,
 * the pointer sharpens pixel cells, butterflies and a giant wordmark animate,
 * and the intro refines 32 -> 16 -> 8 -> 4 px blocks from the bottom up.
 * Palettes are read from the --g-dither-* custom properties in valley.css. */
(function () {
  "use strict";

const SCENE_HOURS = ["day", "dusk", "night"];

const INK_TOKENS = ["--g-dither-day", "--g-dither-dusk", "--g-dither-night"];
const FLY_COUNT = 7;
const WAVE_COUNT = 3;

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);

const VERT = `#version 300 es
in vec2 a;
void main() { gl_Position = vec4(a, 0.0, 1.0); }`;

const FRAG = `#version 300 es
precision highp float;
precision highp int;

uniform vec2 uRes;
uniform float uTime;
uniform float uIn;
uniform float uCell;
uniform float uFull;
uniform vec4 uWordRect;
uniform vec2 uWordFade;
uniform vec2 uLook;
uniform int uHour;
uniform int uWaveCount;
uniform vec4 uWaves[${WAVE_COUNT}];
uniform vec4 uFlies[${FLY_COUNT}];
uniform sampler2D uWord, uField, uInks;
out vec4 frag;

float hash(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
             mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p = p * 2.02 + vec2(17.3, 9.1);
    a *= 0.5;
  }
  return v;
}
float bayer2(vec2 a) { a = floor(a); return fract(a.x / 2.0 + a.y * a.y * 0.75); }
float bayer4(vec2 a) { return bayer2(0.5 * a) * 0.25 + bayer2(a); }
float bayer8(vec2 a) { return bayer4(0.5 * a) * 0.25 + bayer2(a) + 1.0 / 128.0; }

vec3 ink(int i, int hour) { return texelFetch(uInks, ivec2(i, hour), 0).rgb; }
float field(vec2 p) { return texture(uField, p / uRes).r; }

int dither(vec3 c, float b) {
  int first = 0;
  float best = 1e9;
  for (int i = 0; i < 16; i++) {
    vec3 d = c - ink(i, 0);
    float e = dot(d, d);
    if (e < best) { best = e; first = i; }
  }
  vec3 base = ink(first, 0);
  int second = first;
  float share = 0.0;
  for (int i = 0; i < 16; i++) {
    if (i == first) continue;
    vec3 axis = ink(i, 0) - base;
    float len = dot(axis, axis);
    float t = clamp(dot(c - base, axis) / len, 0.0, 0.5);
    vec3 d = c - (base + axis * t);
    float e = dot(d, d) + len * t * 0.06;
    if (e < best) { best = e; second = i; share = t; }
  }
  return b < share ? second : first;
}

int butterfly(vec2 d, float open, float heading) {
  float s = sin(heading), k = cos(heading);
  d = mat2(k, -s, s, k) * d / 10.0;
  if (abs(d.x) < 0.1 && abs(d.y) < 0.5) return 2;
  vec2 w = vec2(abs(d.x) / max(open, 0.08), d.y);
  vec2 hi = (w - vec2(0.56, -0.3)) / vec2(0.54, 0.46);
  vec2 lo = (w - vec2(0.4, 0.34)) / vec2(0.36, 0.34);
  return min(dot(hi, hi), dot(lo, lo)) < 1.0 ? 1 : 0;
}


// ---------------------------------------------------------------------------
// Landscape helpers (coordinates: xl = aspect-corrected x, y = 0 top .. 1 bottom)
// ---------------------------------------------------------------------------
float ridgeN(float x, float seed, float freq) {
  float a = fbm(vec2(x * freq + seed, seed * 1.37));
  float b = 1.0 - abs(2.0 * fbm(vec2(x * freq * 2.3 + seed * 2.0, seed + 7.0)) - 1.0);
  return clamp(a * 0.60 + b * 0.48, 0.0, 1.0);
}
float farTop(float x, float wl) { return wl - (0.10 + 0.34 * ridgeN(x, 11.0, 1.05)); }
float midTop(float x, float wl) { return wl - (0.065 + 0.255 * ridgeN(x, 23.0, 1.70)); }
float nearTop(float x, float wl) { return wl - (0.022 + 0.125 * ridgeN(x, 37.0, 2.60)); }

// Conifer silhouette: 1 when (xl, y) is inside a tree crown of this row.
float pineMask(float xl, float y, float freq, float seed, float baseY, float maxH, out float side) {
  float gx = xl * freq + seed;
  float id = floor(gx);
  float fx = fract(gx) - 0.5;
  side = fx;
  float r = hash(vec2(id, seed * 3.1 + 1.0));
  float h = maxH * (0.45 + 0.55 * r);
  float w = 0.34 + 0.12 * hash(vec2(id, 9.7));
  float shape = 1.0 - abs(fx) / w;
  if (shape <= 0.0) return 0.0;
  float top = baseY - h * pow(shape, 0.85);
  return (y > top && y < baseY) ? 1.0 : 0.0;
}

vec3 skyGradient(float vy, float wl) {
  vec3 zen = vec3(0.34, 0.53, 0.80);
  vec3 mid = vec3(0.55, 0.71, 0.90);
  vec3 warm = vec3(1.00, 0.88, 0.71);
  vec3 c = mix(warm, mid, smoothstep(wl - 0.34, wl - 0.16, vy));
  return mix(c, zen, smoothstep(wl - 0.16, 0.02, vy));
}

// Continuous landscape colour (alpha = 1 where land covers the sky).
vec4 terrainAt(float vy, float xl, float wl) {
  if (vy >= wl) return vec4(0.0);

  float fa = farTop(xl, wl);
  float midY = midTop(xl, wl);
  float nearY = nearTop(xl, wl);

  if (vy > nearY) {
    // ---- grassy near hills ----
    float n = fbm(vec2(xl * 5.0 + 3.0, vy * 11.0));
    vec3 hill = mix(vec3(0.23, 0.37, 0.33), vec3(0.10, 0.22, 0.27), smoothstep(nearY, wl, vy));
    hill = mix(hill, vec3(0.32, 0.47, 0.33), smoothstep(0.58, 0.86, n) * 0.5);
    float sl = (nearTop(xl + 0.04, wl) - nearY) / 0.04;
    hill *= 0.82 + 0.36 * clamp(0.5 + sl * 1.5, 0.0, 1.0);
    vec3 col = hill;

    // far pine row (smaller, hazier)
    float side;
    float fp = pineMask(xl, vy, 27.0, 5.0, wl - 0.028, 0.062, side);
    if (fp > 0.0) {
      vec3 pc = mix(vec3(0.14, 0.28, 0.31), vec3(0.31, 0.43, 0.35), clamp(side * 2.0 + 0.5, 0.0, 1.0) * 0.55);
      col = mix(col, pc, 0.93);
    }
    // near pine row (taller, darker, sunlit right flank)
    float np = pineMask(xl, vy, 18.0, 11.0, wl - 0.004, 0.092, side);
    if (np > 0.0) {
      vec3 pc = mix(vec3(0.07, 0.17, 0.19), vec3(0.25, 0.41, 0.29), clamp(side * 2.6 + 0.32, 0.0, 1.0) * 0.72);
      col = pc;
    }
    // reeds / grass along the waterline
    if (vy > wl - 0.024) {
      float g = noise(vec2(xl * 120.0, 2.0)) * 0.6 + noise(vec2(xl * 55.0, 9.0)) * 0.4;
      vec3 grass = mix(vec3(0.10, 0.22, 0.20), vec3(0.35, 0.49, 0.30), smoothstep(0.35, 0.8, g));
      col = mix(col, grass, smoothstep(wl - 0.024, wl - 0.007, vy) * 0.9);
    }
    return vec4(col, 1.0);
  }

  if (vy > midY) {
    // ---- middle range: violet-blue, lit from the upper right ----
    float sl = (midTop(xl + 0.04, wl) - midY) / 0.04;
    float lit = clamp(0.5 + sl * 1.6, 0.0, 1.0);
    vec3 c = mix(vec3(0.27, 0.31, 0.57), vec3(0.50, 0.52, 0.80), lit);
    float tex = fbm(vec2(xl * 10.0, vy * 26.0));
    c *= 0.86 + 0.28 * tex;
    c = mix(c, vec3(0.20, 0.26, 0.48), smoothstep(midY + 0.045, wl, vy) * 0.55);
    c = mix(c, vec3(0.60, 0.66, 0.88), 0.18);
    return vec4(c, 1.0);
  }

  if (vy > fa) {
    // ---- far alpine range: hazy blue rock with snow caps ----
    float sl = (farTop(xl + 0.04, wl) - fa) / 0.04;
    float lit = clamp(0.5 + sl * 1.8, 0.0, 1.0);
    vec3 rock = mix(vec3(0.39, 0.44, 0.73), vec3(0.64, 0.66, 0.90), lit);
    rock = mix(rock, vec3(0.56, 0.68, 0.90), 0.32); // atmospheric haze
    float alt = vy - fa;
    float sn = smoothstep(0.085, 0.024, alt + (fbm(vec2(xl * 13.0, vy * 9.0)) - 0.5) * 0.045);
    vec3 snow = mix(vec3(0.78, 0.82, 0.94), vec3(1.0, 0.98, 0.94), lit);
    return vec4(mix(rock, snow, sn * 0.88), 1.0);
  }

  return vec4(0.0);
}

void main() {
  vec2 p = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);

  // --- pixel size: intro arrives in 32 -> 16 -> 8 -> 4 (or 2 on mobile) CSS px
  //     blocks, then settles on the chunky pixel-art grid ---
  float block = uCell * 8.0;
  vec2 blockId = floor(p / block);
  float arrive = uIn * 1.9 - 0.75 * (1.0 - blockId.y * block / uRes.y) - 0.15 * hash(blockId);
  float cell = uCell * (arrive < 0.35 ? 8.0 : arrive < 0.6 ? 4.0 : arrive < 0.85 ? 2.0 : 1.0);
  if (arrive >= 0.85) {
    vec2 sub = floor(p / (uCell * 2.0));
    float focus = field((sub + 0.5) * uCell * 2.0) + (hash(sub) - 0.5) * 0.14;
    cell = focus > 0.5 ? 1.0 : focus > 0.2 ? max(1.0, uCell * 0.5) : uCell;
  }
  vec2 id = floor(p / cell);
  vec2 c = (id + 0.5) * cell;
  float b = bayer8(id);

  // --- footer variant: noisy cover dissolves from bottom to top (alpha) ---
  if (uFull < 0.5) {
    float edge = (noise(c / 190.0 + vec2(uTime * 0.03, 0.0)) * 0.55
                + noise(c / 76.0 - vec2(uTime * 0.045, 0.0)) * 0.30
                + noise(c / 24.0 + vec2(0.0, uTime * 0.06)) * 0.15 - 0.5) * 0.28;
    float topFade = smoothstep(0.0, 0.13, c.y / uRes.y);
    float cover = smoothstep(0.02, 0.42, c.y / uRes.y + edge) * topFade;
    if (min(cover, arrive * 1.5) < b) { frag = vec4(0.0); return; }
  }

  // --- click waves: per-pixel hour inside radius, glow ring, refraction ---
  int hour = uHour;
  float ring = 0.0;
  vec2 q = c;
  for (int i = 0; i < ${WAVE_COUNT}; i++) {
    if (i >= uWaveCount) break;
    vec2 away = c - uWaves[i].xy;
    float dist = length(away);
    float d = dist - uWaves[i].z;
    if (d + b * 70.0 < 0.0) hour = int(uWaves[i].w);
    float r = exp(-d * d / 2600.0);
    ring = max(ring, r);
    q -= away / max(dist, 1.0) * r * 16.0;
  }

  // --- valley scene at the (refracted) position q ---
  float wl = 0.68;
  vec2 v = q / uRes;
  float asp = uRes.x / uRes.y;
  vec2 a = vec2(v.x * asp, v.y);

  vec2 lookPx = uLook * (uFull > 0.5 ? vec2(10.0, 5.0) : vec2(5.0, 2.5));
  float lean = field(q + vec2(24.0, 0.0)) - field(q - vec2(24.0, 0.0));
  float nearW = smoothstep(0.45, 1.0, v.y);
  float sway = sin(uTime * 1.5 + v.x * 20.0 + v.y * 8.0) * 0.003 + lean * 0.022;
  float xl = (v.x + sway * nearW) * asp;
  vec2 sunPos = vec2(asp * 0.80, 0.17) - lookPx / uRes.y * vec2(1.0, 0.7);

  vec3 col;
  float farMain = farTop(xl, wl);

  if (v.y >= wl) {
    // ---------------- lake: mirrored landscape + ripples + glitter ----------------
    float depth = clamp((v.y - wl) / (1.0 - wl), 0.0, 1.0);
    float flow = fbm(vec2(v.x * asp * 3.0, v.y * 9.0 - uTime * 0.12));
    float rip = 0.6 * sin((v.y - wl) * 150.0 + uTime * 1.9 + flow * 6.0)
              + 0.4 * sin((v.y - wl) * 330.0 - uTime * 2.5 + flow * 9.0);
    float wob = rip * (0.006 + 0.012 * depth);
    float ry = wl - (v.y - wl) * 0.92 + wob;
    float xr = (v.x + wob * 0.6 + sway * 0.3) * asp;

    vec4 reflLand = terrainAt(ry, xr, wl);
    vec3 refl = mix(skyGradient(ry, wl), reflLand.rgb, reflLand.a);
    refl = mix(refl, skyGradient(ry, wl) * 0.92 + 0.03, 0.16 * depth);

    vec3 deep = mix(vec3(0.28, 0.42, 0.68), vec3(0.13, 0.24, 0.46), smoothstep(0.0, 0.95, depth));
    float fres = mix(0.80, 0.36, smoothstep(0.0, 0.85, depth));
    vec3 wcol = mix(deep, refl, fres);
    wcol = mix(wcol, wcol * 1.08 + 0.025, smoothstep(0.55, 0.95, rip) * 0.24);

    // sun glitter path: broken into short shimmering dashes, wider near the viewer
    float colW = 0.016 + 0.20 * depth;
    float under = exp(-pow((a.x - sunPos.x + wob * 0.8) / colW, 2.0));
    float sp = sin(v.y * 520.0 - uTime * 2.6 + flow * 7.0)
             * noise(vec2(v.x * asp * 54.0 + flow * 5.0, v.y * 26.0 - uTime * 0.6));
    float sparkle = smoothstep(0.32, 0.72, sp) * (1.0 - smoothstep(0.76, 1.0, depth));
    float glint = under * sparkle * smoothstep(0.02, 0.20, depth);
    wcol = mix(wcol, vec3(1.0, 0.95, 0.82), clamp(glint * 1.25, 0.0, 1.0));

    // wet shoreline / foam
    float foam = smoothstep(0.035, 0.0, depth);
    wcol = mix(wcol, vec3(0.88, 0.92, 0.94), foam * (0.22 + 0.34 * noise(vec2(v.x * asp * 36.0, 2.0))));

    // foreground bank with grass blades for depth
    float bankY = 0.962 + 0.018 * noise(vec2(v.x * asp * 14.0, 7.0));
    if (v.y > bankY) {
      float blade = noise(vec2(v.x * asp * 90.0, 1.0));
      wcol = mix(vec3(0.07, 0.15, 0.17), vec3(0.17, 0.31, 0.26), smoothstep(0.4, 0.85, blade));
    }
    col = wcol;
  } else {
    // ---------------- sky: gradient, clouds, cirrus, sun, land ----------------
    col = skyGradient(v.y, wl);

    float sy = v.y - lookPx.y / uRes.y * 0.25;
    float c1 = fbm(vec2((v.x * asp + lookPx.x / uRes.y * 0.35) * 2.2 + uTime * 0.013, sy * 4.4 + 1.4));
    float c2 = fbm(vec2(v.x * asp * 3.4 - uTime * 0.009, sy * 6.6 + 5.2));
    float band = smoothstep(0.18, 0.30, v.y) * (1.0 - smoothstep(wl - 0.13, wl - 0.02, v.y));
    float cover = smoothstep(0.50, 0.68, c1 * 0.66 + c2 * 0.34 + 0.04) * band;
    float lit = smoothstep(0.46, 0.86, c2 + (0.42 - v.y) * 0.35);
    vec3 cloudCol = mix(vec3(0.70, 0.63, 0.80), vec3(0.97, 0.86, 0.70), lit);
    float warmRim = exp(-length(a - sunPos) * 3.2);
    cloudCol = mix(cloudCol, vec3(1.0, 0.88, 0.72), warmRim * 0.4 * lit);
    col = mix(col, cloudCol, cover * 0.5);

    // thin high cirrus
    float ci = smoothstep(0.55, 0.75, fbm(vec2((v.x * asp + uTime * 0.004) * 1.8, sy * 18.0 + 3.0)));
    ci *= (1.0 - smoothstep(0.50, 0.62, v.y)) * smoothstep(0.03, 0.14, v.y);
    col = mix(col, vec3(0.95, 0.93, 0.97), ci * 0.32);

    // sun disc, halo and soft rays
    float sunDist = length(a - sunPos);
    float disc = 1.0 - smoothstep(0.024, 0.032, sunDist);
    float halo = exp(-sunDist * sunDist / 0.055);
    float wide = exp(-sunDist * 3.2) * 0.25;
    float ang = atan(a.y - sunPos.y, a.x - sunPos.x);
    float rays = smoothstep(0.55, 0.95, 0.5 + 0.5 * sin(ang * 13.0 + 0.9)) * exp(-sunDist * 4.2) * 0.22;
    col = mix(col, vec3(1.0, 0.90, 0.72), clamp(halo * 0.38 + wide * 0.5 + rays, 0.0, 0.8));
    col = mix(col, vec3(1.0, 0.97, 0.90), disc);

    // warm horizon haze
    col = mix(col, vec3(1.0, 0.90, 0.76), exp(-(wl - v.y) * 11.0) * 0.22);

    // a few distinct cumulus puffs drifting across the sky
    for (int i = 0; i < 3; i++) {
      float fi = float(i);
      float cspd = 0.006 + 0.002 * fi;
      float cx = mod(uTime * cspd + 0.36 * fi + 0.18, asp + 0.9) - 0.45;
      float cy = 0.11 + 0.06 * fi + 0.006 * sin(uTime * 0.3 + fi * 1.4);
      float cs = 0.038 + 0.011 * fi;
      vec2 q = (a - vec2(cx, cy)) / cs;
      if (abs(q.x) < 1.9 && q.y > -1.15 && q.y < 0.9) {
        float d = length(q / vec2(1.6, 0.58));
        d = min(d, length((q - vec2(-0.78, 0.0)) / vec2(0.64, 0.48)));
        d = min(d, length((q - vec2(-0.28, -0.24)) / vec2(0.62, 0.6)));
        d = min(d, length((q - vec2(0.32, -0.3)) / vec2(0.68, 0.62)));
        d = min(d, length((q - vec2(0.84, -0.02)) / vec2(0.58, 0.44)));
        d = min(d, length((q - vec2(0.02, -0.02)) / vec2(0.8, 0.5)));
        float base = q.y - (0.26 + 0.05 * sin(q.x * 4.0 + fi));
        float shape = max(d - 1.0, base);
        float alpha = 1.0 - smoothstep(-0.08, 0.08, shape);
        float lit = clamp(0.6 + (0.16 - q.y) * 0.85 + 0.09 * q.x / 1.6, 0.0, 1.0);
        vec3 cc = mix(vec3(0.63, 0.65, 0.84), vec3(1.0, 0.98, 0.93), lit);
        col = mix(col, cc, alpha * 0.85);
      }
    }

    // land overlay (ridges, snow, pines, reeds)
    vec4 land = terrainAt(v.y, xl, wl);
    col = mix(col, land.rgb, land.a);
  }

  int forced = -1;
  int forcedHour = hour;

  // twinkling stars at night (only over the sky)
  if (hour == 2 && v.y < farMain + 0.02 && col.b > col.r + 0.02 && col.r < 0.68) {
    vec2 starId = floor(c / uCell);
    float s = hash(starId + 7.0);
    float starThresh = mix(0.9955, 0.9885, smoothstep(0.42, 0.04, v.y));
    if (s > starThresh && sin(uTime * (1.0 + s * 900.0 - 895.0) + s * 4000.0) > -0.5) forced = 15;
  }

  // giant wordmark: white ink row (3), shadow in ink 4, bottom fade band
  vec2 wuv = (q - uWordRect.xy) / uWordRect.zw;
  vec2 woff = vec2(-7.0, -9.0) / uWordRect.zw;
  vec2 suv = wuv + woff;
  float inWord = step(0.0, wuv.x) * step(wuv.x, 1.0) * step(0.0, wuv.y) * step(wuv.y, 1.0);
  float inShade = step(0.0, suv.x) * step(suv.x, 1.0) * step(0.0, suv.y) * step(suv.y, 1.0);
  float mark = inWord > 0.5 ? texture(uWord, wuv).a : 0.0;
  float shade = inShade > 0.5 ? texture(uWord, suv).a : 0.0;
  float body = 1.0 - 0.9 * smoothstep(0.72, 0.95, uIn) * smoothstep(uWordFade.x, uWordFade.y, q.y);
  col = mix(col, ink(4, 0), shade * 0.65 * body);
  if (mark > 0.5 && b < body) {
    forced = 15;
    forcedHour = 3;
  }

  // butterflies (day-palette colours so they stay vivid at night, glow halo)
  for (int i = 0; i < ${FLY_COUNT}; i++) {
    vec2 fd = c - uFlies[i].xy;
    if (dot(fd, fd) > 1700.0) continue;
    int hit = butterfly(fd, uFlies[i].z, uFlies[i].w);
    if (hit > 0) {
      forced = hit == 2 ? 0 : (i % 3 == 0 ? 11 : i % 3 == 1 ? 14 : 12);
      forcedHour = 0;
    } else if (hour == 2 && b < 0.5 * exp(-dot(fd, fd) / 260.0)) {
      forced = 14;
      forcedHour = 0;
    }
  }

  // shockwave ring highlight
  if (forced < 0 && b < ring * 0.4) forced = 15;

  int inkIdx = forced >= 0 ? forced : dither(col, b);
  vec3 rgb = ink(inkIdx, forcedHour);
  frag = vec4(rgb, 1.0);
}`;

function readInks(el) {
  const data = new Uint8Array(16 * 4 * 4).fill(255);
  const cs = getComputedStyle(el);
  INK_TOKENS.forEach((token, row) => {
    const matches = (cs.getPropertyValue(token).match(/#[0-9a-f]{6}/gi) || []).slice(0, 16);
    matches.forEach((hex, i) => {
      const n = parseInt(hex.slice(1), 16);
      data.set([(n >> 16) & 255, (n >> 8) & 255, n & 255, 255], (row * 16 + i) * 4);
    });
  });
  return data;
}

function createProgram(gl) {
  const program = gl.createProgram();
  for (const [type, src] of [
    [gl.VERTEX_SHADER, VERT],
    [gl.FRAGMENT_SHADER, FRAG],
  ]) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error(`shader compile failed: ${log}`);
    }
    gl.attachShader(program, sh);
    gl.deleteShader(sh);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`program link failed: ${gl.getProgramInfoLog(program)}`);
  }
  return program;
}

  const HOUR_LABELS = {
    zh: { day: "\u767d\u5929", dusk: "\u9ec4\u660f", night: "\u591c\u665a" },
    en: { day: "Day", dusk: "Dusk", night: "Night" },
  };

  // The terminal entrance overlay covers the hero on first visit; start the
  // valley intro the moment the page is revealed so both animations read as one.
  function whenRevealed(cb) {
    const root = document.documentElement;
    const ready = () => !root.classList.contains("entrance-active") || root.classList.contains("entrance-revealing");
    if (ready()) {
      requestAnimationFrame(cb);
      return;
    }
    const obs = new MutationObserver(() => {
      if (ready()) {
        obs.disconnect();
        requestAnimationFrame(cb);
      }
    });
    obs.observe(root, { attributes: true, attributeFilter: ["class"] });
  }

  function mount(hero) {
    const word = hero.hasAttribute("data-word") ? hero.getAttribute("data-word") || "" : "Lin";
    const canvas = hero.querySelector(".scene-canvas");
    if (!canvas) return;

    let hourIdx = 0;
    let waveSeq = 0;
    let engine = null;
    let fallbackHour = "day";
    let fallbackEl = null;

    const setHourUI = (id) => {
      hero.setAttribute("data-hour", id);
      const zh = hero.querySelector("[data-hour-zh]");
      const en = hero.querySelector("[data-hour-en]");
      if (zh) zh.textContent = HOUR_LABELS.zh[id] || "";
      if (en) en.textContent = HOUR_LABELS.en[id] || "";
    };
    const notifyHour = (id) => {
      if (SCENE_HOURS.indexOf(id) >= 0) setHourUI(id);
    };
    const becomeFallback = () => {
      canvas.style.display = "none";
      fallbackEl = document.createElement("div");
      fallbackEl.className = "scene-fallback hero-fallback-" + fallbackHour;
      fallbackEl.setAttribute("aria-hidden", "true");
      const span = document.createElement("span");
      span.textContent = word;
      fallbackEl.appendChild(span);
      hero.insertBefore(fallbackEl, hero.firstChild);
    };
    const setFallbackHour = (id) => {
      fallbackHour = id;
      if (fallbackEl) fallbackEl.className = "scene-fallback hero-fallback-" + id;
    };

    const cycle = (clientX, clientY) => {
      const next = (hourIdx + 1) % SCENE_HOURS.length;
      hourIdx = next;
      const id = SCENE_HOURS[next];
      const rect = hero.getBoundingClientRect();
      const w = rect.width || window.innerWidth;
      const h = rect.height || window.innerHeight;
      const rx = clientX - rect.left;
      const ry = clientY - rect.top;
      const reach = Math.hypot(Math.max(rx, w - rx), Math.max(ry, h - ry)) + 140;
      waveSeq += 1;
      notifyHour(id);
      if (engine) engine.turnTo(next, clientX, clientY);
      else setFallbackHour(id);
    };

    const initScene = () => {
    const container = hero;

    const HERO = true;
    // Preview helpers: ?hour=day|dusk|night starts in that palette;
    // ?intro=<ms> slows / speeds up the low-to-high resolution intro.
    let introMs = 2000;
    let introForced = false;
    let seenIntro = false;
    try {
      const qs = new URLSearchParams(window.location.search);
      const idx = SCENE_HOURS.indexOf(qs.get("hour"));
      if (idx >= 0) hourIdx = idx;
      const iv = Number(qs.get("intro"));
      if (qs.has("intro") && Number.isFinite(iv) && iv > 0) {
        introMs = clamp(iv, 300, 12000);
        introForced = true;
      }
      seenIntro = window.sessionStorage.getItem("lin-valley-intro") === "1";
    } catch {
      /* ignore */
    }
    const reduced =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    // The low-to-high resolution intro plays once per session; later page loads
    // show the finished valley straight away (?intro= still forces a replay).
    const skipIntro = !introForced && (reduced || seenIntro);

    let gl = null;
    try {
      gl = canvas.getContext("webgl2", { alpha: true, antialias: false, depth: false, powerPreference: "low-power" });
    } catch {
      gl = null;
    }

    let program = null;
    let buffer = null;
    let textures = [];
    if (gl) {
      try {
        program = createProgram(gl);
        buffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
        const loc = gl.getAttribLocation(program, "a");
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
        gl.useProgram(program);
      } catch (err) {
        console.warn("[scene] WebGL setup failed, using fallback", err);
        try {
          const lose = gl.getExtension("WEBGL_lose_context");
          if (lose) lose.loseContext();
        } catch {
          /* ignore */
        }
        canvas.style.display = "none";
        gl = null;
      }
    }
    if (!gl) {
      becomeFallback();
      return undefined;
    }

    const U = {};
    const u = (name) => {
      if (!(name in U)) U[name] = gl.getUniformLocation(program, name);
      return U[name];
    };
    const makeTexture = (uniform, unit, filter) => {
      const t = gl.createTexture();
      textures.push(t);
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.uniform1i(u(uniform), unit);
      return t;
    };
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    makeTexture("uWord", 0, gl.LINEAR);
    makeTexture("uField", 1, gl.LINEAR);
    const texInks = makeTexture("uInks", 2, gl.NEAREST);
    gl.activeTexture(gl.TEXTURE0 + 2);
    gl.bindTexture(gl.TEXTURE_2D, texInks);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 16, 4, 0, gl.RGBA, gl.UNSIGNED_BYTE, readInks(container));

    // ---------- state ----------
    let w = 1;
    let h = 1;
    let cellBase = 4;
    let running = false;
    let inView = true;
    let raf = 0;
    let last = 0;
    let time = 0;
    let introStart = performance.now();
    let introT = skipIntro ? 1 : 0;
    let hourNow = hourIdx;
    let disposed = false;

    // ---------- wordmark (2D canvas sampled by the shader) ----------
    const fontFamily = getComputedStyle(container).fontFamily || "serif";
    const wordCanvas = document.createElement("canvas");
    const wctx = wordCanvas.getContext("2d");
    let wordTop = 0;
    let wordH = 1;
    let baseY = 0;
    let fontSize = 40;
    let letters = [];
    let wordDirty = true;
    let metrics = null;

    const measureWord = () => {
      wctx.font = `900 100px ${fontFamily}`;
      const chars = [...word];
      const track = -0.055;
      const prefix = chars.map(
        (ch, i) => (wctx.measureText(word.slice(0, i + 1)).width - wctx.measureText(ch).width) / 100 + track * i
      );
      const letterW = chars.map((ch) => wctx.measureText(ch).width / 100);
      const full = wctx.measureText(word);
      const left = -full.actualBoundingBoxLeft / 100;
      const right = full.actualBoundingBoxRight / 100 + track * (chars.length - 1);
      const ra = Math.max(0.5, right - left);
      return { chars, prefix, letterW, left, ra };
    };

    const layoutWord = () => {
      if (!metrics) metrics = measureWord();
      const { chars, prefix, letterW, left, ra } = metrics;
      const maxW = w * (w < 600 ? 0.72 : 0.46);
      const maxH = h * (HERO ? 0.24 : 0.31);
      fontSize = Math.max(20, Math.min(maxW / ra, maxH));
      baseY = h * (HERO ? 0.80 : 0.60);
      const startX = (w - ra * fontSize) / 2 - left * fontSize;
      wordTop = Math.floor(baseY - fontSize * 1.05);
      wordH = Math.ceil(fontSize * 1.35);
      wordCanvas.width = w;
      wordCanvas.height = wordH;
      if (letters.length !== chars.length) {
        letters = chars.map((ch) => ({ char: ch, x: 0, mid: 0, y: skipIntro ? 0 : 1.0, v: 0 }));
      }
      letters.forEach((L, i) => {
        L.x = startX + prefix[i] * fontSize;
        L.mid = L.x + (letterW[i] * fontSize) / 2;
      });
      wordDirty = true;
    };

    const drawWord = () => {
      if (!wordDirty) return;
      wctx.setTransform(1, 0, 0, 1, 0, 0);
      wctx.clearRect(0, 0, wordCanvas.width, wordCanvas.height);
      wctx.font = `900 ${fontSize}px ${fontFamily}`;
      wctx.textBaseline = "alphabetic";
      wctx.fillStyle = "#ffffff";
      for (const L of letters) wctx.fillText(L.char, L.x, baseY - wordTop + L.y * fontSize);
      gl.activeTexture(gl.TEXTURE0 + 0);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, wordCanvas);
      wordDirty = false;
    };

    // ---------- pointer focus field (16px grid, R8 texture) ----------
    let fCols = 1;
    let fRows = 1;
    let fieldArr = new Float32Array(1);
    let fieldBytes = new Uint8Array(1);

    const makeField = () => {
      fCols = Math.max(1, Math.ceil(w / 16));
      fRows = Math.max(1, Math.ceil(h / 16));
      fieldArr = new Float32Array(fCols * fRows);
      fieldBytes = new Uint8Array(fCols * fRows);
      gl.activeTexture(gl.TEXTURE0 + 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, fCols, fRows, 0, gl.RED, gl.UNSIGNED_BYTE, fieldBytes);
    };

    const stamp = (x, y) => {
      const radius = w < 600 ? 80 : 130;
      const cx = x / 16;
      const cy = y / 16;
      const rc = radius / 16;
      const x0 = Math.max(0, Math.floor(cx - rc));
      const x1 = Math.min(fCols - 1, Math.floor(cx + rc));
      const y0 = Math.max(0, Math.floor(cy - rc));
      const y1 = Math.min(fRows - 1, Math.floor(cy + rc));
      for (let yy = y0; yy <= y1; yy++) {
        for (let xx = x0; xx <= x1; xx++) {
          const d = Math.hypot((xx + 0.5 - cx) * 16, (yy + 0.5 - cy) * 16) / radius;
          const g = 1 - d;
          if (g > 0) {
            const s = g * g * (3 - 2 * g);
            const idx = yy * fCols + xx;
            if (s > fieldArr[idx]) fieldArr[idx] = s;
          }
        }
      }
    };

    // ---------- butterflies ----------
    const flies = Array.from({ length: FLY_COUNT }, (_, i) => ({
      x: 0,
      y: 0,
      vx: 0,
      vy: 0,
      seed: i * 2.4 + 0.7,
      placed: false,
    }));
    const flyArr = new Float32Array(FLY_COUNT * 4);
    const band = { top: 0, bottom: 1 };

    const placeFlies = () => {
      band.top = h * (HERO ? 0.14 : 0.1);
      band.bottom = h * (HERO ? 0.86 : 0.62);
      flies.forEach((f, i) => {
        if (!f.placed) {
          f.placed = true;
          f.x = w * (0.12 + 0.76 * ((i * 0.618) % 1));
          f.y = band.top + (band.bottom - band.top) * ((i * 0.37) % 1);
        }
      });
    };

    // ---------- pointer + waves ----------
    const K = { x: 0, y: 0, px: 0, py: 0, inside: false };
    const look = { x: 0, y: 0 };
    let waves = [];
    const waveArr = new Float32Array(WAVE_COUNT * 4);

    const turnTo = (idx, clientX, clientY) => {
      if (reduced) {
        hourNow = idx;
        draw(performance.now());
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      if (waves.length === WAVE_COUNT) hourNow = waves.shift().hour;
      waves = [
        ...waves,
        {
          x,
          y,
          hour: idx,
          r: 0,
          start: performance.now(),
          reach: Math.hypot(Math.max(x, w - x), Math.max(y, h - y)) + 140,
        },
      ];
    };

    const updateLetters = (dt) => {
      for (let i = 0; i < letters.length; i++) {
        const L = letters[i];
        let target = introT > 0.3 + i * 0.045 ? 0 : 1.0;
        if (target === 0 && K.inside) {
          const tx = (K.x - L.mid) / (fontSize * 0.5);
          const ty = (K.y - (baseY - fontSize * 0.25)) / (fontSize * 0.7);
          target = -0.13 * Math.exp(-tx * tx - ty * ty);
        }
        for (const wv of waves) {
          const d = Math.hypot(L.mid - wv.x, baseY - wv.y) - wv.r;
          if (Math.abs(d) < 60) target -= 0.12;
        }
        L.v += ((target - L.y) * 130 - L.v * 15) * dt;
        L.y += L.v * dt;
        if (Math.abs(L.v) > 0.002 || Math.abs(target - L.y) > 0.0005) wordDirty = true;
      }
    };

    const updateFlies = (dt) => {
      const mid = (band.top + band.bottom) / 2;
      flies.forEach((f, i) => {
        const ph = time * 0.5 + f.seed * 3;
        let tx = w * (0.5 + 0.42 * Math.sin(ph * 0.31 + f.seed));
        let ty = mid + (band.bottom - band.top) * 0.42 * Math.sin(ph * 0.47 + f.seed * 2);
        let rate = 0.5;
        if (K.inside && i % 2 === 0) {
          const rad = 46 + i * 9;
          tx = K.x + Math.cos(ph * 2.2 + i) * rad;
          ty = K.y + Math.sin(ph * 2.7 + i) * rad * 0.7;
          rate = 2.4;
        }
        for (const wv of waves) {
          const dx = f.x - wv.x;
          const dy = f.y - wv.y;
          const dist = Math.hypot(dx, dy) || 1;
          if (Math.abs(dist - wv.r) < 70) {
            f.vx += (dx / dist) * 1400 * dt;
            f.vy += (dy / dist) * 1400 * dt;
          }
        }
        f.vx += ((tx - f.x) * rate - f.vx * 1.8) * dt;
        f.vy += ((ty - f.y) * rate - f.vy * 1.8 + Math.sin(time * 7 + f.seed) * 60) * dt;
        f.x += f.vx * dt;
        f.y = clamp(f.y + f.vy * dt, band.top - 40, band.bottom + 40);
      });
    };

    const packFlies = () => {
      flies.forEach((f, i) => {
        const open = 0.25 + 0.75 * Math.abs(Math.sin(time * (7 + (i % 3)) + f.seed));
        const heading = clamp(f.vx / 220, -0.7, 0.7) + 0.25 * Math.sin(f.seed);
        flyArr.set([f.x, f.y, open, heading], i * 4);
      });
    };

    const draw = (now) => {
      drawWord();
      for (let i = 0; i < fieldArr.length; i++) fieldBytes[i] = Math.min(255, Math.round(fieldArr[i] * 255));
      gl.activeTexture(gl.TEXTURE0 + 1);
      gl.bindTexture(gl.TEXTURE_2D, textures[1]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, fCols, fRows, 0, gl.RED, gl.UNSIGNED_BYTE, fieldBytes);
      packFlies();
      waves.forEach((wv, i) => waveArr.set([wv.x, wv.y, wv.r, wv.hour], i * 4));
      gl.uniform2f(u("uRes"), w, h);
      gl.uniform1f(u("uTime"), time);
      gl.uniform1f(u("uIn"), skipIntro ? 1 : introT);
      gl.uniform1f(u("uCell"), cellBase);
      gl.uniform1f(u("uFull"), HERO ? 1 : 0);
      gl.uniform4f(u("uWordRect"), 0, wordTop, w, wordH);
      gl.uniform2f(u("uWordFade"), baseY - fontSize * 0.16, baseY + fontSize * 0.03);
      gl.uniform2f(u("uLook"), look.x, look.y);
      gl.uniform1i(u("uHour"), hourNow);
      gl.uniform1i(u("uWaveCount"), waves.length);
      gl.uniform4fv(u("uWaves[0]"), waveArr);
      gl.uniform4fv(u("uFlies[0]"), flyArr);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };

    const frame = (now) => {
      if (!running) return;
      raf = requestAnimationFrame(frame);
      const dt = Math.min(0.033, (now - last) / 1000 || 0);
      last = now;
      time += dt;
      if (introT < 1) introT = Math.min(1, (now - introStart) / introMs);
      waves.forEach((wv) => {
        wv.r = easeOutCubic(clamp01((now - wv.start) / 1700)) * wv.reach;
      });
      while (waves.length && waves[0].r >= waves[0].reach) hourNow = waves.shift().hour;
      const k = 1 - Math.exp(-dt * 4);
      look.x += ((K.inside ? (K.x / w) * 2 - 1 : 0) - look.x) * k;
      look.y += ((K.inside ? (K.y / h) * 2 - 1 : 0) - look.y) * k;
      const decay = Math.exp(-dt / 0.55);
      for (let i = 0; i < fieldArr.length; i++) fieldArr[i] *= decay;
      if (K.inside) {
        const steps = Math.max(1, Math.ceil(Math.hypot(K.x - K.px, K.y - K.py) / 40));
        for (let s = 1; s <= steps; s++) {
          stamp(K.px + ((K.x - K.px) * s) / steps, K.py + ((K.y - K.py) * s) / steps);
        }
        K.px = K.x;
        K.py = K.y;
      }
      updateLetters(dt);
      updateFlies(dt);
      draw(now);
    };

    const start = () => {
      if (running || reduced || !inView || document.hidden) return;
      running = true;
      last = performance.now();
      raf = requestAnimationFrame(frame);
    };
    const stop = () => {
      running = false;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
    };

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      w = Math.max(1, Math.round(rect.width));
      h = Math.max(1, Math.round(rect.height));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      cellBase = w < 600 ? 2 : 4;
      makeField();
      placeFlies();
      layoutWord();
    };

    const track = (e) => {
      const rect = canvas.getBoundingClientRect();
      K.x = e.clientX - rect.left;
      K.y = e.clientY - rect.top;
      if (!K.inside) {
        K.px = K.x;
        K.py = K.y;
        K.inside = true;
      }
    };
    const leave = () => {
      K.inside = false;
    };
    const lift = (e) => {
      if (e.pointerType !== "mouse") leave();
    };

    if (!reduced) {
      if (HERO) {
        window.addEventListener("pointermove", track, { passive: true });
        window.addEventListener("pointerdown", track, { passive: true });
        document.documentElement.addEventListener("pointerleave", leave);
        window.addEventListener("pointercancel", leave);
        window.addEventListener("pointerup", lift);
      } else {
        container.addEventListener("pointermove", track, { passive: true });
        container.addEventListener("pointerdown", track, { passive: true });
        container.addEventListener("pointerleave", leave);
        container.addEventListener("pointercancel", leave);
        container.addEventListener("pointerup", lift);
      }
    }

    const ro = new ResizeObserver(() => {
      resize();
      draw(performance.now());
    });
    ro.observe(canvas);
    const io = new IntersectionObserver(
      ([entry]) => {
        inView = entry.isIntersecting;
        if (inView) start();
        else stop();
      },
      { threshold: 0 }
    );
    io.observe(canvas);
    const onVisibility = () => {
      if (document.hidden) stop();
      else start();
    };
    document.addEventListener("visibilitychange", onVisibility);
    const onLost = (e) => {
      e.preventDefault();
      stop();
    };
    canvas.addEventListener("webglcontextlost", onLost);

    resize();
    draw(performance.now());
    start();
    notifyHour(SCENE_HOURS[hourIdx] || "day");
    try {
      if (!skipIntro && !introForced) window.sessionStorage.setItem("lin-valley-intro", "1");
    } catch {
      /* ignore */
    }

    // Re-layout once the display font has arrived (metrics change).
    if (document.fonts && document.fonts.load) {
      document.fonts
        .load(`900 100px ${fontFamily}`, word)
        .catch(() => [])
        .then(() => {
          if (disposed) return;
          metrics = null;
          resize();
          draw(performance.now());
        });
    }

    engine = { turnTo };

    return () => {
      disposed = true;
      engine = null;
      stop();
      ro.disconnect();
      io.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      canvas.removeEventListener("webglcontextlost", onLost);
      window.removeEventListener("pointermove", track);
      window.removeEventListener("pointerdown", track);
      document.documentElement.removeEventListener("pointerleave", leave);
      window.removeEventListener("pointercancel", leave);
      window.removeEventListener("pointerup", lift);
      container.removeEventListener("pointermove", track);
      container.removeEventListener("pointerdown", track);
      container.removeEventListener("pointerleave", leave);
      container.removeEventListener("pointercancel", leave);
      container.removeEventListener("pointerup", lift);
      for (const t of textures) gl.deleteTexture(t);
      if (buffer) gl.deleteBuffer(buffer);
      if (program) gl.deleteProgram(program);
    };
    };

    hero.addEventListener("click", (event) => {
      if (event.defaultPrevented) return;
      const target = event.target;
      if (target && target.closest && target.closest("a, button, header, .hero-card, .hero-foot, [data-no-scene-click]")) return;
      cycle(event.clientX, event.clientY);
    });

    const hourBtn = hero.querySelector("[data-hour-cycle]");
    if (hourBtn) {
      hourBtn.addEventListener("click", () => {
        const r = hourBtn.getBoundingClientRect();
        cycle(r.left + r.width / 2, r.top + r.height / 2);
      });
    }

    whenRevealed(() => {
      initScene();
    });
  }

  const heroes = document.querySelectorAll("[data-valley]");
  for (let i = 0; i < heroes.length; i++) mount(heroes[i]);
})();
