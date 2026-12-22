// Adjust: Lightroom / Camera Raw-style sliders and Nik Color Efex-style filters, rendered live on the GPU
// (WebGL 2). Same controls and the same order as ProtoArt Beautify's Core Image engine:
//   Light (exposure, contrast, highlights, shadows, whites, blacks) → Color (temperature, tint, vibrance,
//   saturation) → Presence (clarity, sharpening, vignette) → the filter stack, top to bottom
//   (Detail Extractor, Dark Contrasts, Bleach Bypass, Glamour Glow, Bloom, Film Grain).
// Radii are relative to the picture's long side, so the small live preview and the full-size save match.
/* global window */
(function () {
  "use strict";

  const FILTER_ORDER = ["freq", "dodge", "burn", "extract", "dark", "bleach", "glow", "bloom", "blur", "skin", "grain"];
  // Camera Raw's Color Mixer (HSL): the eight colour bands, centred at these hues (degrees)
  const MIX_HUES = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"];

  function defaults() {
    return {
      exposure: 0, contrast: 0, highlights: 0, shadows: 0, whites: 0, blacks: 0,
      temperature: 0, tint: 0, vibrance: 0, saturation: 0,
      clarity: 0, sharpen: 0, vignette: 0, texture: 0, dehaze: 0,
      ...Object.fromEntries(MIX_HUES.flatMap((h) => [["mh_" + h, 0], ["ms_" + h, 0], ["ml_" + h, 0]])),
      cgShHue: 220, cgShSat: 0, cgMidHue: 30, cgMidSat: 0, cgHiHue: 40, cgHiSat: 0, cgBalance: 0,
      extractOn: false, deAmount: 0.5, deContrast: 0, deSaturation: 0, deRadius: 1,
      darkOn: false, dcStrength: 0.5, dcBrightness: 0, dcSaturation: 0,
      bleachOn: false, bbBrightness: 0, bbSaturation: 0, bbContrast: 0, bbLocalContrast: 0,
      glowOn: false, ggGlow: 0.5, ggSaturation: 0, ggWarmth: 0,
      bloomOn: false, blAmount: 0.6, blTransition: 0.4, blSize: 0.4, blBurn: 0, blKind: 0, blAngle: 0, blWarmth: 0, blSoft: 0.5,
      blurOn: false, bzSize: 0.3, bzMix: 1, bzKind: 0,
      skinOn: false, skAmount: 0.6, skSize: 0.35, skFine: 0.5, skFreckles: 0, skSeed: 0, skLines: 0.3, skRed: 0.4,
      grainOn: false, grainAmount: 0.5, grainSize: 0.3, grainSoftness: 0.3, grainColor: false,
      // 🧴 retouching: frequency separation (even skin tones, pores kept) and dodge & burn (painted light and shade)
      freqOn: false, fsAmount: 0.6, fsSize: 0.35, fsDetail: 1,
      dodgeOn: false, dgAmount: 0.4, burnOn: false, bnAmount: 0.4,
      order: FILTER_ORDER.slice(),
    };
  }

  // Ready-made looks (Color Efex-style starting points); each starts from defaults().
  const LOOKS = [
    { id: "punchy", label: "Punchy", tip: "More contrast, clarity and colour", set: { contrast: 0.25, clarity: 0.35, vibrance: 0.35, shadows: 0.15, highlights: -0.2 } },
    { id: "detail", label: "Detail pop", tip: "Detail Extractor + a little sharpening: texture everywhere", set: { extractOn: true, deAmount: 0.45, sharpen: 0.3 } },
    { id: "moody", label: "Moody", tip: "Dark Contrasts, cooler, a soft vignette", set: { darkOn: true, dcStrength: 0.55, temperature: -0.15, vignette: 0.35 } },
    { id: "film", label: "Film", tip: "Bleach Bypass with fine grain", set: { bleachOn: true, bbSaturation: 0.1, grainOn: true, grainAmount: 0.35, grainSize: 0.2 } },
    { id: "glow", label: "Soft glow", tip: "Glamour Glow, warm: flattering skin", set: { glowOn: true, ggGlow: 0.45, ggWarmth: 0.2, contrast: -0.05 } },
    { id: "bloom", label: "Bloom", tip: "Procreate-style Bloom: the highlights glow", set: { bloomOn: true, blAmount: 0.6, blTransition: 0.45, blSize: 0.45 } },
    { id: "glamour", label: "Cool glamour", tip: "A cool blue glow streaking sideways across the light, soft skin and fine grain: a moody fashion portrait",
      set: { bloomOn: true, blAmount: 0.35, blTransition: 0.45, blSize: 0.59, blKind: 1, blAngle: 180, blWarmth: -1, blSoft: 0.5,
             glowOn: true, ggGlow: 0.15, ggWarmth: -0.5, temperature: -0.1, contrast: 0.12, shadows: -0.05,
             grainOn: true, grainAmount: 0.15, grainSize: 0.25, grainSoftness: 0.5 } },
    { id: "bw", label: "B&W contrast", tip: "Black and white with deep contrast", set: { saturation: -1, darkOn: true, dcStrength: 0.5, clarity: 0.2 } },
  ];

  // Settings saved before a filter existed: fill in the new filter's defaults and put it in the stack
  // (at the end, or just before Film Grain when that's last).
  function fullOrder(order) {
    const o = (Array.isArray(order) ? order : []).filter((id) => FILTER_ORDER.includes(id));
    for (const id of FILTER_ORDER) {
      if (o.includes(id)) continue;
      if (id !== "grain" && o[o.length - 1] === "grain") o.splice(o.length - 1, 0, id); else o.push(id);
    }
    return o;
  }
  function withDefaults(set) {
    const p = Object.assign(defaults(), set || {});
    p.order = fullOrder(p.order);
    return p;
  }

  function isDefault(p) {
    const d = defaults();
    return Object.keys(d).every((k) => k === "order" || p[k] === d[k]);
  }
  function anyOn(p) {
    const own = Object.values((p && p.layers) || {}).some((list) => (list || []).some((l) => l && l.own && Object.keys(l.own).length));
    return own || !isDefault(Object.assign({}, p, { order: FILTER_ORDER }));
  }

  // ------------------------------------------------------------------ shaders
  const VS = `#version 300 es
in vec2 pos; out vec2 uv;
void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }`;
  const HEAD = `#version 300 es
precision highp float;
in vec2 uv; out vec4 o;
uniform sampler2D img;
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 toLin(vec3 c) { return pow(max(c, 0.0), vec3(2.2)); }
vec3 toGam(vec3 c) { return pow(max(c, 0.0), vec3(1.0 / 2.2)); }
vec3 colorControls(vec3 c, float contrast, float sat, float bright) {
  c = mix(vec3(luma(c)), c, sat);
  c = (c - 0.5) * contrast + 0.5;
  return c + bright;
}
`;
  const FS = {
    copy: `void main() { o = texture(img, uv); }`,
    // Blur: the blurred picture mixed in (amount); "soft focus" screens it over so it glows instead of smearing
    blurMix: `uniform sampler2D blurred; uniform float amount; uniform bool soft;
void main() {
  vec3 c = texture(img, uv).rgb, b = texture(blurred, uv).rgb;
  vec3 t = soft ? mix(c, 1.0 - (1.0 - c) * (1.0 - b), 0.6) * 0.5 + b * 0.5 : b;
  o = vec4(mix(c, t, amount), 1.0);
}`,
    // 🧴 Frequency separation: the picture split into its tones (blurred at the pore size) and its texture (the rest);
    // the tones are smoothed further (blotches, redness, uneven light even out) and the texture is put back on top,
    // so skin keeps its pores. Where the smoothing would cross an edge (a lip line, an eye) it holds back.
    freq: `uniform sampler2D low; uniform sampler2D lower; uniform float amount, detail;
void main() {
  vec3 c = texture(img, uv).rgb, l = texture(low, uv).rgb, ll = texture(lower, uv).rgb;
  vec3 d = ll - l;
  float edge = exp(-dot(d, d) * 90.0);   // a big change between the two blurs: an edge, so less smoothing there
  vec3 tex = (c - l) * detail;
  o = vec4(mix(c, l + d * edge + tex, amount), 1.0);
}`,
    // 🔆 Dodge / 🌑 Burn: brighter or darker where painted, the way a darkroom print is (in light, colour kept)
    dodgeburn: `uniform float amount;
void main() {
  vec3 c = clamp(texture(img, uv).rgb, 0.0, 1.0);
  vec3 lin = toLin(c) * exp2(amount * 1.6);
  o = vec4(clamp(toGam(lin), 0.0, 1.0), 1.0);
}`,
    // 4-tap box downsample (the first step of a big blur)
    down: `uniform vec2 texel;
void main() {
  vec4 a = texture(img, uv + texel * vec2(-0.5, -0.5)), b = texture(img, uv + texel * vec2(0.5, -0.5));
  vec4 c = texture(img, uv + texel * vec2(-0.5, 0.5)), d = texture(img, uv + texel * vec2(0.5, 0.5));
  o = (a + b + c + d) * 0.25;
}`,
    blur: `uniform vec2 dir; uniform float sigma; uniform int radius;
void main() {
  vec4 acc = texture(img, uv); float wsum = 1.0;
  for (int i = 1; i <= 48; i++) {
    if (i > radius) break;
    float w = exp(-float(i * i) / (2.0 * sigma * sigma));
    acc += (texture(img, uv + dir * float(i)) + texture(img, uv - dir * float(i))) * w;
    wsum += 2.0 * w;
  }
  o = acc / wsum;
}`,
    // Light + Color, in Camera Raw's order
    basic: `uniform sampler2D blurred; uniform sampler2D curve;
uniform float exposure, contrast, saturation, temperature, tint, vibrance, shadowLift, highlightAmt;
uniform bool useCurve, useRecovery;
void main() {
  vec3 c = texture(img, uv).rgb;
  if (exposure != 0.0) c = toGam(toLin(c) * exp2(exposure));
  if (useRecovery) {
    float B = luma(texture(blurred, uv).rgb);
    float ws = 1.0 - smoothstep(0.0, 0.6, B), wh = smoothstep(0.4, 1.0, B);
    float L = luma(c);
    c += shadowLift * ws * 0.6 * (1.0 - L) * (c + 0.08);
    c -= (1.0 - highlightAmt) * wh * 0.55 * c * L;
  }
  if (useCurve) c = vec3(texture(curve, vec2(clamp(c.r, 0.0, 1.0) * 0.996 + 0.002, 0.5)).r,
                         texture(curve, vec2(clamp(c.g, 0.0, 1.0) * 0.996 + 0.002, 0.5)).r,
                         texture(curve, vec2(clamp(c.b, 0.0, 1.0) * 0.996 + 0.002, 0.5)).r);
  if (contrast != 0.0 || saturation != 0.0) c = colorControls(c, 1.0 + 0.5 * contrast, max(0.0, 1.0 + saturation), 0.0);
  if (temperature != 0.0 || tint != 0.0) {
    vec3 l = toLin(c);
    float y0 = luma(l);
    l *= vec3(1.0 + 0.28 * temperature, 1.0 - 0.18 * tint, 1.0 - 0.28 * temperature);
    l *= y0 / max(luma(l), 1e-4);  // keep the brightness
    c = toGam(l);
  }
  if (vibrance != 0.0) {
    float mx = max(c.r, max(c.g, c.b)), mn = min(c.r, min(c.g, c.b));
    float sat = mx - mn;
    // skin tones (red > green > blue) get less: Lightroom's vibrance protects them
    float skin = (c.r > c.g && c.g > c.b) ? 0.5 : 1.0;
    float amt = vibrance * (1.0 - sat) * skin * (vibrance > 0.0 ? 1.2 : 1.0);
    c = mix(vec3(luma(c)), c, max(0.0, 1.0 + amt));
  }
  o = vec4(c, 1.0);
}`,
    // unsharp mask: c + amount * (c - blur); midtone-weighted for Clarity
    local: `uniform sampler2D blurred; uniform float amount; uniform bool midtones;
void main() {
  vec3 c = texture(img, uv).rgb, b = texture(blurred, uv).rgb;
  float w = 1.0;
  if (midtones) { float L = luma(c); w = 1.0 - pow(abs(L - 0.5) * 2.0, 2.0); }
  o = vec4(c + amount * w * (c - b), 1.0);
}`,
    // Dehaze (Camera Raw): the haze is guessed from the local darkest colour channel (a "dark channel" prior);
    // + takes it away (more contrast and colour in far, misty parts), - adds a soft veil
    dehaze: `uniform sampler2D blurred; uniform float amount;
void main() {
  vec3 c = texture(img, uv).rgb, b = texture(blurred, uv).rgb;
  float dark = min(b.r, min(b.g, b.b)), A = 0.95;
  if (amount > 0.0) {
    float t = max(1.0 - amount * 0.9 * dark / A, 0.35);
    vec3 r = (c - A * (1.0 - t)) / t;
    float L0 = luma(c), L1 = luma(r);
    r = mix(vec3(L1), r, 1.0 + 0.25 * amount);         // a touch more colour, as Camera Raw does
    c = mix(c, r, 0.85) + (L0 - L1) * 0.25 * amount;    // keep it from going too dark
  } else {
    float k = -amount * (0.35 + 0.45 * (1.0 - dark));
    c = mix(c, vec3(A) * 0.85 + c * 0.15, k * 0.7);
  }
  o = vec4(max(c, 0.0), 1.0);
}`,
    // Color Mixer (HSL): per colour band, shift hue, change saturation and luminance (bands blend smoothly)
    mixer: `uniform vec4 mh[2]; uniform vec4 ms[2]; uniform vec4 ml[2];
float band(vec4 a[2], int i) { int j = i - (i / 8) * 8; return j < 4 ? a[0][j] : a[1][j - 4]; }
float atHue(vec4 a[2], float h) {
  float C[9] = float[9](0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0, 360.0);
  for (int k = 0; k < 8; k++) if (h < C[k + 1]) return mix(band(a, k), band(a, k + 1), (h - C[k]) / (C[k + 1] - C[k]));
  return band(a, 0);
}
vec3 rgb2hsl(vec3 c) {
  float mx = max(c.r, max(c.g, c.b)), mn = min(c.r, min(c.g, c.b)), l = (mx + mn) * 0.5, d = mx - mn, h = 0.0, s = 0.0;
  if (d > 1e-5) {
    s = d / (1.0 - abs(2.0 * l - 1.0) + 1e-5);
    if (mx == c.r) h = mod((c.g - c.b) / d, 6.0); else if (mx == c.g) h = (c.b - c.r) / d + 2.0; else h = (c.r - c.g) / d + 4.0;
    h *= 60.0;
  }
  return vec3(h, s, l);
}
vec3 hsl2rgb(vec3 h) {
  float c = (1.0 - abs(2.0 * h.z - 1.0)) * h.y, x = c * (1.0 - abs(mod(h.x / 60.0, 2.0) - 1.0)), m = h.z - c * 0.5;
  vec3 r = h.x < 60.0 ? vec3(c, x, 0) : h.x < 120.0 ? vec3(x, c, 0) : h.x < 180.0 ? vec3(0, c, x)
         : h.x < 240.0 ? vec3(0, x, c) : h.x < 300.0 ? vec3(x, 0, c) : vec3(c, 0, x);
  return r + m;
}
void main() {
  vec3 c = clamp(texture(img, uv).rgb, 0.0, 1.0);
  vec3 h = rgb2hsl(c);
  float w = smoothstep(0.02, 0.18, h.y);   // greys stay as they are
  float dh = atHue(mh, h.x), ds = atHue(ms, h.x), dl = atHue(ml, h.x);
  h.x = mod(h.x + dh * 30.0 * w + 360.0, 360.0);
  h.y = clamp(h.y * (1.0 + ds * w), 0.0, 1.0);
  vec3 r = hsl2rgb(h);
  float L = luma(r);
  r *= max(0.0, 1.0 + dl * 0.6 * w * h.y) ;     // luminance: brighter / darker, more on strong colours
  o = vec4(mix(c, r, 1.0), 1.0);
}`,
    // Color Grading (Camera Raw): tint the shadows, midtones and highlights; Balance moves where shadows end
    grade: `uniform vec3 sh, mid, hi; uniform float balance;
void main() {
  vec3 c = texture(img, uv).rgb;
  float L = clamp(luma(c), 0.0, 1.0), b = 0.5 - 0.35 * balance;
  float ws = 1.0 - smoothstep(0.0, b * 1.6, L), wh = smoothstep(b * 0.6, 1.0, L), wm = max(0.0, 1.0 - ws - wh);
  vec3 r = c + sh * ws + mid * wm + hi * wh;
  r *= L / max(luma(r), 1e-4);                     // grading changes colour, not brightness
  o = vec4(max(r, 0.0), 1.0);
}`,
    // CIHighlightShadowAdjust-style lift (Detail Extractor, Dark Contrasts)
    recover: `uniform sampler2D blurred; uniform float shadowLift, highlightAmt;
void main() {
  vec3 c = texture(img, uv).rgb;
  float B = luma(texture(blurred, uv).rgb);
  float ws = 1.0 - smoothstep(0.0, 0.6, B), wh = smoothstep(0.4, 1.0, B);
  float L = luma(c);
  c += shadowLift * ws * 0.6 * (1.0 - L) * (c + 0.08);
  c -= (1.0 - highlightAmt) * wh * 0.55 * c * L;
  o = vec4(c, 1.0);
}`,
    controls: `uniform float contrast, sat, bright, gamma;
void main() {
  vec3 c = texture(img, uv).rgb;
  if (gamma != 1.0) c = pow(max(c, 0.0), vec3(gamma));
  o = vec4(colorControls(c, contrast, sat, bright), 1.0);
}`,
    bleach: `void main() {
  vec3 bg = clamp(texture(img, uv).rgb, 0.0, 1.0);
  vec3 fg = vec3(luma(bg));
  vec3 ov = mix(2.0 * bg * fg, 1.0 - 2.0 * (1.0 - bg) * (1.0 - fg), step(0.5, bg));
  o = vec4(mix(bg, ov, 0.65), 1.0);
}`,
    glow: `uniform sampler2D blurred; uniform float amount, warmth;
void main() {
  vec3 c = clamp(texture(img, uv).rgb, 0.0, 1.0), b = clamp(texture(blurred, uv).rgb, 0.0, 1.0);
  vec3 scr = 1.0 - (1.0 - c) * (1.0 - b);           // screen blend: soft light bloom
  c = mix(c, scr, amount * 0.7);
  c = mix(c, c * 0.9 + 0.1 * b, amount * 0.3);        // and a touch of softness
  c *= vec3(1.0 + 0.06 * warmth, 1.0 + 0.01 * warmth, 1.0 - 0.06 * warmth);
  o = vec4(c, 1.0);
}`,
    // Bloom (like Procreate's): the bright parts of the picture spill soft light around themselves.
    // Transition = how much of the picture counts as "bright" (low: only the brightest highlights);
    // the blurred light is then screened back on, and Burn pushes it further, towards blown-out light.
    bloomPick: `uniform float threshold, knee;
void main() {
  vec3 c = clamp(texture(img, uv).rgb, 0.0, 1.0);
  float l = max(max(c.r, c.g), c.b);
  float w = smoothstep(threshold - knee, threshold + knee, l);
  o = vec4(toLin(c) * w, 1.0);
}`,
    bloom: `uniform sampler2D near; uniform sampler2D far; uniform float amount, burn, warmth, soft;
void main() {
  vec3 c = clamp(texture(img, uv).rgb, 0.0, 1.0);
  vec3 light = texture(near, uv).rgb * (0.9 - 0.6 * soft) + texture(far, uv).rgb * (0.5 + 0.6 * soft);   // a tight core and a wide halo
  light *= amount * (1.6 + 4.0 * burn);
  light *= vec3(1.0 + 0.45 * warmth, 1.0 + 0.08 * warmth, 1.0 - 0.45 * warmth);   // warm (orange) or cool (blue) light
  vec3 lin = toLin(c);
  vec3 scr = 1.0 - (1.0 - lin) * (1.0 - clamp(light, 0.0, 1.0));            // screen: never darkens
  lin = mix(scr, lin + light, burn);                                           // burn: adds light, can blow out
  o = vec4(clamp(toGam(lin), 0.0, 1.0), 1.0);
}`,
    // ◎ Control points (like Nik Color Efex): blend a step's result back into the picture only around the points.
    // pts[i] = (x, y, radius, opacity): x, y in 0..1 from the top left, radius in units of the long side.
    // Painted areas (🖌 paint where it shows) add to the points: `paint` holds them in its red channel.
    pointMask: `uniform sampler2D orig; uniform sampler2D paint; uniform bool hasPaint; uniform float layerOp; uniform vec4 pts[16]; uniform int n; uniform vec2 scale;
void main() {
  float m = hasPaint ? texture(paint, uv).r : 0.0;
  for (int i = 0; i < 16; i++) {
    if (i >= n) break;
    vec4 q = pts[i];
    float d = length((uv - q.xy) * scale) / max(q.z, 1e-4);
    m = max(m, q.w * (1.0 - smoothstep(0.35, 1.0, d)));   // full strength in the middle, a soft edge
  }
  o = mix(texture(orig, uv), texture(img, uv), clamp(m, 0.0, 1.0) * layerOp);
}`,
    vignette: `uniform float amount, aspect;
void main() {
  vec3 c = texture(img, uv).rgb;
  vec2 d = (uv - 0.5) * vec2(aspect, 1.0) / max(aspect, 1.0) * 2.0;
  float r = length(d) / 1.4142;
  float v = smoothstep(0.35, 1.05, r);
  c = amount >= 0.0 ? c * (1.0 - amount * 0.85 * v) : mix(c, vec3(1.0), -amount * 0.7 * v);
  o = vec4(c, 1.0);
}`,
    // 🧴 Skin texture: pores (cellular noise: soft dark dots), fine bumpy texture and optional freckles, drawn on
    // the GPU from the pixel position, so the preview and the full-size picture get the same pattern. It only
    // shades the picture (no new colours), most in the mid-tones, so it sits in the skin instead of on top of it.
    skin: `uniform float amount, cell, fine, freckles, seed, lines, redness; uniform vec2 res;
vec2 hash2(vec2 p) { p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3))); return fract(sin(p + seed) * 43758.5453); }
float hash1(vec2 p) { return fract(sin(dot(p, vec2(41.7, 289.3)) + seed) * 24634.6345); }
// a pore as a little dimple (its depth 0..1): each cell may hold one (not all do), of its own size and depth
float pore(vec2 x, float keep) {
  vec2 i = floor(x), f = fract(x); float best = 0.0;
  for (int y = -1; y <= 1; y++) for (int k = -1; k <= 1; k++) {
    vec2 g = vec2(float(k), float(y)), id = i + g;
    float h = hash1(id + 7.3);
    if (h > keep) continue;
    vec2 r = g + hash2(id) - f;
    r.x *= 0.8 + 0.4 * hash1(id + 9.9);                                                 // (not all round)
    float rad = 0.3 + 0.3 * hash1(id + 3.1), depth = 0.45 + 0.55 * hash1(id + 5.7);
    float d = length(r) / rad;
    best = max(best, depth * (1.0 - smoothstep(0.0, 1.0, d)));                         // (a soft pit, not a pin prick)
  }
  return best;
}
// skin lines: the fine network of creases (the edges between cells), as a groove depth 0..1
float crease(vec2 x) {
  vec2 i = floor(x), f = fract(x); float d1 = 8.0, d2 = 8.0;
  for (int y = -1; y <= 1; y++) for (int k = -1; k <= 1; k++) {
    vec2 g = vec2(float(k), float(y)), r = g + hash2(i + g + 17.0) - f;
    float d = dot(r, r);
    if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d;
  }
  return 1.0 - smoothstep(0.0, 0.06, sqrt(d2) - sqrt(d1));
}
float vnoise(vec2 x) {
  vec2 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash1(i), hash1(i + vec2(1, 0)), f.x), mix(hash1(i + vec2(0, 1)), hash1(i + vec2(1, 1)), f.x), f.y);
}
// the skin's surface depth here: pores and creases sink in, small bumps rise
float depthAt(vec2 px, float dens) {
  float d = pore(px / cell, dens) + 0.55 * pore(px / (cell * 1.9) + 13.0, dens * 0.55);
  // (creases: soft, broken and faint, two sizes, never a full net of cells)
  float brk = smoothstep(0.35, 0.75, vnoise(px / (cell * 3.0) + 2.0));
  d += lines * 0.22 * (crease(px / (cell * 3.2) + 31.0) * brk + 0.6 * crease(px / (cell * 1.7) + 57.0) * (1.0 - brk));
  d -= fine * 0.85 * ((vnoise(px / (cell * 0.5)) - 0.5) + 0.6 * (vnoise(px / (cell * 0.25) + 9.0) - 0.5) + 0.8 * (vnoise(px / (cell * 1.3) + 4.0) - 0.5));
  return d;
}
void main() {
  vec3 c = texture(img, uv).rgb;
  vec2 px = uv * res;
  float dens = 0.42 + 0.4 * vnoise(px / (cell * 12.0) + 5.0);                         // denser here, sparser there
  // lit like real skin: the surface's slope against a soft light from the top left, so each pore is a dimple with
  // a shadowed upper rim and a lit lower rim (not just a dark dot)
  float e = max(0.5, cell * 0.07);                                                      // (close: a pore stays one soft dimple)
  float d0 = depthAt(px, dens), dx = depthAt(px + vec2(e, 0.0), dens) - depthAt(px - vec2(e, 0.0), dens);
  float dy = depthAt(px + vec2(0.0, e), dens) - depthAt(px - vec2(0.0, e), dens);
  float shade = (dx * 0.62 + dy * 0.78) / (2.0 * e) * cell * 0.11;                       // (light from the top left)
  float L = luma(c);
  float mid = smoothstep(0.04, 0.3, L) * (1.0 - smoothstep(0.92, 1.0, L));             // not in black or blown highlights
  float lit = 0.55 + 0.45 * smoothstep(0.35, 0.85, L);                                  // relief shows more on lit skin
  float t = (-0.2 * d0 - shade * lit) * amount * mid;
  c = c * (1.0 + t);
  float blot = smoothstep(0.45, 0.85, vnoise(px / (cell * 22.0) + 7.0)) * 0.6 + 0.4 * smoothstep(0.55, 0.9, vnoise(px / (cell * 6.0) + 19.0));
  c *= mix(vec3(1.0), vec3(1.0, 0.93, 0.92), blot * redness * amount * mid);           // uneven redness, like real skin
  if (freckles > 0.0) {
    float cluster = smoothstep(0.4, 0.75, vnoise(px / (cell * 40.0) + 3.0));            // freckles come in clusters
    float spot = pore(px / (cell * 3.0) + 41.0, 0.3 + 0.4 * cluster);
    c = mix(c, c * vec3(0.82, 0.66, 0.52), spot * freckles * 0.75 * mid);
  }
  o = vec4(max(c, 0.0), 1.0);
}`,
    grain: `uniform sampler2D noise; uniform float amount; uniform bool colorGrain;
void main() {
  vec3 bg = clamp(texture(img, uv).rgb, 0.0, 1.0);
  vec3 n = texture(noise, uv).rgb;
  if (!colorGrain) n = vec3(n.r);
  else n = mix(vec3(luma(n)), n, 0.35);
  n = (n - 0.5) * amount + 0.5;                       // centred on mid-grey
  vec3 ov = mix(2.0 * bg * n, 1.0 - 2.0 * (1.0 - bg) * (1.0 - n), step(0.5, bg));
  o = vec4(ov, 1.0);
}`,
    // textures hold the picture top row first; the screen wants it the other way up
    // split view: the original left of the line, the adjusted picture right of it
    compare: `uniform sampler2D orig; uniform float split, lineW;
void main() {
  vec2 t = vec2(uv.x, 1.0 - uv.y);
  vec3 c = t.x < split ? texture(orig, t).rgb : texture(img, t).rgb;
  if (abs(t.x - split) < lineW) c = vec3(1.0, 0.68, 0.17);
  o = vec4(clamp(c, 0.0, 1.0), 1.0);
}`,
    final: `uniform bool flipY;
void main() { o = vec4(clamp(texture(img, flipY ? vec2(uv.x, 1.0 - uv.y) : uv).rgb, 0.0, 1.0), 1.0); }`,
  };

  // monotone cubic (Fritsch–Carlson) through the tone-curve points -> 256-entry table
  function curveTable(pts) {
    const n = pts.length, xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const d = [], m = new Array(n).fill(0);
    for (let i = 0; i < n - 1; i++) d.push((ys[i + 1] - ys[i]) / Math.max(1e-6, xs[i + 1] - xs[i]));
    m[0] = d[0]; m[n - 1] = d[n - 2];
    for (let i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2;
    for (let i = 0; i < n - 1; i++) {
      if (d[i] === 0) { m[i] = 0; m[i + 1] = 0; continue; }
      const a = m[i] / d[i], b = m[i + 1] / d[i], s = a * a + b * b;
      if (s > 9) { const t = 3 / Math.sqrt(s); m[i] = t * a * d[i]; m[i + 1] = t * b * d[i]; }
    }
    const out = new Uint8Array(256 * 4);
    for (let k = 0; k < 256; k++) {
      const x = k / 255;
      let y;
      if (x <= xs[0]) y = ys[0];
      else if (x >= xs[n - 1]) y = ys[n - 1];
      else {
        let i = 0;
        while (x > xs[i + 1]) i++;
        const h = xs[i + 1] - xs[i], t = (x - xs[i]) / h, t2 = t * t, t3 = t2 * t;
        y = (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h * m[i] + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h * m[i + 1];
      }
      const v = Math.round(Math.min(1, Math.max(0, y)) * 255);
      out.set([v, v, v, 255], k * 4);
    }
    return out;
  }

  // small seeded random generator so the grain is the same in the preview and the saved picture
  function rng(seed) {
    let s = seed >>> 0 || 1;
    return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return (s >>> 0) / 4294967296; };
  }

  class AdjustEngine {
    constructor(canvas) {
      const gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true, premultipliedAlpha: false, antialias: false });
      if (!gl) throw new Error("This Mac's graphics don't support WebGL 2, which Adjust needs.");
      this.gl = gl;
      this.canvas = canvas;
      this.float = !!gl.getExtension("EXT_color_buffer_float");
      gl.getExtension("OES_texture_float_linear");
      this.maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      const vb = (this.vb = gl.createBuffer());
      gl.bindBuffer(gl.ARRAY_BUFFER, vb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      this.progs = {};
      for (const [k, src] of Object.entries(FS)) this.progs[k] = this._program(HEAD + src);
      this.pool = [];
      this.src = null;
      this.curveTex = this._tex(256, 1, false);
      this.paint = {};  // step id -> texture of where you painted it to show
      this.blank = this._tex(1, 1, false, new Uint8Array([0, 0, 0, 255]));
    }

    // 🖌 where a step shows, painted: `source` is a canvas (white = shows) or null to take it away
    setPaint(id, source) {
      const gl = this.gl;
      if (this.paint[id]) { gl.deleteTexture(this.paint[id].t); delete this.paint[id]; }
      if (source) this.paint[id] = this._upload(source);
    }

    _program(fs) {
      const gl = this.gl;
      const sh = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        return s;
      };
      const p = gl.createProgram();
      gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
      gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
      gl.bindAttribLocation(p, 0, "pos");
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return { p, u: {} };
    }

    _tex(w, h, float, data) {
      const gl = this.gl;
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (float) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, data || null);
      return { t, w, h, float };
    }

    // render targets are recycled between frames
    _target(w, h, float = this.float) {
      const i = this.pool.findIndex((r) => !r.busy && r.w === w && r.h === h && r.float === float);
      if (i >= 0) { this.pool[i].busy = true; return this.pool[i]; }
      const gl = this.gl;
      const tex = this._tex(w, h, float);
      const fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex.t, 0);
      const r = Object.assign(tex, { fb, busy: true });
      this.pool.push(r);
      return r;
    }
    _release(...rs) { for (const r of rs) if (r && r.fb) r.busy = false; }
    _freePool() {
      const gl = this.gl;
      for (const r of this.pool) { gl.deleteFramebuffer(r.fb); gl.deleteTexture(r.t); }
      this.pool = [];
    }

    _pass(name, input, target, uniforms = {}, textures = {}) {
      const gl = this.gl, pr = this.progs[name];
      gl.useProgram(pr.p);
      const loc = (k) => (k in pr.u ? pr.u[k] : (pr.u[k] = gl.getUniformLocation(pr.p, k)));
      let unit = 0;
      const bindTex = (k, tex) => {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, tex.t);
        gl.uniform1i(loc(k), unit++);
      };
      bindTex("img", input);
      for (const [k, tex] of Object.entries(textures)) bindTex(k, tex);
      for (const [k, v] of Object.entries(uniforms)) {
        const l = loc(k);
        if (l === null) continue;
        if (Array.isArray(v) && v.length === 3) gl.uniform3f(l, v[0], v[1], v[2]);
        else if (Array.isArray(v)) gl.uniform2f(l, v[0], v[1]);
        else if (typeof v === "boolean") gl.uniform1i(l, v ? 1 : 0);
        else if (v instanceof Float32Array) gl.uniform4fv(l, v);
        else if (Number.isInteger(v) && (k === "radius" || k === "n")) gl.uniform1i(l, v);
        else gl.uniform1f(l, v);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fb : null);
      gl.viewport(0, 0, target ? target.w : this.canvas.width, target ? target.h : this.canvas.height);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vb);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      return target;
    }

    // Gaussian blur with standard deviation `sigma` (pixels of `input`): downsampled first when it's big.
    _blur(input, sigma) {
      let cur = input, w = input.w, h = input.h, ds = 1, owned = null;
      while (sigma / ds > 6 && w > 16 && h > 16) {
        const nw = Math.max(1, Math.ceil(w / 2)), nh = Math.max(1, Math.ceil(h / 2));
        const t = this._target(nw, nh);
        this._pass("down", cur, t, { texel: [1 / w, 1 / h] });
        this._release(owned);
        owned = t; cur = t; w = nw; h = nh; ds *= 2;
      }
      const s = Math.max(0.5, sigma / ds), radius = Math.min(48, Math.ceil(s * 3));
      const a = this._target(w, h), b = this._target(w, h);
      this._pass("blur", cur, a, { dir: [1 / w, 0], sigma: s, radius });
      this._pass("blur", a, b, { dir: [0, 1 / h], sigma: s, radius });
      this._release(owned, a);
      return b;
    }

    // a blur along one direction only (angle in radians, 0 = left-right): light streaks
    _streak(input, sigma, angle) {
      let cur = input, w = input.w, h = input.h, ds = 1, owned = null;
      while (sigma / ds > 12 && w > 16 && h > 16) {
        const nw = Math.max(1, Math.ceil(w / 2)), nh = Math.max(1, Math.ceil(h / 2));
        const t = this._target(nw, nh);
        this._pass("down", cur, t, { texel: [1 / w, 1 / h] });
        this._release(owned);
        owned = t; cur = t; w = nw; h = nh; ds *= 2;
      }
      const s = Math.max(0.5, sigma / ds), radius = Math.min(48, Math.ceil(s * 3));
      const dir = [Math.cos(angle) / w, Math.sin(angle) / h];
      const a = this._target(w, h), b = this._target(w, h);
      this._pass("blur", cur, a, { dir, sigma: s, radius });
      this._pass("blur", a, b, { dir: [dir[0] * 2, dir[1] * 2], sigma: s, radius });
      this._release(owned, a);
      return b;
    }

    _local(input, sigma, amount, midtones = false) {
      if (Math.abs(amount) < 0.001) return input;
      const bl = this._blur(input, sigma);
      const out = this._target(input.w, input.h);
      this._pass("local", input, out, { amount, midtones }, { blurred: bl });
      this._release(bl);
      return out;
    }

    _step(input, name, uniforms, textures) {
      const out = this._target(input.w, input.h);
      this._pass(name, input, out, uniforms, textures);
      return out;
    }

    _grainTexture(w, h, p) {
      const unit = Math.max(w, h) / 1000;
      const cell = unit * (0.5 + 2.5 * p.grainSize);
      const nw = Math.max(2, Math.ceil(w / cell)), nh = Math.max(2, Math.ceil(h / cell));
      const r = rng(1234567 + nw * 31 + nh);
      const data = new Uint8Array(nw * nh * 4);
      for (let i = 0; i < nw * nh; i++) {
        data[i * 4] = r() * 255; data[i * 4 + 1] = r() * 255; data[i * 4 + 2] = r() * 255; data[i * 4 + 3] = 255;
      }
      const gl = this.gl;
      const tex = this._tex(nw, nh, false, data);
      if (p.grainSoftness < 0.15) {  // crisp grain: hard cells
        gl.bindTexture(gl.TEXTURE_2D, tex.t);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        return { tex, blurred: null };
      }
      const bl = this._blur(tex, 0.6 * p.grainSoftness);
      return { tex, blurred: bl };
    }

    // Run the whole chain on `src` (a texture); returns the result texture (a pooled target).
    _chain(src, p) {
      const unit = Math.max(src.w, src.h) / 1000;
      let cur = this._step(src, "copy", {});
      const swap = (next) => { if (next !== cur) { this._release(cur); cur = next; } };

      // ◎ a step with control points only shows around its points: keep the picture from before it, then blend
      const pointsFor = (id) => ((p.points || {})[id] || []).filter((q) => q && q.op > 0 && q.r > 0).slice(0, 16);
      const masked = (key) => pointsFor(key).length || this.paint[key];
      // blend `cur` (the step's result) into `before` only where `key`'s points and paint are
      const blendIn = (key, before) => {
        const pts = pointsFor(key), arr = new Float32Array(64);
        pts.forEach((q, i) => arr.set([q.x, q.y, q.r, q.op], i * 4));
        const long = Math.max(cur.w, cur.h);
        const paint = this.paint[key];
        swap(this._step(cur, "pointMask", { pts: arr, n: pts.length, scale: [cur.w / long, cur.h / long], hasPaint: !!paint, layerOp: 1 },
                        { orig: before, paint: paint || this.blank }));
      };
      // a step, with its points / paint, and its layers: points or painted strokes with their own settings
      // (p.layers[id] = [{key, own}]: the step is run again with `own` on top and shows only there)
      const withLayers = (id, run) => {
        const layers = ((p.layers || {})[id] || []).filter((l) => l && l.key && masked(l.key));
        if (!layers.length && (id === "dodge" || id === "burn") && !masked(id)) return;  // 🔆🌑 only where painted
        if (!layers.length) {
          const before = masked(id) ? this._step(cur, "copy", {}) : null;
          run(p);
          if (before) { blendIn(id, before); this._release(before); }
          return;
        }
        const input = this._step(cur, "copy", {});
        if (masked(id)) { run(p); blendIn(id, input); }  // with layers, the step's own settings show only at its points
        for (const l of layers) {
          const acc = cur;
          cur = this._step(input, "copy", {});
          run({ ...p, ...(l.own || {}) });
          const done = cur;
          cur = acc;
          const mixed = this._step(done, "pointMask", (() => {
            const pts = pointsFor(l.key), arr = new Float32Array(64);
            pts.forEach((q, i) => arr.set([q.x, q.y, q.r, q.op], i * 4));
            const long = Math.max(done.w, done.h);
            return { pts: arr, n: pts.length, scale: [done.w / long, done.h / long], hasPaint: !!this.paint[l.key],
                     layerOp: l.opacity == null ? 1 : Math.max(0, Math.min(1, Number(l.opacity))) };
          })(), { orig: acc, paint: this.paint[l.key] || this.blank });
          this._release(done);
          swap(mixed);
        }
        this._release(input);
      };

      const runBase = (p) => {
      // 1. Light and Color
      const recovery = p.shadows > 0 || p.highlights < 0;
      const curve = p.shadows < 0 || p.highlights > 0 || p.whites !== 0 || p.blacks !== 0;
      if (p.exposure || recovery || curve || p.contrast || p.saturation || p.temperature || p.tint || p.vibrance) {
        let bl = null;
        if (recovery) bl = this._blur(cur, 12 * unit);
        if (curve) {
          const pts = [[0.08 * Math.max(0, -p.blacks), 0.08 * Math.max(0, p.blacks)],
            [0.25, 0.25 + 0.08 * Math.min(0, p.shadows)], [0.5, 0.5],
            [0.75, 0.75 + 0.08 * Math.max(0, p.highlights)],
            [1 - 0.08 * Math.max(0, p.whites), 1 - 0.08 * Math.max(0, -p.whites)]];
          const gl = this.gl;
          gl.bindTexture(gl.TEXTURE_2D, this.curveTex.t);
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, curveTable(pts));
        }
        swap(this._step(cur, "basic", {
          exposure: p.exposure, contrast: p.contrast, saturation: p.saturation, temperature: p.temperature,
          tint: p.tint, vibrance: p.vibrance, shadowLift: Math.max(0, p.shadows), highlightAmt: 1 + Math.min(0, p.highlights),
          useCurve: curve, useRecovery: recovery,
        }, { blurred: bl || cur, curve: this.curveTex }));
        this._release(bl);
      }
      // 2. Presence: Clarity (big-radius midtone contrast), Sharpening (fine), Vignette
      if (p.dehaze) {  // Dehaze first, like Camera Raw (it works on the haze of the whole scene)
        const bl = this._blur(cur, 18 * unit);
        swap(this._step(cur, "dehaze", { amount: p.dehaze }, { blurred: bl }));
        this._release(bl);
      }
      if (p.texture) swap(this._local(cur, 3.5 * unit, 1.1 * p.texture, true));  // Texture: fine detail, not edges
      if (p.clarity) swap(this._local(cur, 30 * unit, 0.9 * p.clarity, true));
      if (p.sharpen > 0) swap(this._local(cur, 0.9 * unit, 1.6 * p.sharpen));
      if (p.vignette) swap(this._step(cur, "vignette", { amount: p.vignette, aspect: cur.w / cur.h }));
      // 3. Color Mixer (HSL) and Color Grading
      if (MIX_HUES.some((h) => p["mh_" + h] || p["ms_" + h] || p["ml_" + h])) {
        const arr = (pre) => new Float32Array(MIX_HUES.map((h) => Number(p[pre + h]) || 0));
        swap(this._step(cur, "mixer", { mh: arr("mh_"), ms: arr("ms_"), ml: arr("ml_") }));
      }
      if (p.cgShSat || p.cgMidSat || p.cgHiSat) {
        const tintOf = (hue, sat) => {  // a colour of that hue, centred on grey, scaled by the saturation
          const h = ((Number(hue) % 360) + 360) % 360, f = (n) => { const k = (n + h / 30) % 12; return 0.5 - 0.5 * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
          return [f(0) - 0.5, f(8) - 0.5, f(4) - 0.5].map((v) => v * 0.35 * (Number(sat) || 0));
        };
        swap(this._step(cur, "grade", { sh: tintOf(p.cgShHue, p.cgShSat), mid: tintOf(p.cgMidHue, p.cgMidSat),
                                        hi: tintOf(p.cgHiHue, p.cgHiSat), balance: p.cgBalance || 0 }));
      }
      };
      withLayers("base", runBase);

      // 3. Filters, in the stacked order
      const runFilter = (id, p) => {
        if (id === "freq" && p.freqOn && p.fsAmount > 0) {
          const r = (1.2 + 10 * Math.min(1, Math.max(0, p.fsSize))) * unit;
          const low = this._blur(cur, r), lower = this._blur(low, r * 2.5);
          swap(this._step(cur, "freq", { amount: Math.min(1, Math.max(0, p.fsAmount)), detail: Math.max(0, Math.min(1.5, p.fsDetail == null ? 1 : p.fsDetail)) }, { low, lower }));
          this._release(low, lower);
        } else if (id === "dodge" && p.dodgeOn && p.dgAmount > 0) {
          swap(this._step(cur, "dodgeburn", { amount: Math.min(1, p.dgAmount) }));
        } else if (id === "burn" && p.burnOn && p.bnAmount > 0) {
          swap(this._step(cur, "dodgeburn", { amount: -Math.min(1, p.bnAmount) }));
        } else if (id === "extract" && p.extractOn) {
          const r = [2, 5, 14][Math.min(2, Math.max(0, p.deRadius | 0))] * unit;
          const bl = this._blur(cur, 12 * unit);
          swap(this._step(cur, "recover", { shadowLift: 0.5 * p.deAmount, highlightAmt: 1 - 0.3 * p.deAmount }, { blurred: bl }));
          this._release(bl);
          swap(this._local(cur, r, 1.6 * p.deAmount));
          swap(this._step(cur, "controls", { contrast: 1 + 0.3 * p.deContrast, sat: Math.max(0, 1 + p.deSaturation), bright: 0, gamma: 1 }));
        } else if (id === "dark" && p.darkOn) {
          swap(this._local(cur, 5 * unit, 1.4 * p.dcStrength));
          swap(this._step(cur, "controls", { contrast: 1, sat: 1, bright: 0, gamma: Math.max(0.4, 1 + 0.35 * p.dcStrength - 0.45 * p.dcBrightness) }));
          const bl = this._blur(cur, 12 * unit);
          swap(this._step(cur, "recover", { shadowLift: 0.4 * p.dcStrength, highlightAmt: 1 }, { blurred: bl }));
          this._release(bl);
          swap(this._step(cur, "controls", { contrast: 1 + 0.12 * p.dcStrength, sat: Math.max(0, 0.8 + 0.8 * p.dcSaturation), bright: 0, gamma: 1 }));
        } else if (id === "bleach" && p.bleachOn) {
          swap(this._step(cur, "bleach", {}));
          swap(this._step(cur, "controls", { sat: Math.max(0, 0.5 + 0.5 * p.bbSaturation), contrast: Math.max(0.25, 1 + 0.45 * p.bbContrast), bright: 0.2 * p.bbBrightness, gamma: 1 }));
          swap(this._local(cur, 22 * unit, 1.4 * p.bbLocalContrast));
        } else if (id === "glow" && p.glowOn) {
          const bl = this._blur(cur, 10 * unit);
          swap(this._step(cur, "glow", { amount: p.ggGlow, warmth: p.ggWarmth }, { blurred: bl }));
          this._release(bl);
          if (p.ggSaturation) swap(this._step(cur, "controls", { contrast: 1, sat: Math.max(0, 1 + p.ggSaturation), bright: 0, gamma: 1 }));
        } else if (id === "bloom" && p.bloomOn && p.blAmount > 0) {
          const t = Math.min(1, Math.max(0, p.blTransition));
          const pick = this._step(cur, "bloomPick", { threshold: 0.92 - 0.7 * t, knee: 0.04 + 0.2 * t });
          const r = (4 + 56 * Math.min(1, Math.max(0, p.blSize))) * unit;
          // Motion: the light is smeared in one direction (streaks, like light through a moving lens) instead of round
          const motion = (p.blKind | 0) === 1;
          const near = this._blur(pick, motion ? r * 0.5 : r);
          const far = motion ? this._streak(pick, r * 5, (Number(p.blAngle) || 0) * Math.PI / 180) : this._blur(pick, r * 3.5);
          this._release(pick);
          swap(this._step(cur, "bloom", { amount: p.blAmount, burn: Math.min(1, Math.max(0, p.blBurn)),
                                          warmth: Math.max(-1, Math.min(1, Number(p.blWarmth) || 0)),
                                          soft: Math.max(0, Math.min(1, p.blSoft == null ? 0.5 : Number(p.blSoft))) }, { near, far }));
          this._release(near, far);
        } else if (id === "blur" && p.blurOn && p.bzMix > 0) {
          const bl = this._blur(cur, (0.5 + 40 * Math.pow(Math.min(1, Math.max(0, p.bzSize)), 1.6)) * unit);
          swap(this._step(cur, "blurMix", { amount: Math.min(1, Math.max(0, p.bzMix)), soft: (p.bzKind | 0) === 1 }, { blurred: bl }));
          this._release(bl);
        } else if (id === "skin" && p.skinOn && p.skAmount > 0) {
          swap(this._step(cur, "skin", { amount: Math.min(1.5, p.skAmount), cell: (1.2 + 5.5 * Math.min(1, Math.max(0, p.skSize)) + 22 * Math.pow(Math.min(1, Math.max(0, p.skSize)), 3)) * unit,  // (big for close-ups)
                                         fine: Math.min(1, Math.max(0, p.skFine)), freckles: Math.min(1, Math.max(0, p.skFreckles)),
                                         lines: Math.min(1, Math.max(0, p.skLines == null ? 0.3 : p.skLines)),
                                         redness: Math.min(1, Math.max(0, p.skRed == null ? 0.4 : p.skRed)),
                                         seed: Number(p.skSeed) || 0, res: [cur.w, cur.h] }));
        } else if (id === "grain" && p.grainOn) {
          const g = this._grainTexture(cur.w, cur.h, p);
          swap(this._step(cur, "grain", { amount: 0.7 * p.grainAmount, colorGrain: !!p.grainColor }, { noise: g.blurred || g.tex }));
          this._release(g.blurred);
          this.gl.deleteTexture(g.tex.t);
        }
      };
      for (const id of fullOrder(p.order)) {
        const on = { freq: p.freqOn, dodge: p.dodgeOn, burn: p.burnOn, extract: p.extractOn, dark: p.darkOn, bleach: p.bleachOn, glow: p.glowOn, bloom: p.bloomOn, blur: p.blurOn, skin: p.skinOn, grain: p.grainOn }[id];
        if (on) withLayers(id, (P) => runFilter(id, P));
      }
      return cur;
    }

    // ------------------------------------------------------------ public
    // Load the picture. `bitmap` = ImageBitmap of the full picture; the preview uses a smaller copy.
    async setImage(bitmap, previewMax = 1600) {
      this.full = bitmap;
      const s = Math.min(1, previewMax / Math.max(bitmap.width, bitmap.height));
      const pw = Math.max(1, Math.round(bitmap.width * s)), ph = Math.max(1, Math.round(bitmap.height * s));
      const small = s < 1 ? await window.createImageBitmap(bitmap, { resizeWidth: pw, resizeHeight: ph, resizeQuality: "high" }) : bitmap;
      if (this.src) this.gl.deleteTexture(this.src.t);
      this.src = this._upload(small);
      this._freePool();
      this.canvas.width = pw;
      this.canvas.height = ph;
    }

    _upload(bitmap) {
      const gl = this.gl;
      const t = this._tex(bitmap.width, bitmap.height, false);
      gl.bindTexture(gl.TEXTURE_2D, t.t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);  // top row first
      return t;
    }

    // Draw the preview. view: "after" (adjusted), "before" (the original) or "split" (original left of `split`, 0..1).
    render(p, view = "after", split = 0.5) {
      if (!this.src) return;
      if (view === true) view = "before";
      if (view === "before" || !anyOn(p)) {
        if (view !== "split") { this._pass("final", this.src, null, { flipY: true }); return; }
      }
      const out = anyOn(p) ? this._chain(this.src, p) : this.src;
      if (view === "split") this._pass("compare", out, null, { split, lineW: 1.5 / this.canvas.width }, { orig: this.src });
      else this._pass("final", out, null, { flipY: true });
      this._release(out);
    }

    // Apply to the full-size picture -> PNG Blob.
    async exportPNG(p) {
      const full = this.full;
      if (Math.max(full.width, full.height) > this.maxSize)
        throw new Error(`The picture is bigger than this Mac's graphics can filter (${this.maxSize} px).`);
      const src = this._upload(full);
      const saved = this.pool;
      this.pool = [];
      try {
        const out = this._chain(src, p);
        const fin = this._target(src.w, src.h, false);
        this._pass("final", out, fin, { flipY: false });
        const gl = this.gl;
        const px = new Uint8ClampedArray(src.w * src.h * 4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, fin.fb);
        gl.readPixels(0, 0, src.w, src.h, gl.RGBA, gl.UNSIGNED_BYTE, px);  // top row first, like the texture
        const c = new OffscreenCanvas(src.w, src.h);
        c.getContext("2d").putImageData(new ImageData(px, src.w, src.h), 0, 0);
        return await c.convertToBlob({ type: "image/png" });
      } finally {
        this._freePool();
        this.pool = saved;
        this.gl.deleteTexture(src.t);
      }
    }

    destroy() {
      this._freePool();
      const gl = this.gl;
      if (this.src) gl.deleteTexture(this.src.t);
      for (const id of Object.keys(this.paint)) gl.deleteTexture(this.paint[id].t);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    }
  }

  window.ProtoAdjust = { AdjustEngine, defaults, withDefaults, fullOrder, LOOKS, FILTER_ORDER, MIX_HUES, isDefault, anyOn };
})();
