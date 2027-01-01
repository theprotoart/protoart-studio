// 🖌 Paint: turn a photo into a painting or drawing instantly, adjustable live. No AI: classic non-photorealistic
// rendering, written for Protoart Studio from published methods (none of any other app's code or textures):
//   · painterly strokes that follow the picture's own directions (A. Hertzmann, "Painterly rendering with curved
//     brush strokes of multiple sizes", SIGGRAPH 1998), coarse to fine, the direction from a smoothed structure tensor
//   · eXtended Difference-of-Gaussians lines (H. Winnemöller et al., "XDoG", 2012) for ink, pencil and comic outlines
//   · procedural hatching, halftone, pigment, wet edges, paper grain and canvas weave
// Fast the way desktop painting filters are: the picture is analysed once (setup: directions, edges, colour layers),
// the preview is painted at about screen size and a new slider move cancels the old one; only 💾 Save paints at full
// size. Strokes are native canvas paths (several thin bristle lines each), thousands per frame.
(function () {
  // ------------------------------------------------------------------ looks
  // size: the biggest brush as a share of the picture's long side; layers: brush sizes, coarse → fine (× size);
  // len: stroke length in brush widths; bristles: thin lines per stroke; alpha: paint opacity; bg: what's under it
  const LOOKS = [
    { id: "oil", icon: "🖼", label: "Oil paint", kind: "flatbrush", tip: "An alla prima oil painting: flat, square-ended brush marks laid side by side as planes of colour, following the shapes, with bristle streaks and a little raised paint catching the light",
      size: 0.042, layers: [1, 0.5, 0.26, 0.14], len: 1.8, relief: 0.3, lightK: 1.1, texture: "canvas", tex: 0.12, sat: 0.14, words: "an oil painting with visible, blended brushstrokes on canvas" },
    { id: "impasto", icon: "🎨", label: "Thick paint", kind: "flatbrush", tip: "Thick impasto paint laid on with a palette knife: big, bold, flat marks of rich colour standing up from the canvas, with ridges and shine you could touch",
      size: 0.044, layers: [1, 0.5, 0.27, 0.15], len: 1.6, relief: 0.7, lightK: 1.2, shine: 0.2, texture: "canvas", tex: 0.1, sat: 0.2, words: "a thick impasto oil painting, heavy palette-knife texture and raised paint" },
    { id: "watercolor", icon: "💧", label: "Watercolour", kind: "watercolor", tip: "Soft washes of colour that pool at their edges, on white paper",
      size: 0.006, texture: "paper", tex: 0.18, sat: 0.3, lines: 0.6, fade: 0.45, words: "a watercolour painting, soft washes and pooled edges on textured paper" },
    { id: "pastel", icon: "🖍", label: "Pastel", kind: "chalk", tip: "Soft pastel on toned paper: short, wide chalk strokes in strong colour, laid along the shapes, the paper showing between them and through the chalk's grain",
      size: 0.016, paper: "#cfc3ad", texture: "paper", tex: 0.3, sat: 0.28, words: "a soft pastel drawing, chalky strokes on toned paper" },
    { id: "colorpencil", icon: "✏️", label: "Colour pencil", kind: "engrave", scratch: true, pencil: true, color: true, tip: "Coloured pencil on white paper: soft strokes in each area's own colours, laid along the shapes and layered in the shadows, the paper's tooth showing through",
      size: 0.006, gap: 0.75, weight: 0.6, start: 0.22, len: 4.5, texture: "paper", tex: 0.5, sat: 0.3, lines: 0.45, words: "a coloured pencil drawing, fine hatching on white paper" },
    { id: "sketch", icon: "✎", label: "Pencil sketch", kind: "engrave", scratch: true, pencil: true, bw: true, tip: "A graphite sketch: light outlines and soft pencil shading laid along the shapes, layered in the shadows, the paper's tooth showing through",
      size: 0.006, gap: 0.8, weight: 0.55, start: 0.26, len: 4.5, texture: "paper", tex: 0.45, lines: 0.75, words: "a graphite pencil sketch, outlines and soft shading on paper" },
    { id: "ink", icon: "🖋", label: "Pen and ink", kind: "engrave", bw: true, scratch: true, tip: "A pen-and-ink illustration: thousands of short pen strokes in patches that follow the shapes, crossing in the shadows, with solid blacks",
      size: 0.006, gap: 1, weight: 0.8, start: 0.3, len: 5, texture: "paper", tex: 0.25, lines: 1, words: "a pen and ink drawing, crisp black lines and cross-hatching" },
    { id: "engraving", icon: "🪵", label: "Engraving", kind: "engrave", tip: "An old engraved print: fine parallel lines that follow the shapes, thicker in the shadows, cross-hatched in the darks, bold outlines. Colour → hand-tinted, like an old coloured print",
      size: 0.006, gap: 0.8, weight: 1.1, start: 0.24, texture: "paper", tex: 0.2, lines: 1.1, words: "a detailed engraving, fine parallel hatching lines following the forms, cross-hatching in the shadows, bold outlines, woodcut print" },
    { id: "comic", icon: "💥", label: "Comic", kind: "comic", tip: "Bold outlines, flat colours and halftone dots",
      size: 0.008, texture: "none", tex: 0, sat: 0.25, lines: 1, words: "a comic book panel, bold ink outlines, flat colours and halftone dots" },
    { id: "illus", icon: "✏️", label: "Pencil illustration", kind: "illus", lines: 1, tip: "A finished pencil illustration: bold, confident outlines that vary in weight, light grey detail lines inside, and soft graphite shading laid in the shadows on pale paper",
      words: "a finished pencil illustration, bold varied-weight graphite outlines, light interior detail lines, soft graphite shading in the shadows, pale grey paper, manga sketchbook drawing" },
    { id: "outline", icon: "✎", label: "Pencil outline", kind: "outline", tip: "The classic photo-to-pencil trick: clean grey outlines on white, from desaturate, invert, dodge and find edges",
      words: "a clean pencil outline drawing of the photo, thin graphite lines on white paper, line art sketch" },
    { id: "graphite", icon: "✏️", label: "Graphite portrait", kind: "graphite", tip: "A finished graphite drawing: soft shading built from diagonal hatching, hair drawn along its fall, paper tooth, edges that fade out",
      paper: [0.945, 0.935, 0.912], lead: [0.16, 0.16, 0.17], chalk: 0, fade: 0.35,
      words: "a finished graphite pencil portrait drawing on cream paper, soft tonal shading built from fine diagonal hatching, hair drawn in long strokes, academic realist drawing, visible paper tooth" },
    { id: "charcoal", icon: "◼", label: "Charcoal & chalk", kind: "graphite", tip: "Charcoal on toned grey paper with white chalk on the lights: bold, smudged, old-master study",
      paper: [0.56, 0.555, 0.54], lead: [0.07, 0.07, 0.075], chalk: 1, fade: 0.1,
      words: "a charcoal portrait study on toned grey paper with white chalk highlights, smudged soft shading, bold loose strokes, old master drawing" },
    { id: "stencil", icon: "◐", label: "Stencil", kind: "stencil", tip: "A threshold stencil: the photo in solid ink and paper, no greys (2 or 3 tones too)",
      size: 0.0022, texture: "none", tex: 0, spray: 0.09, words: "a high-contrast threshold stencil, solid black ink on white, street-art spray stencil" },
    { id: "lineart", icon: "✒️", label: "Separate line art", kind: "lineart", tip: "The drawing's lines on their own, on a see-through background (a transparent PNG), ready to colour underneath in another app. For drawings, comics and sketches; for a photo, try ✎ Pencil outline",
      words: "clean black line art on a white background, crisp outlines, no colour, no shading" },
    { id: "pointillism", icon: "⚫", label: "Dots", kind: "pointil", tip: "Pointillism: the picture made of separate dots of pure colour on light paper, a neighbouring hue now and then, which your eye mixes from a distance",
      size: 0.007, paper: "#f6f2e8", texture: "paper", tex: 0.12, sat: 0.3, words: "a pointillist painting made of small dots of pure colour" },
  ];
  const PAPERS = [
    { id: "auto", label: "The look's own" }, { id: "canvas", label: "Canvas" }, { id: "paper", label: "Paper" },
    { id: "rough", label: "Rough paper" }, { id: "none", label: "None (smooth)" },
  ];
  // the settings a beginner sees (0..1 or a multiplier), and the rest under "More controls"
  const DEFAULTS = { method: "exact", inkx: 1, brush: 1, detail: 0.5, texture: 1, colour: 0, length: 1, curve: 1, coverage: 1, variation: 0.5, lines: 1, paper: "auto", seed: 7,
                     level: 0.5, tones: 1, ink: "#121212", sheet: "#f4f1ea", clear: true, solid: true, hatch: 1, hatch_gap: 1, fade: null, split: false, split_at: 0.5 };  // (fade: the graphite looks edges; null = the look default)  // (◐ Stencil: threshold, 1-3 tones, its two colours)

  // ------------------------------------------------------------------ small helpers
  function rng(seed) { let s = (seed >>> 0) || 1; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
  function mkCanvas(w, h) {
    if (typeof OffscreenCanvas !== "undefined") return new OffscreenCanvas(w, h);
    const c = document.createElement("canvas"); c.width = w; c.height = h; return c;
  }
  // ✒️ grey-level dilate / erode (max / min over a square of radius r), separable: closing = erode(dilate(L)) fills in
  // dark lines thinner than about 2r, so closing − L is the lines alone (a "black-hat"), whatever colour is round them
  function rankFilter(src, w, h, r, useMax) {
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    const pick = useMax ? Math.max : Math.min;
    for (let y = 0; y < h; y++) {
      const o = y * w;
      for (let x = 0; x < w; x++) {
        let v = src[o + x];
        for (let k = Math.max(0, x - r), e = Math.min(w - 1, x + r); k <= e; k++) v = pick(v, src[o + k]);
        tmp[o + x] = v;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        let v = tmp[y * w + x];
        for (let k = Math.max(0, y - r), e = Math.min(h - 1, y + r); k <= e; k++) v = pick(v, tmp[k * w + x]);
        out[y * w + x] = v;
      }
    }
    return out;
  }
  // the plain average over a (2r+1)² square (one box pass, separable): the building block of the Kuwahara filter
  function boxMean(src, w, h, r) {
    r = Math.max(0, Math.round(r));
    if (!r) return src.slice();
    const t = new Float32Array(src.length), out = new Float32Array(src.length), d = 2 * r + 1;
    for (let y = 0; y < h; y++) {
      const o = y * w; let acc = 0;
      for (let x = -r; x <= r; x++) acc += src[o + Math.min(w - 1, Math.max(0, x))];
      for (let x = 0; x < w; x++) { t[o + x] = acc / d; acc += src[o + Math.min(w - 1, x + r + 1)] - src[o + Math.max(0, x - r)]; }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let y = -r; y <= r; y++) acc += t[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (let y = 0; y < h; y++) { out[y * w + x] = acc / d; acc += t[Math.min(h - 1, y + r + 1) * w + x] - t[Math.max(0, y - r) * w + x]; }
    }
    return out;
  }
  // 🎨 Kuwahara (M. Kuwahara et al., 1976): each pixel takes the average colour of the calmest of the four squares it
  // is a corner of, so areas go flat like paint and edges stay sharp (the base of 💧 washes and 💥 flat comic colour)
  function kuwahara(src, w, h, r) {
    const q = Math.max(1, Math.round(r / 2)), n = w * h, L2 = new Float32Array(n), Lc = new Float32Array(n);
    for (let i = 0; i < n; i++) { const l = 0.299 * src.R[i] + 0.587 * src.G[i] + 0.114 * src.B[i]; Lc[i] = l; L2[i] = l * l; }
    const mR = boxMean(src.R, w, h, q), mG = boxMean(src.G, w, h, q), mB = boxMean(src.B, w, h, q);
    const mL = boxMean(Lc, w, h, q), mL2 = boxMean(L2, w, h, q);
    const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let best = 1e9, bi = y * w + x;
      for (let k = 0; k < 4; k++) {
        const xx = Math.min(w - 1, Math.max(0, x + (k & 1 ? q : -q))), yy = Math.min(h - 1, Math.max(0, y + (k & 2 ? q : -q)));
        const j = yy * w + xx, v = mL2[j] - mL[j] * mL[j];
        if (v < best) { best = v; bi = j; }
      }
      const i = y * w + x; R[i] = mR[bi]; G[i] = mG[bi]; B[i] = mB[bi];
    }
    return { w, h, R, G, B };
  }
  function bilinear(arr, w, h, fx, fy) {
    const x0 = Math.min(w - 1, Math.max(0, Math.floor(fx))), y0 = Math.min(h - 1, Math.max(0, Math.floor(fy)));
    const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), ax = Math.min(1, Math.max(0, fx - x0)), ay = Math.min(1, Math.max(0, fy - y0));
    return (arr[y0 * w + x0] * (1 - ax) + arr[y0 * w + x1] * ax) * (1 - ay) + (arr[y1 * w + x0] * (1 - ax) + arr[y1 * w + x1] * ax) * ay;
  }
  const smooth01 = (a, b, v) => { const t = Math.min(1, Math.max(0, (v - a) / (b - a))); return t * t * (3 - 2 * t); };
  // a fast blur: three box passes (close to a Gaussian), separable, on one float channel
  function boxBlur(src, w, h, r) {
    r = Math.max(0, Math.round(r));
    if (!r) return src.slice();
    let a = src.slice(), b = new Float32Array(src.length);
    for (let pass = 0; pass < 3; pass++) {
      for (let y = 0; y < h; y++) {  // horizontal
        const o = y * w;
        let acc = 0;
        for (let x = -r; x <= r; x++) acc += a[o + Math.min(w - 1, Math.max(0, x))];
        for (let x = 0; x < w; x++) {
          b[o + x] = acc / (2 * r + 1);
          acc += a[o + Math.min(w - 1, x + r + 1)] - a[o + Math.max(0, x - r)];
        }
      }
      for (let x = 0; x < w; x++) {  // vertical
        let acc = 0;
        for (let y = -r; y <= r; y++) acc += b[Math.min(h - 1, Math.max(0, y)) * w + x];
        for (let y = 0; y < h; y++) {
          a[y * w + x] = acc / (2 * r + 1);
          acc += b[Math.min(h - 1, y + r + 1) * w + x] - b[Math.max(0, y - r) * w + x];
        }
      }
    }
    return a;
  }
  function blurRGB(img, r) {
    const { w, h, R, G, B } = img;
    return { w, h, R: boxBlur(R, w, h, r), G: boxBlur(G, w, h, r), B: boxBlur(B, w, h, r) };
  }
  // value noise (smooth, tileable enough) for paper, pigment and variation
  function noiseField(w, h, cell, seed) {
    const r = rng(seed), gw = Math.ceil(w / cell) + 2, gh = Math.ceil(h / cell) + 2, g = new Float32Array(gw * gh);
    for (let i = 0; i < g.length; i++) g[i] = r();
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const fy = y / cell, iy = fy | 0, ty = fy - iy, sy = ty * ty * (3 - 2 * ty);
      for (let x = 0; x < w; x++) {
        const fx = x / cell, ix = fx | 0, tx = fx - ix, sx = tx * tx * (3 - 2 * tx);
        const a = g[iy * gw + ix], b = g[iy * gw + ix + 1], c = g[(iy + 1) * gw + ix], d = g[(iy + 1) * gw + ix + 1];
        out[y * w + x] = (a + (b - a) * sx) * (1 - sy) + (c + (d - c) * sx) * sy;
      }
    }
    return out;
  }
  function fbm(w, h, cell, seed, oct = 3) {
    let out = new Float32Array(w * h), amp = 1, tot = 0;
    for (let o = 0; o < oct; o++) {
      const n = noiseField(w, h, Math.max(1, cell / (1 << o)), seed + o * 101);
      for (let i = 0; i < out.length; i++) out[i] += n[i] * amp;
      tot += amp; amp *= 0.5;
    }
    for (let i = 0; i < out.length; i++) out[i] /= tot;
    return out;
  }

  // ------------------------------------------------------------------ setup: done once per picture and size
  // pixels → float channels, luminance, the stroke direction field (smoothed structure tensor) and edge strength
  function analyse(imageData) {
    const { width: w, height: h, data } = imageData, n = w * h;
    const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n), L = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      R[i] = data[j] / 255; G[i] = data[j + 1] / 255; B[i] = data[j + 2] / 255;
      L[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];
    }
    const side = Math.max(w, h);
    const Ls = boxBlur(L, w, h, Math.max(1, side / 900));
    const xx = new Float32Array(n), xy = new Float32Array(n), yy = new Float32Array(n), mag = new Float32Array(n);
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = (Ls[i - w + 1] + 2 * Ls[i + 1] + Ls[i + w + 1]) - (Ls[i - w - 1] + 2 * Ls[i - 1] + Ls[i + w - 1]);
      const gy = (Ls[i + w - 1] + 2 * Ls[i + w] + Ls[i + w + 1]) - (Ls[i - w - 1] + 2 * Ls[i - w] + Ls[i - w + 1]);
      xx[i] = gx * gx; xy[i] = gx * gy; yy[i] = gy * gy; mag[i] = Math.sqrt(gx * gx + gy * gy);
    }
    const sr = Math.max(2, side / 160);  // (directions smoothed over a wide area: strokes flow, not jitter)
    const Sxx = boxBlur(xx, w, h, sr), Sxy = boxBlur(xy, w, h, sr), Syy = boxBlur(yy, w, h, sr);
    const ang = new Float32Array(n), coh = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const a = Sxx[i], b = Sxy[i], c = Syy[i];
      ang[i] = 0.5 * Math.atan2(2 * b, a - c) + Math.PI / 2;  // along the edges, not across them
      const t = Math.sqrt((a - c) * (a - c) + 4 * b * b);
      coh[i] = a + c > 1e-6 ? t / (a + c) : 0;
    }
    // the picture's own dark and light ends (5th and 95th percentile): drawings shade by these, so a dark photo
    // doesn't come out as solid black ink
    const hist = new Uint32Array(256);
    for (let i = 0; i < n; i++) hist[Math.min(255, (L[i] * 255) | 0)]++;
    let acc = 0, lo = 0, hi = 255;
    for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc < n * 0.05) lo = v; if (acc < n * 0.95) hi = v; }
    lo /= 255; hi = Math.max(lo + 0.1, hi / 255);
    const Ln = new Float32Array(n);
    for (let i = 0; i < n; i++) Ln[i] = Math.min(1, Math.max(0, (L[i] - lo) / (hi - lo)));
    return { w, h, R, G, B, L, Ln, ang, coh, mag: boxBlur(mag, w, h, 1), cache: {} };
  }
  function layer(A, key, make) { return A.cache[key] || (A.cache[key] = make()); }

  // ------------------------------------------------------------------ colour adjustments
  function tone(A, r, g, b, opt) {  // saturation ("Colour" slider and the look's own lift)
    const s = 1 + opt.sat, l = 0.299 * r + 0.587 * g + 0.114 * b;
    r = l + (r - l) * s; g = l + (g - l) * s; b = l + (b - l) * s;
    return [Math.min(1, Math.max(0, r)), Math.min(1, Math.max(0, g)), Math.min(1, Math.max(0, b))];
  }
  const hex = (r, g, b) => `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
  function parseHex(h) { const n = parseInt(String(h).slice(1), 16) || 0; return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]; }

  // ------------------------------------------------------------------ strokes (oil, thick paint, pastel, dots)
  function makeStrokes(A, look, o, scale) {
    const { w, h } = A, side = Math.max(w, h), r = rng(o.seed);
    const base = Math.max(1.2, side * look.size * o.brush);
    const strokes = [];
    const layers = look.layers;
    layers.forEach((k, li) => {
      const R0 = Math.max(1, base * k), ref = layer(A, "ref" + Math.round(R0), () => blurRGB(A, R0 * 0.5));
      const step = Math.max(1, R0 * (look.kind === "dots" ? 0.62 : 0.75) / o.coverage);
      // finer layers only where there's detail (edges): the Detail slider sets how much
      const thr = li === 0 ? -1 : 0.6 * (1 - o.detail) * (li === 1 ? 0.35 : 0.6);
      for (let y = step / 2; y < h; y += step) for (let x = step / 2; x < w; x += step) {
        const px = Math.min(w - 1, Math.max(0, x + (r() - 0.5) * step)), py = Math.min(h - 1, Math.max(0, y + (r() - 0.5) * step));
        const i = (py | 0) * w + (px | 0);
        if (A.mag[i] < thr) continue;
        let [cr, cg, cb] = tone(A, ref.R[i], ref.G[i], ref.B[i], o);
        const v = (r() - 0.5) * 0.12 * o.variation;  // a little colour difference from stroke to stroke
        cr += v; cg += v; cb += v;
        if (look.kind === "dots") {  // ⚫ pure colour: a nudge away from grey, and a neighbour hue now and then
          const j = r();
          if (j < 0.05 * o.variation) { const t = cr; cr = cg; cg = cb; cb = t; }
          strokes.push({ dot: true, x: px, y: py, r: R0 * (0.55 + 0.3 * r()), c: [cr, cg, cb] });
          continue;
        }
        const pts = [[px, py]], maxLen = R0 * look.len * o.length;
        let cx = px, cy = py, pdx = 0, pdy = 0, len = 0;
        for (let k2 = 0; k2 < 16 && len < maxLen; k2++) {
          const ii = (cy | 0) * w + (cx | 0);
          let dx = Math.cos(A.ang[ii]), dy = Math.sin(A.ang[ii]);
          if (dx * pdx + dy * pdy < 0) { dx = -dx; dy = -dy; }  // (keep going the same way)
          const ci = Math.min(h - 1, cy | 0) * w + Math.min(w - 1, cx | 0);
          const c = look.curve * o.curve * Math.min(1, 0.25 + A.coh[ci] * 1.3);  // how much the stroke bends to follow the picture (0: straight; in flat areas less, no curls)
          if (k2) { dx = pdx * (1 - c) + dx * c; dy = pdy * (1 - c) + dy * c; const m = Math.hypot(dx, dy) || 1; dx /= m; dy /= m; }
          const sl = R0 * 0.6;
          const nx = cx + dx * sl, ny = cy + dy * sl;
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) break;
          const ni = (ny | 0) * w + (nx | 0);
          const diff = Math.abs(ref.R[ni] - ref.R[i]) + Math.abs(ref.G[ni] - ref.G[i]) + Math.abs(ref.B[ni] - ref.B[i]);
          if (k2 > 1 && diff > 0.25) break;  // (a stroke stops at a colour edge, as a painter's does)
          cx = nx; cy = ny; pdx = dx; pdy = dy; len += sl;
          pts.push([cx, cy]);
        }
        strokes.push({ pts, r: R0, c: [cr, cg, cb], layer: li });
      }
    });
    // within each layer a natural order (not rows)
    for (let i = strokes.length - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      if (strokes[i].layer === strokes[j].layer) { const t = strokes[i]; strokes[i] = strokes[j]; strokes[j] = t; }
    }
    strokes.sort((a, b) => (a.layer || 0) - (b.layer || 0));
    return strokes;
  }
  const tick = () => new Promise((ok) => setTimeout(ok, 0));
  async function drawStrokes(x, strokes, look, o, scale, height, abort) {
    const r = rng(o.seed + 5);
    x.lineCap = "round"; x.lineJoin = "round";
    let t0 = Date.now();
    for (let si = 0; si < strokes.length; si++) {
      const s = strokes[si];
      if (Date.now() - t0 > 25) {  // (every 25 ms: let the window breathe, and stop if a slider moved again)
        await tick();
        if (abort && abort()) return false;
        t0 = Date.now();
      }
      if (s.dot) {
        x.fillStyle = hex(...s.c);
        x.beginPath(); x.arc(s.x * scale, s.y * scale, s.r * scale, 0, Math.PI * 2); x.fill();
        continue;
      }
      const bw = s.r * scale, nb = look.bristles;
      // the stroke's body, then its bristles: thin lines side by side, each a touch lighter or darker
      x.globalAlpha = look.alpha * 0.85;
      x.strokeStyle = hex(...s.c);
      x.lineWidth = bw * 1.1;
      path(x, s.pts, scale, 0, 0);
      x.stroke();
      for (let b = 0; b < nb; b++) {
        const off = ((b + 0.5) / nb - 0.5) * bw * 0.9, k = (r() - 0.5) * 0.18;
        x.globalAlpha = look.alpha * (look.chalk ? 0.45 : 0.6);
        x.strokeStyle = hex(Math.min(1, Math.max(0, s.c[0] + k)), Math.min(1, Math.max(0, s.c[1] + k)), Math.min(1, Math.max(0, s.c[2] + k)));
        x.lineWidth = Math.max(0.6, bw / nb * 0.9);
        path(x, s.pts, scale, off, r() * 0.2);
        x.stroke();
      }
      if (height) {  // 🎨 thick paint: each stroke raises the paint where it lies (shaded afterwards)
        height.globalAlpha = 0.35; height.strokeStyle = "#fff"; height.lineWidth = bw; height.lineCap = "round";
        path(height, s.pts, scale, 0, 0); height.stroke();
        height.globalAlpha = 0.25; height.lineWidth = Math.max(0.6, bw / nb);
        for (let b = 0; b < nb; b++) { path(height, s.pts, scale, ((b + 0.5) / nb - 0.5) * bw * 0.9, 0); height.stroke(); }
      }
    }
    x.globalAlpha = 1;
    return true;
  }
  function path(x, pts, scale, off, wob) {  // a stroke's centre line, moved sideways by off (a bristle)
    x.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i], q = pts[Math.min(pts.length - 1, i + 1)], pr = pts[Math.max(0, i - 1)];
      let dx = q[0] - pr[0], dy = q[1] - pr[1];
      const m = Math.hypot(dx, dy) || 1; dx /= m; dy /= m;
      const X = p[0] * scale - dy * off * (1 + wob), Y = p[1] * scale + dx * off * (1 + wob);
      if (i === 0) x.moveTo(X, Y); else x.lineTo(X, Y);
    }
    if (pts.length === 1) x.lineTo(pts[0][0] * scale + 0.5, pts[0][1] * scale);
  }

  // ------------------------------------------------------------------ lines (XDoG) for ink, pencil, comic, watercolour
  function xdog(A, sigma, p, eps, phi) {
    const { w, h, Ln: L } = A;  // (on the levelled picture: a dark photo gives lines, not black patches)
    return layer(A, `xdog${sigma.toFixed(2)}_${p}_${eps}_${phi}`, () => {
      const g1 = boxBlur(L, w, h, sigma), g2 = boxBlur(L, w, h, sigma * 1.6), out = new Float32Array(w * h);
      for (let i = 0; i < out.length; i++) {
        const d = (1 + p) * g1[i] - p * g2[i];
        out[i] = d >= eps ? 1 : 1 + Math.tanh(phi * (d - eps));
      }
      return out;
    });
  }

  // ------------------------------------------------------------------ the textures: canvas weave, paper, rough paper
  function surface(kind, w, h, scale, seed) {
    const out = new Float32Array(w * h);
    if (kind === "canvas") {
      const n = fbm(w, h, 5 * scale, seed, 2), f = 2 * Math.PI / Math.max(2.5, 3.2 * scale);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x, wx = Math.sin(x * f), wy = Math.sin(y * f);
        out[i] = 0.5 + 0.25 * (Math.abs(wx) - Math.abs(wy)) * (Math.sin((x + y) * f * 0.5) > 0 ? 1 : -1) + (n[i] - 0.5) * 0.5;
      }
    } else if (kind === "paper" || kind === "rough") {
      const n = fbm(w, h, (kind === "rough" ? 9 : 4) * scale, seed, 4);
      for (let i = 0; i < out.length; i++) out[i] = n[i];
    } else out.fill(0.5);
    return out;
  }
  // light from the top left on a height field: a multiplier around 1
  function emboss(hgt, w, h, amount) {
    const out = new Float32Array(w * h);
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      out[i] = 1 + amount * ((hgt[i - w - 1] - hgt[i + w + 1]) * 1.2);
    }
    for (let i = 0; i < w; i++) { out[i] = 1; out[(h - 1) * w + i] = 1; }
    for (let i = 0; i < h; i++) { out[i * w] = 1; out[i * w + w - 1] = 1; }
    return out;
  }

  // ------------------------------------------------------------------ painting a picture
  // A: analyse() of the picture at work size; outW/outH: the size to paint at (the preview, or the full picture);
  // abort(): true when a newer slider move came in (the preview stops, nothing half-drawn is shown)
  // ◩ half photo, half drawing: the photo across the lower-left half, cut on the diagonal with a thin white line
  // ✂ Remove the background: the subject's matte (from ✂ Cut out, a grey picture: white = subject) on the analysis,
  // at its own size; render() then makes everything outside it see-through, for every look
  function attachMask(A, matteImg) {
    const p = pixels(matteImg, Math.max(A.w, A.h)), d = p.data, m = new Float32Array(p.width * p.height);
    for (let i = 0, j = 0; i < m.length; i++, j += 4) m[i] = d[j] / 255;
    A.mask = { w: p.width, h: p.height, m };
    return A;
  }

  function applyMask(cv, A, outW, outH) {
    const M = A.mask, x = cv.getContext("2d"), im = x.getImageData(0, 0, outW, outH), d = im.data;
    const sx = M.w / outW, sy = M.h / outH;
    for (let Y = 0; Y < outH; Y++) {
      const my = Math.min(M.h - 1, Math.floor((Y + 0.5) * sy)) * M.w;
      for (let X = 0; X < outW; X++) {
        const a = M.m[my + Math.min(M.w - 1, Math.floor((X + 0.5) * sx))], j = (Y * outW + X) * 4 + 3;
        d[j] = Math.round(d[j] * a);
      }
    }
    x.putImageData(im, 0, 0);
  }

  async function render(A, lookId, opts, outW, outH, abort) {
    const cv = await renderLook(A, lookId, opts, outW, outH, abort);
    if (cv && opts && opts.nobg && A.mask) applyMask(cv, A, outW, outH);  // ✂ (before ◩ Half photo: the photo half keeps its background)
    if (!cv || !(opts && opts.split)) return cv;
    const src = mkCanvas(A.w, A.h), sx = src.getContext("2d"), im = sx.createImageData(A.w, A.h), d = im.data;
    for (let i = 0, j = 0; i < A.w * A.h; i++, j += 4) { d[j] = A.R[i] * 255; d[j + 1] = A.G[i] * 255; d[j + 2] = A.B[i] * 255; d[j + 3] = 255; }
    sx.putImageData(im, 0, 0);
    const x = cv.getContext("2d"), t = Math.min(0.9, Math.max(0.1, opts.split_at == null ? 0.5 : opts.split_at));
    const a = [outW * (t + 0.3), 0], b = [outW * (t - 0.3), outH];  // (a slanted line: top more to the right)
    x.save(); x.beginPath(); x.moveTo(0, 0); x.lineTo(a[0], a[1]); x.lineTo(b[0], b[1]); x.lineTo(0, outH); x.closePath(); x.clip();
    x.imageSmoothingQuality = "high"; x.drawImage(src, 0, 0, outW, outH); x.restore();
    x.save(); x.strokeStyle = "#fff"; x.lineWidth = Math.max(2, outW / 300); x.shadowColor = "rgba(0,0,0,.45)"; x.shadowBlur = Math.max(2, outW / 200);
    x.beginPath(); x.moveTo(a[0], a[1]); x.lineTo(b[0], b[1]); x.stroke(); x.restore();
    return cv;
  }

  async function renderLook(A, lookId, opts, outW, outH, abort) {
    const look = LOOKS.find((l) => l.id === lookId) || LOOKS[0];
    const o = Object.assign({}, DEFAULTS, opts || {});
    o.sat = (look.sat || 0) + o.colour * 0.6;
    const { w, h } = A, scale = outW / w;
    const cv = mkCanvas(outW, outH), x = cv.getContext("2d");
    const tex = o.paper === "auto" ? look.texture : o.paper;
    const texAmt = (look.tex || 0) * o.texture;
    const lineAmt = (look.lines || 0) * o.lines;
    const px = (fn) => {  // a whole-picture pass, pixel by pixel, at the output size (sampling the work size)
      const img = x.createImageData(outW, outH), d = img.data;
      for (let Y = 0; Y < outH; Y++) {
        const sy = Math.min(h - 1, (Y / scale) | 0);
        for (let X = 0; X < outW; X++) {
          const i = sy * w + Math.min(w - 1, (X / scale) | 0), j = (Y * outW + X) * 4;
          const c = fn(i, X, Y);
          d[j] = c[0] * 255; d[j + 1] = c[1] * 255; d[j + 2] = c[2] * 255; d[j + 3] = 255;
        }
      }
      x.putImageData(img, 0, 0);
    };

    if (look.kind === "strokes" || look.kind === "dots") {
      if (look.bg === "blur") {  // under the strokes: the picture, very soft (no white gaps)
        const b = layer(A, "under" + Math.round(look.size * 1000 * o.brush), () => blurRGB(A, Math.max(w, h) * look.size * o.brush));
        px((i) => tone(A, b.R[i], b.G[i], b.B[i], o));
      } else {
        x.fillStyle = look.paper || "#fbfaf6"; x.fillRect(0, 0, outW, outH);
      }
      if (abort && abort()) return null;
      const strokes = layer(A, `strokes_${look.id}_${o.brush}_${o.detail}_${o.length}_${o.curve}_${o.coverage}_${o.variation}_${o.colour}_${o.seed}`,
        () => makeStrokes(A, look, o, scale));
      if (abort && abort()) return null;
      let H = null;
      if (look.relief) { H = mkCanvas(outW, outH).getContext("2d"); H.fillStyle = "#000"; H.fillRect(0, 0, outW, outH); }
      if (!(await drawStrokes(x, strokes, look, o, scale, H, abort))) return null;
      // the surface: canvas weave or paper (and, for thick paint, the paint's own relief), lit from the top left
      if (texAmt > 0 || H) {
        const img = x.getImageData(0, 0, outW, outH), d = img.data;
        const S = texAmt > 0 ? surface(tex, outW, outH, Math.max(1, outW / 1200), 11) : null;
        let hgt = null;
        if (H) {
          const hd = H.getImageData(0, 0, outW, outH).data; hgt = new Float32Array(outW * outH);
          for (let i = 0; i < hgt.length; i++) hgt[i] = hd[i * 4] / 255;
          hgt = boxBlur(hgt, outW, outH, Math.max(1, outW / 900));
        }
        const E1 = S ? emboss(S, outW, outH, 0.9 * texAmt) : null, E2 = hgt ? emboss(hgt, outW, outH, 3.2 * look.relief) : null;
        for (let i = 0, j = 0; i < outW * outH; i++, j += 4) {
          let k = 1;
          if (E1) k *= E1[i];
          if (E2) k *= E2[i];
          if (look.chalk && S) {  // 🖍 pastel skips the paper's hollows: the paper shows through there
            const show = Math.max(0, Math.min(1, (0.42 - S[i]) * 2.2 * texAmt));
            const p = parseHex(look.paper);
            d[j] = d[j] * (1 - show) + p[0] * 255 * show; d[j + 1] = d[j + 1] * (1 - show) + p[1] * 255 * show; d[j + 2] = d[j + 2] * (1 - show) + p[2] * 255 * show;
          }
          d[j] *= k; d[j + 1] *= k; d[j + 2] *= k;
        }
        x.putImageData(img, 0, 0);
      }
      return cv;
    }

    const side = Math.max(w, h), S = texAmt > 0 ? layer(A, "surf" + tex, () => surface(tex, w, h, Math.max(1, w / 1200), 11)) : null;
    const E = S ? layer(A, "emb" + tex + texAmt.toFixed(2), () => emboss(S, w, h, 0.9 * texAmt)) : null;
    const sz = Math.max(1, side * look.size * o.brush);

    if (look.kind === "flatbrush") {  // 🖼 🎨 alla prima oil: flat, square-ended brush marks laid as planes of colour
      // Coarse to fine (after Hertzmann 1998, with flat brushes): big marks cover everything, smaller ones only where the
      // painting so far is still far from the picture (so big planes stay big); each mark is a flat, square-ended stroke
      // along the form in one mixed colour, with bristle streaks; the paint's thickness is kept as a height and lit
      // from the top left (Thick paint: much thicker, palette-knife marks, with shine)
      const n = outW * outH, rr = rng(o.seed + 31);
      const kr = Math.max(2, Math.round(side * 0.0045));
      const K = layer(A, "fbK" + kr, () => blurRGB(kuwahara(A, w, h, kr), Math.max(1, kr * 0.4)));
      if (abort && abort()) return null;
      const dirF = layer(A, "mkD2", () => {
        const c = new Float32Array(w * h), s2 = new Float32Array(w * h);
        for (let i = 0; i < c.length; i++) { const wt = A.coh[i] * Math.min(1, A.mag[i] * 4); c[i] = Math.cos(2 * A.ang[i]) * wt; s2[i] = Math.sin(2 * A.ang[i]) * wt; }
        const cb = boxBlur(c, w, h, side / 60), sb = boxBlur(s2, w, h, side / 60), ph = new Float32Array(w * h);
        for (let i = 0; i < ph.length; i++) ph[i] = 0.5 * Math.atan2(sb[i] + 0.06, cb[i] + 0.03);
        return ph;
      });
      const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n), Ht = new Float32Array(n);
      { const ground = layer(A, "fbBg" + kr, () => blurRGB(K, side / 40));  // (a thin, loose underpainting)
        for (let Y = 0; Y < outH; Y++) for (let X = 0; X < outW; X++) {
          const i = Math.min(h - 1, (Y / scale) | 0) * w + Math.min(w - 1, (X / scale) | 0), j = Y * outW + X;
          const t = tone(A, ground.R[i], ground.G[i], ground.B[i], o); R[j] = t[0]; G[j] = t[1]; B[j] = t[2];
        } }
      // Texture (Smooth ↔ Rough) is how much the paint stands up: the raised ridges and the bristle streaks in each mark
      // (as well as the canvas weave): Smooth is flat, blended paint; Rough is heavy, streaky paint
      const tx = Math.max(0, o.texture == null ? 1 : o.texture);
      const thick = (look.relief || 0.4) * Math.min(3, tx), sizes = look.layers || [1, 0.55, 0.3];
      const g0 = Math.max(4, side * look.size * o.brush) * scale;
      const thr = 0.12 * (1.6 - Math.min(1.5, o.detail));
      for (let pi = 0; pi < sizes.length; pi++) {
        const gg = Math.max(2.5, g0 * sizes[pi]), cc = Math.ceil(outW / gg) + 2, rw = Math.ceil(outH / gg) + 2;
        const order = [];
        for (let gy = -1; gy < rw; gy++) for (let gx = -1; gx < cc; gx++) order.push([(gx + rr()) * gg, (gy + rr()) * gg]);
        for (let q = order.length - 1; q > 0; q--) { const z = (rr() * (q + 1)) | 0; const t = order[q]; order[q] = order[z]; order[z] = t; }  // (laid in random order)
        for (const [cx, cy] of order) {
          const X0 = Math.min(outW - 1, Math.max(0, cx | 0)), Y0 = Math.min(outH - 1, Math.max(0, cy | 0)), j0 = Y0 * outW + X0;
          const sx = Math.min(w - 1, Math.max(0, (cx / scale) | 0)), sy = Math.min(h - 1, Math.max(0, (cy / scale) | 0)), i = sy * w + sx;
          let [cr, cg, cb] = tone(A, K.R[i], K.G[i], K.B[i], o);
          if (pi > 0 && Math.abs(cr - R[j0]) + Math.abs(cg - G[j0]) + Math.abs(cb - B[j0]) < thr * (1 + pi * 0.3)) continue;
          const v = (rr() - 0.5) * 0.09 * (0.4 + o.variation), hv = (rr() - 0.5) * 0.04 * (0.4 + o.variation);
          cr = Math.min(1, Math.max(0, cr + v + hv)); cg = Math.min(1, Math.max(0, cg + v)); cb = Math.min(1, Math.max(0, cb + v - hv));
          const flat = 1 - Math.min(1, A.coh[i] * 1.5);  // (flat areas: longer, calmer marks in one broad direction, as painters lay a background)
          const a = dirF[i] + (rr() - 0.5) * (0.3 - 0.12 * flat), ca = Math.cos(a), sa = Math.sin(a);
          const L = gg * (look.len || 1.6) * (0.7 + rr() * 0.7) * (1 + flat * 1.1) * (o.length || 1), ww = gg * (0.42 + rr() * 0.16);
          const x0 = cx - ca * L / 2, y0 = cy - sa * L / 2, seedS = rr() * 100, load = 0.75 + rr() * 0.25;
          const bx0 = Math.max(0, Math.floor(Math.min(x0, x0 + ca * L) - ww - 1)), bx1 = Math.min(outW - 1, Math.ceil(Math.max(x0, x0 + ca * L) + ww + 1));
          const by0 = Math.max(0, Math.floor(Math.min(y0, y0 + sa * L) - ww - 1)), by1 = Math.min(outH - 1, Math.ceil(Math.max(y0, y0 + sa * L) + ww + 1));
          const bristle = Math.max(1.2, ww / 4);
          for (let Y = by0; Y <= by1; Y++) for (let X = bx0; X <= bx1; X++) {
            const dx = X + 0.5 - x0, dy = Y + 0.5 - y0, along = dx * ca + dy * sa, acr = -dx * sa + dy * ca;
            if (along < -0.5 || along > L + 0.5) continue;
            const d = Math.abs(acr);
            // flat brush: square ends and straight sides (a soft pixel at the edge), the paint thinning towards its end
            let cv2 = Math.min(1, ww - d + 0.5) * Math.min(1, along + 0.5) * Math.min(1, L - along + 0.5);
            if (cv2 <= 0) continue;
            const t = along / L, sv = ((Math.sin(Math.floor(acr / bristle + seedS) * 12.9898 + seedS) * 43758.5453) % 1 + 1) % 1;
            const dry = t > 0.65 ? smooth01(0.15, 0.55, sv + (1 - t) * 1.4 - 0.2 + load - 0.75) : 1;  // (the end of the stroke drags dry)
            cv2 *= dry * (0.9 + 0.1 * load);
            const k = 1 + (sv - 0.5) * 0.08 * Math.min(3, tx) * 1.4, j = Y * outW + X;
            R[j] += (cr * k - R[j]) * cv2; G[j] += (cg * k - G[j]) * cv2; B[j] += (cb * k - B[j]) * cv2;
            const hh = thick * (0.55 + 0.45 * sv) * (0.6 + 0.4 * (1 - t)) * (0.7 + 0.3 * Math.min(1, (ww - d) / 2));  // (ridges along the bristles)
            Ht[j] = Ht[j] * (1 - cv2 * 0.85) + hh * cv2;
          }
        }
        if (abort && abort()) return null;
      }
      // the paint's surface lit from the top left (and, for thick paint, a little shine on the ridges)
      const Hb = boxBlur(Ht, outW, outH, Math.max(1, outW / 800));
      const sh = (look.shine || 0) * 1;
      px((i, X, Y) => {
        const j = Y * outW + X, xm = Math.max(0, X - 1), ym = Math.max(0, Y - 1), xp = Math.min(outW - 1, X + 1), yp = Math.min(outH - 1, Y + 1);
        const gx = Hb[Y * outW + xp] - Hb[Y * outW + xm], gy = Hb[yp * outW + X] - Hb[ym * outW + X];
        const lit = 1 - (gx + gy) * 0.9 * (look.lightK || 2.2) * scale ** 0;
        let r = R[j] * lit, g = G[j] * lit, b = B[j] * lit;
        if (sh > 0) { const s = Math.max(0, -(gx + gy) * 6 - 0.15) * sh; r += s; g += s; b += s * 0.95; }
        const e = E ? E[i] : 1;
        return [Math.min(1, r * e), Math.min(1, g * e), Math.min(1, b * e)];
      });
      return cv;
    }

    if (look.kind === "chalk" || look.kind === "pointil") {  // 🖍 soft pastel on toned paper · ⚫ pointillist dots
      const chalk = look.kind === "chalk", n = outW * outH, rr = rng(o.seed + 23);
      const paper = parseHex(look.paper || (chalk ? "#cfc3ad" : "#f6f2e8"));
      const R = new Float32Array(n).fill(paper[0]), G = new Float32Array(n).fill(paper[1]), B = new Float32Array(n).fill(paper[2]);
      const col = layer(A, "mkC" + Math.round(side / 300), () => blurRGB(A, Math.max(1, side / 300)));
      const tooth = layer(A, "mkT", () => fbm(w, h, Math.max(1, side / 520), 61, 2));
      const dirF = layer(A, "mkD", () => {
        const c = new Float32Array(w * h), s2 = new Float32Array(w * h);
        for (let i = 0; i < c.length; i++) { const wt = A.coh[i] * Math.min(1, A.mag[i] * 4); c[i] = Math.cos(2 * A.ang[i]) * wt; s2[i] = Math.sin(2 * A.ang[i]) * wt; }
        const cb = boxBlur(c, w, h, side / 40), sb = boxBlur(s2, w, h, side / 40), ph = new Float32Array(w * h);
        for (let i = 0; i < ph.length; i++) ph[i] = 0.5 * Math.atan2(sb[i] + 0.04, cb[i]);
        return ph;
      });
      const g = Math.max(3, side * (chalk ? 0.012 : 0.0068) * o.brush) * scale, cols = Math.ceil(outW / g) + 2, rows = Math.ceil(outH / g) + 2;
      const passes = chalk ? [0.75, 0.5, 0.32] : [1, 0.72];
      for (let pi = 0; pi < passes.length; pi++) {
        const gg = g * passes[pi] * (chalk ? 1 : 1);
        const cc = Math.ceil(outW / gg) + 2, rw = Math.ceil(outH / gg) + 2;
        for (let gy = -1; gy < rw; gy++) for (let gx = -1; gx < cc; gx++) {
          const cx = (gx + rr()) * gg, cy = (gy + rr()) * gg;
          const sx = Math.min(w - 1, Math.max(0, (cx / scale) | 0)), sy = Math.min(h - 1, Math.max(0, (cy / scale) | 0)), i = sy * w + sx;
          if (pi > 0 && A.mag[i] < (chalk ? 0.02 : 0.015) * (1.6 - Math.min(1.5, o.detail)) / pi && (chalk || A.L[i] > 0.35)) continue;  // (dots: the darks get the second pass too)  // (the finer passes only where there's detail)
          let [cr, cg, cb] = tone(A, col.R[i], col.G[i], col.B[i], o);
          const v = (rr() - 0.5) * 0.16 * (0.4 + o.variation);
          if (!chalk) {  // ⚫ pure colour: pushed away from grey, a neighbouring hue now and then (the eye mixes them)
            const l = 0.299 * cr + 0.587 * cg + 0.114 * cb, k = 1.45;
            cr = l + (cr - l) * k; cg = l + (cg - l) * k; cb = l + (cb - l) * k;
            const j = rr();
            if (j < 0.12 * (0.5 + o.variation)) { cr += 0.12; cb -= 0.08; } else if (j < 0.24 * (0.5 + o.variation)) { cb += 0.12; cr -= 0.08; }
          }
          cr = Math.min(1, Math.max(0, cr + v)); cg = Math.min(1, Math.max(0, cg + v)); cb = Math.min(1, Math.max(0, cb + v));
          if (chalk) {  // 🖍 a short, wide chalk stroke along the shapes
            const a = dirF[i] + (rr() - 0.5) * 0.5, ca = Math.cos(a), sa = Math.sin(a);
            const L = gg * (2.4 + rr() * 1.4) * Math.min(2, o.length || 1), ww = gg * (0.6 + rr() * 0.2);
            const x0 = cx - ca * L / 2, y0 = cy - sa * L / 2;
            const bx0 = Math.max(0, Math.floor(Math.min(x0, x0 + ca * L) - ww - 1)), bx1 = Math.min(outW - 1, Math.ceil(Math.max(x0, x0 + ca * L) + ww + 1));
            const by0 = Math.max(0, Math.floor(Math.min(y0, y0 + sa * L) - ww - 1)), by1 = Math.min(outH - 1, Math.ceil(Math.max(y0, y0 + sa * L) + ww + 1));
            const press = 0.75 + rr() * 0.25, seedS = rr() * 100;
            { const v2 = (rr() - 0.5) * 0.22; cr = Math.min(1, Math.max(0, cr + v2)); cg = Math.min(1, Math.max(0, cg + v2 * 0.9)); cb = Math.min(1, Math.max(0, cb + v2 * 0.8)); }  // (each stroke a slightly different stick)
            for (let Y = by0; Y <= by1; Y++) for (let X = bx0; X <= bx1; X++) {
              const dx = X + 0.5 - x0, dy = Y + 0.5 - y0, t = (dx * ca + dy * sa) / L;
              if (t < 0 || t > 1) continue;
              const d = Math.abs(-dx * sa + dy * ca), half = ww * Math.pow(Math.sin(Math.PI * t), 0.3);
              let cv2 = Math.min(1, half - d + 0.5);
              if (cv2 <= 0) continue;
              const ti = Math.min(h - 1, (Y / scale) | 0) * w + Math.min(w - 1, (X / scale) | 0);
              // the chalk drags into streaks along the stroke (grain across it), and skips the paper's hollows (Texture)
              const across = (-dx * sa + dy * ca) * 1.3 + seedS, sv = ((Math.sin(Math.floor(across) * 12.9898 + seedS) * 43758.5453) % 1 + 1) % 1;
              const grainV = 0.6 * sv + 0.4 * tooth[ti] + (press - 0.75) * 0.5;
              cv2 *= smooth01(0.2 + 0.14 * o.texture, 0.42 + 0.12 * o.texture, grainV) * press;
              const j = Y * outW + X;
              R[j] += (cr - R[j]) * cv2; G[j] += (cg - G[j]) * cv2; B[j] += (cb - B[j]) * cv2;
            }
          } else {  // ⚫ a round dot with a soft edge
            const rad = gg * (0.36 + rr() * 0.1);
            const bx0 = Math.max(0, Math.floor(cx - rad - 1)), bx1 = Math.min(outW - 1, Math.ceil(cx + rad + 1));
            const by0 = Math.max(0, Math.floor(cy - rad - 1)), by1 = Math.min(outH - 1, Math.ceil(cy + rad + 1));
            for (let Y = by0; Y <= by1; Y++) for (let X = bx0; X <= bx1; X++) {
              const cv2 = Math.min(1, rad - Math.hypot(X + 0.5 - cx, Y + 0.5 - cy) + 0.5);
              if (cv2 <= 0) continue;
              const j = Y * outW + X;
              R[j] += (cr - R[j]) * cv2 * 0.95; G[j] += (cg - G[j]) * cv2 * 0.95; B[j] += (cb - B[j]) * cv2 * 0.95;
            }
          }
        }
        if (abort && abort()) return null;
      }
      px((i, X, Y) => {
        const j = Y * outW + X, e = E ? E[i] : 1;
        return [Math.min(1, R[j] * e), Math.min(1, G[j] * e), Math.min(1, B[j] * e)];
      });
      return cv;
    }

    if (look.kind === "watercolor") {  // 💧 watercolour built up in transparent glazes, the way a painter does it
      // The picture is simplified (Kuwahara) and split by brightness into a few glazes, lightest first: each glaze is a
      // flat, hard-edged wash shape (its edge wobbling, as paint spreads on wet paper) laid over the ones under it, so
      // the darks build up where they overlap. Each wash is a little darker at its edge where the pigment dried, its
      // colour bleeds slightly past the shape, the darks granulate in the paper's tooth, the lightest parts are left as
      // white paper, the picture fades out at its edges (Edges), a light pencil drawing shows under it (Outlines) and
      // a few drops are splattered (Variation)
      const kr = Math.max(2, Math.round(side * 0.0048 * o.brush * (1.6 - Math.min(1.5, o.detail))));
      const K = layer(A, "wcK" + kr, () => blurRGB(kuwahara(kuwahara(A, w, h, kr), w, h, Math.max(2, kr * 0.6)), Math.max(1, kr * 0.3)));
      if (abort && abort()) return null;
      const nG = 3 + Math.round(Math.min(1.5, o.detail) * 2);  // (Detail: more glazes)
      const cuts = Array.from({ length: nG }, (_, k) => 0.86 - (0.7 * k) / (nG - 1 || 1));
      const gkey = "wcG" + kr + "_" + nG + "_" + o.seed;
      const G = layer(A, gkey, () => {  // the glazes: per glaze a soft-cornered, hard-edged mask and its dried-edge rim
        const n = w * h, KL = new Float32Array(n);
        for (let i = 0; i < n; i++) KL[i] = 0.299 * K.R[i] + 0.587 * K.G[i] + 0.114 * K.B[i];
        // (brightness spread over the picture's own range, 2nd to 98th percentile: a grey photo still gets white paper)
        const hist = new Uint32Array(256);
        for (let i = 0; i < n; i++) hist[Math.min(255, (KL[i] * 255) | 0)]++;
        let acc = 0, lo = 0, hi = 255;
        for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc < n * 0.02) lo = v; if (acc < n * 0.98) hi = v; }
        lo /= 255; hi = Math.max(lo + 0.15, hi / 255);
        const Ls = boxBlur(KL, w, h, Math.max(1.5, side / 320 * Math.max(0.5, o.brush)));  // (bigger, simpler wash shapes)
        for (let i = 0; i < n; i++) Ls[i] = Math.min(1, Math.max(0, (Ls[i] - lo) / (hi - lo)));
        const out = [];
        for (let k = 0; k < nG; k++) {
          const nz = fbm(w, h, side / 16, 101 + k * 7 + (o.seed % 50), 2), m = new Float32Array(n);
          const t = cuts[k], soft = 0.02;
          for (let i = 0; i < n; i++) m[i] = smooth01(-soft, soft, t - (Ls[i] + (nz[i] - 0.5) * 0.06));
          // (specks and slivers smaller than a brush mark are cleaned away: clean washes, not a noisy cut-out)
          const mc = boxBlur(m, w, h, Math.max(1.5, side / 240));
          for (let i = 0; i < n; i++) m[i] = smooth01(0.38, 0.62, mc[i]);
          const b = boxBlur(m, w, h, Math.max(1.5, side / 260)), rim = new Float32Array(n);
          for (let i = 0; i < n; i++) rim[i] = Math.min(1, Math.max(0, (m[i] - b[i]) * 2.4));
          out.push({ m, rim });
        }
        return out;
      });
      if (abort && abort()) return null;
      const tint = layer(A, "wcT" + kr, () => blurRGB(K, Math.max(2, side / 90)));  // (colour bleeds past the shapes)
      const gran = layer(A, "wcGr", () => fbm(w, h, Math.max(1, side / 380), 81, 2));
      const bloom = layer(A, "wcB" + o.seed, () => fbm(w, h, side / 10, 71 + (o.seed % 97), 3));
      const ln = lineAmt > 0 ? xdog(A, Math.max(0.8, side / 1100), 18, 0.55, 10) : null;
      const brk = ln ? layer(A, "wcBr", () => fbm(w, h, side / 120, 55, 2)) : null;
      const fade = o.fade == null ? (look.fade ?? 0.45) : o.fade, varA = 0.5 + o.variation;
      const P = [0.985, 0.978, 0.962], alpha = 0.42;
      px((i, X, Y) => {
        const xx = X / scale, yy = Y / scale;
        // the glaze colour: the picture's colour here, lifted to a mid value (each glaze is transparent; overlaps darken)
        let [tr, tg, tb] = tone(A, tint.R[i] * 0.5 + K.R[i] * 0.5, tint.G[i] * 0.5 + K.G[i] * 0.5, tint.B[i] * 0.5 + K.B[i] * 0.5, o);
        const tl = 0.299 * tr + 0.587 * tg + 0.114 * tb, up = Math.min(2.2, 0.62 / Math.max(0.05, tl));
        tr = Math.min(1, tr * up); tg = Math.min(1, tg * up); tb = Math.min(1, tb * up);
        let r = P[0], g = P[1], b = P[2];
        const flow = 0.85 + (bloom[i] - 0.5) * 0.5 * varA;
        for (let k = 0; k < nG; k++) {
          const gm = G[k].m[i];
          if (gm <= 0.002) break;  // (the glazes nest: a darker one only where the lighter ones are)
          const d = gm * alpha * flow * (1 + 0.9 * G[k].rim[i]);
          r *= 1 - d * (1 - tr); g *= 1 - d * (1 - tg); b *= 1 - d * (1 - tb);
          const dk = d * 0.55;  // (each glaze also darkens a little: the darks come from overlapping)
          r *= 1 - dk * 0.5; g *= 1 - dk * 0.5; b *= 1 - dk * 0.5;
        }
        const l = 0.299 * r + 0.587 * g + 0.114 * b;
        const gr = 1 - Math.max(0, gran[i] - 0.5) * 0.4 * Math.max(0.3, texAmt) * (1 - l);  // granulation in the darks (only darker: no white flecks)
        r *= gr; g *= gr; b *= gr;
        let paper = 0;
        if (fade > 0.01) {
          const ex = Math.min(xx, w - 1 - xx) / w, ey = Math.min(yy, h - 1 - yy) / h;
          const m = Math.min(ex, ey) + (bloom[i] - 0.5) * 0.04;
          paper = 1 - smooth01(0, 0.09 * fade + 0.005, m);
        }
        r += (P[0] - r) * paper; g += (P[1] - g) * paper; b += (P[2] - b) * paper;
        if (ln && brk[i] > 0.3) { const v = 1 - (1 - ln[i]) * Math.min(1, lineAmt * 0.75); r *= v; g *= v; b *= v; }  // (a broken pencil line)
        const e = E ? E[i] : 1;
        return [Math.min(1, r * e), Math.min(1, g * e), Math.min(1, b * e)];
      });
      const nd = Math.round(o.variation * 46), rr = rng(o.seed + 5);
      for (let k = 0; k < nd; k++) {
        const sx = rr() * w, sy = rr() * h, j = Math.min(w * h - 1, (sy | 0) * w + (sx | 0));
        if (!G[0].m[j]) continue;
        const c = tone(A, K.R[j], K.G[j], K.B[j], o), rad = (0.6 + rr() * 2.4) * side / 900 * scale;
        x.globalAlpha = 0.3 + rr() * 0.35; x.fillStyle = hex(c[0] * 0.85, c[1] * 0.85, c[2] * 0.85);
        x.beginPath(); x.arc(sx * scale, sy * scale, rad, 0, Math.PI * 2); x.fill();
      }
      x.globalAlpha = 1;
      return cv;
    }

    if (look.kind === "engrave") {  // 🖋 🪵 engraving-style hatching: parallel lines that follow the shapes
      // the lines run along the picture's own edges (a widely smoothed structure tensor; flat areas fall back to a
      // diagonal), blended between four directions so they bend smoothly; each line is as thick as the tone is dark,
      // a second set crosses it in the darker tones and a third in the darkest, the very darkest go solid; bold
      // outlines on top. Colour → hand-tinted: flat, light colour under the lines, like an old coloured print
      const tr = Math.max(1, side * 0.0022 * (1.6 - Math.min(1.5, o.detail)));
      // (the tones half evened out (histogram equalisation): a photo's mid-tones get hatched, not left white)
      const T = layer(A, "egT" + tr.toFixed(1), () => {
        const t = boxBlur(A.L, w, h, tr), hist = new Float64Array(256);  // (the picture's own brightness: the levelled one clips a lit face to white)
        for (let i = 0; i < t.length; i++) hist[Math.min(255, (t[i] * 255) | 0)]++;
        for (let v = 1; v < 256; v++) hist[v] += hist[v - 1];
        // and local contrast (each spot against its surroundings): a lit face against a dark room still gets its shading
        const R = side / 14, m = boxBlur(t, w, h, R), sq = new Float32Array(t.length);
        for (let i = 0; i < t.length; i++) sq[i] = t[i] * t[i];
        const m2 = boxBlur(sq, w, h, R), out = new Float32Array(t.length);
        for (let i = 0; i < t.length; i++) {
          const sd = Math.sqrt(Math.max(0, m2[i] - m[i] * m[i])), loc = Math.min(1, Math.max(0, t[i] + (t[i] - m[i]) * 0.5 / (2.6 * sd + 0.1)));  // (a flat area keeps its own tone)
          out[i] = 0.35 * t[i] + 0.3 * hist[Math.min(255, (t[i] * 255) | 0)] / t.length + 0.35 * loc;
        }
        return out;
      });
      const dir = layer(A, "egD", () => {
        const n = w * h, c = new Float32Array(n), s2 = new Float32Array(n);
        for (let i = 0; i < n; i++) { const wt = A.coh[i] * Math.min(1, A.mag[i] * 4); c[i] = Math.cos(2 * A.ang[i]) * wt; s2[i] = Math.sin(2 * A.ang[i]) * wt; }
        const cb = boxBlur(c, w, h, side / 32), sb = boxBlur(s2, w, h, side / 32), ph = new Float32Array(n);
        for (let i = 0; i < n; i++) ph[i] = 0.5 * Math.atan2(sb[i] + 0.03, cb[i]);  // (+0.03: flat areas lean to 45°)
        return ph;
      });
      if (abort && abort()) return null;
      const wig = layer(A, "egW", () => fbm(w, h, side / 60, 41, 2));
      const grain = texAmt > 0 ? layer(A, "egG", () => fbm(w, h, Math.max(1, side / 600), 43, 2)) : null;
      const ln = lineAmt > 0 ? xdog(A, Math.max(0.9, side / 950) * Math.min(2, o.brush), 24, 0.4, 45) : null;
      const sp = Math.max(2.4, side * 0.0042 * (look.gap || 1) * (o.hatch_gap || 1));
      const hz = Math.max(0, o.hatch == null ? 1 : o.hatch), wt = (look.weight || 1) * Math.sqrt(o.brush);
      const aa = 1 / (sp * Math.max(scale, 0.5));
      const tint = Math.max(0, o.colour) > 0.02 && !look.bw ? Math.min(1, o.colour * 1.6) : 0;
      const K = tint ? layer(A, "egK", () => blurRGB(kuwahara(A, w, h, Math.max(2, side * 0.004)), Math.max(1, side / 500))) : null;
      const inkC = look.bw ? [0.07, 0.065, 0.06] : [0.1, 0.085, 0.07], P = look.bw ? [0.985, 0.98, 0.968] : [0.975, 0.962, 0.93];
      const ANG = [0, Math.PI / 4, Math.PI / 2, 3 * Math.PI / 4];
      const set = (xx, yy, ph, off, hw, wob) => {  // ink cover of one set of parallel lines at this spot
        if (hw <= 0) return 0;
        let cov = 0, ws = 0;
        for (let k = 0; k < 4; k++) {
          const a = ANG[k], wk = Math.pow(Math.max(0, Math.cos(2 * (ph + off - a))), 5);
          if (wk < 1e-3) continue;
          const u = (-xx * Math.sin(a) + yy * Math.cos(a)) / sp + wob, d = Math.abs(u - Math.round(u));
          cov += wk * Math.min(1, Math.max(0, (hw - d) / aa + 0.5)); ws += wk;
        }
        return ws ? cov / ws : 0;
      };
      if (look.scratch) {  // 🖋 pen and ink: thousands of short tapered pen strokes, laid in patches that follow the form
        // (scratchboard / pen illustration: each patch of strokes runs along the shapes, nearby patches turn a little
        // so they read as separate strokes of the pen; darker tones get more strokes, crossing ones, then solid black)
        const ink2 = new Float32Array(outW * outH), rr = rng(o.seed + 11);
        // ✏️ pencil: soft, see-through strokes that layer (each one darkens what's under it), in graphite grey or the
        // area's own colour (colour pencil), skipping the paper's hollows (its tooth)
        const pen = !!look.pencil, nOut = outW * outH;
        const cR = pen ? new Float32Array(nOut).fill(1) : null, cG = pen ? new Float32Array(nOut).fill(1) : null, cB = pen ? new Float32Array(nOut).fill(1) : null;
        const tooth = pen ? layer(A, "egTooth", () => fbm(w, h, Math.max(1, side / 700), 59, 2)) : null;
        const PC = pen && look.color ? layer(A, "egPC", () => blurRGB(A, Math.max(1, side / 400))) : null;
        const g = Math.max(2.6, Math.max(outW, outH) / 420, sp * 0.9 * scale), cols = Math.ceil(outW / g) + 1, rows = Math.ceil(outH / g) + 1;
        const patch = layer(A, "egP" + o.seed, () => fbm(w, h, side / 26, 47 + (o.seed % 31), 2));
        const lenK = Math.min(9, (look.len || 5) * (o.length || 1)), wid = Math.max(0.45, 0.24 * g * wt);
        const passes = [[0, look.start || 0.2], [Math.PI / 2 - 0.35, 0.6], [Math.PI / 4 + 0.2, 0.8]];
        for (const [off, from] of passes) {
          if (hz < 0.01) break;
          for (let gy = 0; gy < rows; gy++) for (let gx = 0; gx < cols; gx++) {
            const cx = (gx + rr()) * g, cy = (gy + rr()) * g;
            const sx = Math.min(w - 1, Math.max(0, (cx / scale) | 0)), sy = Math.min(h - 1, Math.max(0, (cy / scale) | 0)), i = sy * w + sx;
            const dk = Math.min(1, Math.pow(Math.max(0, 1 - T[i]), 1.05) * (0.6 + 0.4 * hz));
            if (dk < from + (rr() - 0.5) * 0.12 || rr() > Math.min(1, 5.5 / lenK)) continue;  // (longer strokes: fewer of them)
            // the direction: along the form, turned by its patch (more in flat areas), a little jitter per stroke
            const flat = 1 - Math.min(1, A.coh[i] * 1.4);
            const turn = (Math.round(patch[i] * 5) - 2) * 0.42 * (0.35 + flat) * (0.4 + o.variation);
            const a = dir[i] + off + turn + (rr() - 0.5) * 0.18;
            const L = g * lenK * (0.6 + rr() * 0.8) * (0.7 + 0.3 * (1 - dk)), ca = Math.cos(a), sa = Math.sin(a);
            const ww = wid * (0.4 + 0.7 * dk) * (0.8 + rr() * 0.4);
            const x0 = cx - ca * L / 2, y0 = cy - sa * L / 2;
            let sc = null;  // (✏️ the stroke's colour: graphite, or the area's own colour a little deeper)
            if (pen) {
              if (PC) { const t = tone(A, PC.R[i], PC.G[i], PC.B[i], o), k = 0.82 - 0.35 * dk; sc = [t[0] * k, t[1] * k, t[2] * k]; }
              else { const gv = 0.42 - 0.25 * dk; sc = [gv, gv, gv * 1.03]; }
            }
            const bx0 = Math.max(0, Math.floor(Math.min(x0, x0 + ca * L) - ww - 1)), bx1 = Math.min(outW - 1, Math.ceil(Math.max(x0, x0 + ca * L) + ww + 1));
            const by0 = Math.max(0, Math.floor(Math.min(y0, y0 + sa * L) - ww - 1)), by1 = Math.min(outH - 1, Math.ceil(Math.max(y0, y0 + sa * L) + ww + 1));
            for (let Y = by0; Y <= by1; Y++) for (let X = bx0; X <= bx1; X++) {
              const dx = X + 0.5 - x0, dy = Y + 0.5 - y0, t = (dx * ca + dy * sa) / L;
              if (t < 0 || t > 1) continue;
              const d = Math.abs(-dx * sa + dy * ca), half = ww * Math.sqrt(Math.sin(Math.PI * t));  // (tapered at both ends)
              const cv2 = half - d + 0.5;
              if (cv2 > 0) {
                const j = Y * outW + X;
                if (pen) {
                  const ti = Math.min(h - 1, (Y / scale) | 0) * w + Math.min(w - 1, (X / scale) | 0);
                  const a2 = Math.min(1, cv2) * 0.5 * (0.45 + 0.75 * tooth[ti]);
                  cR[j] *= 1 - a2 * (1 - sc[0]); cG[j] *= 1 - a2 * (1 - sc[1]); cB[j] *= 1 - a2 * (1 - sc[2]);
                } else ink2[j] = Math.max(ink2[j], Math.min(1, cv2));
              }
            }
          }
          if (abort && abort()) return null;
        }
        if (pen) {  // ✏️ the layered strokes on white paper, light pencil outlines over them
          px((i, X, Y) => {
            const j = Y * outW + X;
            let r = P[0] * cR[j], g = P[1] * cG[j], b = P[2] * cB[j];
            if (ln) { const v = 1 - (1 - ln[i]) * Math.min(1, lineAmt) * 0.55 * (0.5 + 0.6 * tooth[i]); r *= v; g *= v; b *= v; }
            const gr = grain ? 1 + (grain[i] - 0.5) * 0.06 * texAmt : 1;
            return [r * gr, g * gr, b * gr];
          });
          return cv;
        }
        px((i, X, Y) => {
          const dk = Math.min(1, Math.pow(Math.max(0, 1 - T[i]), 1.05) * (0.6 + 0.4 * hz));
          let ink = Math.max(ink2[Y * outW + X] * smooth01(0.08, 0.3, dk), smooth01(0.84, 0.95, dk + (hz > 0.01 ? 0 : 0.2)));  // (strokes stop where the picture turns light)
          if (ln) ink = Math.max(ink, (1 - ln[i]) * Math.min(1, lineAmt));
          const gr = grain ? 1 + (grain[i] - 0.5) * 0.1 * texAmt : 1;
          return [(P[0] + (inkC[0] - P[0]) * ink) * gr, (P[1] + (inkC[1] - P[1]) * ink) * gr, (P[2] + (inkC[2] - P[2]) * ink) * gr];
        });
        return cv;
      }
      px((i, X, Y) => {
        const xx = X / scale, yy = Y / scale, ph = dir[i];
        const dk = Math.min(1, Math.pow(Math.max(0, 1 - T[i]), 1.1) * (0.6 + 0.4 * hz));
        const wob = (wig[i] - 0.5) * 0.5 * o.variation;
        let ink = 0;
        if (hz > 0.01) {
          ink = set(xx, yy, ph, 0, smooth01(look.start || 0.25, 1, dk) * 0.5 * wt, wob);  // along the shapes, thicker where darker
          ink = Math.max(ink, set(xx, yy, ph, Math.PI / 2, smooth01(0.5, 1, dk) * 0.42 * wt, -wob));  // crossing, in the darks
          ink = Math.max(ink, set(xx, yy, ph, Math.PI / 4, smooth01(0.78, 1, dk) * 0.4 * wt, wob));  // and again in the darkest
        }
        ink = Math.max(ink, smooth01(0.86, 0.97, dk + (hz > 0.01 ? 0 : 0.2)));  // solid blacks
        if (ln) ink = Math.max(ink, (1 - ln[i]) * Math.min(1, lineAmt));
        let p = P;
        if (K) {  // hand-tinted: light, flat colour under the ink
          const c = tone(A, K.R[i], K.G[i], K.B[i], { sat: 0.35 });
          p = [P[0] * (1 - tint * 0.7 * (1 - c[0])), P[1] * (1 - tint * 0.7 * (1 - c[1])), P[2] * (1 - tint * 0.7 * (1 - c[2]))];
        }
        let gr = 1;
        if (grain) gr = 1 + (grain[i] - 0.5) * 0.1 * texAmt;
        return [(p[0] + (inkC[0] - p[0]) * ink) * gr, (p[1] + (inkC[1] - p[1]) * ink) * gr, (p[2] + (inkC[2] - p[2]) * ink) * gr];
      });
      return cv;
    }

    if (look.kind === "pencil" || look.kind === "ink") {  // ✏️ ✎ 🖋 outlines and hatching on paper
      const ink = look.kind === "ink";
      const ln = xdog(A, Math.max(0.8, side / (ink ? 1100 : 1000)) * o.brush, ink ? 20 : 16, ink ? 0.32 : 0.45, ink ? 30 : 9);
      const Lb = layer(A, "Lb" + Math.round(sz), () => boxBlur(A.Ln, w, h, Math.max(1, sz * 0.6)));
      const grain = layer(A, "grain", () => fbm(w, h, Math.max(1, side / 500), 33, 3));
      const sp = Math.max(2.2, side * (ink ? 0.0065 : 0.0045) * o.brush * (o.hatch_gap || 1));  // hatching line spacing
      const hz = Math.max(0, o.hatch == null ? 1 : o.hatch);  // Hatching: 0 none, 1 the look's own, 2 heavy
      const col = look.color ? layer(A, "pcol" + Math.round(sz), () => blurRGB(A, sz * 0.8)) : null;
      px((i, X, Y) => {
        const xx = X / scale, yy = Y / scale, l = Lb[i];
        const dark = Math.min(1, Math.max(0, (0.88 - l) * (0.8 + 0.6 * o.detail)));
        // up to three hatching directions, each starting at a darker tone; pencil lines vary along their length
        const dk = Math.min(1, dark * (0.5 + 0.5 * hz));
        const hatch = (a, start) => {
          const dark = dk;
          if (hz <= 0 || dark < start) return 0;
          const u = (xx * Math.cos(a) + yy * Math.sin(a)) / sp, f = u - Math.floor(u);
          const wid = ink ? 0.18 + 0.25 * (dark - start) : 0.5;
          const on = ink ? (f < wid ? 1 : 0) : Math.max(0, 1 - Math.abs(f - 0.5) / wid) * (0.6 + 0.4 * grain[i]);
          return on * Math.min(1, (dark - start) * (ink ? 6 : 2.5));
        };
        const a0 = look.color ? A.ang[i] * 0.3 + 0.8 : 0.78;
        let cov = Math.max(hatch(a0, ink ? 0.25 : 0.12), hatch(a0 + (ink ? Math.PI / 2 : 0.9), ink ? 0.5 : 0.45), hatch(a0 - 0.6, ink ? 0.72 : 0.75));
        cov *= Math.min(1, hz * 1.5);
        if (!ink) cov *= 0.55 + 0.45 * o.texture * (grain[i] > 0.45 ? 1 : 0.6);
        const line = (1 - ln[i]) * lineAmt;
        const paper = 0.975 * (E ? E[i] : 1);
        if (look.color) {
          let [r, g, b] = tone(A, col.R[i], col.G[i], col.B[i], o);
          const m = Math.min(1, cov * 0.9 + 0.1 * dark);
          r = paper * (1 - m) + r * m; g = paper * (1 - m) + g * m; b = paper * (1 - m) + b * m;
          const dl = line * 0.6;
          return [r * (1 - dl), g * (1 - dl), b * (1 - dl)];
        }
        const graphite = ink ? 0.06 : 0.32;
        const m = Math.min(1, Math.max(cov * (ink ? 1 : 0.6), line));
        const v = paper * (1 - m) + graphite * m;
        return [v, v * (ink ? 1 : 0.995), v * (ink ? 1 : 0.985)];
      });
      return cv;
    }

    if (look.kind === "illus") {  // ✏️ a finished pencil illustration (Jan 2027, after three reference drawings)
      // three layers on pale grey paper: bold outlines (XDoG at a coarse scale, thickened where the edge is strong:
      // weight that varies), fine grey detail lines inside (XDoG at a fine scale), and soft graphite in the shadows
      // only, smeared along a diagonal so it reads as strokes (Hatching: smooth ↔ visible strokes). Brush size = line
      // weight, Detail = how many inner lines, Darkness = how far the shading reaches, Texture = the paper's grain
      const bw = Math.max(0.8, side / 700 * o.brush);
      // (plain difference of Gaussians, not XDoG's sharpened one: lines only along edges, dark areas stay paper and are
      // left to the shading, as in a drawing; strength 0..1)
      // (thresholds set by each picture's own edges: the strongest ~`top` share of edge pixels become lines, so a soft
      // photo still gets outlines and a busy one doesn't turn to noise; softened first, so lines join up)
      // lines = how much darker a pixel is than its surroundings (the picture ÷ its blurred copy, as in ✎ Pencil
      // outline's colour dodge): continuous, soft-edged lines that follow every contour, no dots from a threshold
      const dodgeLines = (r, m, gain, floor) => {
        const src = layer(A, "ilP" + m.toFixed(2), () => boxBlur(boxBlur(A.Ln, w, h, m), w, h, m));  // (texture softened first)
        const b = boxBlur(boxBlur(src, w, h, r), w, h, r), t = new Float32Array(w * h);
        for (let i = 0; i < t.length; i++) {
          const ratio = (src[i] + 0.04) / Math.max(0.04, b[i] + 0.04);
          t[i] = Math.min(1, Math.max(0, (1 - ratio - floor) * gain));
        }
        return t;
      };
      const bold = layer(A, "ilB" + bw.toFixed(2), () => {
        const t = dodgeLines(bw * 1.6, Math.max(0.8, side / 520), 6, 0.035);
        const sm = boxBlur(t, w, h, 0.7), out = new Float32Array(w * h);
        for (let i = 0; i < out.length; i++) { const u = Math.min(1, Math.max(0, (sm[i] - 0.06) / 0.7)); out[i] = Math.min(1, 0.5 * u + 0.5 * u * u * (3 - 2 * u)); }  // (crisp edges: a drawn line, not a blur)
        return out;
      });
      if (abort && abort()) return null;
      const fw = Math.max(0.6, side / 1400);
      const fine = layer(A, "ilF" + fw.toFixed(2) + "_" + o.detail.toFixed(2), () =>
        dodgeLines(fw * 1.6, Math.max(0.5, side / 1600), 2 + 2.5 * Math.min(1.5, o.detail), 0.05));
      const lvl = o.level == null ? 0.5 : o.level;
      const sh = layer(A, "ilS" + lvl.toFixed(2) + "_" + (o.hatch == null ? 1 : o.hatch).toFixed(2), () => {
        const t = boxBlur(A.Ln, w, h, Math.max(1.5, side / 240)), reach = 0.32 + lvl * 0.36, out = new Float32Array(w * h);
        for (let i = 0; i < out.length; i++) out[i] = Math.min(1, Math.max(0, (reach - t[i]) / reach * 1.35));
        const hz = Math.max(0, o.hatch == null ? 1 : o.hatch);
        if (hz > 0) {  // strokes: noise smeared along the diagonal, modulating the shading
          // (white noise smeared one pixel at a time along the diagonal: long, thin strokes, no mesh)
          const n = new Float32Array(w * h); let sd = 12345;
          for (let i = 0; i < n.length; i++) { sd = (sd * 1103515245 + 12345) & 0x7fffffff; n[i] = sd / 0x7fffffff; }
          const st = new Float32Array(w * h), L = Math.max(4, Math.round(side / 70));
          for (let y = 0; y < h; y++) for (let x0 = 0; x0 < w; x0++) {
            let a = 0, c = 0;
            for (let k = -L; k <= L; k++) { const xx = x0 + k, yy = y - (k >> 1); if (xx >= 0 && xx < w && yy >= 0 && yy < h) { a += n[yy * w + xx]; c++; } }
            st[y * w + x0] = c ? a / c : 0.5;
          }
          const amp = 6 * Math.min(2, hz) / Math.sqrt(2 * L + 1) * Math.sqrt(12);  // (the smeared noise's spread, evened out)
          for (let i = 0; i < out.length; i++) out[i] *= Math.max(0, 1 + (st[i] - 0.5) * amp * 0.35);
        }
        return out;
      });
      if (abort && abort()) return null;
      const grain = layer(A, "ilG", () => fbm(w, h, Math.max(1, side / 700), 19, 3));
      const bilin = (arr, fx, fy) => {
        const x0 = Math.min(w - 1, Math.max(0, Math.floor(fx))), y0 = Math.min(h - 1, Math.max(0, Math.floor(fy)));
        const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), ax = Math.min(1, Math.max(0, fx - x0)), ay = Math.min(1, Math.max(0, fy - y0));
        return (arr[y0 * w + x0] * (1 - ax) + arr[y0 * w + x1] * ax) * (1 - ay) + (arr[y1 * w + x0] * (1 - ax) + arr[y1 * w + x1] * ax) * ay;
      };
      const det = Math.min(1.5, Math.max(0, o.detail)), la = Math.max(0, o.lines);
      px((i, X, Y) => {
        const fx = (X + 0.5) / scale - 0.5, fy = (Y + 0.5) / scale - 0.5;
        // pale paper, a touch darker towards the edges (like a scanned sheet), with its grain
        const vx = X / outW - 0.5, vy = Y / outH - 0.5;
        let v = 0.955 - 0.05 * (vx * vx + vy * vy) * 2 + (grain[i] - 0.5) * 0.05 * o.texture;
        v *= 1 - 0.42 * bilin(sh, fx, fy);  // graphite shading (multiplies, like pencil layered on paper)
        const f = bilin(fine, fx, fy);
        v *= 1 - Math.min(0.6, f * 0.55 * det);  // light grey detail lines
        const b = Math.min(1, bilin(bold, fx, fy) * la);
        v = v * (1 - b) + 0.09 * b;  // the bold, near-black outlines
        v = Math.min(1, Math.max(0, v));
        return [v, v * 0.997, v * 0.99];
      });
      return cv;
    }

    if (look.kind === "outline") {  // ✎ the classic pencil outline: desaturate, invert, blur, colour dodge, find edges, levels
      // (colour dodge of the blurred inverted grey over the grey = grey ÷ blurred grey: flat areas go white, edges dark;
      // Brush size = the blur's radius (line width), Detail = how much Find edges adds, Darkness = the levels)
      const r = Math.max(0.8, side / 260 * o.brush);
      const G = layer(A, "olG" + r.toFixed(2), () => {
        const g = boxBlur(A.L, w, h, Math.max(0.5, side / 1800)), b = boxBlur(boxBlur(g, w, h, r), w, h, r), d = new Float32Array(w * h);
        for (let i = 0; i < d.length; i++) d[i] = Math.min(1, (g[i] + 0.03) / Math.max(0.03, b[i] + 0.03));  // (+0.03: no noise blown up in the darks)
        return d;
      });
      if (abort && abort()) return null;
      const E = o.detail > 0.02 ? layer(A, "olE", () => {  // Find edges (Sobel on a lightly softened grey)
        const s = boxBlur(A.L, w, h, Math.max(0.6, side / 1400)), e = new Float32Array(w * h);
        for (let y = 1; y < h - 1; y++) for (let x0 = 1; x0 < w - 1; x0++) {
          const i = y * w + x0;
          const gx = s[i - w + 1] + 2 * s[i + 1] + s[i + w + 1] - s[i - w - 1] - 2 * s[i - 1] - s[i + w - 1];
          const gy = s[i + w - 1] + 2 * s[i + w] + s[i + w + 1] - s[i - w - 1] - 2 * s[i - w] - s[i - w + 1];
          e[i] = Math.min(1, Math.max(0, Math.sqrt(gx * gx + gy * gy) * 1.6 - 0.12));  // (only real edges, not texture)
        }
        return e;
      }) : null;
      const gamma = 1 + (o.level == null ? 0.5 : o.level) * 3.2;  // Levels: the lines darker
      const grain = o.texture > 0.02 ? layer(A, "olT", () => fbm(w, h, Math.max(1, side / 900), 33, 2)) : null;
      const P = [0.985, 0.98, 0.97];
      const bilin = (arr, fx, fy) => {
        const x0 = Math.min(w - 1, Math.max(0, Math.floor(fx))), y0 = Math.min(h - 1, Math.max(0, Math.floor(fy)));
        const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), ax = Math.min(1, Math.max(0, fx - x0)), ay = Math.min(1, Math.max(0, fy - y0));
        return (arr[y0 * w + x0] * (1 - ax) + arr[y0 * w + x1] * ax) * (1 - ay) + (arr[y1 * w + x0] * (1 - ax) + arr[y1 * w + x1] * ax) * ay;
      };
      px((i, X, Y) => {
        const fx = (X + 0.5) / scale - 0.5, fy = (Y + 0.5) / scale - 0.5;
        let v = Math.pow(bilin(G, fx, fy), gamma);
        if (E) v *= 1 - Math.min(0.7, bilin(E, fx, fy) * o.detail * 0.6);
        if (grain) v = Math.min(1, Math.max(0, v + (1 - v) * (grain[i] - 0.5) * 0.15 * o.texture));
        return [P[0] * v, P[1] * v, P[2] * v];
      });
      return cv;
    }

    if (look.kind === "graphite") {  // ✏️ ◼ a tonal drawing: the shading is made of strokes, not lines round shapes
      // tone: the levelled picture, softened (Brush size) with its local contrast lifted (Detail); strokes: noise smeared
      // along a direction (a line-integral blur): a steady diagonal hatch, turning to follow the picture where it is
      // strongly lined (hair, folds); a second, crossing set in the darks; the paper's tooth breaks up the light strokes
      const r0 = Math.max(0.6, side / 520 * o.brush * (1.3 - 0.6 * o.detail));
      const T = layer(A, "gT" + r0.toFixed(2) + "_" + o.detail, () => {
        // (the picture's own light, only half levelled: a drawing keeps its midtones; a little local contrast)
        const L0 = new Float32Array(w * h);
        for (let i = 0; i < L0.length; i++) L0[i] = A.L[i] * 0.5 + A.Ln[i] * 0.5;
        const a = boxBlur(L0, w, h, r0), wide = boxBlur(a, w, h, Math.max(3, side / 18)), t = new Float32Array(w * h);
        const k = 0.1 + 0.55 * o.detail;
        for (let i = 0; i < t.length; i++) {
          const v = a[i] + k * (a[i] - wide[i]);
          t[i] = Math.min(1, Math.max(0, 0.06 + v * 0.98));
        }
        return t;
      });
      if (abort && abort()) return null;
      // (strokes at up to 2.2× the work size, so a saved drawing has crisp pencil marks, not enlarged soft ones)
      const q = Math.min(2.2, Math.max(1, outW / w)), W2 = Math.round(w * q), H2 = Math.round(h * q);
      const hashN = (seed) => { const n = new Float32Array(W2 * H2); let s2 = (seed * 9301 + 49297) & 0x7fffffff;
        for (let i = 0; i < n.length; i++) { s2 = (s2 * 1103515245 + 12345) & 0x7fffffff; n[i] = s2 / 0x7fffffff; } return n; };
      const len = Math.max(5, Math.round(side / 38 * o.length * (0.7 + 0.3 * o.brush) * q));
      const lic = (key, base, angOff, follow) => layer(A, key, () => {
        const N = boxBlur(hashN(base), W2, H2, Math.max(0.5, 0.6 * o.brush * (o.hatch_gap || 1) * Math.sqrt(q)));
        const out = new Float32Array(W2 * H2);
        let sum = 0, sq = 0;
        for (let y = 0; y < H2; y++) for (let x0 = 0; x0 < W2; x0++) {
          const i = y * W2 + x0, k = Math.min(h - 1, (y / q) | 0) * w + Math.min(w - 1, (x0 / q) | 0);
          const c = Math.min(1, Math.max(0, (A.coh[k] - 0.55) * 2.5)) * Math.min(1, A.mag[k] * 6) * follow;  // (strongly lined places, like hair: follow them)
          let a = -0.95 + angOff;
          if (c > 0) { let la = A.ang[k]; while (la - a > Math.PI / 2) la -= Math.PI; while (a - la > Math.PI / 2) la += Math.PI; a = a * (1 - c) + la * c; }
          const dx = Math.cos(a), dy = Math.sin(a);
          let v = 0, cnt = 0;
          for (let t = -len; t <= len; t += 1) {
            const xx = Math.round(x0 + dx * t), yy = Math.round(y + dy * t);
            if (xx < 0 || yy < 0 || xx >= W2 || yy >= H2) continue;
            v += N[yy * W2 + xx]; cnt++;
          }
          v /= cnt || 1; out[i] = v; sum += v; sq += v * v;
        }
        const m = sum / out.length, sd = Math.sqrt(Math.max(1e-9, sq / out.length - m * m));
        for (let i = 0; i < out.length; i++) out[i] = 0.5 + 0.5 * Math.tanh((out[i] - m) / sd * 0.9);
        return out;
      });
      const key = `${o.brush}_${o.length}_${o.hatch_gap}_${o.seed}_${W2}`;
      const S1 = lic("gS1" + key, 7 + o.seed, 0, 0.6);
      if (abort && abort()) return null;
      const S2 = lic("gS2" + key, 19 + o.seed, 1.15, 0);
      if (abort && abort()) return null;
      const fadeAmt = o.fade == null ? look.fade : o.fade;
      const edge = layer(A, "gE" + fadeAmt, () => {  // the drawing gives out towards the edges (ragged, not a smooth oval)
        const n = fbm(w, h, Math.max(2, side / 30), 61, 3), e = new Float32Array(w * h);
        for (let y = 0; y < h; y++) for (let x0 = 0; x0 < w; x0++) {
          const dx = (x0 / w - 0.5) * 2, dy = (y / h - 0.45) * 2, r = Math.sqrt(dx * dx * 0.9 + dy * dy);
          const f = Math.min(1, Math.max(0, (r + (n[y * w + x0] - 0.5) * 0.45 - (1.15 - fadeAmt * 0.65)) / 0.35));
          e[y * w + x0] = 1 - f * Math.min(1, fadeAmt * 1.6);
        }
        return e;
      });
      const lines = lineAmt > 0 ? xdog(A, Math.max(0.8, side / 900) * o.brush, 14, 0.5, 8) : null;
      const hz = Math.max(0, o.hatch == null ? 1 : o.hatch), tooth = 0.35 * o.texture, P = look.paper, D = look.lead, chalk = look.chalk;
      const bil = (arr, fx, fy) => {
        const x0 = Math.min(w - 1, Math.max(0, Math.floor(fx))), y0 = Math.min(h - 1, Math.max(0, Math.floor(fy)));
        const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), ax = Math.min(1, Math.max(0, fx - x0)), ay = Math.min(1, Math.max(0, fy - y0));
        return (arr[y0 * w + x0] * (1 - ax) + arr[y0 * w + x1] * ax) * (1 - ay) + (arr[y1 * w + x0] * (1 - ax) + arr[y1 * w + x1] * ax) * ay;
      };
      const bil2 = (arr, fx, fy) => {
        const x0 = Math.min(W2 - 1, Math.max(0, Math.floor(fx))), y0 = Math.min(H2 - 1, Math.max(0, Math.floor(fy)));
        const x1 = Math.min(W2 - 1, x0 + 1), y1 = Math.min(H2 - 1, y0 + 1), ax = Math.min(1, Math.max(0, fx - x0)), ay = Math.min(1, Math.max(0, fy - y0));
        return (arr[y0 * W2 + x0] * (1 - ax) + arr[y0 * W2 + x1] * ax) * (1 - ay) + (arr[y1 * W2 + x0] * (1 - ax) + arr[y1 * W2 + x1] * ax) * ay;
      };
      px((i, X, Y) => {
        const fx = (X + 0.5) / scale - 0.5, fy = (Y + 0.5) / scale - 0.5;
        const t = bil(T, fx, fy), e = edge[i];
        const dark = Math.pow(1 - t, look.chalk ? 1.15 : 0.92) * 0.9;  // (graphite never goes fully black; its midtones carry)
        // the strokes: in the mid tones they carry the shading (lighter between strokes, darker on them); the crossing
        // set joins in the darks; the very lights stay paper
        const gx = (X + 0.5) * W2 / outW - 0.5, gy = (Y + 0.5) * H2 / outH - 0.5;
        const s1 = bil2(S1, gx, gy) - 0.5, s2 = bil2(S2, gx, gy) - 0.5;
        const mid = 4 * dark * (1 - dark);
        let cov = dark + s1 * 0.55 * hz * (0.3 + 0.7 * mid) + s2 * 0.4 * hz * Math.max(0, dark - 0.4);
        // paper tooth: a fine grain at the output size; light strokes skip over its pits
        const g = ((Math.sin(X * 12.9898 + Y * 78.233) * 43758.5453) % 1 + 1) % 1;
        cov -= (g - 0.5) * tooth * (1 - Math.min(1, dark * 1.2));
        cov = Math.min(1, Math.max(0, (cov - 0.03) / 0.97));
        if (lines) cov = Math.max(cov, (1 - lines[i]) * lineAmt * 0.45 * Math.min(1, dark * 2));
        cov *= e;
        let v0 = P[0] + (D[0] - P[0]) * cov, v1 = P[1] + (D[1] - P[1]) * cov, v2 = P[2] + (D[2] - P[2]) * cov;
        if (chalk) {  // ◼ white chalk on the lights of toned paper
          const c = Math.min(1, Math.max(0, (t - 0.62) / 0.3)) * e * (0.75 + 0.5 * s1) * chalk;
          v0 += (0.96 - v0) * c; v1 += (0.955 - v1) * c; v2 += (0.94 - v2) * c;
        }
        return [v0, v1, v2];
      });
      return cv;
    }

    if (look.kind === "lineart") {  // ✒️ the lines alone, on a see-through background (or paper)
      // Line width: the thickest line kept (a "black-hat": the picture with its thin dark lines closed over, minus the
      // picture, so flat colour fills and shading drop out); Lines (fewer ↔ more): how faint a line still counts;
      // Detail (clean ↔ detailed): paper grain and speckles smoothed away first; ⬛ Solid blacks: big black areas
      // (hair, shadows) kept too; Colour → the lines keep their own colours
      const exact = lineartMethod(A, o.method) === "exact";
      // ◑ Darkness → see-through (the mask way: a black layer, the picture inverted as its mask): every pixel keeps
      // as much ink as it is dark, so soft edges, pencil greys and solid blacks all stay exactly; Lines (fewer ↔ more)
      // sets how grey the paper may be and still go see-through (a scan's off-white paper drops out)
      const paperPt = 0.62 + 0.36 * Math.min(0.98, Math.max(0.02, o.level == null ? 0.5 : o.level)), inkPt = 0.04;
      const r = Math.max(3, Math.round(side * 0.006 * o.brush));
      const pre = Math.max(0, (1 - o.detail) * side / 900);
      // (the picture's own brightness, not the levelled one: a big flat colour area mustn't be stretched to black)
      const base = layer(A, "lab" + pre.toFixed(2), () => pre > 0.3 ? boxBlur(A.L, w, h, pre) : A.L);
      // ◑ Line weight (the Thin ↔ Thick slider, which only 🔍 Find the lines used before): at 1 the lines as drawn;
      // thicker spreads the dark (a min filter, side / 700 px per step), thinner pulls it in (a max filter, 1 px)
      // ◑ Detail (Clean ↔ Detailed): below the middle, paper grain and specks are smoothed away (a blur up to
      // side ÷ 500 px, so faint specks fall under the paper point); above it, fine lines are sharpened (unsharp mask);
      // at the middle (the default) the lines as drawn
      const dt = o.detail == null ? 0.5 : Number(o.detail);
      const detL = !exact || Math.abs(dt - 0.5) < 0.02 ? A.L : layer(A, "lad" + dt.toFixed(2), () => {
        if (dt < 0.5) return boxBlur(A.L, w, h, (0.5 - dt) * side / 250);
        const bl = boxBlur(A.L, w, h, Math.max(1, side / 600)), amt = (dt - 0.5) * 1.5, out = new Float32Array(w * h);
        for (let i = 0; i < out.length; i++) out[i] = Math.min(1, Math.max(0, A.L[i] + (A.L[i] - bl[i]) * amt));
        return out;
      });
      const wb = Number(o.brush) || 1;
      const exactL = !exact || Math.abs(wb - 1) < 0.05 ? detL : layer(A, "law" + wb.toFixed(2) + "_" + dt.toFixed(2), () => {
        const thick = wb > 1, amt = thick ? (wb - 1) * side / 700 : 1, rr = Math.max(1, Math.ceil(amt));
        const m = rankFilter(detL, w, h, rr, !thick), t = thick ? Math.min(1, amt / rr) : Math.min(1, (1 - wb) / 0.7);
        const out = new Float32Array(w * h);
        for (let i = 0; i < out.length; i++) out[i] = detL[i] * (1 - t) + m[i] * t;
        return out;
      });
      const bh = exact ? null : layer(A, "lah" + r + "_" + pre.toFixed(2), () => {
        const c = rankFilter(rankFilter(base, w, h, r, true), w, h, r, false), out = new Float32Array(w * h);
        for (let i = 0; i < out.length; i++) out[i] = Math.max(0, c[i] - base[i]);
        return out;
      });
      const lvl = Math.min(0.98, Math.max(0.02, o.level == null ? 0.5 : o.level));
      const thr = 0.32 - 0.27 * lvl;  // (more lines to the right: fainter ones count)
      const solidCut = o.solid === false ? -1 : 0.08 + 0.12 * lvl;
      const inkC = parseHex(o.ink || "#121212"), paperC = parseHex(o.sheet || "#ffffff"), own = o.colour > 0.02;
      const sample = (arr, fx, fy) => {
        const x0 = Math.min(w - 1, Math.max(0, Math.floor(fx))), y0 = Math.min(h - 1, Math.max(0, Math.floor(fy)));
        const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), ax = Math.min(1, Math.max(0, fx - x0)), ay = Math.min(1, Math.max(0, fy - y0));
        return (arr[y0 * w + x0] * (1 - ax) + arr[y0 * w + x1] * ax) * (1 - ay) + (arr[y1 * w + x0] * (1 - ax) + arr[y1 * w + x1] * ax) * ay;
      };
      const img = x.createImageData(outW, outH), d = img.data, clear = o.clear !== false;
      for (let Y = 0; Y < outH; Y++) {
        const fy = (Y + 0.5) / scale - 0.5, sy = Math.min(h - 1, Math.max(0, Math.round(fy)));
        for (let X = 0; X < outW; X++) {
          const fx = (X + 0.5) / scale - 0.5, i = sy * w + Math.min(w - 1, Math.max(0, Math.round(fx)));
          let a;
          if (exact) a = Math.min(1, Math.max(0, (paperPt - sample(exactL, fx, fy)) / (paperPt - inkPt)));
          else {
            a = Math.min(1, Math.max(0, (sample(bh, fx, fy) - thr * 0.45) / (thr * 0.6)));
            if (solidCut > 0) a = Math.max(a, Math.min(1, Math.max(0, (solidCut - sample(base, fx, fy)) / 0.06)));
          }
          let c = inkC;
          if (own) {  // the line's own colour, a little deeper (the line's middle is darker than its antialiased edge)
            const m = Math.min(1, o.colour * 1.7);
            c = [inkC[0] * (1 - m) + A.R[i] * 0.85 * m, inkC[1] * (1 - m) + A.G[i] * 0.85 * m, inkC[2] * (1 - m) + A.B[i] * 0.85 * m];
          }
          if (o.inkx > 1.01) a = 1 - Math.pow(1 - a, o.inkx);  // (💪 Ink strength: as the layer duplicated and merged ×N)
          const j = (Y * outW + X) * 4;
          if (clear) {
            d[j] = c[0] * 255; d[j + 1] = c[1] * 255; d[j + 2] = c[2] * 255; d[j + 3] = a * 255;
          } else {
            d[j] = (paperC[0] + (c[0] - paperC[0]) * a) * 255; d[j + 1] = (paperC[1] + (c[1] - paperC[1]) * a) * 255;
            d[j + 2] = (paperC[2] + (c[2] - paperC[2]) * a) * 255; d[j + 3] = 255;
          }
        }
      }
      x.putImageData(img, 0, 0);
      return cv;
    }

    if (look.kind === "stencil") {  // ◐ a threshold stencil: solid ink or paper, no greys (or 2-3 flat tones)
      // smoothed first (Brush size: bigger, rounder shapes; Detail: small shapes kept by local contrast), then cut at the
      // Threshold with a soft edge one output pixel wide, sampled smoothly so the edges stay clean when enlarged
      // (Detail only softens it: at the top of Detail (1.5) Shapes still works; it was × (1.4 − Detail), 0 there)
      const r = Math.max(0, side * look.size * o.brush * Math.max(0.35, 1.4 - 0.6 * o.detail));
      const base = layer(A, "stb" + r.toFixed(2), () => boxBlur(A.Ln, w, h, r));
      const wide = layer(A, "stw", () => boxBlur(A.Ln, w, h, Math.max(2, side / 40)));
      const spray = (look.spray || 0) * o.texture;
      const grain = spray > 0 ? layer(A, "stg", () => fbm(w, h, Math.max(1, side / 700), 51, 3)) : null;
      const k = 0.9 * o.detail;
      const sample = (arr, fx, fy) => {  // bilinear at the output pixel
        const x0 = Math.min(w - 1, Math.max(0, Math.floor(fx))), y0 = Math.min(h - 1, Math.max(0, Math.floor(fy)));
        const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), ax = Math.min(1, Math.max(0, fx - x0)), ay = Math.min(1, Math.max(0, fy - y0));
        const a = arr[y0 * w + x0] * (1 - ax) + arr[y0 * w + x1] * ax, b = arr[y1 * w + x0] * (1 - ax) + arr[y1 * w + x1] * ax;
        return a * (1 - ay) + b * ay;
      };
      const tones = Math.max(1, Math.min(3, Math.round(o.tones || 1)));
      const lvl = 1 - Math.min(0.98, Math.max(0.02, o.level));  // (the slider: more ink to the right)
      const cuts = tones === 1 ? [lvl] : tones === 2 ? [lvl - 0.14, lvl + 0.14] : [lvl - 0.2, lvl, lvl + 0.2];
      const inkC = parseHex(o.ink || "#121212"), paperC = parseHex(o.sheet || "#f4f1ea");
      const colr = o.colour > 0.02 ? layer(A, "stc", () => blurRGB(A, side * 0.035)) : null;  // (flat colour areas, not the photo)
      const aa = 0.5 / Math.max(1, scale) * 0.06 + 0.012;
      px((i, X, Y) => {
        const fx = (X + 0.5) / scale - 0.5, fy = (Y + 0.5) / scale - 0.5;
        let L = sample(base, fx, fy);
        L += k * (L - sample(wide, fx, fy));
        if (grain) L += (grain[i] - 0.5) * spray * 2;
        // how much ink: 0 (paper) .. 1 (solid), in steps of 1 / tones
        let ink = 0;
        for (const c of cuts) ink += Math.min(1, Math.max(0, (c - L) / aa + 0.5));
        ink /= cuts.length;
        let ic = inkC;
        if (colr) {  // Colour → Vivid: the ink takes the photo's own colours (a colour stencil)
          const m = Math.min(1, o.colour * 1.7);
          const t = tone(A, colr.R[i], colr.G[i], colr.B[i], { sat: 0.9 });
          ic = [inkC[0] * (1 - m) + t[0] * 0.8 * m, inkC[1] * (1 - m) + t[1] * 0.8 * m, inkC[2] * (1 - m) + t[2] * 0.8 * m];
        }
        return [paperC[0] + (ic[0] - paperC[0]) * ink, paperC[1] + (ic[1] - paperC[1]) * ink, paperC[2] + (ic[2] - paperC[2]) * ink];
      });
      return cv;
    }

    if (look.kind === "comic") {  // 💥 flat colour cel-shaded in a few bands, bold ink outlines, halftone in the shadows
      const kr = Math.max(2, Math.round(side * 0.004 * o.brush));
      const K = layer(A, "cmK" + kr, () => blurRGB(kuwahara(kuwahara(A, w, h, kr), w, h, kr), Math.max(1, kr * 0.3)));
      if (abort && abort()) return null;
      const lv = 2 + Math.round(Math.min(1.5, o.detail) * 3);  // (Detail: how many shading bands)
      const ln = xdog(A, Math.max(1, side / 850) * Math.min(2, o.brush), 24, 0.42, 40);
      const dot = Math.max(3, side * 0.0065 * o.brush), c45 = Math.SQRT1_2, aa = 1.2 / (dot * scale);
      const grain = texAmt > 0 || o.texture > 0.02 ? layer(A, "cmG", () => fbm(w, h, Math.max(1, side / 700), 91, 2)) : null;
      const tx = o.texture;
      px((i, X, Y) => {
        let [r, g, b] = tone(A, K.R[i], K.G[i], K.B[i], o);
        // cel shading: the brightness in a few flat bands with soft (anti-aliased) steps, the colour kept
        const l = 0.299 * r + 0.587 * g + 0.114 * b, f = l * lv, fl = Math.floor(f);
        const lq = Math.min(1, (fl + smooth01(0.45, 0.55, f - fl)) / lv * 0.9 + 0.1);
        const k = (lq + 0.05) / (l + 0.05);
        r = Math.min(1, r * k); g = Math.min(1, g * k); b = Math.min(1, b * k);
        // halftone: round dots on a 45° grid, bigger in the shadows, with soft edges
        const xx = X / scale, yy = Y / scale, u = (xx * c45 + yy * c45) / dot, v = (-xx * c45 + yy * c45) / dot;
        const du = u - Math.round(u), dv = v - Math.round(v), dist = Math.sqrt(du * du + dv * dv);
        const rad = Math.max(0, 0.62 - l) * 0.85;
        const cov = rad > 0 ? Math.min(1, Math.max(0, (rad - dist) / aa + 0.5)) : 0;
        const m = 1 - cov * 0.6; r *= m; g *= m; b *= m * 1.04;
        // newsprint: warm paper in the lights and a little grain (Texture)
        if (grain && tx > 0.02) {
          const t = Math.min(1, tx) * 0.5, gr = 1 + (grain[i] - 0.5) * 0.12 * tx;
          r = (r * (1 - t * 0.04 * l)) * gr; g = (g * (1 - t * 0.07 * l)) * gr; b = (b * (1 - t * 0.16 * l)) * gr;
        }
        const ink = 1 - (1 - ln[i]) * Math.min(1, lineAmt);
        return [Math.min(1, r * ink), Math.min(1, g * ink), Math.min(1, b * ink)];
      });
      return cv;
    }
    px((i) => [A.R[i], A.G[i], A.B[i]]);
    return cv;
  }

  // ------------------------------------------------------------------ pictures in and out
  function loadImage(src) {  // a URL, or a Blob / File (decoded directly: the app's page doesn't allow blob: images)
    if (typeof Blob !== "undefined" && src instanceof Blob) {
      return createImageBitmap(src).catch(() => { throw new Error("couldn't open that picture"); });
    }
    return new Promise((ok, bad) => {
      const im = new Image();
      im.onload = () => ok(im);
      im.onerror = () => bad(new Error("couldn't open that picture"));
      im.src = src;
    });
  }
  // the picture's pixels at no more than maxSide on its long side
  function pixels(im, maxSide) {
    const k = Math.min(1, maxSide / Math.max(im.naturalWidth || im.width, im.naturalHeight || im.height));
    const w = Math.max(1, Math.round((im.naturalWidth || im.width) * k)), h = Math.max(1, Math.round((im.naturalHeight || im.height) * k));
    const c = mkCanvas(w, h), x = c.getContext("2d");
    x.drawImage(im, 0, 0, w, h);
    return x.getImageData(0, 0, w, h);
  }

  // ✒️ which way Separate line art lifts the lines: "exact" (◑ Darkness → see-through) or "find" (🔍 Find the lines);
  // "auto": a black-and-white drawing (under 3% of it coloured) gets exact, so every soft edge and
  // grey stays; a coloured one gets find, as exact would turn its colours into grey ink
  function lineartMethod(A, method) {
    if (method === "exact" || method === "find") return method;
    if (A._lam) return A._lam;
    const n = A.R.length, step = Math.max(1, Math.floor(n / 60000));
    let coloured = 0, seen = 0;
    for (let i = 0; i < n; i += step) {
      const mx = Math.max(A.R[i], A.G[i], A.B[i]), mn = Math.min(A.R[i], A.G[i], A.B[i]);
      if (mx - mn > 0.16) coloured++;
      seen++;
    }
    A._lam = coloured / seen < 0.03 ? "exact" : "find";
    return A._lam;
  }

  const Logic = { LOOKS, PAPERS, DEFAULTS, analyse, render, lineartMethod, attachMask, loadImage, pixels, boxBlur, xdog, makeStrokes, rankFilter };
  if (typeof window !== "undefined") window.PaintLogic = Logic;
  if (typeof globalThis !== "undefined") globalThis.PaintLogic = Logic;
})();
