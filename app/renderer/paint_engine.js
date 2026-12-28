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
    { id: "oil", icon: "🖼", label: "Oil paint", kind: "strokes", tip: "Soft, blended brush strokes that follow the shapes",
      size: 0.022, layers: [1, 0.5, 0.25], len: 6, curve: 0.6, bristles: 3, alpha: 0.9, bg: "blur", texture: "canvas", tex: 0.35, sat: 0.08, words: "an oil painting with visible, blended brushstrokes on canvas" },
    { id: "impasto", icon: "🎨", label: "Thick paint", kind: "strokes", tip: "Thick, raised paint you could touch (impasto)",
      size: 0.03, layers: [1, 0.55, 0.3], len: 4, curve: 0.35, bristles: 3, alpha: 1, bg: "blur", texture: "canvas", tex: 0.25, sat: 0.12, relief: 1, words: "a thick impasto oil painting, heavy palette-knife texture and raised paint" },
    { id: "watercolor", icon: "💧", label: "Watercolour", kind: "watercolor", tip: "Soft washes of colour that pool at their edges, on white paper",
      size: 0.006, texture: "paper", tex: 0.55, sat: 0.08, lines: 0.35, words: "a watercolour painting, soft washes and pooled edges on textured paper" },
    { id: "pastel", icon: "🖍", label: "Pastel", kind: "strokes", tip: "Chalky strokes on toned paper, the paper showing through",
      size: 0.016, layers: [1, 0.55, 0.3], len: 3, curve: 0.25, bristles: 3, alpha: 0.7, bg: "paper", paper: "#e9e2d3", texture: "paper", tex: 0.7, chalk: true, sat: 0.1, words: "a soft pastel drawing, chalky strokes on toned paper" },
    { id: "colorpencil", icon: "✏️", label: "Colour pencil", kind: "pencil", tip: "Coloured pencil hatching on white paper", color: true,
      size: 0.006, texture: "paper", tex: 0.5, sat: 0.15, lines: 0.5, words: "a coloured pencil drawing, fine hatching on white paper" },
    { id: "sketch", icon: "✎", label: "Pencil sketch", kind: "pencil", tip: "A graphite sketch: outlines and soft shading", color: false,
      size: 0.006, texture: "paper", tex: 0.45, lines: 0.8, words: "a graphite pencil sketch, outlines and soft shading on paper" },
    { id: "ink", icon: "🖋", label: "Pen and ink", kind: "ink", tip: "Black ink lines and cross-hatching",
      size: 0.006, texture: "paper", tex: 0.25, lines: 1, words: "a pen and ink drawing, crisp black lines and cross-hatching" },
    { id: "comic", icon: "💥", label: "Comic", kind: "comic", tip: "Bold outlines, flat colours and halftone dots",
      size: 0.008, texture: "none", tex: 0, sat: 0.25, lines: 1, words: "a comic book panel, bold ink outlines, flat colours and halftone dots" },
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
    { id: "pointillism", icon: "⚫", label: "Dots", kind: "dots", tip: "Painted with small dots of pure colour (pointillism)",
      size: 0.007, layers: [1, 0.6], paper: "#f3efe6", texture: "paper", tex: 0.2, sat: 0.25, words: "a pointillist painting made of small dots of pure colour" },
  ];
  const PAPERS = [
    { id: "auto", label: "The look's own" }, { id: "canvas", label: "Canvas" }, { id: "paper", label: "Paper" },
    { id: "rough", label: "Rough paper" }, { id: "none", label: "None (smooth)" },
  ];
  // the settings a beginner sees (0..1 or a multiplier), and the rest under "More controls"
  const DEFAULTS = { brush: 1, detail: 0.5, texture: 1, colour: 0, length: 1, curve: 1, coverage: 1, variation: 0.5, lines: 1, paper: "auto", seed: 7,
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
          if (j < 0.18 * o.variation) { const t = cr; cr = cg; cg = cb; cb = t; }
          strokes.push({ dot: true, x: px, y: py, r: R0 * (0.55 + 0.3 * r()), c: [cr, cg, cb] });
          continue;
        }
        const pts = [[px, py]], maxLen = R0 * look.len * o.length;
        let cx = px, cy = py, pdx = 0, pdy = 0, len = 0;
        for (let k2 = 0; k2 < 16 && len < maxLen; k2++) {
          const ii = (cy | 0) * w + (cx | 0);
          let dx = Math.cos(A.ang[ii]), dy = Math.sin(A.ang[ii]);
          if (dx * pdx + dy * pdy < 0) { dx = -dx; dy = -dy; }  // (keep going the same way)
          const c = look.curve * o.curve;  // how much the stroke bends to follow the picture (0: straight)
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
      const n = fbm(w, h, 6 * scale, seed, 2), f = 2 * Math.PI / Math.max(3, 4.5 * scale);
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
  async function render(A, lookId, opts, outW, outH, abort) {
    const cv = await renderLook(A, lookId, opts, outW, outH, abort);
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

    if (look.kind === "watercolor") {  // 💧 washes: simplified colour, pigment that pools at edges, white paper
      const wash = layer(A, "wash" + sz.toFixed(1), () => blurRGB(A, sz));
      const lv = 6 + Math.round(o.detail * 8);
      const pig = layer(A, "pig", () => fbm(w, h, side / 45, 21, 4));
      const edge = layer(A, "wedge" + sz.toFixed(1) + lv, () => {  // where two washes meet, the pigment gathers
        const q = new Float32Array(w * h);
        for (let i = 0; i < q.length; i++) q[i] = Math.round((0.299 * wash.R[i] + 0.587 * wash.G[i] + 0.114 * wash.B[i]) * lv) / lv;
        const b = boxBlur(q, w, h, Math.max(1, sz * 0.25)), e = new Float32Array(w * h);
        for (let i = 0; i < q.length; i++) e[i] = Math.min(1, Math.abs(q[i] - b[i]) * 3);
        return e;
      });
      const ln = lineAmt > 0 ? xdog(A, Math.max(1, side / 900), 18, 0.5, 12) : null;
      px((i) => {
        let [r, g, b] = tone(A, wash.R[i], wash.G[i], wash.B[i], o);
        const l = 0.299 * r + 0.587 * g + 0.114 * b;
        const lq = Math.round(l * lv) / lv, k = l > 0 ? Math.min(1.3, 0.5 + 0.5 * (lq + 0.03) / l) : 1;  // (softly: washes, not posters)
        r *= k; g *= k; b *= k;
        // transparent paint: lighter than the photo, thinner in some places, darker where it pools at a wash's edge
        const dens = 0.72 + 0.35 * (pig[i] - 0.5) * (0.5 + o.variation) + 0.28 * edge[i];
        r = 1 - (1 - r) * dens; g = 1 - (1 - g) * dens; b = 1 - (1 - b) * dens;
        const ln2 = A.Ln[i];
        if (ln2 > 0.88) { const p = Math.min(1, (ln2 - 0.88) * 6); r += (1 - r) * p; g += (1 - g) * p; b += (1 - b) * p; }  // the paper left white
        if (ln) { const v = 1 - (1 - ln[i]) * lineAmt * 0.35; r *= v; g *= v; b *= v; }  // (a light pencil drawing under the paint)
        const e = E ? E[i] : 1;
        return [Math.min(1, r * e), Math.min(1, g * e), Math.min(1, b * e)];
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
        if (grain) v = Math.min(1, Math.max(0, v + (1 - v) * (grain[i] - 0.5) * 0.35 * o.texture));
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
      const r = Math.max(3, Math.round(side * 0.006 * o.brush));
      const pre = Math.max(0, (1 - o.detail) * side / 900);
      // (the picture's own brightness, not the levelled one: a big flat colour area mustn't be stretched to black)
      const base = layer(A, "lab" + pre.toFixed(2), () => pre > 0.3 ? boxBlur(A.L, w, h, pre) : A.L);
      const bh = layer(A, "lah" + r + "_" + pre.toFixed(2), () => {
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
          let a = Math.min(1, Math.max(0, (sample(bh, fx, fy) - thr * 0.55) / (thr * 0.9)));
          if (solidCut > 0) a = Math.max(a, Math.min(1, Math.max(0, (solidCut - sample(base, fx, fy)) / 0.06)));
          let c = inkC;
          if (own) {  // the line's own colour, a little deeper (the line's middle is darker than its antialiased edge)
            const m = Math.min(1, o.colour * 1.7);
            c = [inkC[0] * (1 - m) + A.R[i] * 0.85 * m, inkC[1] * (1 - m) + A.G[i] * 0.85 * m, inkC[2] * (1 - m) + A.B[i] * 0.85 * m];
          }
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
      const r = Math.max(0, side * look.size * o.brush * (1.4 - o.detail));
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

    if (look.kind === "comic") {  // 💥 flat colours, bold outlines, halftone dots in the shadows
      const flat = layer(A, "flat" + Math.round(sz), () => blurRGB(A, sz * 0.7));
      const lv = 3 + Math.round(o.detail * 4);
      const ln = xdog(A, Math.max(1, side / 800) * o.brush, 24, 0.38, 60);
      const dot = Math.max(3, side * 0.007 * o.brush);
      px((i, X, Y) => {
        let [r, g, b] = tone(A, flat.R[i], flat.G[i], flat.B[i], o);
        const q = (v) => Math.round(v * lv) / lv;
        r = q(r); g = q(g); b = q(b);
        const l = 0.299 * r + 0.587 * g + 0.114 * b;
        // halftone: dots on a 45° grid, bigger where it's darker
        const xx = X / scale, yy = Y / scale, c = Math.SQRT1_2;
        const u = (xx * c + yy * c) / dot, v = (-xx * c + yy * c) / dot;
        const du = u - Math.round(u), dv = v - Math.round(v), dist = Math.sqrt(du * du + dv * dv);
        const shade = Math.max(0, 0.55 - l) * 1.4;
        if (dist < shade * 0.7) { r *= 0.35; g *= 0.35; b *= 0.4; }
        const k = 1 - (1 - ln[i]) * lineAmt;
        return [r * k, g * k, b * k];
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

  const Logic = { LOOKS, PAPERS, DEFAULTS, analyse, render, loadImage, pixels, boxBlur, xdog, makeStrokes, rankFilter };
  if (typeof window !== "undefined") window.PaintLogic = Logic;
  if (typeof globalThis !== "undefined") globalThis.PaintLogic = Logic;
})();
