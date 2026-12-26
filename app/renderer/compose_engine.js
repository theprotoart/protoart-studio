// 🧪 Compose: three no-AI effects drawn on the page with the canvas (fast enough to follow a slider live).
//  🎞 Double exposure: a second picture blended over the first (Screen, Multiply, Overlay…), moved, sized, faded and
//     brushed in or out, like a boat sailing over a flooded city.
//  🧷 Place on a surface: a flat picture or words laid onto a surface in a photo (stairs, a wall, a road): 4 corner
//     pins for the perspective, bent over the steps by the photo's own light and dark (a displacement map), and
//     shaded by the photo so its texture and shadows come through.
//  🔥 Fire trail: words or a picture smeared into flames along a curved path with bending points.
// Our own code, from published methods (blend modes, homography, displacement, gradient map); nothing copied.
(function () {
  const mk = (w, h) => { const c = document.createElement("canvas"); c.width = Math.max(1, Math.round(w)); c.height = Math.max(1, Math.round(h)); return c; };
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

  const BLENDS = [
    ["screen", "Screen", "Lightens: the darks of the top picture vanish (the classic double exposure)"],
    ["lighten", "Lighten", "Keeps whichever is lighter"],
    ["multiply", "Multiply", "Darkens: the lights of the top picture vanish (ink, shadows)"],
    ["overlay", "Overlay", "Contrast: the top picture's lights and darks over the bottom one"],
    ["soft-light", "Soft light", "A gentle overlay"],
    ["darken", "Darken", "Keeps whichever is darker"],
    ["difference", "Difference", "Inverted where they differ: surreal"],
    ["luminosity", "Luminosity", "The top picture's light and dark in the bottom one's colours"],
    ["source-over", "Normal", "Simply on top (with the opacity)"],
  ];
  const FADES = [["none", "None"], ["bottom", "Fades down"], ["top", "Fades up"], ["left", "Fades left"], ["right", "Fades right"], ["edges", "Soft edges"]];

  // 🎞 the top picture placed (centre x, y as a fraction of the base; scale = its width ÷ the base width; turn in degrees)
  function placeTop(ctx, top, W, H, o) {
    const s = (o.scale || 1) * W / top.width, tw = top.width * s, th = top.height * s;
    ctx.translate(o.x * W, o.y * H);
    ctx.rotate((o.turn || 0) * Math.PI / 180);
    if (o.flip) ctx.scale(-1, 1);
    ctx.drawImage(top, -tw / 2, -th / 2, tw, th);
  }
  function fadeMask(ctx, W, H, kind, amt) {  // the top picture fading out (a gradient multiplied into its alpha)
    if (!kind || kind === "none") return;
    ctx.globalCompositeOperation = "destination-in";
    let g;
    const a = clamp(amt == null ? 0.5 : amt, 0.05, 1);
    if (kind === "edges") {
      g = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * (0.55 - 0.45 * a) * 0.9, W / 2, H / 2, Math.max(W, H) * 0.72);
    } else {
      const [x0, y0, x1, y1] = { bottom: [0, 0, 0, H], top: [0, H, 0, 0], left: [W, 0, 0, 0], right: [0, 0, W, 0] }[kind];
      g = ctx.createLinearGradient(x0, y0, x1, y1);
    }
    g.addColorStop(0, "rgba(0,0,0,1)");
    g.addColorStop(clamp(1 - a, 0, 0.95), "rgba(0,0,0,1)");
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    ctx.globalCompositeOperation = "source-over";
  }
  // 🎚 Blend if (as in a photo editor's layer style): the top picture shows only where its own brightness, and the
  // brightness under it, are within ranges. Each range is 4 values 0..255 [lo0, lo1, hi1, hi0]: fully shown between
  // lo1 and hi1, fading to hidden at lo0 and hi0 (a split handle); [0, 0, 255, 255] = everywhere.
  function bifRamp(v, r) {
    if (!r) return 1;
    const [lo0, lo1, hi1, hi0] = r;
    if (v < lo0 || v > hi0) return 0;
    if (v < lo1) return lo1 > lo0 ? (v - lo0) / (lo1 - lo0) : 1;
    if (v > hi1) return hi0 > hi1 ? (hi0 - v) / (hi0 - hi1) : 1;
    return 1;
  }
  function bifOn(b) {  // a Blend if that hides something (else it's skipped: no cost)
    const off = (r) => !r || (r[0] <= 0 && r[1] <= 0 && r[2] >= 255 && r[3] >= 255);
    return !!b && !(off(b.top) && off(b.under));
  }
  function bifAlpha(b, tr, tg, tb, ur, ug, ub) {  // (both pictures' pixels 0..255)
    return bifRamp(0.299 * tr + 0.587 * tg + 0.114 * tb, b.top) * bifRamp(0.299 * ur + 0.587 * ug + 0.114 * ub, b.under);
  }
  function applyBlendIf(top, base, W, H, b) {  // multiplies the top layer's alpha (canvases W × H) in place
    if (!bifOn(b)) return;
    const tx = top.getContext("2d"), td = tx.getImageData(0, 0, W, H), T = td.data;
    const U = base.getContext("2d").getImageData(0, 0, W, H).data;
    for (let i = 0; i < T.length; i += 4) {
      if (!T[i + 3]) continue;
      T[i + 3] = Math.round(T[i + 3] * bifAlpha(b, T[i], T[i + 1], T[i + 2], U[i], U[i + 1], U[i + 2]));
    }
    tx.putImageData(td, 0, 0);
  }
  function doubleExposure(base, top, W, H, o, mask) {
    const out = mk(W, H), x = out.getContext("2d");
    x.drawImage(base, 0, 0, W, H);
    if (o.baseMono) { x.globalCompositeOperation = "saturation"; x.fillStyle = "#808080"; x.fillRect(0, 0, W, H); x.globalCompositeOperation = "source-over"; }
    if (!top) return out;
    const t = mk(W, H), tx = t.getContext("2d");
    tx.save(); placeTop(tx, top, W, H, o); tx.restore();
    if (o.topMono) { tx.globalCompositeOperation = "saturation"; tx.fillStyle = "#808080"; tx.fillRect(0, 0, W, H); tx.globalCompositeOperation = "destination-in"; tx.save(); placeTop(tx, top, W, H, o); tx.restore(); tx.globalCompositeOperation = "source-over"; }
    fadeMask(tx, W, H, o.fade, o.fadeAmt);
    if (mask) {  // 🖌 painted: white = the top picture shows, black = hidden
      const m = mk(W, H), mx = m.getContext("2d");
      mx.drawImage(mask, 0, 0, W, H);
      const md = mx.getImageData(0, 0, W, H), d = md.data;
      for (let i = 0; i < d.length; i += 4) { d[i + 3] = d[i]; }
      mx.putImageData(md, 0, 0);
      tx.globalCompositeOperation = "destination-in"; tx.drawImage(m, 0, 0); tx.globalCompositeOperation = "source-over";
    }
    applyBlendIf(t, out, W, H, o.bif);  // 🎚
    x.globalAlpha = clamp(o.opacity == null ? 1 : o.opacity, 0, 1);
    x.globalCompositeOperation = o.blend || "screen";
    x.drawImage(t, 0, 0);
    x.globalAlpha = 1; x.globalCompositeOperation = "source-over";
    return out;
  }

  // 🧷 the homography from the unit square (u, v) to the quad p0..p3 (top-left, top-right, bottom-right, bottom-left)
  function squareToQuad(p) {
    const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = p;
    const dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2, sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
    let g = 0, h = 0;
    const den = dx1 * dy2 - dx2 * dy1 || 1e-9;
    if (Math.abs(sx) > 1e-9 || Math.abs(sy) > 1e-9) { g = (sx * dy2 - dx2 * sy) / den; h = (dx1 * sy - sx * dy1) / den; }
    const a = x1 - x0 + g * x1, b = x3 - x0 + h * x3, c = x0, d = y1 - y0 + g * y1, e = y3 - y0 + h * y3, f = y0;
    return [a, b, c, d, e, f, g, h, 1];
  }
  function invert3(m) {
    const [a, b, c, d, e, f, g, h, i] = m;
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C || 1e-12;
    return [A / det, -(b * i - c * h) / det, (b * f - c * e) / det, B / det, (a * i - c * g) / det, -(a * f - c * d) / det,
            C / det, -(a * h - b * g) / det, (a * e - b * d) / det];
  }
  // 🧷 The surface model. The 4 corners frame the stairs (or a wall, a road). Inside them it finds each step edge (a
  // straight line where the light changes the same way all along it), so every tread and every riser is its own flat
  // plane. The planes are "unfolded" into one flat strip (risers 1 unit tall, treads o.depth units deep), the picture is
  // laid on that strip, and each plane maps it back with its own perspective: it folds crisply over each step.
  function lumOf(base, W, H) {
    const c = mk(W, H), x = c.getContext("2d");
    x.drawImage(base, 0, 0, W, H);
    const d = x.getImageData(0, 0, W, H), D = d.data, n = W * H, L = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) L[i] = (0.299 * D[j] + 0.587 * D[j + 1] + 0.114 * D[j + 2]) / 255;
    return { L, data: d, ctx: x, canvas: c };
  }
  function applyH(m, u, v) { const w = m[6] * u + m[7] * v + m[8]; return [(m[0] * u + m[1] * v + m[2]) / w, (m[3] * u + m[4] * v + m[5]) / w]; }
  function sampleL(L, W, H, x, y) {
    x = clamp(x, 0, W - 1.001); y = clamp(y, 0, H - 1.001);
    const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * W + x0;
    return (L[i] * (1 - fx) + L[i + 1] * fx) * (1 - fy) + (L[i + W] * (1 - fx) + L[i + W + 1] * fx) * fy;
  }
  function lineX(p0, p1, x) {  // the point on the line p0–p1 where it crosses the upright line at x
    const dx = p1[0] - p0[0];
    if (Math.abs(dx) < 1e-6) return null;
    const t = (x - p0[0]) / dx;
    return [x, p0[1] + t * (p1[1] - p0[1])];
  }
  function surfaceModel(Lsoft, W, H, o) {
    const pts = o.corners.map(([u, v]) => [u * W, v * H]);
    const Hm = squareToQuad(pts);
    // the quad straightened out: NU columns × NV rows of light (NaN outside the photo)
    const NU = 56, side = Math.max(Math.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1]), Math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]));
    const NV = Math.round(clamp(side * 1.2, 160, 1100));
    const R = new Float32Array(NU * NV);
    for (let r = 0; r < NV; r++) for (let c = 0; c < NU; c++) {
      const [x, y] = applyH(Hm, (c + 0.5) / NU, (r + 0.5) / NV);
      R[r * NU + c] = x < 0 || y < 0 || x > W - 1 || y > H - 1 ? NaN : sampleL(Lsoft, W, H, x, y);
    }
    // step edges: straight lines across, v = v0 + s·(u − ½), where the light changes the same way all along
    // (going down the photo: lit tread → shaded riser at a step's nose, riser → the next tread at its foot)
    const find = o.find == null ? 0.5 : o.find;
    let edges = [];
    if (find > 0.001) {
      const g = 1, D = new Float32Array(NU * NV).fill(NaN);
      for (let r = g; r < NV - g; r++) for (let c = 0; c < NU; c++) D[r * NU + c] = R[(r + g) * NU + c] - R[(r - g) * NU + c];
      const best = [new Float32Array(NV), new Float32Array(NV)], bsl = [new Float32Array(NV), new Float32Array(NV)];
      const maxS = 0.14, nS = 29;
      for (let r = 0; r < NV; r++) {
        for (let k = 0; k < nS; k++) {
          const sl = -maxS + (2 * maxS * k) / (nS - 1);
          let sum = 0, abs = 0, used = 0;
          for (let c = 0; c < NU; c++) {
            const rr = Math.round(r + sl * ((c + 0.5) / NU - 0.5) * NV);
            if (rr < 0 || rr >= NV) continue;
            const d = D[rr * NU + c];
            if (d !== d) continue;
            sum += d; abs += Math.abs(d); used++;
          }
          if (used < NU * 0.4) continue;
          const sc = (Math.abs(sum) / used) * (Math.abs(sum) / (abs + 1e-6));   // strong, and the same way all along
          const w = sum > 0 ? 0 : 1;
          if (sc > best[w][r]) { best[w][r] = sc; bsl[w][r] = sl; }
        }
      }
      let mx = 0; for (let r = 0; r < NV; r++) mx = Math.max(mx, best[0][r], best[1][r]);
      const thr = mx * (0.5 - 0.42 * find), gap = Math.max(2, Math.round(NV * 0.006)), margin = Math.max(2, Math.round(NV * 0.01));
      const peaks = (w, t) => {
        const out = [], S = best[w];
        for (let r = margin; r < NV - margin; r++) {
          if (S[r] < t) continue;
          let ok = true;
          for (let q = Math.max(0, r - gap); q <= Math.min(NV - 1, r + gap); q++) if (S[q] > S[r] || (S[q] === S[r] && q < r)) { ok = false; break; }
          if (ok) out.push({ r, w, sc: S[r], sl: bsl[w][r] });
        }
        return out;
      };
      let cand = peaks(0, thr).concat(peaks(1, thr)).sort((p, q) => p.r - q.r);
      // two edges the same way in a row: one between them was missed (a thin far-away tread); find it, or drop the weaker
      const weak = [peaks(0, thr * 0.25), peaks(1, thr * 0.25)];
      for (let pass = 0; pass < 3; pass++) {
        const fixed = [];
        for (let i = 0; i < cand.length; i++) {
          const e = cand[i], prev = fixed[fixed.length - 1];
          if (prev && prev.w === e.w) {
            const mid = weak[1 - e.w].filter((q) => q.r > prev.r + gap && q.r < e.r - gap).sort((p, q) => q.sc - p.sc)[0];
            if (mid) fixed.push(mid, e);
            else if (e.sc > prev.sc) fixed[fixed.length - 1] = e;
          } else fixed.push(e);
        }
        cand = fixed;
      }
      edges = cand.map((e) => { const v = (e.r + 0.5) / NV; return { a: [v - e.sl / 2, v + e.sl / 2], w: e.w }; });
    }
    // which way round: a nose has the lit tread above it (the light falls going down), unless swapped
    const noseW = o.swap ? 0 : 1;
    edges.forEach((e) => { e.kind = e.w === noseW ? "nose" : "foot"; });
    const bounds = [{ a: [0, 0], kind: "side" }].concat(edges, [{ a: [1, 1], kind: "side" }]);
    // each edge's two ends. A step's foot (and the corners' sides) lies on the corner lines; a nose sits straight
    // above the foot below it (the riser between them stands upright), not on the corner line
    bounds.forEach((e) => { e.p = [applyH(Hm, 0, e.a[0]), applyH(Hm, 1, e.a[1])]; });
    for (let i = 0; i < bounds.length - 1; i++) {
      const e = bounds[i], below = bounds[i + 1];
      if (e.kind !== "nose" || below.kind === "nose") continue;
      const q0 = lineX(e.p[0], e.p[1], below.p[0][0]), q1 = lineX(e.p[0], e.p[1], below.p[1][0]);
      if (q0 && q1) e.p = [q0, q1];
    }
    const planes = [];
    for (let i = 0; i + 1 < bounds.length; i++) {
      const top = bounds[i], bot = bounds[i + 1];
      const q = [top.p[0], top.p[1], bot.p[1], bot.p[0]];
      const kind = !edges.length ? "flat" : bot.kind === "nose" ? "tread" : bot.kind === "foot" ? "riser" : top.kind === "nose" ? "riser" : "tread";
      const wpx = (Math.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]) + Math.hypot(q[2][0] - q[3][0], q[2][1] - q[3][1])) / 2;
      const hpx = Math.hypot((q[2][0] + q[3][0] - q[0][0] - q[1][0]) / 2, (q[2][1] + q[3][1] - q[0][1] - q[1][1]) / 2);
      const H1 = squareToQuad(q);
      planes.push({ a: top.a, b: bot.a, quad: q, H: H1, Hi: invert3(H1), kind, wpx, hpx, cut: top.kind === "side" || bot.kind === "side" });
    }
    const n = planes.length, depth = o.depth == null ? 1.6 : o.depth;
    const med = (xs) => { xs = xs.slice().sort((p, q) => p - q); return xs.length ? xs[xs.length >> 1] : 0; };
    // how long each plane is unfolded: risers 1, treads `depth`; a plane cut by the corners' line, a share of that
    planes.forEach((p) => {
      p.len = p.kind === "tread" ? depth : 1;
      if (p.cut && n > 2) {
        const ref = med(planes.filter((q) => !q.cut && q.kind === p.kind).map((q) => q.hpx));
        if (ref > 0) p.len *= clamp(p.hpx / ref, 0.05, 1);
      }
    });
    // how wide the stairs are, in riser heights (from the risers' shape in the photo; a flat surface: its own shape)
    const ris = planes.filter((p) => p.kind === "riser" && !p.cut).map((p) => p.wpx / Math.max(1, p.hpx));
    let width = ris.length ? med(ris) : n === 1 ? planes[0].wpx / Math.max(1, planes[0].hpx) : med(planes.map((p) => p.wpx)) / Math.max(1, planes.reduce((s, p) => s + p.hpx, 0)) * planes.reduce((s, p) => s + p.len, 0);
    let y = 0;
    for (let i = n - 1; i >= 0; i--) { planes[i].y0 = y; y += planes[i].len; }
    width = Math.max(0.05, width);
    planes.forEach((p) => { p.ox = 0; p.ax = width; p.oy = p.y0; p.ay = p.len; });
    return { kind: "stairs", Hm, Hi: invert3(Hm), planes, edges, lines: edges.map((e) => e.a), width, length: Math.max(0.05, y) };
  }
  // 🏢 Corners and walls: points along the top and the bottom of the walls (o.folds.top / .bottom, left to right);
  // each pair of neighbours is one flat wall, each inner pair a fold (a building's corner). Each wall's true width
  // (for its height) comes from its perspective: the camera's focal length is found from the walls' right angles.
  function trueAspect(Hq, W, H, f) {
    const cx = W / 2, cy = H / 2;
    const k = (hx, hy, hz) => Math.hypot((hx - cx * hz) / f, (hy - cy * hz) / f, hz);
    return k(Hq[0], Hq[3], Hq[6]) / Math.max(1e-9, k(Hq[1], Hq[4], Hq[7]));
  }
  function focalOf(Hq, W, H) {  // from the wall's corners being right angles (none if it's seen straight on)
    const cx = W / 2, cy = H / 2, a = [Hq[0] - cx * Hq[6], Hq[3] - cy * Hq[6], Hq[6]], b = [Hq[1] - cx * Hq[7], Hq[4] - cy * Hq[7], Hq[7]];
    if (Math.abs(a[2] * b[2]) < 1e-12) return 0;
    const f2 = -(a[0] * b[0] + a[1] * b[1]) / (a[2] * b[2]);
    return f2 > 0 ? Math.sqrt(f2) : 0;
  }
  // ✏️ Drawn planes (up): a line across each step edge, bottom to top (o.chain.a = left ends, .b = right ends); every
  // plane between two lines is flat, all as wide as the stairs, and as long as its perspective says
  function foldsModel(W, H, o, up) {
    const src = up ? o.chain : o.folds;
    const T = (up ? src.a : src.top).map(([u, v]) => [u * W, v * H]), B = (up ? src.b : src.bottom).map(([u, v]) => [u * W, v * H]);
    const planes = [];
    for (let i = 0; i + 1 < T.length; i++) {
      const q = up ? [T[i + 1], B[i + 1], B[i], T[i]] : [T[i], T[i + 1], B[i + 1], B[i]], Hq = squareToQuad(q);
      planes.push({ quad: q, H: Hq, Hi: invert3(Hq), kind: up ? "step" : "wall" });
    }
    const fs = planes.map((p) => focalOf(p.H, W, H)).filter((f) => f > Math.max(W, H) * 0.3 && f < Math.max(W, H) * 6).sort((a, b) => a - b);
    const f = fs.length ? fs[fs.length >> 1] : Math.max(W, H) * 1.2;
    if (!up) planes.forEach((p, i) => { p.prev = planes[i - 1] || null; p.next = planes[i + 1] || null; });  // (for foldT)
    let x = 0;
    planes.forEach((p) => {
      const asp = clamp(trueAspect(p.H, W, H, f), 0.05, 20);
      if (up) { p.ox = 0; p.ax = 1; p.oy = x; p.ay = 1 / asp; x += 1 / asp; }   // (bottom plane first: y counts up)
      else { p.ox = x; p.ax = asp; p.oy = 0; p.ay = 1; x += asp; }
    });
    // the area the picture may cover: the whole strip of walls (or steps)
    return up ? { kind: "folds", planes, edges: [], lines: [], width: 1, length: Math.max(0.05, x), focal: f }
              : { kind: "folds", planes, edges: [], lines: [], width: Math.max(0.05, x), length: 1, focal: f };
  }
  // 🛢 Round (a tower, a pillar, a can): its two outer edges (o.round.top / .bottom: left, middle, right points of
  // the top and bottom rims, which curve) . A photo pixel's place round the cylinder: across the visible half by the
  // angle (asin), so the picture squeezes towards the edges like on a real drum
  function roundModel(W, H, o) {
    const T = o.round.top.map(([u, v]) => [u * W, v * H]), B = o.round.bottom.map(([u, v]) => [u * W, v * H]);
    const rim = (R, u) => { const k = Math.sqrt(Math.max(0, 1 - (2 * u - 1) ** 2));  // left → right along a rim (an ellipse's half)
      return [R[0][0] + (R[2][0] - R[0][0]) * u + (R[1][0] - (R[0][0] + R[2][0]) / 2) * k, R[0][1] + (R[2][1] - R[0][1]) * u + (R[1][1] - (R[0][1] + R[2][1]) / 2) * k]; };
    const at = (u, t) => { const a = rim(T, u), b = rim(B, u); return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]; };
    const dia = (Math.hypot(T[2][0] - T[0][0], T[2][1] - T[0][1]) + Math.hypot(B[2][0] - B[0][0], B[2][1] - B[0][1])) / 2;
    const hgt = (Math.hypot(B[0][0] - T[0][0], B[0][1] - T[0][1]) + Math.hypot(B[2][0] - T[2][0], B[2][1] - T[2][1])) / 2;
    const width = Math.PI * dia / 2 / Math.max(1, hgt);   // the visible half of the way round, in heights
    const map = (px, py) => {  // → [X, Y, outside]
      let t = 0.5, u = 0.5;
      for (let it = 0; it < 6; it++) {
        const l = [T[0][0] + (B[0][0] - T[0][0]) * t, T[0][1] + (B[0][1] - T[0][1]) * t], r = [T[2][0] + (B[2][0] - T[2][0]) * t, T[2][1] + (B[2][1] - T[2][1]) * t];
        const dx = r[0] - l[0], dy = r[1] - l[1];
        u = ((px - l[0]) * dx + (py - l[1]) * dy) / Math.max(1e-6, dx * dx + dy * dy);
        const uc = clamp(u, 0, 1), a = rim(T, uc), b = rim(B, uc);
        const ex = b[0] - a[0], ey = b[1] - a[1];
        t = ((px - a[0]) * ex + (py - a[1]) * ey) / Math.max(1e-6, ex * ex + ey * ey);
      }
      const out = u < 0 || u > 1 || t < 0 || t > 1;
      const th = Math.asin(clamp(2 * u - 1, -1, 1));
      return [((th + Math.PI / 2) / Math.PI) * width, 1 - t, out];
    };
    const toImage = (X, Y) => { const th = (X / width) * Math.PI - Math.PI / 2; return at((Math.sin(th) + 1) / 2, 1 - Y); };
    const quad = [T[0], T[1], T[2], B[2], B[1], B[0]];
    return { kind: "round", planes: [{ quad }], edges: [], lines: [], width, length: 1, map, toImage, rimAt: at };
  }
  // 🏢 a building's corner: two walls whose guides are put by hand never agree exactly on how high a point on their
  // shared corner is (each wall's perspective spreads the heights its own way), so words crossing the corner stepped
  // up or down there. Both walls now use the average of the two at the corner, eased back to their own across the wall.
  function foldT(p, s, t) {
    if (!p.prev && !p.next) return t;
    const at = (q, side) => { const pt = applyH(p.H, side, t); return applyH(q.Hi, pt[0], pt[1])[1]; };
    const dl = p.prev ? (at(p.prev, 0) - t) / 2 : 0, dr = p.next ? (at(p.next, 1) - t) / 2 : 0;
    return t + (1 - s) * dl + s * dr;
  }
  function planeOf(m, px, py) {  // which flat part a photo pixel is on, and where on it (s across, t down)
    if (m.kind === "folds") {
      let best = null, bd = Infinity;
      for (const p of m.planes) {
        const h = p.Hi, w = h[6] * px + h[7] * py + h[8];
        const s = (h[0] * px + h[1] * py + h[2]) / w, t = (h[3] * px + h[4] * py + h[5]) / w;
        if (s >= 0 && s <= 1 && t >= 0 && t <= 1) return [p, s, foldT(p, s, t)];
        const d = Math.max(0, -s, s - 1) + Math.max(0, -t, t - 1);
        if (d < bd) { bd = d; best = [p, s, t]; }
      }
      return best ? [best[0], best[1], best[2], true] : null;
    }
    const [u, v] = applyH(m.Hi, px, py);
    const p = planeAt(m, u, v), [s, t] = applyH(p.Hi, px, py);
    return [p, s, t, u < 0 || v < 0 || u > 1 || v > 1];
  }
  function flatToImage(m, X, Y) {  // (X across in 0..width, Y up in 0..length) → photo pixels
    if (m.toImage) return m.toImage(X, Y);
    const P = m.planes;
    let p;
    if (m.kind === "folds" && P.length > 1 && P[1].oy > 0) p = P.find((q) => Y >= q.oy && Y <= q.oy + q.ay) || (Y < 0 ? P[0] : P[P.length - 1]);
    else if (m.kind === "folds") p = P.find((q) => X >= q.ox && X <= q.ox + q.ax) || (X < 0 ? P[0] : P[P.length - 1]);
    else p = P.find((q) => Y >= q.oy && Y <= q.oy + q.ay) || (Y < 0 ? P[P.length - 1] : P[0]);
    const sx = (X - p.ox) / p.ax, want = 1 - (Y - p.oy) / p.ay;
    let t = want;
    if (m.kind === "folds" && (p.prev || p.next)) for (let k = 0; k < 6; k++) t += want - foldT(p, sx, t);  // (undo the corner's averaging)
    return applyH(p.H, sx, t);
  }
  function imageToFlat(m, px, py) {
    if (m.map) { const r = m.map(px, py); return [r[0], r[1]]; }
    const r = planeOf(m, px, py);
    if (!r) return [0, 0];
    const [p, s, t] = r;
    return [p.ox + s * p.ax, p.oy + (1 - t) * p.ay];
  }
  function planeAt(m, u, v) {
    const P = m.planes;
    for (let i = 0; i < P.length; i++) { const b = P[i].b; if (v <= b[0] + (b[1] - b[0]) * u) return P[i]; }
    return P[P.length - 1];
  }
  function drawSteps(x, m, W) {  // the found step edges as dashed lines (the preview only): yellow noses, blue feet
    x.save(); x.lineWidth = Math.max(1, W / 450); x.setLineDash([W / 120, W / 160]);
    m.edges.forEach((e) => { x.strokeStyle = e.kind === "nose" ? "rgba(255,210,60,.95)" : "rgba(80,200,255,.95)"; x.beginPath(); x.moveTo(e.p[0][0], e.p[0][1]); x.lineTo(e.p[1][0], e.p[1][1]); x.stroke(); });
    x.restore();
  }
  // the ways the picture can sit on the surface (each channel 0..1: the photo b, the picture g)
  function mix(mode, b, g) {
    switch (mode) {
      case "multiply": return b * g;                                                      // printed ink: the photo's darks stay
      case "overlay": return b < 0.5 ? 2 * b * g : 1 - 2 * (1 - b) * (1 - g);             // the photo's light and dark, tinted
      case "soft": return g < 0.5 ? b - (1 - 2 * g) * b * (1 - b) : b + (2 * g - 1) * ((b < 0.25 ? ((16 * b - 12) * b + 4) * b : Math.sqrt(b)) - b);
      case "screen": return 1 - (1 - b) * (1 - g);
      case "project": return Math.min(1, b * (0.25 + 1.6 * g) + 0.12 * g * g);           // a projector's light on it
      default: return g;
    }
  }
  const SURF_BLENDS = [["paint", "🎨 Painted on"], ["multiply", "✒️ Multiply (printed ink)"], ["overlay", "◐ Overlay"], ["soft", "🌫 Soft light"], ["project", "📽 Light projection"], ["screen", "✨ Screen"]];
  function drawGrid(x, m, W) {  // ▦ a perspective grid on every plane (the preview only), squares of the same real size everywhere
    const step = Math.max(m.width, m.length) / 16;
    x.save(); x.lineWidth = Math.max(1, W / 900); x.strokeStyle = "rgba(120,140,255,.55)";
    if (m.toImage && m.kind === "round") {
      const line = (f) => { x.beginPath(); for (let k = 0; k <= 40; k++) { const [px, py] = f(k / 40); k ? x.lineTo(px, py) : x.moveTo(px, py); } x.stroke(); };
      for (let X = 0; X <= m.width + 1e-9; X += step) line((k) => m.toImage(X, k));
      line((k) => m.toImage(m.width, k));
      for (let Y = 0; Y <= 1 + 1e-9; Y += step) line((k) => m.toImage(k * m.width, Y));
      line((k) => m.toImage(k * m.width, 1));
      x.restore(); return;
    }
    for (const p of m.planes) {
      const seg = (a, b) => { const p0 = applyH(p.H, a[0], a[1]), p1 = applyH(p.H, b[0], b[1]); x.moveTo(p0[0], p0[1]); x.lineTo(p1[0], p1[1]); };
      x.beginPath();
      for (let X = Math.ceil(p.ox / step) * step; X <= p.ox + p.ax + 1e-9; X += step) { const s = (X - p.ox) / p.ax; seg([s, 0], [s, 1]); }
      for (let Y = Math.ceil(p.oy / step) * step; Y <= p.oy + p.ay + 1e-9; Y += step) { const t = 1 - (Y - p.oy) / p.ay; seg([0, t], [1, t]); }
      seg([0, 0], [1, 0]); seg([1, 0], [1, 1]); seg([1, 1], [0, 1]); seg([0, 1], [0, 0]);
      x.stroke();
    }
    x.restore();
  }
  function surface(base, graphic, W, H, o, model) {
    const { L, data: bd, ctx: x, canvas: out } = lumOf(base, W, H);
    const r = Math.max(1, Math.round(Math.max(W, H) / 500));
    const Ls = boxBlur(L, W, H, r);
    const m = model || modelFor(L, W, H, o);
    if (!graphic) { if (o.showGrid) drawGrid(x, m, W); if (o.showSteps) drawSteps(x, m, W); return out; }
    const B = bd.data;
    const gw = graphic.width, gh = graphic.height, gc = mk(gw, gh).getContext("2d");
    gc.drawImage(graphic, 0, 0);
    const G = gc.getImageData(0, 0, gw, gh).data;
    const pts = m.kind === "folds" || m.kind === "round" ? [].concat(...m.planes.map((p) => p.quad)) : o.corners.map(([u, v]) => [u * W, v * H]);
    let minX = W, minY = H, maxX = 0, maxY = 0;
    for (const [px, py] of pts) { minX = Math.min(minX, px); maxX = Math.max(maxX, px); minY = Math.min(minY, py); maxY = Math.max(maxY, py); }
    minX = clamp(Math.floor(minX), 0, W - 1); maxX = clamp(Math.ceil(maxX), 0, W - 1);
    minY = clamp(Math.floor(minY), 0, H - 1); maxY = clamp(Math.ceil(maxY), 0, H - 1);
    // the paint's light: the photo's light over its well-lit parts (so paint on a riser in shade is darker)
    const hist = [];
    for (let y = minY; y <= maxY; y += 3) for (let xx = minX; xx <= maxX; xx += 3) hist.push(Ls[y * W + xx]);
    hist.sort((p, q) => p - q);
    const Lref = Math.max(0.08, hist.length ? hist[Math.floor(hist.length * 0.8)] : 0.5);
    const shadeAmt = o.shade == null ? 0.8 : o.shade, op = o.opacity == null ? 1 : o.opacity;
    // where the picture sits on the unfolded strip
    const at = o.at || [0.5, 0.5], size = (o.size == null ? 0.8 : o.size) * m.width, turn = ((o.turn || 0) * Math.PI) / 180;
    const cx = at[0] * m.width, cy = at[1] * m.length, gW = size, gH = (size * gh) / gw, cs = Math.cos(turn), sn = Math.sin(turn);
    const wear = o.wear == null ? 0.35 : o.wear, blend = o.blend || "paint", bif = bifOn(o.bif) ? o.bif : null;
    for (let y = minY; y <= maxY; y++) {
      for (let xx = minX; xx <= maxX; xx++) {
        let fx, fy;
        if (m.map) { const r1 = m.map(xx + 0.5, y + 0.5); if (r1[2]) continue; fx = r1[0] - cx; fy = r1[1] - cy; }
        else {
          const r0 = planeOf(m, xx + 0.5, y + 0.5);
          if (!r0 || r0[3]) continue;   // (outside the corners)
          const [p, s, t] = r0;
          fx = p.ox + s * p.ax - cx; fy = p.oy + (1 - t) * p.ay - cy;   // on the unfolded strip, from the picture's centre
        }
        const gx = ((fx * cs + fy * sn) / gW + 0.5) * gw - 0.5;            // turned (counter-clockwise), up the stairs = up the picture
        const gy = (0.5 - (-fx * sn + fy * cs) / gH) * gh - 0.5;
        if (gx < -1 || gy < -1 || gx > gw || gy > gh) continue;
        // bilinear, with see-through outside the picture (soft, clean edges)
        const x0 = Math.floor(gx), y0 = Math.floor(gy), ax = gx - x0, ay = gy - y0;
        let cr = 0, cg = 0, cb = 0, ca = 0;
        for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
          const sx = x0 + dx, sy = y0 + dy;
          if (sx < 0 || sy < 0 || sx >= gw || sy >= gh) continue;
          const wgt = (dx ? ax : 1 - ax) * (dy ? ay : 1 - ay), k = (sy * gw + sx) * 4, al = (G[k + 3] / 255) * wgt;
          cr += G[k] * al; cg += G[k + 1] * al; cb += G[k + 2] * al; ca += al;
        }
        if (ca <= 0.002) continue;
        cr /= ca; cg /= ca; cb /= ca;
        const i = y * W + xx, j = i * 4;
        // the photo's shadows and texture come through; worn paint lets a little of the ground show in its dark grain
        const rel = L[i] / Lref, shade = Math.pow(clamp(rel, 0.12, 1.25), shadeAmt);
        const grain = clamp((L[i] - Ls[i]) * 6, -1, 1);
        let a = ca * op * (1 - wear * clamp(-grain, 0, 1) * 0.8);
        if (bif) a *= bifAlpha(bif, cr, cg, cb, B[j], B[j + 1], B[j + 2]);  // 🎚 blend if
        if (blend === "paint") {
          B[j] = B[j] * (1 - a) + Math.min(255, cr * shade) * a;
          B[j + 1] = B[j + 1] * (1 - a) + Math.min(255, cg * shade) * a;
          B[j + 2] = B[j + 2] * (1 - a) + Math.min(255, cb * shade) * a;
        } else {
          const c3 = [cr, cg, cb];
          for (let q = 0; q < 3; q++) { const b0 = B[j + q] / 255, g0 = c3[q] / 255; B[j + q] = (b0 * (1 - a) + mix(blend, b0, g0) * a) * 255; }
        }
      }
    }
    x.putImageData(bd, 0, 0);
    if (o.showGrid) drawGrid(x, m, W);
    if (o.showSteps) drawSteps(x, m, W);
    return out;
  }
  function surfaceModelFor(base, W, H, o) {  // the model alone (for the window's handles and step count)
    const { L } = lumOf(base, W, H);
    const r = Math.max(1, Math.round(Math.max(W, H) / 500));
    return modelFor(L, W, H, o);
  }
  function modelFor(L, W, H, o) {
    if (o.shape === "folds" && o.folds && o.folds.top && o.folds.top.length >= 2) return foldsModel(W, H, o, false);
    if (o.shape === "draw" && o.chain && o.chain.a && o.chain.a.length >= 2) return foldsModel(W, H, o, true);
    if (o.shape === "round" && o.round && o.round.top) return roundModel(W, H, o);
    return surfaceModel(L, W, H, o.shape === "flat" ? Object.assign({}, o, { find: 0 }) : o);
  }
  function boxBlur(src, w, h, r) {  // one box pass across and down (running sums)
    r = Math.max(1, Math.round(r));
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h), n = 2 * r + 1;
    for (let y = 0; y < h; y++) {
      let s = 0; const o = y * w;
      for (let x = -r; x <= r; x++) s += src[o + clamp(x, 0, w - 1)];
      for (let x = 0; x < w; x++) { tmp[o + x] = s / n; s += src[o + Math.min(w - 1, x + r + 1)] - src[o + Math.max(0, x - r)]; }
    }
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let y = -r; y <= r; y++) s += tmp[clamp(y, 0, h - 1) * w + x];
      for (let y = 0; y < h; y++) { out[y * w + x] = s / n; s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x]; }
    }
    return out;
  }
  // 🔤 words as a picture: a coloured band with the words on it (the band can be see-through)
  function wordsPicture(o, W) {
    const size = Math.round(W * 0.14), pad = Math.round(size * 0.45);
    const c0 = mk(10, 10).getContext("2d");
    const font = `${o.bold === false ? 600 : 900} ${size}px ${o.font || "'Helvetica Neue', Arial, sans-serif"}`;
    c0.font = font;
    const lines = String(o.text || "").split("\n").filter((l) => l.trim()).slice(0, 4);
    if (!lines.length) lines.push(" ");
    const tw = Math.max(...lines.map((l) => c0.measureText(l).width));
    const bh = lines.length * size * 1.1 + pad * 1.4, head = o.arrow ? bh * 1.15 : 0;   // ➜ an arrow: the band ends in a point
    const c = mk(tw + pad * 2 + head, o.arrow ? bh * 1.9 : bh), x = c.getContext("2d");
    const top = (c.height - bh) / 2;
    if (o.band && o.band !== "none") {
      x.fillStyle = o.band;
      if (o.arrow) {
        x.beginPath(); x.moveTo(0, top); x.lineTo(c.width - head, top); x.lineTo(c.width - head, 0); x.lineTo(c.width, c.height / 2);
        x.lineTo(c.width - head, c.height); x.lineTo(c.width - head, top + bh); x.lineTo(0, top + bh); x.closePath(); x.fill();
      } else x.fillRect(0, 0, c.width, c.height);
    }
    x.font = font; x.fillStyle = o.ink || "#ffffff"; x.textBaseline = "middle"; x.textAlign = "center";
    lines.forEach((l, i) => x.fillText(l, (c.width - head) / 2, top + pad * 0.7 + size * 1.1 * (i + 0.5)));
    return c;
  }

  // 🔥 fire along a quadratic curve through p0 (the shape), p1 (the bend) and p2 (the end)
  const PALETTES = {
    fire: [[0, 0, 0, 0], [0.18, 90, 6, 0], [0.38, 200, 30, 0], [0.6, 255, 110, 0], [0.8, 255, 200, 60], [1, 255, 250, 225]],
    blue: [[0, 0, 0, 0], [0.2, 0, 20, 90], [0.45, 20, 90, 230], [0.7, 90, 190, 255], [1, 235, 250, 255]],
    green: [[0, 0, 0, 0], [0.2, 0, 60, 10], [0.45, 30, 170, 40], [0.7, 140, 255, 90], [1, 240, 255, 220]],
    purple: [[0, 0, 0, 0], [0.2, 40, 0, 70], [0.45, 140, 20, 200], [0.7, 230, 100, 255], [1, 255, 235, 255]],
    smoke: [[0, 0, 0, 0], [0.3, 40, 40, 44], [0.6, 120, 120, 126], [1, 235, 235, 238]],
  };
  function lut(name) {
    const P = PALETTES[name] || PALETTES.fire, t = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const v = i / 255; let k = 0;
      while (k < P.length - 2 && v > P[k + 1][0]) k++;
      const a = P[k], b = P[k + 1], f = clamp((v - a[0]) / Math.max(1e-6, b[0] - a[0]), 0, 1);
      for (let c = 0; c < 3; c++) t[i * 3 + c] = a[c + 1] + (b[c + 1] - a[c + 1]) * f;
    }
    return t;
  }
  const bez = (p0, c, p2, t) => [(1 - t) * (1 - t) * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p2[0], (1 - t) * (1 - t) * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p2[1]];
  function shapeOf(o, src, W, H) {  // the burning shape: words, or a picture (its see-through parts, or its bright parts)
    const s = mk(W, H), x = s.getContext("2d");
    const p0 = [o.p0[0] * W, o.p0[1] * H], size = (o.size || 0.4) * Math.min(W, H);
    if (o.source === "picture" && src) {
      const k = size / Math.max(src.width, src.height), w = src.width * k, h = src.height * k;
      x.drawImage(src, p0[0] - w / 2, p0[1] - h / 2, w, h);
      const d = x.getImageData(0, 0, W, H), a = d.data;
      let opaque = true;
      for (let i = 3; i < a.length; i += 4 * 97) if (a[i] > 0 && a[i] < 250) { opaque = false; break; }
      for (let i = 0; i < a.length; i += 4) {  // (a photo with no see-through parts: its bright parts burn)
        const l = (a[i] * 0.299 + a[i + 1] * 0.587 + a[i + 2] * 0.114) / 255;
        const m = opaque && a[i + 3] > 0 ? clamp((l - 0.35) / 0.4, 0, 1) : a[i + 3] / 255;
        a[i] = a[i + 1] = a[i + 2] = 255; a[i + 3] = m * 255;
      }
      x.putImageData(d, 0, 0);
    } else {
      const lines = String(o.text || "S").split("\n").filter((l) => l.trim()).slice(0, 3);
      const fs = size / Math.max(1, lines.length) * 0.95;
      x.font = `900 ${fs}px ${o.font || "Georgia, 'Times New Roman', serif"}`;
      x.fillStyle = "#fff"; x.textAlign = "center"; x.textBaseline = "middle";
      lines.forEach((l, i) => x.fillText(l, p0[0], p0[1] + (i - (lines.length - 1) / 2) * fs * 1.05));
    }
    return s;
  }
  function fireTrail(base, src, W, H, o) {
    const out = mk(W, H), x = out.getContext("2d");
    if (base && o.onPhoto) x.drawImage(base, 0, 0, W, H); else { x.fillStyle = "#000"; x.fillRect(0, 0, W, H); }
    const shape = shapeOf(o, src, W, H);
    const p0 = [o.p0[0] * W, o.p0[1] * H], p1 = [o.p1[0] * W, o.p1[1] * H], p2 = [o.p2[0] * W, o.p2[1] * H];
    const c = [2 * p1[0] - (p0[0] + p2[0]) / 2, 2 * p1[1] - (p0[1] + p2[1]) / 2];  // (the curve passes through the bend point)
    const acc = mk(W, H), ax = acc.getContext("2d");
    ax.fillStyle = "#000"; ax.fillRect(0, 0, W, H);
    ax.globalCompositeOperation = "lighter";
    const N = o.draft ? 60 : 140, side = Math.min(W, H), len = clamp(o.length == null ? 1 : o.length, 0.2, 1.5);
    const spread = (o.spread == null ? 0.5 : o.spread) * side * 0.03, turb = (o.turb == null ? 0.5 : o.turb) * side * 0.035;
    const seed = (o.seed || 1) * 1.7;
    for (let i = N; i >= 1; i--) {  // (far, soft and dim first; near, sharp and bright last)
      const t = i / N, tt = Math.min(1, t * len);
      const [bx, by] = bez(p0, c, p2, tt);
      const [nx, ny] = bez(p0, c, p2, Math.min(1, tt + 0.01));
      const dl = Math.hypot(nx - bx, ny - by) || 1, perp = [-(ny - by) / dl, (nx - bx) / dl];
      const wob = turb * t * (Math.sin(t * 11 + seed) * 0.7 + Math.sin(t * 23 + seed * 2.3) * 0.3);
      ax.filter = `blur(${(0.4 + spread * t * t * 2.2).toFixed(1)}px)`;  // (sharp streaks near the shape, soft far away)
      ax.globalAlpha = (0.045 * Math.pow(1 - t, 0.9) + 0.004) * 140 / N;
      const sc = 1 + t * 0.12;
      ax.setTransform(sc, 0, 0, sc, bx - p0[0] * sc + perp[0] * wob, by - p0[1] * sc + perp[1] * wob);
      ax.drawImage(shape, 0, 0);
    }
    ax.setTransform(1, 0, 0, 1, 0, 0); ax.filter = "none"; ax.globalAlpha = 1; ax.globalCompositeOperation = "source-over";
    // the gradient map (black → red → orange → yellow → white), with flickering tongues from a little noise
    const id = ax.getImageData(0, 0, W, H), d = id.data, T = lut(o.palette || "fire");
    const nz = noiseField(W, H, Math.max(6, side / 28), seed), gain = 0.6 + (o.heat == null ? 0.5 : o.heat) * 0.8;
    let mx = 1;
    for (let i = 0; i < d.length; i += 4) if (d[i] > mx) mx = d[i];
    for (let i = 0, p = 0; i < d.length; i += 4, p++) {
      let v = d[i] / mx;  // (the brightest point of the trail = 1, whatever the shape's size)
      v = Math.pow(v, 1.25) * (0.72 + 0.56 * nz[p]) * gain;
      v = clamp(v, 0, 1);
      const k = (v * 255 | 0) * 3;
      d[i] = T[k]; d[i + 1] = T[k + 1]; d[i + 2] = T[k + 2]; d[i + 3] = 255;
    }
    ax.putImageData(id, 0, 0);
    x.globalCompositeOperation = "screen"; x.drawImage(acc, 0, 0); x.globalCompositeOperation = "source-over";
    // the shape itself on top, white-hot with a glow
    if (o.core !== false) {
      const hot = mk(W, H), hx = hot.getContext("2d");
      hx.drawImage(shape, 0, 0);
      hx.globalCompositeOperation = "source-in"; hx.fillStyle = o.palette === "smoke" ? "#f4f4f6" : "#fff8e8"; hx.fillRect(0, 0, W, H);
      x.save(); x.shadowColor = o.palette === "blue" ? "rgba(120,200,255,.9)" : o.palette === "green" ? "rgba(140,255,120,.9)" : o.palette === "purple" ? "rgba(230,120,255,.9)" : "rgba(255,190,80,.9)";
      x.shadowBlur = side * 0.03; x.drawImage(hot, 0, 0); x.restore();
    }
    return out;
  }
  function noiseField(W, H, cell, seed) {  // smooth value noise, stretched a little upward (tongues of flame)
    const gw = Math.ceil(W / cell) + 2, gh = Math.ceil(H / (cell * 1.8)) + 2, g = new Float32Array(gw * gh);
    let s = Math.floor(seed * 1e4) & 0x7fffffff || 7;
    for (let i = 0; i < g.length; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; g[i] = s / 0x7fffffff; }
    const out = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {
      const fy = y / (cell * 1.8), y0 = fy | 0, ty = fy - y0, sy = ty * ty * (3 - 2 * ty);
      for (let x = 0; x < W; x++) {
        const fx = x / cell, x0 = fx | 0, tx = fx - x0, sx = tx * tx * (3 - 2 * tx);
        const a = g[y0 * gw + x0], b = g[y0 * gw + x0 + 1], c = g[(y0 + 1) * gw + x0], d = g[(y0 + 1) * gw + x0 + 1];
        out[y * W + x] = (a * (1 - sx) + b * sx) * (1 - sy) + (c * (1 - sx) + d * sx) * sy;
      }
    }
    return out;
  }

  window.ComposeLogic = { BLENDS, FADES, PALETTES: Object.keys(PALETTES), bifRamp, bifOn, bifAlpha, doubleExposure, surface, SURF_BLENDS, surfaceModelFor, flatToImage, imageToFlat, wordsPicture, fireTrail, squareToQuad, invert3, mk, foldT, planeOf };
})();
