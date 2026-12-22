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
  function surface(base, graphic, W, H, o) {
    const out = mk(W, H), x = out.getContext("2d");
    x.drawImage(base, 0, 0, W, H);
    if (!graphic) return out;
    const bd = x.getImageData(0, 0, W, H), B = bd.data;
    const gw = graphic.width, gh = graphic.height, gc = mk(gw, gh).getContext("2d");
    gc.drawImage(graphic, 0, 0);
    const G = gc.getImageData(0, 0, gw, gh).data;
    // the photo's light and dark, softened: it bends the graphic (displacement) and shades it
    const n = W * H, L = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) L[i] = (0.299 * B[j] + 0.587 * B[j + 1] + 0.114 * B[j + 2]) / 255;
    const r = Math.max(1, Math.round(Math.max(W, H) / 400)), r2 = Math.max(2, Math.round(Math.max(W, H) / 160));
    const Ls = boxBlur(boxBlur(L, W, H, r), W, H, r);
    const Lb = boxBlur(boxBlur(L, W, H, r2), W, H, r2);  // (bending follows the big shapes, the steps, not the grain)
    const pts = o.corners.map(([u, v]) => [u * W, v * H]);
    const Hm = squareToQuad(pts), Hi = invert3(Hm);
    let minX = W, minY = H, maxX = 0, maxY = 0;
    for (const [px, py] of pts) { minX = Math.min(minX, px); maxX = Math.max(maxX, px); minY = Math.min(minY, py); maxY = Math.max(maxY, py); }
    const pad = Math.ceil(Math.max(W, H) * 0.12 * (o.bend || 0)) + 2;
    minX = clamp(Math.floor(minX) - pad, 0, W - 1); maxX = clamp(Math.ceil(maxX) + pad, 0, W - 1);
    minY = clamp(Math.floor(minY) - pad, 0, H - 1); maxY = clamp(Math.ceil(maxY) + pad, 0, H - 1);
    // the shading reference: the photo's middle light inside the quad
    let sum = 0, cnt = 0;
    for (let y = minY; y <= maxY; y += 3) for (let xx = minX; xx <= maxX; xx += 3) { sum += Ls[y * W + xx]; cnt++; }
    const Lref = Math.max(0.08, sum / Math.max(1, cnt));
    const bend = (o.bend || 0) * Math.max(W, H) * 0.12, shadeAmt = o.shade == null ? 0.7 : o.shade, op = o.opacity == null ? 1 : o.opacity;
    for (let y = minY; y <= maxY; y++) {
      for (let xx = minX; xx <= maxX; xx++) {
        const i = y * W + xx;
        const dsp = (Lb[i] - Lref) * bend;  // (lighter treads and darker risers push it different ways: it breaks at each step)
        const X = xx, Y = y - dsp;
        const den = Hi[6] * X + Hi[7] * Y + Hi[8];
        const u = (Hi[0] * X + Hi[1] * Y + Hi[2]) / den, v = (Hi[3] * X + Hi[4] * Y + Hi[5]) / den;
        if (u < 0 || v < 0 || u >= 1 || v >= 1) continue;
        const gx = Math.min(gw - 1, (u * gw) | 0), gy = Math.min(gh - 1, (v * gh) | 0), k = (gy * gw + gx) * 4;
        const a = G[k + 3] / 255 * op;
        if (a <= 0) continue;
        const shade = Math.pow(clamp(L[i] / Lref, 0.15, 1.3), shadeAmt);  // the photo's shadows and texture come through
        const j = i * 4;
        B[j] = B[j] * (1 - a) + Math.min(255, G[k] * shade) * a;
        B[j + 1] = B[j + 1] * (1 - a) + Math.min(255, G[k + 1] * shade) * a;
        B[j + 2] = B[j + 2] * (1 - a) + Math.min(255, G[k + 2] * shade) * a;
      }
    }
    x.putImageData(bd, 0, 0);
    return out;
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
    const c = mk(tw + pad * 2, lines.length * size * 1.1 + pad * 1.4), x = c.getContext("2d");
    if (o.band && o.band !== "none") { x.fillStyle = o.band; x.fillRect(0, 0, c.width, c.height); }
    x.font = font; x.fillStyle = o.ink || "#ffffff"; x.textBaseline = "middle"; x.textAlign = "center";
    lines.forEach((l, i) => x.fillText(l, c.width / 2, pad * 0.7 + size * 1.1 * (i + 0.5)));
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

  window.ComposeLogic = { BLENDS, FADES, PALETTES: Object.keys(PALETTES), doubleExposure, surface, wordsPicture, fireTrail, squareToQuad, invert3, mk };
})();
