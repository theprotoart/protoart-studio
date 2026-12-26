// 📐 Perspective: straighten leaning buildings and walls seen at an angle, like a photo editor's perspective tool.
// A window over the picture with guides to drag onto straight edges: ⇕ two lines that should be upright, ⇔ two that
// should be level, ✥ both, or ▭ the four corners of something that should be a rectangle. ⚡ Auto finds them
// (backend perspective_auto). Intensity goes from none to the full correction. The result shows live (a CSS
// perspective transform of the picture, nothing redrawn), cut to the biggest straight-edged rectangle inside it; Save
// makes it from the picture's own pixels (backend perspective_save, perspective.py) as a new Library picture.
(function () {
  const MODES = [
    { id: "v", icon: "⇕", label: "Verticals", tip: "Two lines that should be upright (the sides of a building, a door, a lamp post): leaning walls stand straight" },
    { id: "h", icon: "⇔", label: "Horizontals", tip: "Two lines that should be level (a roof line, a window sill, the horizon): a wall seen from the side faces you" },
    { id: "rect", icon: "▭", label: "Rectangle", tip: "The four corners of something that's really a rectangle (a window, a painting, a sign, a screen): it's made square-on" },
    { id: "vh", icon: "✥", label: "Both", tip: "Two upright and two level lines at once: the front of a building seen from below and from the side" },
  ];
  const AUTO = [{ id: "v", label: "Verticals" }, { id: "h", label: "Horizontals" }, { id: "vh", label: "Verticals & horizontals" }];

  const Logic = {
    MODES, AUTO,
    // where the guides start before you move them (or when ⚡ Auto finds none): a sensible place in a W × H picture
    defaults(W, H) {
      return {
        v: [[[W * 0.3, H * 0.15], [W * 0.3, H * 0.85]], [[W * 0.7, H * 0.15], [W * 0.7, H * 0.85]]],
        h: [[[W * 0.15, H * 0.3], [W * 0.85, H * 0.3]], [[W * 0.15, H * 0.7], [W * 0.85, H * 0.7]]],
        rect: [[W * 0.25, H * 0.25], [W * 0.75, H * 0.25], [W * 0.75, H * 0.75], [W * 0.25, H * 0.75]],
      };
    },
    meet(a, b) {  // where two lines (each two points) cross
      const [[x1, y1], [x2, y2]] = a, [[x3, y3], [x4, y4]] = b;
      const d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
      if (Math.abs(d) < 1e-9) return null;
      const t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / d;
      return [x1 + t * (x2 - x1), y1 + t * (y2 - y1)];
    },
    // the four points the correction moves, and where they go (Intensity 0…1 of the way)
    target(mode, g, amount = 1) {
      const mx = (l) => (l[0][0] + l[1][0]) / 2, my = (l) => (l[0][1] + l[1][1]) / 2;
      let src, dst;
      if (mode === "v") {
        const [a, b] = g.v;
        src = [a[0], a[1], b[0], b[1]];
        dst = [[mx(a), a[0][1]], [mx(a), a[1][1]], [mx(b), b[0][1]], [mx(b), b[1][1]]];
      } else if (mode === "h") {
        const [a, b] = g.h;
        src = [a[0], a[1], b[0], b[1]];
        dst = [[a[0][0], my(a)], [a[1][0], my(a)], [b[0][0], my(b)], [b[1][0], my(b)]];
      } else if (mode === "rect") {
        const [tl, tr, br, bl] = g.rect, len = (p, q) => Math.hypot(q[0] - p[0], q[1] - p[1]);
        const w = (len(tl, tr) + len(bl, br)) / 2, h = (len(tl, bl) + len(tr, br)) / 2;
        const cx = (tl[0] + tr[0] + br[0] + bl[0]) / 4, cy = (tl[1] + tr[1] + br[1] + bl[1]) / 4;
        src = [tl, tr, br, bl];
        dst = [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]];
      } else {  // vh: the corners where the upright and level lines cross, made a rectangle
        const vs = [...g.v].sort((p, q) => mx(p) - mx(q)), hs = [...g.h].sort((p, q) => my(p) - my(q));
        const pts = [Logic.meet(vs[0], hs[0]), Logic.meet(vs[1], hs[0]), Logic.meet(vs[1], hs[1]), Logic.meet(vs[0], hs[1])];
        if (pts.some((p) => !p)) return null;
        src = pts;
        dst = [[mx(vs[0]), my(hs[0])], [mx(vs[1]), my(hs[0])], [mx(vs[1]), my(hs[1])], [mx(vs[0]), my(hs[1])]];
      }
      const k = Math.max(0, Math.min(1, amount));
      return { src, dst: dst.map((p, i) => [src[i][0] + (p[0] - src[i][0]) * k, src[i][1] + (p[1] - src[i][1]) * k]) };
    },
    homography(src, dst) {  // the 3 × 3 perspective transform taking four points to four points (row by row, last 1)
      const A = [], B = [];
      for (let i = 0; i < 4; i++) {
        const [x, y] = src[i], [u, v] = dst[i];
        A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.push(u);
        A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); B.push(v);
      }
      for (let c = 0; c < 8; c++) {  // Gaussian elimination with partial pivoting
        let p = c;
        for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
        if (Math.abs(A[p][c]) < 1e-12) return null;
        [A[c], A[p]] = [A[p], A[c]]; [B[c], B[p]] = [B[p], B[c]];
        for (let r = 0; r < 8; r++) {
          if (r === c) continue;
          const f = A[r][c] / A[c][c];
          if (!f) continue;
          for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k];
          B[r] -= f * B[c];
        }
      }
      return [...B.map((b, i) => b / A[i][i]), 1];
    },
    apply(Hm, [x, y]) {
      const w = Hm[6] * x + Hm[7] * y + Hm[8];
      return [(Hm[0] * x + Hm[1] * y + Hm[2]) / w, (Hm[3] * x + Hm[4] * y + Hm[5]) / w];
    },
    // the biggest straight-edged rectangle inside the warped picture (a convex four-sided shape): a grid of inside
    // cells, then the largest rectangle of them (as perspective.py's biggest_rect)
    biggestRect(quad, cells = 120) {
      const xs = quad.map((p) => p[0]), ys = quad.map((p) => p[1]);
      const x0 = Math.min(...xs), y0 = Math.min(...ys), cw = (Math.max(...xs) - x0) / cells, ch = (Math.max(...ys) - y0) / cells;
      const side = [];
      for (let i = 0; i < 4; i++) {
        const a = quad[i], b = quad[(i + 1) % 4], c = quad[(i + 2) % 4];
        side.push([a, b, Math.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) || 1]);
      }
      const inside = (x, y) => side.every(([a, b, s]) => ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) * s >= 0);
      const heights = new Array(cells).fill(0);
      let best = { area: 0 };
      for (let r = 0; r < cells; r++) {
        const y = y0 + (r + 0.5) * ch;
        for (let c = 0; c < cells; c++) heights[c] = inside(x0 + (c + 0.5) * cw, y) ? heights[c] + 1 : 0;
        const stack = [];
        for (let c = 0; c <= cells; c++) {
          const hh = c < cells ? heights[c] : 0;
          let start = c;
          while (stack.length && stack[stack.length - 1][1] >= hh) {
            const [st, sh] = stack.pop();
            start = st;
            if (sh * (c - st) > best.area) best = { area: sh * (c - st), r0: r - sh + 1, c0: st, rows: sh, cols: c - st };
          }
          stack.push([start, hh]);
        }
      }
      if (!best.area) return { x: x0, y: y0, w: cw * cells, h: ch * cells };
      return { x: x0 + best.c0 * cw + cw / 2, y: y0 + best.r0 * ch + ch / 2, w: Math.max(1, best.cols - 1) * cw, h: Math.max(1, best.rows - 1) * ch };
    },
    // everything the preview and Save need: the transform, the warped picture's corners, and the part kept
    solve(mode, g, amount, W, H, crop = true) {
      const t = Logic.target(mode, g, amount);
      if (!t) return null;
      const Hm = Logic.homography(t.src, t.dst);
      if (!Hm) return null;
      // (the horizon of the correction crossing the picture: part of it would go to infinity and fold back, so the
      // saved copy came out blank; every corner must stay on the same side, well clear of it)
      const ws = [[0, 0], [W, 0], [W, H], [0, H]].map(([x, y]) => Hm[6] * x + Hm[7] * y + Hm[8]);
      if (Math.min(...ws) <= 0 || Math.min(...ws) / Math.max(...ws) < 0.2) return null;
      const quad = [[0, 0], [W, 0], [W, H], [0, H]].map((p) => Logic.apply(Hm, p));
      if (quad.some((p) => !isFinite(p[0]) || !isFinite(p[1]))) return null;
      // (a correction that folds the picture over itself, or blows it up hugely, isn't one to show)
      const area = Math.abs(quad.reduce((s, p, i) => s + p[0] * quad[(i + 1) % 4][1] - quad[(i + 1) % 4][0] * p[1], 0) / 2);
      if (area < W * H * 0.05 || area > W * H * 40) return null;
      const xs = quad.map((p) => p[0]), ys = quad.map((p) => p[1]);
      const bounds = { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) };
      const box = crop ? Logic.biggestRect(quad) : bounds;
      if (box.w * box.h < W * H * 0.12) return null;  // (a sliver of the picture left: too strong a correction)
      return { ...t, H: Hm, quad, bounds, box };
    },
    // the strongest correction up to `amount` that still works (guides on lines that meet near the picture can't be
    // made fully straight): -> { s, used } with `used` the Intensity actually applied (0…1), or null
    solveUpTo(mode, g, amount, W, H, crop = true) {
      const full = Logic.solve(mode, g, amount, W, H, crop);
      if (full) return { s: full, used: amount };
      let lo = 0, hi = amount, best = null;
      for (let i = 0; i < 14; i++) {
        const mid = (lo + hi) / 2, s = Logic.solve(mode, g, mid, W, H, crop);
        if (s) { best = { s, used: mid }; lo = mid; } else hi = mid;
      }
      return best && best.used > 0.02 ? best : null;
    },
    // CSS matrix3d for a homography (the picture element at its own pixel size, transform-origin 0 0)
    css(Hm) {
      const [a, b, c, d, e, f, g, h, i] = Hm;
      return `matrix3d(${[a, d, 0, g, b, e, 0, h, 0, 0, 1, 0, c, f, 0, i].map((v) => +v.toFixed(10)).join(",")})`;
    },
  };

  const Mixin = {
    data() {
      // ppersp: { r, path, W, H, mode, g, amount, auto, crop, view, busy, finding, drag, forI2i, forTool, note }
      return { ppersp: null, perspModes: MODES, perspAutoKinds: AUTO };
    },
    methods: {
      perspOpen(r, where = "") {
        const path = r && (r.path || r);
        if (!path) return;
        let auto = "vh";
        try { auto = JSON.parse(localStorage.getItem("protoart.perspAuto")) || "vh"; } catch (e) { auto = "vh"; }
        this.ppersp = { r: typeof r === "object" ? r : null, path, W: 0, H: 0, mode: "v", g: null, amount: 100, auto, crop: true,
                        view: "edit", busy: false, finding: false, drag: null, zoom: 1, forI2i: where === "i2i", forTool: where === "tools", note: "" };
      },
      perspLoaded(e) {
        const p = this.ppersp, im = e.target;
        if (!p) return;
        p.W = im.naturalWidth; p.H = im.naturalHeight;
        p.g = Logic.defaults(p.W, p.H);
      },
      perspFit(w, h) {  // the scale that fits a w × h picture in the window
        const maxW = Math.min(1100, (typeof window !== "undefined" ? window.innerWidth : 1400) * 0.78);
        const maxH = (typeof window !== "undefined" ? window.innerHeight : 900) * 0.6;
        return Math.min(maxW / w, maxH / h);
      },
      perspScale() {  // picture pixels → screen pixels, for the picture to fit the window
        const p = this.ppersp;
        return p && p.W ? this.perspFit(p.W, p.H) * (p.zoom || 1) : 1;
      },
      // 🔍 zoom out to put a corner or guide past the photo's edges (a window or wall that runs out of the picture)
      perspZoomBy(dir) {
        const p = this.ppersp;
        if (!p) return;
        const Z = [0.4, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2], z = p.zoom || 1;
        const i = Z.findIndex((v) => v >= z - 1e-6);
        p.zoom = dir < 0 ? Z[Math.max(0, (i < 0 ? Z.length : i) - 1)] : Z[Math.min(Z.length - 1, Z[i] > z + 1e-6 ? i : i + 1)];
      },
      perspZoomWheel(e) {
        if (!(e.ctrlKey || e.metaKey) || !this.ppersp) return;
        e.preventDefault();
        this.perspZoomBy(e.deltaY > 0 ? -1 : 1);
      },
      perspSolved() {
        const p = this.ppersp;
        if (!p || !p.g || !p.W) return null;
        const r = Logic.solveUpTo(p.mode, p.g, p.amount / 100, p.W, p.H, p.crop);
        return r ? { ...r.s, used: Math.round(r.used * 100) } : null;
      },
      perspLimitText() {  // said when the guides can't be made fully straight without folding the picture
        const p = this.ppersp, s = this.perspSolved();
        if (!p || !p.g || !p.W) return "";
        if (!s) return "These guides can't be straightened: they're on lines that meet inside or close to the picture (a street running away from you). Put them on edges of one wall or building instead.";
        return s.used < p.amount ? `Intensity held at ${s.used} (of ${p.amount}): beyond that the picture would fold over itself. For a street running away from you, put the guides on the edges of one wall, not the whole street.` : "";
      },
      perspHandles() {  // every handle on the picture: { key, x, y } in screen pixels, and the lines between them
        const p = this.ppersp;
        if (!p || !p.g) return { dots: [], lines: [] };
        const k = this.perspScale(), dots = [], lines = [];
        const add = (kind, i, j, pt) => dots.push({ key: kind + i + (j ?? ""), kind, i, j, x: pt[0] * k, y: pt[1] * k });
        const longLine = (a, b) => {  // drawn right across the picture, like a ruler laid on the edge
          const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1, far = (p.W + p.H) * 2;
          return [(a[0] - dx / L * far) * k, (a[1] - dy / L * far) * k, (b[0] + dx / L * far) * k, (b[1] + dy / L * far) * k];
        };
        if (p.mode === "v" || p.mode === "vh") p.g.v.forEach((l, i) => { lines.push(longLine(l[0], l[1])); add("v", i, 0, l[0]); add("v", i, 1, l[1]); });
        if (p.mode === "h" || p.mode === "vh") p.g.h.forEach((l, i) => { lines.push(longLine(l[0], l[1])); add("h", i, 0, l[0]); add("h", i, 1, l[1]); });
        if (p.mode === "rect") {
          p.g.rect.forEach((pt, i) => { const q = p.g.rect[(i + 1) % 4]; lines.push([pt[0] * k, pt[1] * k, q[0] * k, q[1] * k]); add("rect", i, null, pt); });
        }
        return { dots, lines };
      },
      perspDown(e, d) {
        const p = this.ppersp;
        if (!p) return;
        p.drag = { ...d, sx: e.clientX, sy: e.clientY, k: this.perspScale(),
                   p0: d.kind === "rect" ? [...p.g.rect[d.i]] : [...p.g[d.kind][d.i][d.j]] };
        e.target.setPointerCapture?.(e.pointerId);
      },
      perspMove(e) {
        const p = this.ppersp, d = p && p.drag;
        if (!d) return;
        // (guides may go well past the photo's edges: a corner of a window or wall that's outside the picture)
        const x = Math.max(-p.W, Math.min(p.W * 2, d.p0[0] + (e.clientX - d.sx) / d.k));
        const y = Math.max(-p.H, Math.min(p.H * 2, d.p0[1] + (e.clientY - d.sy) / d.k));
        if (d.kind === "rect") p.g.rect.splice(d.i, 1, [x, y]);
        else p.g[d.kind][d.i].splice(d.j, 1, [x, y]);
      },
      perspUp() { if (this.ppersp) this.ppersp.drag = null; },
      perspSetAuto(kind) {
        if (!this.ppersp) return;
        this.ppersp.auto = kind;
        try { localStorage.setItem("protoart.perspAuto", JSON.stringify(kind)); } catch (e) { /* (only remembered) */ }
      },
      async perspAutoFind() {  // ⚡ Auto: the picture's own straight edges become the guides, and the result shows
        const p = this.ppersp;
        if (!p || p.finding) return;
        p.finding = true; p.note = "";
        try {
          const r = await call("perspective_auto", { image_id: p.r && p.r.id != null ? p.r.id : null, path: p.path });
          const want = p.auto, got = [];
          if (r && r.v && want.includes("v")) { p.g.v = r.v; got.push("v"); }
          if (r && r.h && want !== "v") { p.g.h = r.h; got.push("h"); }
          if (!got.length) { p.note = "No long straight edges found: drag the guides onto edges yourself."; return; }
          p.mode = got.length === 2 ? "vh" : got[0];
          p.view = "after";
          p.note = got.length === 2 ? "Found upright and level edges." : got[0] === "v" ? "Found upright edges." : "Found level edges.";
          if (want === "vh" && got.length < 2) p.note += " (no " + (got[0] === "v" ? "level" : "upright") + " ones: the guides for those are yours to place)";
        } catch (e) {
          p.note = "⚡ Auto: " + (e.message || e);
        } finally {
          p.finding = false;
        }
      },
      perspAfterStyle() {  // the live result: the picture with the correction, showing just the part that's kept
        const p = this.ppersp, s = this.perspSolved();
        if (!p || !s) return null;
        const fit = this.perspFit(s.box.w, s.box.h);
        return {
          frame: { width: s.box.w * fit + "px", height: s.box.h * fit + "px" },
          img: { width: p.W + "px", height: p.H + "px",
                 transform: `scale(${fit}) translate(${-s.box.x}px, ${-s.box.y}px) ${Logic.css(s.H)}` },
        };
      },
      perspSizeText() {
        const s = this.perspSolved();
        return s ? `${Math.round(s.box.w)} × ${Math.round(s.box.h)} px` : "";
      },
      async perspSave() {
        const p = this.ppersp, s = this.perspSolved();
        if (!p || p.busy) return;
        if (!s) return (this.error = "📐 Perspective: those guides can't be straightened (lines crossing or too close): move them onto straight edges.");
        p.busy = true;
        try {
          const rec = await call("perspective_save", {
            image_id: p.r && p.r.id != null ? p.r.id : null, path: p.path, src: s.src, dst: s.dst, crop: p.crop,
            box: p.crop ? { x: s.box.x, y: s.box.y, w: s.box.w, h: s.box.h } : null, mode: p.mode, intensity: s.used,
          });
          if (!rec || !rec.path) throw new Error("it wasn't saved");
          if (Array.isArray(this.session)) this.session.unshift(rec);
          if (p.forI2i) this.form.init_image = rec.path;
          if (p.forTool && this.tool) {
            this.tool.source = { path: rec.path, image_id: rec.id, width: rec.width, height: rec.height, label: `Library image #${rec.id} (straightened)` };
            this.tool.latest = null;
          }
          this.status = `📐 Straightened (${rec.width}×${rec.height}): saved as a new picture in the Library` +
            (p.forI2i ? " (and it's Image to image's picture now)" : p.forTool ? " (and it's the picture in Tools now)" : "");
          this.ppersp = null;
        } catch (e) {
          this.error = "📐 Perspective: " + (e.message || e);
          p.busy = false;
        }
      },
    },
  };
  if (typeof window !== "undefined") { window.PerspectiveMixin = Mixin; window.PerspectiveLogic = Logic; }
  if (typeof globalThis !== "undefined") { globalThis.PerspectiveMixin = Mixin; globalThis.PerspectiveLogic = Logic; }
})();
