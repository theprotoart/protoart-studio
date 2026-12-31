// 🧪 Compose: the window for 🎞 Double exposure, 🧷 Place on a surface and 🔥 Fire trail (compose_engine.js draws).
// One window, three modes, for someone who's never used a photo editor: pick the picture(s), drag the handles on the
// picture itself, move a few plain sliders, 💾 Save. The preview is drawn small and live; 💾 draws full size.
(function () {
  const S = { base: null, top: null, mask: null, timer: null, token: 0, baseId: 0, model: null, modelKey: "", preModel: null };  // (pictures kept out of Vue's reach)
  const PREVIEW = 900, FULL = 3000, FIRE_SIDE = 1600;
  const MODES = [
    { id: "double", icon: "🎞", label: "Double exposure", tip: "A second picture blended over the first (Screen, Multiply, Overlay…): move it, size it, fade it, brush it in or out. Like a boat sailing over a flooded city", two: true },
    { id: "surface", icon: "🧷", label: "Place on a surface", tip: "Words or a picture wrapped onto your photo in perspective: round the corners of a building, down a flight of stairs (it finds every step), or on a flat wall or road, with the photo's shadows and texture", two: true },
    { id: "fire", icon: "🔥", label: "Fire trail", tip: "Words or a picture smeared into flames along a curve: drag the three points to bend the flames", two: false },
  ];
  const DEF = {
    double: { blend: "screen", opacity: 0.9, x: 0.5, y: 0.5, scale: 1, turn: 0, flip: false, fade: "none", fadeAmt: 0.5, topMono: false, baseMono: false, brush: 0.08, brushHide: true },
    surface: { corners: [[0.2, 0.35], [0.8, 0.3], [0.88, 0.75], [0.12, 0.8]], at: [0.5, 0.45], size: 0.7, turn: 65, depth: 1.8, find: 0.5, swap: false,
               shade: 0.8, wear: 0.3, opacity: 0.95, text: "GO THIS WAY", band: "#c81e1e", ink: "#ffffff", arrow: true, useWords: true, showSteps: true,
               blend: "paint", round: { top: [[0.3, 0.1], [0.5, 0.07], [0.7, 0.1]], bottom: [[0.3, 0.85], [0.5, 0.88], [0.7, 0.85]] },
               showGrid: true, chain: { a: [[0.22, 0.78], [0.22, 0.62], [0.36, 0.52]], b: [[0.72, 0.84], [0.72, 0.68], [0.86, 0.57]] },
               shape: "stairs", folds: { top: [[0.18, 0.22], [0.5, 0.14], [0.82, 0.22]], bottom: [[0.18, 0.8], [0.5, 0.88], [0.82, 0.8]] } },
    fire: { text: "S", source: "words", p0: [0.38, 0.28], p1: [0.72, 0.48], p2: [0.7, 0.92], size: 0.42, length: 1, spread: 0.5, turb: 0.5, heat: 0.5, palette: "fire", core: true, onPhoto: false, seed: 1 },
  };

  const Mixin = {
    data() {
      return {
        cps: null,  // the window: {mode, o, baseName, topName, busy, msg, saved, drag, w, h}
        CPS_MODES: MODES,
        CPS_BLENDS: (window.ComposeLogic || {}).BLENDS || [],
        CPS_FADES: (window.ComposeLogic || {}).FADES || [],
        CPS_PALETTES: (window.ComposeLogic || {}).PALETTES || [],
        CPS_SURF_BLENDS: (window.ComposeLogic || {}).SURF_BLENDS || [],
        cpsBifLive: null,  // (a Blend if handle being dragged)
      };
    },
    methods: {
      cpsOpen(mode, path) {
        let last = {};
        try { last = JSON.parse(localStorage.getItem("protoart.compose")) || {}; } catch (e) { last = {}; }
        const m = MODES.some((x) => x.id === mode) ? mode : "double";
        S.base = S.top = S.mask = null; S.undo = [];
        if (!S.keyFn) { S.keyFn = (e) => this.cpsKey(e); window.addEventListener("keydown", S.keyFn, true); }
        this.cps = { mode: m, o: JSON.parse(JSON.stringify(Object.assign({}, DEF[m], last[m] || {}))), basePath: "", baseName: "", topPath: "", topName: "",
                     busy: false, msg: "", saved: null, drag: null, w: 0, h: 0, painting: false, steps: 0, modelTick: 0, zoom: 1, cursor: null, undoN: 0 };
        if (m === "surface") this.cps.o.corners = (last.surface && last.surface.corners) || DEF.surface.corners.map((c) => c.slice());
        if (path) this.cpsLoad("base", path); else this.$nextTick(() => this.cpsDraw());
      },
      cpsClose() { S.token++; S.base = S.top = S.mask = S.model = S.preModel = null; S.undo = []; if (S.keyFn) { window.removeEventListener("keydown", S.keyFn, true); S.keyFn = null; } this.cps = null; },
      cpsMode(m) {
        if (!this.cps || this.cps.mode === m) return;
        let last = {};
        try { last = JSON.parse(localStorage.getItem("protoart.compose")) || {}; } catch (e) { last = {}; }
        this.cps.mode = m;
        this.cps.o = JSON.parse(JSON.stringify(Object.assign({}, DEF[m], last[m] || {})));
        this.cps.saved = null;
        this.$nextTick(() => this.cpsDraw());
      },
      cpsModeInfo() { return MODES.find((x) => x.id === (this.cps && this.cps.mode)) || MODES[0]; },
      cpsReset() { if (this.cps) { this.cps.o = JSON.parse(JSON.stringify(DEF[this.cps.mode])); S.mask = null; this.cpsDraw(); } },
      cpsFromLibrary(which) {
        if (!this.openLibPicker) return;
        const title = which === "top" ? (this.cps.mode === "surface" ? "🧷 The picture to place" : "🎞 The second picture") : "🧪 The photo";
        this.openLibPicker(title, (r) => { if (this.cps && r && r.path) this.cpsLoad(which, r.path); });
      },
      async cpsLoad(which, path) {
        const c = this.cps;
        if (!c) return;
        c.msg = "Opening the picture…";
        try {
          const bm = await createImageBitmap(new Blob([await this.readImageBytes(path)]));
          this.cpsSet(which, bm, path, String(path).split("/").pop());
        } catch (e) {
          c.msg = "";
          this.error = "🧪 Couldn't open that picture (" + (e.message || e) + ")";
        }
      },
      async cpsPickFile(ev, which) {  // 📁 from your Mac (or dropped)
        const f = ev && (ev.target?.files?.[0] || ev.dataTransfer?.files?.[0]);
        if (ev && ev.target && ev.target.value) ev.target.value = "";
        if (!f || !this.cps) return;
        let path = "";
        try { path = (window.bee && window.bee.pathForFile ? window.bee.pathForFile(f) : f.path) || ""; } catch (e) { path = ""; }
        try { this.cpsSet(which, await createImageBitmap(f), path, f.name); }
        catch (e) { this.error = "🧪 That file isn't a picture this window can open (try a JPEG or PNG)"; }
      },
      cpsSet(which, bm, path, name) {
        const c = this.cps;
        if (which === "top") { S.top = bm; c.topPath = path; c.topName = name; if (c.mode === "fire") c.o.source = "picture"; if (c.mode === "surface") c.o.useWords = false; }
        else { S.base = bm; S.baseId++; S.mask = null; c.basePath = path; c.baseName = name; if (c.mode === "fire") c.o.onPhoto = true; }
        c.msg = ""; c.saved = null;
        this.$nextTick(() => this.cpsDraw());
      },
      cpsDrop(ev) {  // a dropped picture: the photo first, then the second picture
        const which = this.cps && S.base && this.cpsModeInfo().two ? "top" : (this.cps && this.cps.mode === "fire" && !S.base ? "top" : "base");
        this.cpsPickFile(ev, which);
      },
      cpsHas(which) { return which === "top" ? !!(this.cps && this.cps.topName) : !!(this.cps && this.cps.baseName); },
      cpsSize(maxSide) {  // the picture's size for drawing: the photo's shape (🔥 words alone: a tall poster)
        if (S.base) { const k = Math.min(1, maxSide / Math.max(S.base.width, S.base.height)); return [Math.round(S.base.width * k), Math.round(S.base.height * k)]; }
        const W = Math.min(maxSide, FIRE_SIDE); return [Math.round(W * 0.8), W];
      },
      cpsGraphic(W) {  // 🧷 what is placed: your picture, or your words on a band
        const L = window.ComposeLogic, o = this.cps.o;
        if (!o.useWords && S.top) return S.top;
        return L.wordsPicture({ text: o.text, band: o.band, ink: o.ink, arrow: !!o.arrow }, W);
      },
      cpsRender(W, H, draft) {
        const L = window.ComposeLogic, c = this.cps, o = c.o;
        if (c.mode === "double") return L.doubleExposure(S.base || blank(W, H), S.top, W, H, o, S.mask);
        if (c.mode === "surface") {  // 🧷 the steps found are kept for the preview's handles (and found again at full size)
          const base = S.base || blank(W, H), key = JSON.stringify([S.baseId, W, H, o.shape, o.shape === "folds" ? o.folds : o.shape === "draw" ? o.chain : o.shape === "round" ? o.round : o.corners, o.find, o.swap, o.depth]);
          if (!S.model || S.modelKey !== key) { S.model = L.surfaceModelFor(base, W, H, o); S.modelKey = key; }
          if (draft) { S.preModel = S.model; c.steps = S.model.kind === "stairs" ? S.model.edges.length : 0; c.modelTick = (c.modelTick || 0) + 1; }
          const res = L.surface(base, this.cpsGraphic(Math.max(W, H)), W, H, Object.assign({}, o, { showSteps: draft && o.showSteps, showGrid: draft && o.showGrid }), S.model);
          if (S.mask) {  // 🖌 kept in front: where it's brushed black, the photo shows over the picture (railings, stairs, pipes)
            const x = res.getContext("2d"), r = x.getImageData(0, 0, W, H), mk2 = L.mk(W, H), mx = mk2.getContext("2d");
            mx.drawImage(S.mask, 0, 0, W, H);
            const M = mx.getImageData(0, 0, W, H).data, bc = L.mk(W, H), bx = bc.getContext("2d");
            bx.drawImage(base, 0, 0, W, H);
            const Bd = bx.getImageData(0, 0, W, H).data, R = r.data;
            for (let i = 0; i < R.length; i += 4) { const k = M[i] / 255; if (k < 1) for (let q = 0; q < 3; q++) R[i + q] = R[i + q] * k + Bd[i + q] * (1 - k); }
            x.putImageData(r, 0, 0);
          }
          return res;
        }
        return L.fireTrail(S.base, S.top, W, H, Object.assign({}, o, { source: o.source === "picture" && S.top ? "picture" : "words", onPhoto: o.onPhoto && !!S.base, draft }));
      },
      cpsDraw() {  // the preview, live (a newer change cancels an older one that hasn't started)
        const c = this.cps;
        if (!c) return;
        clearTimeout(S.timer);
        const token = ++S.token;
        S.timer = setTimeout(() => {
          if (!this.cps || token !== S.token) return;
          const cv = this.$refs.cpsCanvas;
          if (!cv) return;
          const [W, H] = this.cpsSize(c.mode === "fire" ? 640 : PREVIEW);
          try {
            const out = this.cpsRender(W, H, true);
            cv.width = W; cv.height = H;
            cv.getContext("2d").drawImage(out, 0, 0);
            c.w = W; c.h = H;
          } catch (e) { this.error = "🧪 " + (e.message || e); }
        }, c.mode === "fire" ? 40 : 10);
      },
      // 🎚 Blend if: two bars (this picture, the photo under it) with 4 handles each [lo0, lo1, hi1, hi0], 0..255
      cpsBif(which) {
        const live = this.cpsBifLive;
        if (live && live.which === which) return live.a.slice();
        const b = (this.cps && this.cps.o.bif) || {};
        return (b[which] || [0, 0, 255, 255]).slice();
      },
      cpsBifOn() { const L = window.ComposeLogic; return !!(L && L.bifOn && L.bifOn(this.cps && this.cps.o.bif)); },
      cpsBifSet(which, arr) {
        if (!this.cps) return;
        const b = Object.assign({ top: [0, 0, 255, 255], under: [0, 0, 255, 255] }, this.cps.o.bif || {});
        b[which] = arr.map((v) => Math.max(0, Math.min(255, Math.round(v))));
        this.cpsSetO("bif", b);
      },
      cpsBifReset() { this.cpsSetO("bif", null); },
      cpsBifDown(e, which, idx) {  // drag a handle; a pair that sits together moves together unless ⌥ Option is held (it splits)
        const bar = e.currentTarget.parentElement, rect = bar.getBoundingClientRect();
        const start = this.cpsBif(which), split = e.altKey || this.cpsBifSplit(which);
        const mate = idx === 0 ? 1 : idx === 1 ? 0 : idx === 2 ? 3 : 2;
        const together = !split && start[idx] === start[mate];
        e.currentTarget.setPointerCapture?.(e.pointerId);
        let pending = null, last = 0, timer = 0;
        const push = () => { timer = 0; last = performance.now(); if (pending) { const p = pending; pending = null; this.cpsBifSet(which, p); } };
        const move = (ev) => {
          const v = Math.max(0, Math.min(255, ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 255)), a = pending ? pending.slice() : this.cpsBif(which);
          const lo = idx < 2, clampV = (x) => lo ? Math.min(x, Math.min(a[2], a[3])) : Math.max(x, Math.max(a[0], a[1]));
          a[idx] = clampV(v);
          if (together) a[mate] = a[idx];
          else if (idx === 0 && a[0] > a[1]) a[1] = a[0];
          else if (idx === 1 && a[1] < a[0]) a[0] = a[1];
          else if (idx === 2 && a[2] > a[3]) a[3] = a[2];
          else if (idx === 3 && a[3] < a[2]) a[2] = a[3];
          pending = a.map((x) => Math.round(x));
          this.cpsBifLive = { which, a: pending };  // (the handles follow the pointer at once; the picture catches up)
          const wait = 80 - (performance.now() - last);
          if (wait <= 0) push(); else if (!timer) timer = setTimeout(push, wait);
        };
        const up = () => {
          window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
          clearTimeout(timer); push(); this.cpsBifLive = null;
        };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      // ⇹ split handles: each handle in two halves dragged separately (outer = fully hidden, inner = fully shown);
      // the picture fades in between them. Shown as split when the halves differ, or when ⇹ Split is on for that bar
      cpsBifSplit(which) {
        const a = this.cpsBif(which), on = ((this.cps && this.cps.o.bifSplit) || {})[which];
        return !!on || a[0] !== a[1] || a[2] !== a[3];
      },
      cpsBifSplitToggle(which) {
        if (!this.cps) return;
        const a = this.cpsBif(which), sp = Object.assign({}, this.cps.o.bifSplit || {});
        if (this.cpsBifSplit(which)) {  // join: each pair at its middle
          sp[which] = false;
          const lo = Math.round((a[0] + a[1]) / 2), hi = Math.round((a[2] + a[3]) / 2);
          this.cps.o.bifSplit = sp;
          this.cpsBifSet(which, [lo, lo, hi, hi]);
        } else {  // split: the halves moved apart a little so both can be seen and grabbed
          sp[which] = true;
          this.cps.o.bifSplit = sp;
          a[1] = Math.min(a[2], a[0] + 30); a[2] = Math.max(a[1], a[3] - 30);
          this.cpsBifSet(which, a);
        }
      },
      cpsBifJoin(which, pair) {  // double-click a handle: its two halves back together
        const a = this.cpsBif(which), i = pair ? 2 : 0, m = Math.round((a[i] + a[i + 1]) / 2);
        a[i] = a[i + 1] = m;
        this.cpsBifSet(which, a);
      },
      cpsBifLabel(which) {
        const [a, b, c, d] = this.cpsBif(which);
        return (a === b ? a : a + "/" + b) + " · " + (c === d ? c : c + "/" + d);
      },
      cpsSetO(k, v) { if (this.cps) { this.cps.o[k] = v; this.cps.saved = null; this.cpsDraw(); } },
      // ✋ the handles on the picture: 🎞 the second picture (drag it), 🧷 the 4 corners, 🔥 the 3 points
      cpsHandles() {
        const c = this.cps;
        if (!c) return [];
        if (c.mode === "surface") {
          const hs = c.o.shape === "round"
            ? [].concat(c.o.round.top.map((p, i) => ({ id: "ut" + i, x: p[0], y: p[1], label: i === 1 ? "⌒" : "▾" })), c.o.round.bottom.map((p, i) => ({ id: "ub" + i, x: p[0], y: p[1], label: i === 1 ? "⌒" : "▴" })))
            : c.o.shape === "draw"
            ? [].concat(c.o.chain.a.map((p, i) => ({ id: "l" + i, x: p[0], y: p[1], label: i + 1 })), c.o.chain.b.map((p, i) => ({ id: "r" + i, x: p[0], y: p[1], label: i + 1 })))
            : c.o.shape === "folds"
            ? [].concat(c.o.folds.top.map((p, i) => ({ id: "t" + i, x: p[0], y: p[1], label: "▾" })), c.o.folds.bottom.map((p, i) => ({ id: "b" + i, x: p[0], y: p[1], label: "▴" })))
            : c.o.corners.map((p, i) => ({ id: "c" + i, x: p[0], y: p[1], label: ["↖", "↗", "↘", "↙"][i] }));
          const m = S.preModel;
          if (m && c.w && c.modelTick >= 0) {  // ✥ the placed picture's centre, on the steps
            const at = c.o.at || [0.5, 0.5], [x, y] = window.ComposeLogic.flatToImage(m, at[0] * m.width, at[1] * m.length);
            hs.push({ id: "mv", x: x / c.w, y: y / c.h, label: "✥" });
          }
          return hs;
        }
        if (c.mode === "fire") return [["p0", "the shape"], ["p1", "bend"], ["p2", "the end"]].map(([k, t]) => ({ id: k, x: c.o[k][0], y: c.o[k][1], label: t }));
        if (c.mode === "double" && S.top) return [{ id: "mv", x: c.o.x, y: c.o.y, label: "✥" }];
        return [];
      },
      cpsCurve() {  // 🔥 the bending path drawn over the preview (in % of the picture)
        const o = this.cps && this.cps.o;
        if (!o || this.cps.mode !== "fire") return "";
        const c = [2 * o.p1[0] - (o.p0[0] + o.p2[0]) / 2, 2 * o.p1[1] - (o.p0[1] + o.p2[1]) / 2];
        return `M${o.p0[0] * 100},${o.p0[1] * 100} Q${c[0] * 100},${c[1] * 100} ${o.p2[0] * 100},${o.p2[1] * 100}`;
      },
      cpsQuad() {  // 🧷 the outline: the 4 corners, or 🏢 the walls (top points, then the bottom ones back)
        const o = this.cps && this.cps.o;
        if (!o || this.cps.mode !== "surface") return "";
        if (o.shape === "round") {  // 🛢 the two rims (curved) and the sides
          const rim = (R) => { const out = []; for (let k = 0; k <= 24; k++) { const u = k / 24, q = Math.sqrt(Math.max(0, 1 - (2 * u - 1) ** 2));
            out.push([R[0][0] + (R[2][0] - R[0][0]) * u + (R[1][0] - (R[0][0] + R[2][0]) / 2) * q, R[0][1] + (R[2][1] - R[0][1]) * u + (R[1][1] - (R[0][1] + R[2][1]) / 2) * q]); } return out; };
          return rim(o.round.top).concat(rim(o.round.bottom).reverse()).map((p) => `${p[0] * 100},${p[1] * 100}`).join(" ");
        }
        const pts = o.shape === "folds" ? o.folds.top.concat(o.folds.bottom.slice().reverse()) : o.shape === "draw" ? o.chain.a.concat(o.chain.b.slice().reverse()) : o.corners;
        return pts.map((p) => `${p[0] * 100},${p[1] * 100}`).join(" ");
      },
      cpsFoldLines() {  // 🏢 each fold (a building's corner) as a line, in % of the picture
        const o = this.cps && this.cps.o;
        if (!o || this.cps.mode !== "surface" || (o.shape !== "folds" && o.shape !== "draw")) return [];
        const A = o.shape === "draw" ? o.chain.a : o.folds.top, B = o.shape === "draw" ? o.chain.b : o.folds.bottom;
        return A.slice(1, -1).map((t, i) => ({ x1: t[0] * 100, y1: t[1] * 100, x2: B[i + 1][0] * 100, y2: B[i + 1][1] * 100 }));
      },
      cpsShape(sh) {  // 🪜 stairs · 🏢 corners and walls · ▭ flat
        const o = this.cps && this.cps.o;
        if (!o) return;
        o.shape = sh;
        o.at = [0.5, sh === "stairs" ? 0.45 : 0.5];
        if (sh === "stairs") { o.turn = o.useWords ? 65 : 0; o.size = 0.7; } else { o.turn = 0; o.size = o.useWords ? 0.8 : 0.6; }
        if (sh === "folds" && !(o.folds && o.folds.top && o.folds.top.length >= 2)) o.folds = JSON.parse(JSON.stringify(DEF.surface.folds));
        if (sh === "round" && !(o.round && o.round.top)) o.round = JSON.parse(JSON.stringify(DEF.surface.round));
        if (sh === "draw" && !(o.chain && o.chain.a && o.chain.a.length >= 2)) o.chain = JSON.parse(JSON.stringify(DEF.surface.chain));
        this.cps.saved = null; this.cpsDraw();
      },
      cpsFold(add) {  // ➕ a fold in the middle of the widest wall · ➖ take the last fold away
        const o = this.cps && this.cps.o;
        if (!o || o.shape !== "folds") return;
        const T = o.folds.top, B = o.folds.bottom;
        if (add) {
          let w = -1, at = 0;
          for (let i = 0; i + 1 < T.length; i++) { const d = Math.hypot(T[i + 1][0] - T[i][0], T[i + 1][1] - T[i][1]); if (d > w) { w = d; at = i; } }
          const mid = (A) => [(A[at][0] + A[at + 1][0]) / 2, (A[at][1] + A[at + 1][1]) / 2];
          T.splice(at + 1, 0, mid(T)); B.splice(at + 1, 0, mid(B));
        } else if (T.length > 2) { T.splice(T.length - 2, 1); B.splice(B.length - 2, 1); }
        this.cps.saved = null; this.cpsDraw();
      },
      cpsStep(add) {  // ✏️ ➕ the next step edge up (guessed from the ones below: steps take turns, front then top) · ➖ the top one away
        const o = this.cps && this.cps.o;
        if (!o || o.shape !== "draw") return;
        for (const k of ["a", "b"]) {
          const A = o.chain[k], n = A.length;
          if (!add) { if (n > 2) A.pop(); continue; }
          const sub = (p, q) => [p[0] - q[0], p[1] - q[1]], len = (v) => Math.hypot(v[0], v[1]);
          let nxt;
          if (n >= 4) {  // like the line two below it, moved up by one whole step (a little smaller further away)
            const d = sub(A[n - 2], A[n - 4]), r = n >= 6 ? Math.min(1.1, Math.max(0.6, len(d) / Math.max(1e-6, len(sub(A[n - 4], A[n - 6]))))) : 0.92;
            nxt = [A[n - 2][0] + d[0] * r, A[n - 2][1] + d[1] * r];
          } else { const d = sub(A[n - 1], A[n - 2]); nxt = [A[n - 1][0] + d[0], A[n - 1][1] + d[1]]; }
          A.push([Math.min(1.3, Math.max(-0.3, nxt[0])), Math.min(1.3, Math.max(-0.3, nxt[1]))]);
        }
        this.cps.saved = null; this.cpsDraw();
      },
      cpsStepsToLines() {  // 🪜 → ✏️ the steps it found, as lines you can drag (to fix the ones it got wrong)
        const c = this.cps, m = S.preModel;
        if (!c || !m || m.kind !== "stairs" || !c.w) return;
        const P = m.planes, nrm = (p) => [p[0] / c.w, p[1] / c.h];
        const a = [nrm(P[P.length - 1].quad[3])], b = [nrm(P[P.length - 1].quad[2])];
        for (let i = P.length - 1; i >= 0; i--) { a.push(nrm(P[i].quad[0])); b.push(nrm(P[i].quad[1])); }
        c.o.chain = { a, b };
        c.o.shape = "draw";
        c.saved = null; this.cpsDraw();
      },
      cpsWrap(shape, path) {  // 🏢 from Text & balloons (Tools, Image to image): wrap words or a picture onto this photo
        this.cpsOpen("surface", path || "");
        this.$nextTick(() => { if (this.cps) this.cpsShape(shape || "folds"); });
      },
      cpsPoint(ev) {
        const box = this.$refs.cpsCanvas && this.$refs.cpsCanvas.getBoundingClientRect();
        if (!box || !box.width) return [0.5, 0.5];
        // (points may go well past the photo's edges: 🔍 zoom out to put a corner where the wall really ends)
        return [Math.min(2.5, Math.max(-1.5, (ev.clientX - box.left) / box.width)), Math.min(2.5, Math.max(-1.5, (ev.clientY - box.top) / box.height))];
      },
      cpsZoomBy(dir) {  // 🔍 − / + : steps of zoom; out to see and drag points beyond the photo's edges
        if (!this.cps) return;
        const Z = [0.25, 0.33, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3], z = this.cps.zoom || 1;
        const i = Z.findIndex((v) => v >= z - 1e-6);
        this.cps.zoom = dir < 0 ? Z[Math.max(0, (i < 0 ? Z.length : i) - 1)] : Z[Math.min(Z.length - 1, (Z[i] > z + 1e-6 ? i : i + 1))];
      },
      cpsZoomWheel(e) {  // pinch on the trackpad (or ⌘ / Ctrl + wheel)
        if (!(e.ctrlKey || e.metaKey) || !this.cps) return;
        e.preventDefault();
        this.cpsZoomBy(e.deltaY > 0 ? -1 : 1);
      },
      cpsHandleDown(ev, h) {
        ev.preventDefault(); ev.stopPropagation();
        const c = this.cps, [px, py] = this.cpsPoint(ev);
        c.drag = { id: h.id, dx: h.x - px, dy: h.y - py };
        const move = (e) => {
          if (!this.cps || !this.cps.drag) return;
          const [x, y] = this.cpsPoint(e), d = this.cps.drag, o = this.cps.o, nx = x + d.dx, ny = y + d.dy;
          if (d.id === "mv" && this.cps.mode === "surface") {  // ✥ moved along the steps (the unfolded strip)
            const m = S.preModel, c = this.cps;
            if (m && c.w) { const [X, Y] = window.ComposeLogic.imageToFlat(m, nx * c.w, ny * c.h); o.at = [Math.min(1.5, Math.max(-0.5, X / m.width)), Math.min(1.5, Math.max(-0.5, Y / m.length))]; }
          } else if (d.id === "mv") { o.x = nx; o.y = ny; }
          else if (d.id[0] === "c") o.corners.splice(+d.id.slice(1), 1, [nx, ny]);
          else if (this.cps.mode === "surface" && d.id[0] === "u") o.round[d.id[1] === "t" ? "top" : "bottom"].splice(+d.id.slice(2), 1, [nx, ny]);
          else if (this.cps.mode === "surface" && (d.id[0] === "l" || d.id[0] === "r")) o.chain[d.id[0] === "l" ? "a" : "b"].splice(+d.id.slice(1), 1, [nx, ny]);
          else if (this.cps.mode === "surface" && (d.id[0] === "t" || d.id[0] === "b")) o.folds[d.id[0] === "t" ? "top" : "bottom"].splice(+d.id.slice(1), 1, [nx, ny]);
          else o[d.id] = [nx, ny];
          this.cps.saved = null;
          this.cpsDraw();
        };
        const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); if (this.cps) { this.cps.drag = null; this.cpsRemember(); } };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      // 🖌 the brush's size as a ring under the pointer (in % of the picture, so it follows zoom)
      cpsBrushRing(px, py) {
        const c = this.cps, cv = this.$refs.cpsCanvas;
        if (!c || !cv || !c.w) return null;
        const r = Math.max(4, (c.o.brush || 0.04) * Math.max(c.w, c.h));  // (the same radius cpsBrushDown paints with)
        return { x: px * 100, y: py * 100, d: (2 * r / c.w) * 100 };
      },
      cpsBrushHover(ev) {
        const c = this.cps;
        if (!c || !c.painting) { if (c && c.cursor) c.cursor = null; return; }
        const [x, y] = this.cpsPoint(ev);
        c.cursor = this.cpsBrushRing(x, y);
      },
      cpsBrushShow() {  // moving the size slider: the ring in the middle of the picture (or where the pointer last was)
        const c = this.cps;
        if (!c) return;
        const at = c.cursor ? [c.cursor.x / 100, c.cursor.y / 100] : [0.5, 0.5];
        c.cursor = this.cpsBrushRing(at[0], at[1]);
      },
      // 🖌 🎞 brush the second picture out (or back in): white = shows, black = hidden, kept at the preview's size
      cpsBrushDown(ev) {
        const c = this.cps;
        if (!c || !c.painting || !((c.mode === "double" && S.top) || c.mode === "surface")) return;
        ev.preventDefault();
        const [W, H] = [c.w, c.h];
        if (!S.mask || S.mask.width !== W || S.mask.height !== H) {
          const prev = S.mask;
          S.mask = window.ComposeLogic.mk(W, H);
          const mx = S.mask.getContext("2d");
          mx.fillStyle = "#fff"; mx.fillRect(0, 0, W, H);
          if (prev) mx.drawImage(prev, 0, 0, W, H);
        }
        // each press paints at once (a firm centre, a soft edge), and a quick stroke is filled in between the pointer's
        // points (it used to leave a dot at each one, faint, so strokes looked like they hadn't registered)
        let last = null;
        const dabAt = (mx, px, py, r, col) => {
          const g = mx.createRadialGradient(px, py, 0, px, py, r);
          g.addColorStop(0, `rgba(${col},0.85)`); g.addColorStop(0.55, `rgba(${col},0.55)`); g.addColorStop(1, `rgba(${col},0)`);
          mx.fillStyle = g; mx.beginPath(); mx.arc(px, py, r, 0, Math.PI * 2); mx.fill();
        };
        const dab = (e) => {
          const [x, y] = this.cpsPoint(e), mx = S.mask.getContext("2d"), r = Math.max(4, c.o.brush * Math.max(W, H));
          const col = c.o.brushHide ? "0,0,0" : "255,255,255", px = x * W, py = y * H;
          if (last) {
            const dist = Math.hypot(px - last[0], py - last[1]), step = Math.max(1, r * 0.3), n = Math.floor(dist / step);
            for (let i = 1; i <= n; i++) dabAt(mx, last[0] + ((px - last[0]) * i) / (n + 1), last[1] + ((py - last[1]) * i) / (n + 1), r, col);
          }
          dabAt(mx, px, py, r, col);
          last = [px, py];
          c.saved = null;
          this.cpsDraw();
        };
        this.cpsMaskKeep(true);  // ↶ (what it was before this stroke)
        const dabRing = (e) => { dab(e); const [x, y] = this.cpsPoint(e); c.cursor = this.cpsBrushRing(x, y); };
        dabRing(ev);
        const up = () => { window.removeEventListener("pointermove", dabRing); window.removeEventListener("pointerup", up); };
        window.addEventListener("pointermove", dabRing);
        window.addEventListener("pointerup", up);
      },
      cpsMaskAt(fx, fy) {  // (for the checks) the brushing's value at a point (255 = untouched)
        if (!S.mask) return 255;
        return S.mask.getContext("2d").getImageData(Math.round(fx * (S.mask.width - 1)), Math.round(fy * (S.mask.height - 1)), 1, 1).data[0];
      },
      cpsMaskDarkest() {  // (for the checks) where the brushing is strongest: [x, y] in 0-1 of the picture and its value
        if (!S.mask) return null;
        const W = S.mask.width, H = S.mask.height, d = S.mask.getContext("2d").getImageData(0, 0, W, H).data;
        let best = 256, bx = 0, by = 0, sx = 0, sy = 0, n = 0;
        for (let i = 0; i < W * H; i++) { const v = d[i * 4]; if (v < best) { best = v; bx = i % W; by = (i / W) | 0; } }
        for (let i = 0; i < W * H; i++) if (d[i * 4] <= best + 2) { sx += i % W; sy += (i / W) | 0; n++; }
        return n ? [sx / n / W, sy / n / H, best] : [bx / W, by / H, best];
      },
      // ↶ brush undo: the brushing as it was before each stroke (and before clear), up to 30 back
      cpsMaskKeep(copy) {
        if (!S.undo) S.undo = [];
        let snap = null;
        if (copy && S.mask) { snap = window.ComposeLogic.mk(S.mask.width, S.mask.height); snap.getContext("2d").drawImage(S.mask, 0, 0); }
        S.undo.push(snap);
        if (S.undo.length > 30) S.undo.shift();
        if (this.cps) this.cps.undoN = S.undo.length;
      },
      cpsMaskUndo() {
        if (!this.cps || !S.undo || !S.undo.length) return;
        S.mask = S.undo.pop();
        this.cps.undoN = S.undo.length;
        this.cps.saved = null;
        this.cpsDraw();
      },
      cpsMaskClear() { if (S.mask) this.cpsMaskKeep(true); S.mask = null; if (this.cps) { this.cps.saved = null; this.cpsDraw(); } },
      cpsKey(e) {  // ⌘Z / Ctrl+Z in the Compose window: the last brush stroke undone
        if (!this.cps || !(e.metaKey || e.ctrlKey) || e.shiftKey || String(e.key).toLowerCase() !== "z") return;
        const t = e.target;
        if (t && (t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && !["range", "checkbox", "button"].includes(t.type)))) return;  // (the words box keeps its own undo)
        if (!S.undo || !S.undo.length) return;
        e.preventDefault(); e.stopPropagation();
        window.__undoKeyAt = Date.now();  // (Edit → Undo, fired by the same ⌘Z: not a second undo)
        this.cpsMaskUndo();
      },
      cpsRemember() {
        if (!this.cps) return;
        let last = {};
        try { last = JSON.parse(localStorage.getItem("protoart.compose")) || {}; } catch (e) { last = {}; }
        last[this.cps.mode] = this.cps.o;
        try { localStorage.setItem("protoart.compose", JSON.stringify(last)); } catch (e) { /* (private mode) */ }
      },
      cpsReady() {
        const c = this.cps;
        if (!c) return false;
        if (c.mode === "double") return !!(S.base && S.top);
        if (c.mode === "surface") return !!(S.base && (c.o.useWords ? (c.o.text || "").trim() : S.top));
        return c.o.source === "picture" ? !!S.top : !!(c.o.text || "").trim();
      },
      async cpsSave() {  // 💾 full size, into the Library
        const c = this.cps;
        if (!c || c.busy || !this.cpsReady()) return null;
        c.busy = true; c.msg = "Drawing it at full size…";
        try {
          await new Promise((ok) => setTimeout(ok, 20));
          const [W, H] = this.cpsSize(c.mode === "fire" ? FIRE_SIDE : FULL);
          const out = this.cpsRender(W, H, false);
          const data = out.toDataURL("image/png").split(",")[1];
          const editor = { double: "Double exposure", surface: "Place on a surface", fire: "Fire trail" }[c.mode];
          const o = Object.assign({ mode: c.mode }, c.o, (c.mode === "fire" && c.o.source !== "picture") || (c.mode === "surface" && c.o.useWords) ? {} : { text: undefined });
          const rec = await call("adjust_save", { data_b64: data, editor, path: c.basePath || undefined, adjust: o });
          c.saved = rec; c.msg = "";
          this.cpsRemember();
          this.status = `🧪 Saved in the Library: ${editor} (${rec.width}×${rec.height})`;
          return rec;
        } catch (e) {
          c.msg = "";
          this.error = "🧪 " + (e.message || e);
          return null;
        } finally {
          c.busy = false;
        }
      },
    },
  };
  function blank(W, H) { const c = window.ComposeLogic.mk(W, H), x = c.getContext("2d"); x.fillStyle = "#2a2b30"; x.fillRect(0, 0, W, H); return c; }
  window.ComposeMixin = Mixin;
})();
