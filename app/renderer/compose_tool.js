// 🧪 Compose: the window for 🎞 Double exposure, 🧷 Place on a surface and 🔥 Fire trail (compose_engine.js draws).
// One window, three modes, for someone who's never used a photo editor: pick the picture(s), drag the handles on the
// picture itself, move a few plain sliders, 💾 Save. The preview is drawn small and live; 💾 draws full size.
(function () {
  const S = { base: null, top: null, mask: null, timer: null, token: 0 };  // (pictures kept out of Vue's reach)
  const PREVIEW = 900, FULL = 3000, FIRE_SIDE = 1600;
  const MODES = [
    { id: "double", icon: "🎞", label: "Double exposure", tip: "A second picture blended over the first (Screen, Multiply, Overlay…): move it, size it, fade it, brush it in or out. Like a boat sailing over a flooded city", two: true },
    { id: "surface", icon: "🧷", label: "Place on a surface", tip: "Words or a picture laid onto a surface in your photo (stairs, a wall, a road): drag the 4 corners to its perspective, it bends over the steps and takes the photo's shadows and texture", two: true },
    { id: "fire", icon: "🔥", label: "Fire trail", tip: "Words or a picture smeared into flames along a curve: drag the three points to bend the flames", two: false },
  ];
  const DEF = {
    double: { blend: "screen", opacity: 0.9, x: 0.5, y: 0.5, scale: 1, turn: 0, flip: false, fade: "none", fadeAmt: 0.5, topMono: false, baseMono: false, brush: 0.08, brushHide: true },
    surface: { corners: [[0.2, 0.35], [0.8, 0.3], [0.88, 0.75], [0.12, 0.8]], bend: 0.4, shade: 0.75, opacity: 0.95, text: "THIS WAY ➜", band: "#c81e1e", ink: "#ffffff", useWords: true },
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
      };
    },
    methods: {
      cpsOpen(mode, path) {
        let last = {};
        try { last = JSON.parse(localStorage.getItem("protoart.compose")) || {}; } catch (e) { last = {}; }
        const m = MODES.some((x) => x.id === mode) ? mode : "double";
        S.base = S.top = S.mask = null;
        this.cps = { mode: m, o: JSON.parse(JSON.stringify(Object.assign({}, DEF[m], last[m] || {}))), basePath: "", baseName: "", topPath: "", topName: "",
                     busy: false, msg: "", saved: null, drag: null, w: 0, h: 0, painting: false };
        if (m === "surface") this.cps.o.corners = (last.surface && last.surface.corners) || DEF.surface.corners.map((c) => c.slice());
        if (path) this.cpsLoad("base", path); else this.$nextTick(() => this.cpsDraw());
      },
      cpsClose() { S.token++; S.base = S.top = S.mask = null; this.cps = null; },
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
        else { S.base = bm; S.mask = null; c.basePath = path; c.baseName = name; if (c.mode === "fire") c.o.onPhoto = true; }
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
        return L.wordsPicture({ text: o.text, band: o.band, ink: o.ink }, W);
      },
      cpsRender(W, H, draft) {
        const L = window.ComposeLogic, c = this.cps, o = c.o;
        if (c.mode === "double") return L.doubleExposure(S.base || blank(W, H), S.top, W, H, o, S.mask);
        if (c.mode === "surface") return L.surface(S.base || blank(W, H), this.cpsGraphic(Math.max(W, H)), W, H, o);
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
      cpsSetO(k, v) { if (this.cps) { this.cps.o[k] = v; this.cps.saved = null; this.cpsDraw(); } },
      // ✋ the handles on the picture: 🎞 the second picture (drag it), 🧷 the 4 corners, 🔥 the 3 points
      cpsHandles() {
        const c = this.cps;
        if (!c) return [];
        if (c.mode === "surface") return c.o.corners.map((p, i) => ({ id: "c" + i, x: p[0], y: p[1], label: ["↖", "↗", "↘", "↙"][i] }));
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
      cpsQuad() {  // 🧷 the quad's outline
        const o = this.cps && this.cps.o;
        if (!o || this.cps.mode !== "surface") return "";
        return o.corners.map((p) => `${p[0] * 100},${p[1] * 100}`).join(" ");
      },
      cpsPoint(ev) {
        const box = this.$refs.cpsCanvas && this.$refs.cpsCanvas.getBoundingClientRect();
        if (!box || !box.width) return [0.5, 0.5];
        return [Math.min(1.2, Math.max(-0.2, (ev.clientX - box.left) / box.width)), Math.min(1.2, Math.max(-0.2, (ev.clientY - box.top) / box.height))];
      },
      cpsHandleDown(ev, h) {
        ev.preventDefault(); ev.stopPropagation();
        const c = this.cps, [px, py] = this.cpsPoint(ev);
        c.drag = { id: h.id, dx: h.x - px, dy: h.y - py };
        const move = (e) => {
          if (!this.cps || !this.cps.drag) return;
          const [x, y] = this.cpsPoint(e), d = this.cps.drag, o = this.cps.o, nx = x + d.dx, ny = y + d.dy;
          if (d.id === "mv") { o.x = nx; o.y = ny; }
          else if (d.id[0] === "c") o.corners.splice(+d.id.slice(1), 1, [nx, ny]);
          else o[d.id] = [nx, ny];
          this.cps.saved = null;
          this.cpsDraw();
        };
        const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); if (this.cps) { this.cps.drag = null; this.cpsRemember(); } };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      // 🖌 🎞 brush the second picture out (or back in): white = shows, black = hidden, kept at the preview's size
      cpsBrushDown(ev) {
        const c = this.cps;
        if (!c || c.mode !== "double" || !c.painting || !S.top) return;
        ev.preventDefault();
        const [W, H] = [c.w, c.h];
        if (!S.mask || S.mask.width !== W || S.mask.height !== H) {
          const prev = S.mask;
          S.mask = window.ComposeLogic.mk(W, H);
          const mx = S.mask.getContext("2d");
          mx.fillStyle = "#fff"; mx.fillRect(0, 0, W, H);
          if (prev) mx.drawImage(prev, 0, 0, W, H);
        }
        const dab = (e) => {
          const [x, y] = this.cpsPoint(e), mx = S.mask.getContext("2d"), r = Math.max(4, c.o.brush * Math.max(W, H));
          const g = mx.createRadialGradient(x * W, y * H, 0, x * W, y * H, r);
          const col = c.o.brushHide ? "0,0,0" : "255,255,255";
          g.addColorStop(0, `rgba(${col},0.35)`); g.addColorStop(0.6, `rgba(${col},0.2)`); g.addColorStop(1, `rgba(${col},0)`);
          mx.fillStyle = g; mx.beginPath(); mx.arc(x * W, y * H, r, 0, Math.PI * 2); mx.fill();
          c.saved = null;
          this.cpsDraw();
        };
        dab(ev);
        const up = () => { window.removeEventListener("pointermove", dab); window.removeEventListener("pointerup", up); };
        window.addEventListener("pointermove", dab);
        window.addEventListener("pointerup", up);
      },
      cpsMaskClear() { S.mask = null; if (this.cps) { this.cps.saved = null; this.cpsDraw(); } },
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
