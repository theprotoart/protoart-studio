// 📄 Paper lettering: type words and get them as cut and folded paper, drawn in the app (no AI, so every letter is
// exactly what you typed). Five looks, worked out from cut-paper typography:
//   ⤵ Peel down    the letters are cut out of the top sheet and folded down at their foot: the dark sheet behind shows
//                  through the holes, and the flaps' white backs lie below them, upside down ("ME" folds into "WE")
//   ⤴ Fold up      cut out of a grey sheet over a coloured one; each letter's flap is folded up over its own hole
//   🚪 Swing open  every letter swung open on its left edge like a little door, onto a dark, starry sheet
//   🎀 Ribbon      solid letters folded at the middle, the lower half bent towards you, with a grey shadow layer
//   ⬇ Pressed in  white on white: the letters pressed into the paper, a small lip of each one lifted at the foot
// Every look takes your colours, font and fold amount. The picture is drawn on a canvas (paper grain, soft shadows
// from one light) and saved to the Library like an Adjust result.
(function () {
  const STYLES = [
    { id: "peel", icon: "⤵", label: "Peel down", tip: "Cut out and folded down at the foot of the letters: the sheet behind shows through, the flaps' backs lie below, upside down",
      sheet: "#2fb0bd", back: "#3b3b3d", flap: "#f6f5f1", fold: 0.72, hinge: "foot", mode: "out", upper: true, weight: 800 },
    { id: "foldup", icon: "⤴", label: "Fold up", tip: "Cut out of the top sheet over a coloured one; each letter's flap is folded up over its own hole",
      sheet: "#c8c9cb", back: "#d9262c", flap: "#f4f3f0", fold: 0.3, hinge: "foot", mode: "in", upper: true, weight: 500 },
    { id: "swing", icon: "🚪", label: "Swing open", tip: "Each letter swung open on its left edge like a little door, onto a dark, starry sheet",
      sheet: "#f6c300", back: "#1c2a3a", flap: "#f6c300", fold: 0.55, hinge: "left", mode: "swing", upper: true, weight: 900, sparkle: true },
    { id: "ribbon", icon: "🎀", label: "Ribbon fold", tip: "Solid letters folded at the middle, the lower half bent towards you, with a grey shadow layer behind",
      sheet: "#f3f2f2", back: "#f3f2f2", flap: "#ffc0de", face: "#ff9fcf", fold: 0.95, hinge: "middle", mode: "ribbon", upper: false, weight: 900, shade: "#8d8b8b" },
    { id: "pressed", icon: "⬇", label: "Pressed in", tip: "White on white: the letters pressed into the paper, a small lip of each one lifted at the foot",
      sheet: "#ededeb", back: "#e3e3e0", flap: "#fbfbfa", fold: 0.14, hinge: "foot", mode: "in", upper: true, weight: 500, deep: true },
  ];
  const SIZES = [[1536, 1024, "3:2"], [1024, 1024, "1:1"], [1024, 1536, "2:3"], [1920, 1080, "16:9"], [1080, 1350, "4:5"]];

  function rng(seed) { let s = seed >>> 0 || 1; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
  function canvas(w, h) {
    const c = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
    return c;
  }
  function shade(hex, k) {  // lighter (k > 0) or darker (k < 0)
    const n = parseInt(String(hex).replace("#", ""), 16) || 0;
    const ch = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => Math.round(k >= 0 ? v + (255 - v) * k : v * (1 + k)));
    return `rgb(${ch[0]},${ch[1]},${ch[2]})`;
  }

  // the words laid out: font size that fits, each line's letter box (top/foot from the font's own measures), each glyph
  function layout(x, o, W, H) {
    const lines = String(o.text || "").split("\n").map((l) => (o.upper ? l.toUpperCase() : l).trim()).filter(Boolean).slice(0, 5);
    if (!lines.length) return null;
    const fam = o.font || "Helvetica Neue, Helvetica, Arial, sans-serif";
    const font = (fs) => `${o.weight || 800} ${fs}px ${fam}`;
    const setF = (fs, c) => { (c || x).font = font(fs); };
    const gap = 1 + (o.mode === "out" ? o.fold * 0.85 : o.mode === "ribbon" ? 0.25 : 0.12);  // room for the flaps below
    let fs = 400;
    setF(fs);
    const widest = Math.max(...lines.map((l) => x.measureText(l).width + (o.spacing || 0) * fs * l.length));
    const capH = (l) => { const m = x.measureText(l); return (m.actualBoundingBoxAscent || fs * 0.72) + Math.max(0, m.actualBoundingBoxDescent || 0); };
    const tall = Math.max(...lines.map(capH));
    fs = Math.min(fs * (W * 0.84) / widest, fs * (H * 0.78) / (tall * gap * lines.length + tall * 0.25 * (lines.length - 1)));
    fs = Math.max(8, fs * (o.scale || 1));
    setF(fs);
    const rows = lines.map((l) => {
      const m = x.measureText(l);
      return { text: l, w: m.width + (o.spacing || 0) * fs * (l.length - 1), asc: m.actualBoundingBoxAscent || fs * 0.72, desc: Math.max(0, m.actualBoundingBoxDescent || 0) };
    });
    const rowH = rows.map((r) => (r.asc + r.desc) * gap);
    const total = rowH.reduce((a, b) => a + b, 0) + fs * 0.25 * (rows.length - 1);
    let y = (H - total) / 2;
    rows.forEach((r, i) => {
      r.top = y; r.base = y + r.asc; r.foot = r.base + r.desc; r.h = r.asc + r.desc;
      r.x = (W - r.w) / 2;
      r.glyphs = [];
      let gx = r.x;
      for (const ch of r.text) {
        const w = x.measureText(ch).width;
        if (ch.trim()) r.glyphs.push({ ch, x: gx, w });
        gx += w + (o.spacing || 0) * fs;
      }
      y += rowH[i] + fs * 0.25;
    });
    return { rows, fs, setF };
  }

  function drawText(x, L, o) {  // white letters on a transparent layer
    L.setF(L.fs, x);
    x.fillStyle = "#fff";
    x.textBaseline = "alphabetic";
    for (const r of L.rows) for (const g of r.glyphs) x.fillText(g.ch, g.x, r.base);
  }

  function grain(x, W, H, seed, amount) {  // paper fibres: fine noise, very light
    const t = canvas(160, 160), tx = t.getContext("2d"), img = tx.createImageData(160, 160), r = rng(seed);
    for (let i = 0; i < img.data.length; i += 4) {
      const v = r() < 0.5 ? 0 : 255;
      img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
      img.data[i + 3] = Math.round(r() * 255 * amount);
    }
    tx.putImageData(img, 0, 0);
    x.save();
    x.fillStyle = x.createPattern(t, "repeat");
    x.fillRect(0, 0, W, H);
    x.restore();
  }

  function render(cv, opts) {
    const st = STYLES.find((s) => s.id === opts.style) || STYLES[0];
    const o = Object.assign({}, st, Object.fromEntries(Object.entries(opts).filter(([, v]) => v !== "" && v != null)));
    const W = o.w || 1536, H = o.h || 1024;
    cv.width = W; cv.height = H;
    const x = cv.getContext("2d");
    const L = layout(x, o, W, H);
    const light = { dx: 0.035, dy: 0.05 };  // one light from the top left
    // 1 · the sheet behind (with stars for Swing open)
    x.fillStyle = o.back;
    x.fillRect(0, 0, W, H);
    if (o.sparkle) {
      const r = rng(7);
      for (let i = 0; i < W * H / 900; i++) {
        x.globalAlpha = 0.25 + r() * 0.75;
        x.fillStyle = "#fff";
        const s = r() < 0.08 ? 2.2 : 1.1;
        x.fillRect(r() * W, r() * H, s, s);
      }
      x.globalAlpha = 1;
    }
    if (!L) { grain(x, W, H, 3, 0.05); return cv; }
    const fs = L.fs;
    const M = canvas(W, H), mx = M.getContext("2d");
    drawText(mx, L, o);
    const hole = o.mode !== "ribbon";
    // 2 · the top sheet with the letters cut out of it, its shadow falling into the holes
    const S = canvas(W, H), sx = S.getContext("2d");
    sx.fillStyle = o.sheet;
    sx.fillRect(0, 0, W, H);
    grain(sx, W, H, 11, 0.06);
    if (hole) { sx.globalCompositeOperation = "destination-out"; sx.drawImage(M, 0, 0); }
    if (hole) {
      x.save();
      x.shadowColor = `rgba(0,0,0,${o.deep ? 0.32 : 0.45})`;
      x.shadowBlur = fs * (o.deep ? 0.05 : 0.035);
      x.shadowOffsetX = fs * light.dx * (o.deep ? 1.3 : 1);
      x.shadowOffsetY = fs * light.dy * (o.deep ? 1.3 : 1);
      x.drawImage(S, 0, 0);
      x.restore();
      if (o.deep) {  // ⬇ the far wall of each hole catches the light: a thin bright edge
        const E = canvas(W, H), ex = E.getContext("2d");
        ex.drawImage(M, 0, 0);
        ex.globalCompositeOperation = "destination-out";
        ex.drawImage(M, -fs * 0.012, -fs * 0.016);
        ex.globalCompositeOperation = "source-in";
        ex.fillStyle = "rgba(255,255,255,0.85)";
        ex.fillRect(0, 0, W, H);
        x.drawImage(E, 0, 0);
      }
    } else {
      x.drawImage(S, 0, 0);
    }
    // 3 · the flaps
    const F = canvas(W, H), fx = F.getContext("2d");
    const f = Math.max(0.02, Math.min(1, o.fold));
    for (const r of L.rows) {
      const band = [r.top - fs * 0.1, r.h + fs * 0.2];
      if (o.mode === "swing") {  // 🚪 each letter turned on its left edge: narrower, its face still showing
        for (const g of r.glyphs) {  // (only this letter: its own strip of the letters, squeezed towards its left edge)
          const pad = fs * 0.015, sx0 = Math.max(0, g.x - pad), sw = Math.min(W - sx0, g.w + 2 * pad);
          fx.drawImage(M, sx0, band[0], sw, band[1], g.x - (g.x - sx0) * f, band[0], sw * f, band[1]);
        }
        continue;
      }
      const hy = o.hinge === "middle" ? r.top + r.h * 0.52 : r.foot;
      fx.save();
      if (o.mode === "out" || o.mode === "ribbon") {  // folded over the hinge: upside down below it, foreshortened
        fx.beginPath(); fx.rect(0, hy, W, r.h * f + fs * 0.1); fx.clip();
        fx.translate(0, hy); fx.scale(1, -f); fx.translate(0, -hy);
        fx.beginPath(); fx.rect(0, band[0], W, hy - band[0]); fx.clip();
      } else {  // "in": the foot of each letter folded up towards you, standing in front of its own hole
        fx.beginPath(); fx.rect(0, hy - r.h * f, W, r.h * f + 1); fx.clip();
      }
      fx.drawImage(M, 0, 0);
      fx.restore();
    }
    // the flap's paper: its colour, darker at the fold, lighter where it catches the light
    // (painted on its own layer first: with "source-in", each fill would wipe out the flaps outside it)
    const C = canvas(W, H), cx = C.getContext("2d");
    if (o.mode === "swing") {
      for (const r of L.rows) for (const g of r.glyphs) {
        const gr = cx.createLinearGradient(g.x, 0, g.x + g.w * f, 0);
        gr.addColorStop(0, shade(o.flap, -0.28)); gr.addColorStop(0.55, shade(o.flap, -0.05)); gr.addColorStop(1, shade(o.flap, 0.12));
        cx.fillStyle = gr;
        cx.fillRect(g.x - fs * 0.05, r.top - fs * 0.1, g.w + fs * 0.1, r.h + fs * 0.2);
      }
    } else {
      for (const r of L.rows) {
        const hy = o.hinge === "middle" ? r.top + r.h * 0.52 : r.foot;
        const far = o.mode === "in" ? hy - r.h * f : hy + r.h * f;
        const gr = cx.createLinearGradient(0, hy, 0, far);
        gr.addColorStop(0, shade(o.flap, o.mode === "in" ? 0.15 : -0.22));
        gr.addColorStop(0.45, shade(o.flap, 0));
        gr.addColorStop(1, shade(o.flap, o.mode === "in" ? -0.08 : 0.1));
        cx.fillStyle = gr;
        cx.fillRect(0, Math.min(hy, far) - 2, W, Math.abs(far - hy) + 4);
      }
    }
    fx.globalCompositeOperation = "source-in";
    fx.drawImage(C, 0, 0);
    // 🎀 Ribbon: the grey layer behind, then the folded-down lower half, then the upper half on top
    if (o.mode === "ribbon") {
      const G = canvas(W, H), gx = G.getContext("2d");
      gx.drawImage(M, 0, 0);
      gx.globalCompositeOperation = "source-in";
      gx.fillStyle = o.shade || "#8d8b8b";
      gx.fillRect(0, 0, W, H);
      x.save();
      x.shadowColor = "rgba(0,0,0,0.35)"; x.shadowBlur = fs * 0.05;
      x.drawImage(G, fs * 0.09, -fs * 0.07);
      x.restore();
    }
    x.save();
    x.shadowColor = `rgba(0,0,0,${o.mode === "in" ? 0.3 : 0.38})`;
    x.shadowBlur = fs * (o.mode === "swing" ? 0.06 : 0.045);
    x.shadowOffsetX = fs * light.dx * (o.mode === "swing" ? 2.2 : 1);
    x.shadowOffsetY = fs * light.dy * (o.mode === "in" ? 0.4 : 1.1);
    x.drawImage(F, 0, 0);
    x.restore();
    if (o.mode === "ribbon") {
      const T = canvas(W, H), tx = T.getContext("2d");
      for (const r of L.rows) {
        const hy = r.top + r.h * 0.52;
        tx.save(); tx.beginPath(); tx.rect(0, r.top - fs * 0.1, W, hy - r.top + fs * 0.1); tx.clip(); tx.drawImage(M, 0, 0); tx.restore();
      }
      const C2 = canvas(W, H), c2 = C2.getContext("2d");
      for (const r of L.rows) {
        const gr = c2.createLinearGradient(0, r.top, 0, r.top + r.h * 0.52);
        gr.addColorStop(0, shade(o.face || o.flap, 0.08)); gr.addColorStop(1, shade(o.face || o.flap, -0.06));
        c2.fillStyle = gr;
        c2.fillRect(0, r.top - fs * 0.1, W, r.h * 0.52 + fs * 0.1);
      }
      tx.globalCompositeOperation = "source-in";
      tx.drawImage(C2, 0, 0);
      x.save();
      x.shadowColor = "rgba(0,0,0,0.18)"; x.shadowBlur = fs * 0.03; x.shadowOffsetY = fs * 0.015;
      x.drawImage(T, 0, 0);
      x.restore();
    }
    // a whisper of grain over everything, as paper photographed
    grain(x, W, H, 29, 0.035);
    return cv;
  }

  const Logic = { STYLES, SIZES, render, layout, shade };

  const Mixin = {
    data() {
      let saved = {};
      try { saved = JSON.parse(localStorage.getItem("protoart.paperText")) || {}; } catch (e) { saved = {}; }
      return {
        ptext: null,  // the window: {text, style, sheet, back, flap, fold, font, size, busy}
        ptextLast: saved,
        PAPER_STYLES: STYLES, PAPER_SIZES: SIZES,
      };
    },
    methods: {
      ptextOpen() {
        const s = this.ptextLast || {};
        this.ptext = Object.assign({ text: "HERE\nIS", style: "peel", size: 0, font: "", sheet: "", back: "", flap: "", fold: null, busy: false }, s, { busy: false });
        this.$nextTick(() => this.ptextDraw());
      },
      ptextStyle() { return STYLES.find((s) => s.id === (this.ptext && this.ptext.style)) || STYLES[0]; },
      ptextPick(id) {  // another look: its own colours and fold (yours are kept only if you change them again)
        Object.assign(this.ptext, { style: id, sheet: "", back: "", flap: "", fold: null });
        this.ptextDraw();
      },
      ptextOpts() {
        const p = this.ptext, st = this.ptextStyle(), sz = SIZES[p.size] || SIZES[0];
        return { text: p.text, style: st.id, w: sz[0], h: sz[1], font: p.font || "", sheet: p.sheet || st.sheet, back: p.back || st.back,
                 flap: p.flap || st.flap, fold: p.fold == null ? st.fold : Number(p.fold), upper: p.upper == null ? st.upper : p.upper };
      },
      ptextDraw() {
        const cv = this.$refs && this.$refs.ptextCanvas;
        if (!cv || !this.ptext) return;
        render(cv, this.ptextOpts());
        const { busy, ...keep } = this.ptext;
        this.ptextLast = keep;
        try { localStorage.setItem("protoart.paperText", JSON.stringify(keep)); } catch (e) { /* private window */ }
      },
      async ptextSave() {
        const p = this.ptext;
        if (!p || p.busy || !String(p.text || "").trim()) return;
        p.busy = true;
        try {
          const cv = document.createElement("canvas");
          render(cv, this.ptextOpts());
          const data = cv.toDataURL("image/png").split(",")[1];
          const rec = await call("adjust_save", { data_b64: data, editor: "Paper lettering", adjust: this.ptextOpts() });
          if (Array.isArray(this.session) && rec) this.session.unshift(rec);
          this.status = `📄 Paper lettering saved in the Library (${rec && rec.width}×${rec && rec.height})`;
          this.ptext = null;
        } catch (e) {
          this.error = "📄 Paper lettering: " + (e.message || e);
          p.busy = false;
        }
      },
    },
  };
  if (typeof window !== "undefined") { window.PaperTextMixin = Mixin; window.PaperTextLogic = Logic; }
  if (typeof globalThis !== "undefined") { globalThis.PaperTextMixin = Mixin; globalThis.PaperTextLogic = Logic; }
})();
