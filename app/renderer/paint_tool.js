// 🖌 Paint: the window (paint_engine.js does the painting). Made for someone who's never used an AI app: pick a
// photo, tap a look (each shows your own photo in it), move up to four plain sliders, 💾 Save. The picture is
// analysed once; the preview repaints as a slider moves (a newer move cancels the older one); 💾 paints full size.
// ✨ Make it richer with AI (optional) sends the painting to Image to image for a light redraw in the same look.
(function () {
  const S = { img: null, A: null, Ab: null, At: null, token: 0, timer: null, sharp: null };  // (big arrays kept out of Vue's reach)
  const PREVIEW = 1280, FAST = 720, THUMB = 200, FULL = 2400;  // (a quick preview first, then a sharp one for a Retina screen)
  // the sliders everyone sees (plain words at both ends; kinds: only for those looks; not: hidden for those looks)
  const SIMPLE = [
    { k: "level", label: "Threshold", lo: "Light", hi: "Dark", min: 0.02, max: 0.98, step: 0.01, kinds: ["stencil", "outline", "lineart", "illus"], labels: { outline: ["Darkness", "Light", "Dark"], lineart: ["Lines", "Fewer", "More"], illus: ["Shading", "Light", "Dark"] } },
    { k: "brush", label: "Brush size", lo: "Small", hi: "Big", min: 0.3, max: 4, step: 0.05, labels: { stencil: ["Shapes", "Fine", "Bold"], outline: ["Line width", "Thin", "Thick"], lineart: ["Line weight", "Thin", "Thick"], illus: ["Line weight", "Thin", "Bold"] } },
    { k: "detail", label: "Detail", lo: "Loose", hi: "Detailed", min: 0, max: 1.5, step: 0.02, inert: ["engrave"], labels: { illus: ["Inner lines", "Few", "Many"], outline: ["Find edges", "Off", "Strong"], lineart: ["Detail", "Clean", "Detailed"] } },
    { k: "hatch", label: "Hatching", lo: "None", hi: "Heavy", min: 0, max: 3, step: 0.05, kinds: ["ink", "pencil", "graphite", "engrave", "illus"], labels: { illus: ["Shading strokes", "Smooth", "Visible"] } },
    { k: "fade", label: "Edges", lo: "Full", hi: "Faded", min: 0, max: 1, step: 0.02, kinds: ["graphite", "watercolor"] },
    { k: "texture", label: "Texture", lo: "Smooth", hi: "Rough", min: 0, max: 3, step: 0.05, not: ["lineart"], labels: { stencil: ["Spray", "Clean", "Sprayed"] } },
    { k: "colour", label: "Colour", lo: "Muted", hi: "Vivid", min: -1, max: 1, step: 0.02, not: ["ink", "sketch", "graphite", "outline", "charcoal", "illus"],
      labels: { stencil: ["Colour", "Ink only", "Photo colours"], lineart: ["Line colour", "Ink colour", "Their own colours"], engraving: ["Colour", "Black and white", "Hand-tinted"] } },
  ];
  const MORE = [
    { k: "length", label: "Stroke length", lo: "Short", hi: "Long", min: 0.2, max: 3.5, step: 0.05, strokes: true },
    { k: "curve", label: "Strokes follow the shapes", lo: "Straight", hi: "Curvy", min: 0, max: 2.5, step: 0.05, strokes: true },
    { k: "coverage", label: "Coverage", lo: "Sparse", hi: "Dense", min: 0.4, max: 2.2, step: 0.05, strokes: true },
    { k: "variation", label: "Variation", lo: "Even", hi: "Varied", min: 0, max: 1, step: 0.05, not: ["lineart"], inert: ["comic", "outline", "graphite", "stencil", "illus"] },
    { k: "lines", label: "Outlines", lo: "None", hi: "Strong", min: 0, max: 3, step: 0.05, lines: true },
    { k: "hatch_gap", label: "Hatch spacing", lo: "Fine", hi: "Wide", min: 0.3, max: 4, step: 0.05, kinds: ["ink", "pencil", "graphite", "engrave"] },
  ];

  const Mixin = {
    data() {
      let last = {};
      try { last = JSON.parse(localStorage.getItem("protoart.paint")) || {}; } catch (e) { last = {}; }
      return {
        paint: null,  // the window: {path, name, look, o, busy, thumbs, more, hold, msg, saved}
        paintLast: last,
        PAINT_LOOKS: (window.PaintLogic || {}).LOOKS || [],
        PAINT_PAPERS: (window.PaintLogic || {}).PAPERS || [],
        PAINT_SIMPLE: SIMPLE, PAINT_MORE: MORE,
        // ⭐ your saved Paint settings (a look and its sliders, with a name), kept on this Mac
        paintFavs: (() => { try { return JSON.parse(localStorage.getItem("protoart.paintFavs")) || []; } catch (e) { return []; } })(),
        paintFavName: null,  // (the name box while saving: null = closed)
        paintFavRenaming: null,  // (✎ the saved setting being renamed)
        paintOutside: false,  // (a click that started outside the Paint window: it closes it)
        PAINT_DEFAULTS: (window.PaintLogic || {}).DEFAULTS || {},
      };
    },
    methods: {
      // open the window, with a picture (a path) or empty (then: drop one, or Choose a photo…)
      async paintOpen(path, look) {
        const L = window.PaintLogic;
        const last = this.paintLast || {};
        this.paint = { path: "", name: "", look: look || last.look || "oil", o: Object.assign({}, L.DEFAULTS, last.o || {}),
                       busy: false, thumbs: {}, more: false, hold: false, msg: "", saved: null, drag: false,
                       disp: null, zoom: 1, panX: 0, panY: 0 };  // (🔍 shown size, scroll-wheel zoom and its pan)
        S.mask = null; S.img = S.A = S.Ab = S.At = null;
        if (path) await this.paintLoad(path);
      },
      paintFromLibrary() {  // 📚 a picture already in the Library
        if (!this.openLibPicker) return;
        this.openLibPicker("🖌 Paint: pick a photo", (r) => { if (this.paint && r && r.path) this.paintLoad(r.path); });
      },
      paintClose() { S.token++; S.mask = null; S.img = S.A = S.Ab = S.At = null; this.paint = null; },
      paintClear() {  // 🗑 start over: the photo and its painting off the canvas (the look and its settings stay)
        const p = this.paint;
        if (!p) return;
        S.token++; S.mask = null; S.img = S.A = S.Ab = S.At = null;
        Object.assign(p, { path: "", name: "", thumbs: {}, hold: false, msg: "", saved: null, busy: false });
      },
      async paintLoad(path) {
        const p = this.paint;
        if (!p) return;
        p.msg = "Opening the picture…";
        try {
          const bytes = await this.readImageBytes(path);
          S.img = await window.PaintLogic.loadImage(new Blob([bytes]));
          p.path = path; p.name = String(path).split("/").pop(); p.saved = null;
          await this.paintSetup();
        } catch (e) {
          p.msg = "";
          this.error = "🖌 Paint: couldn't open that picture (" + (e.message || e) + ")";
        }
      },
      async paintPickFile(ev) {  // Choose a photo… / a dropped file: read straight from the file (its path, if it has one, is kept)
        const f = ev && (ev.target?.files?.[0] || ev.dataTransfer?.files?.[0]);
        if (ev && ev.target && ev.target.value) ev.target.value = "";
        if (!f || !this.paint) return;
        let path = "";
        try { path = (window.bee && window.bee.pathForFile ? window.bee.pathForFile(f) : f.path) || ""; } catch (e) { path = ""; }
        try {
          S.img = await window.PaintLogic.loadImage(f);
        } catch (e) {
          return (this.error = "🖌 Paint: that file isn't a picture this window can open (try a JPEG or PNG)");
        }
        Object.assign(this.paint, { path, name: f.name, saved: null, thumbs: {} });
        await this.paintSetup();
      },
      async paintSetup() {  // the analysis, once per picture: for the preview and for the look thumbnails
        const L = window.PaintLogic, p = this.paint;
        p.msg = "Getting the picture ready…";
        await new Promise((ok) => setTimeout(ok, 10));
        // ⚡ quick first: the picture analysed at a small size so the painting shows at once; the sharp size (for
        // a Retina screen) is analysed a moment later, and each change paints quick, then sharp when you stop
        Object.assign(p, { zoom: 1, panX: 0, panY: 0, disp: null });
        S.A = this.paintMasked(L.analyse(L.pixels(S.img, FAST)));
        p.lam = L.lineartMethod(S.A, "auto");  // (✒️ Auto: black-and-white or coloured, shown on the button)
        S.Ab = null;
        const ob = L.pixels(S.img, 1600), oc2 = document.createElement("canvas");  // (sharp at the painting's size on screen)
        oc2.width = ob.width; oc2.height = ob.height; oc2.getContext("2d").putImageData(ob, 0, 0);
        S.orig = oc2.toDataURL("image/jpeg", 0.9);
        S.At = this.paintMasked(L.analyse(L.pixels(S.img, THUMB)));
        p.msg = "";
        await this.$nextTick();
        this.paintDraw(true);
        setTimeout(() => {  // (after the quick painting is on screen)
          if (!this.paint || !S.img) return;
          S.Ab = this.paintMasked(L.analyse(L.pixels(S.img, PREVIEW)));
          this.paintRender(true);
          this.paintThumbs();
        }, 60);
      },
      async paintThumbs() {  // every look shown on your own photo
        const L = window.PaintLogic, p = this.paint, token = ++S.thumbToken;
        for (const lk of L.LOOKS) {
          if (!this.paint || S.thumbToken !== token || !S.At) return;
          const cv = await L.render(S.At, lk.id, { seed: 7 }, S.At.w, S.At.h);
          const c = document.createElement("canvas"); c.width = cv.width; c.height = cv.height;
          const cx = c.getContext("2d");
          cx.fillStyle = "#fff"; cx.fillRect(0, 0, c.width, c.height);  // (✒️ see-through line art: on white, not black)
          cx.drawImage(cv, 0, 0);
          p.thumbs = Object.assign({}, p.thumbs, { [lk.id]: c.toDataURL("image/jpeg", 0.8) });
          await new Promise((ok) => setTimeout(ok, 0));
        }
      },
      // ⭐ saved settings: save the look + sliders under a name, use one again, remove one
      // ⭐ grouped by look: this look's own as buttons, all of them (by look) in the menu next to them
      paintFavsHere() { return this.paint ? this.paintFavs.filter((f) => f.look === this.paint.look) : []; },
      paintFavGroups() {
        return this.PAINT_LOOKS.map((l) => ({ look: l, favs: this.paintFavs.filter((f) => f.look === l.id) })).filter((g) => g.favs.length);
      },
      paintFavRename(f) { this.paintFavRenaming = f; this.paintFavName = f.name; },
      paintFavMove(f, d) {  // ◀ ▶ order them as you like
        const i = this.paintFavs.indexOf(f), same = this.paintFavs.map((x, k) => [x, k]).filter(([x]) => x.look === f.look).map(([, k]) => k);
        const at = same.indexOf(i), to = same[at + d];
        if (to == null) return;
        const a = this.paintFavs.slice(); [a[i], a[to]] = [a[to], a[i]]; this.paintFavs = a; this.paintFavStore();
      },
      paintFavStart() { this.paintFavRenaming = null; this.paintFavName = `${this.paintLook().label} ${this.paintFavs.filter((f) => f.look === this.paint.look).length + 1}`; },
      paintFavSave() {
        const name = String(this.paintFavName || "").trim().slice(0, 40);
        if (!name || !this.paint) return;
        if (this.paintFavRenaming) {  // ✎ a new name only (its look and sliders stay)
          const f = this.paintFavRenaming;
          this.paintFavs = this.paintFavs.filter((x) => x === f || x.name !== name).map((x) => (x === f ? { ...x, name } : x));
          this.paintFavRenaming = null; this.paintFavName = null; this.paintFavStore();
          return;
        }
        const o = Object.assign({}, this.paint.o); delete o.split; delete o.split_at;
        const i = this.paintFavs.findIndex((f) => f.name === name);
        const fav = { name, look: this.paint.look, o };
        if (i >= 0) this.paintFavs.splice(i, 1, fav); else this.paintFavs.push(fav);
        this.paintFavName = null;
        this.paintFavStore();
        this.status = `⭐ Saved “${name}”: pick it any time under ⭐ My settings`;
      },
      paintFavUse(f) {
        if (!this.paint || !f) return;
        this.paint.look = this.PAINT_LOOKS.some((l) => l.id === f.look) ? f.look : this.paint.look;
        this.paint.o = Object.assign({}, window.PaintLogic.DEFAULTS, f.o || {});
        this.paint.saved = null;
        this.paintDraw(true);
      },
      paintFavRemove(f) { this.paintFavs = this.paintFavs.filter((x) => x !== f); this.paintFavStore(); },
      paintFavStore() { try { localStorage.setItem("protoart.paintFavs", JSON.stringify(this.paintFavs)); } catch (e) { /* private window */ } },
      paintFavLabel(f) { const l = this.PAINT_LOOKS.find((x) => x.id === f.look); return (l ? l.icon + " " : "") + f.name; },
      paintPick(id) { if (this.paint) { this.paint.look = id; this.paint.saved = null; this.paintDraw(true); } },
      // ✒️ the way Separate line art lifts the lines for this picture (Auto: by whether it's coloured)
      paintLineartAuto() { return (this.paint && this.paint.lam) || ""; },
      paintLineartPick() { const m = this.paint && this.paint.o.method; return m === "find" || m === "auto" ? m : "exact"; },
      paintLineartWay() { const m = this.paintLineartPick(); return m === "auto" ? this.paintLineartAuto() : m; },
      paintMasked(A) { if (S.mask && A) window.PaintLogic.attachMask(A, S.mask); return A; },
      async paintLoadMatte(file) {
        const im = new Image();
        await new Promise((ok, bad) => { im.onload = ok; im.onerror = bad; im.src = this.fileUrl(file); });
        return im;
      },
      // ✂ Remove the background, for every look: the subject found once with ✂ Cut out (Photo: BiRefNet; Drawing:
      // IS-Net anime), then everything outside it see-through
      async paintNoBg(on, finder) {
        const p = this.paint;
        if (!p) return;
        if (finder) p.o.nobg_finder = finder;
        if (!on) { this.paintSet("nobg", false); return; }
        const f = p.o.nobg_finder || "birefnet";
        if (!S.mask || S.maskFor !== (p.path || p.name) + "|" + f) {
          p.msg = "✂ Finding the subject…";
          try {
            const r = await this.runJob("cutout", { mode: "matte", path: p.path, finder: f });
            if (!r || !r.matte) { p.msg = ""; return; }
            if (!r.found) { p.msg = ""; this.status = "✂ No clear subject found in this picture"; return; }
            S.mask = await this.paintLoadMatte(r.matte);
            S.maskFor = (p.path || p.name) + "|" + f;
            for (const A of [S.A, S.Ab, S.At]) this.paintMasked(A);
          } finally { if (this.paint) this.paint.msg = ""; }
        }
        this.paintSet("nobg", true);
        this.paintThumbs && this.paintThumbs();
      },
      paintSet(k, v) { if (this.paint) { this.paint.o[k] = v; this.paint.saved = null; this.paintDraw(); } },
      paintReset() {
        if (!this.paint) return;
        this.paint.o = Object.assign({}, window.PaintLogic.DEFAULTS);
        this.paintDraw(true);
      },
      paintVary() { if (this.paint) { this.paint.o.seed = Math.floor(Math.random() * 1e6); this.paintDraw(true); } },
      paintSlVal(sl) {  // a slider's place: yours, or the look's own (✏️ Edges), or the middle
        const v = this.paint && this.paint.o[sl.k];
        if (v != null) return v;
        if (sl.k === "fade") return this.paintLook().fade ?? 0.3;
        if (sl.k === "level" || sl.k === "split_at") return 0.5;
        return 1;
      },
      paintSlLabel(sl, i) {  // [name, left, right] for this look (◐ Stencil names some of them its own way)
        const own = sl.labels && sl.labels[this.paintLook().id];
        return own ? own[i] : [sl.label, sl.lo, sl.hi][i];
      },
      paintLook() { return this.PAINT_LOOKS.find((l) => l.id === (this.paint && this.paint.look)) || this.PAINT_LOOKS[0]; },
      // a slider shown with every look of its kind that this look doesn't use (found by painting each look with the
      // slider at both ends): greyed out with a zigzag through it, and why in its tooltip
      paintInert(sl) {
        const lk = this.paintLook();
        return sl.inert && (sl.inert.includes(lk.kind) || sl.inert.includes(lk.id)) ? `${lk.label} doesn't use ${sl.label}: it has no effect on this look` : "";
      },
      paintShows(sl) {  // a slider that this look uses
        const lk = this.paintLook(), k = lk.kind;
        if (sl.kinds) return sl.kinds.includes(k);
        if (sl.not && (sl.not.includes(k) || sl.not.includes(lk.id))) return false;
        if (sl.strokes) return k === "strokes" || (sl.k === "length" && (k === "graphite" || k === "chalk" || k === "flatbrush" || lk.scratch));
        if (sl.lines) return ["watercolor", "pencil", "ink", "comic", "engrave"].includes(k);
        return true;
      },
      // the preview: repainted a moment after the last change; a newer change cancels this one
      paintDraw(now) {
        clearTimeout(S.timer); clearTimeout(S.sharp);
        S.timer = setTimeout(() => this.paintRender(false), now ? 0 : 40);
      },
      async paintRender(sharp) {
        const p = this.paint, cv = this.$refs && this.$refs.paintCanvas;
        const A = sharp && S.Ab ? S.Ab : S.A;
        if (!p || !A || !cv) return;
        const token = ++S.token;
        p.busy = true;
        // quick: at the small analysis' size (shown a little enlarged); sharp: at the size it's shown, in screen pixels
        const view = this.$refs.paintView, vw = view ? view.clientWidth - 24 : A.w, vh = view ? view.clientHeight - 24 : A.h;
        const dpr = Math.min(2, window.devicePixelRatio || 1), z = p.zoom || 1;
        const k = A === S.Ab ? Math.max(0.3, Math.min(1, vw * dpr * z / A.w, vh * dpr * z / A.h)) : Math.max(0.5, Math.min(1, vw / A.w, vh / A.h));
        const out = await window.PaintLogic.render(A, p.look, p.o, Math.round(A.w * k), Math.round(A.h * k), () => S.token !== token || !this.paint);
        if (!out || S.token !== token || !this.paint) return;
        if (!sharp && S.Ab) { clearTimeout(S.sharp); S.sharp = setTimeout(() => { if (S.token === token) this.paintRender(true); }, 350); }
        cv.width = out.width; cv.height = out.height;
        cv.getContext("2d").drawImage(out, 0, 0);
        // always shown at the same size on screen, whatever its resolution (the quick and the sharp previews used to
        // show at their own pixel sizes, so the picture jumped between two sizes as you moved a slider)
        const fit = Math.min(vw / out.width, vh / out.height);
        p.disp = { w: Math.round(out.width * fit), h: Math.round(out.height * fit) };
        p.busy = false;
        this.paintLast = { look: p.look, o: Object.assign({}, p.o) };
        try { localStorage.setItem("protoart.paint", JSON.stringify(this.paintLast)); } catch (e) { /* private window */ }
      },
      paintView() {  // 🔍 the preview's place and size on screen (zoomed in with the scroll wheel, dragged when zoomed)
        const p = this.paint;
        if (!p || !p.disp) return null;
        return { width: p.disp.w + "px", height: p.disp.h + "px", maxWidth: "none", maxHeight: "none",
                 transform: `translate(${p.panX || 0}px, ${p.panY || 0}px) scale(${p.zoom || 1})` };
      },
      paintWheel(e) {  // 🔍 scroll to zoom in and out, at the pointer
        const p = this.paint, view = this.$refs.paintView;
        if (!p || !p.name || !view) return;
        const r = view.getBoundingClientRect(), mx = e.clientX - r.left - r.width / 2, my = e.clientY - r.top - r.height / 2;
        const z0 = p.zoom || 1, z1 = Math.max(1, Math.min(8, z0 * Math.exp(-e.deltaY * 0.0015)));
        if (z1 === z0) return;
        if (z1 === 1) Object.assign(p, { zoom: 1, panX: 0, panY: 0 });
        else Object.assign(p, { zoom: z1, panX: mx - (mx - (p.panX || 0)) * (z1 / z0), panY: my - (my - (p.panY || 0)) * (z1 / z0) });
        clearTimeout(S.sharp);
        if (S.Ab && z1 > z0) S.sharp = setTimeout(() => this.paintRender(true), 300);  // (sharper as you zoom in)
      },
      paintPanStart(e) {  // 🔍 zoomed in: drag the picture around
        const p = this.paint;
        if (!p || (p.zoom || 1) <= 1 || e.button !== 0) return;
        const x0 = e.clientX - (p.panX || 0), y0 = e.clientY - (p.panY || 0);
        const move = (ev) => { p.panX = ev.clientX - x0; p.panY = ev.clientY - y0; };
        const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
        window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
      },
      paintZoomReset() { if (this.paint) Object.assign(this.paint, { zoom: 1, panX: 0, panY: 0 }); },
      paintHoldStart() {  // 👁 the photo shown at exactly the painting's size on screen (it was its small preview size)
        const cv = this.$refs && this.$refs.paintCanvas, p = this.paint;
        if (!p) return;
        const r = cv && cv.getBoundingClientRect();
        p.holdSize = r && r.width ? { w: Math.round(r.width), h: Math.round(r.height) } : null;
        p.hold = true;
      },
      paintOriginal() {  // 👁 the photo as it was (while the button is held)
        return S.orig || "";
      },
      // 💾 the painting at full size (up to 2400 px on the long side), into the Library
      async paintSave() {
        const p = this.paint;
        if (!p || !S.img || p.saving) return null;
        p.saving = true;
        p.msg = "Painting it at full size…";
        try {
          const L = window.PaintLogic;
          await new Promise((ok) => setTimeout(ok, 20));
          const big = this.paintMasked(L.analyse(L.pixels(S.img, FULL)));
          const out = await L.render(big, p.look, p.o, big.w, big.h);
          const c = document.createElement("canvas"); c.width = out.width; c.height = out.height;
          c.getContext("2d").drawImage(out, 0, 0);
          const data = c.toDataURL("image/png").split(",")[1];
          const rec = await call("adjust_save", { data_b64: data, editor: "Paint", path: p.path || undefined,
                                                  adjust: { look: p.look, ...p.o } });
          p.saved = rec;
          p.msg = "";
          this.status = `🖌 Saved in the Library: ${this.paintLook().label} (${rec.width}×${rec.height})`;
          return rec;
        } catch (e) {
          p.msg = "";
          this.error = "🖌 Paint: " + (e.message || e);
          return null;
        } finally {
          p.saving = false;
        }
      },
      // 🎨 🧭 a painted or drawn style → the 🖌 look that paints a photo that way instantly (none for photo, 3D, anime…)
      paintLookFor(name) {
        const t = String(name || "").toLowerCase();
        const map = [[/palette.?knife|impasto|thick paint/, "impasto"], [/watercolou?r|line.and.wash|gouache|ink wash/, "watercolor"],
                     [/pastel drawing|soft pastel|\bpastel\b(?! (pink|colou?r|gradient|futur))/, "pastel"], [/colou?red pencil|crayon/, "colorpencil"],
                     [/charcoal|chalk/, "charcoal"], [/graphite (pencil )?portrait|pencil portrait|portrait drawing|academic/, "graphite"],
                     [/pencil|graphite|sketch/, "sketch"], [/pen and ink|ink line|ballpoint|engraving|etching|woodcut|linocut|ink drawing/, "ink"],
                     [/outline|line art|photo to pencil/, "outline"], [/stencil|threshold/, "stencil"], [/comic|halftone|pop art/, "comic"], [/pointill|dots of/, "pointillism"],
                     [/oil paint|impressionis|plein.air|classical (portrait )?painting|acrylic|fresco|oil on/, "oil"]];
        const hit = map.find(([re]) => re.test(t));
        return hit ? hit[1] : "";
      },
      paintLookLabel(id) { return ((this.PAINT_LOOKS || []).find((l) => l.id === id) || {}).label || ""; },
      // 🔗 Chain's 🖌 Paint step: the picture painted at full size, saved, no window
      async paintHeadless(path, look, o) {
        const L = window.PaintLogic;
        const bytes = await this.readImageBytes(path);
        const im = await L.loadImage(new Blob([bytes]));
        const A = L.analyse(L.pixels(im, FULL));
        if (o && o.nobg) {  // ✂ (Chain: the subject found for this picture)
          const r = await call("cutout", { mode: "matte", path, finder: o.nobg_finder || "birefnet" });
          if (r && r.matte) L.attachMask(A, await this.paintLoadMatte(r.matte));
        }
        const out = await L.render(A, look, Object.assign({}, L.DEFAULTS, o || {}), A.w, A.h);
        const c = document.createElement("canvas"); c.width = out.width; c.height = out.height;
        c.getContext("2d").drawImage(out, 0, 0);
        return call("adjust_save", { data_b64: c.toDataURL("image/png").split(",")[1], editor: "Paint", path, adjust: { look, ...(o || {}) } });
      },
      // ✨ optional: the painting redrawn lightly by AI with the look's words (Image to image → 🎨 Restyle)
      async paintRefine() {
        const p = this.paint;
        if (!p) return;
        const rec = p.saved || await this.paintSave();
        if (!rec) return;
        const look = this.paintLook();
        this.paintClose();
        this.openI2I && this.openI2I();
        this.form.init_image = rec.path;
        if (this.pickI2iMode) this.pickI2iMode("change");  // (🎨 Restyle → change: your painting, redrawn lightly)
        this.form.prompt = look.words;
        this.form.strength = 0.3;
        this.status = `✨ Your painting is in Image to image with the words for ${look.label.toLowerCase()} and a light redraw (30%): press the big button to run it. It keeps your strokes and adds AI detail.`;
      },
    },
  };
  S.thumbToken = 0;
  if (typeof window !== "undefined") window.PaintMixin = Mixin;
})();
