// ✂ Crop: a window over a picture with a box to drag and size (free, or a fixed shape such as 1:1, 4:5 or 16:9).
// The cut is made from the picture's own file (no resampling: backend crop_save) and saved as a new Library picture
// linked to the original; when the picture is Image to image's, the cropped one takes its place there.
(function () {
  const RATIOS = [
    { id: "free", label: "Free" }, { id: "orig", label: "Original" },
    { id: "1:1", w: 1, h: 1 }, { id: "4:5", w: 4, h: 5 }, { id: "3:4", w: 3, h: 4 }, { id: "2:3", w: 2, h: 3 },
    { id: "9:16", w: 9, h: 16 }, { id: "5:4", w: 5, h: 4 }, { id: "4:3", w: 4, h: 3 }, { id: "3:2", w: 3, h: 2 }, { id: "16:9", w: 16, h: 9 },
  ];
  const Logic = {
    RATIOS,
    ratioOf(id, W, H) {  // the box's width ÷ height for a choice (null = free)
      if (id === "orig") return W / H;
      const r = RATIOS.find((x) => x.id === id);
      return r && r.w ? r.w / r.h : null;
    },
    fit(W, H, ratio) {  // the biggest centred box of this shape inside the picture
      if (!ratio) return { x: 0, y: 0, w: W, h: H };
      let w = W, h = W / ratio;
      if (h > H) { h = H; w = H * ratio; }
      return { x: (W - w) / 2, y: (H - h) / 2, w, h };
    },
    // a drag: kind "move" or a corner "nw" "ne" "sw" "se"; dx, dy in picture pixels from where the drag started
    drag(b0, kind, dx, dy, W, H, ratio, min = 16) {
      if (kind === "move") {
        return { ...b0, x: Math.max(0, Math.min(W - b0.w, b0.x + dx)), y: Math.max(0, Math.min(H - b0.h, b0.y + dy)) };
      }
      const west = kind.includes("w"), north = kind.includes("n");
      const ax = west ? b0.x + b0.w : b0.x, ay = north ? b0.y + b0.h : b0.y;  // the corner that stays put
      let w = Math.max(min, (west ? -1 : 1) * ((west ? b0.x : b0.x + b0.w) + dx - ax));
      let h = Math.max(min, (north ? -1 : 1) * ((north ? b0.y : b0.y + b0.h) + dy - ay));
      w = Math.min(w, west ? ax : W - ax);
      h = Math.min(h, north ? ay : H - ay);
      if (ratio) {  // keep the shape: the side that moved more leads, then both fit inside
        if (w / h > ratio) w = h * ratio; else h = w / ratio;
      }
      return { x: west ? ax - w : ax, y: north ? ay - h : ay, w, h };
    },
    round(b) { return { x: Math.round(b.x), y: Math.round(b.y), w: Math.round(b.w), h: Math.round(b.h) }; },
  };
  const Mixin = {
    data() {
      return { pcrop: null, pcropRatios: RATIOS };  // pcrop: { r, path, W, H, box, ratio, busy, drag, forI2i }
    },
    methods: {
      pcropOpen(r, forI2i = false) {
        const path = r && (r.path || r);
        if (!path) return;
        this.pcrop = { r: typeof r === "object" ? r : null, path, W: 0, H: 0, box: null, ratio: "free", busy: false, drag: null, forI2i };
      },
      pcropLoaded(e) {
        const c = this.pcrop, im = e.target;
        if (!c) return;
        c.W = im.naturalWidth; c.H = im.naturalHeight;
        c.box = { x: c.W * 0.05, y: c.H * 0.05, w: c.W * 0.9, h: c.H * 0.9 };
      },
      pcropSetRatio(id) {
        const c = this.pcrop;
        c.ratio = id;
        const r = Logic.ratioOf(id, c.W, c.H);
        if (r) c.box = Logic.fit(c.W, c.H, r);
      },
      pcropBoxStyle() {
        const c = this.pcrop;
        if (!c || !c.box || !c.W) return { display: "none" };
        const p = (v, t) => (100 * v / t).toFixed(3) + "%";
        return { left: p(c.box.x, c.W), top: p(c.box.y, c.H), width: p(c.box.w, c.W), height: p(c.box.h, c.H) };
      },
      pcropDown(e, kind) {
        const c = this.pcrop, stage = this.$refs.pcropStage;
        if (!c || !c.box || !stage) return;
        const rect = stage.getBoundingClientRect();
        c.drag = { kind, sx: e.clientX, sy: e.clientY, k: c.W / rect.width, b0: { ...c.box } };
        e.target.setPointerCapture?.(e.pointerId);
      },
      pcropMove(e) {
        const c = this.pcrop, d = c && c.drag;
        if (!d) return;
        c.box = Logic.drag(d.b0, d.kind, (e.clientX - d.sx) * d.k, (e.clientY - d.sy) * d.k, c.W, c.H, Logic.ratioOf(c.ratio, c.W, c.H));
      },
      pcropUp() { if (this.pcrop) this.pcrop.drag = null; },
      pcropSizeText() {
        const c = this.pcrop;
        if (!c || !c.box) return "";
        const b = Logic.round(c.box);
        return `${b.w} × ${b.h} px`;
      },
      async pcropSave() {
        const c = this.pcrop;
        if (!c || !c.box || c.busy) return;
        c.busy = true;
        try {
          const rec = await call("crop_save", { image_id: c.r && c.r.id != null ? c.r.id : null, path: c.path, box: Logic.round(c.box) });
          if (!rec || !rec.path) throw new Error("it wasn't saved");
          if (Array.isArray(this.session)) this.session.unshift(rec);
          if (c.forI2i) this.form.init_image = rec.path;  // the cropped picture is Image to image's picture now
          this.status = `✂ Cropped to ${rec.width}×${rec.height}: saved as a new picture in the Library` + (c.forI2i ? " (and it's Image to image's picture now)" : "");
          this.pcrop = null;
        } catch (e) {
          this.error = "✂ Crop: " + (e.message || e);
          c.busy = false;
        }
      },
    },
  };
  if (typeof window !== "undefined") { window.CropMixin = Mixin; window.CropLogic = Logic; }
  if (typeof globalThis !== "undefined") { globalThis.CropMixin = Mixin; globalThis.CropLogic = Logic; }
})();
