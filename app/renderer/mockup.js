// 🛹 Mockup (Image to image → 🧩 Combine → Mockup): your design printed on a blank product exactly as it is (no AI):
// the product's outline is found (or comes from a ✂ cut-out), the design is placed in it (Fill / Fit / Stretch, scale,
// move by dragging, tilt; or 4 corner pins for a product shot at an angle) and the product's light and shade are
// printed over it (backend/mockup.py). 🌀 Wrap bends the design along the product's folds and curves (Photoshop's
// Displace, by its light and shade or its depth); 🖌 painting on the picture marks the print area on any photo.
// The preview follows every change; Save puts the full-size picture in the Library.
(function () {
  const Mixin = {
    data() {
      return {
        mock: { design: "", fit: "fill", scale: 1, dx: 0, dy: 0, angle: 0, turn: "auto", print: 0.85, blend: "multiply", opacity: 1, pins: false,
                corners: null, prev: null, busy: false, err: "", over: false,
                // 🌀 Wrap (Photoshop's Displace): off, or bent by the product's light and shade, or by its depth
                wrap: "off", wrapX: 0.6, wrapY: 0.6, depth: "", depthFor: "", depthBusy: false,
                // 📜 Torn paper: the design (a second picture) shows through a torn hole where you paint
                torn: false, edge: 0.5, seed: 0,
                // 🎚 Blend If (Underlying layer): [shadows from, fully on at, highlights fade from, gone at]; 🎨 a colour layer
                under: [0, 0, 255, 255], colourOn: false, colour: "#c0392b" },
      };
    },
    watch: {
      "form.init_image"() {
        if (this.form.i2i_mode !== "mockup") return;
        this.mock.corners = null;
        if (this.mock.wrap === "depth") this.mockWrap("depth"); else this.mockPreview();
      },
      "form.i2i_mode"(m) { if (m === "mockup") this.mockPreview(); },
      "mask.data"() { if (this.form.i2i_mode === "mockup") this.mockPreview(); },  // 🖌 the painted print area
    },
    methods: {
      mockKind(torn) {  // 🛹 Mockup or 📜 Torn paper (the same window, the same painting tools)
        this.pickI2iMode("mockup");
        this.mock.torn = !!torn;
        if (torn) this.setMaskTool && this.setMaskTool("brush");
        this.mockPreview();
      },
      mockPlace() {
        const m = this.mock;
        if (m.torn) return { blend: "torn", edge: m.edge, seed: m.seed, scale: m.scale, dx: m.dx, dy: m.dy, angle: m.angle };
        const look = { print: m.print, blend: m.blend, opacity: m.opacity,
                       ...(this.mockUnderOn() ? { under: [...m.under] } : {}), ...(m.colourOn ? { color: m.colour } : {}),
                       ...(m.wrap !== "off" ? { wrap_x: m.wrapX, wrap_y: m.wrapY, wrap_map: m.wrap,
                                                ...(m.wrap === "depth" && m.depthFor === this.form.init_image && m.depth ? { depth: m.depth } : {}) } : {}) };
        return m.pins && m.corners ? { corners: m.corners, turn: m.turn, ...look }
          : { fit: m.fit, scale: m.scale, dx: m.dx, dy: m.dy, angle: m.angle, turn: m.turn, ...look };
      },
      mockPreview() {  // (a quick redraw at up to 900 pixels, at most one at a time: the latest settings win)
        const m = this.mock;
        if (!this.form.init_image || !(m.design || (m.colourOn && !m.torn))) { m.prev = null; return; }
        if (m.busy) { m._again = true; return; }
        m.busy = true;
        m._again = false;
        call("mockup_preview", { product: this.form.init_image, design: m.design, place: this.mockPlace(), area: this.mockArea() })
          .then((r) => { m.prev = r; m.err = r.found || m.torn ? "" : "The product's outline wasn't found (its background isn't plain), so the design covers the whole picture: 🖌 paint the print area on the picture, ✂ Cut out the product first, or use 📌 Corner pins."; if (!m.corners) m.corners = r.corners; })
          .catch((e) => { m.err = e.message; })
          .finally(() => { m.busy = false; if (m._again) this.mockPreview(); });
      },
      mockArea() {  // 🖌 the print area painted on the picture (else the product's outline is found by itself)
        return this.maskIsFor && this.maskIsFor("i2i", this.form.init_image) ? this.mask.data : null;
      },
      async mockWrap(how) {  // 🌀 Off · Light & shade · Depth (the depth is read once per picture: a few seconds)
        const m = this.mock;
        m.wrap = how;
        if (how === "depth" && this.form.init_image && m.depthFor !== this.form.init_image) {
          m.depthBusy = true;
          try {
            const r = await this.runJob("mockup_depth", { path: this.form.init_image });
            if (r && r.depth) Object.assign(m, { depth: r.depth, depthFor: this.form.init_image });
          } catch (e) { m.err = e.message; } finally { m.depthBusy = false; }
        }
        this.mockPreview();
      },
      mockUnderOn() { const u = this.mock.under; return !!u && (u[0] > 0 || u[1] > 0 || u[2] < 255 || u[3] < 255); },
      mockUnder(i, v) {  // the handles keep their order (shadows from ≤ fully on at; highlights fade from ≤ gone at)
        const u = [...this.mock.under];
        u[i] = v;
        if (i === 0 && u[1] < v) u[1] = v;
        if (i === 1 && u[0] > v) u[0] = v;
        if (i === 2 && u[3] < v) u[3] = v;
        if (i === 3 && u[2] > v) u[2] = v;
        this.mockSet("under", u);
      },
      mockSet(k, v) {
        this.mock[k] = v;
        this.mockPreview();
      },
      mockReset() {
        Object.assign(this.mock, { fit: "fill", scale: 1, dx: 0, dy: 0, angle: 0, turn: "auto", corners: null, wrapX: 0.6, wrapY: 0.6 });
        this.mockPreview();
      },
      mockTurn() {  // a quarter turn more (from what auto chose)
        const now = this.mock.turn === "auto" ? (this.mock.prev ? this.mock.prev.turn : 0) : this.mock.turn;
        this.mockSet("turn", (now + 1) % 4);
      },
      mockPinsToggle() {
        this.mock.pins = !this.mock.pins;
        if (this.mock.pins && this.mock.prev && !this.mock.corners) this.mock.corners = this.mock.prev.corners;
        this.mockPreview();
      },
      async mockPickDesign() {
        this.openLibPicker("Your design for the mockup", (r) => { this.mockSet("design", r.path); });
      },
      mockDesignFile(e) {
        const f = e.target.files?.[0];
        e.target.value = "";
        if (f) this.mockSet("design", window.bee.pathForFile(f));
      },
      mockDrop(e) {
        this.mock.over = false;
        const f = [...(e.dataTransfer?.files || [])].find(isPicture);
        if (f) this.mockSet("design", window.bee.pathForFile(f));
      },
      // dragging on the preview: moves the design (or the nearest corner pin), in the full picture's pixels
      mockDown(e) {
        const p = this.mock.prev;
        if (!p) return;
        const r = e.currentTarget.getBoundingClientRect(), k = p.width / r.width / p.scale;  // screen px → full-size px
        const x = (e.clientX - r.left) * k, y = (e.clientY - r.top) * k;
        let pin = -1;
        if (this.mock.pins && this.mock.corners) {
          let best = Infinity;
          this.mock.corners.forEach((c, i) => { const d = Math.hypot(c[0] - x, c[1] - y); if (d < best) { best = d; pin = i; } });
        }
        this._mockDrag = { x, y, k, pin, dx: this.mock.dx, dy: this.mock.dy, box: p.box };
        e.currentTarget.setPointerCapture?.(e.pointerId);
        if (pin >= 0) { this.mock.corners.splice(pin, 1, [Math.round(x), Math.round(y)]); this.mockPreview(); }
      },
      mockMove(e) {
        const d = this._mockDrag;
        if (!d) return;
        const r = e.currentTarget.getBoundingClientRect();
        const x = (e.clientX - r.left) * d.k, y = (e.clientY - r.top) * d.k;
        if (d.pin >= 0) this.mock.corners.splice(d.pin, 1, [Math.round(x), Math.round(y)]);
        else {
          const bw = Math.max(1, d.box[2] - d.box[0]), bh = Math.max(1, d.box[3] - d.box[1]);
          this.mock.dx = Math.round((d.dx + (x - d.x) / bw) * 1000) / 1000;
          this.mock.dy = Math.round((d.dy + (y - d.y) / bh) * 1000) / 1000;
        }
        this.mockPreview();
      },
      mockUp() { this._mockDrag = null; },
      mockPinStyle(c) {  // a corner pin over the preview, placed in % of the picture
        const p = this.mock.prev;
        if (!p) return {};
        const W = p.width / p.scale, H = p.height / p.scale;
        return { left: `${(c[0] / W) * 100}%`, top: `${(c[1] / H) * 100}%` };
      },
      async mockSave() {
        const m = this.mock;
        if (!this.form.init_image) return (this.error = m.torn ? "Add the picture to tear first (1 · Picture)." : "Add the blank product first (1 · Picture): a skateboard deck, a t-shirt, a mug…");
        if (!m.design && !(m.colourOn && !m.torn)) return (this.error = m.torn ? "Add the picture that shows through the tear." : "Add your design (the picture to print on it).");
        if (m.torn && !this.mockArea()) return (this.error = "🖌 Paint where the paper is torn on the picture (around the eyes, a face, an object).");
        this.error = "";
        try {
          if (m.wrap === "depth" && m.depthFor !== this.form.init_image) await this.mockWrap("depth");
          const rec = await call("mockup_save", { product: this.form.init_image, design: m.design, place: this.mockPlace(), area: this.mockArea() });
          if (rec) {
            if (!this.session.some((x) => x.id === rec.id)) this.session.unshift({ ...rec, _tab: "i2i" });  // (with Image to image's results)
            this.status = m.torn ? "📜 The torn paper picture is in the Library (full size)."
              : "🛹 The mockup is in the Library (full size). ✨ Edit with words can put it in a scene: “on a skate park ramp at sunset”.";
          }
        } catch (e) { this.error = e.message; }
      },
    },
  };
  if (typeof window !== "undefined") window.MockupMixin = Mixin;
})();
