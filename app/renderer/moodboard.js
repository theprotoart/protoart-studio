// 🧩 Moodboard (Library → Select → 🧩 Moodboard): the picked pictures on one board (a grid, a masonry of columns, or
// one big picture with the rest beside it), with a gap, background, rounded corners, a title and a strip of their
// main colours; a live preview, then Save puts the board in the Library (backend/moodboard.py, no AI). From there
// "✨ Make a picture in its look" opens Chain's template that gives the board to an edit model as the look to follow.
(function () {
  const Mixin = {
    data() {
      return {
        mb: { open: false, paths: [], layout: "masonry", ratio: "landscape", gap: 0.015, radius: 0.04, bg: "#efe9df",
              title: "", palette: true, prev: null, busy: false, err: "", saved: null },
      };
    },
    methods: {
      mbOpen(ids) {
        const recs = (ids || []).map((id) => (this.libShown || []).find((r) => r.id === id) || ((this.lib && this.lib.results) || []).find((r) => r.id === id)).filter(Boolean);
        const paths = recs.map((r) => r.path).filter(Boolean).slice(0, 12);
        if (paths.length < 2) { this.error = "🧩 Select at least two pictures for a moodboard."; return; }
        Object.assign(this.mb, { open: true, paths, prev: null, err: "", saved: null });
        this.mbPreview();
      },
      mbOptions() {
        const m = this.mb;
        return { layout: m.layout, ratio: m.ratio, gap: m.gap, radius: m.radius, bg: m.bg, title: m.title, palette: m.palette };
      },
      mbSet(k, v) { this.mb[k] = v; this.mbPreview(); },
      mbPreview() {  // (one at a time: the latest settings win)
        const m = this.mb;
        if (m.busy) { m._again = true; return; }
        m.busy = true; m._again = false;
        call("moodboard_make", { paths: m.paths, options: this.mbOptions(), preview: true })
          .then((r) => { m.prev = r; m.err = ""; })
          .catch((e) => { m.err = e.message; })
          .finally(() => { m.busy = false; if (m._again) this.mbPreview(); });
      },
      mbMove(i, d) {  // the order is the board's order (the first is the big one in "One big")
        const p = [...this.mb.paths], j = i + d;
        if (j < 0 || j >= p.length) return;
        [p[i], p[j]] = [p[j], p[i]];
        this.mb.paths = p;
        this.mbPreview();
      },
      mbRemove(i) { this.mb.paths = this.mb.paths.filter((_, k) => k !== i); if (this.mb.paths.length >= 2) this.mbPreview(); },
      async mbSave() {
        const m = this.mb;
        try {
          const rec = await call("moodboard_make", { paths: m.paths, options: this.mbOptions() });
          m.saved = rec;
          this.status = "🧩 Moodboard saved in the Library";
          if (this.queryLibrary) this.queryLibrary();
          return rec;
        } catch (e) { m.err = e.message; return null; }
      },
      async mbMakeFrom() {  // ✨ a new picture in the board's look: Chain's template with the board as the picture
        const rec = this.mb.saved || (await this.mbSave());
        if (!rec) return;
        this.mb.open = false;
        this.tab = "flow";
        this.flow.nodes = [];
        this.flow.links = [];
        this.flowTemplate("moodlook", false);
        const pic = this.flow.nodes.find((n) => n.type === "pic");
        if (pic) { pic.path = rec.path; this.flowSave(); }
      },
    },
  };
  window.MoodboardMixin = Mixin;
})();
