// 🖼 Image to image's four big choices, the Create prompt box's “what is this picture for?” and 🧱 Canvas.
//
// Canvas: a board you grow one frame at a time. Drag the frame half off the picture and ✨ Fill: the empty part is
// drawn to match (an inpainting step, backend/canvas_fill.py prepares it); over the picture it redraws that part;
// on an empty board it makes a new picture. Undo, save the whole board to the Library or send it back to Image to
// image. The pure parts (I2I_GROUPS, DropLogic, CanvasLogic) have no Vue in them so the tests can run them in Node.
(function () {
  const I2I_GROUPS = [
    { id: "edit", icon: "✨", title: "Edit with words", text: "Say what to change", modes: ["edit", "text", "camera"] },
    { id: "faces", icon: "🔁", title: "Face & head swap", text: "Someone's face (or whole head, hair too) on a person", modes: ["faceswap"] },
    { id: "people", icon: "🕺", title: "Swap a character", text: "Put one person in another's place, or copy a pose", modes: [] },
    { id: "restyle", icon: "🎨", title: "Restyle", text: "A new look, new light or 🌈 new colours", modes: ["change", "relight", "recolor"] },
    // 🔍 its own tile (Jan 2027: "I don't see an easy way… to use the tile mode to add detail like in DiffusionBee")
    { id: "detail", icon: "🔍", title: "Add detail · Tile", text: "Sharper, more detail, your picture kept (like DiffusionBee's Tile)", modes: ["detail"] },
    { id: "fix", icon: "🩹", title: "Fix and extend", text: "Fix hands & feet, paint over, remove, grow", modes: ["hands", "inpaint", "remove", "outpaint", "peel"] },
    { id: "combine", icon: "🧩", title: "Combine", text: "Put pictures together, try on clothes, mockups, 🌀 wrap a design onto a shape", modes: ["combine", "mockup"] },
    { id: "canvas", icon: "🧱", title: "Canvas", text: "Grow a picture in any direction, frame by frame", modes: [], wide: true },
  ];

  // 🕺 Swap a character: the two jobs people mean, each with the ways the app can do it (Edit with words' recipes),
  // the first being the one picked for you. swap: Picture 2's person takes the place of the person in Picture 1 (pose,
  // framing, background and light stay). pose: the person in Picture 1 takes the pose of Picture 2.
  const CHAR_SWAP = {
    swap: { label: "🔄 Put this person in that picture", p1: "who goes out", p2: "who goes in",
            methods: [
              { id: "replace_subject", label: "🔁 Replace subject", note: "the closest likeness on FLUX.2 Klein (best on 9B) · a small LoRA, downloaded once · non-commercial" },
              { id: "person_swap", label: "🎭 Person swap (SAM 3.1)", note: "the whole person (face, hair, glasses, clothes) in exactly the old pose · SAM 3.1 cuts the old one out first, so nothing of them is left · any edit model · SAM downloads once (~1.7 GB)" },
              { id: "smart_swap", label: "🧬 Smart character swap", note: "Klein 9B · keeps hands, hair or things in front of the face in front · Apache-2.0 LoRA, downloaded once", k9: true },
              { id: "replace_character", label: "👤 Replace character", note: "Klein 9B · the new face, hair and build, keeping Picture 1's outfit · made for one of several people · non-commercial", k9: true },
              { id: "into_pose", label: "✨ Standard", note: "no download · any edit model · when the Replace subject LoRA can't be used" },
              { id: "body_swap", label: "🧍 Body swap (BFS)", note: "the whole person, clothes too · Qwen-Image 2.1 Edit (or Krea 2) · MIT LoRA", qk: true },
              { id: "character_swap", label: "🧠 MiniMax-H3", note: "the closest likeness, even drawn or 3D characters · the slowest", h3: true },
              { id: "swap_anything", label: "🖌 Only a painted part", note: "paint what changes (the face and hair, a top…); nothing else is touched" },
            ] },
    pose: { label: "🦴 Copy a pose", p1: "the person", p2: "the pose to copy",
            methods: [
              { id: "copy_pose", label: "🦴 Copy pose LoRA", note: "a small LoRA (downloaded once) · photos, drawings or a 🧍 mannequin · non-commercial" },
              { id: "pose_transfer", label: "🧠 MiniMax-H3", note: "keeps the background · the face only roughly (a 🔁 Face swap after helps) · the slowest", h3: true },
            ] },
    kindOf(recipe) { return ["swap", "pose"].find((k) => CHAR_SWAP[k].methods.some((m) => m.id === recipe)) || null; },
  };

  // 🔍 Add detail (like DiffusionBee's Tile): the prompt that works best for adding detail without changing the
  // picture (a detail prompt, not a scene: each tile sees only part of the picture), and the amounts
  const HAND_PROMPT = "a natural, well-formed human hand with five fingers, correct anatomy, detailed, same skin tone, same light and colours";
  // 🦶 / 🦵 the same fix for feet, and for fused or extra arms and legs (a box you draw round them)
  const FOOT_PROMPT = "a natural, well-formed human foot, correct anatomy, a clear heel, arch and ankle, five separate toes, detailed, same skin tone, same light and colours";
  const LIMB_PROMPT = "correct human anatomy, separate arms and legs each joined to the body, the right number of hands and feet, same pose, same light and colours";
  const PART_PROMPT = { hands: HAND_PROMPT, feet: FOOT_PROMPT, limbs: LIMB_PROMPT };
  const PARTS = [
    { id: "hands", icon: "🖐", label: "Hands", one: "hand", many: "hands", tip: "Extra or missing fingers, melted hands" },
    { id: "feet", icon: "🦶", label: "Feet", one: "foot", many: "feet", tip: "Fused or extra toes, twisted or melted feet, a foot that doesn't join its leg" },
    { id: "limbs", icon: "🦵", label: "Arms & legs", one: "area", many: "areas", tip: "Fused, extra or missing arms and legs: draw a box round them" },
  ];
  const DETAIL_PROMPT = "highly detailed, intricate detail, sharp focus, crisp clean edges, fine texture, best quality";
  const DetailLogic = {
    PROMPT: DETAIL_PROMPT,
    AMOUNTS: [{ id: "light", label: "Light", v: 0.2 }, { id: "medium", label: "Medium", v: 0.3 }, { id: "strong", label: "Strong", v: 0.45 }],
    amount(id) { return (DetailLogic.AMOUNTS.find((a) => a.id === id) || DetailLogic.AMOUNTS[1]).v; },
    // the job for ⚡ Fast (Z-Image Turbo, tile by tile on the fast engine: fits 8 GB, no ControlNet)
    // the tile-by-tile jobs: ⚡ Z-Image redraw (fast), 🧱 Z-Image Tile ControlNet (ztile), 🔷 FLUX.1 upscaler (fluxup)
    fastJob(d, picture, seed) {
      const engine = { ztile: "ztile", fluxup: "fluxup" }[d.how];
      return ["detail_upscale", { path: picture, prompt: String(d.prompt || "").trim(), scale: d.size === 2 ? 2 : 1,
                                  strength: DetailLogic.amount(d.amount), flow_dpo: !engine, seed, ...(engine ? { engine } : {}) }];
    },
    FLUXUP_RAM: 32,
    // 🧱 TTPlanet's SDXL Tile Realistic (openrail): an SDXL Tile ControlNet made for photos, one file into ControlNets
    TTPLANET: { name: "TTPLANET_Controlnet_Tile_realistic_v2_fp16.safetensors", directory: "controlnet", gb: 2.5,
                url: "https://huggingface.co/TTPlanet/TTPLanet_SDXL_Controlnet_Tile_Realistic/resolve/main/TTPLANET_Controlnet_Tile_realistic_v2_fp16.safetensors" },
    // the Tile ControlNet for a model family: SDXL prefers TTPlanet's (when it's there), then Union ProMax's tile
    tileFor(types, family) {
      const fits = (types || []).filter((t) => /tile/i.test(t.id) && (t.family || "sd15") === family);
      return fits.find((t) => /ttplanet/i.test(t.id)) || fits.find((t) => !String(t.id).startsWith("user:")) || fits[0] || null;
    },
    // 🧱 Tile ControlNet on your SD model: the settings DiffusionBee's Tile uses, at a size this Mac draws quickly
    tileSettings(d, ramGb) {
      return { control: { type: "tile", scale: 1, start: 0, end: 1 }, strength: DetailLogic.amount(d.amount) + 0.1,
               steps: 20, side: ramGb && ramGb < 14 ? 640 : 896 };
    },
  };

  // 👥 Face swap, a different face for each person: the picked faces (biggest first, as Find faces numbers them), each
  // with its own photo and up to 4 more photos of the same person
  const SwapPeople = {
    list(sw) {
      const picks = (sw.picks || []).slice().sort((a, b) => a - b);
      if (!picks.length) return { error: "Press 🔍 Find faces, then click the faces to change." };
      const out = [];
      for (const i of picks) {
        const p = (sw.people || {})[i] || {};
        if (!p.face) return { error: `Add a photo for face ${i + 1} (or click it on the picture to leave it as it is).` };
        out.push({ which: [i], face: p.face, more: (p.more || []).slice(0, 4) });
      }
      return { list: out };
    },
  };

  const DropLogic = {
    // the likeliest use of a picture dropped on the prompt box, from what's typed there already
    suggest(prompt) {
      const p = String(prompt || "").trim();
      if (/^(please\s+)?(make|change|turn|put|add|remove|replace|give|swap|fix|recolou?r)\b/i.test(p)) return "edit";
      if (p.split(/\s+/).length >= 4) return "guide";  // a description already: draw it following the picture
      return "prompt";
    },
  };

  const CanvasLogic = {
    SIDES: [512, 768, 1024],
    side(family) { return family === "sd15" ? 512 : 1024; },
    // the first frame: half over the picture's right side (extend to the right), or the whole empty board
    startFrame(w, h, side) {
      if (!w || !h) return { fx: 0, fy: 0 };
      return { fx: CanvasLogic.snap(w - side / 2), fy: CanvasLogic.snap((h - side) / 2) };
    },
    snap(v) { return Math.round(v / 8) * 8; },
    // 🧲 the frame pulled onto the useful places near it: lined up with the board's edges, half off a side, or just
    // touching it, so a fill never leaves a thin empty sliver between the old picture and the new part
    magnet(w, h, fx, fy, side, pull = side / 10) {
      if (!w || !h) return { fx, fy };
      const near = (v, opts) => opts.reduce((best, o) => (Math.abs(o - v) < Math.abs(best - v) ? o : best), opts[0]);
      const pick = (v, opts) => { const o = near(v, opts); return Math.abs(o - v) <= pull ? o : v; };
      return {
        fx: CanvasLogic.snap(pick(fx, [0, w - side, -side / 2, w - side / 2, -side + 64, w - 64])),
        fy: CanvasLogic.snap(pick(fy, [0, h - side, -side / 2, h - side / 2, -side + 64, h - 64])),
      };
    },
    // what fills the frame: ✨ FLUX.2 Klein (+ its outpaint LoRA; any Mac), ⚡ the fast model picked at the top
    // (Z-Image, ERNIE, FLUX.1, Qwen-Image, Krea 2), 🧠 MiniMax-H3-Image, or 🎨 SD 1.5 / SDXL (inpainting)
    ENGINES: ["klein", "fast", "h3", "sd"],
    loadEngine() {
      try { const v = JSON.parse(localStorage.getItem("protoart.canvasEngine") || "null"); return CanvasLogic.ENGINES.includes(v) ? v : "klein"; }
      catch (e) { return "klein"; }
    },
    // which job does the fill: an outward expand (the picture part + how far the frame goes past it), an edit of the
    // whole frame, or a new picture (an empty board); SD always inpaints
    route(engine, empty) {
      if (engine === "sd") return "inpaint";
      return empty >= 0.999 ? "new" : empty <= 0.001 ? "edit" : "expand";
    },
    // the board after a fill (the frame may stick out on any side): the old board goes at (dx, dy) on the new one
    grow(w, h, fx, fy, fw, fh) {
      const dx = Math.max(0, -fx), dy = Math.max(0, -fy);
      return { w: Math.max(w, fx + fw) + dx, h: Math.max(h, fy + fh) + dy, dx, dy };
    },
    // the part of board space the view shows: the board and the frame, with room around them to drag the frame into
    bounds(w, h, fx, fy, side) {
      if (!w || !h) return { x0: fx, y0: fy, x1: fx + side, y1: fy + side };  // an empty board: just the frame
      const m = side / 2;
      const x0 = Math.min(0, fx) - m, y0 = Math.min(0, fy) - m;
      return { x0, y0, x1: Math.max(w, fx + side) + m, y1: Math.max(h, fy + side) + m };
    },
    // how much of the frame is over the board (0 = all empty, 1 = all picture): what Fill will do
    overlap(w, h, fx, fy, side) {
      const ox = Math.max(0, Math.min(w, fx + side) - Math.max(0, fx));
      const oy = Math.max(0, Math.min(h, fy + side) - Math.max(0, fy));
      return (ox * oy) / (side * side);
    },
  };

  const UNDO = 8;

  const Mixin = {
    data() {
      return {
        i2iView: "i2i",  // "canvas": 🧱 Canvas instead of the picture and its mode
        i2iChar: "",  // 🕺 Swap a character: "swap" (this person in that picture) or "pose" (copy a pose), else ""
        i2iMix: false,  // 🧩 Combine → Mix two pictures: Edit with words' two-picture recipes, shown under Combine
        hf: { part: "hands", model: "", amount: 0.5, shape: false, prompt: HAND_PROMPT, boxes: [], picks: [], for: "", busy: false, draw: false, drag: null },  // 🖐 Fix hands (🦶 feet, 🦵 limbs)
        det: { how: "ztile", size: 1, amount: "medium", prompt: DETAIL_PROMPT, dl: false, loras: [] },  // 🔍 Add detail (loras: your own, for its engine)
        i2iOwnLora: { detail: "", swap: "" },  // 🧬 a LoRA for an edit model, picked in Add detail / Face swap to use with ✨ Edit with words
        cnv: { w: 0, h: 0, fx: 0, fy: 0, side: 0, strength: 0.6, busy: false, undo: 0, msg: "", engine: CanvasLogic.loadEngine(), magnet: true },
      };
    },
    watch: {
      tab(t) { if (t === "i2i" && this.i2iView === "canvas") this.$nextTick(() => this.cnvDraw()); },
      i2iView(v) { if (v === "canvas") this.$nextTick(() => this.cnvDraw()); },
    },
    mounted() {
      window.addEventListener("resize", () => { if (this.tab === "i2i" && this.i2iView === "canvas") this.cnvDraw(); });
    },
    computed: {
      I2I_GROUPS: () => I2I_GROUPS,
      CHAR_SWAP: () => CHAR_SWAP,
      DetailLogic: () => DetailLogic,
      HAND_PROMPT: () => HAND_PROMPT,
      HF_PARTS: () => PARTS,
      cnvSides: () => CanvasLogic.SIDES,
      cnvWhat() {  // what ✨ Fill will do with the frame where it is
        const c = this.cnv;
        if (!c.w) return "new";
        const o = CanvasLogic.overlap(c.w, c.h, c.fx, c.fy, c.side);
        return o <= 0.001 ? "away" : o >= 0.999 ? "redraw" : "extend";
      },
    },
    methods: {
      hfPart() { return PARTS.find((x) => x.id === this.hf.part) || PARTS[0]; },
      hfPickPart(id) {  // 🖐 / 🦶 / 🦵: its own prompt (unless you wrote your own) and its own boxes
        const was = this.hf.part;
        if (was === id) return;
        if (!this.hf.prompt || this.hf.prompt === PART_PROMPT[was]) this.hf.prompt = PART_PROMPT[id];
        Object.assign(this.hf, { part: id, boxes: [], picks: [], for: "", draw: id === "limbs" && !!this.form.init_image });
      },
      hfReset() { this.hf.prompt = PART_PROMPT[this.hf.part] || HAND_PROMPT; },
      hfModels() {  // 🖐 the models that can redraw a hand here (as Chain's Fix hands step): FLUX.2 Klein first
        const list = this.flowModels ? this.flowModels("handfix") : [];
        // the newer edit models first (they're told what to fix): FLUX.2 Klein 9B (best), Klein 4B, FLUX 3 Klein,
        // Qwen-Image 2.1 Edit; then the ones that redraw over the old hand (Z-Image, ERNIE, FLUX.1)
        const rank = (m) => (m.id === "flux2_klein9b_mlx_q4" && m.cached !== false ? 4 : String(m.id).startsWith("flux2_klein") ? 3
          : String(m.id).startsWith("flux3_klein") ? 2 : m.family === "qwen21" ? 1 : 0);
        return list.slice().sort((a, b) => rank(b) - rank(a));
      },
      hfModel() {
        const list = this.hfModels();
        return list.find((m) => m.id === this.hf.model) || list[0] || null;
      },
      async hfRun() {
        const f = this.form, m = this.hfModel();
        const pt = this.hfPart();
        if (!f.init_image) return (this.error = `Add the picture whose ${pt.id === "limbs" ? "arms and legs" : pt.many} to fix (1 · Picture).`);
        if (!m) return (this.error = `${pt.icon} Fix ${pt.label.toLowerCase()} needs FLUX.2 Klein (best), Qwen-Image 2.1, or Z-Image, ERNIE or FLUX.1: download one in Models.`);
        this.error = "";
        const h = this.hf, mine = h.for === f.init_image && h.boxes.length;
        const boxes = mine ? h.picks.map((i) => h.boxes[i]).filter(Boolean) : null;
        if (mine && !boxes.length) return (this.error = `Pick at least one ${pt.one} on the picture (click its box), or draw a box round it.`);
        if (pt.id === "limbs" && !boxes) return (this.error = "🦵 Draw a box round the fused, extra or missing arms or legs first (✚ Draw a box), with a little room around them.");
        return this.runJob("face_redraw", { path: f.init_image, model: m.id, target: pt.id, strength: Number(this.hf.amount) || 0.5,
                                            prompt: (this.hf.prompt || "").trim(), seed: f.seed, hand_shape: pt.id === "hands" && this.hf.shape === true, ...(boxes ? { boxes } : {}) });
      },
      async hfFind() {  // 🔍 the hands in the picture, as boxes to pick (all picked to start)
        const f = this.form, h = this.hf;
        if (!f.init_image || h.busy) return;
        h.busy = true;
        try {
          const pt = this.hfPart();
          const r = await this.runJob("find_hands", { path: f.init_image, what: pt.id === "feet" ? "feet" : "hands" });
          if (r) Object.assign(h, { boxes: r.boxes || [], picks: (r.boxes || []).map((_, i) => i), for: f.init_image });
          const n = r && r.boxes ? r.boxes.length : 0;
          this.status = n ? `${pt.icon} ${n} ${n === 1 ? pt.one : pt.many} found: click a box to leave that ${pt.one}, or ✚ draw a box round one it missed`
            : `${pt.icon} No ${pt.many} found: ✚ draw a box round each ${pt.one} to fix`;
        } finally { h.busy = false; }
      },
      hfToggle(i) {
        const p = this.hf.picks, k = p.indexOf(i);
        if (k >= 0) p.splice(k, 1); else p.push(i);
      },
      hfDown(e) {  // ✚ drawing a box round a hand the finder missed (0..1 of the picture)
        if (!this.hf.draw) return;
        const r = e.currentTarget.getBoundingClientRect();
        const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
        this.hf.drag = { x0: x, y0: y, x1: x, y1: y, r };
        e.currentTarget.setPointerCapture?.(e.pointerId);
      },
      hfMove(e) {
        const d = this.hf.drag;
        if (!d) return;
        d.x1 = Math.max(0, Math.min(1, (e.clientX - d.r.left) / d.r.width));
        d.y1 = Math.max(0, Math.min(1, (e.clientY - d.r.top) / d.r.height));
      },
      hfUp() {
        const d = this.hf.drag, h = this.hf;
        h.drag = null;
        if (!d) return;
        const b = [Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)].map((v) => Math.round(v * 10000) / 10000);
        if (b[2] - b[0] < 0.02 || b[3] - b[1] < 0.02) return;  // (a click, not a box)
        if (h.for !== this.form.init_image) Object.assign(h, { boxes: [], picks: [], for: this.form.init_image });
        h.boxes.push(b);
        h.picks.push(h.boxes.length - 1);
        h.draw = false;
      },
      hfBoxStyle(b) {
        return { left: b[0] * 100 + "%", top: b[1] * 100 + "%", width: (b[2] - b[0]) * 100 + "%", height: (b[3] - b[1]) * 100 + "%" };
      },
      detTileType() {  // the Tile ControlNet for the model at the top (SD 1.5's own; SDXL: TTPlanet's, or Union's)
        return DetailLogic.tileFor(this.controlTypes, this.family);
      },
      detHasTTPlanet() { return (this.controlTypes || []).some((t) => /ttplanet/i.test(t.id)); },
      async detGetTTPlanet() {
        const f = DetailLogic.TTPLANET;
        this.det.dl = true;
        this.status = `⤓ Downloading TTPlanet's SDXL Tile Realistic (${f.gb} GB, once)…`;
        try {
          await call("link_install", { url: f.url, name: f.name, directory: f.directory });
          this.controlTypes = await call("control_types").catch(() => this.controlTypes);
          this.status = this.detHasTTPlanet() ? "🧱 TTPlanet's Tile is in: 🧱 Tile uses it with SDXL models." : "Downloaded, but it isn't in the ControlNet list yet: see Settings → ControlNets.";
        } catch (e) { this.error = "TTPlanet's Tile: " + (e.message || e); }
        this.det.dl = false;
      },
      detFastReady() {
        const m = (this.models || []).find((x) => x.id === "zimage_turbo_mlx_q4");
        return !m || this.isInstalled(m);
      },
      async detRun() {  // 🔍 Add detail: ⚡ Fast (Z-Image Turbo, tile by tile) or 🧱 Tile (your SD model + Tile ControlNet)
        const f = this.form, d = this.det;
        if (!f.init_image) return (this.error = "Add the picture to add detail to (1 · Picture).");
        if (!String(d.prompt || "").trim()) d.prompt = DETAIL_PROMPT;
        this.error = "";
        if (d.how === "tile" && !["sd15", "sdxl"].includes(this.family)) {  // (no SD model at the top: Z-Image does it)
          d.how = "fast";
          this.status = "🔍 The model at the top isn't SD 1.5 / SDXL, so ⚡ Z-Image adds the detail (pick an SD model for 🧱 Tile).";
        }
        if (d.how === "fluxup" && this.sys && this.sys.ram_gb && this.sys.ram_gb < DetailLogic.FLUXUP_RAM)
          return (this.error = `🔷 The FLUX.1 upscaler needs FLUX.1 Dev, which needs a ${DetailLogic.FLUXUP_RAM} GB Mac: use 🧱 Tile or ⚡ Z-Image here.`);
        if (d.how !== "tile") {
          const [cmd, args] = DetailLogic.fastJob(d, f.init_image, f.seed);
          const mine = this.detLorasFor();
          if (mine.length) args.loras = mine;
          return this.runJob(cmd, args);
        }
        if (!["sd15", "sdxl"].includes(this.family))
          return (this.error = "🧱 Tile uses an SD 1.5 or SDXL model: pick one in the model list at the top (the one that made the picture is best), or use ⚡ Fast.");
        const t = this.detTileType();
        if (!t) return (this.error = "There's no Tile ControlNet for this model yet: use ⚡ Fast, or pick an SD 1.5 model.");
        const size = await new Promise((ok) => { const im = new Image(); im.onload = () => ok([im.naturalWidth, im.naturalHeight]); im.onerror = () => ok([1024, 1024]); im.src = this.fileUrl(f.init_image); });
        const ts = DetailLogic.tileSettings(d, this.sys && this.sys.ram_gb), k = ts.side / Math.max(...size);
        const r8 = (v) => Math.max(256, Math.round((v * Math.min(1, k)) / 8) * 8);
        const args = JSON.parse(JSON.stringify(f));
        delete args.cc; delete args.hires; delete args.outpaint; delete args.inpaint;
        this.cleanExtras(args);
        args.loras = this.detLorasFor();  // (the card's own LoRAs, not Image to image's list)
        Object.assign(args, { i2i_mode: "change", fast: false, prompt: d.prompt, init_image: f.init_image, control_image: f.init_image,
                              control: { ...ts.control, type: t.id }, strength: ts.strength, steps: ts.steps, use_init_size: false,
                              width: r8(size[0]), height: r8(size[1]) });
        this.status = `🧱 Tile at ${args.width}×${args.height} (other models step aside so it doesn't swap)`;
        const res = await this.runJob("generate", args);
        if (res) this.models = await call("list_models");
        return res;
      },
      i2iGroup() {
        if (this.i2iView === "canvas") return "canvas";
        if (this.isHeadSwap()) return "faces";  // 🧑 Head swap is Edit with words' recipe, shown under Face & head swap
        if (this.isCharSwap()) return "people";  // 🕺 Swap a character: Edit with words' character recipes, made simple
        if (this.isCombineEdit()) return "combine";  // 👗 Try on clothes / 🧩 Mix two pictures: Edit with words' recipes too
        const g = I2I_GROUPS.find((x) => x.modes.includes(this.form.i2i_mode));
        return g ? g.id : "edit";
      },
      inI2iGroup(mode) {
        const g = I2I_GROUPS.find((x) => x.id === this.i2iGroup());
        return !!g && g.modes.includes(mode);
      },
      isCharSwap() { return this.form.i2i_mode === "edit" && !!this.i2iChar && !this.i2iMix; },
      charMethods() { return (CHAR_SWAP[this.i2iChar] || { methods: [] }).methods; },
      charMethodWhy(m) {  // why a way can't be used on this Mac (MiniMax-H3 not downloaded), else ""
        if (m.h3 && !this.editModelH3()) return "MiniMax-H3-Image isn't on this Mac yet (📦 Models)";
        if (m.k9 && !this.editModel9()) return "needs FLUX.2 Klein 9B (📦 Models)";
        if (m.qk && !(this.editModelQwen() && this.editModelQwen().cached) && !this.editModelsKrea().some((x) => x.cached))
          return "needs Qwen-Image 2.1 or Krea 2 (📦 Models)";
        return "";
      },
      pickCharSwap(kind) {  // 🕺 the card, or one of its two jobs: the way you used last for it (else the first that can run)
        this.i2iView = "i2i";
        if (this.isHeadSwap()) this.pickEditRecipe("head_swap");
        this.i2iMix = false;
        this.setI2iMode("edit");
        this.i2iChar = CHAR_SWAP[kind] ? kind : "swap";
        let saved = null;
        try { saved = JSON.parse(localStorage.getItem("protoart.charMethod2." + this.i2iChar)); } catch (e) { saved = null; }
        const ms = this.charMethods();
        const m = ms.find((x) => x.id === saved && !this.charMethodWhy(x)) || ms.find((x) => !this.charMethodWhy(x)) || ms[0];
        if (CHAR_SWAP.kindOf(this.form.edit_recipe) !== this.i2iChar) this.pickCharMethod(m.id);
        else this.charWords();
      },
      charWords() {  // the recipe's own words in the prompt when it's empty (a recipe kept from before had lost them)
        const r = this.editRecipe(), f = this.form;
        if (r && r.prompt && !(f.prompt || "").trim() && typeof tfStartPrompt === "function") { f.prompt = tfStartPrompt(r, f.tf.words); f.recipe_prompt = f.prompt; }
      },
      pickCharMethod(id) {
        if (this.form.edit_recipe !== id) this.pickEditRecipe(id);  // (picking the same recipe again would take it off)
        this.charWords();
        try { localStorage.setItem("protoart.charMethod2." + this.i2iChar, JSON.stringify(id)); } catch (e) { /* (only remembered) */ }
      },
      leaveCharSwap() {  // going to another group or mode: its recipe comes off
        const k = CHAR_SWAP.kindOf(this.form.edit_recipe);
        this.i2iChar = "";
        if (k) this.pickEditRecipe(this.form.edit_recipe);
      },
      charSwapPictures() {  // ⇄ Picture 1 and Picture 2 change places (dropped the wrong way round)
        const f = this.form, refs = [...(f.edit_refs || [])], a = f.init_image, b = refs[0];
        if (!a && !b) return;
        f.init_image = b || "";
        if (a) refs[0] = a; else refs.shift();
        f.edit_refs = refs;
      },
      isHeadSwap() { return this.form.i2i_mode === "edit" && this.form.edit_recipe === "head_swap"; },
      isCombineEdit() { return this.form.i2i_mode === "edit" && (this.i2iMix || this.form.edit_recipe === "tf_outfit"); },
      isTryOn() { return this.form.i2i_mode === "edit" && this.form.edit_recipe === "tf_outfit"; },
      leaveCombineEdit() {  // going to another mode or group: 👗 Try on clothes comes off, 🧩 Mix two pictures is left
        this.i2iMix = false;
        if (this.form.edit_recipe === "tf_outfit") this.pickEditRecipe("tf_outfit");
      },
      pickTryOn() {  // 👗 Try on clothes (Combine): Edit with words with 👗 Change outfit (a top, trousers, shoes, a hat or bag)
        this.i2iView = "i2i";
        this.i2iMix = false;
        if (this.isCharSwap()) this.leaveCharSwap();
        this.setI2iMode("edit");
        if (this.form.edit_recipe !== "tf_outfit") this.pickEditRecipe("tf_outfit");
        this.$nextTick(() => document.querySelector(".recipe-card")?.scrollIntoView({ behavior: "smooth", block: "start" }));
      },
      pickMix() {  // 🧩 Mix two pictures (Combine): Edit with words' two-picture recipes (🧩 Two pictures → one), opened
        this.i2iView = "i2i";
        if (this.isCharSwap()) this.leaveCharSwap();
        if (this.form.edit_recipe === "tf_outfit") this.pickEditRecipe("tf_outfit");
        this.setI2iMode("edit");
        this.i2iMix = true;
        if (this.i2iShut("pair2")) this.i2iFoldToggle("pair2");
        this.$nextTick(() => document.querySelector(".pair2-head")?.scrollIntoView({ behavior: "smooth", block: "start" }));
      },
      pickHeadSwap() {  // 🧑 Head swap: ✨ Edit with words with the BFS Head swap recipe (Picture 2: the head to put in)
        this.i2iView = "i2i";
        if (this.isCharSwap()) this.leaveCharSwap();
        this.setI2iMode("edit");
        if (this.form.edit_recipe !== "head_swap") this.pickEditRecipe("head_swap");
      },
      pickI2iGroup(g) {
        if (g.id === "canvas") return this.openCanvas();  // 🧱 its own view, not a mode
        if (g.id === this.i2iGroup() && this.i2iView !== "canvas") return;
        if (this.isHeadSwap() && g.id !== "faces") this.pickEditRecipe("head_swap");  // (leaving it: the recipe comes off)
        if (this.isCombineEdit() && g.id !== "combine") this.leaveCombineEdit();
        if (g.id === "people") return this.pickCharSwap(this.i2iChar || "swap");
        if (this.isCharSwap()) this.leaveCharSwap();
        this.i2iView = "i2i";
        this.setI2iMode(g.modes[0]);
      },
      // 🧬 Your own LoRAs in 🔍 Add detail: the ones made for the model its "How" runs on (Z-Image, FLUX.1, or your SD model)
      detEngineFamily() { return { ztile: "zimage", fast: "zimage", fluxup: "flux" }[this.det.how] || this.family; },
      detLoraChoices() {
        const fam = this.detEngineFamily(), have = new Set((this.det.loras || []).map((l) => l.name));
        const list = (this.loras || []).filter((l) => l.family === fam && !have.has(l.name) && !(this.hideNsfw && l.nsfw) && !(this.opts.hide_people && l.people));
        return [...list.filter((l) => this.isDetailLora(l.name)), ...list.filter((l) => !this.isDetailLora(l.name))];
      },
      detLoraAdd(name) {
        if (!name) return;
        const l = (this.loras || []).find((x) => x.name === name);
        this.det.loras = [...(this.det.loras || []), { name, weight: this.loraDefaultWeight(name) ?? ((l && (l.strength || l.weight)) || 0.8) }];
      },
      detLorasFor() {  // the card's LoRAs that fit the chosen engine, for the job
        const fam = this.detEngineFamily();
        return (this.det.loras || []).filter((l) => l.on !== false && (this.loras || []).some((x) => x.name === l.name && x.family === fam))
          .map((l) => ({ name: l.name, weight: Number(l.weight) }));
      },
      detLorasOff() {  // ones you added that don't fit the engine picked now (kept, not used)
        const fam = this.detEngineFamily();
        return (this.det.loras || []).filter((l) => !(this.loras || []).some((x) => x.name === l.name && x.family === fam));
      },
      // 🧬 A LoRA for an edit model (FLUX.2 Klein, Qwen-Image 2.1, FLUX 3, MOSS, MiniMax-H3, Krea 2), as client workflows
      // use them for detail or face swaps: run through ✨ Edit with words, with the edit model of its type
      ownEditLoras() {
        const fams = ["flux2", "qwen21", "flux3", "moss", "h3", "krea2"];
        return (this.loras || []).filter((l) => fams.includes(l.family) && !(this.hideNsfw && l.nsfw) && !(this.opts.hide_people && l.people));
      },
      editModelForLora(l) {  // the edit model of the LoRA's type that's on this Mac, or ""
        const have = (id) => { const m = (this.models || []).find((x) => x.id === id); return m && this.isInstalled(m) ? id : ""; };
        if (l.family === "flux2") return (/9b/i.test(l.name) && have("flux2_klein9b_mlx_q4")) || have("flux2_klein_mlx_q4") || have("flux2_klein9b_mlx_q4");
        if (l.family === "qwen21") return have("qwen21_turbo_mlx_q4");
        if (l.family === "flux3") return have("flux3_klein_mlx_q4");
        if (l.family === "moss") return have("moss_mlx");
        if (l.family === "h3") return have("h3_image");
        if (l.family === "krea2") return KREA2_EDIT_IDS.map(have).find(Boolean) || "";
        return "";
      },
      async i2iLoraToEdit(kind) {  // 🔍 detail or 🔁 face swap with your own edit LoRA: set ✨ Edit with words up, you press ✨ Edit
        const name = this.i2iOwnLora[kind], l = (this.loras || []).find((x) => x.name === name), f = this.form;
        if (!l) return (this.error = "Pick your LoRA first.");
        const model = this.editModelForLora(l);
        if (!model) return (this.error = `${name} is a ${l.family_name || l.family} LoRA: download that model in 📦 Models to use it here.`);
        const face = f.swap && f.swap.face;
        if (kind === "swap") {
          if (!face) return (this.error = "Add the photo of the face to use first (Face to use).");
          if (!loadJSON("protoart.swapConsent", false)) {
            const yes = await this.confirmAsk("Face swap: before you start",
              "Only swap faces of people who have given you permission, never public figures, and never to deceive or harm anyone. Every result is checked: explicit results aren't saved."
              + "\n\nBy pressing I agree, you confirm you'll use it this way. You won't be asked again.", "I agree");
            if (!yes) return (this.status = "Face swap not started.");
            saveJSON("protoart.swapConsent", true);
          }
        }
        this.pickI2iMode("edit");
        if (f.edit_recipe) this.pickEditRecipe(f.edit_recipe);  // (no recipe: your own words)
        f.edit_model = model;
        f.edit_loras = [{ name, weight: this.loraDefaultWeight(name) ?? ((l.strength || l.weight) || 1.0) }];
        if (kind === "swap") {
          f.edit_refs = [face];
          f.prompt = "Replace the face of the person in picture 1 with the face of the person in picture 2. Keep picture 1's hair, head shape, pose, expression, skin tone, lighting and background exactly the same.";
        } else {
          f.prompt = "Add fine, sharp, realistic detail and texture to the whole picture. Keep everything else exactly the same: the people, faces, colours, light and composition.";
        }
        this.status = `✨ Edit with words is set up with ${name} on ${(this.models.find((m) => m.id === model) || {}).label || model}: check the words, then press ✨ Edit`;
      },
      pickI2iMode(m) {
        this.i2iView = "i2i";
        if (this.isHeadSwap() && m !== "edit") this.pickEditRecipe("head_swap");
        if (this.isCombineEdit()) this.leaveCombineEdit();
        if (this.isCharSwap()) this.leaveCharSwap();
        this.setI2iMode(m);
      },

      // ------------------------------------------------------------------ 🧱 Canvas
      cnvEngines() {  // the fill choices this Mac has (the fast one: the model picked at the top, when it starts from a picture)
        const fast = this.expandFastModel();
        return [
          { id: "klein", label: "✨ FLUX.2 Klein", tip: "FLUX.2 Klein 4B with its outpaint LoRA: continues any picture, on any Mac (the quickest good choice)" },
          fast && { id: "fast", label: "⚡ " + fast.label.split(" · ")[0], tip: fast.label + " (the model at the top) draws the frame from your prompt" },
          this.editModelH3() && { id: "h3", label: "🧠 MiniMax-H3", tip: "MiniMax-H3-Image: the most careful, the slowest (minutes per fill on 8 GB Macs)" },
          { id: "sd", label: "🎨 SD / SDXL", tip: "Inpainting with an SD 1.5 or SDXL model (your LoRAs, an inpainting model when you have one)" },
        ].filter(Boolean);
      },
      cnvSetEngine(id) {
        this.cnv.engine = id;
        try { localStorage.setItem("protoart.canvasEngine", JSON.stringify(id)); } catch (e) { /* (only remembered) */ }
      },
      cnvEngine() {  // the chosen one, if this Mac still has it (else FLUX.2 Klein)
        return this.cnvEngines().some((e) => e.id === this.cnv.engine) ? this.cnv.engine : "klein";
      },
      async openCanvas() {
        this.i2iView = "canvas";
        if (!this._cvBoard) await this.cnvStart(this.form.init_image);
        this.$nextTick(() => this.cnvDraw());
      },
      async cnvStart(path) {
        const side = this.cnv.side || CanvasLogic.side(this.family);
        const board = document.createElement("canvas");
        let w = 0, h = 0;
        if (path) {
          const im = await this.cnvLoad(path);
          if (im) {
            w = im.width; h = im.height;
            const k = Math.min(1, 2048 / Math.max(w, h));  // (a very big photo is worked on at 2048 at most)
            w = CanvasLogic.snap(w * k); h = CanvasLogic.snap(h * k);
            board.width = w; board.height = h;
            board.getContext("2d").drawImage(im, 0, 0, w, h);
          }
        }
        this._cvBoard = w ? board : null;
        this._cvUndo = [];
        Object.assign(this.cnv, { w, h, side, undo: 0, msg: "", ...CanvasLogic.startFrame(w, h, side) });
        this.cnvDraw();
      },
      async cnvLoad(path) {  // (read as bytes, not a file:// address: a picture from a file:// address would lock the canvas)
        try {
          return await createImageBitmap(new Blob([await this.readImageBytes(path)]));
        } catch (e) {
          return null;
        }
      },
      cnvSetSide(s) {
        const c = this.cnv, mid = [c.fx + c.side / 2, c.fy + c.side / 2];
        c.side = s;
        c.fx = CanvasLogic.snap(mid[0] - s / 2);
        c.fy = CanvasLogic.snap(mid[1] - s / 2);
        this._cvView = null;
        this.cnvDraw();
      },
      cnvDraw() {
        const cv = this.$refs.cnvView;
        if (!cv) return;
        const c = this.cnv, wrap = cv.parentElement;
        const vb = this._cvDrag ? this._cvView : CanvasLogic.bounds(c.w, c.h, c.fx, c.fy, c.side);
        this._cvView = vb;
        const bw = vb.x1 - vb.x0, bh = vb.y1 - vb.y0;
        const W = Math.max(200, wrap.clientWidth || 600), H = Math.min(620, Math.max(260, W * bh / bw));
        const k = Math.min(W / bw, H / bh);
        const dpr = window.devicePixelRatio || 1;
        cv.width = Math.round(bw * k * dpr); cv.height = Math.round(bh * k * dpr);
        cv.style.width = `${Math.round(bw * k)}px`; cv.style.height = `${Math.round(bh * k)}px`;
        this._cvK = k;
        const g = cv.getContext("2d");
        g.setTransform(dpr * k, 0, 0, dpr * k, -vb.x0 * dpr * k, -vb.y0 * dpr * k);
        g.clearRect(vb.x0, vb.y0, bw, bh);
        if (this._cvBoard) {
          g.fillStyle = "rgba(0,0,0,.35)";
          g.fillRect(0, 0, c.w, c.h);
          g.drawImage(this._cvBoard, 0, 0);
        }
        g.lineWidth = 3 / k;
        g.setLineDash([10 / k, 6 / k]);
        g.strokeStyle = "#f0961e";
        g.strokeRect(c.fx, c.fy, c.side, c.side);
        g.setLineDash([]);
        g.fillStyle = "rgba(240,150,30,.10)";
        g.fillRect(c.fx, c.fy, c.side, c.side);
      },
      cnvDown(e) {
        if (this.cnv.busy) return;
        const c = this.cnv, k = this._cvK || 1, r = e.currentTarget.getBoundingClientRect(), vb = this._cvView;
        const x = vb.x0 + (e.clientX - r.left) / k, y = vb.y0 + (e.clientY - r.top) / k;
        // pressing outside the frame moves it there (centred); inside, it's dragged from where you hold it
        if (x < c.fx || y < c.fy || x > c.fx + c.side || y > c.fy + c.side) {
          c.fx = CanvasLogic.snap(x - c.side / 2); c.fy = CanvasLogic.snap(y - c.side / 2);
          this.cnvMagnet();
        }
        this._cvDrag = { x, y, fx: c.fx, fy: c.fy };
        e.currentTarget.setPointerCapture?.(e.pointerId);
        this.cnvDraw();
      },
      cnvMove(e) {
        const d = this._cvDrag;
        if (!d) return;
        const c = this.cnv, k = this._cvK || 1, r = e.currentTarget.getBoundingClientRect(), vb = this._cvView;
        const x = vb.x0 + (e.clientX - r.left) / k, y = vb.y0 + (e.clientY - r.top) / k;
        // (kept touching the board or right next to it: a frame far out in the empty would only make a separate picture)
        c.fx = Math.max(-c.side, Math.min(c.w || 0, CanvasLogic.snap(d.fx + x - d.x)));
        c.fy = Math.max(-c.side, Math.min(c.h || 0, CanvasLogic.snap(d.fy + y - d.y)));
        this.cnvMagnet();
        this.cnvDraw();
      },
      cnvMagnet() {  // 🧲 (on by default; the Snap switch turns it off)
        const c = this.cnv;
        if (c.magnet) Object.assign(c, CanvasLogic.magnet(c.w, c.h, c.fx, c.fy, c.side));
      },
      cnvUp() {
        this._cvDrag = null;
        this.cnvDraw();
      },
      cnvNudge(dx, dy) {
        const c = this.cnv, step = c.side / 4;
        c.fx = CanvasLogic.snap(c.fx + dx * step); c.fy = CanvasLogic.snap(c.fy + dy * step);
        this.cnvMagnet();
        this.cnvDraw();
      },
      async cnvFill() {
        const c = this.cnv, f = this.form;
        if (c.busy) return;
        if (!(f.prompt || "").trim()) return (this.error = "Describe what to draw in the frame first (the prompt above ✨ Fill).");
        if (this.cnvWhat === "away") return (this.error = "Move the frame so it touches the picture (or ↺ Start over for a new one).");
        const engine = this.cnvEngine();
        if (engine === "sd" && !["sd15", "sdxl"].includes(this.family)) {  // 🎨 fills with SD 1.5 / SDXL (and their inpainting models)
          const sd = this.models.find((m) => m.family === "sdxl" && m.cached !== false) || this.models.find((m) => m.family === "sd15");
          if (!sd) return (this.error = "The canvas draws with an SD 1.5 or SDXL model: download one in the Models tab.");
          this.selectModel(sd.id);
          this.status = `🧱 The canvas draws with SD 1.5 / SDXL models: switched to ${sd.label}.`;
        }
        this.error = "";
        c.busy = true;
        c.msg = "";
        try {
          const crop = document.createElement("canvas");
          crop.width = c.side; crop.height = c.side;
          if (this._cvBoard) crop.getContext("2d").drawImage(this._cvBoard, -c.fx, -c.fy);
          const prep = await call("canvas_prep", { data: crop.toDataURL("image/png") });
          const route = CanvasLogic.route(engine, prep.empty);
          // an empty corner or gap inside the frame (between two filled parts): Expand only continues a rectangle of
          // picture, so the empty part is filled in place instead: an Edit with words of just that part (its mask)
          const gaps = route === "expand" && prep.ragged;
          const editModel = engine === "h3" ? { edit_model: "h3_image", ...this.h3EditArgs() }
            : engine === "fast" ? { edit_model: this.expandFastModel().id } : {};
          let res;
          if (gaps) {
            res = await this.runJob("edit_words", { init_image: prep.path, mask: prep.mask, seed: f.seed, ...(engine === "h3" ? editModel : {}),
              prompt: `Fill in the blurry, unfinished area so the picture continues naturally: ${f.prompt.trim()}. Match the style, light and colours of the rest, and keep everything else exactly as it is.` });
          } else if (route === "expand") {  // ↔ the same as Image to image → Expand, on the picture part of the frame
            res = await this.runJob("edit_words", { init_image: prep.inner, prompt: f.prompt, seed: f.seed, ...editModel, outpaint: prep.pads });
          } else if (route === "edit") {  // ✨ the whole frame changed as described (Edit with words: FLUX.2 Klein or H3)
            res = await this.runJob("edit_words", { init_image: prep.path, prompt: f.prompt, seed: f.seed, ...(engine === "h3" ? editModel : {}) });
          } else if (route === "new") {  // an empty canvas: a new picture the frame's size
            const model = engine === "h3" ? "h3_image" : engine === "fast" ? this.expandFastModel().id : "flux2_klein_mlx_q4";
            res = await this.runJob("generate", { model, prompt: f.prompt, negative_prompt: "", seed: f.seed, num_images: 1,
                                                  width: c.side, height: c.side, enhance_prompt: false });
          } else {
            const args = JSON.parse(JSON.stringify(f));
            delete args.cc;
            this.cleanExtras(args);
            for (const k of ["hires", "control", "control_image", "outpaint", "inpaint", "edit_refs"]) delete args[k];
            Object.assign(args, { init_image: prep.path, mask: prep.mask, mask_blur: 4, only_masked: false,
                                  strength: prep.empty > 0 ? 1.0 : +c.strength, width: c.side, height: c.side,
                                  use_init_size: false, num_images: 1, fast: false, i2i_mode: "inpaint" });
            const im = this.inpaintModel;
            if (im && this.opts.use_inpaint_model !== false) args.model = im.id;
            res = await this.runJob("generate", args);
          }
          const rec = Array.isArray(res) ? res[res.length - 1] : res && res.path ? res : null;
          if (!rec) return;
          const [pic, paste] = await Promise.all([this.cnvLoad(rec.path), this.cnvLoad(prep.paste)]);
          if (!pic || !paste) return (this.error = "Couldn't read the new part to put it on the canvas.");
          const piece = document.createElement("canvas");
          piece.width = c.side; piece.height = c.side;
          const pg = piece.getContext("2d");
          pg.drawImage(pic, 0, 0, c.side, c.side);
          pg.globalCompositeOperation = "destination-in";
          pg.drawImage(paste, 0, 0, c.side, c.side);
          this.cnvKeepUndo();
          const gr = CanvasLogic.grow(c.w, c.h, c.fx, c.fy, c.side, c.side);
          const board = document.createElement("canvas");
          board.width = gr.w; board.height = gr.h;
          const bg = board.getContext("2d");
          if (this._cvBoard) bg.drawImage(this._cvBoard, gr.dx, gr.dy);
          bg.drawImage(piece, c.fx + gr.dx, c.fy + gr.dy);
          this._cvBoard = board;
          Object.assign(c, { w: gr.w, h: gr.h, fx: c.fx + gr.dx, fy: c.fy + gr.dy });
          c.msg = `Canvas ${gr.w}×${gr.h}: move the frame and ✨ Fill again to keep growing it.`;
        } catch (e) {
          if (!e.cancelled) this.error = e.message || String(e);
        } finally {
          c.busy = false;
          this.$nextTick(() => this.cnvDraw());
        }
      },
      cnvKeepUndo() {
        const c = this.cnv;
        this._cvUndo = (this._cvUndo || []).concat([{ board: this._cvBoard, w: c.w, h: c.h, fx: c.fx, fy: c.fy }]).slice(-UNDO);
        c.undo = this._cvUndo.length;
      },
      cnvUndo() {
        const last = (this._cvUndo || []).pop();
        if (!last) return;
        this._cvBoard = last.board;
        Object.assign(this.cnv, { w: last.w, h: last.h, fx: last.fx, fy: last.fy, undo: this._cvUndo.length, msg: "" });
        this.cnvDraw();
      },
      async cnvBytes() {
        const blob = await new Promise((ok) => this._cvBoard.toBlob(ok, "image/png"));
        return new Uint8Array(await blob.arrayBuffer());
      },
      async cnvSave(thenUse = false) {
        if (!this._cvBoard || this.cnv.busy) return null;
        const bytes = await this.cnvBytes();
        const args = { image_id: null, path: this.form.init_image || "", editor: "Canvas",
                       adjust: { width: this.cnv.w, height: this.cnv.h, prompt: this.form.prompt || "" } };
        try {
          if (!window.bee.writeAdjusted) throw new Error("No handler registered");
          args.file = await window.bee.writeAdjusted(bytes);
        } catch (e) {
          if (!/No handler registered/.test(String(e.message || e))) { this.error = e.message; return null; }
          let bin = "";
          for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
          args.data_b64 = btoa(bin);
        }
        try {
          const rec = await call("adjust_save", args);
          if (!rec) return null;
          if (thenUse) {
            await this.useAsStart(rec);
            this.i2iView = "i2i";
            this.status = "🖼 The canvas is your starting picture in Image to image.";
          } else this.status = `💾 The canvas (${this.cnv.w}×${this.cnv.h}) is in the Library.`;
          return rec;
        } catch (e) {
          this.error = e.message;
          return null;
        }
      },
      async cnvStartOver(blank = false) {
        if (this._cvUndo && this._cvUndo.length && !confirm("Start the canvas over? What's on it now is lost unless you saved it.")) return;
        await this.cnvStart(blank ? "" : this.form.init_image);
      },
    },
  };

  globalThis.DetailLogic = DetailLogic;
  globalThis.SwapPeople = SwapPeople;
  if (typeof window !== "undefined") { window.CanvasMixin = Mixin; window.CanvasLogic = CanvasLogic; window.DropLogic = DropLogic; window.I2I_GROUPS = I2I_GROUPS; window.CHAR_SWAP = CHAR_SWAP; }
  if (typeof globalThis !== "undefined") { globalThis.CanvasMixin = Mixin; globalThis.CanvasLogic = CanvasLogic; globalThis.DropLogic = DropLogic; globalThis.I2I_GROUPS = I2I_GROUPS; globalThis.CHAR_SWAP = CHAR_SWAP; }
})();
