// 🎬 Video: MiniMax-H3 clips with sound (backend/h3_video_engine.py): 🎯 Best motion (the original model) or ⚡ Fast
// draft (H3-Tiny), ⭐ Reference (your picture's subject in a new clip) or 🖼 Start from / 🏁 End on this picture
// (your picture moves; both: the motion from one to the other), and 🔍 Enlarge 2× after (make it small, enlarge it: about half the time of a big clip).
// The pure parts (VideoLogic) have no Vue in them so the tests can run them in Node.
(function () {
  const SIZES = [
    { w: 480, h: 480, group: "Square", tip: "The quickest" },
    { w: 640, h: 640, group: "Square" },
    { w: 768, h: 768, group: "Square", tip: "MiniMax-H3's own size (its short side is 768)" },
    { w: 864, h: 480, group: "Wide" },
    { w: 1024, h: 576, group: "Wide" },
    { w: 1344, h: 768, group: "Wide", tip: "MiniMax-H3's own 16:9 size" },
    { w: 480, h: 864, group: "Tall" },
    { w: 576, h: 1024, group: "Tall" },
    { w: 768, h: 1344, group: "Tall", tip: "MiniMax-H3's own 9:16 size" },
    { w: 480, h: 320, group: "Photo", tip: "A photo's 3:2 shape, small: with 🔍 Enlarge 2× it comes out 960×640" },
    { w: 672, h: 448, group: "Photo", tip: "A photo's 3:2 shape" },
    { w: 320, h: 480, group: "Photo", tip: "An upright photo's 2:3 shape, small: with 🔍 Enlarge 2× it comes out 640×960" },
    { w: 448, h: 672, group: "Photo", tip: "An upright photo's 2:3 shape" },
  ];
  const LENGTHS = [
    { s: 2, tip: "A quick test: shorter than the 5 to 15 seconds the model was made for, so it may look rougher" },
    { s: 5, tip: "The shortest length the model was made for" },
    { s: 10, tip: "" },
    { s: 15, tip: "The longest the model was made for" },
  ];
  const STEPS = 8;  // the turbo LoRA's
  const FAST_STEPS = 6;  // ⚡ H3-Tiny's few-step file
  const FAST3_STEPS = 3;  // 🚀 the full model with TaoMate's 3-step adapter

  const Logic = {
    // 🖼 Start from this picture: the size with the picture's shape (it's stretched onto the clip); of those the
    // biggest that isn't bigger than the size picked now (so a small size stays small), else the smallest.
    // fits(w, h): it fits this Mac's memory.
    matchSize(picW, picH, cur, fits = () => true) {
      if (!(picW > 0 && picH > 0)) return null;
      const r = Math.log(picW / picH), area = cur ? cur.w * cur.h : 480 * 480;
      const ok = SIZES.filter((z) => fits(z.w, z.h));
      if (!ok.length) return null;
      const off = (z) => Math.abs(Math.log(z.w / z.h) - r);
      const best = Math.min(...ok.map(off));
      const same = ok.filter((z) => off(z) - best < 0.02).sort((a, b) => a.w * a.h - b.w * b.h);
      return same.filter((z) => z.w * z.h <= area * 1.01).pop() || same[0];
    },
    SIZES, LENGTHS, STEPS, FAST_STEPS, FAST3_STEPS,
    // ⚡ a turbo / few-step LoRA by its name (backend/video_loras.py SPEED_RE, the same words)
    isSpeedLora(name) {
      const stem = String(name || "").replace(/\.[^.]+$/, "").replace(/\./g, " ");
      return /(turbo|\d+[-_ ]?steps?|steps?[-_ ]?\d+|(?<![a-z])p?dm[ae]?d(?![a-z])|distill|lightning|(?<![a-z])lcm(?![a-z])|acc[-_ ]?lora)/i.test(stem);
    },
    stepsFor(quality) { return quality === "fast" ? FAST_STEPS * 0.9 : quality === "fast3" ? FAST3_STEPS : STEPS; },
    frames(seconds) {  // pixel frames (snapped up to 17n+5, the decoder's grid) and latent frames
      let n = Math.max(1, Math.round(seconds * 24));
      while (n % 17 !== 5) n++;
      return { frames: n, latent: ((n - 5) / 17) * 5 + 2 };
    },
    rows(w, h, seconds, text = 40) {  // the packed sequence's length: what a step's time grows with
      const f = Logic.frames(seconds);
      return text + 2 * Math.round((f.frames / 24) * 40) + f.latent * (w / 32) * (h / 32);
    },
    // Minutes per step on an 8 GB M1 with the model on the drive (measured: 4.1k rows 4 min, 8.8k 8.4, 15.3k 16.4,
    // 21.8k 25.9): linear work plus attention, which grows with the square
    stepMinutes(rows) { const k = rows / 1000; return 0.95 * k + 0.012 * k * k; },
    // the biggest sizes and lengths a Mac can hold: peak memory grows with the rows (2.4 GB at 4k, 5.7 at 22k)
    maxRows(ram) { return ram >= 64 ? 120000 : ram >= 32 ? 60000 : ram >= 16 ? 32000 : 22500; },
    fits(w, h, seconds, ram) { return Logic.rows(w, h, seconds) <= Logic.maxRows(ram || 8); },
    // ⏱ minutes for a whole clip: the steps (times what this Mac has shown it takes) plus reading the prompt and
    // turning it into video (~6 min for 2 s at 480 on an 8 GB M1, growing with the pixels)
    // opts: {fast, enlarge, picture}: ⚡ H3-Tiny takes 6 steps at about the same pace (measured on the puppy clip:
    // 2.3 min a step against 2.6); 🔍 enlarging took 85 s for 124 frames of 480x320 (x2plus, 8 GB M1)
    minutes(w, h, seconds, k, ram, opts = {}) {
      const r = Logic.rows(w, h, seconds);
      // (with the 4-bit copy on the Mac's own drive: 0.85 on an 8 GB M1, from the puppy, bear and H3-Tiny clips)
      const speed = k || (ram >= 64 ? 0.11 : ram >= 32 ? 0.18 : ram >= 16 ? 0.42 : 0.85);
      const px = (w * h * Logic.frames(seconds).frames) / (480 * 480 * 56);
      const decode = 6 * px * (ram >= 16 ? 0.5 : 1);
      const enlarge = opts.enlarge ? 1.4 * (w * h * Logic.frames(seconds).frames) / (480 * 320 * 124) * (ram >= 16 ? 0.6 : 1) : 0;
      const steps = opts.fast ? FAST_STEPS * 0.9 : opts.fast3 ? FAST3_STEPS : STEPS;
      return Math.max(1, Math.round(Logic.stepMinutes(r) * speed * steps + decode + enlarge + (opts.picture ? 0.3 : 0) + 0.5));
    },
    say(min) { return min < 90 ? `${min} min` : `${(min / 60).toFixed(min < 600 ? 1 : 0)} h`; },
  };

  function load(key) { try { return JSON.parse(localStorage.getItem(key)) || null; } catch { return null; } }
  function save(key, v) { try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* private window */ } }
  const KEY = "protoart.video";

  const Mixin = {
    data() {
      const s = load(KEY) || {};
      return {
        VideoLogic: Logic,
        vidUp: { video: "", how: "seedvr2", factor: 2 },  // 🔍 Make a video bigger
        vid: { st: null, prompt: s.prompt || "", size: s.size || "480x480", seconds: s.seconds || 5, seed: "",
               recent: [], busy: false, msg: "", k: s.k || 0,
               quality: s.quality || "best", enlarge: s.enlarge === undefined ? true : !!s.enlarge,  // (the best setup on a small Mac: small, then enlarged)
               enlargeHow: s.enlargeHow === "steppe" ? "steppe" : "esrgan",  // 🔍 Real-ESRGAN after, or 🌾 Steppe-H3-Video before the decoder
               star: s.star || "", first: s.first || "", last: s.last || "", picFor: "", sizeMsg: "",
               cont: null,  // ➕ the clip this one continues (its Library record)
               // 🎬 the model: "h3" (MiniMax H3) or one of video_more's (LTX, Wan) on Macs with more memory, with its own
               // size, length and quality (so MiniMax H3's stay as they were)
               model: s.model || "h3", h3prec: ["8bit", "bf16"].includes(s.h3prec) ? s.h3prec : "4bit", h3dec: ["sol", "crisp"].includes(s.h3dec) ? s.h3dec : "", msize: s.msize || "", mseconds: +s.mseconds || 5, mquality: s.mquality === "best" ? "best" : "fast",
               mods: Array.isArray(s.mods) ? s.mods : [],  // 🧬 RefMods in this clip: [{path, name, strength, copies}]
               modList: null, modMsg: "",  // 🧬 the RefMods folder's files (refmod_list)
               loras: Array.isArray(s.loras) ? s.loras : [], loraPick: "", loraBusy: false, loraMsg: "", enhancing: false, promptUndo: null, _enhTo: null,
               // ✕ clips taken off this screen (they stay in the Library): all up to this Library id, and single ones
               hideUpTo: +s.hideUpTo || 0, hidden: Array.isArray(s.hidden) ? s.hidden : [] },  // 🎚 your MiniMax-H3 LoRAs [{name, weight}]
      };
    },
    methods: {
      // 🔍 Make a video bigger (any clip): 🌱 SeedVR2 3B / 7B frame by frame, or a Real-ESRGAN upscaler
      vidUpPickFile() { this.$refs.vidUpFile && this.$refs.vidUpFile.click(); },
      vidUpFile(e) {
        const f = e.target.files && e.target.files[0];
        e.target.value = "";
        if (f) this.vidUp.video = window.bee.pathForFile(f);
      },
      async vidUpRun() {
        const u = this.vidUp;
        if (!u.video) return;
        const factor = /^seedvr2/.test(u.how) ? 2 : u.factor;
        try {
          const rec = await this.runJob("video_upscale", { video: u.video, upscaler: u.how, factor });
          if (rec && rec.id) this.vid.recent = [rec, ...(this.vid.recent || [])];
          this.status = "🔍 The bigger video is in the Library (Videos)";
        } catch (e) { this.error = e.message; }
      },
      async openVideo() {
        this.tab = "video";
        await this.vidRefresh();
      },
      async vidRefresh() {
        try {
          this.vid.st = await call("video_status", {});
          this.vid.recent = await call("library_query", { kind: "video", limit: 24 });
        } catch (e) {
          this.vid.msg = e.message;
        }
      },
      vidSave() {
        const v = this.vid;
        save(KEY, { prompt: v.prompt, size: v.size, seconds: v.seconds, k: v.k, quality: v.quality, enlarge: v.enlarge, enlargeHow: v.enlargeHow,
                    model: v.model, h3prec: v.h3prec, h3dec: v.h3dec, msize: v.msize, mseconds: v.mseconds, mquality: v.mquality,
                    star: v.star, first: v.first, last: v.last, loras: v.loras, mods: v.mods, hideUpTo: v.hideUpTo, hidden: v.hidden.slice(-300) });
      },
      // Your clips: ✕ Clear clips / ✕ on one clip take them off this screen (like Create's ✕ Clear results); the files
      // and their Library entries stay. A clip made afterwards shows again; ↺ Show all brings the cleared ones back.
      vidShown() {
        const v = this.vid, off = new Set(v.hidden);
        return v.recent.filter((r) => r.id > v.hideUpTo && !off.has(r.id));
      },
      vidClearAll() {
        this.vidStopAll();
        this.vid.hideUpTo = Math.max(this.vid.hideUpTo, ...this.vid.recent.map((r) => +r.id || 0));
        this.vid.hidden = [];
        this.vidSave();
      },
      vidHide(r) {
        this.vidStopAll();
        if (!this.vid.hidden.includes(r.id)) this.vid.hidden.push(r.id);
        this.vidSave();
      },
      vidShowAll() { this.vid.hideUpTo = 0; this.vid.hidden = []; this.vidSave(); },
      vidStopAll() {  // (a clip playing with its sound stops before it leaves the screen)
        document.querySelectorAll(".vid-item video, .vid-item audio").forEach((m) => { try { m.pause(); } catch {} });
      },
      // 🎚 your MiniMax-H3 LoRAs (Models type MiniMax-H3): a ⚡ turbo one replaces the app's own speed-up, others go on top
      vidLoraChoices() {
        const on = new Set(this.vid.loras.map((l) => l.name));
        return (this.loras || []).filter((l) => l.family === "h3" && !on.has(l.name));
      },
      vidLoraIsSpeed(name) { return Logic.isSpeedLora(name); },
      async vidEnhance() {  // ✨ a fuller clip description for MiniMax-H3 video, by the writer picked in ✨ Enhance
        const v = this.vid, mine = (v.prompt || "").trim();
        if (!mine || v.enhancing) return;
        const again = v.promptUndo != null && v._enhTo === v.prompt;  // pressed again: another take on YOUR words
        v.enhancing = true;
        try {
          const [w, h] = String(v.size || "1024x576").split("x").map(Number);
          const res = await this.runJob("enhance_prompt", { prompt: again ? v.promptUndo : mine, width: w || 1024, height: h || 576,
                                                            family: "video", writer: this.enhanceWriter, job_tab: "video" });
          if (res && res.prompt) {
            if (!again) v.promptUndo = v.prompt;
            v.prompt = res.prompt; v._enhTo = res.prompt;
            this.vidSave();
          }
        } finally { v.enhancing = false; }
      },
      async vidLoraRefresh() {  // ↻ a LoRA just dropped in a folder (or in h3-video/loras) shows without restarting
        this.vid.loraBusy = true; this.vid.loraMsg = "";
        const before = this.vidLoraChoices().length;
        try {
          this.loras = await call("list_loras");
          const n = this.vidLoraChoices().length;
          this.vid.loraMsg = n > before ? `↻ Found ${n - before} new MiniMax-H3 LoRA${n - before === 1 ? "" : "s"}.` : `↻ Looked again: ${n} MiniMax-H3 LoRA${n === 1 ? "" : "s"} to pick from.`;
        } catch (e) { this.vid.loraMsg = e.message; }
        this.vid.loraBusy = false;
      },
      vidLoraAdd(name) {
        if (!name || this.vid.loras.some((l) => l.name === name)) return;
        this.vid.loras.push({ name, weight: 1 });
        this.vid.loraPick = "";
        this.vidSave();
      },
      vidLoraOff(i) { this.vid.loras.splice(i, 1); this.vidSave(); },
      vidQuality(q) { this.vid.quality = q; this.vidSave(); },
      // ⭐ Reference, or 🖼 Start from / 🏁 End on this picture (one or both): the model takes a reference or frames
      vidPickPic(slot) { this.vid.picFor = slot; this.$refs.vidPic && this.$refs.vidPic.click(); },
      // 🧬 RefMods: a person or a thing as a small ready-made file (MiniMax-H3 RefMods, .safetensors), named
      // <Subject 1>, <Subject 2>… in the description, in the order they're listed
      async vidModsLoad() {
        try { this.vid.modList = (await call("refmod_list")).mods; } catch (e) { this.vid.modMsg = e.message; }
      },
      vidModName(path) {
        const row = (this.vid.modList || []).find((m) => m.path === path);
        return row ? row.name : String(path || "").split("/").pop().replace(/\.safetensors$/i, "").replace(/^minimaxh3_/, "").replace(/_v\d+_refmod$|_refmod$/, "");
      },
      vidModPick() { this.$refs.vidMod && this.$refs.vidMod.click(); },
      async vidModPicked(e) {
        const files = [...((e.target && e.target.files) || (e.dataTransfer && e.dataTransfer.files) || [])];
        if (e.target && e.target.value !== undefined) e.target.value = "";
        if (!files.length) return;
        try {
          const r = await call("refmod_add", { paths: files.map((f) => window.bee.pathForFile(f)) });
          this.vid.modList = r.mods;
          this.vid.modMsg = (r.added.length ? `🧬 Added ${r.added.join(", ")}.` : "") + (r.bad.length ? ` ⚠ Not added: ${r.bad.join("; ")}.` : "");
          for (const name of r.added) {
            const row = r.mods.find((m) => m.name === name);
            if (row && !this.vid.mods.some((m) => m.path === row.path) && this.vid.mods.length < 8) this.vidModUse(row);
          }
        } catch (err) { this.vid.modMsg = "⚠ " + err.message; }
      },
      vidModUse(row) {
        if (!row || !row.ok || this.vid.mods.some((m) => m.path === row.path) || this.vid.mods.length >= 8) return;
        const cfg = row.config && typeof row.config === "string" ? (() => { try { return JSON.parse(row.config); } catch { return {}; } })() : (row.config || {});
        this.vid.mods.push({ path: row.path, name: row.name, strength: Number(cfg.retention) > 0 ? Math.min(1, +cfg.retention) : 1, copies: 1 });
        this.vidSave();
      },
      vidModRemove(i) { this.vid.mods.splice(i, 1); this.vidSave(); },
      vidModTag(i) {  // ✚ put <Subject N> in the description
        const tag = `<Subject ${i + 1}>`;
        if (!this.vid.prompt.includes(tag)) this.vid.prompt = (this.vid.prompt.trim() + " " + tag).trim();
        this.vidSave();
      },
      vidPicPicked(e) {
        const file = e.target.files && e.target.files[0];
        e.target.value = "";
        if (file && this.vid.picFor) this.vidSetPic(this.vid.picFor, window.bee.pathForFile(file));
      },
      vidDrop(slot, e) {
        const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (file && /^image\//.test(file.type || "image/")) this.vidSetPic(slot, window.bee.pathForFile(file));
      },
      vidSetPic(slot, path) {
        if (!path) return;
        this.vid[slot] = path;
        this.vid.sizeMsg = "";
        this.vidSave();
        if (slot === "first" || (slot === "last" && !this.vid.first)) this.vidMatchSize(path);
      },
      vidMatchSize(path) {  // 🖼 pick the Size with the picture's shape, by itself
        const img = new Image();
        img.onload = () => {
          if (this.vid.first !== path && this.vid.last !== path) return;
          const cur = this.vidWH(), z = Logic.matchSize(img.naturalWidth, img.naturalHeight, cur, (w, h) => this.vidFits(w, h, this.vid.seconds));
          if (!z) return;
          const shape = Math.abs(Math.log((z.w / z.h) / (img.naturalWidth / img.naturalHeight))) > 0.12 ? " (the nearest shape there is)" : "";
          if (z.w !== cur.w || z.h !== cur.h) { this.vid.size = `${z.w}x${z.h}`; this.vidSave(); }
          this.vid.sizeMsg = `Size set to ${z.w}×${z.h} to match your picture${shape}`;
        };
        img.src = this.fileUrl(path);
      },
      vidClearPic(slot) { this.vid[slot] = ""; this.vidSave(); },
      async vidAccept(on) {
        this.vid.st = await call("video_status", { accept: !!on });
      },
      vidWH() { const [w, h] = this.vid.size.split("x").map(Number); return { w, h }; },
      vidFits(w, h, s) { return Logic.fits(w, h, s, this.sys.ram_gb || 8); },
      vidPick(size) {
        this.vid.size = size;
        const { w, h } = this.vidWH();
        if (!this.vidFits(w, h, this.vid.seconds)) this.vid.seconds = Logic.LENGTHS.map((l) => l.s).filter((s) => this.vidFits(w, h, s)).pop() || 2;
        this.vidSave();
      },
      vidLength(s) { this.vid.seconds = s; this.vidSave(); },
      vidMinutes() {
        const { w, h } = this.vidWH();
        return Logic.minutes(w, h, this.vid.seconds + (this.vid.cont ? 22 / 24 : 0), this.vid.k, this.sys.ram_gb || 8,
          { fast: this.vid.quality === "fast", fast3: this.vid.quality === "fast3", enlarge: this.vid.enlarge, picture: !!(this.vid.star || this.vid.first || this.vid.last) });
      },
      vidSetupReady() {
        const m = this.vidMore();
        const pc = this.isPC && this.isPC();  // 🖥 the PC fetches the models as they load (no set-up step, no ffmpeg)
        if (m) return !!(m.fits && (m.licence !== "LTX-2 Community License" || this.vid.st.more.ltx_accepted) && (pc || m.engine !== "ltx" || this.vid.st.more.ffmpeg));
        const st = this.vid.st; return !!(st && st.accepted && (st.reader_ready || pc));
      },
      // 🎬 LTX and Wan (video_more.py): Macs with more memory
      vidModels() { return (this.vid.st && this.vid.st.more && this.vid.st.more.models) || []; },
      vidMore() {  // the picked LTX / Wan model ({id, label, fits, sizes, lengths, …}), or null for MiniMax H3
        if (this.vid.model === "h3") return null;
        return this.vidModels().find((m) => m.id === this.vid.model) || null;
      },
      vidPickModel(id) {
        const v = this.vid;
        v.model = id;
        const m = this.vidMore();
        if (m) {
          v.cont = null;  // (➕ Continue is MiniMax H3's)
          if (!m.sizes.some(([w, h]) => `${w}x${h}` === v.msize)) v.msize = `${m.sizes[0][0]}x${m.sizes[0][1]}`;
          if (!m.lengths.includes(v.mseconds)) v.mseconds = m.lengths.includes(5) ? 5 : m.lengths[0];
          if (m.engine !== "ltx") v.last = "";
        }
        this.vidSave();
      },
      vidMoreWH() { const [w, h] = (this.vid.msize || "768x512").split("x").map(Number); return { w, h }; },
      async vidAcceptLtx(on) { this.vid.st = await call("video_status", { accept_ltx: !!on }); },
      vidPickFfmpeg() { this.$refs.vidFfmpeg && this.$refs.vidFfmpeg.click(); },
      async vidFfmpegPicked(e) {
        const f = e.target.files && e.target.files[0];
        e.target.value = "";
        if (!f) return;
        const st = await call("video_status", { ffmpeg: window.bee.pathForFile(f) });
        this.vid.st = st;
        this.vid.msg = st.error || (st.more && st.more.ffmpeg ? "✓ Using " + st.more.ffmpeg : "");
      },
      vidMoreSizeName(w, h) { return w === h ? `${w}` : `${w}×${h}`; },
      // ➕ Continue a clip: the next part starts where it ends (its last ~0.9 s of motion and sound carry on), at its size
      vidCanContinue(r) { return !!(r.settings && (r.settings.latents || r.settings.pc_continue) && r.settings.enlarge_how !== "steppe"); },  // (🖥 the PC continues from the clip itself)
      vidContinue(r) {
        const s = r.settings || {};
        this.vid.cont = r;
        this.vid.size = `${s.made_width || r.width}x${s.made_height || r.height}`;
        this.vid.first = "";
        this.vid.prompt = "";
        this.vidSave();
        this.status = "➕ Describe what happens next, then 🎬 Make the next part";
        this.$nextTick(() => { const t = document.getElementById("vid-prompt"); if (t) { t.scrollIntoView({ block: "center" }); t.focus(); } });
      },
      vidContinueOff() { this.vid.cont = null; },
      vidJobs() {  // 🎬 the clips being made or waiting (Video's own jobs)
        return this.queue.filter((j) => j.cmd === "make_video" && !this.jobIsChain(j));
      },
      vidCancel() {  // ■ Cancel: the clip being made and the ones waiting (waiting ones first, so the next doesn't start)
        const jobs = this.vidJobs();
        for (const j of [...jobs].sort((a, b) => (a.state === "running" ? 1 : 0) - (b.state === "running" ? 1 : 0))) this.cancelJob(j.id);
        this.vid.msg = jobs.length ? "■ Stopping…" : "";
      },
      async makeVideo() {
        if (!this.vid.prompt.trim()) return;
        const more = this.vidMore();
        if (more) return this.makeVideoMore(more);
        const { w, h } = this.vidWH();
        this.vidSave();
        const mins = this.vidMinutes();
        if (mins > 30 && !(await this.confirmAsk(`This clip takes about ${Logic.say(mins)} on this Mac`,
          "It runs in the queue: you can keep using the app for other things, but pictures wait behind it. Shorter " +
          "or smaller clips are much quicker.", "🎬 Make it"))) return;
        this.vid.busy = true;
        this.vid.msg = "";
        try {
          const v = this.vid;
          const rec = await this.runJob("make_video", { prompt: v.prompt.trim(), width: w, height: h,
            seconds: this.isPC() ? Math.max(5, v.seconds) : v.seconds, seed: v.seed === "" ? null : +v.seed, quality: this.isPC() ? "best" : v.quality, h3_precision: v.h3prec || "4bit", h3_decoder: (this.sys.ram_gb || 0) >= 16 ? (v.h3dec || "") : "", enlarge: v.enlarge, enlarge_how: v.enlarge && v.enlargeHow === "steppe" && !v.cont && !this.isPC() ? "steppe" : undefined,
            refs: v.star ? [v.star] : [], first: v.cont ? null : (v.first || null), last: v.last || null,
            refmods: v.quality === "fast" ? [] : v.mods.map((m) => ({ path: m.path, strength: +m.strength, copies: +m.copies })),
            loras: v.quality === "fast" ? [] : v.loras.map((l) => ({ name: l.name, weight: +l.weight })),
            continue: v.cont ? { ...v.cont.settings, width: v.cont.settings.made_width || v.cont.width,
                                 height: v.cont.settings.made_height || v.cont.height } : null });
          if (rec && rec.id != null && v.cont) v.cont = rec;  // (the next ➕ continues the whole clip so far)
          if (rec && rec.id != null) {
            this.vidLearn(rec);
            this.status = "🎬 Clip done: it's below and in the Library";
            await this.vidRefresh();
          }
        } finally {
          this.vid.busy = false;
        }
      },
      async makeVideoMore(m) {  // 🎬 an LTX or Wan clip: the picture (start / end) and the words, no MiniMax H3 extras
        const v = this.vid, { w, h } = this.vidMoreWH();
        this.vidSave();
        v.busy = true;
        v.msg = "";
        try {
          const rec = await this.runJob("make_video", { model: m.id, prompt: v.prompt.trim(), width: w, height: h, seconds: v.mseconds,
            seed: v.seed === "" ? null : +v.seed, quality: v.mquality, first: v.first || null, last: m.engine === "ltx" ? (v.last || null) : null });
          if (rec && rec.id != null) {
            this.status = "🎬 Clip done: it's below and in the Library";
            await this.vidRefresh();
          }
        } finally {
          v.busy = false;
        }
      },
      vidLearn(rec) {  // remember how long this Mac really took a step, so the next estimate is closer
        const s = rec.settings || {};
        const dit = s.stages && s.stages.dit;
        const w = s.made_width || s.width, h = s.made_height || s.height;
        if (!(dit > 60) || !w) return;
        const steps = Logic.stepsFor(s.quality);
        const k = dit / 60 / steps / Logic.stepMinutes(Logic.rows(w, h, s.clip_seconds || 5));
        this.vid.k = this.vid.k ? this.vid.k * 0.6 + k * 0.4 : k;
        this.vidSave();
      },
      vidUse(r) {
        const s = r.settings || {}, v = this.vid;
        v.prompt = r.prompt || "";
        if (s.video_model && this.vidModels().some((m) => m.id === s.model)) {  // an LTX / Wan clip: back to its model
          v.model = s.model;
          v.msize = `${r.width}x${r.height}`;
          v.mseconds = s.part_seconds || v.mseconds;
          v.mquality = s.quality === "best" ? "best" : "fast";
          v.seed = r.seed ?? "";
          v.first = s.first || "";
          v.last = s.last || "";
          this.vidSave();
          return;
        }
        v.model = "h3";
        if (s.made_width || r.width) v.size = `${s.made_width || r.width}x${s.made_height || r.height}`;
        if (s.clip_seconds) v.seconds = s.clip_seconds;
        v.seed = r.seed ?? "";
        v.quality = s.quality || "best";
        v.enlarge = !!s.enlarge;
        v.star = (s.refs && s.refs[0]) || "";
        v.mods = Array.isArray(s.refmods) ? s.refmods.map((m) => ({ ...m, name: this.vidModName(m.path) })) : [];
        v.first = s.first || "";
        v.last = s.last || "";
        this.vidSave();
      },
      vidName(p) { return (p || "").split("/").pop(); },
      // the sound is its own .wav beside the .mp4: it plays along with the picture
      vidAudio(ev) { const a = ev.target.parentElement.querySelector("audio"); return a; },
      vidPlay(ev) { const a = this.vidAudio(ev); if (a) { a.currentTime = ev.target.currentTime; a.play().catch(() => {}); } },
      vidPause(ev) { const a = this.vidAudio(ev); if (a) a.pause(); },
      vidSeek(ev) { const a = this.vidAudio(ev); if (a) a.currentTime = ev.target.currentTime; },
      vidTick(ev) {
        const a = this.vidAudio(ev), v = ev.target;
        if (!a || v.paused) return;
        if (Math.abs(a.currentTime - v.currentTime) > 0.15) a.currentTime = v.currentTime;
        if (a.paused) a.play().catch(() => {});
      },
    },
  };

  if (typeof window !== "undefined") { window.VideoMixin = Mixin; window.VideoLogic = Logic; }
  if (typeof globalThis !== "undefined") { globalThis.VideoMixin = Mixin; globalThis.VideoLogic = Logic; }
})();
