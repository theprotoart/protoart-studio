// 🎬 Video: MiniMax-H3 clips with sound (backend/h3_video_engine.py). Text to video for now; your own picture as the
// first frame comes next. The pure parts (VideoLogic) have no Vue in them so the tests can run them in Node.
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
  ];
  const LENGTHS = [
    { s: 2, tip: "A quick test: shorter than the 5 to 15 seconds the model was made for, so it may look rougher" },
    { s: 5, tip: "The shortest length the model was made for" },
    { s: 10, tip: "" },
    { s: 15, tip: "The longest the model was made for" },
  ];
  const STEPS = 8;  // the turbo LoRA's

  const Logic = {
    SIZES, LENGTHS, STEPS,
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
    minutes(w, h, seconds, k, ram) {
      const r = Logic.rows(w, h, seconds);
      const speed = k || (ram >= 64 ? 0.3 : ram >= 32 ? 0.5 : ram >= 16 ? 1.2 : 2.4);
      const decode = 6 * ((w * h * Logic.frames(seconds).frames) / (480 * 480 * 56)) * (ram >= 16 ? 0.5 : 1);
      return Math.max(1, Math.round(Logic.stepMinutes(r) * speed * STEPS + decode + 0.5));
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
        vid: { st: null, prompt: s.prompt || "", size: s.size || "480x480", seconds: s.seconds || 5, seed: "",
               recent: [], busy: false, msg: "", k: s.k || 0 },
      };
    },
    methods: {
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
      vidSave() { save(KEY, { prompt: this.vid.prompt, size: this.vid.size, seconds: this.vid.seconds, k: this.vid.k }); },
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
        return Logic.minutes(w, h, this.vid.seconds, this.vid.k, this.sys.ram_gb || 8);
      },
      vidSetupReady() { const st = this.vid.st; return !!(st && st.accepted && st.reader_ready); },
      async makeVideo() {
        const { w, h } = this.vidWH();
        if (!this.vid.prompt.trim()) return;
        this.vidSave();
        const mins = this.vidMinutes();
        if (mins > 30 && !(await this.confirmAsk(`This clip takes about ${Logic.say(mins)} on this Mac`,
          "It runs in the queue: you can keep using the app for other things, but pictures wait behind it. Shorter " +
          "or smaller clips are much quicker.", "🎬 Make it"))) return;
        this.vid.busy = true;
        this.vid.msg = "";
        try {
          const rec = await this.runJob("make_video", { prompt: this.vid.prompt.trim(), width: w, height: h,
            seconds: this.vid.seconds, seed: this.vid.seed === "" ? null : +this.vid.seed });
          if (rec && rec.id != null) {
            this.vidLearn(rec);
            this.status = "🎬 Clip done: it's below and in the Library";
            await this.vidRefresh();
          }
        } finally {
          this.vid.busy = false;
        }
      },
      vidLearn(rec) {  // remember how long this Mac really took a step, so the next estimate is closer
        const s = rec.settings || {};
        const dit = s.stages && s.stages.dit;
        if (!(dit > 60) || !s.width) return;
        const k = dit / 60 / Logic.STEPS / Logic.stepMinutes(Logic.rows(s.width, s.height, s.clip_seconds || 5));
        this.vid.k = this.vid.k ? this.vid.k * 0.6 + k * 0.4 : k;
        this.vidSave();
      },
      vidUse(r) { this.vid.prompt = r.prompt || ""; if (r.width) this.vid.size = `${r.width}x${r.height}`; if (r.settings?.clip_seconds) this.vid.seconds = r.settings.clip_seconds; this.vid.seed = r.seed ?? ""; this.vidSave(); },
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
