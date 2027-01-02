// UI smoke test: opens the app's page in Chromium with a pretend backend, visits every tab (and Image to image's
// modes), and reports buttons and controls that are cut off or stick out of their panel — the kind of layout problem
// that otherwise only shows up after a build. Screenshots go to packaging/ui_smoke/out/.
//
//   node packaging/ui_smoke/smoke.js [path/to/vue.global.prod.js]
//
// Needs Playwright with Chromium (npm i -D playwright; npx playwright install chromium). Vue is taken from
// app/node_modules (or the path given). Exit code 1 when something is cut off.
const fs = require("fs");
const os = require("os");
const path = require("path");

const ROOT = path.resolve(__dirname, "..", "..");
const OUT = path.join(__dirname, "out");
const vueArg = process.argv[2] || path.join(ROOT, "app", "node_modules", "vue", "dist", "vue.global.prod.js");

// the pretend backend: answers every command with something of the right shape, so the page can start
const MOCK = `
(() => {
  const listeners = [];
  const lists = /^(list_|library_list|libraries$|queue_get|poselib_list|wildcards_list|convert_list|library_loras|control_types|.*_dirs_get$)/;
  const answers = {
    system_info: { edition: "mac", ram_gb: 8, free_disk_gb: 120, device: "mps", torch: "2.8", diffusers: "0.36", data_dir: "/Users/test/.protoartstudio" },
    list_models: [
      { id: "sd15", label: "Stable Diffusion 1.5", family: "sd15", downloaded: true, installed: true, cached: true,
        use: { use: "ok", label: "✅ OK to sell", note: "OK to use your pictures commercially.", licence: "CreativeML OpenRAIL-M" } },
      { id: "sdxl", label: "SDXL Base 1.0 · 8-bit", family: "sdxl", downloaded: true, installed: true },
      { id: "klein", label: "FLUX.2 Klein 4B · 4-bit", family: "flux2", engine: "mlx", downloaded: true, installed: true },
      { id: "zimage_turbo_mlx_q4", label: "Z-Image Turbo · 4-bit · ⚡ fast engine", family: "zimage", engine: "mlx", download_gb: 5.9, enough_ram: true },
      { id: "flux_schnell_mlx_q4", label: "FLUX.1 Schnell · 4-bit · ⚡ fast engine", family: "flux", engine: "mlx", downloaded: true, installed: true },
      { id: "krea2_turbo_mlx_mixed", label: "Krea 2 Turbo · mixed 2/4-bit · ⚡ fast engine (8 GB Macs, experimental)", family: "krea2", engine: "mlx", downloaded: true, installed: true, cached: true, enough_ram: true },
      { id: "moss_base_mlx", label: "MOSS-Image · Base (for LoRAs trained on Base)", family: "moss", engine: "mlx", downloaded: true, installed: true, cached: true, enough_ram: true, defaults: { width: 1024, height: 1024, steps: 25, cfg: 2.5, sampler: "er_sde" } },
      { id: "moss_mlx", label: "MOSS-Image · best quality (⚡ 4 steps with its mini turbo, or 50)", family: "moss", engine: "mlx", downloaded: true, installed: true, cached: true, enough_ram: true, defaults: { width: 1024, height: 1024, steps: 50, cfg: 3 } },
      { id: "kromoss_mlx", label: "Kromoss · MOSS-Image fine-tune by lodestones", family: "moss", engine: "mlx", downloaded: true, installed: true, cached: true, enough_ram: true, defaults: { width: 1024, height: 1024, steps: 50, cfg: 3, sampler: "flow_euler" } },
      { id: "qwen21_turbo_mlx_q4", label: "Qwen-Image 2.1 Turbo · 4-bit · ⚡ fast engine (non-commercial)", family: "qwen21", engine: "mlx", downloaded: true, installed: true, cached: true, enough_ram: true },
      { id: "fibo2_turbo_mlx_q4", label: "FIBO 2.0 Edit Turbo · 4-bit · ⚡ fast engine (non-commercial)", family: "fibo2", engine: "mlx", downloaded: true, installed: true, cached: true,
        use: { use: "nc", label: "🚫 Personal only", note: "Personal and research use only.", licence: "CC BY-NC 4.0 (Bria)" } },
    ],
    read_settings: {}, privacy_get: { strict: false }, main_folder_get: { path: "/Users/test/Protoart", subs: [], access: true },
    images_dir_get: { path: "/Users/test/Pictures/Protoart", access: true, default: true }, store_info: { kinds: [] }, log_tail: { text: "" },
    library_query: Array.from({ length: 60 }, (_, i) => ({ id: i + 1, path: "/tmp/p" + i + ".png", kind: i % 3 ? "generated" : "cutout",
                                                             width: 512, height: i % 2 ? 1024 : 512, prompt: "a picture " + i })),
    video_status: { accepted: false, ready: false, reader_ready: true, download_gb: 28.7, licence: "MiniMax H3 Community License", url: "#" },
    diffusionbee_info: { enabled: false, folder: "", loras: [], checkpoints: [], embeddings: [], skipped: [] },
    library_list: { rows: [], total: 0 }, queue_get: [], edit_pending: { pending: [], folder: "" },
    list_vaes: { vaes: [], folder: "" }, list_controlnets: { controlnets: [], folder: "" }, libraries_get: { offer: [], used: [], found: [] },
    lora_dirs_get: { dirs: [], default: "/Users/test/.protoartstudio/loras", families: {} }, model_dirs_get: { dirs: [] },
    chain_get: { kind: "protoart_chain", version: 1, nodes: [{ id: "n1", type: "pic", x: 30, y: 40 }, { id: "n2", type: "pic", x: 30, y: 380 },
                                                             { id: "n3", type: "edit", x: 400, y: 40, prompt: "copy the pose" }],
                 links: [{ from: "n2", to: "n3", port: "guide" }, { from: "n1", to: "n3" }] },
    embedding_dirs_get: { dirs: [], default: "/Users/test/.protoartstudio/embeddings" }, list_loras: [], export_presets_get: [], adjust_presets_get: [],
  };
  window.bee = {
    send(msg) {
      setTimeout(() => {
        let data = answers[msg.cmd];
        if (data === undefined) data = lists.test(msg.cmd) ? [] : {};
        listeners.forEach((fn) => fn({ type: "result", id: msg.id, data }));
      }, 5);
      return Promise.resolve(true);
    },
    onMessage(fn) { listeners.push(fn); setTimeout(() => fn({ type: "ready" }), 20); },
    onLog() {}, onExit() {}, restart: async () => true, forceQuit: async () => true,
    showInFolder: async () => {}, openFolder: async () => {}, readImage: async () => new Uint8Array(),
    listFonts: async () => ["Helvetica Neue", "Avenir Next", "Futura"], pathForFile: (f) => "/tmp/" + (f && f.name),
    trash: async () => [], openExternal: async () => {}, writeAdjusted: async () => "/tmp/x.png",
  };
  window.__errors = [];
  window.addEventListener("error", (e) => window.__errors.push(String(e.message)));
})();
`;

// what counts as cut off: a button or control wider than its own box (text clipped), or reaching past the edge of
// the panel / rack module it sits in
// 💬 UI_TIPS=1: every visible button / control that shows no tip when pointed at (collected into out/tips-missing.json)
const TIPS_AUDIT = `(() => {
  const out = [];
  if (!window.ProtoTips || !window.ProtoTips._find) return out;
  const vis = (e) => { const r = e.getBoundingClientRect(); const cs = getComputedStyle(e); return r.width > 2 && r.height > 2 && cs.visibility !== "hidden" && cs.display !== "none" && e.offsetParent !== null; };
  for (const e of document.querySelectorAll("button, select, input[type=range], input[type=checkbox], [role=button], summary")) {
    if (!vis(e) || e.disabled && e.tagName !== "BUTTON") continue;
    const hit = window.ProtoTips._find(e);
    if (hit && hit.text) { if (hit.node === e && !e.dataset.tip && !e.getAttribute("title")) (window.__tipSamples = window.__tipSamples || []).push(hit.text.slice(0, 140)); continue; }
    const lab = (e.tagName === "INPUT" && e.closest("label") ? e.closest("label").textContent : e.tagName === "SELECT" ? (e.options[e.selectedIndex] || {}).text || "" : e.textContent || e.getAttribute("aria-label") || "").replace(/\s+/g, " ").trim().slice(0, 70);
    out.push(e.tagName.toLowerCase() + ": " + (lab || "(no words) ." + String(e.className).split(" ")[0]));
  }
  return out;
})()`;
const TIPS_MISSING = new Map(), TIPS_SAMPLES = new Set();
const tipsAudit = async (page, where) => {
  if (!process.env.UI_TIPS) return;
  for (const t of await page.evaluate(TIPS_AUDIT)) { if (!TIPS_MISSING.has(t)) TIPS_MISSING.set(t, where); }
  for (const t of await page.evaluate(() => { const a = window.__tipSamples || []; window.__tipSamples = []; return a; })) TIPS_SAMPLES.add(where + " | " + t);
};
const CHECK = `
(() => {
  const bad = [];
  const label = (el) => (el.innerText || el.value || el.getAttribute("title") || el.tagName).trim().replace(/\\s+/g, " ").slice(0, 50);
  const visible = (el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
    return r.width > 2 && r.height > 2 && s.visibility !== "hidden" && s.display !== "none" && el.offsetParent !== null; };
  for (const el of document.querySelectorAll("button, select, .chip, label.check, input[type=range]")) {
    if (!visible(el)) continue;
    if (el.scrollWidth > el.clientWidth + 2 && getComputedStyle(el).overflow !== "visible" && el.tagName !== "SELECT")
      bad.push({ kind: "text cut off", what: label(el) });
    else if (el.tagName === "BUTTON" && el.textContent.trim()) {  // words running out of the button's box (overflow visible)
      const rg = document.createRange(); rg.selectNodeContents(el);
      const t = rg.getBoundingClientRect(), r = el.getBoundingClientRect();
      if (t.width && (t.right > r.right + 2 || t.left < r.left - 2))
        bad.push({ kind: "words out of the button", what: label(el), by: Math.round(Math.max(t.right - r.right, r.left - t.left)) + " px" });
    }
    if (el.tagName === "BUTTON")  // a word cut short inside the button ("POLYG…")
      for (const k of el.querySelectorAll("*"))
        if (getComputedStyle(k).overflow !== "visible" && k.textContent.trim()) {
          const rg = document.createRange(); rg.selectNodeContents(k);  // (scrollWidth rounds: a part of a pixel already shows "…")
          if (rg.getBoundingClientRect().width > k.getBoundingClientRect().width + 0.05) { bad.push({ kind: "text cut off", what: label(el) }); break; }
        }
    const box = el.closest(".rack-module, .card, .mod-card, .i2i-panel");
    if (box) {
      const r = el.getBoundingClientRect(), b = box.getBoundingClientRect();
      if (r.right > b.right + 2 || r.left < b.left - 2) bad.push({ kind: "sticks out of its panel", what: label(el), by: Math.round(Math.max(r.right - b.right, b.left - r.left)) + " px" });
    }
  }
  // Chain's steps (at any width, ↔ widened too): nothing reaching past the step's edges, and no two pieces of words
  // drawn over each other
  for (const node of document.querySelectorAll(".flow-node")) {
    if (!visible(node)) continue;
    const nb = node.getBoundingClientRect(), name = (node.querySelector(".fn-head span") || node).innerText.trim().slice(0, 40);
    const body = node.querySelector(".fn-body");
    if (!body) continue;
    const leaves = [];
    for (const el of body.querySelectorAll("*")) {
      if (!visible(el) || el.closest(".fn-port, .fn-resize, .flow-menu, .ctx-menu, .fn-lora-veil, .fn-lora-menu")) continue;
      const r = el.getBoundingClientRect();
      if (r.right > nb.right + 2 || r.left < nb.left - 2) {
        bad.push({ kind: "sticks out of its Chain step", what: name + " › " + label(el), by: Math.round(Math.max(r.right - nb.right, nb.left - r.left)) + " px" });
        break;
      }
      const own = [...el.childNodes].some((c) => c.nodeType === 3 && c.textContent.trim());
      if (own && !["OPTION", "SCRIPT"].includes(el.tagName)) {
        const rg = document.createRange(); rg.selectNodeContents(el);
        const clip = getComputedStyle(el).overflow !== "visible" ? el.getBoundingClientRect() : null;  // (cut short with "…": only what shows)
        for (const q0 of rg.getClientRects()) {
          const q = clip ? { left: Math.max(q0.left, clip.left), right: Math.min(q0.right, clip.right), top: Math.max(q0.top, clip.top), bottom: Math.min(q0.bottom, clip.bottom) } : q0;
          if (q.right - q.left > 1 && q.bottom - q.top > 1) leaves.push({ el, q });
        }
      }
    }
    let hit = null;
    for (let i = 0; i < leaves.length && !hit; i++)
      for (let j = i + 1; j < leaves.length; j++) {
        const a = leaves[i], b = leaves[j];
        if (a.el === b.el || a.el.contains(b.el) || b.el.contains(a.el)) continue;
        if (a.q.left < b.q.right - 2 && b.q.left < a.q.right - 2 && a.q.top < b.q.bottom - 3 && b.q.top < a.q.bottom - 3) { hit = [a, b]; break; }
      }
    if (hit) bad.push({ kind: "words drawn over each other in a Chain step", what: name + " › " + label(hit[0].el) + " / " + label(hit[1].el) + " [" + hit[0].el.textContent.trim().slice(0, 40) + " | " + hit[1].el.textContent.trim().slice(0, 30) + "]" });
  }
  const steps = [...document.querySelectorAll(".flow-node")].filter(visible).map((e) => ({ e, r: e.getBoundingClientRect() }));
  for (let i = 0; i < steps.length; i++)
    for (let j = i + 1; j < steps.length; j++) {
      const a = steps[i].r, b = steps[j].r;
      if (a.left < b.right - 2 && b.left < a.right - 2 && a.top < b.bottom - 2 && b.top < a.bottom - 2)
        bad.push({ kind: "Chain steps on top of each other", what: label(steps[i].e.querySelector(".fn-head span")) + " / " + label(steps[j].e.querySelector(".fn-head span")) });
    }
  return bad;
})()
`;

(async () => {
  const { chromium } = require("playwright");
  if (!fs.existsSync(vueArg)) { console.error("Vue not found at " + vueArg); process.exit(2); }
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "protoart-ui-"));
  fs.cpSync(path.join(ROOT, "app", "renderer"), path.join(tmp, "renderer"), { recursive: true });
  fs.mkdirSync(path.join(tmp, "node_modules", "vue", "dist"), { recursive: true });
  fs.copyFileSync(vueArg, path.join(tmp, "node_modules", "vue", "dist", "vue.global.prod.js"));
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch();
  let problems = 0;
  const looks = (process.env.UI_LOOKS || "").split(",").filter(Boolean);  // e.g. UI_LOOKS=powder:light,powder:dark
  for (const width of (process.env.UI_WIDTHS || "1440,1180").split(",").map(Number)) {
    const page = await browser.newPage({ viewport: { width, height: 900 } });
    await page.addInitScript(MOCK);
    // the patchbay switched on, so the Tools screenshot shows it (its rows of modules)
    await page.addInitScript(() => { try { localStorage.setItem("protoart.patchOn", "true"); } catch {} });
    if (looks.length) {  // screenshots in other looks (skin:theme) too
      const [skin, theme] = looks[0].split(":");
      await page.addInitScript(([k, t]) => { localStorage.setItem("protoart.skin", JSON.stringify(k)); if (t) localStorage.setItem("protoart.theme", JSON.stringify(t)); }, [skin, theme]);
    }
    page.on("console", (m) => { if (m.type() === "error") console.log(`  [console] ${m.text().split("\n").slice(0, 4).join(" | ").slice(0, 400)}`); });
    page.on("pageerror", (e) => console.log(`  [page error] ${(e.stack || e.message).split("\n").slice(0, 3).join(" | ")}`));
    await page.goto("file://" + path.join(tmp, "renderer", "index.html"));
    await page.waitForTimeout(1500);
    // the order of the tab buttons; the last four are in the top bar's More ▾ menu
    const tabs = ["home", "create", "i2i", "flow", "video", "tools", "library", "train", "models", "settings", "help"];
    const clickTab = async (i) => {
      if (i < 7) return page.evaluate((j) => { const b = document.querySelectorAll("nav > button")[j]; if (b) b.click(); return !!b; }, i);
      const more = await page.evaluate(() => { const b = document.querySelector(".nav-more"); if (b) b.click(); return !!b; });
      if (!more) return false;
      await page.waitForTimeout(150);
      return page.evaluate((j) => { const b = document.querySelectorAll(".nav-more-menu button")[j]; if (b) b.click(); return !!b; }, i - 7);
    };
    const only = process.env.UI_ONLY ? new RegExp(process.env.UI_ONLY) : null;  // e.g. UI_ONLY=chain: only those screens
    for (let ti = 0; ti < tabs.length; ti++) {
      const t = tabs[ti];
      if (only && !only.test(t)) continue;
      const ok = await clickTab(ti);
      if (!ok) {  // the previous tab broke the page (with the pretend backend's answers): start it again
        console.log(`  (the page had to be reloaded before ${t})`);
        await page.reload(); await page.waitForTimeout(1500);
        await clickTab(ti);
      }
      await page.waitForTimeout(600);
      // Image to image's modes: click each mode button (by its words)
      const views = t === "i2i" ? ["Restyle", "Change it", "Relight", "Edit with words", "Text & balloons", "Camera angle", "Fix and extend", "Add detail", "Fix hands", "Remove", "Inpaint", "Canvas", "Combine", "Mockup"]
        : t === "flow" ? [null, "Templates", "Your character, a pose", "Templates", "Make & refine", "Follow a pose", "Add a step", "+menu"] : [null];
      for (const v of views) {
        if (v === "+menu") {  // 🔗 Chain: double-click the canvas → the add-a-step menu, zoomed out a little
          await page.evaluate(() => {
            const c = document.querySelector(".flow-canvas"), r = c.getBoundingClientRect();
            const vm = [...document.querySelectorAll("*")].find((e) => e.__vue_app__)._vnode.component.proxy;
            vm.flow.zoom = 0.8;
            c.dispatchEvent(new MouseEvent("dblclick", { bubbles: true, clientX: r.left + 300, clientY: r.top + 300 }));
          });
          await page.waitForTimeout(350);
        } else if (v) {
          const found = await page.evaluate((v) => {
            const b = [...document.querySelectorAll("button")].find((x) => x.offsetParent && x.textContent.replace(/^\W+/, "").trim().startsWith(v));
            if (b) b.click();
            return !!b;
          }, v);
          if (!found) { console.log(`  (no "${v}" button)`); continue; }
          await page.waitForTimeout(350);
        }
        const name = `${width}-${t}${v ? "-" + v.toLowerCase().replace(/\W+/g, "-") : ""}`;
        await page.screenshot({ path: path.join(OUT, name + ".png"), fullPage: true });
        await tipsAudit(page, name);
        const bad = await page.evaluate(CHECK);
        if (bad.length) {
          problems += bad.length;
          console.log(`${name}: ${bad.length} problem${bad.length > 1 ? "s" : ""}`);
          for (const b of bad.slice(0, 12)) console.log(`   · ${b.kind}${b.by ? " (" + b.by + ")" : ""}: ${b.what}`);
        } else console.log(`${name}: ok`);
      }
    }
    // every Transform look and quick edit (each has its own boxes and choice buttons): open each one and check it
    const ids = await page.evaluate(() => {
      const vm = [...document.querySelectorAll("*")].find((e) => e.__vue_app__)._vnode.component.proxy;
      document.querySelectorAll("nav > button")[2].click();
      vm.form.i2i_mode = "edit";
      return (typeof vm.EDIT_RECIPES === "function" ? vm.EDIT_RECIPES() : vm.EDIT_RECIPES || []).map((r) => r.id).filter(Boolean);
    }).catch((e) => { console.log("  (looks not listed: " + e.message.slice(0, 200) + ")"); return []; });
    let lookBad = 0;
    for (const id of ids) {
      await page.evaluate((id) => { const vm = [...document.querySelectorAll("*")].find((e) => e.__vue_app__)._vnode.component.proxy; vm.pickEditRecipe(id); }, id);
      await page.waitForTimeout(120);
      const bad = await page.evaluate(CHECK);
      if (bad.length) {
        problems += bad.length; lookBad += bad.length;
        await page.screenshot({ path: path.join(OUT, `${width}-look-${id}.png`), fullPage: true });
        console.log(`${width}-look-${id}: ${bad.length} problem${bad.length > 1 ? "s" : ""}`);
        for (const b of bad.slice(0, 8)) console.log(`   · ${b.kind}${b.by ? " (" + b.by + ")" : ""}: ${b.what}`);
      }
    }
    console.log(`${width}-looks: ${ids.length} looks checked${lookBad ? "" : ", ok"}`);
    // 📚 the Library picker of a recipe's box (👗 Change outfit's Top or jacket)
    const picked = await page.evaluate(async () => {
      const vm = [...document.querySelectorAll("*")].find((e) => e.__vue_app__)._vnode.component.proxy;
      vm.pickEditRecipe("tf_outfit");
      await new Promise((ok) => setTimeout(ok, 120));
      if (!document.querySelector(".tf-lib")) return "no 📚 button";
      vm.tfFromLibrary(vm.editRecipe().slots[0]);
      await new Promise((ok) => setTimeout(ok, 200));
      const figs = [...document.querySelectorAll(".lib-picker-grid figure")].map((f) => f.getBoundingClientRect());
      for (let i = 1; i < figs.length; i++) for (let j = 0; j < i; j++) {
        const a = figs[i], b = figs[j];
        if (a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1) return "tiles overlap";
      }
      return figs.length;
    }).catch((e) => "error: " + e.message.slice(0, 200));
    const pickBad = typeof picked === "number" ? await page.evaluate(CHECK) : [];
    await page.screenshot({ path: path.join(OUT, `${width}-lib-picker.png`) });
    if (picked !== 60 || pickBad.length) {
      problems += 1 + pickBad.length;
      console.log(`${width}-lib-picker: ${picked} pictures shown`);
      for (const b of pickBad.slice(0, 8)) console.log(`   · ${b.kind}${b.by ? " (" + b.by + ")" : ""}: ${b.what}`);
    } else console.log(`${width}-lib-picker: 60 pictures, ok`);
    await page.evaluate(() => { const vm = [...document.querySelectorAll("*")].find((e) => e.__vue_app__)._vnode.component.proxy; vm.libPicker.open = false; });
    // 📋 H3 sheet designer (Camera angle) and 🎓 Train while training / after (⏯ controls, 📸 See it learn, 📋 recipes)
    for (const [name, setup] of [
      ["i2i-h3sheet", (vm) => { vm.tab = "i2i"; vm.form.i2i_mode = "camera"; vm.form.cam.turnaround = false; vm.form.cam.layout = "h3sheet";
                                vm.h3Sheet = { prompt: "x", width: 2208, height: 896, full_width: 3168, full_height: 1280, label: "Standard · 5 views", views: 5 }; }],
      ["models-add-civitai", (vm) => { vm.tab = "models"; vm.openModelsPanel("civitai"); }],
      ["flow-queue", (vm) => { vm.tab = "flow"; vm.flowTemplate("headswap", false); vm.flow.running = true; vm.flow.at = vm.flow.nodes[2].id;
                               vm.flow.pending = [];
                               for (const n of vm.flow.nodes) if (["edit", "make", "redraw"].includes(n.type)) { n.model = "klein"; n.loras = [{ name: "bfs_head_v1.1_qwen_2.1.safetensors", weight: 1 }]; }
                               vm.flowQueueAdd(); vm.flowQueueAdd();
                               const q = vm.flow.pending[0];
                               if (!q || !vm.flowQueueModels(q).includes("FLUX.2 Klein 4B")) window.__errors.push("flow-queue: no model on the queued chain: " + JSON.stringify(q && vm.flowQueueModels(q)));
                               vm.flowUi.qOpen = { [q.id]: true };
                               vm.flowQueueMove(1, -1); if (vm.flow.pending[0] === q) window.__errors.push("flow-queue: ↑ didn't move it");
                               vm.flowQueueMove(0, 1); }],
      ["flow-facebox", (vm) => { vm.tab = "flow"; vm.flowTemplate("facerepair", false); const n = vm.flow.nodes[0]; n.path = "/tmp/p1.png";
                                 n.box = { x0: 0.3, y0: 0.1, x1: 0.6, y1: 0.5 }; vm.flowBoxOpen(n); }],
      ["flow-bymodel", (vm) => { vm.tab = "flow"; vm.flow.tpl = true; vm.flow.tplCat = "bymodel"; vm.flowUi.tplModel = "h3"; }],
      ["flow-queue-light", (vm) => { vm.tab = "flow"; document.documentElement.dataset.theme = "light"; vm.flowTemplate("swapanything", false);
                                     vm.flow.nodes[2].off = true; vm.flow.running = true; vm.flow.at = vm.flow.nodes[0].id; vm.flowUi.queueFold = true;
                                     vm.flow.pending = [{ id: 1, label: "4 steps · “one”" }]; vm.form.seed = 1234; }],
      ["flow-mine-ctx", (vm) => { vm.tab = "flow"; document.documentElement.dataset.theme = "dark"; vm.flow.tpl = true; vm.flow.tplCat = "mine";
                                  vm.flow.mine = [{ name: "Night city", steps: 4, saved: 1700000000, source: "" }, { name: "Long name of a ComfyUI workflow that was opened", steps: 9, saved: 1700000000, source: "ComfyUI workflow" }];
                                  vm.flowUi.mineCtx = { c: vm.flow.mine[0], x: 120, y: 160 }; vm.flowUi.mineRename = { name: vm.flow.mine[1].name, value: "Better name" }; }],
      ["create-preview-wait", async (vm) => { vm.error = ""; vm.tab = "create"; vm.ptool = ""; vm.livePreview = null;  // the preview's place while making
                                   vm.queue = [{ id: 9101, cmd: "generate", state: "running", args: { width: 832, height: 1216, prompt: "a cat" } }];
                                   vm.progress = { job: 9101, image: 1, images: 1, step: 3, steps: 9 };
                                   await new Promise((r) => setTimeout(r, 150));
                                   if (!vm.createRunningHere) window.__errors.push("create-preview-wait: a running Create job isn't seen as running here");
                                   if (!document.querySelector(".live-wait")) window.__errors.push("create-preview-wait: no waiting frame where the preview goes");
                                   vm.livePreview = { job: 9101, image: 1, src: "data:image/gif;base64,R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw==" };
                                   await new Promise((r) => setTimeout(r, 100));
                                   if (document.querySelector(".live-wait") || !document.querySelector(".live-preview img")) window.__errors.push("create-preview-wait: the preview didn't take the frame's place");
                                   vm.livePreview = null; }],
      ["create-trigger-stays", async (vm) => { vm.error = ""; vm.tab = "create";  // a trigger word you turn on stays through a 🎲 new mix
                                   vm.form.prompt = "a portrait"; vm.loraRand.words = ["dennette_"]; vm.form.prompt += ", dennette_";
                                   vm.togglePromptWord("dennette_"); vm.togglePromptWord("dennette_");  // off, then on by hand
                                   await vm.randomLoras(true);
                                   if (!vm.inPrompt("dennette_")) window.__errors.push("create-trigger-stays: the word you turned on was taken out by a new mix: " + vm.form.prompt);
                                   vm.form.prompt = ""; vm.form.loras = []; vm.loraRand.words = []; }],
      ["stop-per-tab", async (vm) => { vm.error = ""; vm.tab = "flow";  // ■ Chain's stop leaves Create's job alone, and Create's leaves the Chain's
                                   const cj = vm.cancelJob, done = []; vm.cancelJob = (id) => done.push(id);
                                   window.__jobTab && window.__jobTab.set(7001, "create"); window.__jobTab && window.__jobTab.set(7002, "flow");
                                   vm.queue = [{ id: 7001, cmd: "generate", state: "running", args: {} }, { id: 7002, cmd: "edit_words", state: "queued", args: {} }];
                                   const isChain = vm.jobIsChain; vm.jobIsChain = (j) => j.id === 7002;
                                   vm.flowStop();
                                   if (done.includes(7001) || !done.includes(7002)) window.__errors.push("stop-per-tab: Chain's Stop cancelled " + JSON.stringify(done));
                                   vm.jobIsChain = isChain; vm.cancelJob = cj; vm.queue = []; vm.flow.stopped = false; }],
      ["queue-size-video-cancel", async (vm) => { vm.error = ""; vm.tab = "create";  // 📐 sizes in the queue; 🎬 Video's Cancel
                                   const t = (j, want) => { const got = vm.jobSize(j); if (got !== want) window.__errors.push("queue-size: " + JSON.stringify(j) + " → " + got + " (want " + want + ")"); };
                                   t({ width: 832, height: 1216 }, "832×1216 · 2:3"); t({ width: 1024, height: 1024 }, "1024×1024 · 1:1"); t({ width: 1344, height: 768 }, "1344×768 · 16:9"); t({}, "");
                                   vm.queue = [{ id: 8101, cmd: "generate", state: "running", width: 832, height: 1216, model: "x" }, { id: 8102, cmd: "make_video", state: "queued", width: 480, height: 864 }];
                                   await new Promise((r) => setTimeout(r, 120));
                                   if (!document.querySelector(".job-size")) window.__errors.push("queue-size: no size shown in the queue");
                                   const cj = vm.cancelJob, done = []; vm.cancelJob = (id) => done.push(id);
                                   vm.vidCancel();
                                   if (done.join() !== "8102") window.__errors.push("video-cancel: cancelled " + done.join());
                                   vm.cancelJob = cj; vm.queue = []; }],
      ["lib-colors", async (vm) => { vm.error = ""; vm.tab = "library";  // 🏷 colour tags: tag, see the dot, filter
                                   await new Promise((r) => setTimeout(r, 200));
                                   const asked = []; const old = window.call;
                                   window.call = async (cmd, a) => { asked.push([cmd, a]); if (cmd === "library_color") return a.ids.map((id) => ({ id, color: a.color })); return old(cmd, a); };
                                   if (!vm.lib.results.length) await vm.queryLibrary();
                                   const r0 = vm.lib.results[0]; if (!r0) return window.__errors.push("lib-colors: no pictures");
                                   await vm.setColor([r0.id], "green");
                                   if (r0.color !== "green") window.__errors.push("lib-colors: the picture didn't take the tag");
                                   await new Promise((r) => setTimeout(r, 80));
                                   if (!document.querySelector(".gallery .color-dot.c-green")) window.__errors.push("lib-colors: no colour dot on the tile");
                                   vm.lib.color = "green"; await vm.queryLibrary();
                                   const q = asked.filter((x) => x[0] === "library_query").pop();
                                   if (!q || q[1].color !== "green") window.__errors.push("lib-colors: the filter wasn't sent: " + JSON.stringify(q && q[1].color));
                                   window.call = old; vm.lib.color = ""; }],
      ["crop-window", async (vm) => { vm.error = ""; vm.tab = "i2i";  // ✂ Crop: a box, a fixed shape, saved and used in Image to image
                                   const c = document.createElement("canvas"); c.width = 640; c.height = 400; const g = c.getContext("2d"); g.fillStyle = "#4a7"; g.fillRect(0, 0, 640, 400); g.fillStyle = "#c83"; g.fillRect(200, 100, 240, 200);
                                   const url = c.toDataURL(), oldUrl = vm.fileUrl; if (!vm._crPatched) { vm.fileUrl = (p) => (p === "/tmp/cr.png" ? url : oldUrl(p)); vm._crPatched = true; }
                                   vm.form.init_image = "/tmp/cr.png";
                                   vm.pcropOpen("/tmp/cr.png", true);
                                   await new Promise((r) => setTimeout(r, 400));
                                   if (!vm.pcrop || vm.pcrop.W !== 640 || !vm.pcrop.box) return window.__errors.push("crop-window: the picture didn't load into the window");
                                   vm.pcropSetRatio("1:1");
                                   if (Math.abs(vm.pcrop.box.w - vm.pcrop.box.h) > 0.5 || Math.round(vm.pcrop.box.h) !== 400) window.__errors.push("crop-window: 1:1 isn't the biggest square: " + JSON.stringify(vm.pcrop.box));
                                   const old = window.call; let sent = null;
                                   window.call = async (cmd, a) => { if (cmd === "crop_save") { sent = a; return { id: 999, path: "/tmp/cr2.png", width: 400, height: 400 }; } return old(cmd, a); };
                                   await vm.pcropSave(); window.call = old;
                                   if (!sent || sent.box.w !== 400 || sent.box.h !== 400) window.__errors.push("crop-window: sent " + JSON.stringify(sent));
                                   if (vm.form.init_image !== "/tmp/cr2.png" || vm.pcrop) window.__errors.push("crop-window: the cropped picture isn't Image to image's now");
                                   vm.pcropOpen("/tmp/cr.png"); await new Promise((r) => setTimeout(r, 300)); vm.pcropSetRatio("16:9"); }],
      ["create-lora-test", async (vm) => { vm.error = ""; vm.tab = "create"; vm.setUiMode("advanced");  // 🧪 Test a LoRA: one LoRA's weights across, another's down
                                   vm.form.loras = [{ name: "detail", weight: 1 }, { name: "character", weight: 0.9 }];
                                   vm.cmp.open = true; vm.cmp.simple = true; vm.cmp.lora = "detail"; vm.cmp.y_lora = "character"; vm.cmpSimpleSet();
                                   if (vm.cmp.x !== "lora_weight" || vm.cmp.y !== "lora_weight" || vm.cmpCount !== 15) window.__errors.push("create-lora-test: grid " + vm.cmp.x + " × " + vm.cmp.y + " = " + vm.cmpCount);
                                   const old = window.call; let sent = null;
                                   window.call = async (cmd, a) => { if (cmd === "compare") { sent = a; return { grid: "/g.png", images: [] }; } return old(cmd, a); };
                                   await vm.runCompare(); window.call = old;
                                   if (!sent || sent.lora !== "detail" || sent.y_lora !== "character" || sent.x_axis !== "lora_weight") window.__errors.push("create-lora-test: sent " + JSON.stringify(sent && { lora: sent.lora, y: sent.y_lora, x: sent.x_axis }));
                                   if (typeof vm.cmpv !== "object" || vm.cmp.z !== undefined) window.__errors.push("create-lora-test: the side-by-side compare and the grid still share their settings");
                                   await new Promise((r) => setTimeout(r, 100)); document.querySelector(".cmp-simple") && document.querySelector(".cmp-simple").scrollIntoView(); }],
      ["create-redux", (vm) => { vm.tab = "create"; const m = vm.models.find((x) => x.family === "flux"); if (m) vm.form.model = m.id;
                                 vm.form.redux = { images: ["/tmp/p1.png", "/tmp/p1.png"], strength: 0.7 };
                                 vm.$nextTick(() => { const e = document.querySelector(".redux"); if (e) e.scrollIntoView({ block: "center" }); }); }],
      ["flow-depthlib", (vm) => { vm.tab = "flow"; vm.flowTemplate("depthref", false);
                                  vm.flowUi.depthMaps = [{ name: "living room", path: "/tmp/d1_depth.png" }, { name: "two people", path: "/tmp/d2_depth.png" }];
                                  vm.flowUi.depthLib = true; vm.flowUi.depthPick = vm.flow.nodes[0].id; }],
      ["flow-depthedit", (vm) => { vm.tab = "flow"; vm.flowTemplate("depthref", false); vm.flowUi.depthLib = true;
                                   vm.flowUi.dEdit = { src: "/tmp/d1_depth.png", name: "living room", far: 0.2, near: 0.9, gamma: 1.4, blur: 2, invert: false, saveAs: "living room adjusted", node: null }; }],
      ["i2i-pose-pair", (vm) => { vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.form.i2i_mode = "edit"; vm.form.edit_recipe = "pose_transfer"; vm.form.edit_refs = [];
                                  vm.$nextTick(() => { const e = document.querySelector(".pair-layout"); if (e) e.scrollIntoView({ block: "center" }); }); }],
      ["flow-ctx-then", (vm) => { vm.tab = "flow"; vm.flowTemplate("expand", false); const n = vm.flow.nodes[0]; n.path = "/tmp/p1.png";
                                  vm.flowUi.ctx = { x: 60, y: 40, node: n.id }; }],
      ["flow-edit-speed", (vm) => { vm.tab = "flow"; vm.flowTemplate("swapanything", false); const e = vm.flow.nodes.find((x) => x.type === "edit"); e.speed = "fast"; }],
      ["flow-colours", (vm) => { vm.tab = "flow"; vm.flowTemplate("poseoutfit", false); ["yellow", "blue", "red", "green", "purple", "orange"].forEach((c, i) => { if (vm.flow.nodes[i]) vm.flow.nodes[i].color = c; }); }],
      ["chain-empty-zoom", async (vm) => {  // the empty canvas's welcome readable when zoomed out; inpainting models explained in the table
        vm.tab = "flow"; vm.flow.nodes = []; vm.flow.links = []; vm.flow.tpl = false; vm.flow.zoom = 0.4;
        await new Promise((r) => setTimeout(r, 300));
        const card = document.querySelector(".flow-empty .flow-start-card");
        const fs = card ? parseFloat(getComputedStyle(card.querySelector("b")).fontSize) * (card.getBoundingClientRect().width / card.offsetWidth) : 0;
        if (fs < 11) window.__errors.push("chain-empty-zoom: the welcome is drawn too small at 40% zoom (" + fs.toFixed(1) + " px)");
        if (document.querySelector(".flow-wrap ~ .flow-caps, main > .flow-caps")) window.__errors.push("chain-empty-zoom: the model table is still under the canvas");
        vm.flow.tpl = true; vm.flow.tplCat = "bymodel"; await new Promise((r) => setTimeout(r, 200));
        if (!document.querySelector(".flow-tpl-models .flow-caps")) window.__errors.push("chain-empty-zoom: no model table in Templates → By model");
        const was = vm.models;  // your own files: one row per kind, not one each
        vm.models = was.concat([1, 2, 3].map((k) => ({ id: "tdict:m" + k + ".tdict", label: "m" + k + " (DiffusionBee)", family: "sd15", installed: true })));
        await new Promise((r) => setTimeout(r, 100));
        const ownRows = vm.flowCapRows.filter((r) => r.own && /m1/.test(r.own));
        if (ownRows.length !== 1 || !/· 3$/.test(ownRows[0].label)) window.__errors.push("chain-empty-zoom: own models not grouped: " + JSON.stringify(ownRows.map((r) => r.label)));
        vm.models = was;
        const ip = vm.flowCapRows.find((r) => r.inpaint);
        if (ip && ip.make) window.__errors.push("chain-empty-zoom: an inpainting model can Make?");
        const det = document.querySelector(".flow-caps"); if (det) det.open = true;
        await new Promise((r) => setTimeout(r, 100));
        if (ip && !document.querySelector(".flow-caps .flow-caps-note")) window.__errors.push("chain-empty-zoom: no note for the inpainting model");
        vm.flow.zoom = 1;
      }],
      ["flow-tpl-groups", async (vm) => {  // 📚 a big kind (Style & look) under headings, every template once; a search has none
        vm.tab = "flow"; vm.flow.nodes = []; vm.flow.links = []; vm.flow.tpl = true; vm.flowUi.tplQ = ""; vm.flow.tplCat = "style";
        await new Promise((r) => setTimeout(r, 300));
        const hs = [...document.querySelectorAll(".flow-tpl-h")].map((h) => h.textContent.trim());
        const n = vm.FLOW_TEMPLATES.filter((t) => t.cat === "style").length;
        if (hs.length < 4 || hs.includes("More")) window.__errors.push("flow-tpl-groups: headings " + hs.join(", "));
        if (document.querySelectorAll(".flow-templates .flow-tpl").length !== n) window.__errors.push("flow-tpl-groups: not every Style template shown once");
        vm.flowUi.tplQ = "pencil"; await new Promise((r) => setTimeout(r, 200));
        if (document.querySelectorAll(".flow-tpl-h").length) window.__errors.push("flow-tpl-groups: headings while searching");
        vm.flowUi.tplQ = ""; vm.flow.tplCat = "faces";
      }],
      ["flow-tpl-expand", (vm) => { vm.tab = "flow"; vm.flow.nodes = []; vm.flow.links = []; vm.flow.tpl = true; vm.flow.tplCat = "bigger";
                                    vm.$nextTick(() => { if (!vm.flowTplShown().some((t) => t.id === "widen" || /outpaint|wider/i.test(t.label + t.tip))) window.__errors.push("flow-tpl-expand: no expand templates under Bigger & wider"); }); }],
      ["flow-preset-del", (vm) => { vm.tab = "flow"; vm.flowTemplate("swapanything", false);
                                    vm.editPresets = [{ name: "Cartoon to real", settings: {} }, { name: "A very long preset name that has to be cut short", settings: {} }];
                                    const e = vm.flow.nodes.find((x) => x.type === "edit"); vm.flowUi.editDel = e.id; vm.flowUi.editDelAsk = "Cartoon to real"; }],
      ["i2i-own-klein", async (vm) => { vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.setI2iMode("edit");  // 🧩 your Klein file edits
                                   if (!vm.models.some((m) => m.id === "file:/x/flux-2-klein-9b-dare-merged-int8mixedrow.safetensors"))
                                     vm.models.push({ id: "file:/x/flux-2-klein-9b-dare-merged-int8mixedrow.safetensors", engine: "mlx", family: "flux2", klein: "9b",
                                                      label: "flux-2-klein-9b-dare-merged-int8mixedrow · your FLUX.2 Klein 9B file", min_ram_gb: 0 });
                                   const id = "file:/x/flux-2-klein-9b-dare-merged-int8mixedrow.safetensors";
                                   if (!vm.editModelsOwnKlein().some((m) => m.id === id)) window.__errors.push("i2i-own-klein: your Klein file isn't an edit model");
                                   vm.pickI2iModel("edit:" + id);
                                   if (vm.form.i2i_mode !== "edit" || vm.editModelId() !== id) window.__errors.push("i2i-own-klein: picking it didn't make it the edit model: " + vm.editModelId());
                                   if (vm.kleinSize(id) !== "9b") window.__errors.push("i2i-own-klein: its size isn't 9B");
                                   await new Promise((r) => setTimeout(r, 400));
                                   if (!vm.models.some((m) => m.id === id)) return;  // (the model list was reloaded meanwhile: nothing to check)
                                   const opt = [...document.querySelectorAll('select[title^="The model Image to image uses"] option')].find((o) => o.value === "edit:" + id);
                                   if (!opt) window.__errors.push("i2i-own-klein: not in the model list (" + document.querySelectorAll('select[title^="The model Image to image uses"]').length + " lists, mode " + vm.form.i2i_mode + ", 4B " + !!vm.editModel() + ", tab " + vm.tab + ")"); else if (!/Edit with words/.test(opt.textContent)) window.__errors.push("i2i-own-klein: option says " + opt.textContent);
                                   const sel = opt && opt.closest("select"); if (sel && sel.value !== "edit:" + id) window.__errors.push("i2i-own-klein: the list shows " + sel.value); }],
      ["i2i-edit-presets", (vm) => { vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.form.i2i_mode = "edit";
                                     vm.editPresets = [{ name: "Keep my face", settings: { edit_model: "flux2_klein_mlx_q4", loras: [] } }];
                                     vm.editPresetOpen = true; vm.form.edit_loras = [{ name: "skin detail", weight: 0.7 }];
                                     vm.$nextTick(() => { const e = document.querySelector(".edit-presets-card"); if (e) e.scrollIntoView({ block: "center" }); }); }],
      ["i2i-edit-detail", async (vm) => {  // 🔍 Detail: Sharp by default, the choice is remembered and sent with every edit
        vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.form.i2i_mode = "edit"; vm.setUiMode("advanced");
        await new Promise((r) => setTimeout(r, 300));
        const row = document.querySelector(".edit-detail");
        if (!row) { window.__errors.push("i2i-edit-detail: no Detail choice"); return; }
        const on = () => (row.querySelector("button.on") || {}).textContent || "";
        if (!/Sharp/.test(on())) window.__errors.push("i2i-edit-detail: Sharp isn't the default: " + on());
        row.querySelectorAll("button")[2].click(); await new Promise((r) => setTimeout(r, 100));
        if (!/Full/.test(on()) || localStorage.getItem("protoart.editDetail") !== '"full"') window.__errors.push("i2i-edit-detail: Full size not kept");
        row.querySelectorAll("button")[1].click(); row.scrollIntoView({ block: "center" });
      }],
      ["i2i-cant", (vm) => { vm.tab = "i2i"; vm.setUiMode("advanced"); const m = vm.models.find((x) => ["fibo2", "anima", "ideogram4", "h3"].includes(x.family));
                             if (m) vm.form.model = m.id; vm.form.i2i_mode = "inpaint"; vm.form.init_image = "/tmp/p1.png"; }],
      ["create-speed", (vm) => { vm.tab = "create"; vm.setUiMode("advanced"); const m = vm.models.find((x) => x.family === "sdxl") || vm.models[0];
                                 vm.form.model = m.id; vm.form.fast = false; vm.setQualityTier("fast"); vm.$nextTick(() => { const e = document.querySelector(".speed-row"); if (e) e.scrollIntoView({ block: "center" }); }); }],
      ["flow-headswap", (vm) => { vm.tab = "flow"; vm.flowTemplate("headswap", false); }],
      ["tools-gradmap-live", async (vm) => {  // 🌈 Gradient map: moving a slider recolours the picture at once (no engine job)
        vm.error = ""; vm.queue = []; vm.tab = "tools"; vm.setToolsView("modules");
        const c = document.createElement("canvas"); c.width = 400; c.height = 300; const g = c.getContext("2d");
        const gr = g.createLinearGradient(0, 0, 400, 0); gr.addColorStop(0, "#000"); gr.addColorStop(1, "#fff"); g.fillStyle = gr; g.fillRect(0, 0, 400, 300);
        const url = c.toDataURL(), oldUrl = vm.fileUrl; vm.fileUrl = (p) => (p === "/tmp/gm.png" ? url : oldUrl(p));  // (only this made-up path)
        vm.tool.latest = null; vm.tool.source = { path: "/tmp/gm.png", label: "gm.png", width: 400, height: 300 };
        await new Promise((r) => setTimeout(r, 100));
        vm.tool.view = "result"; vm.post.gradmap.useColour = false; vm.post.gradmap.preset = "royal"; vm.post.gradmap.amount = 1;
        await new Promise((r) => setTimeout(r, 400));
        const cv = document.querySelector(".gm-live canvas");
        if (!vm.gmLive.on || !cv) { window.__errors.push("tools-gradmap-live: no live preview shown"); return; }
        const px = () => Array.from(cv.getContext("2d").getImageData(300, 150, 1, 1).data.slice(0, 3));
        const a = px();
        if (!(a[2] > a[0] + 40)) window.__errors.push("tools-gradmap-live: not recoloured blue " + a);
        vm.post.gradmap.preset = "red"; await new Promise((r) => setTimeout(r, 300));
        const b = px();
        if (!(b[0] > b[2] + 40)) window.__errors.push("tools-gradmap-live: didn't follow the new colour " + b);
        vm.tool.view = "split"; vm.tool.split = 0.5; await new Promise((r) => setTimeout(r, 300)); }],
      ["tools-face-pick", async (vm) => {  // 🙂 Restore faces → Choose faces: ticked faces only, and 🎞 grain / softness sent
        const c = document.createElement("canvas"); c.width = 400; c.height = 300; const cg = c.getContext("2d"); cg.fillStyle = "#a77"; cg.fillRect(0, 0, 400, 300);
        const url = c.toDataURL(), oldUrl = vm.fileUrl; vm.fileUrl = (p) => (p === "/tmp/fp.png" ? url : oldUrl(p));
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        vm.tab = "tools"; vm.setToolsView("modules"); vm.tool.latest = null; vm.tool.source = { path: "/tmp/fp.png", label: "fp.png", width: 400, height: 300 };
        vm.facePick = { mode: "choose", for: "/tmp/fp.png", boxes: [[0.1, 0.1, 0.3, 0.4], [0.6, 0.2, 0.75, 0.42]], on: [0], finding: false };
        vm.post.face_grain = 0.4; vm.post.face_soft = 0.3; await wait(300);
        const chips = document.querySelectorAll("#rack-faces .face-pick-chip");
        if (chips.length !== 2) window.__errors.push("tools-face-pick: " + chips.length + " face chips");
        document.querySelector("#rack-faces")?.scrollIntoView({ block: "center" });
        vm.facePickToggle(1); vm.facePickToggle(0);
        const sent = []; const old = vm.toolRun; vm.toolRun = async (label, args) => { sent.push(args); return null; };
        await vm.toolRestore(); vm.toolRun = old;
        const a = sent[0] || {};
        if (!a.face_pick || a.face_pick.length !== 1 || a.face_pick[0][0] !== 0.6) window.__errors.push("tools-face-pick: picked " + JSON.stringify(a.face_pick));
        if (a.face_grain !== 0.4 || a.face_soft !== 0.3 || !a.face_grain_size) window.__errors.push("tools-face-pick: grain/soft " + JSON.stringify(a));
        // 🎯 the selection tool's exact parts: a face's eyes come back as two outlines in canvas pixels; Head + hair = the oval
        vm.selFaces = { for: "x", boxes: [[0.1, 0.1, 0.5, 0.6]], parts: [{ face: [[[0.1, 0.1], [0.5, 0.1], [0.5, 0.6], [0.1, 0.6]]],
          eyes: [[[0.2, 0.3], [0.25, 0.28], [0.3, 0.3]], [[0.35, 0.3], [0.4, 0.28], [0.45, 0.3]]], mouth: [[[0.25, 0.5], [0.35, 0.48], [0.4, 0.5]]], nose: [[[0.3, 0.35], [0.32, 0.45], [0.28, 0.45]]] }] };
        vm.selFacePart = "eyes"; const ey = vm.selFacePolys(0, 1000, 1000);
        if (!ey || ey.length !== 2 || !(ey[0][0].x > 150 && ey[0][0].x < 250)) window.__errors.push("tools-face-pick: eyes outline " + JSON.stringify(ey));
        vm.selFacePart = "head"; if (vm.selFacePolys(0, 1000, 1000) !== null) window.__errors.push("tools-face-pick: head should be the oval");
        vm.selFaces = null;
        await wait(200); }],
      ["tools-gradmap-areas", async (vm) => {  // 🌈 a colour area: painted, its colour shows live under the paint, then in the views
        const c = document.createElement("canvas"); c.width = 400; c.height = 300; const cg = c.getContext("2d"); cg.fillStyle = "#808080"; cg.fillRect(0, 0, 400, 300);
        const url = c.toDataURL(), oldUrl = vm.fileUrl; vm.fileUrl = (p) => (p === "/tmp/ga.png" ? url : oldUrl(p));
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        vm.tab = "tools"; vm.setToolsView("modules"); vm.tool.latest = null; vm.tool.source = { path: "/tmp/ga.png", label: "ga.png", width: 400, height: 300 };
        vm.post.gradmap.base_on = false; vm.post.gradmap.areas = []; await wait(150);
        vm.gmapAddArea(); await wait(400);
        const a = vm.post.gradmap.areas[0]; a.colour = "#00c000"; a.blend = "map"; a.amount = 1;
        const cv = vm.$refs.maskCanvas; if (!cv) { window.__errors.push("tools-gradmap-areas: not painting"); return; }
        const g = cv.getContext("2d"); g.fillStyle = "#f06"; g.fillRect(cv.width / 2, 0, cv.width / 2, cv.height); vm.maskSave(); await wait(500);
        const live = vm.$refs.gmPaintLive; if (!live) { window.__errors.push("tools-gradmap-areas: no live colour under the paint"); return; }
        const px = (x) => Array.from(live.getContext("2d").getImageData(Math.round(live.width * x), Math.round(live.height / 2), 1, 1).data.slice(0, 3));
        const inside = px(0.8), outside = px(0.2);
        if (!(inside[1] > inside[0] + 30)) window.__errors.push("tools-gradmap-areas: the area isn't green while painting " + inside);
        if (Math.abs(outside[1] - outside[0]) > 6) window.__errors.push("tools-gradmap-areas: outside the area changed " + outside);
        a.colour = "#c00000"; await wait(300);
        const red = px(0.8); if (!(red[0] > red[1] + 30)) window.__errors.push("tools-gradmap-areas: colour change didn't show live while painting " + red);
        vm.toolPaintStop(); await wait(400);
        if (!vm.gmLive.on) window.__errors.push("tools-gradmap-areas: no live view after painting");
        const sent = []; const old = vm.runJob; vm.runJob = async (cmd, args) => { sent.push([cmd, args]); return null; };
        try { await vm.toolGradmap(); } finally { vm.runJob = old; }
        const args = sent[0] && sent[0][1];
        if (!args || args.base_on !== false || !args.areas || args.areas.length !== 1 || !args.areas[0].mask) window.__errors.push("tools-gradmap-areas: wrong job " + JSON.stringify(args && { base_on: args.base_on, n: (args.areas || []).length }));
        vm.post.gradmap.base_on = true; await wait(100); const m = document.querySelector(".gmap-area") || document.querySelector("#rack-gradmap"); if (m) m.scrollIntoView({ block: "center" });
        await wait(500); }],
      ["chain-words-undo", async (vm) => {  // ⌘Z in a Chain step's words box brings the words back (after typing, a click away and back)
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        vm.tab = "flow"; vm.flow.nodes = []; vm.flow.links = []; vm.flowTemplate("snapback", false); await wait(500);
        const ta = [...document.querySelectorAll(".flow-node textarea")].find((t) => t.offsetParent);
        if (!ta) { window.__errors.push("chain-words-undo: no words box"); return; }
        ta.focus(); document.execCommand("insertText", false, "change the helmet blue"); ta.dispatchEvent(new Event("change")); await wait(300);
        const before = ta.value;
        const ta2 = [...document.querySelectorAll(".flow-node textarea")].find((t) => t.offsetParent);
        window.__log = "same element after change: " + (ta2 === ta);
        ta2.focus(); ta2.select(); document.execCommand("delete"); ta2.dispatchEvent(new Event("input")); await wait(100);
        ta2.blur(); ta2.dispatchEvent(new Event("change")); await wait(400);
        const ta3 = [...document.querySelectorAll(".flow-node textarea")].find((t) => t.offsetParent);
        ta3.focus(); document.execCommand("undo"); await wait(200);
        if (ta3.value !== before) window.__errors.push("chain-words-undo: undo gave " + JSON.stringify(ta3.value) + " (same element after change: " + (ta2 === ta) + ", after blur: " + (ta3 === ta2) + ")");
        vm.flow.nodes = []; vm.flow.links = []; await wait(100); }],
      ["chain-select-face", async (vm) => {  // 🙂 Chain → Select: a face part picked, the mask covers it when the chain runs
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        vm.error = ""; vm.tab = "flow"; vm.flowClear && vm.flowClear(true); await wait(200);
        vm.flowAdd("select"); await wait(200);
        const n = vm.flow.nodes[vm.flow.nodes.length - 1];
        await wait(200);
        const el = document.querySelector('[data-flow-node="' + n.id + '"] .fn-faceparts');
        if (!el || el.querySelectorAll("button.chip").length !== 5) { window.__errors.push("chain-select-face: no face parts in the Select step"); return; }
        el.querySelectorAll("button.chip")[1].click(); await wait(100);
        if (n.facePart !== "eyes" || /Say what to select/.test(vm.flowProblem(n) || "")) window.__errors.push("chain-select-face: Eyes not picked or still a problem: " + vm.flowProblem(n));
        vm.flowFaceFind = async () => ({ boxes: [[0.3, 0.2, 0.6, 0.7]], parts: [{ face: [[[0.3, 0.2], [0.6, 0.2], [0.6, 0.7], [0.3, 0.7]]],
          eyes: [[[0.35, 0.35], [0.42, 0.3], [0.45, 0.38]]], mouth: [[[0.4, 0.6], [0.45, 0.58], [0.5, 0.6]]], nose: [[[0.44, 0.4], [0.46, 0.5], [0.42, 0.5]]] }] });
        const dims = vm.flowDims; vm.flowDims = async () => [400, 300];
        const url = await vm.flowFaceMask("/tmp/x.png", "eyes");
        vm.flowDims = dims;
        const img = new Image(); img.src = url; await img.decode();
        const c = document.createElement("canvas"); c.width = 400; c.height = 300; const g = c.getContext("2d"); g.drawImage(img, 0, 0);
        const a = (x, y) => g.getImageData(x, y, 1, 1).data[3];
        if (!(a(Math.round(0.41 * 400), Math.round(0.34 * 300)) > 200) || a(Math.round(0.45 * 400), Math.round(0.6 * 300)) > 0)
          window.__errors.push("chain-select-face: the eyes mask is wrong");
        el.scrollIntoView({ block: "center" });
      }],
      ["i2i-quick-face", async (vm) => {  // 🙂 the face bar under the picture: one click selects the face exactly
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        const c = document.createElement("canvas"); c.width = 400; c.height = 300; const g = c.getContext("2d"); g.fillStyle = "#987"; g.fillRect(0, 0, 400, 300);
        const url = c.toDataURL(), oldUrl = vm.fileUrl; vm.fileUrl = (p) => (p === "/tmp/qf.png" ? url : oldUrl(p));
        vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/qf.png"; vm.pickI2iMode("edit"); await wait(700);
        const bar = document.querySelector(".quick-face");
        if (!bar || bar.querySelectorAll("button.chip").length !== 5) { window.__errors.push("i2i-quick-face: no face bar under the picture"); return; }
        bar.scrollIntoView({ block: "center" });
        vm.selFindFaces = async () => { vm.selFaces = { for: vm.maskTarget(), boxes: [[0.3, 0.2, 0.6, 0.7]], parts: [{ face: [[[0.3, 0.2], [0.6, 0.2], [0.6, 0.7], [0.3, 0.7]]],
          eyes: [[[0.35, 0.35], [0.4, 0.33], [0.45, 0.35]], [[0.5, 0.35], [0.55, 0.33], [0.58, 0.35]]], mouth: [[[0.4, 0.6], [0.45, 0.58], [0.5, 0.6]]], nose: [[[0.44, 0.4], [0.46, 0.5], [0.42, 0.5]]] }] }; };
        await vm.quickFaceSelect("face"); await wait(200);
        const cv = vm.$refs.maskCanvas, px = (x, y) => cv.getContext("2d").getImageData(Math.round(cv.width * x), Math.round(cv.height * y), 1, 1).data[3];
        if (!(px(0.45, 0.45) > 200) || px(0.1, 0.1) > 0) window.__errors.push("i2i-quick-face: face not selected " + px(0.45, 0.45) + " / " + px(0.1, 0.1));
        if (vm.mask.tool !== "faces" || vm.selFacePart !== "face") window.__errors.push("i2i-quick-face: Faces tool not on");
        await vm.quickFaceSelect("mouth"); await wait(100);
        if (px(0.35, 0.3) > 0) window.__errors.push("i2i-quick-face: picking Mouth should replace the face selection");
        vm.maskClear(); delete vm.selFindFaces; vm.selFaces = null; vm.mask.tool = "brush"; await wait(100); }],
      ["i2i-recolor-live", async (vm) => {  // 🌈 Image to image: the colour shows live on the picture (its own settings)
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        if (!vm._gaPatched) {  // its own grey test picture (it used to borrow the one an earlier test set up)
          const c = document.createElement("canvas"); c.width = 400; c.height = 300; const g = c.getContext("2d"); g.fillStyle = "#888"; g.fillRect(0, 0, 400, 300);
          const url = c.toDataURL(), oldUrl = vm.fileUrl; vm.fileUrl = (p) => (p === "/tmp/ga.png" ? url : oldUrl(p)); vm._gaPatched = true;
        }
        vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/ga.png"; vm.pickI2iMode("recolor"); vm.gmI2i.useColour = true; vm.gmI2i.colour = "#0000d0"; vm.gmI2i.amount = 1; vm.gmI2i.blend = "map";
        await wait(700);
        const live = vm.$refs.gmPaintLive; if (!live) { window.__errors.push("i2i-recolor-live: no live colour"); return; }
        const p = Array.from(live.getContext("2d").getImageData(live.width / 2, live.height / 2, 1, 1).data.slice(0, 3));
        if (!(p[2] > p[0] + 30)) window.__errors.push("i2i-recolor-live: not blue " + p);
        const big = vm.$refs.gmPreviewLive; if (!big || !big.width) { window.__errors.push("i2i-recolor-live: the Preview doesn't show it"); return; }
        const q = Array.from(big.getContext("2d").getImageData(big.width / 2, big.height / 2, 1, 1).data.slice(0, 3));
        if (!(q[2] > q[0] + 30)) window.__errors.push("i2i-recolor-live: Preview not blue " + q);
        vm.session = [{ id: 99, _tab: "i2i", path: "/tmp/ga.png", width: 400, height: 300, settings: {} }, ...(vm.session || [])]; await wait(200);
        if (vm.$refs.gmPreviewLive) window.__errors.push("i2i-recolor-live: the saved result is hidden by the live colour");
        vm.gmI2i.colour = "#d00000"; await wait(500); if (!vm.$refs.gmPreviewLive) window.__errors.push("i2i-recolor-live: live colour didn't come back after a change");
        vm.session = vm.session.filter((r) => r.id !== 99); vm.gmI2i.colour = "#0000d0"; await wait(300); }],
      ["mask-tabs-apart", async (vm) => {  // a selection painted in Tools must not show up in Image to image (same picture)
        const c = document.createElement("canvas"); c.width = 400; c.height = 300; c.getContext("2d").fillStyle = "#888"; c.getContext("2d").fillRect(0, 0, 400, 300);
        const url = c.toDataURL(), oldUrl = vm.fileUrl; if (!vm._mtPatched) { vm.fileUrl = (p) => (p === "/tmp/mt.png" ? url : oldUrl(p)); vm._mtPatched = true; }
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        vm.tab = "tools"; vm.tool.latest = null; vm.tool.source = { path: "/tmp/mt.png", label: "mt.png", width: 400, height: 300 };
        await wait(150); vm.toolPaintStart("gradmap"); await wait(400);
        const cv = vm.$refs.maskCanvas; if (!cv) { window.__errors.push("mask-tabs-apart: no Tools painting area"); return; }
        const g = cv.getContext("2d"); g.fillStyle = "rgba(255,60,120,1)"; g.fillRect(0, 0, cv.width / 2, cv.height); vm.maskSave();
        const toolsMask = vm.mask.data;
        vm.form.init_image = "/tmp/mt.png"; vm.tab = "i2i"; vm.pickI2iMode("recolor"); await wait(500);
        const icv = vm.$refs.maskCanvas;
        const painted = icv ? Array.from(icv.getContext("2d").getImageData(0, 0, icv.width, icv.height).data).some((v, i) => i % 4 === 3 && v > 32) : false;
        const usedMask = vm.maskIsFor("i2i", vm.form.init_image) ? vm.mask.data : null;
        window.__mt = { painted, usedMask: !!usedMask, same: usedMask === toolsMask };
        if (painted || usedMask) window.__errors.push("mask-tabs-apart: the Tools selection showed in Image to image " + JSON.stringify(window.__mt));
        vm.tab = "tools"; await wait(300);
        const back = vm.toolPaintFor("gradmap");
        if (!back) window.__errors.push("mask-tabs-apart: the Tools selection was lost after visiting Image to image"); }],
      ["i2i-recolor", (vm) => { vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.pickI2iMode("recolor"); vm.gmI2i.useColour = true; vm.gmI2i.colour = "#1f3fa8";  // 🌈 Gradient map (its own settings)
                                if (vm.form.i2i_mode !== "recolor") window.__errors.push("i2i-recolor: not in Recolour mode");
                                const a = vm.gmapArgs(vm.gmI2i); if (a.colour !== "#1f3fa8" || a.preset) window.__errors.push("i2i-recolor: wrong args " + JSON.stringify(a));
                                if (vm.post.gradmap.colour === "#1f3fa8" && vm.post.gradmap.useColour) window.__errors.push("i2i-recolor: changed Tools' Gradient map too"); }],
      ["i2i-torn", (vm) => { vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.mockKind(true); vm.mock.design = "/tmp/p2.png";  // 📜 Torn paper
                             if (!vm.mock.torn || vm.form.i2i_mode !== "mockup") window.__errors.push("i2i-torn: not in torn paper mode"); }],
      ["i2i-remove-painted", (vm) => { vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.form.i2i_mode = "edit"; vm.pickEditRecipe("tf_remove_painted");  // 🖌 Remove what you paint
                                       if (!document.querySelector(".pick-person-btn")) setTimeout(() => {}, 0); }],
      ["i2i-detail-fluxup", (vm) => { vm.tab = "i2i"; vm.form.i2i_mode = "detail"; vm.sys.ram_gb = 8; vm.det.how = "ztile"; }],
      ["flow-faceeach-menu", (vm) => { vm.tab = "flow"; vm.flowTemplate("faceeach", false); const n = vm.flow.nodes.find((x) => x.type === "faceswap");
                                      vm.flow.menu = null; vm.flowUi.ctx = { x: n.x + 260, y: n.y + 30, node: n.id };
                                      vm.flowFaces = { [n.id]: { path: "/tmp/p1.png", boxes: [[0.1, 0.2, 0.3, 0.5], [0.6, 0.2, 0.8, 0.5]] } };
                                      vm.flow.nodes[0].path = "/tmp/p1.png"; }],
      ["flow-tool-settings", (vm) => { vm.tab = "flow"; vm.flowTemplate("faceswap", false); vm.flow.nodes.forEach((n) => { if (n.type === "tool" || n.type === "faceswap") { n.showOpts = true; n.facePics = 1; } }); vm.flowUi.more = true; }],
      ["i2i-faceswap-each", (vm) => { vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.form.i2i_mode = "faceswap"; vm.form.swap.which = "pick"; vm.form.swap.each = true;
                                      vm.swapView.found = [{ box: [0.1, 0.1, 0.3, 0.4] }, { box: [0.6, 0.1, 0.8, 0.4] }]; vm.swapView.for = "/tmp/p1.png";
                                      vm.form.swap.picks = [0, 1]; vm.form.swap.people = { 0: { face: "/tmp/a.png", more: ["/tmp/b.png"] } }; }],
      ["create-styles", (vm) => { vm.queue = []; vm.tab = "create"; vm.ptool = "zstyle"; vm.zstyle.cat = "Popular"; vm.styleFavs = ["photo-noir-photo"]; setTimeout(() => document.querySelector(".zstyle-grid").scrollIntoView(), 150); }],
      ["i2i-illusion", (vm) => { vm.queue = []; vm.tab = "i2i"; vm.form.i2i_mode = "edit"; vm.error = ""; vm.pickEditRecipe("tf_illusion"); vm.shp.how = "ready"; vm.shp.ready = "spiral_bold";
                                 setTimeout(() => document.querySelector(".shape-card").scrollIntoView(), 150); }],
      ["create-styles-library", (vm) => { vm.queue = []; vm.tab = "create"; vm.ptool = "zstyle"; vm.zstyle.q = ""; vm.zstyle.cat = "Library"; vm.zstyle.lcat = "Lighting";
        vm.form.prompt = "a lighthouse on a cliff"; setTimeout(() => { try { vm.applyZStyle("Backlit", "Lighting"); } catch (e) { console.error("STACK " + e.stack); } document.querySelector(".zstyle-top").scrollIntoView(); }, 150); }],
      ["create-styles-artists", (vm) => { vm.queue = []; vm.tab = "create"; vm.ptool = "zstyle"; vm.zstyle.q = ""; vm.zstyle.cat = "Library"; vm.zstyle.lcat = "Painters' looks: old masters to 1800s";
        setTimeout(() => document.querySelector(".zstyle-top").scrollIntoView(), 150); }],
      ["create-styles-art", (vm) => { vm.queue = []; vm.tab = "create"; vm.ptool = "zstyle"; vm.zstyle.q = ""; vm.zstyle.cat = "Art"; setTimeout(() => document.querySelector(".zstyle-top").scrollIntoView(), 150); }],
      ["i2i-tryon", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.pickTryOn(); }],
      ["i2i-mix", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.pickMix(); }],
      ["create-fibo", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "create"; vm.ptool = ""; vm.form.model = "fibo2_turbo_mlx_q4"; vm.form.prompt = "a jazz club, a guitarist on stage, a couple watching"; }],
      ["i2i-restore-folder", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.form.i2i_mode = "edit"; vm.pickEditRecipe("tf_repair_colour"); vm.rf.folder = "/Users/test/Scans";
                                       setTimeout(() => document.querySelector(".restore-folder").scrollIntoView(), 150); }],
      ["create-klein-transparent", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "create"; vm.ptool = ""; vm.form.model = "klein"; vm.form.transparent = true; vm.form.prompt = "a glass butterfly"; }],
      ["tools-mockup3d-all", async (vm) => {  // 🧥 every garment, side by side (a snapshot of each, laid out over the window)
                                     vm.tab = "tools"; if (!vm.gm3.open) await vm.gm3Open();
                                     const grid = document.createElement("div"); grid.id = "m3all";
                                     grid.style.cssText = "position:fixed;inset:0;z-index:99999;background:#222;display:grid;grid-template-columns:repeat(3,1fr);gap:4px";
                                     const c = document.createElement("canvas"); c.width = 600; c.height = 600; const cg = c.getContext("2d");  // a print on each
                                     cg.fillStyle = "#ff4081"; cg.beginPath(); cg.arc(300, 260, 200, 0, 7); cg.fill(); cg.fillStyle = "#111"; cg.font = "bold 120px sans-serif"; cg.textAlign = "center"; cg.fillText("PROTO", 300, 560);
                                     const bytes = new Uint8Array(await (await new Promise((r) => c.toBlob(r, "image/png"))).arrayBuffer());
                                     const oldRead = window.bee.readImage; window.bee.readImage = async () => bytes;
                                     await vm.gm3SetDesign("front", "/tmp/proto.png", true); await vm.gm3SetDesign("back", "/tmp/proto.png", true);
                                     window.bee.readImage = oldRead;
                                     for (const g of window.Mockup3D.GARMENTS) {
                                       await vm.gm3Garment(g.id); vm.gm3Color(g.id === "cap" ? "#24324d" : g.id === "tote" ? "#e8dcc4" : "#c9b79c");
                                       vm.gm3Face(window.__m3side || "front"); await new Promise((r) => setTimeout(r, 150));
                                       const im = new Image(); im.src = vm.gm3Snap(); im.style.cssText = "width:100%;height:100%;object-fit:contain"; grid.appendChild(im);
                                     }
                                     document.body.appendChild(grid); await new Promise((r) => setTimeout(r, 300)); }],
      ["tools-mockup3d-back", async (vm) => { window.__m3side = "back"; const g0 = document.getElementById("m3all"); if (g0) g0.remove();  // 🧥 every garment, side by side (a snapshot of each, laid out over the window)
                                     vm.tab = "tools"; if (!vm.gm3.open) await vm.gm3Open();
                                     const grid = document.createElement("div"); grid.id = "m3all";
                                     grid.style.cssText = "position:fixed;inset:0;z-index:99999;background:#222;display:grid;grid-template-columns:repeat(3,1fr);gap:4px";
                                     const c = document.createElement("canvas"); c.width = 600; c.height = 600; const cg = c.getContext("2d");  // a print on each
                                     cg.fillStyle = "#ff4081"; cg.beginPath(); cg.arc(300, 260, 200, 0, 7); cg.fill(); cg.fillStyle = "#111"; cg.font = "bold 120px sans-serif"; cg.textAlign = "center"; cg.fillText("PROTO", 300, 560);
                                     const bytes = new Uint8Array(await (await new Promise((r) => c.toBlob(r, "image/png"))).arrayBuffer());
                                     const oldRead = window.bee.readImage; window.bee.readImage = async () => bytes;
                                     await vm.gm3SetDesign("front", "/tmp/proto.png", true); await vm.gm3SetDesign("back", "/tmp/proto.png", true);
                                     window.bee.readImage = oldRead;
                                     for (const g of window.Mockup3D.GARMENTS) {
                                       await vm.gm3Garment(g.id); vm.gm3Color(g.id === "cap" ? "#24324d" : g.id === "tote" ? "#e8dcc4" : "#c9b79c");
                                       vm.gm3Face(window.__m3side || "front"); await new Promise((r) => setTimeout(r, 150));
                                       const im = new Image(); im.src = vm.gm3Snap(); im.style.cssText = "width:100%;height:100%;object-fit:contain"; grid.appendChild(im);
                                     }
                                     document.body.appendChild(grid); await new Promise((r) => setTimeout(r, 300)); }],
      ["tools-mockup3d-tee-close", async (vm) => {  // 👕 a dark tee, prints both sides: front, ¾ front, side, ¾ back, from below
        const g0 = document.getElementById("m3all"); if (g0) g0.remove();
        vm.tab = "tools"; if (!vm.gm3.open) vm.gm3Open(); await new Promise((r) => setTimeout(r, 700));
        await vm.gm3Garment("tee"); vm.gm3Color("#3a3a3a"); await new Promise((r) => setTimeout(r, 300));
        const c = document.createElement("canvas"); c.width = 600; c.height = 600; const cg = c.getContext("2d");
        const gr = cg.createLinearGradient(0, 0, 600, 600); gr.addColorStop(0, "#2040c0"); gr.addColorStop(1, "#f0b030"); cg.fillStyle = gr; cg.fillRect(0, 0, 600, 600);
        const bytes = new Uint8Array(await (await new Promise((r) => c.toBlob(r, "image/png"))).arrayBuffer());
        const oldRead = window.bee.readImage; window.bee.readImage = async () => bytes;
        await vm.gm3SetDesign("front", "/tmp/f.png", true); await vm.gm3SetDesign("back", "/tmp/b.png", true); window.bee.readImage = oldRead;
        await new Promise((r) => setTimeout(r, 300));
        const grid = document.createElement("div"); grid.id = "m3all";
        grid.style.cssText = "position:fixed;inset:0;z-index:99999;background:#222;display:grid;grid-template-columns:repeat(3,1fr);gap:4px";
        for (const [y, p] of [[0, 0], [0.6, 0], [1.5708, 0], [2.4, 0], [0.5, -0.55], [3.6, -0.5]]) {
          const im = document.createElement("img"); im.src = vm.gm3Snap(y, p); im.style.cssText = "width:100%;height:100%;object-fit:contain"; grid.appendChild(im);
        }
        document.body.appendChild(grid); await new Promise((r) => setTimeout(r, 300)); }],
      ["tools-mockup3d-own", async (vm) => {  // 🧩 the tracksuit and sneaker, and your own 3D model in the list
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        for (const id of ["m3all", "m3tee", "m3grid"]) { const g0 = document.getElementById(id); if (g0) g0.remove(); }
        vm.tab = "tools"; if (!vm.gm3.open) vm.gm3Open(); await wait(700);
        for (const id of ["tracksuit", "shoe"]) {
          await vm.gm3Garment(id); await wait(150);
          if (!window.PROTOART_GARMENTS || !window.PROTOART_GARMENTS[id]) window.__errors.push("mockup3d-own: the " + id + " didn't load");
        }
        const old = window.call, oldPath = window.bee.pathForFile;
        window.bee.pathForFile = () => "/tmp/box.glb";
        window.call = async (cmd, a) => {
          if (cmd === "mockup3d_import") return { id: "own_0123456789", label: a.label, triangles: 2204, up: null, turn: 0 };
          if (cmd === "mockup3d_model_get") return JSON.parse(JSON.stringify(window.PROTOART_GARMENTS.shoe));
          if (cmd === "mockup3d_model_redo") return { id: a.id, label: "box", triangles: 2204, up: a.up, turn: a.turn };
          return old(cmd, a);
        };
        await vm.gm3ModelPicked({ target: { files: [{ name: "box.glb" }], value: "" } });
        if (vm.gm3.garment !== "own_0123456789" || !vm.gm3OwnNow) window.__errors.push("mockup3d-own: your model isn't the one shown: " + vm.gm3.garment + " " + vm.gm3.msg);
        await vm.gm3ModelRedo("turn");
        if (!vm.gm3OwnNow || vm.gm3OwnNow.turn !== 90) window.__errors.push("mockup3d-own: ⟳ Turn it didn't turn it");
        await wait(100);
        if (!document.querySelector(".m3d-own")) window.__errors.push("mockup3d-own: no Stand it up / Turn it buttons");
        window.call = old; window.bee.pathForFile = oldPath;
        await vm.gm3Garment("shoe"); await wait(300); }],
      ["tools-mockup3d-allover", async (vm) => {  // 🔁 a pattern all over (hoodie, tee, cap), and a big print on the cap
        const g0 = document.getElementById("m3all"); if (g0) g0.remove();
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        vm.tab = "tools"; if (!vm.gm3.open) vm.gm3Open(); await wait(700);
        const c = document.createElement("canvas"); c.width = 200; c.height = 200; const cg = c.getContext("2d");
        cg.fillStyle = "#f4e3c1"; cg.fillRect(0, 0, 200, 200); cg.fillStyle = "#c0392b"; cg.beginPath(); cg.arc(100, 100, 55, 0, 7); cg.fill();
        cg.fillStyle = "#1f6f8b"; for (const [x, y] of [[0, 0], [200, 0], [0, 200], [200, 200]]) { cg.beginPath(); cg.arc(x, y, 30, 0, 7); cg.fill(); }
        const pat = new Uint8Array(await (await new Promise((r) => c.toBlob(r, "image/png"))).arrayBuffer());
        const c2 = document.createElement("canvas"); c2.width = 300; c2.height = 420; const g2 = c2.getContext("2d");
        g2.fillStyle = "#eee"; g2.fillRect(0, 0, 300, 420); g2.fillStyle = "#333"; g2.font = "bold 90px sans-serif"; g2.textAlign = "center"; g2.fillText("CAP", 150, 240);
        const big = new Uint8Array(await (await new Promise((r) => c2.toBlob(r, "image/png"))).arrayBuffer());
        const oldRead = window.bee.readImage;
        const grid = document.createElement("div"); grid.id = "m3all";
        grid.style.cssText = "position:fixed;inset:0;z-index:99999;background:#222;display:grid;grid-template-columns:repeat(3,1fr);gap:4px";
        const shot = (y, p) => { const im = document.createElement("img"); im.src = vm.gm3Snap(y, p); im.style.cssText = "width:100%;height:100%;object-fit:contain"; grid.appendChild(im); };
        try {
          window.bee.readImage = async () => pat;
          vm.gm3Clear("front"); vm.gm3Clear("back");
          for (const gname of ["hoodie", "tee"]) {
            await vm.gm3Garment(gname); await vm.gm3SetDesign("all", "/tmp/pat.png", true); vm.gm3.place.all.scale = 0.6; vm.gm3Place("all"); await wait(200);
            shot(0.4, 0); shot(3.4, 0);
          }
          if (!vm.gm3.designs.all) window.__errors.push("tools-mockup3d-allover: no all-over design");
          vm.gm3Clear("all");
          window.bee.readImage = async () => big;
          await vm.gm3Garment("cap"); vm.gm3Color("#555555"); vm.gm3Wash("vintage"); await vm.gm3SetDesign("front", "/tmp/cap.png", true);
          vm.gm3.place.front.scale = 1.4; vm.gm3Place("front"); await wait(200);
          shot(0.15, 0.2); shot(0.9, 0.25);
        } finally { window.bee.readImage = oldRead; }
        document.body.appendChild(grid); await wait(300); }],
      ["tools-adjust-masks", async (vm) => { const g0 = document.getElementById("m3all"); if (g0) g0.remove(); if (vm.gm3.open) vm.gm3Close();
                                             vm.queue = []; vm.error = ""; vm.tab = "tools";  // 🎯 Adjust: ☁ Sky, ▭ Linear, ＋ Grow; found again on another picture
                                             const c = document.createElement("canvas"); c.width = 600; c.height = 400; const g = c.getContext("2d");
                                             const gr = g.createLinearGradient(0, 0, 0, 220); gr.addColorStop(0, "#4a7fd0"); gr.addColorStop(1, "#cfe0f5"); g.fillStyle = gr; g.fillRect(0, 0, 600, 220);
                                             g.fillStyle = "#3d5a2a"; g.fillRect(0, 220, 600, 180);
                                             const bytes = new Uint8Array(await (await new Promise((r) => c.toBlob(r, "image/png"))).arrayBuffer());
                                             window.bee.readImage = async () => bytes;
                                             const m = document.createElement("canvas"); m.width = 600; m.height = 400; const mg = m.getContext("2d"); mg.fillStyle = "#000"; mg.fillRect(0, 0, 600, 400); mg.fillStyle = "#fff"; mg.fillRect(0, 0, 600, 220);
                                             const sky = m.toDataURL(); const old = window.call; const asked = [];
                                             window.call = async (cmd, a) => { asked.push(cmd); return cmd === "adjust_mask" ? { found: true, mask: sky } : old(cmd, a); };
                                             try {
                                               await vm.openAdjust({ id: 1, path: "/tmp/sky.png", width: 600, height: 400 });
                                               vm.adj.pointTarget = "base"; vm.adj.p.exposure = -0.6;
                                               await vm.adjMask({ k: "sky" });
                                               await vm.adjMask({ k: "grow", px: 0.01 });
                                               const ops = vm.adjMaskSmart("base");
                                               if (!ops || ops.length !== 2) window.__errors.push("tools-adjust-masks: the mask's steps weren't kept: " + JSON.stringify(ops));
                                               const set = vm.adjCurrentSet();
                                               if (!set.smartMasks || !set.smartMasks.base) window.__errors.push("tools-adjust-masks: a preset wouldn't keep the mask");
                                               const again = await vm.adjMaskBuild(ops, "/tmp/sky.png", 300, 200);
                                               const px = again.getContext("2d").getImageData(0, 0, 300, 200).data;
                                               if (px[(20 * 300 + 150) * 4] < 200 || px[(180 * 300 + 150) * 4] > 30) window.__errors.push("tools-adjust-masks: rebuilt mask is wrong");
                                               vm.adjGradMode("linear");
                                             } finally { window.call = old; }
                                             await new Promise((r) => setTimeout(r, 300)); }],
      ["tools-mockup3d", async (vm) => { { const g0 = document.getElementById("m3all"); if (g0) g0.remove(); } vm.queue = []; vm.error = ""; vm.tab = "tools"; vm.setToolsView("modules");  // 🧥 3D Mockup: the window, a front print
                                         const c = document.createElement("canvas"); c.width = 600; c.height = 600; const g = c.getContext("2d");
                                         g.fillStyle = "#ff4081"; g.beginPath(); g.arc(300, 260, 200, 0, 7); g.fill(); g.fillStyle = "#111"; g.font = "bold 120px sans-serif"; g.textAlign = "center"; g.fillText("PROTO", 300, 560);
                                         const bytes = new Uint8Array(await (await new Promise((r) => c.toBlob(r, "image/png"))).arrayBuffer());
                                         window.bee.readImage = async () => bytes;
                                         if (!document.querySelector("#rack-mockup3d")) window.__errors.push("tools-mockup3d: no module in Tools");
                                         vm.tool.source = { path: "/tmp/design.png" };
                                         await vm.gm3Open();
                                         if (!vm.gm3.ready) window.__errors.push("tools-mockup3d: didn't open: " + vm.gm3.msg);
                                         if (!vm.gm3.designs.front) window.__errors.push("tools-mockup3d: 1 · Picture wasn't put on the front");
                                         vm.gm3Color("#24324d"); vm.gm3Light("blinds");
                                         await new Promise((r) => setTimeout(r, 400)); }],
      ["tools-mockup3d-hoodie", async (vm) => { { const g0 = document.getElementById("m3all"); if (g0) g0.remove(); } await vm.gm3Garment("hoodie"); vm.gm3Color("#c9b79c"); vm.gm3Fabric("fleece"); vm.gm3Light("palm");
                                                await vm.gm3SetDesign("back", "/tmp/design.png"); vm.gm3.place.back.scale = 1.1; vm.gm3Place("back");
                                                vm.gm3.shape = "portrait";
                                                const sent = []; const old = window.call; window.call = async (cmd, a) => { sent.push([cmd, a && a.step]); return cmd === "mockup3d_clip" && a.step === "start" ? { clip: "c1" } : {}; };
                                                try { await vm.gm3Save(); vm.gm3.seconds = 3; vm.gm3Motion("wind"); await vm.gm3Video(); } finally { window.call = old; }
                                                const frames = sent.filter((x) => x[1] === "frame").length;
                                                if (!sent.some((x) => x[0] === "mockup3d_save")) window.__errors.push("tools-mockup3d: picture not sent: " + vm.gm3.msg);
                                                if (frames !== 72 || !sent.some((x) => x[1] === "end")) window.__errors.push("tools-mockup3d: clip frames " + frames + " · " + vm.gm3.msg);
                                                vm.gm3Motion("still"); vm.gm3Face("back"); await new Promise((r) => setTimeout(r, 400)); }],
      ["tools-vector-ai", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "tools"; vm.setToolsView("modules"); vm.post.vec.method = "ai";
                                    vm.svgSt = { ready: false, supported: true, enough_ram: true, full_gb: 6.7, keep_gb: 3.9, min_ram: 8 };
                                    setTimeout(() => document.querySelector("#rack-vector").scrollIntoView(), 150); }],
      ["video-fast3", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "video"; vm.vid.quality = "fast3"; vm.vid.prompt = 'She says "hello" and waves';
                                vm.vid.st = { accepted: true, ready: true, reader_ready: true, download_gb: 0, four: true, sizes: [], lengths: [], steps: 8,
                                              fast: { ready: false, download_gb: 18.1 }, fast3: { ready: false, download_mb: 182, steps: 3 } }; }],
      ["create-photomaker", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.tab = "create";
                                      const m = (vm.models || []).find((x) => x.family === "sdxl" && x.engine !== "mlx"); if (m) vm.form.model = m.id;
                                      vm.cfolds = { ...vm.cfolds, pm: false };
                                      vm.form.photomaker = { images: ["/x/a.jpg", "/x/b.jpg"], style: 20 };
                                      setTimeout(() => { const e = document.querySelector(".pm-sec"); if (e) e.scrollIntoView(); }, 150); }],
      ["create-lora-order", async (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "create"; vm.opts.ui_mode = "advanced";
                                      vm.form.loras = [{ name: "a_lora", weight: 1 }, { name: "b_lora", weight: 0.7 }, { name: "c_lora", weight: 0.5 }];
                                      vm.loraMove(vm.form.loras, 2, -1); if (vm.form.loras.map((l) => l.name).join() !== "a_lora,c_lora,b_lora") window.__errors.push("create-lora-order");
                                      await vm.$nextTick(); await new Promise((r) => setTimeout(r, 300)); const r = document.querySelector(".lora-active"); if (r) r.scrollIntoView({ block: "center" }); else window.__errors.push("create-lora-order: no rows");
                                      if (vm.error) window.__errors.push("create-lora-order error: " + vm.error); }],
      ["create-hires-lora", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "create"; vm.ptool = ""; vm.opts.ui_mode = "advanced";
                                      const m = vm.models.find((x) => x.family === "sdxl" && x.engine !== "mlx"); if (m) vm.form.model = m.id;
                                      await new Promise((r) => setTimeout(r, 250));
                                      vm.loras = [...(vm.loras || []).filter((l) => !/^detail_tweaker_xl|^skin_texture/.test(l.name)),
                                                  { name: "detail_tweaker_xl", family: "sdxl", family_name: "SDXL" }, { name: "skin_texture_klein", family: "flux2", family_name: "FLUX.2 Klein" }];
                                      vm.cfolds = { ...vm.cfolds, extras: false };
                                      vm.form.hires = { on: true, scale: 1.5, strength: 0.35, steps: 15, loras: [], keep_main: true };
                                      vm.hiresLoraAdd("detail_tweaker_xl"); await vm.$nextTick();
                                      if (vm.hiresLoraChoices().some((l) => l.name === "skin_texture_klein")) window.__errors.push("create-hires-lora: a Klein LoRA offered for SDXL");
                                      const args = vm.cleanExtras({ hires: JSON.parse(JSON.stringify(vm.form.hires)), loras: [] }) || {};
                                      const h = vm.family === "sdxl" ? (args.hires || {}) : null;
                                      if (h && !(h.loras || []).some((l) => l.name === "detail_tweaker_xl" && l.weight === 0.6)) window.__errors.push("create-hires-lora args: " + JSON.stringify(args.hires));
                                      setTimeout(() => { const e = document.querySelector(".hires-loras"); if (e) e.scrollIntoView({ block: "center" }); else window.__errors.push("create-hires-lora: no picker (family " + vm.family + ")"); }, 120);
                                      if (vm.error) window.__errors.push("create-hires-lora error: " + vm.error); }],
      ["video-more-models", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "video";
        await new Promise((r) => setTimeout(r, 300));
        const L = { name: "LTX-2 Community License", url: "https://github.com/Lightricks/LTX-2/blob/main/LICENSE", short: "free for people and companies with under US$10 million a year in revenue" };
        const mk = (id, label, eng, gb, min, fits, streams) => ({ id, label, engine: eng, audio: eng === "ltx", fits, download_gb: gb, min_ram_gb: min, streams, ready: false,
          note: label, sizes: eng === "ltx" ? [[768, 512], [512, 768], [640, 640], [1024, 576]] : [[1280, 704], [704, 1280]], lengths: eng === "ltx" ? [2, 4, 5, 8, 10] : [2, 3, 5],
          licence: eng === "ltx" ? L.name : "Apache-2.0", licence_short: eng === "ltx" ? L.short : "free to use, also commercially", licence_url: L.url,
          code: eng === "ltx" ? "dgrauet/ltx-2-mlx (MIT)" : "Blaizzy/mlx-video by Prince Canuma (MIT)", why: fits ? "" : "needs a Mac with " + min + " GB of memory or more (this one has 36 GB)" });
        vm.vid.st = { ...(vm.vid.st || {}), accepted: true, reader_ready: true, ready: true, sizes: [], lengths: [2, 5],
          more: { models: [mk("ltx23_q4", "LTX-2.3 · 4-bit · video with sound", "ltx", 19, 16, true, false), mk("ltx23_q8", "LTX-2.3 · 8-bit · video with sound", "ltx", 34, 32, true, true),
                           mk("wan22_5b", "Wan 2.2 5B · 8-bit · 720p, no sound", "wan", 18, 32, true, false), mk("ltx25_q4", "LTX-2.5 · 4-bit · video with sound", "ltx", 47, 64, false, false),
                           mk("ltx25_q8", "LTX-2.5 · 8-bit · video with sound (best)", "ltx", 75, 96, false, false)],
                  ltx_accepted: false, ltx_licence: L, ffmpeg: null, ram_gb: 36 } };
        vm.vid.prompt = "The laundry flutters gently in a breeze, a pigeon lands on the cobblestones, birdsong";
        vm.vidPickModel("ltx23_q8"); await vm.$nextTick();
        if (vm.vidSetupReady()) window.__errors.push("video-more: ready without the licence and ffmpeg");
        if (document.querySelector(".vid-mods-row") || document.querySelector(".vid-loras")) window.__errors.push("video-more: H3-only rows still shown");
        vm.vidPickModel("wan22_5b"); await vm.$nextTick();
        if (!vm.vidSetupReady()) window.__errors.push("video-more: Wan should be ready to go (Apache, no ffmpeg)");
        vm.vidPickModel("ltx23_q8"); await vm.$nextTick();
        setTimeout(() => { const e = document.querySelector(".vid-more-setup"); if (e) e.scrollIntoView({ block: "start" }); else window.__errors.push("video-more: no setup card"); }, 100);
        if (vm.error) window.__errors.push("video-more error: " + vm.error); }],
      ["i2i-detail-loras", async (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "i2i"; vm.opts.ui_mode = "advanced";
                                      vm.loras = [...(vm.loras || []).filter((l) => !/^HighDetail|^zit_detail/.test(l.name)),
                                                  { name: "zit_detail_v2", family: "zimage", family_name: "Z-Image" },
                                                  { name: "HighDetail_Real HD 2k", family: "flux2", family_name: "FLUX.2 Klein" }];
                                      vm.form.init_image = "/x/pic.jpg"; vm.pickI2iMode("detail"); vm.det.how = "ztile"; vm.det.loras = [];
                                      vm.detLoraAdd("zit_detail_v2"); await vm.$nextTick();
                                      if (vm.detLorasFor().length !== 1) window.__errors.push("i2i-detail-loras: " + JSON.stringify(vm.detLorasFor()));
                                      if (!vm.ownEditLoras().some((l) => l.name === "HighDetail_Real HD 2k")) window.__errors.push("i2i-detail-loras: own edit LoRA");
                                      vm.i2iOwnLora.detail = "HighDetail_Real HD 2k"; await vm.$nextTick();
                                      const c = document.querySelector(".own-lora"); if (!c) window.__errors.push("i2i-detail-loras: no own-lora box"); else c.scrollIntoView({ block: "center" }); }],
      ["i2i-swap-lora", async (vm) => { vm.error = ""; vm.tab = "i2i";
                                      vm.loras = [...(vm.loras || []).filter((l) => !/^HighDetail/.test(l.name)), { name: "HighDetail_Real HD 2k", family: "flux2", family_name: "FLUX.2 Klein" }];
                                      if (!(vm.models || []).some((m) => m.id === "flux2_klein_mlx_q4")) vm.models = [...vm.models, { id: "flux2_klein_mlx_q4", family: "flux2", engine: "mlx", label: "FLUX.2 Klein 4B", cached: true, downloaded: true }]; vm.pickI2iMode("faceswap"); vm.i2iOwnLora.swap = "HighDetail_Real HD 2k"; await vm.$nextTick();
                                      const c = [...document.querySelectorAll(".own-lora")].pop(); if (!c) window.__errors.push("i2i-swap-lora: no box"); else c.scrollIntoView({ block: "center" });
                                      const k = (vm.models || []).find((m) => m.id === "flux2_klein_mlx_q4"); vm.form.swap.face = "/x/face.jpg"; localStorage.setItem("protoart.swapConsent", "true");
                                      await vm.i2iLoraToEdit("swap");
                                      if (vm.form.i2i_mode !== "edit" || vm.form.edit_model !== "flux2_klein_mlx_q4" || (vm.form.edit_refs || [])[0] !== "/x/face.jpg" || !(vm.form.edit_loras || []).some((l) => l.name === "HighDetail_Real HD 2k")) window.__errors.push("i2i-swap-lora: set up " + vm.error); }],
      ["i2i-headswap-own", async (vm) => { vm.error = ""; vm.tab = "i2i";
                                      vm.loras = [...(vm.loras || []).filter((l) => !/^my_headswap/.test(l.name)), { name: "my_headswap_klein", family: "flux2", family_name: "FLUX.2 Klein" }];
                                      if (!(vm.models || []).some((m) => m.id === "flux2_klein_mlx_q4")) vm.models = [...vm.models, { id: "flux2_klein_mlx_q4", family: "flux2", engine: "mlx", label: "FLUX.2 Klein 4B", cached: true }];
                                      vm.form.init_image = "/x/pic.jpg"; vm.pickHeadSwap(); await vm.$nextTick();
                                      vm.setRecipeOwn(vm.editRecipe(), "my_headswap_klein"); await vm.$nextTick();
                                      const a = vm.recipeEditArgs();
                                      if (!a.loras || a.loras[0].name !== "my_headswap_klein" || a.edit_model !== "flux2_klein_mlx_q4" || a.recipe !== "head_swap") window.__errors.push("i2i-headswap-own: " + JSON.stringify(a));
                                      await new Promise((ok) => setTimeout(ok, 600)); if (!vm.loras.some((l) => l.name === "my_headswap_klein")) vm.loras = [...vm.loras, { name: "my_headswap_klein", family: "flux2", family_name: "FLUX.2 Klein" }]; await vm.$nextTick();
                                      const r = document.querySelector(".recipe-own"); if (!r) window.__errors.push("i2i-headswap-own: no LoRA menu"); else r.scrollIntoView({ block: "center" }); }],
      ["lora-type-fix", async (vm) => { vm.error = ""; vm.tab = "i2i";
                                      vm.loras = [...(vm.loras || []).filter((l) => !/^my_headswap/.test(l.name)), { name: "my_headswap_klein", key: "lora:my_headswap_klein", family: "sdxl", family_name: "SDXL" }];
                                      vm.pickHeadSwap(); await vm.$nextTick();
                                      const b = document.querySelector(".recipe-own .lt-link"); if (!b) { window.__errors.push("lora-type-fix: no link by the head-swap LoRA menu"); return; }
                                      b.click(); await new Promise((ok) => setTimeout(ok, 600));
                                      if (!vm.loras.some((l) => l.name === "my_headswap_klein")) vm.loras = [...vm.loras, { name: "my_headswap_klein", key: "lora:my_headswap_klein", family: "sdxl", family_name: "SDXL" }];
                                      vm.ltFix.q = "headswap"; vm.ltFix.name = "my_headswap_klein"; await vm.$nextTick();
                                      if (!document.querySelector(".lt-win .lt-types")) window.__errors.push("lora-type-fix: no type buttons"); }],
      ["sampler-groups-amodal", async (vm) => { vm.error = ""; vm.tab = "i2i";
                                      const fake = [{ id: "flow_euler", label: "The model's own", default: true }, { id: "euler_a", label: "Euler A (Euler Ancestral)" }, { id: "dpmpp_2m", label: "DPM++ 2M", note: "best detail" },
                                                    { id: "unipc", label: "UniPC", factor: 0.75 }, { id: "euler_substep", label: "Euler Substep (under 10 steps)", note: "the fastest" }, { id: "er_sde", label: "ER-SDE" }, { id: "dpmpp_2m_ays", label: "DPM++ 2M AYS" }, { id: "ddim", label: "DDIM" }];
                                      vm.flowSamplerCache = { ...vm.flowSamplerCache, "flux2|mlx": fake };
                                      const g = vm.stepSamplerMenu(fake, { id: "flux2_klein9b_mlx_q4", family: "flux2", defaults: { steps: 4 } });
                                      if (!g.length || !/Fastest for FLUX.2 Klein/.test(g[0].label) || g[0].items[0].id !== "euler_substep") window.__errors.push("sampler groups: " + JSON.stringify(g.map((x) => x.label)));
                                      vm.form.init_image = "/x/pic.jpg"; vm.pickI2iMode("edit"); vm.pickEditRecipe("tf_amodal"); await vm.$nextTick();
                                      const a = vm.recipeEditArgs(); if (a.recipe !== "tf_amodal" || a.edit_model !== "flux2_klein9b_mlx_q4") window.__errors.push("amodal args " + JSON.stringify(a));
                                      if (!/amodal segmentation mask of/.test(vm.form.prompt || "")) window.__errors.push("amodal prompt: " + vm.form.prompt);
                                      const sel = document.querySelector(".i2i-sampler"); if (sel) sel.scrollIntoView({ block: "center" });
                                      const og = sel ? [...sel.querySelectorAll("optgroup")].map((o) => o.label + ": " + [...o.querySelectorAll("option")].map((x) => x.textContent).join(" | ")) : [];
                                      if (!og.length || !/⚡ Fastest/.test(og[0])) window.__errors.push("i2i sampler menu: " + JSON.stringify(og)); }],
      ["chain-qr", async (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.flow.tpl = false; vm.flowUi.more = false; vm.flowUi.saving = false; vm.tab = "flow";
                                      vm.flow.nodes = []; vm.flow.links = []; vm.flow.msg = "";
                                      const a = vm.flowAdd("pic", { x: 40, y: 40 }, false); a.path = "/tmp/a.png";
                                      vm.flow.tplAdd = true; vm.flowTemplate("qrart");
                                      const q = vm.flow.nodes.find((n) => n.type === "qr"); if (q) q.prompt = "https://example.com";
                                      await vm.$nextTick(); await new Promise((r) => setTimeout(r, 60));
                                      if (!vm.flow.nodes.some((n) => n.id === a.id)) window.__errors.push("chain-qr: the template cleared the canvas");
                                      if (!document.querySelector(".fn-qr-prev")) window.__errors.push("chain-qr: no QR preview");
                                      vm.flowTemplate("qrklein"); await vm.$nextTick(); await new Promise((r) => setTimeout(r, 300)); if (!vm.flow.nodes.some((n) => n.recipe === "tf_illusion")) window.__errors.push("chain-qr: qrklein");
                                      vm.flowUi.picked = [q.id]; vm.flowPickedOff(true);
                                      if (!q.off || a.off) window.__errors.push("chain-qr: picked workflow off");
                                      vm.flowPickedOff(false); vm.flowUi.picked = []; }],
      ["create-lookpic", async (vm) => { vm.tab = "create"; vm.queue = [];
                                      const z = vm.models.find((m) => m.family === "zimage"); if (z) { vm.form.model = z.id; vm.onModelChange && vm.onModelChange(); }
                                      vm.lookPic.path = "/tmp/a.png"; vm.lookPic.words = "watercolour on rough paper, soft pastel light"; vm.form.prompt = "a fox in a forest";
                                      await vm.$nextTick(); const sec = document.querySelector(".lookpic"); if (!sec) return window.__errors.push("create-lookpic: no section");
                                      sec.scrollIntoView(); vm.lookPicInsert();
                                      if (!/fox in a forest\. watercolour/.test(vm.form.prompt)) window.__errors.push("create-lookpic: " + vm.form.prompt); }],
      ["chain-hidden", async (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.flow.tpl = false; vm.flowUi.more = false; vm.flowUi.saving = false; vm.tab = "flow";
                                      vm.flow.nodes = []; vm.flow.links = []; vm.flow.msg = ""; vm.flowUi.add = true;
                                      const _pick = vm.flowPickPicture; vm.flowPickPicture = () => {};
                                      await vm.$nextTick(); if (!document.querySelector(".flow-add-illusion")) window.__errors.push("chain-hidden: no ＋ 🌀 Hidden picture button");
                                      const e = vm.flowAddIllusion(); vm.flowPickPicture = _pick; vm.flowUi.add = false;
                                      vm.flowIllusionScene(e, "a beautiful Italian village"); vm.flowIllusionVisible(e, 1.5);
                                      await vm.$nextTick(); await new Promise((r) => setTimeout(r, 100));
                                      if (!document.querySelector(".fn-illusion")) window.__errors.push("chain-hidden: no Hidden picture panel");
                                      if (!/Italian village/.test(e.prompt) || e.recipe !== "tf_illusion" || e.recipeWeight !== 1.5) window.__errors.push("chain-hidden: " + e.prompt + " " + e.recipeWeight);
                                      if (vm.flow.links.length !== 1) window.__errors.push("chain-hidden: not cabled");
                                      // typing in Hide it in while the chain runs: kept (the box was disabled, and a re-draw put the old scene back)
                                      vm.flow.running = true; await vm.$nextTick();
                                      const box = document.querySelector(".fn-ill-scene");
                                      if (!box || box.disabled) window.__errors.push("chain-hidden: scene box locked while running");
                                      else { box.value = "a clothing line with laundry"; box.dispatchEvent(new Event("input", { bubbles: true })); vm.flow.msg = "re-draw"; await vm.$nextTick();
                                             if (box.value !== "a clothing line with laundry" || !/clothing line/.test(e.prompt)) window.__errors.push("chain-hidden: typed scene lost: " + box.value); }
                                      vm.flow.running = false;
                                      e.prompt = "turn the image into a snowy harbour while preserving the outlines and shapes of the original image"; vm.flowIllusionFromWords(e);
                                      if (e.scene !== "a snowy harbour") window.__errors.push("chain-hidden: words → scene " + e.scene);
                                      // 1 Pick a shape, as in Image to image: 🖼 Your own with ⬛ Threshold, then 🔤 Word (no cable needed)
                                      const er = vm.flow.nodes.find((x) => x.id === e.id);  // (the step as the page has it: changes to it re-draw)
                                      if (vm.flowIllHow(er) !== "pic" || !document.querySelector(".fn-ill-how")) window.__errors.push("chain-hidden: no Pick a shape");
                                      vm.flowIllSet(er, "thrOn", true); await vm.$nextTick();
                                      if (!document.querySelector('.fn-illusion input[aria-label="Threshold"]')) window.__errors.push("chain-hidden: no Threshold slider");
                                      vm.flowIllSet(er, "how", "word"); vm.flowIll(er).word = "LOVE"; vm.flowSave();
                                      vm.flow.links = []; await vm.$nextTick(); vm.flowIllPrevUrl(er); await new Promise((r) => setTimeout(r, 400)); await vm.$nextTick();
                                      if (!document.querySelector(".fn-ill-prev")) window.__errors.push("chain-hidden: no shape preview");
                                      if (/Cable a picture/.test(vm.flowProblem(er) || "")) window.__errors.push("chain-hidden: a Word still asks for a cable");
                                      vm.flowIllSet(er, "how", "ready"); await vm.$nextTick(); await new Promise((r) => setTimeout(r, 100));
                                      if (!document.querySelector(".fn-ill-ready")) window.__errors.push("chain-hidden: ready panel missing, how=" + vm.flowIllHow(er) + " n=" + vm.shapeList().length);
                                      if (!document.querySelector(".fn-ill-ready button")) window.__errors.push("chain-hidden: no ready shapes");
                                      vm.flowIllSet(er, "how", "word"); await vm.$nextTick(); await new Promise((r) => setTimeout(r, 300));
                                      const en = document.querySelector(".fn-illusion .fn-ill-scene + .fn-ill-row"); if (en) en.scrollIntoView({ block: "center" }); await new Promise((r) => setTimeout(r, 200)); }],
      ["chain-style-ipa", async (vm) => { vm.queue = []; vm.tab = "flow"; vm.flow.nodes = []; vm.flow.links = []; vm.flow.msg = ""; vm.flow.tpl = false;
                               vm.flowTemplate("style", false);
                               const pics = vm.flow.nodes.filter((x) => x.type === "pic"), rd = vm.flow.nodes.find((x) => x.type === "redraw");
                               if (pics.length !== 2 || !rd || !rd.refOn) window.__errors.push("chain-style-ipa: needs two pictures and a Redraw with its reference on");
                               else {
                                 const toIn = vm.flow.links.find((l) => l.to === rd.id && !l.port), toRef = vm.flow.links.find((l) => l.to === rd.id && l.port === "ref");
                                 if (!toIn || !toRef || toIn.from === toRef.from) window.__errors.push("chain-style-ipa: base → In and style → reference not wired " + JSON.stringify(vm.flow.links));
                               }
                               vm.flow.nodes = []; vm.flow.links = []; vm.flowTemplate("styleeasy", false);
                               if (!vm.flow.nodes.some((x) => x.type === "style") || vm.flow.nodes.filter((x) => x.type === "pic").length !== 2) window.__errors.push("chain-style-ipa: Copy a style: Easy steps");
                               vm.flow.nodes = []; vm.flow.links = []; vm.flowTemplate("threestyles", false);
                               { const ed = vm.flow.nodes.filter((x) => x.type === "edit"), pc = vm.flow.nodes.find((x) => x.type === "pic");
                                 if (ed.length !== 3 || !pc || ed.some((e) => !vm.flow.links.some((l) => l.from === pc.id && l.to === e.id)) || ed.some((e) => !(e.prompt || "").includes("only the way it is drawn")))
                                   window.__errors.push("chain-style-ipa: 3 styles template " + JSON.stringify(ed.map((e) => [e.id, (e.prompt || "").slice(0, 30)]))); }
                               { const base = vm.models.find((m) => m.family === "flux2") || vm.models[0], had = vm.models.slice();
                                 vm.models = [...had, Object.assign({}, base, { id: "flux2_klein9b_mlx_q4", family: "flux2", label: "FLUX.2 Klein 9B", cached: true })];
                                 vm.flow.nodes = []; vm.flow.links = []; vm.flowTemplate("threestyles", false);
                                 const ms = vm.flow.nodes.filter((x) => x.type === "edit").map((e) => e.model);
                                 if (ms.length !== 3 || ms.some((m) => m !== "flux2_klein9b_mlx_q4")) window.__errors.push("chain-style-ipa: 3 styles should start on Klein 9B " + JSON.stringify(ms));
                                 vm.models = had; }
                               vm.flow.nodes = []; vm.flow.links = []; vm.flowTemplate("snapback", false);
                               { const ed = vm.flow.nodes.find((x) => x.type === "edit"), sb = vm.flow.nodes.find((x) => x.type === "snapback");
                                 if (!ed || !sb || !vm.flow.links.some((l) => l.from === ed.id && l.to === sb.id)) window.__errors.push("chain-style-ipa: snapback template");
                                 else { ed.before = "/tmp/before.png"; if (vm.flowBeforeOf(sb) !== "/tmp/before.png") window.__errors.push("chain-style-ipa: SnapBack's original should be the edit's Before");
                                        if (!vm.flowPorts(sb).some((p) => p.key === "original" && p.optional)) window.__errors.push("chain-style-ipa: SnapBack has no optional original port"); } }
                               vm.flow.nodes = []; vm.flow.links = []; vm.flowTemplate("retrotv", false);
                               { const e = vm.flow.nodes.find((x) => x.type === "edit");
                                 if (!e || e.recipe !== "tf_retro_tv" || !(e.prompt || "").includes("late-1970s TV movie") || !vm.flowRecipes().some((r) => r.id === "tf_retro_tv"))
                                   window.__errors.push("chain-style-ipa: retro TV template " + JSON.stringify(e && [e.recipe, (e.prompt || "").slice(0, 40)])); }
                               await vm.$nextTick(); }],
      ["lineart", async (vm) => { vm.queue = []; vm.tab = "flow"; vm.flow.nodes = []; vm.flow.links = []; vm.flow.msg = ""; vm.flow.tpl = false;
                               // ✒️ the templates, the 🖌 step's line art settings, and a headless run that saves a see-through PNG
                               if (!vm.FLOW_TPL_CATS.some((c) => c.id === "lines") || vm.FLOW_TEMPLATES.filter((t) => t.cat === "lines").length < 5) window.__errors.push("lineart: no Line art & colouring templates");
                               vm.flowTemplate("coloringpage", false);
                               const st = vm.flow.nodes.find((x) => x.type === "paint");
                               if (!st || st.look !== "lineart" || !vm.flow.nodes.some((x) => x.type === "edit" && /colouring book/.test(x.prompt || ""))) window.__errors.push("lineart: colouring page template steps");
                               if (st) { st.showOpts = true; vm.flowSel = st.id; }
                               await vm.$nextTick(); await new Promise((r) => setTimeout(r, 150));
                               const txt = document.body.textContent;
                               if (!/See-through background/.test(txt) || !/Solid blacks/.test(txt) || !/Darkness → see-through/.test(txt)) window.__errors.push("lineart: no line art settings on the 🖌 step");
                               const cv = document.createElement("canvas"); cv.width = 240; cv.height = 160; const g = cv.getContext("2d");
                               g.fillStyle = "#fff"; g.fillRect(0, 0, 240, 160); g.fillStyle = "#7ab"; g.fillRect(30, 30, 100, 100);
                               g.strokeStyle = "#111"; g.lineWidth = 3; g.beginPath(); g.arc(80, 80, 40, 0, 7); g.stroke();
                               const bytes = new Uint8Array(await (await new Promise((r) => cv.toBlob(r))).arrayBuffer());
                               const oldR = vm.readImageBytes, old = window.call; let sent = null;
                               vm.readImageBytes = async () => bytes;
                               window.call = async (cmd, a) => { if (cmd === "adjust_save") { sent = a; return { id: 1, path: "/tmp/la.png", width: 240, height: 160 }; } return old(cmd, a); };
                               try {
                                 await vm.paintHeadless("/tmp/d.png", "lineart", { method: "find" });
                                 if (!sent) throw new Error("not saved");
                                 const im = new Image(); im.src = "data:image/png;base64," + sent.data_b64; await im.decode();
                                 const c2 = document.createElement("canvas"); c2.width = im.width; c2.height = im.height; const x2 = c2.getContext("2d"); x2.drawImage(im, 0, 0);
                                 const a = (px, py) => x2.getImageData(Math.round(px * im.width / 240), Math.round(py * im.height / 160), 1, 1).data[3];
                                 if (!(a(120, 80) > 150)) window.__errors.push("lineart: the line isn't kept " + a(120, 80));
                                 if (a(60, 60) > 30 || a(200, 140) > 30) window.__errors.push("lineart: the fill or the paper isn't see-through " + a(60, 60) + " " + a(200, 140));
                               } catch (e) { window.__errors.push("lineart: headless run failed: " + e.message); }
                               finally { vm.readImageBytes = oldR; window.call = old; }
                               if (!vm.QUICK_TOOLS.some((q) => q.id === "lineart")) window.__errors.push("lineart: no quick tool");
                               const ER = typeof EDIT_RECIPES !== "undefined" ? EDIT_RECIPES : [];
                               if (!["tf_fx_lineart", "tf_fx_sketchclean", "tf_fx_colorin"].every((id) => ER.some((r) => r.id === id))) window.__errors.push("lineart: Restyle looks missing"); }],
      ["chain-mockup3d", async (vm) => { vm.queue = []; vm.tab = "flow"; vm.flow.nodes = []; vm.flow.links = []; vm.flow.msg = ""; vm.flow.tpl = false;
                                      vm.flowTemplate("anglemockup", false);
                                      let st = vm.flow.nodes.find((x) => x.type === "tool" && x.tool === "mockup3d");
                                      if (!st) { const p = vm.flowAdd("pic", { x: 30, y: 40 }, false); st = vm.flowAdd("tool", { x: 380, y: 40 }, false); st.tool = "mockup3d"; vm.flow.links.push({ from: p.id, to: st.id }); }
                                      if (!vm.FLOW_TPL_CATS.some((c) => c.id === "mockup") || vm.FLOW_TEMPLATES.filter((t) => t.cat === "mockup").length < 4) window.__errors.push("chain-mockup3d: no Mockups & angles templates");
                                      const sr = vm.flow.nodes.find((x) => x.id === st.id); sr.showOpts = true;
                                      const an = vm.flowAdd("tool", { x: 760, y: 40 }, false); an.tool = "angle"; const ar = vm.flow.nodes.find((x) => x.id === an.id); ar.showOpts = true;
                                      await vm.$nextTick(); await new Promise((r) => setTimeout(r, 150));
                                      const txt = [...document.querySelectorAll(".fn-opts")].map((e) => e.textContent).join(" ");
                                      if (!/Garment/.test(txt) || !/Seen from/.test(txt)) window.__errors.push("chain-mockup3d: no 3D Mockup settings");
                                      if (!/Which side/.test(txt) || !/How high/.test(txt)) window.__errors.push("chain-mockup3d: no camera angle settings");
                                      // the headless render: a picture on the tee, snapshot sent to mockup3d_save
                                      const cv = document.createElement("canvas"); cv.width = cv.height = 64; const g = cv.getContext("2d"); g.fillStyle = "#c00"; g.fillRect(0, 0, 64, 64);
                                      const bytes = new Uint8Array(await (await new Promise((r) => cv.toBlob(r))).arrayBuffer());
                                      const oldR = vm.readImageBytes, old = window.call; let sent = null;
                                      vm.readImageBytes = async () => bytes;
                                      window.call = async (cmd, a) => { if (cmd === "mockup3d_save") { sent = a; return { id: 1, path: "/tmp/m3.png" }; } return old(cmd, a); };
                                      try { const rec = await vm.gm3Render("/tmp/design.png", { garment: "tee", side: "front", view: "three" });
                                            if (!rec || rec.path !== "/tmp/m3.png" || !sent || !/^data:image\/png/.test(sent.data || "") || sent.look.view !== "three") window.__errors.push("chain-mockup3d: render not saved");
                                      } catch (e) { window.__errors.push("chain-mockup3d: render failed: " + e.message); }
                                      finally { vm.readImageBytes = oldR; window.call = old; }
                                      // 📐 Straighten: Auto's leaning edges → a correction → perspective_save
                                      const stn = vm.flowAdd("tool", { x: 30, y: 700 }, false); stn.tool = "straighten";
                                      const oldD = vm.flowDims, old2 = window.call; let saved = null;
                                      vm.flowDims = async () => [1000, 800];
                                      window.call = async (cmd, a) => { if (cmd === "perspective_auto") return { v: [[[200, 100], [240, 700]], [[800, 100], [760, 700]]] };
                                                                        if (cmd === "perspective_save") { saved = a; return { id: 2, path: "/tmp/st.png" }; } return old2(cmd, a); };
                                      try { const rec = await vm.flowStep(vm.flow.nodes.find((x) => x.id === stn.id), { path: "/tmp/b.png" }, {});
                                            if (!rec || rec.path !== "/tmp/st.png" || !saved || !Array.isArray(saved.src) || saved.mode !== "v") window.__errors.push("chain-mockup3d: straighten " + JSON.stringify(saved && saved.mode)); }
                                      catch (e) { window.__errors.push("chain-mockup3d: straighten failed: " + e.message); }
                                      finally { vm.flowDims = oldD; window.call = old2; }
                                      // 🖌 the Inpaint template: Select's mask and Change 100% reach the redraw job
                                      vm.flow.nodes = []; vm.flow.links = []; vm.flowTemplate("inpaintfast", false);
                                      const rd = vm.flow.nodes.find((x) => x.type === "redraw");
                                      if (!rd || rd.strength !== 1 || !vm.flow.nodes.some((x) => x.type === "select")) window.__errors.push("chain-mockup3d: no inpaint template");
                                      else { const fm = vm.models.find((x) => x.engine === "mlx" && x.family === "zimage") || vm.models.find((x) => x.family === "sd15");
                                             rd.model = fm ? fm.id : rd.model; const oldRun = vm.runJob; let got = null;
                                             vm.runJob = async (cmd, a) => { got = [cmd, a]; return { id: 3, path: "/tmp/r.png" }; };
                                             try { await vm.flowStep(vm.flow.nodes.find((x) => x.id === rd.id), { path: "/tmp/p.png", mask: "data:image/png;base64,AAAA" }, {}); }
                                             catch (e) { window.__errors.push("chain-mockup3d: inpaint redraw failed: " + e.message); }
                                             finally { vm.runJob = oldRun; }
                                             if (!got || got[0] !== "generate" || got[1].mask !== "data:image/png;base64,AAAA" || got[1].strength !== 1) window.__errors.push("chain-mockup3d: inpaint args " + JSON.stringify(got && [got[0], got[1].strength, !!got[1].mask])); } }],
      ["i2i-inpaint-list", async (vm) => { vm.tab = "i2i"; vm.form.i2i_mode = "inpaint"; await vm.$nextTick(); const g = vm.i2iModelGroups;
                                      if (!Array.isArray(g)) window.__errors.push("i2i-inpaint-list: no groups"); vm.form.i2i_mode = "edit"; await vm.$nextTick(); }],
      ["pic-likeness", async (vm) => { vm.tab = "i2i"; vm.form.i2i_mode = "edit"; await vm.$nextTick(); await new Promise((r) => setTimeout(r, 150));
                                      if (vm.picLikenessOn() && !document.querySelector(".pic-likeness")) window.__errors.push("pic-likeness: no slider in Edit with words");
                                      vm.form.pic_likeness = 1.5; const a = vm.likenessArgs(); if (vm.picLikenessOn() && a.picture_likeness !== 1.5) window.__errors.push("pic-likeness: not sent " + JSON.stringify(a));
                                      vm.form.pic_likeness = 1; }],
      ["brush-accuracy", async (vm) => {
        // 🖌 Compose's brush (Place on a surface / Double exposure): a pointer press at a known spot → where the mask darkens
        const mk = async (w, h, col) => { const c = document.createElement("canvas"); c.width = w; c.height = h; const x = c.getContext("2d"); x.fillStyle = col; x.fillRect(0, 0, w, h); return createImageBitmap(c); };
        vm.paint = null; vm.cpsOpen("double", ""); vm.cpsSet("base", await mk(900, 600, "#246"), "", "a.jpg"); vm.cpsSet("top", await mk(900, 600, "#c84"), "", "b.jpg");
        await new Promise((r) => setTimeout(r, 400)); vm.cps.painting = true; vm.cps.o.brushHide = true; vm.cps.o.brush = 0.03; await vm.$nextTick();
        const res = [];
        for (const z of [1, 0.5, 2]) {
          vm.cps.zoom = z; vm.cpsMaskClear ? vm.cpsMaskClear() : null; await vm.$nextTick(); await new Promise((r) => setTimeout(r, 120));
          const cv = vm.$refs.cpsCanvas, st = document.querySelector(".cps-stage"), b = cv.getBoundingClientRect();
          const fx = 0.3, fy = 0.6, X = b.left + b.width * fx, Y = b.top + b.height * fy;
          const ev = (t, x, y) => new PointerEvent(t, { clientX: x, clientY: y, bubbles: true, pointerId: 1, buttons: t === "pointerup" ? 0 : 1 });
          const hit = document.elementFromPoint(X, Y);
          (hit && st.contains(hit) ? hit : st).dispatchEvent(ev("pointerdown", X, Y)); window.dispatchEvent(ev("pointerup", X, Y));
          const d = vm.cpsMaskDarkest();
          res.push({ z, inView: !!(hit && st.contains(hit)), got: d && [+d[0].toFixed(3), +d[1].toFixed(3), d[2]] });
          if (!d || Math.abs(d[0] - fx) > 0.01 || Math.abs(d[1] - fy) > 0.01) window.__errors.push("brush-accuracy: compose zoom " + z + " painted at " + JSON.stringify(d) + " not " + fx + "," + fy);
        }
        // a quick stroke (two far-apart pointer moves): painted all the way between, not in separate dots
        vm.cps.zoom = 1; vm.cpsMaskClear(); await vm.$nextTick(); await new Promise((r) => setTimeout(r, 100));
        { const cv = vm.$refs.cpsCanvas, st = document.querySelector(".cps-stage"), b = cv.getBoundingClientRect();
          const P = (fx, fy) => [b.left + b.width * fx, b.top + b.height * fy];
          const ev = (t, [x, y]) => new PointerEvent(t, { clientX: x, clientY: y, bubbles: true, pointerId: 1, buttons: t === "pointerup" ? 0 : 1 });
          st.dispatchEvent(ev("pointerdown", P(0.2, 0.5))); window.dispatchEvent(ev("pointermove", P(0.5, 0.5))); window.dispatchEvent(ev("pointermove", P(0.8, 0.5))); window.dispatchEvent(ev("pointerup", P(0.8, 0.5)));
          const v = [0.2, 0.3, 0.35, 0.42, 0.5, 0.6, 0.65, 0.72, 0.8].map((x) => vm.cpsMaskAt(x, 0.5));
          res.push({ stroke: v });
          if (Math.max(...v) > 130) window.__errors.push("brush-accuracy: a quick stroke left gaps / too faint " + JSON.stringify(v)); }
        vm.cpsClose();
        // 🖌 Image to image's brush (Inpaint, Edit with words, 🧷 Wrap, Keep what I paint): at Fit, zoomed in and moved
        { const c = document.createElement("canvas"); c.width = 800; c.height = 600; const x = c.getContext("2d"); x.fillStyle = "#678"; x.fillRect(0, 0, 800, 600);
          const url = c.toDataURL(), oldUrl = vm.fileUrl; vm.fileUrl = (p) => (p === "/tmp/brush.png" ? url : oldUrl(p));
          vm.tab = "i2i"; vm.setI2iMode("inpaint"); vm.form.init_image = "/tmp/brush.png"; await vm.$nextTick(); await new Promise((r) => setTimeout(r, 500));
          vm.setMaskTool("brush"); vm.mask.size = 20;
          for (const [z, pan] of [[1, [0, 0]], [2, [0, 0]], [3, [-120, -60]]]) {
            vm.maskClear(); vm.zoom.i2iSrc.z = z; vm.zoom.i2iSrc.x = pan[0]; vm.zoom.i2iSrc.y = pan[1]; await vm.$nextTick(); await new Promise((r) => setTimeout(r, 120));
            const cv = vm.$refs.maskCanvas, b = cv.getBoundingClientRect();
            const vis = cv.parentElement.closest(".i2i-src, .mask-editor") || cv.parentElement; const vb = vis.getBoundingClientRect();
            const X = Math.max(b.left, vb.left) + 40, Y = Math.max(b.top, vb.top) + 40;  // (a spot that's on screen)
            const fx = (X - b.left) / b.width, fy = (Y - b.top) / b.height;
            const ev = (t) => new PointerEvent(t, { clientX: X, clientY: Y, bubbles: true, pointerId: 2, buttons: t === "pointerup" ? 0 : 1 });
            cv.dispatchEvent(ev("pointerdown")); cv.dispatchEvent(ev("pointerup"));  // (a made-up pointer: its capture is refused, the stroke still paints)
            const g = cv.getContext("2d"), px = Math.round(fx * cv.width), py = Math.round(fy * cv.height);
            const a = g.getImageData(px, py, 1, 1).data[3], off = g.getImageData(Math.min(cv.width - 1, px + 60), py, 1, 1).data[3];
            res.push({ i2i: z, a, off, w: cv.width, h: cv.height, b: [Math.round(b.left), Math.round(b.top), Math.round(b.width), Math.round(b.height)], X: Math.round(X), Y: Math.round(Y), hit: (document.elementFromPoint(X, Y) || {}).tagName, tool: vm.mask.tool, data: !!vm.mask.data });
            if (a < 200 || off > 0) window.__errors.push("brush-accuracy: Image to image brush at zoom " + z + " painted " + a + " under the pointer, " + off + " beside it");
          }
          vm.zoomReset("i2iSrc"); vm.maskClear(); vm.fileUrl = oldUrl; vm.form.init_image = ""; }
        console.error("BRUSH " + JSON.stringify(res)); }],
      ["mock3d-library", async (vm) => { vm.queue = []; vm.gm3.open = true; await vm.$nextTick(); vm.libPicker.open = true; await vm.$nextTick(); await new Promise((r) => setTimeout(r, 150));
                                      const lp = document.querySelector(".lib-pick-back"), m3 = document.querySelector(".m3d-back");
                                      const z = (el) => +getComputedStyle(el).zIndex || 0;
                                      if (!lp || !m3 || z(lp) <= z(m3)) window.__errors.push("mock3d-library: the Library is behind the 3D Mockup (" + (lp && z(lp)) + " vs " + (m3 && z(m3)) + ")");
                                      vm.libPicker.open = false; vm.gm3.open = false; await vm.$nextTick(); }],
      ["chain-two-workflows", async (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.flow.tpl = false; vm.flowUi.more = false; vm.flowUi.saving = false; vm.tab = "flow";
                                      vm.flow.nodes = []; vm.flow.links = []; vm.flow.msg = "";
                                      const a = vm.flowAdd("pic", { x: 40, y: 40 }, false); a.path = "/tmp/a.png";
                                      const b = vm.flowAdd("tool", { x: 340, y: 40 }, false); b.tool = "enhance"; vm.flow.links.push({ from: a.id, to: b.id });
                                      const c = vm.flowAdd("tool", { x: 700, y: 40 }, false); c.tool = "enhance"; c.bypass = true;
                                      const d = vm.flowAdd("tool", { x: 700, y: 330 }, false); d.tool = "enhance";
                                      await vm.$nextTick();
                                      if (vm.flowBlocked()) window.__errors.push("chain-two-workflows: blocked by " + vm.flowBlocked());
                                      if (document.querySelectorAll(".fn-rungroup").length < 2) window.__errors.push("chain-two-workflows: ▶▶ buttons " + document.querySelectorAll(".fn-rungroup").length); }],
      ["chain-make-size", async (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.flow.tpl = false; vm.flowUi.more = false; vm.flowUi.saving = false; vm.tab = "flow";
                                      vm.flow.nodes = []; vm.flow.links = []; const n = vm.flowAdd("make", { x: 40, y: 40 }, false);
                                      const m = vm.flowModels("make")[0]; if (m) n.model = m.id;
                                      vm.flowMakeSizeSet(n, "2:3", 1024); await vm.$nextTick();
                                      const z = vm.flowMakeSize(n); if (!z || z.w >= z.h) window.__errors.push("chain-make-size: " + JSON.stringify(z));
                                      if (!document.querySelector(".fn-size")) window.__errors.push("chain-make-size: no Size row");
                                      vm.flowMakeSizeSet(n, "custom"); vm.flowMakeSizeCustom(n, "w", 1000); vm.flowMakeSizeCustom(n, "h", 1400); await vm.$nextTick();
                                      if (document.querySelectorAll(".fn-size-in").length !== 2 || vm.flowMakeSize(n).w !== 1008) window.__errors.push("chain-make-size: custom"); }],
      ["chain-lora-slider", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.flow.tpl = false; vm.flowUi.more = false; vm.flowUi.saving = false; vm.tab = "flow";
                                      vm.flow.nodes = []; vm.flow.links = []; const n = vm.flowAdd("edit", { x: 40, y: 40 }, false);
                                      n.loras = [{ name: "flux2-klein-9b-real-slider-v2", weight: 0.8 }, { name: "Detail_Klein-9b_s700", weight: 1 }];
                                      vm.flowLoraMove(n, 0, 1); if (n.loras[0].name !== "Detail_Klein-9b_s700") window.__errors.push("chain-lora: move");
                                      vm.setLoraDefaultWeight("Detail_Klein-9b_s700", 0.65); vm.flowLoraRemove(n, 0); vm.flowLoraAdd(n, "Detail_Klein-9b_s700");
                                      const d = n.loras.find((l) => l.name === "Detail_Klein-9b_s700"); if (!d || d.weight !== 0.65) window.__errors.push("chain-lora: default weight " + (d && d.weight)); }],
      ["chain-mine", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.tab = "flow"; vm.flow.tpl = true; vm.flow.tplCat = "mine";
                               vm.flow.mine = [{ name: "Klein depth edit", steps: 6, source: "ComfyUI workflow", saved: 1796700000 },
                                               { name: "My portrait upscale", steps: 3, source: "", saved: 1796600000 }];
                               vm.flowUi.saving = true; vm.flowUi.saveName = "My portrait upscale"; }],
      ["chain-mine-stack", async (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.tab = "flow"; vm.flowUi.saving = false; vm.flowTemplate("expand", false);
                                           const tail = vm.flow.nodes.find((n) => n.type !== "pic" && !vm.flow.links.some((l) => l.from === n.id));
                                           const before = vm.flow.nodes.length; vm.flow.tplAdd = true; vm.flow.tplJoin = true;
                                           await vm.flowOpenMine({ name: "Pose1" });
                                           const edit = vm.flow.nodes[vm.flow.nodes.length - 1];
                                           const ok = vm.flow.nodes.length === before + 2 && edit.type === "edit"
                                             && vm.flow.links.some((l) => l.from === tail.id && l.to === edit.id && !l.port)
                                             && vm.flow.links.some((l) => l.to === edit.id && l.port === "guide" && l.from !== tail.id);
                                           if (!ok) window.__errors.push("chain-mine-stack: the saved chain wasn't cabled to the canvas's last picture");
                                           vm.flow.tplAdd = false; }],
      ["models-licence-check", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.tab = "models";
                                         vm.modelCheck = { sd15: { checked: 9, skipped: 0, bad: [{ repo: "x/y", blob: "/b/1", files: ["unet/diffusion_pytorch_model.fp16.safetensors"], size: 3.4e9 }] } }; }],
      ["chain-mine-order", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.tab = "flow"; vm.flowUi.saving = false; vm.flow.tpl = true; vm.flow.tplCat = "mine"; vm.flowUi.tplQ = "";
                                     const mk = (n) => ({ name: n, steps: 3, source: "", saved: 1796700000 });
                                     vm.flow.mine = ["A", "B", "C", "D"].map(mk);
                                     vm.flowMineMove("D", "A");            // D before A
                                     vm.flowMineMove("A", "C", true);      // A after C
                                     const got = vm.flow.mine.map((c) => c.name).join("");
                                     const again = vm.flowMineSorted(["A", "B", "C", "D", "E"].map(mk)).map((c) => c.name).join("");  // E is new: first
                                     if (got !== "DBCA" || again !== "EDBCA") window.__errors.push("chain-mine-order: " + got + " / " + again);
                                     vm.flowUi.mineDrag = "B"; vm.flowUi.mineOver = { name: "C", after: false }; }],
      ["video-clips-clear", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "video";
                                      vm.vid.st = { accepted: true, ready: true, reader_ready: true, download_gb: 0, four: true, sizes: [], lengths: [], steps: 8, fast: { ready: true }, fast3: { ready: true, steps: 3 } };
                                      const clip = (id) => ({ id, path: "/tmp/p" + id + ".png", prompt: "A corgi runs across a meadow " + id, width: 480, height: 320, seed: id,
                                                              settings: { video: "/tmp/c" + id + ".mp4", clip_seconds: 5, quality: "fast" } });
                                      vm.vid.hideUpTo = 0; vm.vid.hidden = []; vm.vid.recent = [clip(9), clip(8), clip(7)];
                                      vm.vidHide(vm.vid.recent[1]);
                                      const one = vm.vidShown().map((r) => r.id).join(",");
                                      vm.vidClearAll(); const none = vm.vidShown().length;
                                      vm.vid.recent.unshift(clip(10)); const fresh = vm.vidShown().map((r) => r.id).join(",");
                                      if (one !== "9,7" || none !== 0 || fresh !== "10") window.__errors.push("video-clips-clear: " + one + " / " + none + " / " + fresh);
                                      vm.vid.hidden = [8]; vm.vid.hideUpTo = 0; setTimeout(() => document.querySelector(".vid-list").scrollIntoView(), 150); }],
      ["chain-adjust-tools", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.saving = false;
                                       vm.flow.nodes = []; vm.flow.links = [];
                                       [["adjust", 40, 40], ["colorize", 420, 40], ["harmonize", 40, 900], ["detail_lora", 420, 900], ["extract", 800, 40]].forEach(([tool, x, y]) => {
                                         vm.flowAdd("tool", { x, y }, false); const n = vm.flow.nodes[vm.flow.nodes.length - 1]; n.tool = tool; n.showOpts = true; });
                                       const names = vm.flowAdjustChoices().map((c) => c[0]);
                                       if (!names.length || !names[0].startsWith("look:")) window.__errors.push("chain-adjust-tools: no Adjust looks offered");
                                       if (!vm.flowToolHint("paper")) window.__errors.push("chain-adjust-tools: the paper cut-out tool has no hint");
                                       if (!vm.FLOW_QUICK.some((q) => q.tool === "extract")) window.__errors.push("chain-adjust-tools: no Detail Extractor button on the bar"); }],
      ["chain-layers", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // 🧅🧩
                                 vm.flow.nodes = []; vm.flow.links = [];
                                 const t = vm.FLOW_TEMPLATES.find((x) => x.id === "peellayers");
                                 if (!t) { window.__errors.push("chain-layers: no peel template"); return; }
                                 vm.flowTemplate(t.id, false);
                                 const st = vm.flow.nodes.find((n) => n.type === "stack");
                                 if (!st || !vm.flow.links.some((l) => l.to === st.id && l.port === "l1")) window.__errors.push("chain-layers: the template's layer isn't cabled into Stack");
                                 if (st) { st.layerCount = 3; vm.flowSetLayerOpt(st, 1, "dx", 0.2); }
                                 if ((vm.FLOW_TEMPLATES.find((x) => x.id === "peellayers") || {}).cat !== "mockup") window.__errors.push("chain-layers: the layers templates aren't under Mockups & layers"); }],
      ["chain-compare-zoom", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false;
                                       vm.flowUi.cmp = { a: "/tmp/a.png", b: "/tmp/b.png", x: 40, z: 1, tx: 0, ty: 0, title: "Edit with words" };
                                       setTimeout(() => {
                                         const el = document.querySelector(".flow-cmp-box");
                                         if (!el) return window.__errors.push("chain-compare-zoom: no compare box");
                                         const r = el.getBoundingClientRect();
                                         vm.flowCmpWheel({ currentTarget: el, clientX: r.left + r.width * 0.75, clientY: r.top + r.height * 0.25, deltaY: -400, ctrlKey: false });
                                         const c = vm.flowUi.cmp;
                                         if (!(c.z > 1.5) || c.tx > 0 || c.ty > 0 || c.tx < r.width * (1 - c.z) - 0.5) window.__errors.push("chain-compare-zoom: zoom " + JSON.stringify(c));
                                         vm.flowCmpFit(); if (c.z !== 1 || c.tx !== 0) window.__errors.push("chain-compare-zoom: fit");
                                         vm.flowCmpZoom(2);
                                       }, 120); }],
      ["chain-wide", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // ↔ widened steps
                               vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = true; vm.flow.zoom = 1;
                               const kinds = vm.FLOW_TYPES.filter((t) => t.id !== "tool").map((t) => ({ type: t.id }))
                                 .concat(vm.FLOW_TOOLS.map((t) => ({ type: "tool", tool: t.id })));
                               kinds.forEach((k, i) => {
                                 const n = vm.flowAdd(k.type, { x: 30 + (i % 3) * 760, y: 30 + Math.floor(i / 3) * 900 }, false);
                                 if (k.tool) n.tool = k.tool;
                                 n.x = 30 + (i % 3) * 1000; n.y = 30 + Math.floor(i / 3) * 1100;  // (flowAdd wraps a far-right step)
                                 n.w = [600, 420, 900][i % 3];
                                 if (n.type === "edit") { n.prompt = "Restore this image in high definition, restored realistic skin texture, remove plastic looking skin keep the entire image content unchanged"; n.model = "gone_model"; }
                               });
                               const a = vm.flow.nodes[0]; if (vm.flowNodeW(a) !== 600) window.__errors.push("chain-wide: width not kept");
                               a.w = 5000; if (vm.flowNodeW(a) !== 1600) window.__errors.push("chain-wide: no widest");
                               a.w = 600;
                               // widening a step moves the steps to its right along with its edge, and back
                               const b = vm.flowAdd("tool", { x: 30 + 600 + 110, y: 30 }, false); const bx = b.x;
                               vm.flowSetNodeW(a, 800); if (b.x !== bx + 200) window.__errors.push("chain-wide: the step to the right didn't move with the edge");
                               vm.flowSetNodeW(a, 600); if (b.x !== bx) window.__errors.push("chain-wide: it didn't come back");
                               vm.flow.nodes = vm.flow.nodes.filter((x) => x !== b); }],
      ["chain-resize-drag", async (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // ↔ with the mouse
                                            vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = false; vm.flow.zoom = 1;
                                            const a = vm.flowAdd("edit", { x: 40, y: 40 }, false); const b = vm.flowAdd("tool", { x: 390, y: 40 }, false); b.tool = "enhance";
                                            await new Promise((r) => setTimeout(r, 150));
                                            const h = document.querySelector(`[data-flow-node="${a.id}"] .fn-resize`);
                                            if (!h) return window.__errors.push("chain-resize-drag: no edge to drag");
                                            {  // the edges can be grabbed where the mouse really is: all the way down both sides, not covered
                                              const box = document.querySelector(`[data-flow-node="${a.id}"]`).getBoundingClientRect(), miss = [];
                                              for (let y = box.top + 46; y < Math.min(box.bottom, window.innerHeight, (document.querySelector(".flow-area") || document.body).getBoundingClientRect().bottom) - 4; y += 24)
                                                for (const [side, x] of [["right", box.right - 2], ["left", box.left + 2], ["right-out", box.right + 3], ["left-out", box.left - 3]]) {
                                                  const hit = document.elementFromPoint(x, y);
                                                  if (hit && !hit.closest(".flow-area")) continue;  // (scrolled out of the canvas's window)
                                                  if (!hit || !hit.closest(".fn-resize")) miss.push(side + "@" + Math.round(y - box.top) + ":" + (hit ? hit.className || hit.tagName : "none"));
                                                }
                                              if (miss.length) window.__errors.push("chain-resize-drag: edge not grabbable at " + miss.slice(0, 12).join(" "));
                                            }
                                            const r = h.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + 40;
                                            const ev = (t, X) => new PointerEvent(t, { clientX: X, clientY: y, bubbles: true, pointerId: 1 });
                                            h.dispatchEvent(ev("pointerdown", x)); window.dispatchEvent(ev("pointermove", x + 260)); window.dispatchEvent(ev("pointerup", x + 260));
                                            await new Promise((r2) => setTimeout(r2, 200));
                                            const el = document.querySelector(`[data-flow-node="${a.id}"]`);
                                            if (Math.abs(el.offsetWidth - 500) > 4) window.__errors.push("chain-resize-drag: width " + el.offsetWidth + " (500 expected)");
                                            if (b.x !== 390 + 260) window.__errors.push("chain-resize-drag: the step to the right is at " + b.x);
                                            h.dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
                                            await new Promise((r2) => setTimeout(r2, 100));
                                            if (a.w || b.x !== 390) window.__errors.push("chain-resize-drag: double-click didn't reset (" + a.w + ", " + b.x + ")");
                                            // ↕ the bottom edge: taller, the words box gets the room; double-click fits it again
                                            const hs = document.querySelector(`[data-flow-node="${a.id}"] .fn-rs-s`);
                                            const h0 = el.offsetHeight, ta0 = el.querySelector("textarea").offsetHeight, rb = hs.getBoundingClientRect();
                                            const ev2 = (t, Y) => new PointerEvent(t, { clientX: rb.left + 40, clientY: Y, bubbles: true, pointerId: 1 });
                                            hs.dispatchEvent(ev2("pointerdown", rb.top + 5)); window.dispatchEvent(ev2("pointermove", rb.top + 205)); window.dispatchEvent(ev2("pointerup", rb.top + 205));
                                            await new Promise((r2) => setTimeout(r2, 200));
                                            if (Math.abs(el.offsetHeight - (h0 + 200)) > 6) window.__errors.push("chain-resize-drag: height " + el.offsetHeight + " (" + (h0 + 200) + " expected)");
                                            if (el.querySelector("textarea").offsetHeight < ta0 + 150) window.__errors.push("chain-resize-drag: the words box didn't get the room");
                                            // ← the left edge: wider to the left, the right edge stays
                                            const hw = document.querySelector(`[data-flow-node="${a.id}"] .fn-rs-w`), rw = hw.getBoundingClientRect(), right0 = a.x + vm.flowNodeW(a);
                                            const ev3 = (t, X) => new PointerEvent(t, { clientX: X, clientY: rw.top + 40, bubbles: true, pointerId: 1 });
                                            a.x = 200; const r1 = a.x + vm.flowNodeW(a); await new Promise((r2) => setTimeout(r2, 50));
                                            const rw2 = hw.getBoundingClientRect();
                                            hw.dispatchEvent(ev3("pointerdown", rw2.left + 5)); window.dispatchEvent(ev3("pointermove", rw2.left - 95)); window.dispatchEvent(ev3("pointerup", rw2.left - 95));
                                            await new Promise((r2) => setTimeout(r2, 100));
                                            if (Math.abs(a.x + vm.flowNodeW(a) - r1) > 2 || vm.flowNodeW(a) < 330) window.__errors.push("chain-resize-drag: left edge " + a.x + " " + vm.flowNodeW(a));
                                            a.x = 40; a.w = 520; a.h = 700; b.x = 40 + 520 + 110; }],
      ["create-lora-x", async (vm) => {  // ✕ on a LoRA in the list: small, at the end of its row (not a wide button on a line of its own)
        vm.tab = "create"; vm.form.loras = [{ name: "mar-s-zimage-test", weight: 1, on: true }];
        await new Promise((r) => setTimeout(r, 150));
        const row = document.querySelector(".lora-active .lora-row");
        if (!row) return window.__errors.push("create-lora-x: no LoRA row");
        const x = row.querySelector("button.ghost:last-child"), name = row.querySelector(".lora-name");
        const rx = x.getBoundingClientRect(), rn = name.getBoundingClientRect();
        if (rx.width > 60 || Math.abs((rx.top + rx.bottom) / 2 - (rn.top + rn.bottom) / 2) > 12) window.__errors.push("create-lora-x: ✕ is " + Math.round(rx.width) + " wide, " + Math.round(rx.top - rn.top) + " px below the name");
        vm.form.loras = []; }],
      ["i2i-char-swap", async (vm) => {  // 🕺 Swap a character: its own card, two jobs, the way picked for you, ⇄, and leaving it
        vm.tab = "i2i"; vm.error = ""; vm.form.edit_recipe = ""; vm.i2iMix = false;
        vm.form.init_image = "/tmp/a.png"; vm.form.edit_refs = ["/tmp/b.png"];
        vm.pickI2iGroup(vm.I2I_GROUPS.find((g) => g.id === "people"));
        await new Promise((r) => setTimeout(r, 120));
        if (vm.i2iGroup() !== "people" || vm.form.edit_recipe !== "replace_subject") window.__errors.push("i2i-char-swap: swap not picked: " + vm.i2iGroup() + " " + vm.form.edit_recipe);
        if (!document.querySelector(".char-swap") || !document.querySelector(".recipe-card .pair-layout")) window.__errors.push("i2i-char-swap: card or picture boxes missing");
        if (document.querySelector(".tf-tiles") || document.querySelector(".edit-recipes")) window.__errors.push("i2i-char-swap: the other recipe lists show too");
        if (vm.pairCap(2) !== "who goes in") window.__errors.push("i2i-char-swap: box 2 says " + vm.pairCap(2));
        vm.charSwapPictures(); if (vm.form.init_image !== "/tmp/b.png" || vm.form.edit_refs[0] !== "/tmp/a.png") window.__errors.push("i2i-char-swap: ⇄ didn't swap");
        vm.pickCharSwap("pose"); await new Promise((r) => setTimeout(r, 60));
        if (vm.form.edit_recipe !== "copy_pose") window.__errors.push("i2i-char-swap: pose → " + vm.form.edit_recipe);
        vm.pickCharMethod("pose_transfer"); vm.pickCharMethod("pose_transfer");
        if (!vm.editModelH3() ? false : vm.form.edit_recipe !== "pose_transfer") window.__errors.push("i2i-char-swap: method not kept");
        vm.pickI2iGroup(vm.I2I_GROUPS.find((g) => g.id === "edit"));
        if (vm.i2iChar || vm.form.edit_recipe) window.__errors.push("i2i-char-swap: leaving kept " + vm.i2iChar + " " + vm.form.edit_recipe);
        // a recipe kept from before, with the prompt empty (1.6.50's “Describe the change in the prompt”): its words come back
        vm.setI2iMode("edit"); vm.form.edit_recipe = "into_pose"; vm.form.prompt = "";
        vm.pickI2iGroup(vm.I2I_GROUPS.find((g) => g.id === "people"));
        if (!vm.form.prompt.startsWith("Redraw Picture 1")) window.__errors.push("i2i-char-swap: empty prompt left: " + vm.form.prompt.slice(0, 40));
        vm.form.prompt = ""; vm.error = "";
        vm.pickI2iGroup(vm.I2I_GROUPS.find((g) => g.id === "edit"));
        try { localStorage.removeItem("protoart.charMethod2.pose"); } catch (e) { /* */ }
        vm.form.init_image = ""; vm.form.edit_refs = []; }],
      ["i2i-char-card", async (vm) => {  // (screenshot: the 🕺 Swap a character card as you see it)
        vm.error = ""; vm.tab = "i2i"; vm.form.edit_recipe = ""; vm.i2iMix = false; vm.form.init_image = ""; vm.form.edit_refs = [];
        vm.pickI2iGroup(vm.I2I_GROUPS.find((g) => g.id === "people"));
        await new Promise((r) => setTimeout(r, 150));
        if (vm.error) window.__errors.push("i2i-char-card: " + vm.error);
        document.querySelector(".char-swap")?.scrollIntoView({ block: "start" }); }],
      ["create-atlas", async (vm) => {  // 🧭 Atlas: a look fills the menus, the prompt shows, Use puts it in the prompt box
        vm.error = ""; vm.tab = "create"; vm.atlasClear(); vm.togglePtool("atlas");
        await new Promise((r) => setTimeout(r, 120));
        if (!document.querySelector(".atlas-panel")) return window.__errors.push("create-atlas: no panel");
        vm.atlasPickLook("Film noir");
        await new Promise((r) => setTimeout(r, 80));
        const text = vm.atlasText();
        if (!/detective/i.test(text)) window.__errors.push("create-atlas: look not applied: " + text);
        if (document.querySelectorAll(".atlas-field").length < 10) window.__errors.push("create-atlas: Who menus missing");
        vm.form.prompt = "old"; vm.atlasUse(false);
        if (vm.form.prompt !== text || vm.undoPrompt !== "old") window.__errors.push("create-atlas: Use didn't fill the prompt");
        vm.atlas.sec = "how"; await new Promise((r) => setTimeout(r, 60));
        document.querySelector(".atlas-panel")?.scrollIntoView({ block: "start" }); }],
      ["tools-paper-text", async (vm) => {  // 📄 Paper lettering: every look draws the words (no AI), the window as you see it
        vm.error = ""; vm.tab = "tools"; vm.ptextOpen(); vm.ptext.text = "HERE\nIS";
        await new Promise((r) => setTimeout(r, 120));
        const cv = document.querySelector(".ptext-canvas");
        if (!cv) return window.__errors.push("tools-paper-text: no canvas");
        for (const s of vm.PAPER_STYLES) {
          vm.ptextPick(s.id); await new Promise((r) => setTimeout(r, 30));
          const d = cv.getContext("2d").getImageData(0, 0, cv.width, cv.height).data;
          const seen = new Set(); for (let i = 0; i < d.length; i += 4 * 997) seen.add(d[i] >> 4 << 8 | d[i + 1] >> 4 << 4 | d[i + 2] >> 4);
          if (seen.size < 4) window.__errors.push("tools-paper-text: " + s.id + " looks empty (" + seen.size + " colours)");
        }
        vm.ptextPick("peel"); vm.ptext.text = "ME"; vm.ptextDraw(); }],
      ["i2i-fix-feet", async (vm) => {  // 🦶 Fix hands & feet: the part picker, its own prompt, the Chain templates
        vm.error = ""; vm.tab = "i2i"; vm.i2iView = "i2i"; vm.pickI2iMode("hands");
        await new Promise((r) => setTimeout(r, 100));
        if (!document.querySelector(".hf-parts")) return window.__errors.push("i2i-fix-feet: no part picker");
        vm.hfPickPart("feet"); await new Promise((r) => setTimeout(r, 60));
        if (!/foot/.test(vm.hf.prompt)) window.__errors.push("i2i-fix-feet: feet prompt not set: " + vm.hf.prompt);
        if (!/Find feet/.test(document.querySelector(".panel")?.innerText || document.body.innerText)) window.__errors.push("i2i-fix-feet: no Find feet button");
        vm.hfPickPart("limbs"); await new Promise((r) => setTimeout(r, 60));
        if (/Find /.test([...document.querySelectorAll("button")].map((b) => b.innerText).filter((t) => /🔍 Find/.test(t)).join(" "))) window.__errors.push("i2i-fix-feet: limbs shouldn't offer Find");
        vm.hfPickPart("feet");
        document.querySelector(".hf-parts")?.scrollIntoView({ block: "start" }); }],
      ["home-paint", async (vm) => {  // 🖌 Paint: on Home, opens empty, a photo in → the looks fill with it, a slider repaints, the window as you see it
        vm.error = ""; vm.tab = "home"; vm.ptext = null;
        await new Promise((r) => setTimeout(r, 80));
        if (!/Paint a photo/.test(document.querySelector(".home-cards")?.innerText || "")) window.__errors.push("home-paint: no Home card");
        await vm.paintOpen("");
        await new Promise((r) => setTimeout(r, 60));
        if (!document.querySelector(".paint-empty")) window.__errors.push("home-paint: no empty state");
        const pc = document.createElement("canvas"); pc.width = 600; pc.height = 800;  // (a made-up photo: a sky, a sun, a figure)
        const g = pc.getContext("2d"), gr = g.createLinearGradient(0, 0, 0, 800);
        gr.addColorStop(0, "#f7a65b"); gr.addColorStop(0.6, "#8a5bc2"); gr.addColorStop(1, "#2b2340"); g.fillStyle = gr; g.fillRect(0, 0, 600, 800);
        g.fillStyle = "#ffd36b"; g.beginPath(); g.arc(420, 220, 90, 0, 7); g.fill();
        g.fillStyle = "#2a7a6a"; g.fillRect(200, 380, 200, 420); g.fillStyle = "#c98a5a"; g.beginPath(); g.arc(300, 320, 70, 0, 7); g.fill();
        const blob = await new Promise((ok) => pc.toBlob(ok, "image/jpeg", 0.9));
        const f = new File([blob], "photo.jpg", { type: "image/jpeg" });
        await vm.paintPickFile({ target: { files: [f] } });
        for (let i = 0; i < 80 && Object.keys(vm.paint.thumbs).length < vm.PAINT_LOOKS.length; i++) await new Promise((r) => setTimeout(r, 100));
        if (Object.keys(vm.paint.thumbs).length < vm.PAINT_LOOKS.length) window.__errors.push("home-paint: thumbnails missing " + Object.keys(vm.paint.thumbs).length + " name=" + vm.paint.name + " msg=" + vm.paint.msg + " err=" + vm.error + " logic=" + !!window.PaintLogic);
        vm.paintPick("watercolor"); vm.paintSet("brush", 1.3);
        for (let i = 0; i < 40 && vm.paint.busy; i++) await new Promise((r) => setTimeout(r, 100));
        const cv = document.querySelector(".paint-canvas");
        if (!cv || cv.width < 100) window.__errors.push("home-paint: nothing painted");
        if (!vm.QUICK_TOOLS.some((q) => q.id === "paint")) window.__errors.push("home-paint: no Tools tile");
        vm.paintPick("graphite"); for (let i = 0; i < 60 && vm.paint.busy; i++) await new Promise((r) => setTimeout(r, 100));
        await vm.$nextTick();
        const names = [...document.querySelectorAll(".paint-sl-name")].map((e) => e.textContent.trim());
        if (!names.includes("Edges") || !names.includes("Hatching") || names.includes("Colour")) window.__errors.push("home-paint: graphite sliders " + names);
        document.querySelector(".paint-side, .paint-panel")?.scrollTo?.(0, 400); }],
      ["create-size-ideal", async (vm) => {  // ★ Create → Size: Small / Medium / Large with the makers' size marked
        if (vm.error) window.__errors.push("create-size-ideal: error showing at the start: " + vm.error);
        vm.tab = "create"; vm.cfOpen && vm.cfOpen("size");
        await new Promise((r) => setTimeout(r, 150));
        const t = vm.sizeTiers;
        if (!t.some((x) => x.label.startsWith("Small")) || !t.some((x) => x.label.startsWith("Large"))) window.__errors.push("create-size-ideal: " + t.map((x) => x.label));
        if (vm.idealTier && !document.querySelector(".size-ideal")) window.__errors.push("create-size-ideal: no ★ line");
        document.querySelector(".size-console")?.scrollIntoView({ block: "center" }); }],
      ["tools-perspective", async (vm) => {  // 📐 Perspective: guides to drag, the four ways, the live result (CSS matrix3d)
        const c = document.createElement("canvas"); c.width = 1200; c.height = 900; const x = c.getContext("2d");
        x.fillStyle = "#cfe0f2"; x.fillRect(0, 0, 1200, 900); x.fillStyle = "#6a7f9a";
        x.beginPath(); x.moveTo(400, 150); x.lineTo(800, 150); x.lineTo(950, 850); x.lineTo(250, 850); x.fill();
        x.strokeStyle = "#222"; x.lineWidth = 5; for (let i = 0; i <= 8; i++) { x.beginPath(); x.moveTo(400 + 50 * i, 150); x.lineTo(250 + 87.5 * i, 850); x.stroke(); }
        const url = c.toDataURL(), old = vm.fileUrl; if (!vm._ppPatched) { vm.fileUrl = (p) => (p === "/tmp/lean.png" ? url : old(p)); vm._ppPatched = true; }
        vm.error = ""; vm.tab = "tools"; vm.perspOpen("/tmp/lean.png", "tools");
        await new Promise((r) => setTimeout(r, 400));
        const pp = vm.ppersp;
        if (!pp || pp.W !== 1200) return window.__errors.push("tools-perspective: picture not loaded " + (pp && pp.W));
        if (document.querySelectorAll(".persp-dot").length !== 4) window.__errors.push("tools-perspective: verticals should have 4 handles");
        for (const [m, n] of [["h", 4], ["rect", 4], ["vh", 8]]) {
          pp.mode = m; await new Promise((r) => setTimeout(r, 40));
          if (document.querySelectorAll(".persp-dot").length !== n) window.__errors.push("tools-perspective: " + m + " handles " + document.querySelectorAll(".persp-dot").length);
        }
        pp.mode = "v"; pp.g.v = [[[400, 150], [250, 850]], [[800, 150], [950, 850]]];
        // dragging a handle moves its point
        await new Promise((r) => setTimeout(r, 40));
        const dot = document.querySelector(".persp-dot"), k = vm.perspScale(), rb = dot.getBoundingClientRect();
        const ev = (t, X, Y) => new PointerEvent(t, { clientX: X, clientY: Y, bubbles: true, pointerId: 1 });
        dot.dispatchEvent(ev("pointerdown", rb.left + 9, rb.top + 9));
        document.querySelector(".persp-backdrop").dispatchEvent(ev("pointermove", rb.left + 9 + 10 * k, rb.top + 9));
        document.querySelector(".persp-backdrop").dispatchEvent(ev("pointerup", rb.left + 9 + 10 * k, rb.top + 9));
        if (Math.abs(pp.g.v[0][0][0] - 410) > 1) window.__errors.push("tools-perspective: drag moved it to " + pp.g.v[0][0][0]);
        pp.g.v[0][0] = [400, 150];
        pp.view = "after"; await new Promise((r) => setTimeout(r, 80));
        const im = document.querySelector(".persp-after img");
        if (!im || !/matrix3d/.test(im.style.transform)) window.__errors.push("tools-perspective: no live result");
        if (!/× \d+ px/.test(vm.perspSizeText())) window.__errors.push("tools-perspective: size " + vm.perspSizeText());
        if (vm.error) window.__errors.push("tools-perspective: " + vm.error); }],
      ["tools-perspective-guides", async (vm) => {  // (screenshot: 📐 the guides on the picture)
        if (!vm.ppersp) return;
        vm.ppersp.mode = "vh"; vm.ppersp.view = "edit"; await new Promise((r) => setTimeout(r, 80)); }],
      ["tools-perspective-outside", async (vm) => {  // 📐 a rectangle corner dragged past the photo's edge, zoomed out
        if (!vm.ppersp) return;
        const pp = vm.ppersp; pp.mode = "rect"; pp.view = "edit"; pp.zoom = 0.67;
        pp.g.rect = [[300, 250], [1150, 120], [1150, 900], [300, 750]]; await new Promise((r) => setTimeout(r, 60));
        const dot = document.querySelectorAll(".persp-dot")[1], k = vm.perspScale(), rb = dot.getBoundingClientRect();
        const ev = (t, X, Y) => new PointerEvent(t, { clientX: X, clientY: Y, bubbles: true, pointerId: 1 });
        dot.dispatchEvent(ev("pointerdown", rb.left + 9, rb.top + 9));
        document.querySelector(".persp-backdrop").dispatchEvent(ev("pointermove", rb.left + 9 + 150 * k, rb.top + 9 - 200 * k));
        document.querySelector(".persp-backdrop").dispatchEvent(ev("pointerup", rb.left + 9 + 150 * k, rb.top + 9 - 200 * k));
        const c1 = pp.g.rect[1];
        if (!(c1[0] > 1250 && c1[1] < 0)) window.__errors.push("tools-perspective-outside: corner kept inside " + c1);
        if (!document.querySelector(".persp-zoom")) window.__errors.push("tools-perspective-outside: no zoom");
        if (!vm.perspSolved()) window.__errors.push("tools-perspective-outside: not solved"); }],
      ["i2i-expand-top-klein", async (vm) => {  // ↔ Expand with “The model at the top” = FLUX.2 Klein: Klein's own way (not “SD 1.5 / SDXL only”)
        const k = vm.models.find((m) => m.id === "flux2_klein_mlx_q4");
        if (!k) return;
        const old = vm.form.model;
        vm.form.model = k.id; vm.tab = "i2i"; vm.setI2iMode("outpaint"); vm.form.outpaint_engine = "model";
        await new Promise((r) => setTimeout(r, 60));
        if (vm.outpaintAuto() !== "klein") window.__errors.push("i2i-expand-top-klein: " + vm.outpaintAuto());
        if (vm.i2iModeWhy("outpaint")) window.__errors.push("i2i-expand-top-klein: still blocked: " + vm.i2iModeWhy("outpaint"));
        // ✨ Klein 9B and every ⚡ fast model on this Mac are their own choices
        await new Promise((r) => setTimeout(r, 40));
        const btns = [...document.querySelectorAll(".out-engine button")].map((b) => b.textContent.trim());
        if (vm.editModel9() && vm.editModel9().cached && !btns.some((t) => t.includes("Klein 9B"))) window.__errors.push("i2i-expand-top-klein: no Klein 9B: " + btns);
        const fasts = vm.expandFastModels();
        if (fasts.length && btns.filter((t) => t.startsWith("⚡")).length !== fasts.length) window.__errors.push("i2i-expand-top-klein: fast " + fasts.length + " vs " + btns);
        vm.form.model = old; vm.form.outpaint_engine = "klein"; }],
      ["create-zphoto", (vm) => {  // 📷 Z-Photo styles: the prompt goes into the brief, comes back out; the photo refiner is Hi-res fix
        vm.tab = "create"; vm.ptool = "film"; vm.form.prompt = "a woman reading on a train"; vm.form.negative_prompt = "";
        vm.applyFilmLook("zp_phone");
        if (!vm.form.prompt.startsWith("YOUR CONTEXT:") || !vm.form.prompt.includes("a woman reading on a train")) window.__errors.push("create-zphoto: not wrapped: " + vm.form.prompt.slice(0, 80));
        vm.applyFilmLook("zp_phone");
        if (vm.form.prompt !== "a woman reading on a train") window.__errors.push("create-zphoto: didn't come off: " + vm.form.prompt.slice(0, 80));
        vm.zPhotoRefiner(true); if (!vm.form.hires.on || vm.form.hires.scale !== 1.5 || !vm.zPhotoRefinerOn()) window.__errors.push("create-zphoto: refiner not set");
        vm.zPhotoRefiner(false); vm.applyFilmLook("zp_noir"); }],
      ["chain-peel-all", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // 🧅 one step, all into layers
                                   vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = false; vm.flow.zoom = 1;
                                   const pic = vm.flowAdd("pic", { x: 30, y: 40 }, false); pic.path = "/tmp/p1.png";
                                   const pe = vm.flowAdd("peel", { x: 390, y: 40 }, false); vm.flow.links.push({ from: pic.id, to: pe.id }); pe.describe = "the bottle, the table";
                                   if (pe.peelOut !== "all" || pe.peelFinder !== "quick") window.__errors.push("chain-peel-all: a new Peel step isn't All into layers + Quick find: " + pe.peelOut + " " + pe.peelFinder); }],
      ["chain-select-paint", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // 🖌 select by hand
                                   vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = false; vm.flow.zoom = 1;
                                   const c = document.createElement("canvas"); c.width = 640; c.height = 480; const g = c.getContext("2d");  // a park, a dog
                                   g.fillStyle = "#6f8f4a"; g.fillRect(0, 0, 640, 480); g.fillStyle = "#9cc3e6"; g.fillRect(0, 0, 640, 200); g.fillStyle = "#c98a3c"; g.beginPath(); g.ellipse(300, 300, 110, 80, 0, 0, 7); g.fill(); g.beginPath(); g.arc(380, 220, 50, 0, 7); g.fill();
                                   const url = c.toDataURL(), oldUrl = vm.fileUrl; if (!vm._spPatched) { vm.fileUrl = (p) => (p === "/tmp/sp.png" ? url : oldUrl(p)); vm._spPatched = true; }
                                   const pic = vm.flowAdd("pic", { x: 30, y: 40 }, false); pic.path = "/tmp/sp.png";
                                   const se = vm.flowAdd("select", { x: 390, y: 40 }, false); vm.flow.links.push({ from: pic.id, to: se.id });
                                   const ed = vm.flowAdd("edit", { x: 750, y: 40 }, false); vm.flow.links.push({ from: se.id, to: ed.id });
                                   if (!window.FlowLogic.need || true) { const pr = vm.flowProblem(se); if (!pr) window.__errors.push("chain-select-paint: an empty Select had no problem"); }
                                   vm.flowPaintOpen(se);
                                   if (!vm.flowUi.paint || vm.maskTab() !== "flow" || vm.maskTarget() !== "/tmp/sp.png") window.__errors.push("chain-select-paint: the window isn't on the picture coming in: " + vm.maskTab() + " " + vm.maskTarget());
                                   await new Promise((r) => setTimeout(r, 400));
                                   const cv = document.querySelector(".flow-paintpick canvas");
                                   if (!cv) return window.__errors.push("chain-select-paint: no painting canvas in the window");
                                   const r = cv.getBoundingClientRect(), ev = (t, fx, fy) => new PointerEvent(t, { clientX: r.left + r.width * fx, clientY: r.top + r.height * fy, bubbles: true, pointerId: 1, button: 0 });
                                   vm.setMaskTool("brush"); vm.mask.size = 60;
                                   cv.dispatchEvent(ev("pointerdown", 0.3, 0.4)); cv.dispatchEvent(ev("pointermove", 0.5, 0.5)); cv.dispatchEvent(ev("pointermove", 0.6, 0.65)); cv.dispatchEvent(ev("pointerup", 0.6, 0.65));
                                   await new Promise((r) => setTimeout(r, 120));
                                   if (!vm.mask.data || vm.mask.tab !== "flow") return window.__errors.push("chain-select-paint: painting made no selection (" + vm.mask.tab + ")");
                                   const keep = vm.mask.data;
                                   vm.flowPaintSave();
                                   if (!se.paint || se.paint.data !== keep) window.__errors.push("chain-select-paint: the Select step didn't keep the selection");
                                   if (vm.flowProblem(se)) window.__errors.push("chain-select-paint: a painted Select still asks: " + vm.flowProblem(se));
                                   if (vm.mask.data) window.__errors.push("chain-select-paint: the painting stayed on after the window closed");
                                   const out = await vm.flowStep(se, { path: "/tmp/sp.png" });
                                   if (!out || out.mask !== keep) window.__errors.push("chain-select-paint: running the Select didn't pass on the painted selection");
                                   // on the Picture step too, and the window open again for the screenshot
                                   vm.flowPaintOpen(pic);
                                   await new Promise((r) => setTimeout(r, 400));
                                   if (vm.maskTarget() !== "/tmp/sp.png") window.__errors.push("chain-select-paint: Picture step's window on " + vm.maskTarget());
                                   const c2 = document.querySelector(".flow-paintpick canvas"), r2 = c2.getBoundingClientRect(), e2 = (t, fx, fy) => new PointerEvent(t, { clientX: r2.left + r2.width * fx, clientY: r2.top + r2.height * fy, bubbles: true, pointerId: 1, button: 0 });
                                   c2.dispatchEvent(e2("pointerdown", 0.2, 0.3)); c2.dispatchEvent(e2("pointermove", 0.45, 0.6)); c2.dispatchEvent(e2("pointerup", 0.45, 0.6)); }],
      ["sel-modify-heal", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // ⊕ ⊖ ◌ and 🩹
                                   vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = false; vm.flow.zoom = 1;
                                   const c = document.createElement("canvas"); c.width = 640; c.height = 480; const g = c.getContext("2d");
                                   g.fillStyle = "#6f8f4a"; g.fillRect(0, 0, 640, 480); g.fillStyle = "#c98a3c"; g.beginPath(); g.arc(320, 240, 90, 0, 7); g.fill();
                                   const url = c.toDataURL(), oldUrl = vm.fileUrl; if (!vm._smPatched) { vm.fileUrl = (p) => (p === "/tmp/sm.png" || p === "/tmp/sm2.png" ? url : oldUrl(p)); vm._smPatched = true; }
                                   const pic = vm.flowAdd("pic", { x: 30, y: 40 }, false); pic.path = "/tmp/sm.png";
                                   vm.flowPaintOpen(pic);
                                   await new Promise((r) => setTimeout(r, 400));
                                   if (!vm.selToolsHeal().some((t) => t.id === "heal")) window.__errors.push("sel-modify-heal: no 🩹 Spot heal on a Picture step");
                                   const cv = document.querySelector(".flow-paintpick canvas"), ctx = cv.getContext("2d");
                                   ctx.fillStyle = "rgba(255,64,129,1)"; ctx.fillRect(cv.width * 0.4, cv.height * 0.4, cv.width * 0.2, cv.height * 0.2); vm.maskSave();
                                   const count = () => { const d = ctx.getImageData(0, 0, cv.width, cv.height).data; let on = 0, soft = 0; for (let i = 3; i < d.length; i += 4) { if (d[i] > 127) on++; if (d[i] > 10 && d[i] < 245) soft++; } return { on, soft }; };
                                   const a = count(); vm.selMod = 20; vm.maskModify("expand"); const b = count(); vm.maskModify("contract"); vm.maskModify("contract"); const cc = count();
                                   if (!(b.on > a.on * 1.3)) window.__errors.push("sel-modify-heal: Expand didn't grow it " + a.on + " → " + b.on);
                                   if (!(cc.on < a.on * 0.8)) window.__errors.push("sel-modify-heal: Contract didn't shrink it " + a.on + " → " + cc.on);
                                   vm.maskModify("feather"); const f = count();
                                   if (!(f.soft > 50)) window.__errors.push("sel-modify-heal: Feather left a hard edge (" + f.soft + " soft pixels)");
                                   // 🩹 a spot-heal stroke: the job is stubbed, the healed picture takes the window's place, ↶ Undo goes back
                                   const job = vm.runJob; let asked = null; vm.runJob = async (cmd, args) => { asked = { cmd, args }; return { path: "/tmp/sm2.png" }; };
                                   vm.setMaskTool("heal");
                                   const r = cv.getBoundingClientRect(), ev = (t, fx, fy) => new PointerEvent(t, { clientX: r.left + r.width * fx, clientY: r.top + r.height * fy, bubbles: true, pointerId: 1, button: 0 });
                                   cv.dispatchEvent(ev("pointerdown", 0.1, 0.1)); cv.dispatchEvent(ev("pointermove", 0.2, 0.15)); cv.dispatchEvent(ev("pointerup", 0.2, 0.15));
                                   await new Promise((r) => setTimeout(r, 150));
                                   vm.runJob = job;
                                   if (!asked || asked.cmd !== "heal" || asked.args.init_image !== "/tmp/sm.png" || !asked.args.mask) window.__errors.push("sel-modify-heal: the stroke didn't ask for a heal of the picture: " + JSON.stringify(asked && { cmd: asked.cmd, init: asked.args.init_image }));
                                   if (vm.flowUi.paint.path !== "/tmp/sm2.png") window.__errors.push("sel-modify-heal: the healed picture isn't in the window: " + vm.flowUi.paint.path);
                                   if (!vm.mask.data) window.__errors.push("sel-modify-heal: the selection was lost by the heal");
                                   vm.healUndo();
                                   if (vm.flowUi.paint.path !== "/tmp/sm.png") window.__errors.push("sel-modify-heal: ↶ Undo heal didn't go back");
                                   vm.heal.undo.push({ from: "/tmp/sm.png", to: "/tmp/sm.png" }); vm.healSetPicture("/tmp/sm2.png"); vm.heal.undo = [{ from: "/tmp/sm.png", to: "/tmp/sm2.png" }];
                                   vm.flowPaintSave();
                                   if (pic.path !== "/tmp/sm2.png") window.__errors.push("sel-modify-heal: the Picture step didn't take the healed picture");
                                   vm.flowPaintOpen(pic); vm.setMaskTool("heal");
                                   await new Promise((r) => setTimeout(r, 400)); }],
      ["create-cmp-own-weight", async (vm) => { vm.tab = "create"; vm.queue = []; vm.form.loras = [{ name: "detail", weight: 1 }]; vm.cmp.open = true; vm.cmp.simple = true; vm.cmpSimpleSet();
                                   await vm.$nextTick();
                                   const key = [...document.querySelectorAll(".cmp-simple .cmp-key")].find((b) => b.textContent.trim() === "0.6");
                                   if (!key) { window.__errors.push("create-cmp-own-weight: no 0.6 key"); return; }
                                   key.dispatchEvent(new MouseEvent("contextmenu", { bubbles: true, cancelable: true })); await vm.$nextTick();
                                   const inp = document.querySelector(".cmp-key-edit");
                                   if (!inp) { window.__errors.push("create-cmp-own-weight: right-click didn't open the value box"); return; }
                                   vm.cmp.edit.val = "0.65"; vm.cmpEditDone("lora_weight");
                                   if (vm.cmp.xv !== "0.2, 0.4, 0.65, 0.8, 1") window.__errors.push("create-cmp-own-weight: weights are " + vm.cmp.xv);
                                   vm.cmpEditStart("xv", ""); vm.cmp.edit.val = "1,1"; vm.cmpEditDone("lora_weight");
                                   if (vm.cmp.xv !== "0.2, 0.4, 0.65, 0.8, 1, 1.1") window.__errors.push("create-cmp-own-weight: ＋ gave " + vm.cmp.xv);
                                   await vm.$nextTick(); vm.cmpEditStart("xv", "0.65"); }],
      ["chain-my-looks", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false;  // 📁 your categories and looks
                                   vm.flow.nodes = []; vm.flow.links = []; vm.flowLooks = [];
                                   const pic = vm.flowAdd("pic", { x: 30, y: 40 }, false); pic.path = "/tmp/p1.png";
                                   vm.flowUi.looks = true; vm.flowUi.lookNew = "Fashion"; vm.flowLookCatAdd(); vm.flowUi.lookNew = "Art"; vm.flowLookCatAdd();
                                   const fashion = vm.flowLooks.find((c) => c.name === "Fashion");
                                   vm.flowUi.lookCat = "Fashion"; vm.flowUi.lookName = "Streetwear"; vm.flowUi.lookPrompt = "dress them in oversized streetwear"; vm.flowLookAdd(fashion);
                                   if (fashion.items.length !== 1) window.__errors.push("chain-my-looks: the look wasn't saved");
                                   vm.flow.sel = pic.id; vm.flowLookUse(fashion.items[0]);
                                   const ed = vm.flow.nodes.find((x) => x.type === "edit");
                                   if (!ed || ed.prompt !== "dress them in oversized streetwear" || !vm.flow.links.some((l) => l.from === pic.id && l.to === ed.id)) window.__errors.push("chain-my-looks: no Edit step with the look's words after the picture");
                                   vm.flowUi.lookPrompt = "darker"; vm.flowUi.lookName = ""; vm.flow.sel = ed.id; vm.flowLookUse({ name: "x", prompt: "make it night" });
                                   if (ed.prompt !== "make it night" || vm.flow.nodes.filter((x) => x.type === "edit").length !== 1) window.__errors.push("chain-my-looks: the selected step didn't take the words");
                                   vm.flowUi.looks = true; vm.flowUi.lookCat = "Fashion"; }],
      ["chain-faceback", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // 🙂
                                   vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = false; vm.flow.zoom = 1;
                                   const pic = vm.flowAdd("pic", { x: 30, y: 40 }, false); pic.path = "/tmp/p1.png";
                                   const ed = vm.flowAdd("edit", { x: 390, y: 40 }, false); vm.flow.links.push({ from: pic.id, to: ed.id });
                                   const it = vm.flowNext(ed).find((x) => x.faceback);
                                   if (!it) return window.__errors.push("chain-faceback: no ＋ Original face back after an edit");
                                   const fb = vm.flowAddNext(ed, it); fb.facebackAmount = 0.85;
                                   if (window.FlowLogic.need(fb, vm.flow.links, null)) window.__errors.push("chain-faceback: it asks for a cable: " + window.FlowLogic.need(fb, vm.flow.links, null));
                                   const hi = vm.flowNext(fb).find((x) => x.type === "hand");
                                   if (!hi) return window.__errors.push("chain-faceback: no ＋ Touch up after it");
                                   const h = vm.flowAddNext(fb, hi); h.y = 520; h.x = 750;
                                   vm.flow.links.push({ from: pic.id, to: h.id, port: "original" });
                                   if (window.FlowLogic.need(h, vm.flow.links, null)) window.__errors.push("chain-faceback: Touch up asks for something");
                                   fb.thenHand = true; fb.handWaiting = true; vm.flow.running = true; vm.flow.at = fb.id; }],
      ["chain-pick-many", async (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // ⬚
                                          vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = false; vm.flow.zoom = 1;
                                          const ids = [["pic", 40, 40], ["edit", 400, 40], ["tool", 760, 40]].map(([t, x, y]) => vm.flowAdd(t, { x, y }, false).id);
                                          await new Promise((r) => setTimeout(r, 150));
                                          const cv = document.querySelector(".flow-canvas"), cr = cv.getBoundingClientRect();
                                          const ev = (t, X, Y, mods) => new PointerEvent(t, { clientX: cr.left + X, clientY: cr.top + Y, bubbles: true, pointerId: 1, button: 0, ...mods });
                                          // ⌘ + drag a box round the first two
                                          cv.dispatchEvent(ev("pointerdown", 20, 20, { metaKey: true })); window.dispatchEvent(ev("pointermove", 500, 120, { metaKey: true })); window.dispatchEvent(ev("pointerup", 500, 120));
                                          await new Promise((r) => setTimeout(r, 80));
                                          if (vm.flowUi.picked.length !== 2 || !vm.flowUi.picked.includes(ids[0]) || !vm.flowUi.picked.includes(ids[1])) window.__errors.push("chain-pick-many: box picked " + JSON.stringify(vm.flowUi.picked));
                                          // drag one of them by its title: both move, the third stays
                                          const head = document.querySelector(`[data-flow-node="${ids[1]}"] .fn-head`), hr = head.getBoundingClientRect();
                                          const he = (t, X, Y) => new PointerEvent(t, { clientX: X, clientY: Y, bubbles: true, pointerId: 1, button: 0 });
                                          head.dispatchEvent(he("pointerdown", hr.left + 60, hr.top + 8)); window.dispatchEvent(he("pointermove", hr.left + 160, hr.top + 208)); window.dispatchEvent(he("pointerup", hr.left + 160, hr.top + 208));
                                          await new Promise((r) => setTimeout(r, 80));
                                          const at = (id) => vm.flow.nodes.find((n) => n.id === id);
                                          if (at(ids[0]).x !== 140 || at(ids[0]).y !== 240 || at(ids[1]).x !== 500 || at(ids[2]).x !== 760) window.__errors.push("chain-pick-many: moved " + JSON.stringify(vm.flow.nodes.map((n) => [n.x, n.y])));
                                          // ⇧-click the third's title: added; a plain drag on the canvas: unpicked
                                          const h3 = document.querySelector(`[data-flow-node="${ids[2]}"] .fn-head`), r3 = h3.getBoundingClientRect();
                                          h3.dispatchEvent(new PointerEvent("pointerdown", { clientX: r3.left + 40, clientY: r3.top + 8, bubbles: true, shiftKey: true, button: 0 }));
                                          window.dispatchEvent(he("pointerup", r3.left + 40, r3.top + 8));
                                          if (vm.flowUi.picked.length !== 3) window.__errors.push("chain-pick-many: ⇧-click didn't add (" + vm.flowUi.picked.length + ")");
                                          vm.flowUi.selBox = { x: 120, y: 220, w: 520, h: 140 }; }],
      ["chain-extract-live", async (vm) => { vm.flowUi.selBox = null; vm.flowUi.picked = []; vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // 💎 beside the sliders
                                             vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = false; vm.flow.zoom = 1;
                                             const c = document.createElement("canvas"); c.width = 384; c.height = 512; const g = c.getContext("2d");
                                             const gr = g.createLinearGradient(0, 0, 384, 512); gr.addColorStop(0, "#d9a070"); gr.addColorStop(1, "#30405a"); g.fillStyle = gr; g.fillRect(0, 0, 384, 512);
                                             for (let i = 0; i < 400; i++) { g.fillStyle = `rgba(${i % 255},${(i * 7) % 255},90,.35)`; g.fillRect((i * 37) % 384, (i * 91) % 512, 9, 9); }
                                             const bytes = new Uint8Array(await (await new Promise((r) => c.toBlob(r, "image/png"))).arrayBuffer());
                                             window.bee.readImage = async () => bytes;
                                             const pic = vm.flowAdd("pic", { x: 30, y: 40 }, false); pic.path = "/tmp/ex.png";
                                             const ex = vm.flowAdd("tool", { x: 330, y: 40 }, false); ex.tool = "extract";
                                             vm.flow.links.push({ from: pic.id, to: ex.id });
                                             const live = vm.flow.nodes.find((x) => x.id === ex.id); live.showOpts = true;
                                             if (vm.flowNodeW(live) < 600) window.__errors.push("chain-extract-live: didn't widen for the picture beside the sliders");
                                             await new Promise((r) => setTimeout(r, 1200));
                                             if (live.livePrev !== "ok") window.__errors.push("chain-extract-live: no live preview (" + live.livePrev + ")");
                                             vm.flowSetOptLive(live, "deAmount", 0.9); await new Promise((r) => setTimeout(r, 100)); }],
      ["chain-tools-menu", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;
                                     vm.flowUi.add = true; vm.flowUi.toolsMenu = true;
                                     const all = vm.FLOW_TOOL_GROUPS.flatMap((g) => g.tools);
                                     const missing = vm.FLOW_TOOLS.map((t) => t.id).filter((id) => !all.includes(id));
                                     if (missing.length) window.__errors.push("chain-tools-menu: tools not in the menu: " + missing.join(", ")); }],
      ["i2i-krea-edit", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png";  // ✏️ Krea 2 edits
                                  vm.form.edit_recipe = ""; vm.setI2iMode("edit"); vm.pickI2iModel("krea2_turbo_mlx_mixed"); vm.form.krea2_kind = "identity";
                                  if (!vm.editModelId().startsWith("krea2_")) window.__errors.push("i2i-krea-edit: Krea 2 wasn't picked: " + vm.editModelId());
                                  if (vm.editRefMax() !== 1) window.__errors.push("i2i-krea-edit: Krea 2 should take 1 More picture");
                                  setTimeout(() => { const t = document.querySelector(".krea2-edit"); if (t) t.scrollIntoView({ block: "center" }); else window.__errors.push("i2i-krea-edit: no Krea 2 settings"); }, 80); }],
      ["i2i-expand-qwen", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png";  // ↔ Qwen-Image 2.1 Expand
                                    vm.form.edit_model = "flux2_klein_mlx_q4"; vm.setI2iMode("outpaint"); vm.form.outpaint_engine = "qwen";
                                    vm.form.outpaint = { left: 128, right: 128, top: 0, bottom: 0 }; }],
      ["create-shape-cards", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "create"; vm.ptool = "";
                                       const m = vm.models.find((x) => x.family === "sdxl"); if (m) vm.form.model = m.id;
                                       vm.cfolds = { ...vm.cfolds, size: false }; await vm.$nextTick();
                                       vm.pickTier(vm.sizeTiers.find((t) => t.side === 1024) || vm.sizeTiers[1]);
                                       const want = ["704x1408", "768x1344", "832x1216", "896x1152", "1024x1024", "1216x832", "1344x768", "1408x704"];
                                       const all = vm.allSizes.flatMap((g) => g.items.map((o) => o.w + "x" + o.h));
                                       const miss = want.filter((k) => !all.includes(k)); if (miss.length) window.__errors.push("create-shape-cards: list lacks " + miss.join(", "));
                                       if (!all.includes("512x512") || !all.includes("256x256")) window.__errors.push("create-shape-cards: no small sizes");
                                       const tall = vm.shapeTiles.find((t) => t.label === "2:3"); vm.pickShape(tall); await vm.$nextTick();
                                       if (!(vm.form.width === 832 && vm.form.height === 1216)) window.__errors.push("create-shape-cards: 2:3 gave " + vm.form.width + "x" + vm.form.height);
                                       if (!vm.shapeTiles.find((t) => t.label === "2:3").on) window.__errors.push("create-shape-cards: 2:3 not lit");
                                       vm.pickTier(vm.sizeTiers[vm.sizeTiers.length - 1]); await vm.$nextTick();
                                       if (!(vm.form.height > vm.form.width && vm.form.width > 832)) window.__errors.push("create-shape-cards: Large lost the shape " + vm.form.width + "x" + vm.form.height);
                                       const sizes = vm.shapeTiles.map((t) => t.w + "x" + t.h); if (new Set(sizes).size !== sizes.length) window.__errors.push("create-shape-cards: two shapes, one size: " + sizes.join(" "));
                                       vm.pickShape(tall); vm.pickTier(vm.sizeTiers.find((t) => t.side === 1024) || vm.sizeTiers[1]);
                                       setTimeout(() => { const t = document.querySelector(".size-shapes"); if (t) t.scrollIntoView({ block: "center" }); else window.__errors.push("create-shape-cards: no shapes"); }, 80); }],
      ["create-model-star-sizes", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "create"; vm.ptool = "";  // 📐 each model starts on its own ★ size, in your shape
                                       vm.sys = { ...vm.sys, ram_gb: 64 }; const got = {}; const extra = [];
                                       for (const [id, family] of [["h3_image", "h3"], ["ernie_turbo_mlx_q4", "ernie"]]) if (!vm.models.some((m) => m.id === id)) extra.push({ id, label: id, family, engine: "mlx", downloaded: true, installed: true, enough_ram: true, defaults: { width: 1024, height: 1024, steps: 8, cfg: 1 } });
                                       vm.models.push(...extra);
                                       for (const id of ["moss_base_mlx", "h3_image", "zimage_turbo_mlx_q4", "ernie_turbo_mlx_q4", "qwen21_turbo_mlx_q4", "sdxl"]) {
                                         if (!vm.models.some((m) => m.id === id)) continue;
                                         vm.form.width = 832; vm.form.height = 1216; vm.selectModel(id); await new Promise((r) => setTimeout(r, 60));
                                         got[id] = vm.form.width + "x" + vm.form.height;
                                         if (!(vm.form.height > vm.form.width)) window.__errors.push("create-model-star-sizes: " + id + " lost the portrait shape: " + got[id]);
                                         const tile = vm.allSizes.flatMap((g) => g.items).find((o) => o.w === vm.form.width && o.h === vm.form.height); if (id !== "qwen21_turbo_mlx_q4" && (!tile || !tile.star)) window.__errors.push("create-model-star-sizes: " + id + " isn't on a ★ size: " + got[id]);
                                         if (vm.currentTier !== (vm.idealTier || {}).id) window.__errors.push("create-model-star-sizes: " + id + " isn't on its ★ tier: " + got[id]);
                                       }
                                       if (got.h3_image && got.h3_image !== "1088x1456") window.__errors.push("create-model-star-sizes: MiniMax-H3 gave " + got.h3_image);
                                       if (got.ernie_turbo_mlx_q4 && got.ernie_turbo_mlx_q4 !== "848x1264") window.__errors.push("create-model-star-sizes: ERNIE gave " + got.ernie_turbo_mlx_q4);
                                       if (got.zimage_turbo_mlx_q4 && got.zimage_turbo_mlx_q4 !== "832x1248") window.__errors.push("create-model-star-sizes: Z-Image gave " + got.zimage_turbo_mlx_q4);
                                       if (Object.keys(got).length < 6) window.__errors.push("create-model-star-sizes: only tried " + JSON.stringify(got));
                                       vm.models.splice(0, vm.models.length, ...vm.models.filter((m) => !extra.includes(m))); vm.selectModel("sdxl");
                                       vm.cfolds = { ...vm.cfolds, size: false }; setTimeout(() => { const t = document.querySelector(".size-shapes"); if (t) t.scrollIntoView({ block: "center" }); }, 80); }],
      ["queue-flame-colour", async (vm) => { vm.error = ""; vm.tab = "create";  // 🔥 the queue's flame really changes colour
                                       vm.jobEngines = { ...vm.jobEngines, 9101: "mlx", 9102: "mlx" };
                                       vm.queue = [{ id: 9101, cmd: "generate", model: "zimage_turbo_mlx_q4", steps: 9, state: "running", prompt: "a fox" },
                                                   { id: 9102, cmd: "generate", model: "zimage_turbo_mlx_q4", steps: 9, state: "queued", prompt: "a cat" }];
                                       await vm.$nextTick(); await new Promise((r) => setTimeout(r, 60));
                                       const els = [...document.querySelectorAll(".job-engine")];
                                       if (!els.length) { window.__errors.push("queue-flame-colour: no flame in the queue"); return; }
                                       const f = els.map((e) => e.className + " → " + getComputedStyle(e).filter);
                                       if (!els.some((e) => /hue-rotate/.test(getComputedStyle(e).filter))) window.__errors.push("queue-flame-colour: no flame is coloured: " + f.join(" | "));
                                       const q = document.querySelector(".job-engine"); if (q) q.scrollIntoView({ block: "center" }); }],
      ["video-h3-copy", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "video"; vm.sys = { ...vm.sys, ram_gb: 64 };  // 🧱 Model copy row on big Macs
                                       vm.vid.model = "h3"; vm.vid.quality = "best"; vm.vid.h3prec = "bf16"; await vm.$nextTick(); await new Promise((r) => setTimeout(r, 60));
                                       const row = document.querySelector(".vid-h3prec");
                                       if (!row || row.querySelectorAll("button").length !== 3) { window.__errors.push("video-h3-copy: no Model copy row with 3 choices"); return; }
                                       if (!/BF16/.test(row.querySelector("button.on")?.textContent || "")) window.__errors.push("video-h3-copy: Full BF16 not lit");
                                       vm.vid.h3dec = "crisp"; await vm.$nextTick();
                                       const dec = document.querySelector(".vid-h3dec");
                                       if (!dec || dec.querySelectorAll("button").length !== 3 || !/Crisp/.test(dec.querySelector("button.on")?.textContent || "")) window.__errors.push("video-h3-copy: no Decoder row with ✨ Crisp lit");
                                       row.scrollIntoView({ block: "center" }); }],
      ["pc-edition", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "create"; const old = vm.sys;  // 🖥 Protoart Studio PC
                                       vm.sys = { ...vm.sys, edition: "pc" }; await vm.$nextTick();
                                       const brand = document.querySelector(".brand-text span")?.textContent || "";
                                       if (!/PA-1 PC/.test(brand)) window.__errors.push("pc-edition: brand says " + brand);
                                       vm.pcWords(); const left = (document.body.innerText.match(/\b(this|your) Mac\b/g) || []).length;
                                       if (left) window.__errors.push("pc-edition: " + left + " 'this Mac' left on the page");
                                       vm.status = "Size set to Medium for this Mac"; await vm.$nextTick();
                                       if (!/this PC/.test(vm.status)) window.__errors.push("pc-edition: status still says " + vm.status);
                                       vm.sys = { ...old, edition: "mac" }; await vm.$nextTick();
                                       if (!/PA-1 Mac/.test(document.querySelector(".brand-text span")?.textContent || "")) window.__errors.push("pc-edition: the Mac brand didn't come back"); }],
      ["pc-look-create", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "create"; vm.sys = { ...vm.sys, edition: "pc", gpu: { name: "NVIDIA GeForce RTX 4070", vram_gb: 12 } };  // 🖥 how the PC looks
                                         vm.pcSetup = { torch: false, download_gb: 3.2 }; await vm.$nextTick(); vm.pcWords(); }],
      ["pc-look-video", async (vm) => { vm.tab = "video"; vm.pcSetup = { torch: true }; await vm.$nextTick(); vm.pcWords(); }],
      ["pc-look-train", async (vm) => { vm.tab = "train"; if (vm.openTrain) vm.openTrain(); await vm.$nextTick(); vm.pcWords(); }],
      ["show-person-swap", async (vm) => {  // (screenshot: 🎭 Person swap picked in 🕺 Swap a character)
        vm.error = ""; vm.tab = "i2i"; vm.form.edit_recipe = ""; vm.i2iMix = false; vm.form.init_image = "/tmp/p1.png"; vm.form.edit_refs = ["/tmp/p2.png"];
        vm.pickI2iGroup(vm.I2I_GROUPS.find((g) => g.id === "people")); await new Promise((r) => setTimeout(r, 150));
        vm.pickCharMethod("person_swap"); vm.form.ps_target = "the man in the leather jacket"; await vm.$nextTick();
        if (vm.form.edit_recipe !== "person_swap") window.__errors.push("show-person-swap: not picked: " + vm.form.edit_recipe);
        setTimeout(() => (document.querySelector(".ps-target") || document.querySelector(".char-swap"))?.scrollIntoView({ block: "center" }), 80); }],
      ["show-krea-pose", async (vm) => {  // (screenshot: 🦴 Follow a pose with Krea 2)
        vm.error = ""; vm.tab = "create"; vm.form.model = "krea2_turbo_mlx_mixed"; vm.sys = { ...vm.sys, ram_gb: 32 }; await vm.$nextTick();
        vm.opts.ui_mode = "advanced"; vm.cfolds.cc = false; vm.form.cc.image = "/tmp/p1.png"; vm.form.cc.follow = "pose"; vm.form.cc.krea_strength = 1.0; await vm.$nextTick();
        setTimeout(() => { const t = [...document.querySelectorAll("label")].find((l) => /holds the pose/.test(l.textContent));
                           if (t) t.scrollIntoView({ block: "center" }); else window.__errors.push("show-krea-pose: no Krea 2 slider"); }, 120); }],
      ["show-fast-vision", (vm) => { vm.tab = "settings"; setTimeout(() => { vm.settingsQuery = "fast vision"; vm.settingsSearch && vm.settingsSearch(); }, 100);
        setTimeout(() => { const t = [...document.querySelectorAll("label.check")].find((l) => /Fast vision/.test(l.textContent)); if (t) t.scrollIntoView({ block: "center" }); else window.__errors.push("show-fast-vision: no switch"); }, 400); }],
      ["show-stage3d", async (vm) => { vm.tab = "create"; vm.form.model = "krea2_turbo_mlx_mixed"; vm.openStage3d(); await vm.$nextTick();
        await new Promise((r) => setTimeout(r, 7000)); const doc = document.querySelector(".stage3d-frame")?.contentDocument;
        try { f0(doc); } catch (e) { /* */ }
        function f0(d) { const w = d && d.defaultView; if (w && w.closeQuickstart) w.closeQuickstart(); const q = d && d.getElementById("quickstart-overlay"); if (q) { q.classList.remove("active"); q.style.display = "none"; } }
        await new Promise((r) => setTimeout(r, 800)); }],
      ["show-i2i-slider", async (vm) => {  // (screenshot: ↔ Before / after on a finished Image to image result)
        vm.tab = "i2i"; vm.form.init_image = "/tmp/sl_before.png"; vm.session.unshift({ _tab: "i2i", kind: "edit", path: "/tmp/sl_after.png", width: 543, height: 724, settings: {} });
        vm.i2iSlide = true; vm.i2iCompare = false; vm.i2iSplit = 0.45; await vm.$nextTick();
        setTimeout(() => { if (!document.querySelector(".i2i-slide canvas")) window.__errors.push("show-i2i-slider: no slider"); document.querySelector(".i2i-preview")?.scrollIntoView({ block: "start" }); }, 600); }],
      ["show-chain-lora-stars", (vm) => { vm.tab = "flow"; vm.flowTemplate("headswap", false);
        vm.loras = ["Klein9B-Detail-Slider_v1", "KleinBase4B_PoseTransfer", "KleinBase4B_ReplaceSubject", "KleinBase9B_PoseTransfer", "MIGK4", "MIGUNOVKLEINB4"]
          .map((name) => ({ name: name + ".safetensors", family: "flux2", family_name: "FLUX.2 Klein" }));
        vm.favLoras.splice(0, vm.favLoras.length, "MIGK4.safetensors");
        const n = vm.flow.nodes.find((x) => x.type === "edit"); n.model = "klein"; n.adv = true; n.loras = [];
        vm.flowLoraPickOpen(n);
        if (vm.flowLoraShown(n)[0].name !== "MIGK4.safetensors") window.__errors.push("show-chain-lora-stars: the ★ one isn't first");
        vm.toggleFavLora(vm.flowLoraShown(n)[3]);
        if (vm.flowLoraShown(n).filter((l) => vm.isFavLora(l)).length !== 2) window.__errors.push("show-chain-lora-stars: ★ didn't add a favourite");
        setTimeout(() => { if (!document.querySelector(".fn-lora-menu .fn-lora-opt .fav-star.on")) window.__errors.push("show-chain-lora-stars: no ★ in the menu"); }, 500); }],
      ["show-likeness", async (vm) => {  // (screenshot: 💪 Likeness and what each extra picture brings)
        vm.error = ""; vm.tab = "i2i"; vm.form.edit_recipe = ""; vm.i2iMix = false; vm.setI2iMode("edit");
        vm.pickI2iGroup(vm.I2I_GROUPS.find((g) => g.id === "edit"));
        vm.form.edit_model = "klein"; if (vm.models.find((m) => m.id === "klein")) vm.form.edit_model = "klein";
        vm.form.init_image = "/tmp/p1.png"; vm.form.edit_refs = ["/tmp/p2.png", "/tmp/sl_after.png"];
        vm.form.h3_roles = ["person", "person", "outfit"]; vm.form.ref_weights = [1.5, 0.7];
        await vm.$nextTick();
        const a = vm.likenessArgs();
        if (JSON.stringify(a.ref_roles) !== '["person","outfit"]') window.__errors.push("show-likeness: roles " + JSON.stringify(a));
        if (vm.likenessFamily() && JSON.stringify(a.ref_weights) !== "[1.5,0.7]") window.__errors.push("show-likeness: weights " + JSON.stringify(a));
        if (!vm.refRoleSentences().includes("Take only the outfit from Picture 3")) window.__errors.push("show-likeness: words " + vm.refRoleSentences());
        setTimeout(() => { const el = document.querySelector(".edit-ref.ref-card"); if (el) el.scrollIntoView({ block: "center" });
          if (vm.likenessFamily() && !document.querySelector(".ref-likeness")) window.__errors.push("show-likeness: no slider"); }, 300); }],
      ["show-likeness-swap", async (vm) => {
        vm.error = ""; vm.tab = "i2i"; vm.form.edit_recipe = ""; vm.i2iMix = false;
        vm.form.init_image = "/tmp/a.png"; vm.form.edit_refs = ["/tmp/b.png", "/tmp/p2.png"];
        vm.pickI2iGroup(vm.I2I_GROUPS.find((g) => g.id === "people"));
        setTimeout(() => { const el = document.querySelector(".edit-ref.ref-card") || document.querySelector(".char-swap"); if (el) el.scrollIntoView({ block: "center" });
          window.__notes = (window.__notes || []).concat(["swap shows ref cards: " + !!document.querySelector(".edit-ref.ref-card")]); }, 300); }],
      ["show-chain-likeness", async (vm) => { vm.tab = "flow"; vm.flowTemplate("headswap", false);
        const n = vm.flow.nodes.find((x) => x.type === "edit"); n.model = "klein";
        vm.flowSetPic(n, "p2", "picRoles", "face"); vm.flowSetPic(n, "p2", "picWeights", 1.4);
        await vm.$nextTick();
        if (!vm.flowPicPorts(n).includes("p2")) window.__errors.push("show-chain-likeness: Picture 2 not wired " + JSON.stringify(vm.flowPicPorts(n)) + " pics " + n.pics);
        if (vm.flowPicWeight(n, "p2") !== 1.4 || vm.flowPicRole(n, "p2") !== "face") window.__errors.push("show-chain-likeness: not kept");
        setTimeout(() => { const e = document.querySelector(".fn-pic select"); if (!e) window.__errors.push("show-chain-likeness: no role menu in the step"); else e.scrollIntoView({ block: "center" }); }, 400); }],
      ["show-redraw-light", async (vm) => { vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.setI2iMode("change");
        vm.form.i2i_use_init = true; vm.form.redraw_graft = "light"; vm.form.redraw_cast_fix = true; await vm.$nextTick();
        setTimeout(() => { const e = document.querySelector(".graft-row"); if (!e) window.__errors.push("show-redraw-light: no 🌗 menu"); else e.scrollIntoView({ block: "center" }); }, 300); }],
      ["paint-lineart-how", async (vm) => {  // ◑ Separate line art: the two ways, Darkness → see-through hides ⬛ Solid blacks
        vm.tab = "paint"; await vm.$nextTick(); await vm.paintOpen("/tmp/sl_before.png", "lineart"); vm.paint.name = vm.paint.name || "sl_before.png";
        await new Promise((r) => setTimeout(r, 400));
        const seg = document.querySelector(".paint-lineart-how");
        if (!seg) { window.__errors.push("paint-lineart-how: no method choice"); return; }
        if (!/Darkness/.test(seg.querySelector("button.on").textContent)) window.__errors.push("paint-lineart-how: ◑ Darkness → see-through isn't the default");
        if (!document.querySelector(".paint-inkx input")) window.__errors.push("paint-lineart-how: no Ink strength");
        seg.querySelectorAll("button")[1].click(); await new Promise((r) => setTimeout(r, 200));
        if (!/Solid blacks/.test(document.querySelector(".paint-lineart-row").textContent)) window.__errors.push("paint-lineart-how: 🔍 Find the lines has no Solid blacks");
        seg.querySelectorAll("button")[0].click(); await new Promise((r) => setTimeout(r, 200));
        const row = document.querySelector(".paint-lineart-row").textContent;
        if (vm.paint.o.method !== "exact" || /Solid blacks/.test(row) || !/as much ink as it is dark/.test(row)) window.__errors.push("paint-lineart-how: Darkness → see-through not chosen (" + vm.paint.o.method + ", disabled " + seg.querySelectorAll("button")[1].disabled + ", look " + vm.paint.look + ")");
      }],
      ["show-paint-clear", async (vm) => { vm.session.shift(); vm.tab = "paint"; await vm.$nextTick(); await vm.paintOpen("/tmp/sl_before.png"); vm.paint.name = vm.paint.name || "sl_before.png";
        setTimeout(() => { if (!document.querySelector(".paint-clear")) window.__errors.push("show-paint-clear: no Clear canvas button"); }, 600); }],
      ["show-paint-cleared", (vm) => { vm.paintClear(); setTimeout(() => { if (!document.querySelector(".paint-empty")) window.__errors.push("show-paint-cleared: not cleared"); }, 300); }],
      ["show-done", async (vm) => { vm.paint && vm.paintClose(); vm.stage3d.open = false; vm.opts.ui_mode = "basic"; vm.form.cc.image = ""; vm.form.edit_refs = []; vm.form.init_image = ""; vm.form.edit_recipe = ""; }],
      ["stage3d", async (vm) => { vm.tab = "create"; vm.form.model = "flux2_klein_mlx_q4"; vm.openStage3d(); await vm.$nextTick();  // 🎭 the 3D pose stage
                                  await new Promise((r) => setTimeout(r, 6000));
                                  const f = document.querySelector(".stage3d-frame"); if (!f) window.__errors.push("stage3d: no frame");
                                  const doc = f && f.contentDocument; const btns = doc ? [...doc.querySelectorAll(".dock-btn")].map((b) => b.textContent.trim()) : [];
                                  if (doc && !btns.some((t) => t.includes("Use for Pose"))) window.__errors.push("stage3d: no Use for Pose button: " + btns.slice(0, 5));
                                  const qs = doc && doc.getElementById("btn-quickstart-close"); if (qs) qs.click(); }],
      ["stage3d-done", async (vm) => { vm.stage3d.open = false; }],
      ["pc-look-done", async (vm) => { vm.sys = { ...vm.sys, edition: "mac" }; vm.pcSetup = null; vm.tab = "create"; }],
      ["create-zimage-tips", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "create"; vm.ptool = "";  // 💡 Z-Image tips
                                       vm.form.model = "zimage_turbo_mlx_q4"; vm.form.prompt = "a woman in a cafe"; vm.ziRealSkin(true);
                                       if (!vm.ziRealSkinOn() || !vm.form.prompt.startsWith("a woman in a cafe, ")) window.__errors.push("create-zimage-tips: Real skin didn't add its tags");
                                       vm.ziRealSkin(false); if (vm.form.prompt !== "a woman in a cafe") window.__errors.push("create-zimage-tips: Real skin didn't take its tags out: " + vm.form.prompt);
                                       vm.ziRealSkin(true); vm.ziTipsOpen = true; setTimeout(() => { const t = document.querySelector(".zi-tips"); if (t) t.scrollIntoView(); else window.__errors.push("create-zimage-tips: no tips box"); }, 80); }],
      ["i2i-mockup-wrap", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png";  // 🌀 Mockup's Wrap
                                    vm.setI2iMode("mockup"); vm.mock.design = "/tmp/p2.png"; vm.mock.wrap = "light";
                                    setTimeout(() => { vm.mock.prev = { data: "/tmp/p1.png", width: 600, height: 400, scale: 1, box: [0, 0, 600, 400], corners: [], turn: 0, found: true }; vm.mock.err = "";
                                                       const t = document.querySelector(".mockup-card"); if (!t) window.__errors.push("i2i-mockup-wrap: no mockup card");
                                                       const mp = document.querySelector(".mock-paint"); if (!mp) window.__errors.push("i2i-mockup-wrap: no print-area tools"); else mp.scrollIntoView({ block: "center" }); }, 60); }],
      ["i2i-mockup-blendif", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png";  // 🎚 Blend If + 🎨 colour layer
                                    vm.setI2iMode("mockup"); vm.mock.torn = false; vm.mock.design = ""; vm.mock.colourOn = true; vm.mockUnder(1, 60); vm.mockUnder(0, 90);
                                    const pl = vm.mockPlace();
                                    if (!pl.color || !pl.under || pl.under[0] !== 90 || pl.under[1] !== 90) window.__errors.push("i2i-mockup-blendif: place is " + JSON.stringify(pl));
                                    setTimeout(() => { vm.mock.prev = { data: "/tmp/p1.png", width: 600, height: 400, scale: 1, box: [0, 0, 600, 400], corners: [], turn: 0, found: true }; vm.mock.err = "";
                                                       const b = document.querySelector(".mock-blendif"); if (!b) window.__errors.push("i2i-mockup-blendif: no Blend If box"); else b.scrollIntoView({ block: "center" }); }, 60); }],
      ["chain-recolour", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "flow"; vm.flow.nodes = []; vm.flow.links = [];  // 🎨 Recolour template
                                    vm.flowTemplate("colourlayer", false);
                                    const w = vm.flow.nodes.find((n) => n.type === "wrap");
                                    if (!w || !w.wrapColourOn) { window.__errors.push("chain-recolour: no Wrap step with the colour on (template applied?)"); return; }
                                    vm.flow.sel = w.id; }],
      ["video-upscale", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "video";  // 🔍 Make a video bigger
                                   vm.vidUp.video = "/tmp/clip.mp4"; vm.vidUp.how = "seedvr2";
                                   setTimeout(() => { const c = document.querySelector(".vid-up"); if (!c) window.__errors.push("video-upscale: no panel"); else c.scrollIntoView({ block: "center" });
                                                      const o = [...document.querySelectorAll(".vid-up option")].find((x) => x.value === "seedvr2_7b");
                                                      if (!o) window.__errors.push("video-upscale: no 7B choice"); }, 60); }],
      ["lib-moodboard", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "library";  // 🧩 Moodboard window
                                   await new Promise((r) => setTimeout(r, 200));
                                   if (!vm.lib.results.length) await vm.queryLibrary();
                                   const ids = (vm.libShown || []).slice(0, 4).map((r) => r.id);
                                   vm.mbOpen(ids);
                                   if (!vm.mb.open || vm.mb.paths.length < 2) { window.__errors.push("lib-moodboard: didn't open with " + ids.length + " pictures"); return; }
                                   vm.mb.prev = { data: vm.fileUrl(vm.mb.paths[0]), width: 900, height: 506 }; vm.mb.busy = false; }],
      ["chain-moodboard", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "flow"; vm.mb.open = false; vm.flow.nodes = []; vm.flow.links = [];  // 🧩 Pictures → moodboard → new picture
                                   vm.flowTemplate("moodmake", false);
                                   const m = vm.flow.nodes.find((n) => n.type === "moodboard");
                                   if (!m || vm.flow.links.filter((l) => l.to === m.id).length !== 3) window.__errors.push("chain-moodboard: the Moodboard step isn't cabled to 3 pictures");
                                   else vm.flow.sel = m.id; }],
      ["i2i-areas", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png"; vm.setI2iMode("edit"); vm.i2iMix = false; vm.form.edit_recipe = "";  // 🗺 Areas
                                   const jobs = []; const old = vm.runJob; vm.runJob = async (cmd, a) => { jobs.push([cmd, a]); return { path: "/tmp/out" + jobs.length + ".png" }; };
                                   vm.i2iAreas = [{ mask: "data:image/png;base64,AAA", words: "a red leather jacket", thumb: "" }, { mask: "data:image/png;base64,BBB", words: "a blue sky", thumb: "" }];
                                   await vm.i2iAreasRun(); vm.runJob = old;
                                   if (jobs.length !== 2 || jobs[1][1].init_image !== "/tmp/out1.png" || jobs[0][1].mask !== "data:image/png;base64,AAA" || jobs[1][1].prompt !== "a blue sky")
                                     window.__errors.push("i2i-areas: jobs were " + JSON.stringify(jobs.map((j) => [j[0], j[1].init_image, j[1].prompt])));
                                   await vm.$nextTick(); const c = document.querySelector(".i2i-areas"); if (!c) window.__errors.push("i2i-areas: no card (mode " + vm.form.i2i_mode + ", mix " + vm.i2iMix + ", tryon " + vm.isTryOn() + ", edit card " + !!document.querySelector(".edit-model-card") + ")"); else c.scrollIntoView({ block: "center" }); }],
      ["lang-es", async (vm) => { vm.error = ""; vm.tab = "create";  // 🌐 Spanish, then back to English
                                   vm.setLang("es"); await vm.$nextTick(); await new Promise((r) => setTimeout(r, 80));
                                   const nav = [...document.querySelectorAll("button")].map((b) => b.textContent.trim());
                                   if (!nav.some((t) => /Crear$/.test(t)) || !nav.some((t) => /Imagen a imagen$/.test(t))) window.__errors.push("lang-es: the tabs aren't in Spanish: " + nav.slice(0, 12).join(" | "));
                                   vm.tab = "flow"; await vm.$nextTick(); await new Promise((r) => setTimeout(r, 80));
                                   const fb = [...document.querySelectorAll(".flow-bar button, button")].map((b) => b.textContent.trim());
                                   if (!fb.some((t) => /Plantillas/.test(t))) window.__errors.push("lang-es: Chain's Templates isn't in Spanish (new content)");
                                   vm.setLang("en"); await new Promise((r) => setTimeout(r, 50));
                                   const back = [...document.querySelectorAll("button")].map((b) => b.textContent.trim());
                                   if (back.some((t) => /Plantillas|Imagen a imagen$/.test(t))) window.__errors.push("lang-es: didn't go back to English");
                                   vm.setLang("auto"); vm.tab = "create"; }],
      ["create-cfg-zero", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "create"; vm.ptool = "";  // 🎯 CFG-Zero* for MOSS
                                    vm.form.model = "moss_base_mlx"; vm.form.cfg = 2.5; vm.form.cfg_zero = true;
                                    setTimeout(() => { const c = document.querySelector(".cfg-zero"); if (!c) window.__errors.push("create-cfg-zero: no switch (family " + vm.family + ")"); else c.scrollIntoView({ block: "center" });
                                                       if (!vm.createArgs().cfg_zero) window.__errors.push("create-cfg-zero: not sent"); }, 80); }],
      ["train-shrink", async (vm) => {  // 🗜 Train → Shrink a LoRA, and the small copy after training
        vm.error = ""; vm.tab = "train"; vm.setTrainMode("shrink");
        vm.loras = [...(vm.loras || []).filter((l) => l.name !== "big_style"), { name: "big_style", family: "sdxl", file: "/x/big_style.safetensors", size_mb: 228 }];
        await new Promise((r) => setTimeout(r, 300));
        const item = [...document.querySelectorAll(".shrink-card .lora-item")].find((b) => /big_style/.test(b.textContent));
        if (!item) { window.__errors.push("train-shrink: the LoRA isn't in the list"); return; }
        item.click(); await vm.$nextTick();
        if (vm.shrinkUi.name !== "big_style" || document.querySelectorAll(".shrink-ranks button").length !== 6) window.__errors.push("train-shrink: pick / sizes");
        vm.shrinkUi.result = { name: "big_style_r4", path: "/x/big_style_r4.safetensors", from_mb: 228, size_mb: 4.1, from_rank: 128, rank: 4, kept: 0.973 };
        await vm.$nextTick();
        if (!/97\.3%/.test(document.querySelector("main").textContent)) window.__errors.push("train-shrink: the result doesn't say what it kept");
        vm.setTrainMode("lora"); vm.train.small_copy = true; await vm.$nextTick();
        if (!document.querySelector('select[title^="How small"]')) window.__errors.push("train-shrink: no small-copy size in LoRA training");
        vm.train.small_copy = false; vm.setTrainMode("shrink");
      }],
      ["create-turbo-fetch", async (vm) => {  // ⚡ the turbo not on this Mac yet: it's fetched (MOSS-Image · Base)
        vm.queue = []; vm.error = ""; vm.tab = "create"; localStorage.removeItem("protoart.turboOff.moss_base_mlx");
        vm._turboTried = {}; vm.loras = (vm.loras || []).filter((l) => !/moss_base_8steps/.test(l.name));
        const asked = []; const old = window.call;
        window.call = async (cmd, a) => { asked.push(cmd); if (cmd === "lora_hf_download") return { name: "moss_base_8steps_dmd2_lora" }; if (cmd === "list_loras") return [{ name: "moss_base_8steps_dmd2_lora", family: "moss", few_steps: 8 }]; return old(cmd, a); };
        vm.form.loras = []; vm.form.model = "moss_base_mlx"; await vm.defaultTurboApply(); window.call = old;
        if (!asked.includes("lora_hf_download")) window.__errors.push("create-turbo-fetch: not fetched (asked: " + asked.join(",") + "; status: " + vm.status + ")");
        if (vm.form.steps !== 8) window.__errors.push("create-turbo-fetch: steps " + vm.form.steps + " · " + vm.status);
      }],
      ["create-turbo-choices", async (vm) => {  // ⚡ MOSS-Image · Base: every MOSS turbo LoRA at the top, one on, switch between them
        vm.queue = []; vm.error = ""; vm.tab = "create"; localStorage.removeItem("protoart.turboOff.moss_base_mlx");
        const base = "moss_base_8steps_dmd2_lora", mini = "moss_image_sft_4step_v2.0_rank1_bf16";
        vm.loras = [...(vm.loras || []).filter((l) => ![base, mini].includes(l.name)), { name: base, family: "moss", few_steps: 8 }, { name: mini, family: "moss", few_steps: 4 }];
        vm.form.loras = []; vm.form.model = "moss_base_mlx"; await vm.onModelChange(); await vm.$nextTick();
        const names = vm.form.loras.map((l) => l.name);
        if (names[0] !== base || !names.includes(mini)) window.__errors.push("create-turbo-choices: not both at the top: " + names.join(","));
        const m = vm.form.loras.find((l) => l.name === mini);
        if (!m || m.on !== false) window.__errors.push("create-turbo-choices: the other turbo isn't off");
        vm.loraOnSet(m, true);
        if (vm.form.loras.find((l) => l.name === base).on !== false || vm.form.steps !== 4) window.__errors.push("create-turbo-choices: switching didn't swap (" + vm.form.steps + ")");
        vm.loraOnSet(m, false);
        if (vm.form.steps < 20) window.__errors.push("create-turbo-choices: all off didn't go back to full steps");
        vm.form.loras = [];
      }],
      ["create-turbo-keeps-loras", async (vm) => {  // ⚙ All settings (a 4-step picture), then MOSS-Image · Base: every LoRA stays
        vm.queue = []; vm.error = ""; vm.tab = "create"; localStorage.removeItem("protoart.turboOff.moss_base_mlx");
        const base = "moss_base_8steps_dmd2_lora", mini = "moss_image_sft_4step_v2.0_rank1_bf16", style = "my_moss_style";
        vm.loras = [...(vm.loras || []).filter((l) => ![base, mini, style].includes(l.name)), { name: base, family: "moss", few_steps: 8 },
                    { name: mini, family: "moss", few_steps: 4 }, { name: style, family: "moss" }];
        vm.form.model = "moss_mlx";
        vm.form.loras = [{ name: style, weight: 0.8 }, { name: mini, weight: 1 }, { name: "renamed_or_missing_lora", weight: 1 }];
        vm.form.model = "moss_base_mlx"; await vm.onModelChange(); await vm.$nextTick();
        const by = Object.fromEntries(vm.form.loras.map((l) => [l.name, l]));
        if (!by[style] || !by["renamed_or_missing_lora"]) window.__errors.push("create-turbo-keeps-loras: LoRAs dropped: " + Object.keys(by).join(","));
        if (!by[mini] || by[mini].on === false) window.__errors.push("create-turbo-keeps-loras: the picture's own turbo was switched off");
        if (!by[base] || by[base].on !== false) window.__errors.push("create-turbo-keeps-loras: Base's turbo not offered (off)");
        vm.form.loras = [];
      }],
      ["create-lora-trigger-out", async (vm) => {  // ✕ a LoRA: its trigger word leaves the prompt too (unless another uses it)
        vm.tab = "create"; vm.form.loras = [{ name: "stone-ski-x", weight: 1 }, { name: "other-x", weight: 1 }];
        vm.trigInfo = { ...vm.trigInfo, "stone-ski-x": { words: ["stone_ski"], saved: true }, "other-x": { words: ["shared"], saved: true } };
        const old = vm.activeTriggers;
        vm.activeTriggers = (n) => ({ "stone-ski-x": ["stone_ski", "shared"], "other-x": ["shared"] })[n] || [];
        vm.form.prompt = "a portrait, shared, stone_ski";
        vm.loraRemove(0);
        if (vm.inPrompt("stone_ski") || !vm.inPrompt("shared")) window.__errors.push("create-lora-trigger-out: " + vm.form.prompt);
        vm.activeTriggers = old; vm.form.loras = []; vm.form.prompt = "";
      }],
      ["i2i-moss-edit-turbo", async (vm) => {  // ⚡ Edit with words on a MOSS-Image file: its own turbo menu, best tested first
        const m = { id: "own_moss_x", label: "Dirty-MossV3-CONVROT8 (your MOSS-Image file)", family: "moss", own_moss: "base", cached: true, defaults: {} };
        vm.models.push(m);
        vm.loras.push({ name: "moss_image_sft_4step_v2.0_rank1_bf16", family: "moss", few_steps: 4 },
                      { name: "moss_base_8steps_dmd2_lora", family: "moss", few_steps: 8 });
        const rows = vm.editTurboRows(m.id).map((l) => l.name), pick = vm.editTurboPick(m.id);
        const args = vm.mossTurboArgs(m.id);
        vm.editTurboSet(m.id, "");
        const none = vm.mossTurboArgs(m.id);
        vm.editTurboSet(m.id, null);
        if (rows.length !== 2 || !pick || !args.moss_turbo || args.moss_turbo.cfg !== 1 || Object.keys(none).length)
          window.__errors.push("i2i-moss-edit-turbo: " + JSON.stringify({ rows, pick, args, none }));
        vm.models.splice(vm.models.indexOf(m), 1);
      }],
      ["i2i-slide-drag", async (vm) => {  // ↔ Before / after: dragging moves the line without re-rendering; stored on release
        vm.tab = "i2i"; vm.form.init_image = "/tmp/sl_before.png"; vm.session.unshift({ _tab: "i2i", kind: "edit", path: "/tmp/sl_after.png", width: 543, height: 724, settings: {} });
        vm.i2iSlide = true; vm.i2iCompare = false; vm.i2iSplit = 0.5; await vm.$nextTick();
        await new Promise((r) => setTimeout(r, 400));
        const box = document.querySelector(".i2i-slide .cmp-split");
        if (!box) { window.__errors.push("i2i-slide-drag: no slider"); return; }
        const r = box.getBoundingClientRect(), at = (f) => ({ clientX: r.left + r.width * f, clientY: r.top + 10, bubbles: true });
        box.dispatchEvent(new MouseEvent("mousedown", at(0.5)));
        window.dispatchEvent(new MouseEvent("mousemove", at(0.2)));
        const mid = vm.i2iSplit, left = box.querySelector(".cmp-line").style.left;
        window.dispatchEvent(new MouseEvent("mouseup", at(0.2)));
        if (mid !== 0.5 || Math.abs(parseFloat(left) - 20) > 1 || Math.abs(vm.i2iSplit - 0.2) > 0.01)
          window.__errors.push("i2i-slide-drag: " + JSON.stringify({ mid, left, end: vm.i2iSplit }));
      }],
      ["tutorials", async (vm) => {  // ▶ Tutorials on the rack opens the window; the tab's chip puts its videos first
        vm.tab = "i2i"; await vm.$nextTick();
        const btn = document.querySelector("button.rack-tut");
        if (!btn) { window.__errors.push("tutorials: no ▶ Tutorials button"); return; }
        btn.click(); await vm.$nextTick();
        if (!document.querySelector(".tut-win")) { window.__errors.push("tutorials: window didn't open"); return; }
        const first = document.querySelector(".tut-item b")?.textContent;
        if (first !== "Image to image") window.__errors.push("tutorials: first is " + first);
        vm.tutOpen = false; vm.tab = "tools"; await vm.$nextTick();
        document.querySelector("button.tut-chip")?.click(); await vm.$nextTick();
        if (vm.tutOpen !== "tools" || document.querySelector(".tut-item b")?.textContent !== "The Tools window")
          window.__errors.push("tutorials: the Tools chip");
        await new Promise((r) => setTimeout(r, 300));
      }],
      ["create-lora-drag", async (vm) => {  // ☰ drag a LoRA row to a new place: the grips show, the drop reorders
        vm.tab = "create"; vm.form.loras = [{ name: "aa-x", weight: 1 }, { name: "bb-x", weight: 1 }, { name: "cc-x", weight: 1 }];
        await vm.$nextTick();
        const grips = document.querySelectorAll(".lora-active .lora-grip").length;
        vm.loraDragStart({ dataTransfer: { setData() {} } }, vm.form.loras, 0);
        vm.loraDragOver({ preventDefault() {} }, vm.form.loras, 2);
        vm.loraDrop(vm.form.loras, 2);
        const order = vm.form.loras.map((l) => l.name).join(",");
        if (grips !== 3 || order !== "bb-x,cc-x,aa-x") window.__errors.push("create-lora-drag: " + grips + " " + order);
        vm.form.loras = [];
      }],
      ["create-turbo-ranked", async (vm) => {  // ⚡ Dirty-MossV3: its turbo LoRAs in the tested order, the best one on
        vm.queue = []; vm.error = ""; vm.tab = "create";
        const id = "local:/x/Dirty-MossV3-CONVROT8.safetensors";
        localStorage.removeItem("protoart.turboOff." + id);
        const t1 = "moss_sft_4step_chk39000_rank_64_lora_comfyui", t2 = "moss_image_sft_4step_v2.0_rank1_bf16", t3 = "moss_base_8steps_dmd2_lora";
        vm.models = [...vm.models.filter((m) => m.id !== id), { id, label: "Dirty-MossV3-CONVROT8 (your MOSS-Image file)", family: "moss", engine: "mlx",
                     cached: true, own_moss: "base", defaults: { width: 1024, height: 1024, steps: 30, cfg: 5 } }];
        vm.loras = [...(vm.loras || []).filter((l) => ![t1, t2, t3].includes(l.name)), { name: t3, family: "moss", few_steps: 8 },
                    { name: t2, family: "moss", few_steps: 4 }, { name: t1, family: "moss", few_steps: 4 }];
        vm.form.loras = []; vm.form.model = id; await vm.onModelChange(); await vm.$nextTick();
        const names = vm.form.loras.map((l) => l.name).slice(0, 3);
        if (names.join() !== [t1, t3, t2].join()) window.__errors.push("create-turbo-ranked: order " + names.join(","));
        if (vm.form.loras[0].on === false || vm.form.steps !== 4 || vm.form.loras.slice(1, 3).some((l) => l.on !== false)) window.__errors.push("create-turbo-ranked: the best one isn't the one on (" + vm.form.steps + ")");
        vm.form.loras = []; vm.models = vm.models.filter((m) => m.id !== id); vm.form.model = "sdxl";
      }],
      ["create-turbo-defaults", async (vm) => {  // ⚡ MOSS-Image · Base: its 8-step turbo by default; SDXL: DMD2 offered, off
        vm.queue = []; vm.error = ""; vm.tab = "create"; vm.ptool = ""; localStorage.removeItem("protoart.turboOff.moss_base_mlx");
        const base = "moss_base_8steps_dmd2_lora", dmd = "dmd2_sdxl_4step_lora_fp16";
        vm.loras = [...(vm.loras || []).filter((l) => ![base, dmd].includes(l.name)), { name: base, family: "moss", few_steps: 8 }, { name: dmd, family: "sdxl", few_steps: 4 }];
        vm.form.loras = []; vm.form.model = "moss_base_mlx"; await vm.onModelChange(); await vm.$nextTick();
        if (!vm.form.loras.some((l) => l.name === base) || vm.form.steps !== 8 || vm.form.cfg !== 1) window.__errors.push("create-turbo-defaults: Base's turbo not on (" + vm.form.steps + ")");
        vm.loraRemove(vm.form.loras.findIndex((l) => l.name === base));
        if (vm.form.steps !== 25 || localStorage.getItem("protoart.turboOff.moss_base_mlx") !== "true") window.__errors.push("create-turbo-defaults: ✕ on Base's turbo");
        localStorage.removeItem("protoart.turboOff.moss_base_mlx");
        vm.form.loras = []; vm.form.model = "sdxl"; await vm.onModelChange(); await vm.$nextTick();
        if (vm.form.loras.some((l) => l.name === dmd)) window.__errors.push("create-turbo-defaults: DMD2 came on by itself");
        const box = document.querySelector(".dmd2-row input");
        if (!box) { window.__errors.push("create-turbo-defaults: no DMD2 choice for SDXL"); return; }
        await vm.sdxlDmd2(true); await vm.$nextTick();
        if (!vm.sdxlDmd2On() || vm.form.steps !== 4 || vm.form.cfg !== 1 || vm.form.fast) window.__errors.push("create-turbo-defaults: DMD2 settings");
        vm.toggleFast(true, false);
        if (vm.sdxlDmd2On()) window.__errors.push("create-turbo-defaults: Fast mode and DMD2 both on");
        await vm.sdxlDmd2(true); await vm.$nextTick(); document.querySelector(".dmd2-row").scrollIntoView({ block: "center" });
      }],
      ["create-moss-mini", async (vm) => {  // ⚡ MOSS-Image · best quality: its 4-step mini turbo on by default, ✕ turns it off (remembered)
        vm.queue = []; vm.error = ""; vm.tab = "create"; vm.ptool = ""; localStorage.removeItem("protoart.mossMiniOff");
        const mini = "moss_image_sft_4step_v2.0_rank1_bf16";
        vm.loras = [...(vm.loras || []).filter((l) => l.name !== mini), { name: mini, family: "moss", few_steps: 4 }];
        vm.form.loras = []; vm.form.model = "moss_mlx"; await vm.onModelChange(); await vm.$nextTick();
        if (!vm.form.loras.some((l) => l.name === mini) || vm.form.steps !== 4 || vm.form.cfg !== 1) window.__errors.push("create-moss-mini: not on by default (" + vm.form.steps + " steps)");
        vm.loraRemove(vm.form.loras.findIndex((l) => l.name === mini));
        if (vm.form.steps !== 50 || localStorage.getItem("protoart.mossMiniOff") !== "true") window.__errors.push("create-moss-mini: ✕ didn't turn it off");
        vm.form.model = "kromoss_mlx"; await vm.onModelChange(); vm.form.model = "moss_mlx"; await vm.onModelChange();
        if (vm.form.loras.some((l) => l.name === mini)) window.__errors.push("create-moss-mini: came back after being turned off");
        vm.loraToAdd = mini; vm.addLora();
        if (localStorage.getItem("protoart.mossMiniOff") !== "false" || vm.form.steps !== 4) window.__errors.push("create-moss-mini: adding it back didn't turn it on");
        await vm.$nextTick(); const c = document.querySelector(".lora-x"); if (c) c.scrollIntoView({ block: "center" });
      }],
      ["create-kromoss", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "create"; vm.ptool = "";  // 🧪 Kromoss: Full / Mix / Turbo
                                    vm.form.model = "kromoss_mlx"; vm.form.loras = [];
                                    vm.loras = [...(vm.loras || []).filter((l) => l.name !== "opd-priming-8-steps-dmd-lora_cfg-static_46000"), { name: "opd-priming-8-steps-dmd-lora_cfg-static_46000", family: "moss" }];
                                    await vm.kromossSet("turbo");
                                    if (vm.form.steps !== 8 || vm.form.cfg !== 1 || vm.kromossMode() !== "turbo") window.__errors.push("create-kromoss: Turbo didn't set 8 steps / guidance 1");
                                    await vm.kromossSet("mix");
                                    if (vm.form.sampler !== "er_sde" || vm.form.loras.find((l) => l.name.startsWith("opd")).weight !== 0.35 || vm.kromossMode() !== "mix") window.__errors.push("create-kromoss: Mix not set");
                                    await vm.kromossSet("full");
                                    if (vm.form.loras.length || vm.form.steps !== 50 || vm.kromossMode() !== "full") window.__errors.push("create-kromoss: Full not set");
                                    await vm.$nextTick(); const c = document.querySelector(".kromoss-modes"); if (!c) window.__errors.push("create-kromoss: no buttons"); else c.scrollIntoView({ block: "center" }); }],
      ["models-drawthings", async (vm) => { vm.error = ""; vm.tab = "models";  // 🎨 From Draw Things
                                    const old = window.call; window.call = async (cmd, a) => cmd === "drawthings_scan" ? { folders: ["/x"], denied: [], items: [
                                      { file: "/x/flux_2_klein_4b_q8p.ckpt", name: "FLUX.2 [klein] 4B", kind: "model", family: "flux2", family_name: "FLUX.2 Klein", size_gb: 4.1, action: "download", app_model: "flux2_klein_mlx_q4", note: "The same model is in this app." },
                                      { file: "/x/my_merge.ckpt", name: "My Merge", kind: "model", family: "sdxl", family_name: "SDXL", size_gb: 3.2, action: "original", note: "Add the original." },
                                      { file: "/x/cool_lora_f16.ckpt", name: "Cool style", kind: "lora", family: "flux2", family_name: "FLUX.2 Klein", size_gb: 0.1, action: "export", note: "Export it." }] } : old(cmd, a);
                                    await vm.dtScan(); window.call = old;
                                    await vm.$nextTick(); if (document.querySelectorAll(".dt-item").length !== 3) window.__errors.push("models-drawthings: items not listed"); }],
      ["video-steppe", async (vm) => { vm.queue = []; vm.error = ""; vm.tab = "video";  // 🌾 Enlarge with Steppe
                                    vm.vid.enlarge = true; vm.vid.quality = "best"; vm.vid.enlargeHow = "steppe";
                                    await vm.$nextTick(); const c = document.querySelector(".vid-enlarge-how"); if (!c) window.__errors.push("video-steppe: no choice"); else c.scrollIntoView({ block: "center" });
                                    if (vm.vidCanContinue({ settings: { latents: "/x", enlarge_how: "steppe" } })) window.__errors.push("video-steppe: a Steppe clip offered ➕ Continue"); }],
      ["create-moss-speed", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "create"; vm.ptool = "";  // ⏱ MOSS-Image Base Best / Faster
                                      vm.form.model = "moss_base_mlx"; vm.mossBaseSet("fast");
                                      if (vm.form.steps !== 16 || vm.mossBaseSpeed() !== "fast") window.__errors.push("create-moss-speed: Faster didn't set 16 steps");
                                      setTimeout(() => { const t = document.querySelector(".moss-speed"); if (t) t.scrollIntoView({ block: "center" }); else window.__errors.push("create-moss-speed: no box (is moss_base_mlx among the fake models?)"); }, 80); }],
      ["i2i-faceswap-own-model", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png";  // the header names the swap model
                                           vm.setI2iMode("faceswap");
                                           setTimeout(() => { const t = document.querySelector(".slot-own"); if (!t || !/HyperSwap/.test(t.textContent)) window.__errors.push("i2i-faceswap-own-model: the header doesn't name the swap model"); }, 60); }],
      ["i2i-headswap-pick", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "i2i"; vm.form.init_image = "/tmp/p1.png";  // 🧑 pick the person with a box
                                      vm.pickHeadSwap();
                                      setTimeout(() => { const t = document.querySelector(".pick-person"); if (!t) window.__errors.push("i2i-headswap-pick: no 'pick the person' hint"); else t.scrollIntoView({ block: "center" }); }, 80); }],
      ["chain-wrap", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // 🌀 Wrap onto shape step
                               vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = false; vm.flow.zoom = 1;
                               vm.flowAdd("wrap"); const n = vm.flow.nodes[vm.flow.nodes.length - 1]; vm.flow.sel = n.id;
                               if (vm.flowPorts(n).length !== 2) window.__errors.push("chain-wrap: no design input"); }],
      ["chain-krea-edit", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = ""; vm.tab = "flow"; vm.flow.tpl = false; vm.flowUi.cmp = null;  // ✏️ a Krea 2 edit step
                                    vm.flow.nodes = []; vm.flow.links = []; vm.flow.full = false; vm.flow.zoom = 1;
                                    vm.flowAdd("edit"); const n = vm.flow.nodes[vm.flow.nodes.length - 1]; n.model = "krea2_turbo_mlx_mixed"; n.pics = 1; vm.flow.sel = n.id; }],
      ["models-extras", (vm) => { vm.queue = []; vm.dropAdd.files = null; vm.error = "";  // 🔔 downloads available for installed models
                                  const pick = (fam) => vm.models.find((m) => m.family === fam);
                                  for (const [fam, fx] of [["krea2", { kind: "texture", name: "Krea 2", mb: 254, licence: "Apache-2.0", setting: "texture_vae", have: false }],
                                                           ["zimage", { kind: "ultraflux", name: "UltraFlux", mb: 335, licence: "Apache-2.0", setting: "ultraflux_vae", have: false }]]) {
                                    const m = pick(fam);
                                    if (m) { m.cached = true; m.vae_fix = fx; }
                                  }
                                  vm.tab = "models";
                                  if (vm.modelExtras.length < 1) window.__errors.push("models-extras: no downloads listed"); }],
      ["queue-generate", (vm) => { vm.dropAdd.files = null; vm.tab = "create";  // (a queued picture: its time left is worked out)
                                   vm.queue = [{ id: 91, cmd: "generate", state: "running", label: "cute corgi", model: vm.form.model, width: 1024, height: 1024, steps: 4, images: 1 },
                                               { id: 92, cmd: "generate", state: "queued", label: "h3", model: vm.form.model, width: 4096, height: 4096, steps: 6, images: 1 }]; }],
      ["drop-add", (vm) => { vm.queue = []; vm.tab = "create"; vm.dropAdd.files = [
                               { path: "/d/klein-9b-detail-slider.safetensors", name: "klein-9b-detail-slider.safetensors", kind: "lora", store: "loras", label: "LoRA · FLUX.2", size_gb: 0.08, note: "For FLUX.2 Klein: it's checked against 4B / 9B when you use it.", busy: "", done: "", error: "" },
                               { path: "/d/qwen3-4b-abl-q4_0.gguf", name: "qwen3-4b-abl-q4_0.gguf", kind: "text_encoder", store: "text_encoders", klein: "4b", label: "text reader · FLUX.2 Klein 4B", size_gb: 2.37, note: "A Qwen3-4B text reader (llama.cpp file): it shows in the model list as “FLUX.2 Klein 4B · with this reader”; its fast-engine copy is made the first time you use it.", busy: "", done: "added", error: "" },
                               { path: "/d/flux2-vae.safetensors", name: "flux2-vae.safetensors", kind: "vae", store: null, label: "VAE (picture decoder) · FLUX.2", size_gb: 0.34, note: "FLUX.2's own picture decoder: the app's FLUX.2 Klein models already have it.", busy: "", done: "", error: "" },
                               { path: "/d/workflow.json", name: "workflow.json", kind: "workflow", store: null, label: "workflow", note: "Opens in Chain (ComfyUI workflows from Civitai and others).", busy: "", done: "", error: "" }]; }],
      ["video-continue", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "video"; vm.vid.quality = "fast3";
                                   vm.vid.st = { accepted: true, ready: true, reader_ready: true, download_gb: 0, four: true, sizes: [], lengths: [], steps: 8,
                                                 fast: { ready: true }, fast3: { ready: true, steps: 3 } };
                                   vm.vid.cont = { id: 5, path: "", prompt: "A corgi runs across a meadow and stops at a stream", width: 480, height: 320,
                                                   settings: { clip_seconds: 7.5, parts: 2, made_width: 480, made_height: 320, latents: "/x.npz" } }; }],
      ["create-drop", (vm) => { vm.queue = []; vm.tab = "create"; vm.dropChoice = { path: "/tmp/p1.png", suggest: "edit" }; }],
      ["mine-folders", async (vm) => { const was = { mine: vm.flow.mine, folders: vm.flowUi.folders, fid: vm.flowUi.mineFolder };
                                      vm.flow.tpl = true; vm.flow.tplCat = "mine";
                                      vm.flow.mine = ["A", "B", "C", "D"].map((n) => ({ name: n, steps: 2, saved: 1797000000 }));
                                      vm.flowUi.folders = []; vm.flowUi.mineFolder = "";
                                      const id = vm.flowFolderMake("A", "C");
                                      let view = vm.flowMineView();
                                      if (view.length !== 3 || view[0].kind !== "folder" || view[0].chains.length !== 2) window.__errors.push("mine-folders: make " + JSON.stringify(view.map((v) => v.key)));
                                      vm.flowFolderAdd(id, "D");
                                      vm.flowUi.mineFolder = id; view = vm.flowMineView();
                                      if (view.map((v) => v.c.name).join() !== "C,A,D") window.__errors.push("mine-folders: inside " + view.map((v) => v.c.name).join());
                                      await vm.$nextTick();
                                      vm.flowFolderTakeOut("A"); vm.flowFolderTakeOut("D");  // one left: the folder empties itself
                                      if (vm.flowFolders().length || vm.flowUi.mineFolder) window.__errors.push("mine-folders: one-chain folder kept");
                                      const id2 = vm.flowFolderMake("B", "C"); vm.flowFolderUnstack(id2);
                                      if (vm.flowMineView().length !== 4) window.__errors.push("mine-folders: unstack");
                                      vm.flowUi.mineFolder = id; vm.flowUi.mineFolder = "";
                                      Object.assign(vm.flow, { mine: was.mine }); Object.assign(vm.flowUi, { folders: was.folders, mineFolder: was.fid }); vm.flow.tpl = false; }],
      ["tools-quick", async (vm) => { vm.tab = "tools"; vm.setToolsView("quick"); await vm.$nextTick();
                                   const n = document.querySelectorAll(".quick-tile").length;
                                   if (n < 16) window.__errors.push("tools-quick: " + n + " tiles"); }],
      ["compose-fire", async (vm) => { vm.paint = null; vm.error = ""; vm.cpsOpen("fire", ""); vm.cps.o.text = "S";
                                    await new Promise((r) => setTimeout(r, 2500));
                                    if (!vm.cps.w) window.__errors.push("compose-fire: nothing drawn"); }],
      ["compose-double", async (vm) => {
        const mkPic = async (draw) => { const c = document.createElement("canvas"); c.width = 900; c.height = 600; const x = c.getContext("2d"); draw(x); return createImageBitmap(c); };
        const city = await mkPic((x) => { const g = x.createLinearGradient(0, 0, 0, 600); g.addColorStop(0, "#1b4f72"); g.addColorStop(1, "#0b2233"); x.fillStyle = g; x.fillRect(0, 0, 900, 600);
          for (let i = 0; i < 18; i++) { x.fillStyle = `hsl(200,30%,${20 + (i * 7) % 40}%)`; x.fillRect(i * 50, 200 + (i * 37) % 200, 44, 600); } });
        const boat = await mkPic((x) => { x.fillStyle = "#4a90c2"; x.fillRect(0, 0, 900, 600); x.fillStyle = "#fff"; x.fillRect(300, 250, 320, 90); x.fillStyle = "#c33"; x.fillRect(330, 220, 60, 30); });
        vm.cpsOpen("double", ""); vm.cpsSet("base", city, "", "city.jpg"); vm.cpsSet("top", boat, "", "boat.jpg"); vm.cps.o.fade = "edges";
        await new Promise((r) => setTimeout(r, 400));
        if (!vm.cpsReady()) window.__errors.push("compose-double: not ready with two pictures"); }],
      ["compose-surface", async (vm) => {
        const c = document.createElement("canvas"); c.width = 700; c.height = 800; const x = c.getContext("2d");
        for (let i = 0; i < 8; i++) { x.fillStyle = "#9a9a9a"; x.fillRect(0, i * 100, 700, 70); x.fillStyle = "#5c5c5c"; x.fillRect(0, i * 100 + 70, 700, 30); }
        vm.cpsOpen("surface", ""); vm.cpsSet("base", await createImageBitmap(c), "", "stairs.jpg"); vm.cps.o.useWords = true; vm.cps.o.text = "GO THIS WAY"; vm.cps.o.arrow = true; vm.cpsDraw();
        await new Promise((r) => setTimeout(r, 500));
        const hs = vm.cpsHandles();
        if (hs.length !== 5 || !vm.cps.steps) window.__errors.push("compose-surface: handles " + hs.length + ", steps " + vm.cps.steps); }],
      ["compose-building", async (vm) => {
        const c = document.createElement("canvas"); c.width = 800; c.height = 900; const x = c.getContext("2d");
        x.fillStyle = "#bcd"; x.fillRect(0, 0, 800, 900);
        x.fillStyle = "#9a9a9a"; x.beginPath(); x.moveTo(150, 200); x.lineTo(400, 120); x.lineTo(400, 780); x.lineTo(150, 720); x.fill();
        x.fillStyle = "#6c6c6c"; x.beginPath(); x.moveTo(400, 120); x.lineTo(650, 200); x.lineTo(650, 720); x.lineTo(400, 780); x.fill();
        vm.cpsWrap("folds", ""); await vm.$nextTick(); vm.cpsSet("base", await createImageBitmap(c), "", "building.jpg");
        vm.cps.o.folds = { top: [[0.19, 0.22], [0.5, 0.133], [0.81, 0.22]], bottom: [[0.19, 0.8], [0.5, 0.867], [0.81, 0.8]] };
        vm.cps.o.useWords = true; vm.cps.o.text = "WRAPPED"; vm.cps.o.arrow = false; vm.cpsDraw();
        await new Promise((r) => setTimeout(r, 500));
        if (vm.cps.o.shape !== "folds" || vm.cpsHandles().length !== 7 || vm.cpsFoldLines().length !== 1) window.__errors.push("compose-building: " + vm.cps.o.shape + " " + vm.cpsHandles().length);
        vm.cpsFold(true); if (vm.cps.o.folds.top.length !== 4) window.__errors.push("compose-building: add fold");
        vm.cpsFold(false); }],
      ["compose-corner-arrow", async (vm) => {  // 🏢 an arrow across a corner with uneven hand guides, 🎚 blend if, 🔍 zoomed out
        const c = document.createElement("canvas"); c.width = 800; c.height = 900; const x = c.getContext("2d");
        x.fillStyle = "#bcd"; x.fillRect(0, 0, 800, 900);
        x.fillStyle = "#9a9a9a"; x.beginPath(); x.moveTo(120, 230); x.lineTo(430, 110); x.lineTo(430, 800); x.lineTo(130, 700); x.fill();
        x.fillStyle = "#6c6c6c"; x.beginPath(); x.moveTo(430, 110); x.lineTo(700, 240); x.lineTo(690, 690); x.lineTo(430, 800); x.fill();
        x.fillStyle = "#333"; for (let yy = 140; yy < 800; yy += 28) x.fillRect(120, yy, 580, 4);
        vm.cpsWrap("folds", ""); await vm.$nextTick(); vm.cpsSet("base", await createImageBitmap(c), "", "corner.jpg");
        vm.cps.o.folds = { top: [[0.15, 0.255], [0.537, 0.122], [0.875, 0.267]], bottom: [[0.162, 0.778], [0.537, 0.889], [0.862, 0.767]] };
        vm.cps.o.useWords = true; vm.cps.o.text = "THIS WAY"; vm.cps.o.arrow = true; vm.cps.o.size = 0.85;
        vm.cps.o.bif = { top: [0, 0, 255, 255], under: [40, 70, 255, 255] }; vm.cps.o.bifSplit = { under: true }; vm.cps.zoom = 0.67; vm.cpsDraw();
        await new Promise((r) => setTimeout(r, 600));
        if (!vm.cpsBifOn() || !document.querySelector(".cps-bif") || !document.querySelector(".cps-zoom")) window.__errors.push("compose-corner-arrow: blend if / zoom missing");
        if (!vm.cpsBifSplit("under") || vm.cpsBifSplit("top")) window.__errors.push("compose-corner-arrow: split state");
        vm.cpsBifSplitToggle("top"); const t = vm.cpsBif("top"); if (!(t[0] < t[1] && t[2] < t[3])) window.__errors.push("compose-corner-arrow: split didn't part the halves " + t);
        vm.cpsBifSplitToggle("top"); vm.cpsBifSplitToggle("top"); vm.cpsBifSplitToggle("top"); const j = vm.cpsBif("top"); if (j[0] !== j[1] || j[2] !== j[3]) window.__errors.push("compose-corner-arrow: join " + j);
        document.querySelector(".cps-bif").open = true; document.querySelector(".cps-bif").scrollIntoView();
        await vm.$nextTick(); const bars = [...document.querySelectorAll(".cps-bif-bar")].map((b) => Math.round(b.getBoundingClientRect().width));
        if (bars.length >= 2 && bars[0] !== bars[1]) window.__errors.push("compose-corner-arrow: Blend if bars differ in width " + bars);
        vm.cps.painting = true; vm.cps.o.brush = 0.08; vm.cpsBrushShow(); await vm.$nextTick();
        const ring = document.querySelector(".cps-brush-ring"), cv = document.querySelector(".cps-canvas");
        if (!ring) window.__errors.push("compose-corner-arrow: no brush ring");
        else { const want = 2 * 0.08 * Math.max(vm.cps.w, vm.cps.h) / vm.cps.w * cv.getBoundingClientRect().width, got = ring.getBoundingClientRect().width;
               if (Math.abs(want - got) > 3) window.__errors.push("compose-corner-arrow: ring " + got + " want " + want); }
        // ↶ a stroke, then undo
        const r = cv.getBoundingClientRect(), stage = document.querySelector(".cps-stage");
        stage.dispatchEvent(new PointerEvent("pointerdown", { clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, bubbles: true, pointerId: 1 }));
        window.dispatchEvent(new PointerEvent("pointerup", { bubbles: true, pointerId: 1 }));
        if (vm.cps.undoN !== 1) window.__errors.push("compose-corner-arrow: undo count " + vm.cps.undoN);
        window.dispatchEvent(new KeyboardEvent("keydown", { key: "z", metaKey: true, bubbles: true }));
        if (vm.cps.undoN !== 0) window.__errors.push("compose-corner-arrow: ⌘Z didn't undo");
        await vm.$nextTick(); }],
      ["compose-draw", async (vm) => {
        const c = document.createElement("canvas"); c.width = 700; c.height = 800; const x = c.getContext("2d");
        for (let i = 0; i < 8; i++) { x.fillStyle = "#9a9a9a"; x.fillRect(0, i * 100, 700, 70); x.fillStyle = "#5c5c5c"; x.fillRect(0, i * 100 + 70, 700, 30); }
        vm.cpsWrap("stairs", ""); await vm.$nextTick(); vm.cpsSet("base", await createImageBitmap(c), "", "stairs.jpg");
        vm.cps.o.useWords = false; vm.cpsDraw(); await new Promise((r) => setTimeout(r, 400));
        vm.cpsStepsToLines(); await new Promise((r) => setTimeout(r, 400));
        if (vm.cps.o.shape !== "draw" || vm.cps.o.chain.a.length < 4) window.__errors.push("compose-draw: lines " + vm.cps.o.chain.a.length);
        const n = vm.cps.o.chain.a.length; vm.cpsStep(true); if (vm.cps.o.chain.a.length !== n + 1) window.__errors.push("compose-draw: next step");
        vm.cpsStep(false); vm.cps.o.useWords = true; vm.cps.o.text = "DRAWN"; vm.cpsDraw(); await new Promise((r) => setTimeout(r, 400)); }],
      ["compose-round", async (vm) => {
        const c = document.createElement("canvas"); c.width = 600; c.height = 900; const x = c.getContext("2d");
        x.fillStyle = "#cfd6dd"; x.fillRect(0, 0, 600, 900);
        const g = x.createLinearGradient(150, 0, 450, 0); g.addColorStop(0, "#555"); g.addColorStop(0.45, "#aaa"); g.addColorStop(1, "#444");
        x.fillStyle = g; x.fillRect(150, 60, 300, 760);
        vm.cpsWrap("round", ""); await vm.$nextTick(); vm.cpsSet("base", await createImageBitmap(c), "", "tower.jpg");
        vm.cps.o.round = { top: [[0.25, 0.08], [0.5, 0.05], [0.75, 0.08]], bottom: [[0.25, 0.9], [0.5, 0.92], [0.75, 0.9]] };
        vm.cps.o.useWords = true; vm.cps.o.text = "ROUND"; vm.cps.o.arrow = false; vm.cps.o.blend = "multiply"; vm.cpsDraw();
        await new Promise((r) => setTimeout(r, 500));
        if (vm.cps.o.shape !== "round" || vm.cpsHandles().length !== 7 || !vm.CPS_SURF_BLENDS.length) window.__errors.push("compose-round: " + vm.cpsHandles().length);
        vm.cps.painting = true; }],
      ["mine-merge-ask", async (vm) => { vm.cps && vm.cpsClose(); const was = window.__mineWas = { mine: vm.flow.mine, folders: vm.flowUi.folders, fid: vm.flowUi.mineFolder }; void was;
                                      try { localStorage.removeItem("protoart.mineAskMerge"); } catch {}
                                      vm.tab = "flow"; vm.error = ""; vm.flow.tpl = true; vm.flow.tplCat = "mine";
                                      vm.flow.mine = ["outpainting workflow", "klein9b high res", "Minimax + Flux", "IN paint workflow"].map((n) => ({ name: n, steps: 3, saved: 1797000000 }));
                                      vm.flowUi.folders = []; vm.flowUi.mineFolder = "";
                                      vm.flowMergeAsk({ from: "IN paint workflow", to: "outpainting workflow" });  // a drop in a card's middle
                                      if (!vm.flowUi.mergeAsk || vm.flowFolders().length) window.__errors.push("mine-merge-ask: made a folder without asking");
                                      vm.flowMergeJustMove();  // ↔ no, just move it
                                      if (vm.flowFolders().length || vm.flow.mine[0].name !== "IN paint workflow") window.__errors.push("mine-merge-ask: just move " + vm.flow.mine.map((c) => c.name).join());
                                      vm.flowMergeAsk({ from: "Minimax + Flux", to: "klein9b high res" });
                                      vm.flowUi.mergeAsk.name = "Klein"; vm.flowMergeDo();
                                      const f = vm.flowFolders()[0];
                                      if (!f || f.name !== "Klein" || f.items.length !== 2) window.__errors.push("mine-merge-ask: make " + JSON.stringify(vm.flowFolders()));
                                      vm.flowMergeAsk({ from: "IN paint workflow", fid: f.id, folder: f.name });
                                      await vm.$nextTick();  // (the question as it looks: screenshot)
                                      vm.flowUi.mergeAsk = null;
                                      if (vm.flowFolders()[0].items.length !== 2) window.__errors.push("mine-merge-ask: cancel still moved");
                                      const v = vm.flowMineView();
                                      if (v.length !== 3 || !v.some((x) => x.kind === "folder")) window.__errors.push("mine-merge-ask: view " + JSON.stringify(v.map((x) => x.key)) + " mine " + vm.flow.mine.map((c) => c.name).join("|") + " folders " + JSON.stringify(vm.flowFolders()));
                                      vm.flowMergeAsk({ from: "outpainting workflow", to: "IN paint workflow" });
                                      await vm.$nextTick(); }],
      ["seed-lock", async (vm) => { if (window.__mineWas) { const w = window.__mineWas; window.__mineWas = null;  // (after the 📁 question's screenshot)
                                     vm.flowUi.mergeAsk = null; vm.flow.tpl = false; vm.flow.mine = w.mine; Object.assign(vm.flowUi, { folders: w.folders, mineFolder: w.fid }); } const was = { seed: vm.form.seed, lock: vm.form.seed_lock, locked: vm.form.seed_locked };
                                   vm.form.seed_lock = false; vm.form.seed = -1; vm.toggleSeedLock();
                                   const s = vm.form.seed;
                                   if (!vm.form.seed_lock || s < 0) window.__errors.push("seed-lock: lock didn't pick a seed");
                                   vm.form.seed = -1; await vm.$nextTick(); await vm.$nextTick();
                                   if (vm.form.seed !== s) window.__errors.push("seed-lock: a locked seed changed (" + vm.form.seed + ")");
                                   vm.toggleSeedLock(); vm.form.seed = 5; await vm.$nextTick();
                                   if (vm.form.seed !== 5) window.__errors.push("seed-lock: unlocked seed didn't change");
                                   Object.assign(vm.form, { seed: was.seed, seed_lock: was.lock, seed_locked: was.locked }); }],
      ["batch-sets", (vm) => { const was = { ...vm.batch };
                                Object.assign(vm.batch, { text: "a rooftop bar at night\na woman in green\na woman in black\n===\na beach at noon\na man in red\na man in blue\n# skipped", ticks: false, pdf: null });
                                const s = vm.batchSets;
                                if (!s || s.length !== 2 || s[1].scene !== "a beach at noon" || s[0].areas.length !== 2 || s[1].areas.length !== 2 || vm.batchCount !== 2) window.__errors.push("batch-sets: " + JSON.stringify(s));
                                vm.batch.text = "one\ntwo"; if (vm.batchSets !== null || vm.batchCount !== 2) window.__errors.push("batch-sets: plain");
                                Object.assign(vm.batch, was); }],
      ["batch-ticks", (vm) => { const was = { ...vm.batch };
                                 Object.assign(vm.batch, { text: "a red fox in snow\na lighthouse at dusk\na cat on a roof", ticks: true, pdf: null });
                                 vm.batchToggle(1, false);
                                 if (vm.batchLines.length !== 2 || vm.batchRows.length !== 3 || vm.batchRows[1].on) window.__errors.push("batch-ticks: untick");
                                 vm.batchAll(true);
                                 if (vm.batchLines.length !== 3) window.__errors.push("batch-ticks: all");
                                 vm.batchAll(false);
                                 if (vm.batchLines.length !== 0) window.__errors.push("batch-ticks: none");
                                 Object.assign(vm.batch, was); }],
      ["fast-substep", (vm) => { const was = { samplers: vm.samplers, sampler: vm.form.sampler };
                                 vm.samplers = [{ id: "flow_euler", label: "Flow Euler (default)", default: true }, { id: "euler_substep", label: "Euler Substep (under 10 steps)" }];
                                 vm.setQualityTier("fast", "create");
                                 if (vm.form.sampler !== "euler_substep") window.__errors.push("fast-substep: Fast didn't pick Substep (" + vm.form.sampler + ")");
                                 vm.setQualityTier("best", "create");
                                 if (vm.form.sampler !== "flow_euler") window.__errors.push("fast-substep: Best kept Substep");
                                 if (vm.samplerName("dpmpp_2m_substep") !== "DPM++ 2M Substep" || vm.samplerName("euler_substep") !== "Euler Substep") window.__errors.push("fast-substep: names");
                                 vm.samplers = was.samplers; vm.form.sampler = was.sampler; }],
      ["i2i-sampler", (vm) => { const id = vm.editModelId(); const m = vm.models.find((x) => x.id === id) || { family: "flux2", engine: "mlx" };
                                vm.flowSamplerCache[`${m.family || ""}|${m.engine || ""}`] = [{ id: "flow_euler", label: "Flow Euler (default)", default: true }, { id: "euler_a", label: "Euler A" }];
                                if (vm.i2iSamplers().length !== 2) window.__errors.push("i2i-sampler: menu for " + id + " has " + vm.i2iSamplers().length);
                                vm.form.edit_sampler = "euler_a";
                                const a = vm.h3EditArgs();
                                if (a.sampler !== "euler_a") window.__errors.push("i2i-sampler: not sent (" + a.sampler + ")");
                                vm.form.edit_sampler = ""; }],
      ["chain-sampler", (vm) => { vm.tab = "flow"; vm.flow.tpl = false;
                                  const m = vm.flowModels("make")[0];
                                  if (!m) { window.__errors.push("chain-sampler: no Make model"); return; }
                                  vm.flowSamplerCache[`${m.family || ""}|${m.engine || ""}`] = [{ id: "flow_euler", label: "Flow Euler (default)", default: true }, { id: "euler_a", label: "Euler A" }, { id: "unipc", label: "UniPC" }];
                                  vm.flow.nodes = [{ ...vm.flow.nodes[0] || {}, id: 1, type: "make", model: m.id, prompt: "a cat", result: "", status: "", x: 40, y: 40, sampler: "" }];
                                  vm.flow.links = [];
                                  setTimeout(() => { const sel = document.querySelector(".fn-sampler select");
                                    if (!sel || sel.options.length !== 3) window.__errors.push("chain-sampler: " + (sel ? sel.options.length : "no menu"));
                                    else { sel.value = "unipc"; sel.dispatchEvent(new Event("change")); if (vm.flow.nodes[0].sampler !== "unipc") window.__errors.push("chain-sampler: not kept"); } }, 150); }],
      ["queue-sampler", (vm) => { const j = { id: 9901, cmd: "generate", state: "queued", label: "x", model: "", steps: 7, cfg: 1, sampler: "Euler A", width: 1024, height: 1024 };
                                  if (vm.jobSampler(j) !== "Euler A · 7 steps · CFG 1") window.__errors.push("queue-sampler: " + vm.jobSampler(j));
                                  if (vm.jobSampler({ cmd: "generate", steps: 20 }) !== "default sampler · 20 steps") window.__errors.push("queue-sampler: default");
                                  if (vm.jobSampler({ cmd: "make_video", steps: 8 }) !== "") window.__errors.push("queue-sampler: video"); }],
      ["lib-cache", (vm) => { const rows = [{ id: 901, path: "/p/901.png", thumb: "/t/901.jpg", prompt: "a fox", starred: false, loras: [], settings: { x: 1 } }];
                              vm.opts.hide_nsfw = false; vm.opts.sfw_mode = false; vm.opts.hide_people = false;
                              Object.assign(vm.lib, { text: "", seed: "", model: "", kind: "", starred: false, loras: [], color: "" });
                              vm.libToCache(rows);
                              const saved = JSON.parse(localStorage.getItem("protoart.libFirstPage"));
                              if (!saved || saved[0].settings) window.__errors.push("lib-cache: not saved, or saved with settings");
                              const was = vm.lib.results; vm.lib.results = []; vm.libFromCache();
                              if (vm.lib.results.length !== 1 || !vm.libFromSaved) window.__errors.push("lib-cache: not shown from the saved page");
                              vm.opts.hide_nsfw = true; vm.lib.results = []; vm.libFromCache();
                              if (vm.lib.results.length) window.__errors.push("lib-cache: shown with Hide NSFW on");
                              vm.opts.hide_nsfw = false; vm.lib.results = was; vm.libFromSaved = false; localStorage.removeItem("protoart.libFirstPage"); }],
      ["chain-thumbs", (vm) => { vm.tab = "flow"; vm.flow.tpl = false; vm.flowThumbs["/big/result.png"] = "/thumbs/7.jpg";
                                 vm.flow.nodes = [{ ...vm.flow.nodes[0] || {}, id: 1, type: "make", prompt: "a cat", result: "/big/result.png", status: "", x: 40, y: 40 }];
                                 vm.flow.links = [];
                                 setTimeout(() => { const img = document.querySelector(".fn-thumb.result");
                                   if (!img || !/thumbs\/7\.jpg/.test(img.getAttribute("src"))) window.__errors.push("chain-thumbs: " + (img && img.getAttribute("src"))); }, 150); }],
      ["reader-visionpsy2", (vm) => { vm.tab = "settings";
                                      vm.reader = { choice: "visionpsy2", qwen: { label: "Qwen3.5 4B", gb: 3.1, ready: true },
                                                    inkling: { label: "Inkling 2 Mini", min_ram: 16, enough_ram: false, gb: 10.4, ready: false },
                                                    visionpsy2: { label: "VisionPsy2 850M", gb: 1.8, ready: false }, visionpsy2_490: { label: "VisionPsy2 490M", gb: 1.0, ready: true } };
                                      setTimeout(() => { const d = [...document.querySelectorAll("details.zeng-set")].find((x) => /Pictures are read by/.test(x.textContent));
                                        if (!d) { window.__errors.push("reader-visionpsy2: no reader box"); return; }
                                        d.open = true;
                                        setTimeout(() => { const on = d.querySelector("button.on");
                                          if (!on || !/VisionPsy2 850M/.test(on.textContent)) window.__errors.push("reader-visionpsy2: 850M not shown as picked");
                                          if (!/VisionPsy2 490M/.test(d.textContent)) window.__errors.push("reader-visionpsy2: 490M missing"); }, 100); }, 150); }],
      ["chain-variations", (vm) => { vm.tab = "flow"; vm.flow.tpl = false; vm.flow.vars = 3; vm.flow.varHow = "next"; vm.form.seed = 100;
                                     vm.flow.nodes = [{ ...vm.flow.nodes[0] || {}, id: 1, type: "make", prompt: "a cat", model: (vm.models[0] || {}).id || "m", x: 40, y: 40 }];
                                     vm.flow.links = [];
                                     const seen = [];
                                     vm.flowProblem = () => ""; vm.flowDownloadsFirst = async () => true; vm.flowSave = () => {};
                                     vm.flowStep = async () => { seen.push(vm.form.seed); return { path: "/tmp/p" + seen.length + ".png", id: seen.length }; };
                                     vm.flowRun().then(() => {
                                       if (seen.join(",") !== "100,101,102") window.__errors.push("chain-variations: seeds " + seen.join(","));
                                       if (vm.form.seed !== 100) window.__errors.push("chain-variations: seed not put back");
                                       if (!document.querySelector(".flow-vars select")) window.__errors.push("chain-variations: no seed-mode menu");
                                     }); }],
      ["video-refmods", (vm) => { vm.queue = []; vm.error = ""; vm.tab = "video"; vm.vid.quality = "best"; vm.vid.cont = null;
                                  vm.vid.st = { accepted: true, ready: true, reader_ready: true, download_gb: 0, four: true, sizes: [], lengths: [], steps: 8,
                                                fast: { ready: true }, fast3: { ready: true, steps: 3 } };
                                  vm.vid.modList = [{ path: "/r/minimaxh3_cat_v1_refmod.safetensors", name: "cat", ok: true, concept: "identity", config: null },
                                                    { path: "/r/dog.safetensors", name: "dog", ok: true, concept: "generic", config: '{"retention": 0.7}' }];
                                  vm.vid.mods = []; vm.vidModUse(vm.vid.modList[0]); vm.vidModUse(vm.vid.modList[1]); vm.vid.prompt = "A walk";
                                  vm.vidModTag(1);
                                  setTimeout(() => { const rows = document.querySelectorAll(".vid-mod");
                                    if (rows.length !== 2 || !/Subject 2/.test(rows[1].textContent)) window.__errors.push("video-refmods: rows " + rows.length);
                                    if (vm.vid.mods[1].strength !== 0.7) window.__errors.push("video-refmods: retention not used");
                                    if (!vm.vid.prompt.includes("<Subject 2>")) window.__errors.push("video-refmods: tag not added"); }, 150); }],
      ["disk-low", (vm) => { vm.queue = []; vm.tab = "create"; vm.diskLow = { free: 3.9 }; vm.diskLowShown = true;
                             setTimeout(() => { const el = document.querySelector(".disk-low");
                               if (!el || !/3\.9 GB free/.test(el.textContent) || !el.querySelector("button.link")) window.__errors.push("disk-low: note or its button missing");
                               vm.diskLowShown = false; }, 150); }],
      ["settings-search", (vm) => { vm.tab = "settings"; setTimeout(() => { vm.settingsQuery = "offline"; vm.settingsSearch(); }, 100); }],
      ["train-live", (vm) => { vm.tab = "train"; vm.train.mode = "lora"; vm.train.kind = "character";
                               vm.queue = [{ id: 77, cmd: "train_lora", state: "running", label: "cat", model: vm.train.model }];
                               vm.train.cps = [{ path: "/l/cat-step100.safetensors", step: 100 }, { path: "/l/cat-step200.safetensors", step: 200 }];
                               vm.train.recipes = [{ id: "mine:Faces", label: "Faces", steps: 900, lr: 0.0001, rank: 16, tip: "x" }]; }],
      ["train-see", (vm) => { vm.queue = []; vm.train.result = { name: "cat", path: "/l/cat.safetensors", steps: 300, seconds: 600, format: "kohya", checkpoints: ["/l/cat-step100.safetensors"] };
                              vm.train.see.items = [{ path: "/l/cat-step100.safetensors", step: 100, image: "/x/a.png", score: 41 },
                                                    { path: "/l/cat-step200.safetensors", step: 200, image: "/x/b.png", score: 72 },
                                                    { path: "/l/cat.safetensors", step: 300, final: true, image: "/x/c.png", score: 78 }]; vm.train.see.idx = 1; }]]) {
      if (only && !only.test(name)) continue;
      await page.evaluate((src) => { const vm = [...document.querySelectorAll("*")].find((e) => e.__vue_app__)._vnode.component.proxy; if (vm.flow) { vm.flow.running = false; vm.flow.pending = []; } if (vm.flowUi) Object.assign(vm.flowUi, { depthLib: false, box: null, mineCtx: null, mineRename: null, ctx: null, editDel: null, editDelAsk: "" }); document.documentElement.dataset.theme = document.documentElement.dataset.theme === "light" ? "dark" : document.documentElement.dataset.theme; return (0, eval)("(" + src + ")")(vm); }, setup.toString());
      await page.waitForTimeout(400);
      await page.screenshot({ path: path.join(OUT, `${width}-${name}.png`), fullPage: true });
      if (process.env.UI_EL) {  // one part of the screen on its own, to look at (UI_EL=".zi-tips")
        const el = await page.$(process.env.UI_EL);
        if (el) await el.screenshot({ path: path.join(OUT, `${width}-${name}-el.png`) }).catch(() => {});
      }
      if (name === "chain-wide" && process.env.UI_NODE_SHOTS) {  // each widened step on its own, to look at
        const dir = path.join(OUT, "wide-steps"); fs.mkdirSync(dir, { recursive: true });
        const nodes = await page.$$(".flow-node");
        for (let k = 0; k < nodes.length; k++) await nodes[k].screenshot({ path: path.join(dir, `${width}-${String(k).padStart(2, "0")}.png`) }).catch(() => {});
      }
      await tipsAudit(page, name);
      const bad = await page.evaluate(CHECK);
      if (bad.length) {
        problems += bad.length;
        console.log(`${width}-${name}: ${bad.length} problem${bad.length > 1 ? "s" : ""}`);
        for (const b of bad.slice(0, 12)) console.log(`   · ${b.kind}${b.by ? " (" + b.by + ")" : ""}: ${b.what}`);
      } else console.log(`${width}-${name}: ok`);
    }
    const errs = await page.evaluate(() => window.__errors);
    if (errs.length) console.log("  page errors:", errs.slice(0, 5));
    await page.close();
  }
  await browser.close();
  if (process.env.UI_TIPS) {
    fs.writeFileSync(path.join(OUT, "tips-made.txt"), [...TIPS_SAMPLES].join("\n"));
    fs.writeFileSync(path.join(OUT, "tips-missing.json"), JSON.stringify([...TIPS_MISSING].map(([t, w]) => ({ control: t, first_seen: w })), null, 1));
    console.log(`💬 ${TIPS_MISSING.size} controls show no tip (out/tips-missing.json)`);
  }
  fs.rmSync(tmp, { recursive: true, force: true });
  console.log(problems ? `\n${problems} layout problem(s); screenshots in ${OUT}` : `\nNo layout problems; screenshots in ${OUT}`);
  process.exit(problems ? 1 : 0);
})();
