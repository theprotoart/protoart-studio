// 🔗 Chain: a node canvas (like a patchbay, or ComfyUI's workflows) where a picture flows from one step to the next
// along cables: Make (text to image) → Redraw (image to image) → Edit with words → Tools (enhance, faces, upscale,
// cut-out, film). A step's Out can feed several steps (branches); each In takes one cable.
// Each step only offers the models that can do it: some models only make new pictures (MOSS-Image), some change a
// picture with words (FLUX.2 Klein, FLUX 3 Klein, MiniMax-H3), some can start from a picture (SD 1.5 / SDXL, Z-Image,
// ERNIE, FLUX…). The pure parts (FlowLogic) have no Vue in them so the tests can run them in Node.
(function () {
  const TYPES = [
    { id: "pic", icon: "🖼", label: "Picture", in: false, tip: "Start from a picture of yours (or the Tools picture)" },
    { id: "make", icon: "✨", label: "Make", in: false, tip: "Make a new picture from words (text to image)" },
    { id: "redraw", icon: "🔄", label: "Redraw", in: true, tip: "Redraw the picture coming in with another model (image to image): adds detail, changes the style" },
    { id: "hires", icon: "🔍", label: "Hi-res fix", in: true, tip: "Bigger with real new detail: the picture is enlarged (×1.5 or ×2) and a model redraws it lightly at the new size (the classic hires fix)" },
    { id: "edit", icon: "✏️", label: "Edit with words", in: true, tip: "Change the picture coming in by telling a model what to change (FLUX.2 Klein, FLUX 3 Klein, MiniMax-H3)" },
    { id: "tool", icon: "🧰", label: "Tool", in: true, tip: "Enhance & upscale, restore faces, tiled upscale, cut out, film look" },
  ];
  const TOOLS = [
    { id: "enhance", icon: "✨", label: "Enhance & upscale", hint: "Sharper and bigger (Tools → Enhance's settings)" },
    { id: "faces", icon: "🙂", label: "Restore faces", hint: "Cleans up faces (Tools → Restore faces' settings)" },
    { id: "tiled", icon: "🧩", label: "Tiled upscale", hint: "Bigger with new detail, tile by tile (Tools → Tiled upscale's settings)" },
    { id: "cutout", icon: "✂", label: "Cut out", hint: "Takes the background away (Tools → Cut out's settings)" },
    { id: "film", icon: "🎞", label: "Film look", hint: "Colour, grain and glow of a film (Tools → Film look's settings)" },
  ];
  // the ones people look for by name, one click each on the bar (a Tool step with its tool chosen)
  const QUICK = [
    { tool: "faces", icon: "🙂", label: "Face fix", tip: "Cleans up faces (Tools → Restore faces' settings)" },
    { tool: "enhance", icon: "⬆", label: "Upscale", tip: "Sharper and bigger (Tools → Enhance & upscale's settings)" },
  ];
  const EDIT_IDS = ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4", "flux3_klein_mlx_q4", "h3_image"];
  const REDRAW_FAST = ["zimage", "ernie", "flux", "qwen21", "krea2"];  // fast-engine kinds that start from a picture

  const Logic = {
    TYPES, TOOLS, QUICK, EDIT_IDS,
    // a Hi-res fix's size: the picture's, times the scale, in steps of 64, the long side at most `max` (2048; SD 1.5:
    // 1536, past that it repeats things)
    hiresSize(w, h, scale, max = 2048) {
      let k = Number(scale) || 1.5;
      k = Math.min(k, max / Math.max(w, h));
      const r = (v) => Math.max(64, Math.round((v * k) / 64) * 64);
      return { w: r(w), h: r(h) };
    },
    type(id) { return TYPES.find((t) => t.id === id) || TYPES[0]; },
    // the kind of model a file name suggests (for a ComfyUI model that isn't on this Mac)
    familyOf(name) {
      const n = String(name || "").toLowerCase();
      const hints = [["zimage", /z[-_ ]?image|zit\b/], ["flux2", /flux[-_.]?2|klein/], ["ernie", /ernie/], ["qwen21", /qwen/],
                     ["sdxl", /sdxl|xl[-_ ]|pony|illustrious|noob|juggernautxl/], ["flux", /flux/], ["sd15", /sd[-_]?1\.?5|v1-5|realistic|dreamshaper/]];
      const hit = hints.find(([, rx]) => rx.test(n));
      return hit ? hit[0] : null;
    },
    // what a model can do in a chain
    caps(m) {
      if (!m) return { make: false, redraw: false, edit: false };
      const sd = ["sd15", "sdxl", "anima"].includes(m.family) && m.engine !== "mlx";
      return {
        make: !m.inpaint,
        redraw: !m.inpaint && (sd || (m.engine === "mlx" && REDRAW_FAST.includes(m.family))),
        edit: EDIT_IDS.includes(m.id),
      };
    },
    // why a model can't do a step (null when it can)
    cantWhy(m, type) {
      if (!m) return "Pick a model";
      if (type === "hires") type = "redraw";  // a hires fix is a light redraw at a bigger size
      const c = Logic.caps(m);
      if (type === "make" && !c.make) return `${m.label} only fills in painted areas: use it in Image to image → Inpaint.`;
      if (type === "redraw" && !c.redraw) {
        if (c.edit) return `${m.label} changes pictures by being told what to change: use it in an Edit with words step.`;
        return `${m.label} only makes new pictures (it can't start from one): use it in a Make step.`;
      }
      if (type === "edit" && !c.edit) {
        if (c.redraw) return `${m.label} can't follow edit instructions: use it in a Redraw step.`;
        return `${m.label} only makes new pictures: use it in a Make step.`;
      }
      return null;
    },
    // can a cable go from node a's Out to node b's In?
    canLink(nodes, links, from, to) {
      const a = nodes.find((n) => n.id === from), b = nodes.find((n) => n.id === to);
      if (!a || !b || from === to) return "A step can't feed itself.";
      if (!Logic.type(b.type).in) return `${Logic.type(b.type).label} has no In: it ${b.type === "make" ? "makes a picture from words" : "is where pictures come from"}.`;
      if (links.some((l) => l.to === to)) return "That step already has a picture coming in: take that cable out first (click it).";
      // no loops: b mustn't already lead to a
      const seen = new Set([to]), stack = [to];
      while (stack.length) {
        const x = stack.pop();
        if (x === from) return "That would make a loop.";
        for (const l of links) if (l.from === x && !seen.has(l.to)) { seen.add(l.to); stack.push(l.to); }
      }
      return null;
    },
    // the steps in the order they can run (each after the one feeding it)
    order(nodes, links) {
      const into = new Map(links.map((l) => [l.to, l.from]));
      const done = new Set(), out = [];
      let moved = true;
      while (moved) {
        moved = false;
        for (const n of nodes) {
          if (done.has(n.id)) continue;
          const src = into.get(n.id);
          if (src == null || done.has(src)) { done.add(n.id); out.push(n); moved = true; }
        }
      }
      return out;
    },
    wire(x1, y1, x2, y2) {
      const dx = Math.max(40, Math.abs(x2 - x1) / 2);
      return `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`;
    },
  };
  if (typeof window !== "undefined") window.FlowLogic = Logic;
  if (typeof globalThis !== "undefined") globalThis.FlowLogic = Logic;

  const NODE_W = 240, PORT_Y = 22;
  const KEY = "protoart.flow";
  const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || null; } catch { return null; } };

  const Mixin = {
    data() {
      const saved = load();
      return {
        FLOW_TYPES: TYPES, FLOW_TOOLS: TOOLS, FLOW_QUICK: QUICK,
        flow: { nodes: (saved && saved.nodes) || [], links: (saved && saved.links) || [], next: (saved && saved.next) || 1,
                sel: null, running: false, stopped: false, at: null, wire: null, msg: "", caps: false,
                zoom: (saved && saved.zoom) || 1, menu: null, reuse: !(saved && saved.reuse === false), menuQ: "" },
      };
    },
    computed: {
      flowWires() {
        const byId = new Map(this.flow.nodes.map((n) => [n.id, n]));
        return this.flow.links.map((l) => {
          const a = byId.get(l.from), b = byId.get(l.to);
          if (!a || !b) return null;
          return { ...l, key: l.from + ">" + l.to, d: Logic.wire(a.x + NODE_W, a.y + PORT_Y, b.x, b.y + PORT_Y),
                   live: this.flow.at === b.id };
        }).filter(Boolean);
      },
      flowSize() {
        let w = 1200, h = 640;
        for (const n of this.flow.nodes) { w = Math.max(w, n.x + NODE_W + 200); h = Math.max(h, n.y + 420); }
        return { w, h };
      },
      flowCapRows() {  // the table: what each installed model can do in a chain
        return this.sortModels(this.models.filter((m) => this.isInstalled(m)))
          .map((m) => ({ id: m.id, label: m.label, ...Logic.caps(m) }));
      },
    },
    methods: {
      flowType(id) { return Logic.type(id); },
      flowModels(type) {  // only the models that can do this kind of step
        const ok = (m) => this.isInstalled(m) && !Logic.cantWhy(m, type) && !(type === "edit" && m.id === "flux2_klein9b_mlx_q4" && this.ramBlocked(m));
        return this.sortModels(this.models.filter(ok));
      },
      flowToolHint(id) { return (TOOLS.find((t) => t.id === id) || {}).hint || ""; },
      flowTitle(n) {  // a Tool step is called by its tool (🙂 Restore faces, not 🧰 Tool)
        if (n.type !== "tool") return Logic.type(n.type).icon + " " + Logic.type(n.type).label;
        const t = TOOLS.find((x) => x.id === n.tool);
        return t ? t.icon + " " + t.label : "🧰 Tool";
      },
      flowAddTool(tool) {  // ＋ 🙂 Face fix / ＋ ⬆ Upscale on the bar
        const n = this.flowAdd("tool");
        n.tool = tool;
        this.flowSave();
        return n;
      },
      flowSave() {
        const nodes = this.flow.nodes.map(({ rec, status, ...n }) => n);
        try { localStorage.setItem(KEY, JSON.stringify({ nodes, links: this.flow.links, next: this.flow.next, zoom: this.flow.zoom, reuse: this.flow.reuse })); } catch { /* full */ }
      },
      flowAdd(type, at, autoLink = true) {
        const id = "n" + this.flow.next++;
        const last = this.flow.nodes[this.flow.nodes.length - 1];
        const pos = at || (last ? { x: last.x + NODE_W + 70, y: last.y } : { x: 30, y: 30 });
        if (pos.x > 1500) { pos.x = 30; pos.y += 320; }
        const n = { id, type, x: pos.x, y: pos.y, model: "", prompt: "", strength: 0.35, tool: "enhance", path: "", scale: 1.5 };
        if (["make", "redraw", "edit", "hires"].includes(type)) n.model = (this.flowModels(type)[0] || {}).id || "";
        this.flow.nodes.push(n);
        if (autoLink && last && Logic.type(type).in && !Logic.canLink(this.flow.nodes, this.flow.links, last.id, id))
          this.flow.links.push({ from: last.id, to: id });  // a new step is cabled after the last one
        this.flow.sel = id;
        this.flowSave();
        return n;
      },
      flowRemove(n) {
        this.flow.nodes = this.flow.nodes.filter((x) => x.id !== n.id);
        this.flow.links = this.flow.links.filter((l) => l.from !== n.id && l.to !== n.id);
        this.flowSave();
      },
      flowClear() {
        if (this.flow.running) return;
        Object.assign(this.flow, { nodes: [], links: [], msg: "" });
        this.flowSave();
      },
      flowExample() {  // ERNIE makes it → Z-Image adds detail → MiniMax-H3 (or Klein) finishes it, with what's installed
        if (this.flow.running) return;
        Object.assign(this.flow, { nodes: [], links: [], msg: "" });
        const pick = (type, fams) => {
          const list = this.flowModels(type);
          for (const f of fams) { const m = list.find((x) => x.family === f || x.id === f); if (m) return m.id; }
          return (list[0] || {}).id || "";
        };
        const a = this.flowAdd("make", { x: 30, y: 40 });
        a.model = pick("make", ["ernie", "zimage", "sdxl", "sd15"]);
        const b = this.flowAdd("redraw", { x: 30 + NODE_W + 70, y: 40 });
        b.model = pick("redraw", ["zimage", "sdxl", "flux", "sd15"]);
        b.strength = 0.3;
        b.prompt = "";
        const c = this.flowAdd("edit", { x: 30 + 2 * (NODE_W + 70), y: 40 });
        c.model = pick("edit", ["h3_image", "flux3_klein_mlx_q4", "flux2_klein_mlx_q4"]);
        c.prompt = "Keep everything as it is; make the lighting cinematic and the textures crisp.";
        const d = this.flowAdd("tool", { x: 30 + 3 * (NODE_W + 70), y: 40 });
        d.tool = "faces";
        this.flowSave();
        this.flow.msg = "An example chain: write what to make in Make (or leave it empty to use Create's prompt), then ▶ Run chain.";
      },
      flowSelect(id) { this.flow.sel = id; },
      flowProblem(n) {
        if (n.type === "pic") return n.path ? null : "Choose a picture";
        if (Logic.type(n.type).in && !this.flow.links.some((l) => l.to === n.id)) return "Cable a picture into its In (drag from a step's Out)";
        if (n.bypass) return null;
        if (n.type === "tool") return null;
        const m = this.models.find((x) => x.id === n.model);
        if (!n.model) return this.flowModels(n.type).length ? "Pick a model" : (n.type === "edit"
          ? "No Edit with words model yet: download FLUX.2 Klein, FLUX 3 Klein or MiniMax-H3 (Models tab)"
          : "No model for this step yet (Models tab)");
        if (!m || !this.isInstalled(m)) return "That model isn't on this Mac any more: pick another";
        const why = Logic.cantWhy(m, n.type);
        if (why) return why;
        if (n.type === "make" && !(n.prompt || "").trim() && !(this.form.prompt || "").trim()) return "Write what to make (or write a prompt in Create)";
        if (n.type === "edit" && !(n.prompt || "").trim()) return "Say what to change";
        return null;
      },
      // ---- the canvas: drag a step by its title, drag a cable from Out to In, click a cable to take it out
      flowPoint(ev) {
        const c = this.$refs.flowCanvas;
        const r = c.getBoundingClientRect();
        const z = this.flow.zoom || 1;
        return { x: (ev.clientX - r.left + c.scrollLeft) / z, y: (ev.clientY - r.top + c.scrollTop) / z };
      },
      flowDragNode(ev, n) {
        this.flow.sel = n.id;
        const p0 = this.flowPoint(ev), x0 = n.x, y0 = n.y;
        const move = (e) => { const p = this.flowPoint(e); n.x = Math.max(0, x0 + p.x - p0.x); n.y = Math.max(0, y0 + p.y - p0.y); };
        const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); this.flowSave(); };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      flowWireStart(ev, n) {
        const x1 = n.x + NODE_W, y1 = n.y + PORT_Y;
        const move = (e) => { const p = this.flowPoint(e); this.flow.wire = { d: Logic.wire(x1, y1, p.x, p.y) }; };
        const up = (e) => {
          window.removeEventListener("pointermove", move);
          window.removeEventListener("pointerup", up);
          this.flow.wire = null;
          const hit = document.elementFromPoint(e.clientX, e.clientY);
          const port = hit?.closest("[data-flow-in]") || hit?.closest(".flow-node")?.querySelector("[data-flow-in]");
          if (port) return this.flowLink(n.id, port.dataset.flowIn);
          if (hit && hit.closest(".flow-canvas") && !hit.closest(".flow-node")) {  // dropped on the canvas: pick the next step
            const p = this.flowPoint(e);
            this.flowMenu(p, n.id);
          }
        };
        move(ev);
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      // ---- ComfyUI-style canvas: wheel zooms, dragging the background pans, double-click adds a step
      flowWheel(e) {
        const c = this.$refs.flowCanvas;
        if (!c) return;
        const r = c.getBoundingClientRect(), z0 = this.flow.zoom || 1;
        const z = Math.min(1.6, Math.max(0.35, +(z0 * (e.deltaY < 0 ? 1.1 : 1 / 1.1)).toFixed(3)));
        if (z === z0) return;
        const px = e.clientX - r.left, py = e.clientY - r.top;
        const cx = (c.scrollLeft + px) / z0, cy = (c.scrollTop + py) / z0;  // the point under the mouse stays put
        this.flow.zoom = z;
        this.$nextTick(() => { c.scrollLeft = cx * z - px; c.scrollTop = cy * z - py; });
        this.flowSave();
      },
      flowZoomTo(z) { this.flow.zoom = z; this.flowSave(); },
      flowPanStart(e) {
        if (e.button !== 0 || e.target.closest(".flow-node, .flow-menu, .flow-wire")) return;
        this.flow.sel = null;
        this.flow.menu = null;
        const c = this.$refs.flowCanvas, x0 = e.clientX, y0 = e.clientY, sl = c.scrollLeft, st = c.scrollTop;
        const move = (ev) => { c.scrollLeft = sl - (ev.clientX - x0); c.scrollTop = st - (ev.clientY - y0); };
        const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      flowDbl(e) {
        if (e.target.closest(".flow-node, .flow-menu")) return;
        this.flowMenu(this.flowPoint(e), null);
      },
      flowMenu(p, from) {
        this.flow.menuQ = "";
        this.flow.menu = { x: p.x, y: p.y, from };
        this.$nextTick(() => this.$refs.flowMenuQ && this.$refs.flowMenuQ.focus());
      },
      flowMenuItems() {  // what the add menu offers: steps, and each tool by name (after a step: only steps with an In)
        const from = this.flow.menu && this.flow.menu.from;
        const items = [];
        for (const t of TYPES) {
          if (from && !t.in) continue;
          if (t.id === "tool") for (const x of TOOLS) items.push({ key: "tool:" + x.id, type: "tool", tool: x.id, label: `${x.icon} ${x.label}`, sub: "Tool" });
          else items.push({ key: t.id, type: t.id, label: `${t.icon} ${t.label}`, sub: t.tip });
        }
        const q = (this.flow.menuQ || "").trim().toLowerCase();
        return q ? items.filter((i) => (i.label + " " + i.sub).toLowerCase().includes(q)) : items;
      },
      flowMenuPick(it) {
        const m = this.flow.menu;
        if (!m || !it) return;
        const n = this.flowAdd(it.type, { x: Math.max(0, m.x - 10), y: Math.max(0, m.y - 20) }, false);
        if (it.tool) n.tool = it.tool;
        if (m.from) this.flowLink(m.from, n.id);
        this.flow.menu = null;
        this.flowSave();
      },
      flowKey(e) {  // Delete removes the picked step; ⌘↵ runs; Esc closes the menu
        if (e.target.closest("input, textarea, select")) return;
        if (e.key === "Escape") this.flow.menu = null;
        else if ((e.key === "Delete" || e.key === "Backspace") && this.flow.sel && !this.flow.running) {
          const n = this.flow.nodes.find((x) => x.id === this.flow.sel);
          if (n) { e.preventDefault(); this.flowRemove(n); }
        } else if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); this.flowRun(); }
      },
      flowBypass(n) {  // ⏸ bypass: the picture goes straight through this step (ComfyUI's bypass)
        n.bypass = !n.bypass;
        this.flowSave();
      },
      flowRedo(n) {  // ↻ make this step (and the ones after it) again on the next run
        n.result = ""; n.lastSig = "";
        this.flowSave();
      },
      // ---- save / open a chain as a .json file (to keep, or to share)
      flowExport() {
        const nodes = this.flow.nodes.map(({ rec, status, result, lastSig, path, ...n }) => n);
        const blob = new Blob([JSON.stringify({ kind: "protoart_chain", version: 1, nodes, links: this.flow.links }, null, 1)], { type: "application/json" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "chain.protoart-chain.json";
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 4000);
      },
      flowImportText(text) {
        let j;
        try { j = JSON.parse(text); } catch { j = null; }
        if (j && typeof j === "object" && j.kind !== "protoart_chain" && Object.keys(j).length) return this.flowImportComfy({ text });  // a ComfyUI workflow?
        if (!j || j.kind !== "protoart_chain" || !Array.isArray(j.nodes) || !Array.isArray(j.links)) {
          this.flow.msg = "⚠ That isn't a chain file (save one with ⤓ Save) or a ComfyUI workflow."; return false;
        }
        const nodes = j.nodes.filter((n) => n && typeof n.id === "string" && TYPES.some((t) => t.id === n.type))
          .map((n) => ({ model: "", prompt: "", strength: 0.35, tool: "enhance", path: "", scale: 1.5, ...n, x: +n.x || 0, y: +n.y || 0, result: "", lastSig: "" }));
        const ids = new Set(nodes.map((n) => n.id));
        const links = [];
        for (const l of j.links) if (ids.has(l.from) && ids.has(l.to) && !Logic.canLink(nodes, links, l.from, l.to)) links.push({ from: l.from, to: l.to });
        const next = 1 + Math.max(0, ...nodes.map((n) => parseInt(String(n.id).replace(/\D/g, ""), 10) || 0));
        Object.assign(this.flow, { nodes, links, next, msg: "Chain opened: models that aren't on this Mac show a ⚠ on their step." });
        this.flowSave();
        return true;
      },
      // ComfyUI workflow → steps (backend/comfy_chain.py reads it; nothing is run): samplers → Make / Redraw, loaded
      // pictures → Picture, upscale / face / background nodes → Tool. Each step gets the closest model of yours that can
      // do it (same name first); what has no counterpart here is listed.
      async flowImportComfy(src) {
        let r;
        try {
          r = await call("comfy_chain", src);
        } catch (e) {
          this.flow.msg = "⚠ " + e.message;
          return false;
        }
        Object.assign(this.flow, { nodes: [], links: [] });
        const notes = [], byStep = {}, depth = {};
        const pick = (type, name) => {
          const list = this.flowModels(type);
          if (name) {
            const want = String(name).toLowerCase().replace(/\.(safetensors|ckpt|gguf|sft)$/, "").split(/[\\/]/).pop();
            const m = list.find((x) => (x.label || "").toLowerCase().includes(want) || String(x.path || x.id).toLowerCase().includes(want));
            if (m) return m.id;
            const fam = Logic.familyOf(want);
            const same = fam && list.find((x) => x.family === fam);
            notes.push(`model “${name}” isn't here${same ? `: ${same.label} (same kind) is used` : ""}`);
            if (same) return same.id;
          }
          return (list[0] || {}).id || "";
        };
        for (const st of r.steps) {
          const d = st.from ? (depth[st.from] || 0) + 1 : 0;
          depth[st.id] = d;
          const rowOf = Object.values(byStep).filter((x) => depth[x.sid] === d).length;
          const n = this.flowAdd(st.type, { x: 30 + d * (NODE_W + 70), y: 40 + rowOf * 330 }, false);
          n.sid = st.id;
          byStep[st.id] = Object.assign(n, { sid: st.id });
          if (st.type === "tool") n.tool = st.tool;
          if (st.type === "pic" && st.picture) notes.push(`choose the picture “${st.picture}” in its 🖼 step`);
          if (st.type === "make" || st.type === "redraw" || st.type === "hires") {
            n.model = pick(st.type, st.model_name);
            n.prompt = st.prompt || "";
            if (st.type !== "make" && st.strength != null) n.strength = Math.min(0.9, Math.max(0.1, st.strength));
            if (st.type === "hires" && st.scale) n.scale = st.scale;
            if (st.loras && st.loras.length) notes.push(`LoRAs ${st.loras.map((l) => l.name).join(", ")}: add them in Create (Chain steps use Create's LoRAs)`);
          }
          if (st.from && byStep[st.from]) this.flow.links.push({ from: byStep[st.from].id, to: n.id });
        }
        for (const n of this.flow.nodes) delete n.sid;
        const first = r.steps.find((x) => x.type === "make");
        if (first) {  // the first picture's size, seed, steps, guidance and negative go into Create (the Make step uses them)
          const f = this.form;
          if (first.width && first.height) { f.width = Math.round(first.width / 16) * 16; f.height = Math.round(first.height / 16) * 16; }
          if (first.seed != null) f.seed = first.seed;
          if (first.negative_prompt) f.negative_prompt = first.negative_prompt;
          if (!f.prompt && first.prompt) f.prompt = first.prompt;
        }
        if (r.skipped.length) notes.push(`not in the app, left out: ${r.skipped.join(", ")}`);
        this.flowSave();
        this.flow.msg = `ComfyUI workflow opened: ${r.steps.length} step${r.steps.length === 1 ? "" : "s"}.` + (notes.length ? " " + [...new Set(notes)].join(" · ") + "." : "") +
          (r.notes.length ? " " + r.notes.join(" · ") + "." : "");
        return true;
      },
      flowImportFile(e) {
        const file = e.target.files && e.target.files[0];
        e.target.value = "";
        if (!file) return;
        if (!/\.json$/i.test(file.name)) return this.flowImportComfy({ path: window.bee.pathForFile(file) });  // a picture with its workflow
        const r = new FileReader();
        r.onload = () => this.flowImportText(String(r.result || ""));
        r.readAsText(file);
      },
      flowDrop(e) {
        const file = [...(e.dataTransfer?.files || [])][0];
        if (!file) return;
        if (/\.json$/i.test(file.name)) { const r = new FileReader(); r.onload = () => this.flowImportText(String(r.result || "")); r.readAsText(file); return; }
        if (/^image\//.test(file.type)) {  // a picture: its ComfyUI workflow if it has one, else a Picture step there
          const path = window.bee.pathForFile(file), at = this.flowPoint(e);
          call("comfy_chain", { path }).then(() => this.flowImportComfy({ path })).catch(() => {
            const n = this.flowAdd("pic", at, false);
            n.path = path;
            this.flowSave();
          });
        }
      },
      flowSig(n, inSig) {  // what a step's picture depends on: unchanged → its last picture is re-used
        const t = n.tool;
        const tools = n.type !== "tool" ? null : t === "enhance" ? this.post.enh : t === "faces" ? this.faceArgs() : t === "tiled" ? this.tup
          : t === "film" ? this.post.film : t === "cutout" ? this.post.cut : null;
        const f = this.form;
        const usesCreate = ["make", "redraw", "hires"].includes(n.type) && !(n.prompt || "").trim();
        return JSON.stringify([n.type, n.model, n.prompt, ["redraw", "hires"].includes(n.type) ? n.strength : 0, n.type === "hires" ? n.scale : 0, n.tool, n.path, !!n.bypass, inSig || "",
          usesCreate ? f.prompt : "", n.type === "make" ? [f.width, f.height, f.seed, f.negative_prompt, f.loras] : "",
          n.type === "edit" ? f.seed : "", tools]);
      },
      flowLink(from, to) {
        const why = Logic.canLink(this.flow.nodes, this.flow.links, from, to);
        if (why) { this.flow.msg = "⚠ " + why; return false; }
        this.flow.links.push({ from, to });
        this.flow.msg = "";
        this.flowSave();
        return true;
      },
      flowUnlink(l) {
        if (this.flow.running) return;
        this.flow.links = this.flow.links.filter((x) => !(x.from === l.from && x.to === l.to));
        this.flowSave();
      },
      flowPickPicture(n) {
        this._flowPicFor = n;
        this.$refs.flowPic && this.$refs.flowPic.click();
      },
      flowPicPicked(e) {
        const file = e.target.files && e.target.files[0];
        e.target.value = "";
        if (!file || !this._flowPicFor) return;
        this._flowPicFor.path = window.bee.pathForFile(file);
        this.flowSave();
      },
      flowOpen(n) { if (n.rec) this.detail = n.rec; },
      // ---- ▶ Run: each step in turn, each with the picture from the step feeding it; every result goes to the Library
      async flowRun() {
        if (this.flow.running) return;
        const bad = this.flow.nodes.map((n) => [n, this.flowProblem(n)]).find(([, p]) => p);
        if (!this.flow.nodes.length) return (this.flow.msg = "Add a step first (＋ Make, or ＋ Picture to start from one of yours).");
        if (bad) { this.flow.sel = bad[0].id; return (this.flow.msg = `⚠ ${this.flowType(bad[0].type).label}: ${bad[1]}`); }
        const steps = Logic.order(this.flow.nodes, this.flow.links);
        const into = new Map(this.flow.links.map((l) => [l.to, l.from]));
        Object.assign(this.flow, { running: true, stopped: false, msg: "" });
        this.flow.nodes.forEach((n) => { n.status = ""; if (!this.flow.reuse) { n.result = ""; n.lastSig = ""; } });
        const results = new Map(), sigs = new Map();
        let k = 0, reused = 0;
        try {
          for (const n of steps) {
            if (this.flow.stopped) break;
            k++;
            this.flow.at = n.id;
            n.status = "working…";
            this.status = `🔗 Chain step ${k} of ${steps.length}: ${this.flowType(n.type).label}`;
            const src = into.has(n.id) ? results.get(into.get(n.id)) : null;
            const sig = this.flowSig(n, into.has(n.id) ? sigs.get(into.get(n.id)) : "");
            sigs.set(n.id, sig);
            if (n.bypass && Logic.type(n.type).in) {  // ⏸ bypassed: the picture goes straight through
              results.set(n.id, src); n.status = "⏸ bypassed"; continue;
            }
            if (this.flow.reuse && n.type !== "pic" && n.result && n.lastSig === sig) {  // ♻ nothing changed: the last picture
              results.set(n.id, n.result); n.status = "♻ unchanged, re-used"; reused++; continue;
            }
            let rec = n.type === "pic" ? { path: n.path } : await this.flowStep(n, src);
            if (Array.isArray(rec)) rec = rec[rec.length - 1] || null;
            if (!rec || !rec.path) { n.status = this.flow.stopped ? "stopped" : "didn't finish"; break; }
            results.set(n.id, rec.path);
            n.result = rec.path;
            n.lastSig = sig;
            this.flowSave();
            n.rec = rec.id != null ? rec : null;
            n.status = "";
          }
          if (!this.flow.stopped && results.size === steps.length)
            this.status = `🔗 Chain done: ${steps.length} step${steps.length === 1 ? "" : "s"}` + (reused ? ` (${reused} unchanged, re-used)` : "") + " · every picture is in the Library";
        } catch (e) {
          this.error = e.message;
          const n = this.flow.nodes.find((x) => x.id === this.flow.at);
          if (n) n.status = "⚠ " + e.message;
        } finally {
          Object.assign(this.flow, { running: false, at: null });
        }
      },
      async flowStep(n, path) {
        const m = this.models.find((x) => x.id === n.model);
        const words = (n.prompt || "").trim();
        if (n.type === "make") {
          const d = (m && m.defaults) || {};
          // Create's LoRAs only go with a model of the same type (a Z-Image LoRA can't go on ERNIE)
          return this.runJob("generate", this.createArgs({ model: m.id, prompt: words || this.form.prompt, steps: d.steps || this.form.steps,
                                                           cfg: d.cfg ?? this.form.cfg, sampler: "", num_images: 1, init_image: "",
                                                           loras: m.family === this.family ? this.form.loras : [] }));
        }
        if (n.type === "redraw") {
          const d = (m && m.defaults) || {};
          const args = this.createArgs({ model: m.id, init_image: path, i2i_mode: "change", i2i_use_init: true, use_init_size: true,
                                         strength: Number(n.strength) || 0.35, steps: d.steps || this.form.steps, cfg: d.cfg ?? this.form.cfg,
                                         sampler: "", num_images: 1, fast: false, enhance_prompt: false, var_strength: 0,
                                         prompt: words || this.form.prompt, loras: [] });
          delete args.regions; delete args.pose_image; delete args.control; delete args.control_image;
          return this.runJob("generate", args);
        }
        if (n.type === "hires") {  // enlarged, then a light redraw at the new size
          const d = (m && m.defaults) || {};
          const dims = await new Promise((ok) => { const im = new Image(); im.onload = () => ok([im.naturalWidth, im.naturalHeight]); im.onerror = () => ok([1024, 1024]); im.src = this.fileUrl(path); });
          const size = Logic.hiresSize(dims[0], dims[1], n.scale, m.family === "sd15" ? 1536 : 2048);
          const args = this.createArgs({ model: m.id, init_image: path, i2i_mode: "change", i2i_use_init: true, use_init_size: false,
                                         width: size.w, height: size.h, strength: Number(n.strength) || 0.35,
                                         steps: d.steps || this.form.steps, cfg: d.cfg ?? this.form.cfg, sampler: "", num_images: 1,
                                         fast: false, enhance_prompt: false, var_strength: 0, prompt: words || this.form.prompt, loras: [] });
          delete args.regions; delete args.pose_image; delete args.control; delete args.control_image;
          return this.runJob("generate", args);
        }
        if (n.type === "edit")
          return this.runJob("edit_words", { edit_model: m.id, ...(m.id === "h3_image" ? this.h3EditArgs() : {}), init_image: path,
                                             prompt: words, seed: this.form.seed });
        const cur = { path };
        if (n.tool === "enhance") { const { seed, ...options } = this.post.enh; return this.runJob("postprocess", { ...cur, action: "enhance", seed, options }); }
        if (n.tool === "faces") return this.runJob("postprocess", { ...cur, action: "faces", ...this.faceArgs() });
        if (n.tool === "tiled") return this.runJob(...this.tiledJobArgs(cur));
        if (n.tool === "film") return this.runJob("film", { ...cur, ...this.post.film });
        if (n.tool === "cutout") {
          const o = this.post.cut;
          return this.runJob("cutout", { ...cur, mode: "save", finder: o.finder || "birefnet", describe: o.describe, threshold: o.threshold, softness: o.softness,
                                         grow: o.grow, clean: o.clean, fix_edges: o.fix_edges, crop: o.crop,
                                         background: o.bg === "transparent" ? "transparent" : o.bg === "white" ? "#ffffff" : o.bg === "black" ? "#000000" : o.color });
        }
        throw new Error("Unknown tool step");
      },
      flowStop() {
        this.flow.stopped = true;
        const j = this.runningJob;
        if (j) this.cancelJob(j.id);
      },
    },
  };
  if (typeof window !== "undefined") window.FlowMixin = Mixin;
  if (typeof globalThis !== "undefined") globalThis.FlowMixin = Mixin;
})();
