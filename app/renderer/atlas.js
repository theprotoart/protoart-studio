// 🧭 Atlas: build a prompt from menus (who, where, how it looks) or a whole look in one click (atlas_data.js has the
// lists). It writes sentences for models that read them (FLUX, Klein, Z-Image, Qwen, Krea, MOSS…) and short tags for
// SD 1.5 / SDXL / Pony, and puts the result in the prompt box. "🎲 any …" in a menu becomes {a|b|c}: a different pick
// for each picture (the app's wildcards). 🎲 Surprise me fills the menus you haven't set yourself.
(function () {
  const D = (typeof window !== "undefined" && window.ATLAS_DATA) || globalThis.ATLAS_DATA;
  const PRON = { she: ["she", "her", "is", "has"], he: ["he", "his", "is", "has"], they: ["they", "their", "are", "have"], it: ["it", "its", "is", "has"] };
  // (a sentence that starts with an "any" menu: each of its words starts with a capital)
  const up = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
  const cap = (s) => (s && s.startsWith("{") ? s.replace(/^\{([^}]*)\}/, (m, b) => "{" + b.split("|").map(up).join("|") + "}") : up(s));
  const noArticle = (s) => s.replace(/^(a|an|the)\s+/i, "");

  function parse(str) {  // "Label|sentence words|tags|pronoun"
    const [label, s, t, p] = String(str).split("|");
    const words = s || label.toLowerCase();
    return { label, s: words, t: t || noArticle(words), p: p || "" };
  }
  const FIELD = {}, ITEMS = {}, GROUPS = {};
  for (const f of D.FIELDS) {
    FIELD[f.id] = f;
    ITEMS[f.id] = {};
    GROUPS[f.id] = f.list.map((g) => ({ g: g.g, items: g.items.map((x) => { const it = parse(x); it.group = g.g; ITEMS[f.id][it.label] = it; return it; }) }));
  }
  const LOOKS = {};
  for (const g of D.LOOKS) for (const l of g.items) LOOKS[l.n] = Object.assign({ group: g.g }, l);

  const Logic = {
    FIELD, GROUPS, LOOKS, parse,
    item(id, label) { return (ITEMS[id] || {})[label] || null; },
    all(id) { return [].concat(...(GROUPS[id] || []).map((g) => g.items)); },
    // a menu's value: "" (none), an item's label, "?Group" (any in that group, each picture) or "??" (any of all)
    pool(id, v) {
      if (!v) return [];
      if (v === "??") return Logic.all(id);
      if (v.startsWith("?")) return ((GROUPS[id] || []).find((g) => g.g === v.slice(1)) || { items: [] }).items;
      const it = Logic.item(id, v);
      return it ? [it] : [];
    },
    // the subject: a person (people menus apply), or an animal / a thing / the place alone (they don't)
    pronoun(v) {
      const p = Logic.pool("subject", v.subject);
      if (!p.length) return "they";
      const kinds = new Set(p.map((x) => x.p || "they"));
      return kinds.size === 1 ? [...kinds][0] : (kinds.has("it") && kinds.size > 1 ? "mixed" : "they");
    },
    isPerson(v) {
      const p = Logic.pool("subject", v.subject);
      return !p.length || p.every((x) => x.p && x.p !== "it");
    },
    usable(v, id) { return !FIELD[id].people || Logic.isPerson(v); },
    // the words for one menu (pronoun words fitted to the subject), {a|b} when it's "any"
    words(v, id, tags, pr) {
      if (!Logic.usable(v, id)) return "";
      const p = Logic.pool(id, v[id]);
      if (!p.length) return "";
      const [, poss] = PRON[pr] || PRON.they;
      const one = (x) => {
        let w = tags ? x.t : x.s;
        if (tags && id === "hair_colour" && !x.t.includes("hair") && x.t === noArticle(x.s)) w = x.s + " hair";
        return tags ? w : w.replace(/\btheir\b/g, poss);
      };
      const ws = [...new Set(p.map(one))];
      return ws.length === 1 ? ws[0] : `{${ws.join("|")}}`;
    },
    build(v, opts) {
      opts = opts || {};
      return opts.tags ? Logic.tags(v, opts.look) : Logic.sentences(v, opts.look);
    },
    sentences(v, lookName) {
      const prk = Logic.pronoun(v), pr = prk === "mixed" ? "it" : prk;
      const [P, , be, has] = PRON[pr] || PRON.they;
      const w = (id) => Logic.words(v, id, false, pr);
      const out = [];
      // 1 · who (or the scene), in its style
      const subject = w("subject"), medium = w("medium");
      let lead = subject ? (medium ? `${medium} of ${subject}` : subject) : (medium ? `${medium} of a scene` : "");
      const person = Logic.isPerson(v) && subject;
      if (person) {
        if (w("age")) lead += " " + w("age");
        const withs = [], her = w("heritage");
        if (her && her.startsWith("with ")) withs.push(her.slice(5));
        else if (her) lead += " " + her;
        if (w("build")) withs.push(w("build"));
        const hair = w("hair"), col = w("hair_colour");
        if (hair && col) {
          const wild = hair.startsWith("{") || col.startsWith("{");
          if (wild) withs.push(`${col} hair`, hair);
          else if (/\bhair\b/.test(hair)) withs.push(hair.replace(/\bhair\b/, `${col} hair`));
          else if (/shaved head/.test(hair)) withs.push(hair);
          else withs.push(`${col} hair in ${hair}`);
        } else if (hair) withs.push(hair);
        else if (col) withs.push(`${col} hair`);
        for (const id of ["eyes", "facial_hair", "makeup", "accessory"]) if (w(id)) withs.push(w(id));
        if (withs.length) lead += ", with " + (withs.length > 1 ? withs.slice(0, -1).join(", ") + " and " + withs[withs.length - 1] : withs[0]);
        if (w("outfit")) lead += `, wearing ${w("outfit")}`;
      }
      const place = [w("place"), w("time"), w("weather"), w("era")].filter(Boolean);
      if (!subject && place.length) lead = (lead ? lead + " " : "") + place.shift();
      if (!subject && place.length) lead += (lead ? ", " : "") + place.join(", "), place.length = 0;
      if (lead) out.push(cap(lead) + ".");
      // 2 · what they're doing
      if (person) {
        const pose = w("pose"), ex = w("expression"), gaze = w("gaze");
        let s = pose ? `${P} ${be} ${pose}` : "";
        if (ex) s += s ? `, with ${ex}` : `${P} ${has} ${ex}`;
        if (gaze) s += s ? `, ${gaze}` : gaze;
        if (s) out.push(cap(s) + ".");
      }
      // 3 · where and when
      if (place.length) out.push(cap(place.join(", ")) + ".");
      // 4 · the shot
      const shot = [w("shot"), w("lens"), w("composition")].filter(Boolean);
      if (shot.length) out.push(cap(shot.join(", ")) + ".");
      // 5 · light, colours, mood
      const feel = [w("lighting"), w("palette")].filter(Boolean);
      const mood = w("mood");
      if (mood) feel.push(`${/^[aeiou]/i.test(mood) ? "an" : "a"} ${mood} mood`);
      if (feel.length) out.push(cap(feel.join(", ")) + ".");
      const look = lookName && LOOKS[lookName];
      if (look && look.extra) out.push(look.extra);
      if (w("detail")) out.push(w("detail"));
      return out.join(" ").replace(/\s+/g, " ").trim();
    },
    tags(v, lookName) {
      const t = (id) => Logic.words(v, id, true, "they");
      const order = ["detail", "medium", "subject", "age", "heritage", "build", "hair_colour", "hair", "eyes", "facial_hair", "makeup",
        "outfit", "accessory", "expression", "pose", "gaze", "shot", "place", "time", "weather", "era", "lighting", "palette", "mood", "lens", "composition"];
      const out = order.map(t).filter(Boolean);
      const look = lookName && LOOKS[lookName];
      if (look && look.tags) out.push(look.tags);
      const seen = new Set();
      return out.join(", ").split(/,\s*(?![^{]*\})/).map((x) => x.trim()).filter((x) => x && !seen.has(x) && seen.add(x)).join(", ");
    },
    // 🧭 a whole look: its menus, and its subject unless you picked who yourself
    applyLook(v, mine, name) {
      const look = LOOKS[name];
      if (!look) return v;
      const out = {};
      for (const id of Object.keys(FIELD)) out[id] = mine[id] ? v[id] : "";
      if (!mine.subject && look.subject) out.subject = look.subject;
      for (const [id, label] of Object.entries(look.set || {})) if (!mine[id] && Logic.item(id, label)) out[id] = label;
      return out;
    },
    // 🎲 fill the menus you haven't set yourself (each by how often it suits a prompt)
    surprise(v, mine, rng) {
      rng = rng || Math.random;
      const pick = (a) => a[Math.floor(rng() * a.length)];
      const out = Object.assign({}, v);
      for (const f of D.FIELDS) {
        if (mine[f.id]) continue;
        out[f.id] = rng() < f.odds ? pick(Logic.all(f.id)).label : "";
      }
      if (!Logic.isPerson(out)) for (const f of D.FIELDS) if (f.people && !mine[f.id]) out[f.id] = "";
      const pr = Logic.pronoun(out);
      if (pr !== "she" && !mine.makeup && rng() < 0.7) out.makeup = "";
      if (pr === "she" && !mine.facial_hair) out.facial_hair = "";
      return out;
    },
  };

  const KEY = "protoart.atlas", MINE_KEY = "protoart.atlasLooks";
  const load = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) || d; } catch (e) { return d; } };
  const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private window */ } };
  const blank = () => Object.fromEntries(D.FIELDS.map((f) => [f.id, ""]));

  const Mixin = {
    data() {
      const s = load(KEY, {});
      return {
        atlas: { v: Object.assign(blank(), s.v || {}), mine: s.mine || {}, look: s.look || "", form: s.form || "auto", sec: s.sec || "who", saveName: "" },
        atlasMyLooks: load(MINE_KEY, []),
        ATLAS_SECTIONS: D.SECTIONS,
        ATLAS_LOOK_GROUPS: D.LOOKS,
      };
    },
    watch: {
      atlas: { deep: true, handler(a) { save(KEY, { v: a.v, mine: a.mine, look: a.look, form: a.form, sec: a.sec }); } },
    },
    methods: {
      atlasFields(sec) { return D.FIELDS.filter((f) => !sec || f.sec === sec); },
      atlasGroups(id) { return GROUPS[id] || []; },
      atlasUsable(id) { return Logic.usable(this.atlas.v, id); },
      atlasTags() {  // short tags for SD 1.5 / SDXL / Pony / Anima, sentences for the rest (or what you chose)
        if (this.atlas.form === "tags") return true;
        if (this.atlas.form === "words") return false;
        return typeof this.naturalPrompts === "function" ? !this.naturalPrompts() : false;
      },
      atlasText() { return Logic.build(this.atlas.v, { tags: this.atlasTags(), look: this.atlas.look }); },
      atlasCount() { return D.FIELDS.filter((f) => this.atlas.v[f.id] && this.atlasUsable(f.id)).length; },
      atlasSet(id, val) {
        this.atlas.v[id] = val;
        this.atlas.mine = Object.assign({}, this.atlas.mine, { [id]: !!val });
      },
      atlasRoll(id) {  // 🎲 one menu: a random pick from it (counts as yours, so Surprise me keeps it)
        const all = Logic.all(id);
        let next = all[Math.floor(Math.random() * all.length)].label;
        if (all.length > 1) while (next === this.atlas.v[id]) next = all[Math.floor(Math.random() * all.length)].label;
        this.atlasSet(id, next);
      },
      atlasSurprise() {
        this.atlas.v = Logic.surprise(this.atlas.v, this.atlas.mine);
        this.atlas.look = "";
      },
      atlasPickLook(name) {
        if (!name) return (this.atlas.look = "");
        const mine = name.startsWith("★ ") ? this.atlasMyLooks.find((l) => "★ " + l.name === name) : null;
        if (mine) {
          this.atlas.v = Object.assign(blank(), mine.v);
          this.atlas.mine = Object.fromEntries(Object.entries(mine.v).filter(([, x]) => x).map(([k]) => [k, true]));
          this.atlas.look = mine.look || "";
          return;
        }
        this.atlas.v = Logic.applyLook(this.atlas.v, this.atlas.mine, name);
        this.atlas.look = name;
      },
      atlasClear(id) {
        if (id) return this.atlasSet(id, "");
        this.atlas.v = blank();
        this.atlas.mine = {};
        this.atlas.look = "";
      },
      atlasUse(add) {
        const text = this.atlasText();
        if (!text) return (this.status = "🧭 Atlas: pick at least one thing first (or press 🎲 Surprise me)");
        if (this.form.prompt) this.undoPrompt = this.form.prompt;
        const old = (this.form.prompt || "").trim();
        this.form.prompt = add && old ? old.replace(/[,.\s]*$/, this.atlasTags() ? ", " : ". ") + text : text;
        this.status = `🧭 Atlas prompt ${add && old ? "added to yours" : "in the prompt box"} (${this.atlasTags() ? "short tags" : "sentences"})` +
          (/\{[^}]*\|/.test(text) ? " · 🎲 the “any” menus pick again for each picture" : "");
      },
      atlasSaveLook() {  // (Electron has no window.prompt: the name comes from the box beside the button)
        const name = String(this.atlas.saveName || "").trim() || (this.atlas.look ? this.atlas.look + " (mine)" : "My look " + (this.atlasMyLooks.length + 1));
        const list = this.atlasMyLooks.filter((l) => l.name !== name);
        list.unshift({ name, v: Object.assign({}, this.atlas.v), look: this.atlas.look });
        this.atlasMyLooks = list.slice(0, 60);
        save(MINE_KEY, this.atlasMyLooks);
        this.atlas.saveName = "";
        this.status = `🧭 Saved “${name}” in ★ My looks`;
      },
      atlasDeleteLook(name) {
        this.atlasMyLooks = this.atlasMyLooks.filter((l) => l.name !== name);
        save(MINE_KEY, this.atlasMyLooks);
      },
    },
  };
  if (typeof window !== "undefined") { window.AtlasMixin = Mixin; window.AtlasLogic = Logic; }
  if (typeof globalThis !== "undefined") { globalThis.AtlasMixin = Mixin; globalThis.AtlasLogic = Logic; }
})();
