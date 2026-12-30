// 📱 Phone remote: a small web page for your phone, served by this computer on your home Wi-Fi. You type a prompt (or
// pick a photo to edit) on the phone; the picture is made here with your models and sent back. Off unless you switch
// it on in Settings; every request needs the pairing code in the link, so other people on the network can't use it.
const http = require("http");
const os = require("os");
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");

const ID_BASE = 2_000_000_000;  // the phone's job ids: far from the page's own, so replies are told apart
const MAX_UPLOAD = 25 * 1024 * 1024;

function lanAddresses() {
  const out = [];
  for (const list of Object.values(os.networkInterfaces())) {
    for (const a of list || []) {
      if (a.family === "IPv4" && !a.internal) out.push(a.address);
    }
  }
  return out;
}

function sameCode(a, b) {
  const x = Buffer.from(String(a || "")), y = Buffer.from(String(b || ""));
  return x.length === y.length && crypto.timingSafeEqual(x, y);
}

function createPhoneServer({ pageFile, uploadDir, sendToEngine }) {
  let server = null, code = "", port = 0, nextId = ID_BASE;
  const waiting = new Map();   // job id -> {resolve, reject, records}
  const served = new Map();    // picture id -> file path (only pictures made for the phone are served)

  function engine(cmd, args) {
    return new Promise((resolve, reject) => {
      const id = nextId++;
      waiting.set(id, { resolve, reject });
      if (!sendToEngine({ id, cmd, args })) {
        waiting.delete(id);
        reject(new Error("The engine isn't running on the computer."));
      }
    });
  }

  // every engine message passes through here first; true = it was the phone's (don't show it in the app)
  function fromEngine(msg) {
    if (!msg || typeof msg !== "object") return false;
    const w = typeof msg.id === "number" && msg.id >= ID_BASE ? waiting.get(msg.id) : null;
    if (!w) return false;
    if (msg.type === "result") { waiting.delete(msg.id); w.resolve({ data: msg.data }); return true; }
    if (msg.type === "error") { waiting.delete(msg.id); w.reject(new Error(msg.msg || "It didn't work.")); return true; }
    return msg.id >= ID_BASE;
  }

  function reply(res, status, body, type = "application/json") {
    res.writeHead(status, { "Content-Type": type, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                            "Referrer-Policy": "no-referrer" });
    res.end(type === "application/json" ? JSON.stringify(body) : body);
  }

  function readBody(req) {
    return new Promise((resolve, reject) => {
      let size = 0; const parts = [];
      req.on("data", (c) => { size += c.length; if (size > MAX_UPLOAD) { reject(new Error("too big")); req.destroy(); } else parts.push(c); });
      req.on("end", () => { try { resolve(JSON.parse(Buffer.concat(parts).toString("utf8") || "{}")); } catch (e) { reject(e); } });
      req.on("error", reject);
    });
  }

  function saveUpload(dataUrl) {
    const m = /^data:image\/(png|jpe?g|webp|heic);base64,(.+)$/i.exec(String(dataUrl || ""));
    if (!m) throw new Error("Pick a PNG, JPEG or WebP picture.");
    fs.mkdirSync(uploadDir, { recursive: true });
    const file = path.join(uploadDir, `phone-${Date.now()}.${m[1].toLowerCase().replace("jpeg", "jpg")}`);
    fs.writeFileSync(file, Buffer.from(m[2], "base64"));
    return file;
  }

  function pictureOut(r) {
    const id = crypto.randomBytes(9).toString("hex");
    served.set(id, r.path);
    if (served.size > 200) served.delete(served.keys().next().value);
    return { id, width: r.width || (r.settings && r.settings.width), height: r.height || (r.settings && r.settings.height),
             prompt: (r.settings && r.settings.prompt) || r.prompt || "" };
  }

  async function onRequest(req, res) {
    const url = new URL(req.url, "http://phone");
    const key = url.searchParams.get("k") || req.headers["x-pairing-code"];
    if (!sameCode(key, code)) return reply(res, 403, { error: "Open the link shown in Protoart Studio's Settings." });
    try {
      if (req.method === "GET" && url.pathname === "/") return reply(res, 200, fs.readFileSync(pageFile), "text/html; charset=utf-8");
      if (req.method === "GET" && url.pathname === "/api/models") {
        const { data } = await engine("list_models", {});
        const rows = (Array.isArray(data) ? data : []).filter((m) => m.cached && !m.missing && m.enough_ram !== false)
          .map((m) => ({ id: m.id, label: m.label, family: m.family || "" }));
        return reply(res, 200, { models: rows });
      }
      if (req.method === "POST" && url.pathname === "/api/make") {
        const b = await readBody(req);
        const prompt = String(b.prompt || "").slice(0, 4000).trim();
        if (!prompt) return reply(res, 400, { error: "Type what you'd like first." });
        if (typeof b.model !== "string" || !b.model) return reply(res, 400, { error: "Pick a model." });
        const args = { model: b.model, prompt, num_images: Math.max(1, Math.min(4, parseInt(b.count, 10) || 1)),
                       from_phone: true };
        if (b.size && /^\d{3,4}x\d{3,4}$/.test(b.size)) [args.width, args.height] = b.size.split("x").map(Number);
        if (b.photo) { args.init_image = saveUpload(b.photo); args.use_init_size = true; args.strength = 0.6; }
        const { data } = await engine("generate", args);  // (its result: the pictures' records)
        const records = (Array.isArray(data) ? data : [data]).filter((r) => r && r.path);
        return reply(res, 200, { pictures: records.map(pictureOut) });
      }
      if (req.method === "GET" && url.pathname.startsWith("/picture/")) {
        const file = served.get(url.pathname.slice(9));
        if (!file || !fs.existsSync(file)) return reply(res, 404, { error: "gone" });
        const ext = path.extname(file).toLowerCase();
        return reply(res, 200, fs.readFileSync(file), ext === ".png" ? "image/png" : ext === ".webp" ? "image/webp" : "image/jpeg");
      }
      return reply(res, 404, { error: "not found" });
    } catch (e) {
      return reply(res, 500, { error: String((e && e.message) || e) });
    }
  }

  return {
    fromEngine,
    status() {
      if (!server) return { on: false };
      return { on: true, port, links: lanAddresses().map((ip) => `http://${ip}:${port}/?k=${code}`) };
    },
    start(wantPort = 8765) {
      if (server) return Promise.resolve(this.status());
      code = crypto.randomBytes(6).toString("base64url");
      return new Promise((resolve, reject) => {
        const s = http.createServer((req, res) => { onRequest(req, res); });
        s.on("error", (e) => (e.code === "EADDRINUSE" && wantPort < 8775 ? resolve(this.start(wantPort + 1)) : reject(e)));
        s.listen(wantPort, "0.0.0.0", () => { server = s; port = wantPort; resolve(this.status()); });
      });
    },
    stop() {
      if (server) server.close();
      server = null; code = "";
      for (const w of waiting.values()) w.reject(new Error("The phone remote was switched off."));
      waiting.clear(); served.clear();
      return { on: false };
    },
  };
}

module.exports = { createPhoneServer, ID_BASE, lanAddresses };
