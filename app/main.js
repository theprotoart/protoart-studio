// Protoart Studio main process: owns the window and the Python backend process.
const { app, BrowserWindow, ipcMain, shell, dialog, Menu } = require("electron");
const { spawn } = require("child_process");
const path = require("path");
const fs = require("fs");

const ROOT = path.join(__dirname, "..");
// Standalone app (Protoart Studio.app): Python and the backend are inside the app's Resources folder.
// Development (start.sh): the backend folder next to app/ with its own .venv.
// (app.isPackaged only checks that the executable isn't named "Electron", which it still is inside
// Protoart Studio.app, so also check whether these files live inside an app bundle's Resources folder.)
const PACKAGED = app.isPackaged || __dirname.startsWith(process.resourcesPath + path.sep);

// Small Macs (8–12 GB): the window draws on the processor, not the graphics chip. The image models use nearly all
// of the chip's memory; under that pressure macOS reset the window's drawing process and the window was left
// showing one texture smeared over everything ("the screen went blank", Dec 2026). The window is simple enough
// that the processor draws it just as fast. PROTOART_GPU_UI=1 turns the chip back on.
// Only the window's drawing moves to the processor, not WebGL: turning the whole chip off
// (disableHardwareAcceleration) also took WebGL 2 away, and 🎚 Adjust, the Chain's Adjust and Detail Extractor
// steps, the puppet warp and the 3-D view said "This Mac's graphics don't support WebGL 2" (Dec 2026). WebGL keeps
// the chip; if the chip's drawing process is reset, only that canvas is lost (Adjust reopens it), not the window.
// SwiftShader (WebGL on the processor) stays allowed as the fallback when the chip can't be used; the window only
// shows the app's own pages, never other websites.
const SMALL_MAC = require("os").totalmem() <= 12.5 * 1024 ** 3;
if (SMALL_MAC && process.env.PROTOART_GPU_UI !== "1") {
  app.commandLine.appendSwitch("disable-gpu-compositing");
  app.commandLine.appendSwitch("disable-gpu-rasterization");
}
app.commandLine.appendSwitch("enable-unsafe-swiftshader");
const BACKEND = PACKAGED
  ? path.join(process.resourcesPath, "backend", "bee_backend.py")
  : path.join(ROOT, "backend", "bee_backend.py");
// 🖥 one codebase, two editions: Protoart Studio Mac (Apple Silicon) and Protoart Studio PC (Windows, NVIDIA)
const IS_WIN = process.platform === "win32";
const EDITION = process.platform === "darwin" ? "mac" : "pc";
const EDITION_NAME = EDITION === "mac" ? "Protoart Studio Mac" : "Protoart Studio PC";
const VENV_PY = PACKAGED
  ? (IS_WIN ? path.join(process.resourcesPath, "python", "python.exe") : path.join(process.resourcesPath, "python", "bin", "python3"))
  : (IS_WIN ? path.join(ROOT, "backend", ".venv", "Scripts", "python.exe") : path.join(ROOT, "backend", ".venv", "bin", "python"));

app.setName("Protoart Studio");
// Preferences folder: move the old "BeeStudio" one over once so saved settings survive the rename.
{
  const appData = app.getPath("appData");
  const newDir = path.join(appData, "Protoart Studio");
  const oldDir = path.join(appData, "BeeStudio");
  try {
    if (!fs.existsSync(newDir) && fs.existsSync(oldDir)) fs.renameSync(oldDir, newDir);
  } catch (err) {
    console.error("couldn't move preferences folder", err);
  }
  app.setPath("userData", newDir);
}

let win = null;
let backend = null;
let jobsInQueue = 0; // from the backend's "queue" messages; dev auto-restart waits until this is 0
let stderrTail = "";
let quitting = false;

// The app was replaced on disk while it was open (a new version dragged into Applications): its engine then starts
// from a half-copied or newer Python ("No module named 'types'"), and the fix is to quit and open it again.
function appReplaced() {
  if (!PACKAGED) return false;
  try {
    const plist = fs.readFileSync(path.join(process.resourcesPath, "..", "Info.plist"), "utf8");
    const m = plist.match(/<key>CFBundleShortVersionString<\/key>\s*<string>([^<]+)<\/string>/);
    return !m || m[1] !== app.getVersion();
  } catch {
    return true;  // (Info.plist gone mid-copy)
  }
}

let phone = null;  // 📱 the phone remote's server (phone_server.js), made below
function send(channel, payload) {
  if (win && !win.isDestroyed()) win.webContents.send(channel, payload);
}

function startBackend() {
  if (PACKAGED && !fs.existsSync(VENV_PY)) {
    // never fall back to some other Python on this Mac: the app's own one is missing, so say so
    send("backend:exit", { code: -1, tail: `The app's built-in Python is missing (${VENV_PY}). Reinstall Protoart Studio.` });
    return;
  }
  const python = fs.existsSync(VENV_PY) ? VENV_PY : (IS_WIN ? "python" : "python3");
  const env = { ...process.env, PYTORCH_ENABLE_MPS_FALLBACK: "1", PYTHONUNBUFFERED: "1", PYTHONNOUSERSITE: "1",
                PROTOART_EDITION: EDITION, PYTHONIOENCODING: "utf-8" };  // (Windows: the backend's emoji in UTF-8, not cp1252)
  delete env.PYTHONHOME; // never let another Python install's settings leak in
  delete env.PYTHONPATH;
  if (PACKAGED) {
    env.PYTHONDONTWRITEBYTECODE = "1"; // the app bundle stays untouched (it's read-only and signed)
    // Apps opened from Finder get a minimal PATH; add the usual places for command-line tools
    if (!IS_WIN) env.PATH = ["/opt/homebrew/bin", "/usr/local/bin", env.PATH || "/usr/bin:/bin:/usr/sbin:/sbin"].join(":");
  }
  // detached: the engine leads its own process group, so stopping it also stops its helper processes (the fast engine,
  // MiniMax, MOSS), even one that Pause has frozen; a frozen helper never notices the app closing on its own
  // (Windows: no process groups; windowsHide keeps a console window from opening, and Force stop uses taskkill /T)
  const proc = spawn(python, [BACKEND], { cwd: path.dirname(BACKEND), env, detached: !IS_WIN, windowsHide: true });
  proc.expectedExit = false;
  backend = proc;

  let buf = "";
  proc.stdout.on("data", (chunk) => {
    if (proc !== backend) return; // output from an old process that's shutting down
    buf += chunk.toString("utf8");
    const lines = buf.split("\n");
    buf = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      try {
        const msg = JSON.parse(line);
        if (msg && msg.type === "queue" && Array.isArray(msg.jobs)) jobsInQueue = msg.jobs.length;
        if (phone && phone.fromEngine(msg)) continue;  // 📱 a reply for the phone remote
        send("backend:msg", msg);
      } catch {
        send("backend:log", line);
      }
    }
  });
  proc.stderr.on("data", (chunk) => {
    const s = chunk.toString("utf8");
    if (proc === backend) stderrTail = (stderrTail + s).slice(-2000);
    send("backend:log", s);
  });
  proc.on("close", (code, signal) => {
    if (proc === backend) { backend = null; jobsInQueue = 0; } // only clear it if it's still the current process
    if (!quitting && !proc.expectedExit) {
      const why = signal ? `(ended by signal ${signal})` : `(exit code ${code})`;
      console.error("backend stopped unexpectedly", why);
      send("backend:exit", { code, signal: signal || null, tail: stderrTail + "\n" + why, replaced: appReplaced() });
    }
  });
  proc.on("error", (err) => send("backend:exit", { code: -1, tail: String(err) }));
}

// Stop a backend process right away (used by Force stop / restart). SIGKILL if it doesn't exit quickly.
function signalEngine(proc, sig) {
  if (IS_WIN) {  // 🖥 the engine and every process it started (/T), at once (/F): Windows has no SIGTERM to send
    try { spawn("taskkill", ["/pid", String(proc.pid), "/T", "/F"], { windowsHide: true }); } catch { try { proc.kill(); } catch {} }
    return;
  }
  // the engine and every helper process it started (its process group); paused (frozen) ones are woken first so
  // they can end
  try { process.kill(-proc.pid, "SIGCONT"); } catch {}
  try { process.kill(-proc.pid, sig); } catch { try { proc.kill(sig); } catch {} }
}
function stopBackend() {
  const proc = backend;
  if (!proc) return;
  proc.expectedExit = true;
  backend = null;
  signalEngine(proc, "SIGTERM");
  setTimeout(() => signalEngine(proc, "SIGKILL"), 2000); // anything still there (a no-op once they've all ended)
}

// Window size/position is remembered between launches.
const BOUNDS_FILE = () => path.join(app.getPath("userData"), "window.json");
function loadBounds() {
  try {
    return JSON.parse(fs.readFileSync(BOUNDS_FILE(), "utf8"));
  } catch {
    return {};
  }
}
function saveBounds() {
  if (!win || win.isDestroyed()) return;
  try {
    fs.writeFileSync(BOUNDS_FILE(), JSON.stringify({ ...win.getNormalBounds(), maximized: win.isMaximized() }));
  } catch {}
}

// Saved window position only if it's still on a connected screen (a display that was unplugged, or a
// position saved mid-crash, would otherwise open the window where it can't be seen).
function visibleBounds(b) {
  const { screen } = require("electron");
  if (!Number.isFinite(b.x) || !Number.isFinite(b.y)) return { width: b.width, height: b.height, maximized: b.maximized };
  const w = Math.max(720, b.width || 1320), h = Math.max(520, b.height || 880);
  const onScreen = screen.getAllDisplays().some(({ workArea: a }) =>
    b.x + 80 > a.x && b.x + 80 < a.x + a.width && b.y + 20 >= a.y && b.y + 20 < a.y + a.height);
  return onScreen ? { ...b, width: w, height: h } : { width: Math.min(w, 1320), height: Math.min(h, 880), maximized: b.maximized };
}

function createWindow() {
  let b = {};
  try { b = visibleBounds(loadBounds()); } catch (err) { console.error("window position", err); }
  win = new BrowserWindow({
    title: EDITION_NAME,  // 🖥 Protoart Studio Mac / Protoart Studio PC
    width: b.width || 1320,
    height: b.height || 880,
    x: b.x,
    y: b.y,
    minWidth: 720,
    minHeight: 520,
    resizable: true,
    maximizable: true,
    fullscreenable: true,
    title: "Protoart Studio",
    icon: path.join(__dirname, "build", "icon.png"),
    backgroundColor: "#15161a",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      devTools: !PACKAGED,  // the installed app has no developer tools (no menu item, no shortcut)
    },
  });
  if (b.maximized) win.maximize();
  // always bring the window to the front when the app starts (started from Terminal it may open behind it)
  win.once("ready-to-show", () => { win.show(); win.focus(); if (process.platform === "darwin") app.focus({ steal: true }); });
  let t = null;
  const later = () => { clearTimeout(t); t = setTimeout(saveBounds, 400); };
  win.on("resize", later);
  win.on("move", later);
  win.on("close", saveBounds);
  win.loadFile(path.join(__dirname, "renderer", "index.html"));
  // Open external links in the browser, never inside the app window.
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https:\/\//.test(url)) shell.openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (e) => e.preventDefault());
  // If the page's process or the drawing process is stopped (memory pressure), bring the window back by itself
  // instead of leaving it blank; the engine keeps running, so jobs aren't lost.
  win.webContents.on("render-process-gone", (_e, d) => {
    console.error("window process gone:", d && d.reason);
    windowLog("window process gone", d);
    if (d && d.reason !== "clean-exit") setTimeout(() => { if (win && !win.isDestroyed()) win.webContents.reload(); }, 800);
  });
  win.on("unresponsive", () => { console.error("window not responding"); windowLog("window not responding"); });
  win.on("responsive", () => windowLog("window responding again"));
  // Right-click in a text box (prompts, names, search boxes): the usual Cut / Copy / Paste / Select All, with
  // spelling suggestions. Elsewhere the page shows its own menus (pictures, models, LoRAs, folders, the queue).
  win.webContents.on("context-menu", (_e, params) => {
    if (!params.isEditable && !(params.selectionText || "").trim()) return;
    const f = params.editFlags || {};
    const items = [];
    for (const w of (params.dictionarySuggestions || []).slice(0, 5))
      items.push({ label: w, click: () => win.webContents.replaceMisspelling(w) });
    if (params.misspelledWord) {
      if (!items.length) items.push({ label: "No spelling suggestions", enabled: false });
      items.push({ label: "Learn Spelling", click: () => win.webContents.session.addWordToSpellCheckerDictionary(params.misspelledWord) });
      items.push({ type: "separator" });
    }
    if (params.isEditable) items.push({ label: "Undo", click: () => win.webContents.send("menu:action", "undo") },
                                      { label: "Redo", click: () => win.webContents.send("menu:action", "redo") }, { type: "separator" },
                                      { role: "cut", enabled: !!f.canCut });
    items.push({ role: "copy", enabled: !!f.canCopy });
    if (params.isEditable) items.push({ role: "paste", enabled: !!f.canPaste }, { type: "separator" }, { role: "selectAll" });
    Menu.buildFromTemplate(items).popup({ window: win });
  });
}

// ---------------------------------------------------------------------------------------------------
// IPC: the page's only way to reach the Mac. Every handler checks that the call comes from the app's
// own page, and limits what it may touch (security audit M1).
const RENDERER_INDEX = path.join(__dirname, "renderer", "index.html");
const DATA_HOME = process.env.PROTOART_HOME || process.env.BEESTUDIO_HOME ||
  (fs.existsSync(path.join(app.getPath("home"), ".protoartstudio")) || !fs.existsSync(path.join(app.getPath("home"), ".beestudio"))
    ? path.join(app.getPath("home"), ".protoartstudio") : path.join(app.getPath("home"), ".beestudio"));
const EDITS_DIR = path.join(DATA_HOME, "edits");
const IMAGE_EXT = new Set([".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"]);
// macOS treats these folders as apps or packages: "opening" one would run it
const BUNDLE_RE = /\.(app|bundle|framework|plugin|kext|pkg|mpkg|prefpane|appex|xpc|command|tool|workflow)$/i;

function fromOurPage(e) {
  try {
    const u = new URL(e.senderFrame.url);
    return u.protocol === "file:" && path.resolve(decodeURIComponent(u.pathname)) === RENDERER_INDEX;
  } catch {
    return false;
  }
}
function handle(channel, fn) {
  ipcMain.handle(channel, (e, ...args) => {
    if (!fromOurPage(e)) throw new Error(`refused: ${channel} from an unexpected page`);
    return fn(e, ...args);
  });
}
function realInside(p, dir) {
  try {
    const real = fs.realpathSync(p);
    const base = fs.realpathSync(dir);
    return real === base || real.startsWith(base + path.sep);
  } catch {
    return false;
  }
}

// ------------------------------------------------------------------------------------------- 🎁 updates
// Only when the person asks (Settings → Updates → Check now) or has said yes to the daily check. Asks GitHub for the
// latest release of this project and nothing else: no ids, no stats. The installer is checked against the .sha256 file
// published beside it, then the app copies itself over (when it can write there) and opens again.
const UPDATE_REPO = "theprotoart/protoart-studio";
const UPDATE_DIR = path.join(DATA_HOME, "updates");
function verNum(v) { return String(v || "").replace(/^v/, "").split(".").map((x) => parseInt(x, 10) || 0); }
function newer(a, b) {  // a newer than b
  const x = verNum(a), y = verNum(b);
  for (let i = 0; i < Math.max(x.length, y.length); i++) { if ((x[i] || 0) !== (y[i] || 0)) return (x[i] || 0) > (y[i] || 0); }
  return false;
}
let updateInfo = null;
function updateKey() {  // 🔏 the public half of the release signing key (packaging/release_key.js), when there is one
  try { return require("crypto").createPublicKey(fs.readFileSync(path.join(__dirname, "update_key.pub"))); } catch { return null; }
}
function updateMessage(name, sha) {  // the same text packaging/release_key.js signs
  return Buffer.from(`protoart-studio-update\n${path.basename(name)}\n${String(sha).toLowerCase()}\n`, "utf8");
}
handle("update:check", async () => {
  const r = await fetch(`https://api.github.com/repos/${UPDATE_REPO}/releases/latest`,
    { headers: { "User-Agent": "ProtoartStudio", Accept: "application/vnd.github+json" } });
  if (!r.ok) throw new Error(`GitHub answered ${r.status}`);
  const j = await r.json();
  const tag = String(j.tag_name || "").replace(/^v/, "");
  // 🖥 each edition looks for its own installer in the release: the Mac's .dmg, the PC's Protoart-Studio-PC-*.zip
  const dmg = (j.assets || []).find((x) => (EDITION === "mac" ? /\.dmg$/i : /^Protoart-Studio-PC-.*\.zip$/i).test(x.name));
  const sum = dmg && (j.assets || []).find((x) => x.name === dmg.name + ".sha256");
  const sig = dmg && (j.assets || []).find((x) => x.name === dmg.name + ".sig");
  updateInfo = { version: tag, current: app.getVersion(), newer: newer(tag, app.getVersion()), name: j.name || tag,
                 notes: String(j.body || "").slice(0, 6000), url: j.html_url, published: j.published_at,
                 dmg: dmg ? { name: dmg.name, url: dmg.browser_download_url, size: dmg.size } : null,
                 sha: sum ? sum.browser_download_url : null, sig: sig ? sig.browser_download_url : null };
  return updateInfo;
});
handle("update:download", async (e) => {
  const u = updateInfo;
  if (!u || !u.newer || !u.dmg) throw new Error("Check for updates first.");
  if (!/^https:\/\/github\.com\//.test(u.dmg.url)) throw new Error("Unexpected download address.");
  fs.mkdirSync(UPDATE_DIR, { recursive: true });
  const dest = path.join(UPDATE_DIR, path.basename(u.dmg.name));
  const want = u.sha ? (await (await fetch(u.sha, { headers: { "User-Agent": "ProtoartStudio" } })).text()).trim().split(/\s+/)[0].toLowerCase() : "";
  if (!/^[0-9a-f]{64}$/.test(want)) throw new Error("The release has no checksum file, so it can't be checked: download it from the release page instead.");
  // 🔏 signed by Protoart Studio's own key (built into this app): a release someone else put on the page is refused
  const pub = updateKey();
  if (pub) {
    if (!u.sig || !/^https:\/\/github\.com\//.test(u.sig)) throw new Error("This update isn't signed, so it wasn't downloaded (it may not be from Protoart Studio). Get it from the release page instead.");
    const sigTxt = (await (await fetch(u.sig, { headers: { "User-Agent": "ProtoartStudio" } })).text()).trim();
    let ok = false;
    try { ok = require("crypto").verify(null, updateMessage(u.dmg.name, want), pub, Buffer.from(sigTxt, "base64")); } catch {}
    if (!ok) throw new Error("This update's signature doesn't match Protoart Studio's, so it wasn't downloaded (it may not be from Protoart Studio).");
  }
  const crypto = require("crypto");
  const hashOf = (f) => new Promise((ok, bad) => { const h = crypto.createHash("sha256"); fs.createReadStream(f).on("data", (d) => h.update(d)).on("end", () => ok(h.digest("hex"))).on("error", bad); });
  if (fs.existsSync(dest) && (await hashOf(dest)) === want) return { path: dest, verified: true };
  const total0 = u.dmg.size || 0;
  try {  // room for it first (a full drive used to leave "Downloading…" stuck forever)
    const st = fs.statfsSync(UPDATE_DIR);
    const free = st.bavail * st.bsize;
    if (total0 && free < total0 * 1.1 + 200e6)
      throw new Error(`Not enough space on your Mac for the update: it needs about ${(total0 / 1e9 + 0.3).toFixed(1)} GB free. Free some space (empty the Bin), then press Download again.`);
  } catch (err) { if (/Not enough space/.test(err.message)) throw err; }
  const ctl = new AbortController();
  let stall = setTimeout(() => ctl.abort(), 60000);  // nothing arriving for a minute: stop (a stalled connection)
  const tmp = dest + ".part";
  let out = null;
  try {
    const r = await fetch(u.dmg.url, { headers: { "User-Agent": "ProtoartStudio" }, signal: ctl.signal });
    if (!r.ok || !r.body) throw new Error(`The download didn't start (${r.status}).`);
    const total = Number(r.headers.get("content-length")) || total0;
    out = fs.createWriteStream(tmp);
    let writeErr = null;
    out.on("error", (err) => { writeErr = err; ctl.abort(); });
    let got = 0, last = 0;
    for await (const chunk of r.body) {
      clearTimeout(stall); stall = setTimeout(() => ctl.abort(), 60000);
      if (writeErr) throw writeErr;
      got += chunk.length;
      if (!out.write(chunk)) await new Promise((ok, bad) => { out.once("drain", ok); out.once("error", bad); });
      if (Date.now() - last > 400) { last = Date.now(); e.sender.send("update:progress", { got, total }); }
    }
    await new Promise((ok, bad) => { out.once("error", bad); out.end(ok); });
    if (writeErr) throw writeErr;
  } catch (err) {
    try { if (out) out.destroy(); } catch {}
    fs.rmSync(tmp, { force: true });
    if (err && (err.code === "ENOSPC" || /ENOSPC|no space/i.test(String(err.message))))
      throw new Error("Your Mac ran out of space while downloading the update. Free some space (empty the Bin), then press Download again.");
    if (err && (err.name === "AbortError" || /abort/i.test(String(err.message))))
      throw new Error("The download stopped (nothing arrived for a minute). Check the internet connection, then press Download again.");
    throw err;
  } finally {
    clearTimeout(stall);
  }
  if ((await hashOf(tmp)) !== want) { fs.rmSync(tmp, { force: true }); throw new Error("The download didn't match its checksum, so it was thrown away. Try again."); }
  fs.renameSync(tmp, dest);
  e.sender.send("update:progress", { got: total, total });
  return { path: dest, verified: true };
});
function appBundle() {  // /Applications/Protoart Studio.app (when running from an app bundle)
  const p = path.resolve(process.resourcesPath, "..", "..");
  return PACKAGED && p.endsWith(".app") ? p : null;
}
handle("update:install", async (_e, dmgPath) => {
  if (IS_WIN) {  // 🖥 PC: the new version's .zip is shown in its folder (unzip it over the old one); no in-place swap yet
    const zip = path.resolve(String(dmgPath || ""));
    if (!realInside(zip, UPDATE_DIR) || !/\.zip$/i.test(zip)) throw new Error("Not a downloaded update.");
    shell.showItemInFolder(zip);
    return { manual: true, reason: "pc" };
  }
  const dmg = path.resolve(String(dmgPath || ""));
  if (!realInside(dmg, UPDATE_DIR) || !/\.dmg$/i.test(dmg)) throw new Error("Not a downloaded update.");
  const target = appBundle();
  let writable = false;
  try { if (target) { fs.accessSync(path.dirname(target), fs.constants.W_OK); fs.accessSync(target, fs.constants.W_OK); writable = true; } } catch {}
  if (!target || !writable) {  // can't replace it ourselves (running from the DMG, or no permission): open the installer
    await shell.openPath(dmg);
    return { manual: true, reason: !target ? "not-installed" : "no-permission" };
  }
  // 1 · while this app is still open (it shows "Installing…"): copy the new app out of the DMG next to the old one. This is
  // the slow part (a minute or more); doing it before quitting means the app can't be reopened half-way through it,
  // which left people on the old version (they reopened it while the copy was still running, so the swap's `open`
  // just brought the old one forward).
  const q = (x) => "'" + String(x).replace(/'/g, "'\\''") + "'";
  const mnt = path.join(UPDATE_DIR, "mnt"), next = target + ".updating", log = path.join(UPDATE_DIR, "install.log");
  const prep = [
    "#!/bin/bash", "set -e",
    `mkdir -p ${q(mnt)}; hdiutil detach ${q(mnt)} -force >/dev/null 2>&1 || true`,
    `trap 'hdiutil detach ${q(mnt)} -force >/dev/null 2>&1 || true' EXIT`,
    `hdiutil attach -nobrowse -readonly -noautoopen -mountpoint ${q(mnt)} ${q(dmg)} >/dev/null`,
    `NEW="$(find ${q(mnt)} -maxdepth 1 -name '*.app' | head -1)"`,
    `[ -n "$NEW" ] || { echo "no app in the update"; exit 3; }`,
    `rm -rf ${q(next)}`,
    `ditto "$NEW" ${q(next)}`,
    `xattr -dr com.apple.quarantine ${q(next)} 2>/dev/null || true`,
    `[ -x ${q(path.join(next, "Contents", "MacOS"))} ] || [ -d ${q(path.join(next, "Contents", "MacOS"))} ]`,
  ].join("\n");
  const prepSh = path.join(UPDATE_DIR, "prepare.sh");
  fs.writeFileSync(prepSh, prep, { mode: 0o700 });
  const code = await new Promise((done) => {
    const out = fs.openSync(log, "w");
    const c = spawn("/bin/bash", [prepSh], { stdio: ["ignore", out, out] });
    c.on("exit", (n) => done(n)); c.on("error", () => done(-1));
  });
  if (code !== 0) {  // couldn't copy it (no permission, a damaged download…): nothing has changed; the installer opens instead
    try { fs.rmSync(next, { recursive: true, force: true }); } catch {}
    let said = "";
    try { said = fs.readFileSync(log, "utf8"); } catch {}
    // the real reason (it's also in install.log): a full drive and a damaged download aren't permission problems
    const reason = /No space left|ENOSPC/i.test(said) ? "disk-full"
      : code === 3 || /no app in the update|image not recognized|corrupt|checksum|attach failed/i.test(said) ? "damaged"
      : "no-permission";
    if (reason === "damaged") { try { fs.rmSync(dmg, { force: true }); } catch {} return { manual: true, reason }; }
    if (reason !== "disk-full") await shell.openPath(dmg);
    return { manual: true, reason };
  }
  // 2 · a tiny script that waits for this app to close, swaps the folders (instant) and opens the new app
  const script = [
    "#!/bin/bash",
    `while kill -0 ${process.pid} 2>/dev/null; do sleep 0.2; done`,
    `rm -rf ${q(target + ".old")}`,
    // if putting the new one in place fails, the old one goes back (the app is never left missing)
    `if mv ${q(target)} ${q(target + ".old")}; then`,
    `  if mv ${q(next)} ${q(target)}; then rm -rf ${q(target + ".old")}; echo "updated"; else mv ${q(target + ".old")} ${q(target)}; echo "swap failed"; fi`,
    `else echo "couldn't move the old app"; fi`,
    `open ${q(target)}`,
  ].join("\n");
  const sh = path.join(UPDATE_DIR, "install.sh");
  fs.writeFileSync(sh, script, { mode: 0o700 });
  const child = spawn("/bin/bash", [sh], { detached: true, stdio: ["ignore", fs.openSync(log, "a"), fs.openSync(log, "a")] });
  child.unref();
  setTimeout(() => { stopBackend(); app.quit(); }, 300);
  return { installing: true };
});
handle("update:openPage", () => updateInfo && /^https:\/\/github\.com\//.test(updateInfo.url) ? shell.openExternal(updateInfo.url) : null);

handle("backend:send", (_e, msg) => {
  if (!backend || !msg || typeof msg !== "object") return false;
  backend.stdin.write(JSON.stringify(msg) + "\n");
  return true;
});
// 📱 Phone remote (Settings): a page for your phone on this computer's Wi-Fi address, behind a pairing code
const { createPhoneServer } = require("./phone_server");
phone = createPhoneServer({
  pageFile: path.join(__dirname, "renderer", "phone", "phone.html"),
  uploadDir: path.join(DATA_HOME, "phone"),
  sendToEngine: (msg) => { if (!backend) return false; backend.stdin.write(JSON.stringify(msg) + "\n"); return true; },
});
handle("phone:start", () => phone.start());
handle("phone:stop", () => phone.stop());
handle("phone:status", () => phone.status());
handle("backend:restart", () => {
  stopBackend();
  stderrTail = "";
  jobsInQueue = 0;
  startBackend();
  return true;
});
// Tools -> Force quit: stop the engine at once (no waiting for the current step) and close the app.
handle("app:forceQuit", () => {
  quitting = true;
  const proc = backend;
  backend = null;
  if (proc) signalEngine(proc, "SIGKILL");
  saveBounds();
  setTimeout(() => app.exit(0), 50);
  return true;
});
// Open a picture in an outside image editor (PhotoCraft by default): only the working copies the app
// made in ~/.protoartstudio/edits, and only an app given by name. macOS: `open -a <App> <file>`.
handle("editor:open", (_e, file, appName) => new Promise((resolve) => {
  if (typeof file !== "string" || !path.isAbsolute(file) || !fs.existsSync(file)) return resolve({ ok: false, error: "missing file" });
  if (!realInside(file, EDITS_DIR) || !IMAGE_EXT.has(path.extname(file).toLowerCase())) {
    return resolve({ ok: false, error: "only pictures prepared for editing can be opened" });
  }
  const name = typeof appName === "string" && appName.trim() ? appName.trim() : "PhotoCraft";
  if (name !== "(default app)" && !/^[\w .+'()&-]{1,64}$/.test(name)) return resolve({ ok: false, error: "not a valid app name" });
  if (process.platform !== "darwin") {
    shell.openPath(file).then((err) => resolve(err ? { ok: false, error: err } : { ok: true }));
    return;
  }
  const args = name === "(default app)" ? [file] : ["-a", name, file];
  const p = spawn("open", args);
  let err = "";
  p.stderr.on("data", (d) => { err += d.toString(); });
  p.on("close", (code) => resolve(code === 0 ? { ok: true } : { ok: false, notInstalled: /Unable to find application/i.test(err), error: err.trim() }));
  p.on("error", (e) => resolve({ ok: false, error: String(e) }));
}));
handle("shell:openExternal", (_e, url) => {
  if (typeof url === "string" && /^https:\/\//.test(url)) shell.openExternal(url);
});
handle("window:reset", () => {
  try { fs.unlinkSync(BOUNDS_FILE()); } catch {}
  if (win && !win.isDestroyed()) {
    if (win.isMaximized()) win.unmaximize();
    win.setSize(1320, 880);
    win.center();
  }
  return true;
});
// Reveal in Finder only selects the item; it never opens or runs it.
// A picture's details / the Library's right-click menu: "Save picture as…" (a copy where you choose) and "Copy picture".
function pictureFile(p) {
  if (typeof p !== "string" || !path.isAbsolute(p) || !IMAGE_EXT.has(path.extname(p).toLowerCase())) return null;
  try { return fs.statSync(p).isFile() ? p : null; } catch { return null; }
}
handle("image:saveAs", async (_e, p) => {
  const src = pictureFile(p);
  if (!src) return { ok: false, msg: "That picture wasn't found." };
  const res = await dialog.showSaveDialog(win, {
    title: "Save a copy of this picture",
    defaultPath: path.join(app.getPath("downloads"), path.basename(src)),
    buttonLabel: "Save",
    filters: [{ name: "Picture", extensions: [path.extname(src).slice(1).toLowerCase()] }],
  });
  if (res.canceled || !res.filePath) return { ok: false, canceled: true };
  if (path.resolve(res.filePath) === path.resolve(src)) return { ok: true, path: src };
  await fs.promises.copyFile(src, res.filePath);
  return { ok: true, path: res.filePath };
});
// 🧊 Make 3D: "Save .ply…" (a copy of a 3D splat file where you choose; only .ply files are copied)
handle("splat:saveAs", async (_e, p) => {
  let src = null;
  try { src = typeof p === "string" && path.isAbsolute(p) && path.extname(p).toLowerCase() === ".ply" && fs.statSync(p).isFile() ? p : null; } catch {}
  if (!src) return { ok: false, msg: "That 3D file wasn't found." };
  const res = await dialog.showSaveDialog(win, {
    title: "Save the 3D splat (.ply)",
    defaultPath: path.join(app.getPath("downloads"), path.basename(src)),
    buttonLabel: "Save",
    filters: [{ name: "3D Gaussian splat", extensions: ["ply"] }],
  });
  if (res.canceled || !res.filePath) return { ok: false, canceled: true };
  if (path.resolve(res.filePath) === path.resolve(src)) return { ok: true, path: src };
  await fs.promises.copyFile(src, res.filePath);
  return { ok: true, path: res.filePath };
});
// 🎬 "Save video as…" in a chosen format (Settings → Video format; like Draw Things' Video Export Format): macOS's own
// exporter (AVFoundation's export presets, through /usr/bin/avconvert, or the same presets from a JavaScript for
// Automation script if avconvert isn't there). H.264 from an .mp4 that already is H.264 is a straight copy. The clip's
// sound (.wav, made beside it) is copied next to the saved video with the same name.
const VIDEO_FORMATS = {
  h264: { ext: "mp4", preset: "PresetHighestQuality", jxa: "AVAssetExportPresetHighestQuality", type: "public.mpeg-4", name: "H.264 video" },
  hevc: { ext: "mov", preset: "PresetHEVCHighestQuality", jxa: "AVAssetExportPresetHEVCHighestQuality", type: "com.apple.quicktime-movie", name: "HEVC video" },
  prores422: { ext: "mov", preset: "PresetAppleProRes422LPCM", jxa: "AVAssetExportPresetAppleProRes422LPCM", type: "com.apple.quicktime-movie", name: "ProRes 422 video" },
  prores4444: { ext: "mov", preset: "PresetAppleProRes4444LPCM", jxa: "AVAssetExportPresetAppleProRes4444LPCM", type: "com.apple.quicktime-movie", name: "ProRes 4444 video" },
};
function runTool(cmd, args) {
  return new Promise((resolve) => {
    let err = "";
    let p;
    try { p = spawn(cmd, args, { stdio: ["ignore", "ignore", "pipe"] }); } catch (e) { return resolve({ ok: false, msg: String(e.message || e) }); }
    p.stderr.on("data", (d) => { err += d; });
    p.on("error", (e) => resolve({ ok: false, msg: String(e.message || e), missing: e.code === "ENOENT" }));
    p.on("close", (code) => resolve({ ok: code === 0, msg: err.trim().split("\n").pop() || `exit ${code}` }));
  });
}
const JXA_EXPORT = `ObjC.import("AVFoundation");
function run(argv) {
  var asset = $.AVURLAsset.URLAssetWithURLOptions($.NSURL.fileURLWithPath(argv[0]), $());
  var s = $.AVAssetExportSession.exportSessionWithAssetPresetName(asset, argv[2]);
  if (!s || s.isNil()) throw new Error("this Mac can't export that format");
  s.outputURL = $.NSURL.fileURLWithPath(argv[1]);
  s.outputFileType = argv[3];
  s.exportAsynchronouslyWithCompletionHandler(function () {});
  while (s.status < 3) delay(0.2);
  if (s.status !== 3) throw new Error(s.error.isNil() ? "export failed" : ObjC.unwrap(s.error.localizedDescription));
  return "ok";
}`;
handle("video:saveAs", async (_e, p, fmt) => {
  let src = null;
  try { src = typeof p === "string" && path.isAbsolute(p) && [".mp4", ".mov"].includes(path.extname(p).toLowerCase()) && fs.statSync(p).isFile() ? p : null; } catch {}
  if (!src) return { ok: false, msg: "That video wasn't found." };
  const f = VIDEO_FORMATS[fmt] || VIDEO_FORMATS.h264;
  const res = await dialog.showSaveDialog(win, {
    title: `Save the video (${f.name})`,
    defaultPath: path.join(app.getPath("downloads"), path.basename(src, path.extname(src)) + "." + f.ext),
    buttonLabel: "Save",
    filters: [{ name: f.name, extensions: [f.ext] }],
  });
  if (res.canceled || !res.filePath) return { ok: false, canceled: true };
  const out = res.filePath;
  if (path.resolve(out) === path.resolve(src)) return { ok: true, path: src };
  try { if (fs.existsSync(out)) await fs.promises.unlink(out); } catch {}
  let r;
  if (f === VIDEO_FORMATS.h264 && path.extname(src).toLowerCase() === ".mp4") {
    await fs.promises.copyFile(src, out);  // (already H.264: nothing to convert)
    r = { ok: true };
  } else {
    r = await runTool("/usr/bin/avconvert", ["--source", src, "--output", out, "--preset", f.preset, "--replace"]);
    if (!r.ok) {
      const tmp = path.join(require("os").tmpdir(), `protoart-export-${process.pid}.js`);
      await fs.promises.writeFile(tmp, JXA_EXPORT);
      r = await runTool("/usr/bin/osascript", ["-l", "JavaScript", tmp, src, out, f.jxa, f.type]);
      fs.promises.unlink(tmp).catch(() => {});
    }
  }
  if (!r.ok || !fs.existsSync(out)) return { ok: false, msg: `macOS couldn't save it as ${f.name}: ${r.msg || "no file"}` };
  const wav = src.replace(/\.(mp4|mov)$/i, ".wav");
  let sound = null;
  if (fs.existsSync(wav)) {
    sound = out.replace(/\.[^.]+$/, ".wav");
    await fs.promises.copyFile(wav, sound).catch(() => { sound = null; });
  }
  return { ok: true, path: out, sound };
});
handle("image:copy", (_e, p) => {
  const src = pictureFile(p);
  if (!src) return false;
  const { clipboard, nativeImage } = require("electron");
  const img = nativeImage.createFromPath(src);
  if (img.isEmpty()) return false;
  clipboard.writeImage(img);
  return true;
});
handle("shell:showItem", (_e, p) => {
  if (typeof p === "string" && path.isAbsolute(p)) shell.showItemInFolder(p);
});
// Open a folder in Finder: folders only, never an app or package; new folders only inside the app's data folder.
handle("shell:openFolder", (_e, p) => {
  if (typeof p !== "string" || !path.isAbsolute(p)) return "not a folder";
  const target = path.resolve(p);
  if (BUNDLE_RE.test(target)) return "not a folder";
  if (!fs.existsSync(target)) {
    if (!(target === DATA_HOME || target.startsWith(DATA_HOME + path.sep))) return "folder not found";
    fs.mkdirSync(target, { recursive: true });
  }
  try {
    if (!fs.statSync(target).isDirectory() || BUNDLE_RE.test(fs.realpathSync(target))) return "not a folder";
  } catch {
    return "folder not found";
  }
  return shell.openPath(target);
});

// pickFolder(currentPath) -> one folder (image folder); pickFolder({title, defaultPath, multi}) -> list when multi
handle("dialog:pickFolder", async (_e, opts) => {
  const o = typeof opts === "object" && opts ? opts : { defaultPath: opts };
  const res = await dialog.showOpenDialog(win, {
    title: typeof o.title === "string" ? o.title.slice(0, 120) : "Choose where Protoart Studio saves images",
    defaultPath: typeof o.defaultPath === "string" ? o.defaultPath : undefined,
    properties: ["openDirectory", "createDirectory", ...(o.multi ? ["multiSelections"] : [])],
    buttonLabel: typeof o.button === "string" ? o.button.slice(0, 40) : "Use this folder",
  });
  if (res.canceled) return null;
  return o.multi ? res.filePaths : res.filePaths[0];
});
// Tools → Convert: DiffusionBee .tdict files, or folders that hold them, from anywhere on this Mac.
handle("dialog:pickTdict", async () => {
  const res = await dialog.showOpenDialog(win, {
    title: "Choose DiffusionBee files (.tdict) or folders to convert",
    properties: ["openFile", "openDirectory", "multiSelections"],
    filters: [{ name: "DiffusionBee files", extensions: ["tdict"] }],
    buttonLabel: "Choose",
  });
  return res.canceled ? [] : res.filePaths;
});
// Right-click → Reconnect / Locate: find one file again (a model or LoRA that was moved or renamed)
handle("dialog:locateFile", async (_e, opts) => {
  const o = opts && typeof opts === "object" ? opts : {};
  const def = typeof o.defaultPath === "string" && path.isAbsolute(o.defaultPath) ? o.defaultPath : undefined;
  const res = await dialog.showOpenDialog(win, {
    title: typeof o.title === "string" ? o.title.slice(0, 200) : "Find the file",
    defaultPath: def,
    properties: o.folders ? ["openFile", "openDirectory"] : ["openFile"],
    filters: [{ name: "Model files", extensions: ["safetensors", "ckpt", "pt", "bin", "tdict", "gguf"] }],
    buttonLabel: "Use this file",
  });
  return res.canceled ? null : res.filePaths[0] || null;
});
handle("dialog:pickModels", async () => {
  const res = await dialog.showOpenDialog(win, {
    title: "Add base models from your Mac (.safetensors / .ckpt files, or diffusers model folders)",
    properties: ["openFile", "openDirectory", "multiSelections"],
    filters: [{ name: "Model checkpoints", extensions: ["safetensors", "ckpt"] }],
    buttonLabel: "Add",
  });
  return res.canceled ? [] : res.filePaths;
});
// Adjust (Lightroom-style sliders and filters, done on the GPU in the page): the page needs the picture's
// bytes (a file:// image can't be read back from a WebGL canvas), and hands back the finished PNG.
// 🔤 Replace text: the font families installed on this Mac (System Settings' fonts and ones you added with Font
// Book), for the Font list. system_profiler takes a few seconds the first time, so the list is kept for the session.
let fontFamilies = null;
handle("fonts:list", () => {
  if (fontFamilies) return fontFamilies;
  fontFamilies = new Promise((resolve) => {
    if (process.platform !== "darwin") return resolve([]);
    const { execFile } = require("child_process");
    execFile("/usr/sbin/system_profiler", ["SPFontsDataType", "-json", "-detailLevel", "mini"], { maxBuffer: 256 * 1024 * 1024, timeout: 60000 },
      (err, out) => {
        if (err) return resolve([]);
        try {
          const names = new Set();
          for (const f of JSON.parse(out).SPFontsDataType || []) {
            for (const t of f.typefaces || []) {
              const fam = t.family || "";
              if (fam && !fam.startsWith(".") && !/LastResort/i.test(fam)) names.add(fam);
            }
          }
          resolve([...names].sort((a, b) => a.localeCompare(b)));
        } catch { resolve([]); }
      });
  });
  return fontFamilies;
});
handle("image:read", async (_e, p) => {
  if (typeof p !== "string" || !path.isAbsolute(p) || !IMAGE_EXT.has(path.extname(p).toLowerCase())) throw new Error("not a picture");
  const st = await fs.promises.stat(p);
  if (!st.isFile() || st.size > 400 * 1024 * 1024) throw new Error("not a picture");
  return fs.promises.readFile(p);
});
handle("adjust:writeTemp", async (_e, bytes) => {
  if (!(bytes instanceof Uint8Array) || bytes.length < 8 || bytes.length > 1024 * 1024 * 1024) throw new Error("not a picture");
  const PNG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  if (!PNG.every((b, i) => bytes[i] === b)) throw new Error("not a PNG");
  const dir = path.join(DATA_HOME, "adjust");
  await fs.promises.mkdir(dir, { recursive: true });
  const file = path.join(dir, `adjust_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.png`);
  await fs.promises.writeFile(file, bytes);
  return file;
});
handle("dialog:pickEmbeddings", async () => {
  const res = await dialog.showOpenDialog(win, {
    title: "Add embeddings (textual inversions: .safetensors or .pt files)",
    properties: ["openFile", "multiSelections"],
    filters: [{ name: "Embeddings", extensions: ["safetensors", "pt", "bin"] }],
    buttonLabel: "Add",
  });
  return res.canceled ? [] : res.filePaths;
});
// Move pictures to the macOS Trash (Settings -> "Move to Trash"): regular image files only.
handle("shell:trash", async (_e, paths) => {
  const errors = [];
  for (const p of Array.isArray(paths) ? paths.slice(0, 5000) : []) {
    if (typeof p !== "string" || !path.isAbsolute(p)) continue;
    let st;
    try { st = fs.lstatSync(p); } catch { continue; }
    if (!st.isFile() || !IMAGE_EXT.has(path.extname(p).toLowerCase())) {
      errors.push(`${p}: only picture files can be moved to the Trash from here`);
      continue;
    }
    try {
      await shell.trashItem(p);
    } catch (err) {
      errors.push(`${p}: ${err.message}`);
    }
  }
  return errors;
});

// Move one of your own model files (or a diffusers model folder) to the Trash: Models tab → Move to Trash.
const MODEL_EXT = new Set([".safetensors", ".ckpt", ".tdict", ".gguf", ".bin"]);
handle("shell:trashModel", async (_e, p) => {
  if (typeof p !== "string" || !path.isAbsolute(p)) return "Not a file path";
  let st;
  try { st = fs.lstatSync(p); } catch { return "The file isn't there any more"; }
  const ok = st.isFile() ? MODEL_EXT.has(path.extname(p).toLowerCase())
    : st.isDirectory() && fs.existsSync(path.join(p, "model_index.json"));
  if (!ok) return "Only model files (.safetensors, .ckpt…) or model folders can be moved to the Trash from here";
  try {
    await shell.trashItem(p);
    return "";
  } catch (err) {
    return err.message;
  }
});

// Auto-reload while Protoart Studio is being developed: when files in renderer/ change the window
// reloads; when backend .py files change the backend restarts (images in progress finish first
// only if you wait; a restart stops the current job).
function watchForUpdates() {
  let timer = null;
  let backendChanged = false;
  const schedule = (isBackend) => {
    backendChanged = backendChanged || isBackend;
    clearTimeout(timer);
    timer = setTimeout(function fire() {
      if (backendChanged && jobsInQueue > 0) {
        // a job is running: restarting now would stop it, so wait until the queue is empty
        timer = setTimeout(fire, 2000);
        return;
      }
      if (backendChanged) {
        stopBackend();
        stderrTail = "";
        startBackend();
      }
      if (win && !win.isDestroyed()) win.webContents.reloadIgnoringCache();
      backendChanged = false;
    }, 1200);
  };
  const watch = (dir, isBackend, filter) => {
    try {
      fs.watch(dir, { recursive: true }, (_ev, file) => {
        if (file && filter(String(file))) schedule(isBackend);
      });
    } catch (err) {
      console.error("watch failed", dir, err);
    }
  };
  watch(path.join(__dirname, "renderer"), false, (f) => /\.(js|html|css)$/.test(f));
  watch(path.join(ROOT, "backend"), true, (f) => f.endsWith(".py") && !f.includes(".venv") && !f.includes("__pycache__"));
}

// Every web page the app ever creates: no extra windows (links open in the browser, https only),
// no navigation away from the app, no <webview> (security audit L4).
app.on("web-contents-created", (_e, contents) => {
  contents.setWindowOpenHandler(({ url }) => {
    if (/^https:\/\//.test(url)) shell.openExternal(url);
    return { action: "deny" };
  });
  contents.on("will-navigate", (e) => e.preventDefault());
  contents.on("will-attach-webview", (e) => e.preventDefault());
});

// The app's own menu bar. Electron's default one has View → Reload / Force Reload / Toggle Developer Tools, which
// people using the app shouldn't see (a reload throws away the screen's state mid-job). The dev version
// (Start Protoart Studio.command) keeps them for testing.
function setAppMenu() {
  const isMac = process.platform === "darwin";
  const view = [
    { role: "resetZoom", label: "Actual Size" }, { role: "zoomIn" }, { role: "zoomOut" },
    { type: "separator" }, { role: "togglefullscreen" },
  ];
  if (!PACKAGED) view.unshift({ role: "reload" }, { role: "forceReload" }, { role: "toggleDevTools" }, { type: "separator" });
  const template = [
    ...(isMac ? [{ label: app.name, submenu: [
      { role: "about" }, { type: "separator" }, { role: "hide" }, { role: "hideOthers" }, { role: "unhide" },
      { type: "separator" }, { role: "quit" }] }] : []),
    { label: "File", submenu: [isMac ? { role: "close" } : { role: "quit" }] },
    { label: "Edit", submenu: [  // keeps ⌘C / ⌘V / ⌘A / ⌘Z working in the prompt boxes
      // ↶ Undo / Redo go to the page (renderer/text_undo.js keeps each prompt box's history, also through the app's
      // own changes to it: Styles, Enhance, presets); elsewhere it falls back to the page's own undo
      { label: "Undo", accelerator: "CmdOrCtrl+Z", click: () => send("menu:action", "undo") },
      { label: "Redo", accelerator: "Shift+CmdOrCtrl+Z", click: () => send("menu:action", "redo") },
      { type: "separator" }, { role: "cut" }, { role: "copy" }, { role: "paste" },
      { role: "pasteAndMatchStyle" }, { role: "delete" }, { role: "selectAll" }] },
    { label: "View", submenu: view },
    { label: "Window", submenu: [{ role: "minimize" }, { role: "zoom" }, ...(isMac ? [{ type: "separator" }, { role: "front" }] : [{ role: "close" }])] },
    { role: "help", submenu: [  // the app's own pages and the YouTube tutorials
      { label: "Getting Started", click: () => send("menu:action", "start") },
      { label: "Video Tutorials", submenu: [
        { label: "Part 1 · The Create Page", click: () => shell.openExternal("https://www.youtube.com/watch?v=rqVMhQy5Jf4") },
        { label: "Part 2 · Image to Image", click: () => shell.openExternal("https://www.youtube.com/watch?v=nylugZEY3oM") },
        { label: "Part 3 · The Tools Window", click: () => shell.openExternal("https://www.youtube.com/watch?v=7hDtAgGweO4") },
        { type: "separator" },
        { label: "All Videos on YouTube", click: () => shell.openExternal("https://www.youtube.com/@theprotoart") }] },
      { label: "What's New", click: () => send("menu:action", "whatsnew") },
      { label: "Keyboard Shortcuts", click: () => send("menu:action", "shortcuts") },
      { type: "separator" },
      { label: "Protoart on YouTube", click: () => shell.openExternal("https://www.youtube.com/@theprotoart") },
      { label: "Join the Discord", click: () => send("menu:action", "discord") },
      { label: "Report a Problem", click: () => send("menu:action", "issues") },
      { type: "separator" },
      { label: "☕ Buy Me a Coffee…", click: () => shell.openExternal("https://www.buymeacoffee.com/theprotoarb") },
      { label: "💙 Donate with PayPal…", click: () => shell.openExternal("https://www.paypal.com/qrcodes/p2pqrc/UUTNQRKN2MEU8") }] },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

app.whenReady().then(() => {
  windowLog("app started", { smallMac: SMALL_MAC, gpu: (() => { try { const g = app.getGPUFeatureStatus(); return g.gpu_compositing + ", webgl2 " + g.webgl2; } catch (e) { return "?"; } })() });
  setAppMenu();
  // No camera, microphone, location, notifications…: the app never needs them (security audit L2).
  // Writing to the clipboard (Backend log -> Copy all) is the one thing the page may do.
  const { session } = require("electron");
  const allowed = new Set(["clipboard-sanitized-write"]);
  session.defaultSession.setPermissionRequestHandler((_wc, permission, cb) => cb(allowed.has(permission)));
  session.defaultSession.setPermissionCheckHandler((_wc, permission) => allowed.has(permission));
  const icon = path.join(__dirname, "build", "icon.png");
  if (process.platform === "darwin" && app.dock && fs.existsSync(icon)) app.dock.setIcon(icon);
  // the window first, so something always appears even if the engine can't start
  try { createWindow(); } catch (err) { console.error("couldn't open the window", err); }
  try { startBackend(); } catch (err) {
    console.error("couldn't start the engine", err);
    send("backend:exit", { code: -1, tail: String(err) });
  }
  if (!PACKAGED) watchForUpdates();
});
// 🖥 What happened to the window's processes, with the Mac's free memory at the time: ~/.protoartstudio/logs/window.log
// (a blank window can be looked into afterwards; nothing personal is written)
function windowLog(what, d) {
  try {
    const free = Math.round(require("os").freemem() / 2 ** 20);
    const line = `${new Date().toISOString()} ${what}` + (d ? ` ${JSON.stringify(d)}` : "") + ` free=${free}MB\n`;
    fs.mkdirSync(path.join(DATA_HOME, "logs"), { recursive: true });
    fs.appendFileSync(path.join(DATA_HOME, "logs", "window.log"), line);
  } catch (err) { /* (a log must never stop the app) */ }
}
app.on("child-process-gone", (_e, d) => {  // the drawing (GPU) process stopped: repaint, then reload if needed
  windowLog("process gone", d);
  if (!d || d.type !== "GPU" || !win || win.isDestroyed()) return;
  console.error("drawing process gone:", d.reason);
  win.webContents.invalidate();
  setTimeout(() => { if (win && !win.isDestroyed()) win.webContents.reload(); }, 1500);
});
app.on("before-quit", () => {
  if (phone) phone.stop();  // (📱 the phone remote stops with the app)
  quitting = true;
  stopBackend();
});
app.on("window-all-closed", () => app.quit());
// Dock icon clicked with no window open (macOS): open one again.
app.on("activate", () => { if (!win || win.isDestroyed()) createWindow(); });
process.on("uncaughtException", (err) => console.error("Protoart Studio main process error:", err));
