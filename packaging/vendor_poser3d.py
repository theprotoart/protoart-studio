"""Copy the 3D Poser editor into app/renderer/poser3d (🎭 3D pose stage).

3D Poser for ComfyUI (https://github.com/theCosmicCrafter/ComfyUI-Poser3D, Apache-2.0, © 2026 theCosmicCrafter and
contributors; derived from WizarDiego's NodeRig, Apache-2.0). Its Three.js editor is used as it is, with these
changes (Apache-2.0 §4: marked here and in poser3d/PROTOART-CHANGES.txt):

* the bodies are read from protoart_glb.js (the page is a file, and a file page can't fetch() its .glb files);
* the ComfyUI-only buttons (send to the node, queue the workflow, save to /input) are hidden, auto-sync is off, and
  protoart_bridge.js adds "Use for Pose" / "Use for Depth", which hand the control passes to the app;
* the child-size mannequin is left out (Protoart Studio also makes adult content; only the adult mannequins ship).

Bodies: MakeHuman Community CC0 base mesh, skeleton and weights (assets/characters/README.md, pinned hashes).
three.js r128 and its loaders: MIT (vendor/THREE-LICENSE.txt); fflate: MIT.

    git clone https://github.com/theCosmicCrafter/ComfyUI-Poser3D /tmp/p3 && git -C /tmp/p3 checkout <COMMIT>
    python3 packaging/vendor_poser3d.py /tmp/p3
"""
import base64
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "app" / "renderer" / "poser3d"
COMMIT = "dc098955739a8046b68d8ee18f670ee8b6abdc2e"
BODIES = {  # file -> SHA-256 (assets/characters/README.md)
    "body_female.glb": "c67672cf5189b468247e853e0c62bbcf717552bb21f9f1b4ef3c09e09578fc40",
    "body_male.glb": "77121e0f0bfb8f31199c3b23b07cb98bf480b7ddb8432dbcdd021b981a840942",
    "body_female_realistic.glb": "3a0c0c76d790e6cc6221aa2bfedc5fe0490106d24b7e9d206b7cb1ba396da152",
    "body_male_realistic.glb": "8325061adc3333f7ee03ef074bd8fd838b64556801bcb59f65ed8774ae82d11e",
}
BRIDGE = ROOT / "packaging" / "poser3d_bridge.js"
# loaded right after GLTFLoader.js, before the editor: any GLTFLoader asked for a bundled body parses it from the text
GLB_LOADER = r"""(function () {
  const embedded = window.POSER3D_GLB, load = THREE.GLTFLoader.prototype.load;
  function bytesOf(b64) {
    const bin = atob(b64), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out.buffer;
  }
  // the ComfyUI server's /Poser3D routes don't exist here: answered "not found" without asking the network
  const fetch0 = window.fetch;
  window.fetch = function (u) {
    if (String(u && u.url || u).startsWith("/Poser3D")) return Promise.resolve(new Response("{}", { status: 404 }));
    return fetch0.apply(this, arguments);
  };
  THREE.GLTFLoader.prototype.load = function (url, onLoad, onProgress, onError) {
    const key = String(url || "").split("?")[0].replace(/^\.?\//, "");
    if (!embedded[key]) return load.call(this, url, onLoad, onProgress, onError);
    setTimeout(() => {
      try { this.parse(bytesOf(embedded[key]), "", onLoad, onError); } catch (e) { if (onError) onError(e); }
    }, 0);
  };
})();
"""


def sub(text, old, new, count=1):
    if text.count(old) < 1:
        sys.exit(f"vendor_poser3d: expected text not found: {old[:80]!r}")
    return text.replace(old, new, count)


def main(src):
    src = Path(src)
    try:
        head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        head = ""
    if head and head != COMMIT:
        sys.exit(f"vendor_poser3d: {src} is at {head}, not the pinned {COMMIT}")
    shutil.rmtree(DEST, ignore_errors=True)
    shutil.copytree(src / "frontend", DEST)
    for f in ("LICENSE", "NOTICE"):
        shutil.copy2(src / f, DEST / f)
    (DEST / "assets").mkdir()
    shutil.copy2(src / "assets" / "characters" / "README.md", DEST / "assets" / "BODIES-README.md")
    glb = {}
    for name, sha in BODIES.items():
        data = (src / "assets" / "characters" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            sys.exit(f"vendor_poser3d: {name} isn't the CC0 body listed in its README")
        glb[f"assets/characters/{name}"] = base64.b64encode(data).decode()
    (DEST / "protoart_glb.js").write_text(
        "// The CC0 MakeHuman mannequins of 3D Poser (assets/BODIES-README.md), as text: a file page can't fetch() them.\n"
        "window.POSER3D_GLB = " + json.dumps(glb) + ";\n" + GLB_LOADER)

    app = (DEST / "app.js").read_text()
    app = app.replace("'/poser3d_assets/characters/", "'assets/characters/")
    app = sub(app, "    child:             { url: 'assets/characters/body_child.glb',             label: 'Child adjustable', defaultScale: 0.82, minScale: 0.70, maxScale: 1.10 },\n", "")
    (DEST / "app.js").write_text(app)

    html = (DEST / "index.html").read_text()
    html = sub(html, '    <script src="vendor/CCDIKSolver.js"></script>\n',
               '    <script src="vendor/CCDIKSolver.js"></script>\n    <script src="protoart_glb.js"></script>\n')
    html = sub(html, '    <script src="lensCamera.js?v=0.4.1"></script>\n',
               '    <script src="lensCamera.js?v=0.4.1"></script>\n    <script src="protoart_bridge.js"></script>\n')
    html = sub(html, '<span class="subtitle">3D pose control for ComfyUI</span>',
               '<span class="subtitle">🎭 3D pose stage · Protoart Studio</span>')
    html = sub(html, '                <option value="child">Child adjustable</option>\n', "")
    html = sub(html, "<li><b>Commit the state.</b> Auto-sync keeps the node current; Send + Run forces the exact current scene before queueing.</li>",
               "<li><b>Use it.</b> 🦴 Use for Pose hands the poses to Protoart Studio as the pose picture; 🌊 Use for Depth hands over the depth map.</li>")
    html = sub(html, "<li><b>Wire the right output.</b> OpenPose is the primary pose control, depth/normal are secondary volume cues, masks drive regional work or inpainting, and JSON is metadata.</li>",
               "<li><b>Then press Generate.</b> FLUX.2 Klein, ERNIE and Krea 2 follow the pose without a ControlNet; SD 1.5 and SDXL use the 🦴 OpenPose or 🧊 Depth ControlNet.</li>")
    (DEST / "index.html").write_text(html)
    shutil.copy2(BRIDGE, DEST / "protoart_bridge.js")
    (DEST / "PROTOART-CHANGES.txt").write_text(
        f"3D Poser for ComfyUI at commit {COMMIT} (Apache-2.0; LICENSE, NOTICE), copied by packaging/vendor_poser3d.py.\n"
        "Changed for Protoart Studio: app.js reads the bodies from protoart_glb.js (no child mannequin); index.html loads\n"
        "protoart_glb.js and protoart_bridge.js, a new subtitle, no child body option, quick-start steps 4-5 reworded for\n"
        "the app. protoart_bridge.js is new (the\n"
        "app's buttons and the hand-over of the control passes). The .glb files are the four adult CC0 bodies, as text.\n")
    print("vendored 3D Poser into", DEST, sum(f.stat().st_size for f in DEST.rglob("*") if f.is_file()) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/p3/repo")
