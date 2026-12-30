"""📱 Phone remote (app/phone_server.js): the pairing code is required, only downloaded models are offered, a prompt
goes to the engine as a generate job, and only the pictures made for the phone are served."""
import json
import shutil
import subprocess
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"

JS = r"""
const { createPhoneServer, ID_BASE } = require(process.argv[1]);
const fs = require("fs"), os = require("os"), path = require("path");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "phone-"));
const pic = path.join(dir, "a.png"); fs.writeFileSync(pic, Buffer.from([137, 80, 78, 71]));
const sent = [];
const srv = createPhoneServer({ pageFile: process.argv[2], uploadDir: dir, sendToEngine: (m) => {
  sent.push(m);
  setTimeout(() => {
    const data = m.cmd === "list_models"
      ? [{ id: "a", label: "A", cached: true }, { id: "b", label: "B", cached: false }, { id: "c", label: "C", cached: true, missing: true }]
      : [{ path: pic, width: 64, height: 64, settings: { prompt: m.args.prompt } }];
    srv.fromEngine({ type: "result", id: m.id, data });
  }, 5);
  return true; } });
(async () => {
  const st = await srv.start(8790);
  const base = `http://127.0.0.1:${st.port}`, k = st.links.length ? new URL(st.links[0]).searchParams.get("k") : null;
  if (!k) { srv.stop(); console.log(JSON.stringify({ skip: true })); return; }  // (no network address here)
  const out = { noCode: (await fetch(base + "/")).status };
  const kk = k;
  out.page = (await fetch(`${base}/?k=${kk}`)).status;
  out.models = (await (await fetch(`${base}/api/models?k=${kk}`)).json()).models.map((m) => m.id);
  const made = await (await fetch(`${base}/api/make?k=${kk}`, { method: "POST", body: JSON.stringify({ model: "a", prompt: "a fox", count: 9 }) })).json();
  out.cmd = sent[1].cmd; out.n = sent[1].args.num_images; out.idBig = sent[1].id >= ID_BASE;
  out.pic = (await fetch(`${base}/picture/${made.pictures[0].id}?k=${kk}`)).status;
  out.other = (await fetch(`${base}/picture/nothere?k=${kk}`)).status;
  out.notOurs = srv.fromEngine({ type: "result", id: 5, data: 1 });
  srv.stop(); console.log(JSON.stringify(out));
})();
"""


def test_phone_remote_server():
    if not shutil.which("node"):
        return
    r = subprocess.run(["node", "-e", JS, str(APP / "phone_server.js"), str(APP / "renderer" / "phone" / "phone.html")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    if out.get("skip"):
        return
    assert out["noCode"] == 403 and out["page"] == 200
    assert out["models"] == ["a"]  # (not downloaded, or its file missing: not offered)
    assert out["cmd"] == "generate" and out["n"] == 4 and out["idBig"]
    assert out["pic"] == 200 and out["other"] == 404 and out["notOurs"] is False
