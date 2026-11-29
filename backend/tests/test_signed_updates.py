"""🔏 Updates signed with the release key: make_dmg signs, the app checks before downloading."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_sign_and_verify_roundtrip():
    node = shutil.which("node")
    if not node:
        return
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "packaging").mkdir()
        (d / "app").mkdir()
        shutil.copy(ROOT / "packaging" / "release_key.js", d / "packaging")
        env = dict(os.environ, HOME=str(d / "home"))
        subprocess.run([node, "packaging/release_key.js", "new"], cwd=d, env=env, check=True, capture_output=True)
        key = d / "home" / ".protoart-release" / "update-signing-key.pem"
        assert key.exists() and oct(key.stat().st_mode & 0o777) == "0o600"
        assert (d / "app" / "update_key.pub").read_text().startswith("-----BEGIN PUBLIC KEY-----")
        dmg = d / "Protoart-Studio-9.9.9.dmg"
        dmg.write_bytes(b"x" * 1000)
        subprocess.run([node, "packaging/release_key.js", "sign", str(dmg)], cwd=d, env=env, check=True, capture_output=True)
        check = f"""
const crypto = require("crypto"), fs = require("fs");
const pub = crypto.createPublicKey(fs.readFileSync("app/update_key.pub"));
const sha = crypto.createHash("sha256").update(fs.readFileSync("{dmg}")).digest("hex");
const msg = (n, s) => Buffer.from(`protoart-studio-update\\n${{n}}\\n${{s}}\\n`, "utf8");
const sig = Buffer.from(fs.readFileSync("{dmg}.sig", "utf8").trim(), "base64");
console.log(crypto.verify(null, msg("{dmg.name}", sha), pub, sig), crypto.verify(null, msg("other.dmg", sha), pub, sig));
"""
        out = subprocess.run([node, "-e", check], cwd=d, capture_output=True, text=True, check=True).stdout.split()
        assert out == ["true", "false"]


def test_app_checks_the_signature():
    main = (ROOT / "app" / "main.js").read_text()
    assert "updateKey()" in main and "This update isn't signed" in main
    assert 'protoart-studio-update\\n${path.basename(name)}' in main
    assert "release_key.js\" sign" in (ROOT / "packaging" / "make_dmg.sh").read_text()
    assert "update_key.pub" in (ROOT / "packaging" / "build_mac_app.sh").read_text()
