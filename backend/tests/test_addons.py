"""🧩 Add-ons: the manifest check, safe unpacking, the sandbox rules, and installing + running one from a folder."""
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
EXAMPLE = Path(__file__).resolve().parents[2] / "docs" / "addon-example" / "pixel-art"


def test_manifest_checks():
    import addons
    m = addons.check_manifest(json.loads((EXAMPLE / "protoart-addon.json").read_text()))
    assert m["id"] == "pixel-art" and m["network"] is False and [i["type"] for i in m["inputs"]] == ["image", "number", "choice", "toggle"]
    for bad in ({"id": "X Y"}, {"id": "ok-id", "entry": "../evil.py"}, {"id": "ok-id", "requirements": ["git+https://x/y"]},
                {"id": "ok-id", "requirements": ["-r other.txt"]}, {"id": "ok-id", "inputs": [{"id": "a", "type": "script"}]}):
        try:
            addons.check_manifest(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def _tar(tmp, members):
    p = tmp / "t.tar.gz"
    with tarfile.open(p, "w:gz") as t:
        for name, kind in members:
            info = tarfile.TarInfo(name)
            if kind == "link":
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                t.addfile(info)
            else:
                info.size = 2
                t.addfile(info, io.BytesIO(b"hi"))
    return p


def test_safe_extract(tmp_path):
    import addons
    good = tmp_path / "good"
    addons._safe_extract(_tar(tmp_path, [("r-1/a.py", "f"), ("r-1/sub/b.txt", "f"), ("r-1/l", "link")]), good)
    assert (good / "a.py").read_bytes() == b"hi" and (good / "sub" / "b.txt").exists() and not (good / "l").exists()
    try:
        addons._safe_extract(_tar(tmp_path, [("r-1/../../escape.py", "f")]), tmp_path / "bad")
        raise AssertionError("unpacked outside its folder")
    except ValueError:
        pass
    assert not (tmp_path / "escape.py").exists()


def test_sandbox_profile():
    import addons
    off = addons.sandbox_profile("/a/addon", "/a/out", False)
    on = addons.sandbox_profile("/a/addon", "/a/out", True)
    assert "(deny network*)" in off and "network" not in on
    assert "(deny file-write*)" in off and '(subpath "/a/addon")' in off and '(subpath "/a/out")' in off


def test_install_run_remove_from_a_folder(tmp_path):
    import addons
    addons.root = lambda: tmp_path / "addons"
    src = tmp_path / "hello"
    src.mkdir()
    (src / "protoart-addon.json").write_text(json.dumps({"id": "hello", "name": "Hello", "entry": "addon.py",
        "inputs": [{"id": "word", "type": "text"}, {"id": "n", "type": "number", "default": 2}]}))
    (src / "addon.py").write_text("import os\n"
        "def run(inputs, ctx):\n"
        "    ctx.progress(0.5, 'half')\n"
        "    p = os.path.join(ctx.out_dir, 'x.txt'); open(p, 'w').write('x')\n"
        "    return {'images': [p, '/etc/passwd'], 'text': inputs['word'] * inputs['n']}\n")
    rec = addons.install("me", "hello", "0" * 40, folder=str(src), base_python=sys.executable)
    assert rec["id"] == "hello" and "hello" in addons.installed()
    seen = []
    r = addons.run("hello", {"word": "hi", "n": 2}, str(tmp_path / "out"), emit=seen.append, sandbox="/no/sandbox-exec")
    # (nothing outside its folder; resolved: on a Mac the temp folder /var/… is really /private/var/…)
    assert r["text"] == "hihi" and r["images"] == [str((tmp_path / "out" / "x.txt").resolve())]
    assert any(m.get("type") == "progress" and m["step"] == 50 for m in seen)
    (tmp_path / "addons" / "hello" / "src" / "addon.py").write_text("def run(inputs, ctx):\n    raise ValueError('nope')\n")
    try:
        addons.run("hello", {}, str(tmp_path / "out2"), sandbox="/no/sandbox-exec")
        raise AssertionError("no error")
    except RuntimeError as e:
        assert "nope" in str(e)
    addons.remove("hello")
    assert not (tmp_path / "addons" / "hello").exists()


def test_backend_wiring():
    src = (Path(__file__).resolve().parents[1] / "bee_backend.py").read_text()
    for s in ('"addon_install", "addon_run"', 'cmd == "addon_list"', 'cmd == "addon_remove"', 'kind == "addon_run"',
              "addons.inspect(r[\"owner\"], r[\"repo\"], link_import.curl_json, host="):
        assert s in src, s
    ui = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    assert '"addon_install", "addon_run"' in ui and "addonRun(a)" in ui


def test_codeberg_inspect_and_archive():
    import base64
    import addons
    m = (EXAMPLE / "protoart-addon.json").read_bytes()
    api = "https://codeberg.org/api/v1/repos/o/px"
    data = {api: {"default_branch": "main", "size": 2048, "stars_count": 3, "updated_at": "2026-11-01"},
            api + "/branches/main": {"commit": {"id": "b" * 40}},
            api + "/contents/protoart-addon.json?ref=" + "b" * 40: {"content": base64.b64encode(m).decode()}}
    r = addons.inspect("o", "px", data.__getitem__, host="codeberg.org")
    assert r["sha"] == "b" * 40 and r["host"] == "codeberg.org" and r["url"] == "https://codeberg.org/o/px"
    assert r["stars"] == 3 and r["manifest"]["id"] == "pixel-art"
    assert addons.archive_url("codeberg.org", "o", "px", "b" * 40) == "https://codeberg.org/o/px/archive/" + "b" * 40 + ".tar.gz"
    try:
        addons.inspect("o", "px", data.__getitem__, host="evil.example")
        raise AssertionError("other hosts accepted")
    except ValueError:
        pass


def test_github_limit_reads_public_pages():
    import link_import
    import addons

    def limited(url):
        raise link_import.RateLimited("GitHub's limit of checks per hour was reached")
    sha = "c" * 40
    pages = {"https://github.com/o/px/commits.atom": f"<id>tag:github.com,2008:Grit::Commit/{sha}</id>",
             f"https://raw.githubusercontent.com/o/px/{sha}/protoart-addon.json": (EXAMPLE / "protoart-addon.json").read_text()}
    r = addons.inspect("o", "px", limited, get_text=pages.get)
    assert r["sha"] == sha and r["manifest"]["id"] == "pixel-art"
