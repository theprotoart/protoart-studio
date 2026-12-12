"""✔ Download check and 📜 licence badges: a downloaded file is compared with the fingerprint Hugging Face's cache names it
by (sha256 for large files, git sha1 for small ones), a damaged one is found and only renamed when you press ⟲ Download
again; each catalogue model gets an "OK to sell / conditions / personal only" answer."""
import hashlib
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import licences  # noqa: E402
import paths  # noqa: E402
import verify  # noqa: E402


def _cache(tmp):
    """A pretend download cache: one large (sha256) and one small (git sha1) file, linked from a snapshot."""
    rdir = Path(tmp) / "hub" / "models--org--model"
    (rdir / "blobs").mkdir(parents=True)
    snap = rdir / "snapshots" / "abc" / "transformer"
    snap.mkdir(parents=True)
    big = os.urandom(3 << 20)
    small = b'{"a": 1}\n'
    big_name = hashlib.sha256(big).hexdigest()
    small_name = hashlib.sha1(b"blob %d\0" % len(small) + small).hexdigest()
    (rdir / "blobs" / big_name).write_bytes(big)
    (rdir / "blobs" / small_name).write_bytes(small)
    os.symlink(rdir / "blobs" / big_name, snap / "model.safetensors")
    os.symlink(rdir / "blobs" / small_name, rdir / "snapshots" / "abc" / "config.json")
    return Path(tmp) / "hub", rdir, big_name, small_name


def _home(tmp, cache):
    old = (paths.HOME, os.environ.get("HF_HUB_CACHE"))
    paths.HOME = Path(tmp)
    os.environ["HF_HUB_CACHE"] = str(cache)
    return old


def _restore(old):
    paths.HOME = old[0]
    if old[1] is None:
        os.environ.pop("HF_HUB_CACHE", None)
    else:
        os.environ["HF_HUB_CACHE"] = old[1]


def test_good_files_pass_and_are_remembered():
    with tempfile.TemporaryDirectory() as tmp:
        cache, _rdir, _b, _s = _cache(tmp)
        old = _home(tmp, cache)
        try:
            r = verify.check_repos(["org/model"])
            assert r["checked"] == 2 and not r["bad"] and not r["none"]
            again = verify.check_repos(["org/model"])
            assert again["checked"] == 0 and again["skipped"] == 2  # not read twice
            assert verify.check_repos(["org/model"], force=True)["checked"] == 2
            assert verify.check_repos(["nobody/here"])["none"]
        finally:
            _restore(old)


def test_a_damaged_file_is_found_named_and_put_aside():
    with tempfile.TemporaryDirectory() as tmp:
        cache, rdir, big, _s = _cache(tmp)
        old = _home(tmp, cache)
        try:
            blob = rdir / "blobs" / big
            data = bytearray(blob.read_bytes())
            data[12345] ^= 0xFF  # one flipped byte
            blob.write_bytes(bytes(data))
            r = verify.check_repos(["org/model"])
            assert len(r["bad"]) == 1 and r["bad"][0]["files"] == ["transformer/model.safetensors"]
            # only a fingerprint-named file in the cache's blobs folder is ever renamed
            outside = Path(tmp) / big
            outside.write_bytes(b"x")
            assert verify.mark_damaged([str(outside)]) == []
            assert verify.mark_damaged([r["bad"][0]["blob"]]) == [str(blob)]
            assert not blob.exists() and blob.with_name(big + ".damaged").exists()
            assert not os.path.exists(rdir / "snapshots" / "abc" / "transformer" / "model.safetensors")  # → downloads again
            assert verify.check_repos(["org/model"], force=True)["bad"] == []  # (.damaged isn't checked)
            assert verify.drop_damaged(["org/model"]) > 0 and not blob.with_name(big + ".damaged").exists()
        finally:
            _restore(old)


def test_licence_badges():
    c = licences.classify
    assert c("Apache-2.0")["use"] == "ok"
    assert c("CreativeML Open RAIL++-M")["use"] == "ok"
    assert c("CC BY-NC 4.0 (Bria)")["use"] == "nc"
    assert c("Qwen Research (non-commercial)")["use"] == "nc"
    assert c("FLUX Kommunity (non-commercial; commercial pictures under US$5M revenue)")["use"] == "terms"
    assert c("MiniMax-H3-Image Community License")["use"] == "terms"
    assert "South Korea" in c("MiniMax-H3-Image Community License")["note"]
    assert c("Krea 2 Community")["use"] == "terms"
    assert c("")["use"] == "unknown"


def test_every_catalogue_model_has_a_licence():
    import engine
    for k, v in engine.MODELS.items():
        assert licences.for_spec(v, k)["use"] != "unknown", k
