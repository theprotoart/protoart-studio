"""📁 Restore a folder: photos found under the folder (not in _ or . folders, not in the output folder), results named
the same in the output folder, the grey scanner edge trimmed (a white print border kept), black-and-white spotted,
written as .part first, and a photo that failed twice skipped."""
from pathlib import Path

from PIL import Image, ImageDraw

import restore_batch as rb


def test_finding_and_naming(tmp_path):
    scans = tmp_path / "Scans"
    (scans / "1970s").mkdir(parents=True)
    (scans / "_old").mkdir()
    (scans / "Scans Restored").mkdir()
    for p in (scans / "a.tif", scans / "1970s" / "b.jpg", scans / "_old" / "c.jpg", scans / "Scans Restored" / "d.jpg", scans / "notes.txt"):
        p.write_bytes(b"x")
    found = rb.photos(scans, scans / "Scans Restored")
    assert [p.relative_to(scans).as_posix() for p in found] == ["1970s/b.jpg", "a.tif"]
    out = tmp_path / "Out"
    assert rb.result_path(scans / "1970s" / "b.jpg", scans, out) == out / "1970s" / "b.jpg"
    assert rb.result_path(scans / "a.tif", scans, out, png=True) == out / "a.png"


def test_trim_and_grey():
    im = Image.new("RGB", (400, 300), (128, 128, 128))  # the scanner bed
    d = ImageDraw.Draw(im)
    d.rectangle([40, 30, 359, 269], fill=(250, 250, 250))  # a white-bordered print
    d.rectangle([55, 45, 344, 254], fill=(180, 60, 40))  # the photo
    out, trimmed = rb.trim_scanner_edge(im)
    assert trimmed and 300 <= out.width <= 320 and 220 <= out.height <= 240
    assert out.getpixel((2, 2))[0] > 240  # the white print border kept
    plain = Image.new("RGB", (200, 200), (180, 60, 40))
    assert rb.trim_scanner_edge(plain) == (plain, False)
    assert rb.is_grey(Image.new("RGB", (64, 64), (120, 118, 116))) and not rb.is_grey(plain)


def test_save_and_attempts(tmp_path):
    dest = rb.save(Image.new("RGB", (20, 20), (200, 100, 50)), tmp_path / "x" / "a.jpg", grey=True)
    assert dest.exists() and not (tmp_path / "x" / "a.jpg.part").exists() and Image.open(dest).mode == "L"
    a = rb.Attempts(tmp_path)
    a.start("x/a.jpg"); a.start("x/a.jpg")
    assert rb.Attempts(tmp_path).count("x/a.jpg") == 2 >= rb.MAX_ATTEMPTS
    a.failed("x/a.jpg", "boom")
    assert "x/a.jpg\tboom" in (tmp_path / rb.FAILED).read_text()


def test_wired():
    root = Path(__file__).resolve().parents[2]
    eng = (root / "backend" / "engine.py").read_text()
    assert "def restore_folder(self, args):" in eng and 'if args.get("_return_image"):' in eng
    assert "return eng.restore_folder(a)" in (root / "backend" / "bee_backend.py").read_text()
    html = (root / "app" / "renderer" / "index.html").read_text()
    assert 'class="recipe-card restore-folder"' in html and '@click="rfRun"' in html
