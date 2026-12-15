"""🧥 3D Mockup: pictures and clips rendered by the 3D viewer, received and written by the backend (mockup3d.py)."""
import base64
import io
import os
import tempfile
import unittest

from PIL import Image

import mockup3d


def data_url(w, h, colour=(200, 40, 90), fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(buf, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


class TestMockup3D(unittest.TestCase):
    def test_picture_saved_as_png(self):
        with tempfile.TemporaryDirectory() as d:
            f, size = mockup3d.save_picture(data_url(64, 48), d)
            self.assertTrue(f.endswith(".png") and os.path.exists(f))
            self.assertEqual(size, (64, 48))

    def test_bad_picture(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("", "data:image/png;base64,AAAA", "nonsense"):
                with self.assertRaises(mockup3d.Mockup3DError):
                    mockup3d.save_picture(bad, d)

    def test_clip_written(self):
        with tempfile.TemporaryDirectory() as d:
            cid = mockup3d.start(d, 24, 65, 49)  # odd sizes are made even (video encoders need that)
            for i in range(6):
                self.assertEqual(mockup3d.add(cid, data_url(64, 48, (i * 40, 80, 120), "JPEG")), i + 1)
            r = mockup3d.finish(cid)
            self.assertEqual((r["width"], r["height"], r["frames"], r["fps"]), (64, 48, 6, 24))
            self.assertTrue(os.path.getsize(r["video"]) > 0 and os.path.exists(r["poster"]))
            with self.assertRaises(mockup3d.Mockup3DError):  # finished: gone
                mockup3d.add(cid, data_url(64, 48))

    def test_frame_resized_to_the_clip(self):
        with tempfile.TemporaryDirectory() as d:
            cid = mockup3d.start(d, 30, 64, 64)
            mockup3d.add(cid, data_url(100, 80))
            r = mockup3d.finish(cid)
            with Image.open(r["poster"]) as im:
                self.assertEqual(im.size, (64, 64))

    def test_cancel_and_empty(self):
        with tempfile.TemporaryDirectory() as d:
            cid = mockup3d.start(d, 24, 32, 32)
            mockup3d.cancel(cid)
            with self.assertRaises(mockup3d.Mockup3DError):
                mockup3d.finish(cid)
            self.assertFalse(any(f.endswith(".mp4") for f in os.listdir(d)))
            cid = mockup3d.start(d, 24, 32, 32)
            with self.assertRaises(mockup3d.Mockup3DError):
                mockup3d.finish(cid)  # no frames

    def test_odd_fps_and_too_big(self):
        with tempfile.TemporaryDirectory() as d:
            cid = mockup3d.start(d, 17, 32, 32)
            self.assertEqual(mockup3d._clips[cid]["fps"], 24)
            mockup3d.cancel(cid)
            with self.assertRaises(mockup3d.Mockup3DError):
                mockup3d.start(d, 24, 8000, 32)

    def test_garment_files(self):
        """The garments (CC BY 4.0 models, credited), stored small (16-bit), print areas inside the texture's halves."""
        import json
        import re
        here = os.path.join(os.path.dirname(__file__), "..", "..", "app", "renderer", "assets", "garments")
        for name in ("tee", "hoodie", "pants", "shorts", "tote", "cap"):
            f = os.path.join(here, name + ".js")
            self.assertLess(os.path.getsize(f), 1_700_000)  # (small: the app ships them)
            g = json.loads(re.search(r"= (\{.*\});\s*$", open(f).read(), re.S).group(1))
            self.assertEqual(g["name"], name)
            self.assertEqual(g["credit"]["license"], "CC BY 4.0")  # (credited in the app and THIRD_PARTY_NOTICES.md)
            self.assertTrue(g["credit"]["author"] and g["credit"]["source"].startswith("https://sketchfab.com/"))
            self.assertIn(g["credit"]["source"], open(os.path.join(here, "..", "..", "..", "..", "THIRD_PARTY_NOTICES.md")).read())
            self.assertEqual(len(base64.b64decode(g["normals"])), 3 * g["vertices"])
            self.assertEqual(len(base64.b64decode(g["ao"])), g["vertices"])
            fm = g["format"]
            self.assertEqual((fm["normal"], fm["ao"]), ("i8", "u8"))
            self.assertEqual((fm["pos"], fm["uv"]), ("u16", "u16"))
            n = len(base64.b64decode(g["positions"])) // 6
            self.assertEqual(n, g["vertices"])
            self.assertEqual(len(base64.b64decode(g["uvs"])) // 4, n)
            isz = 2 if fm["index"] == "u16" else 4
            self.assertEqual(len(base64.b64decode(g["indices"])) // (3 * isz), g["triangles"])
            if fm["index"] == "u16":
                self.assertLess(n, 65536)
            fu0, fv0, fu1, fv1 = g["print_areas"]["front"]
            bu0, bv0, bu1, bv1 = g["print_areas"]["back"]
            self.assertTrue(0 <= fu0 < fu1 <= 0.5 and 0.5 <= bu0 < bu1 <= 1 and 0 <= fv0 < fv1 <= 1 and 0 <= bv0 < bv1 <= 1)

if __name__ == "__main__":
    unittest.main()
