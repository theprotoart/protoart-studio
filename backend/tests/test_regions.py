import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import regions

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


class RegionLayoutTests(unittest.TestCase):
    def test_columns_and_rows(self):
        self.assertEqual(regions.parse_layout("cols", "1,1", 2), [(0.0, 0.0, 0.5, 1.0), (0.5, 0.0, 1.0, 1.0)])
        rows = regions.parse_layout("rows", "1,3", 2)
        self.assertAlmostEqual(rows[0][3], 0.25)
        self.assertEqual(rows[1][1], 0.25)

    def test_default_ratios_and_grid(self):
        self.assertEqual(len(regions.parse_layout("cols", "", 3)), 3)
        g = regions.parse_layout("grid", "1,1;1", 3)
        self.assertEqual(g, [(0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5), (0.0, 0.5, 1.0, 1.0)])

    @unittest.skipUnless(HAVE_TORCH, "needs PyTorch")
    def test_masks_sum_to_one(self):
        import torch
        m = regions.masks(regions.parse_layout("cols", "1,2", 2), 16, 24, "cpu", torch.float32)
        self.assertTrue(torch.allclose(m.sum(0), torch.ones(16, 24), atol=1e-5))
        self.assertGreater(float(m[0, 8, 2]), 0.99)
        self.assertGreater(float(m[1, 8, 20]), 0.99)



class ByPartsModelsTests(unittest.TestCase):
    def test_new_fast_models_draw_regions_by_parts(self):
        import re
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        eng = (root / "backend" / "engine.py").read_text()
        ns = {}
        exec(re.search(r"^FAST_I2I_FAMILIES = .*$", eng, re.M).group(0), ns)
        exec(re.search(r"^REGIONS_BY_PARTS = .*$", eng, re.M).group(0), ns)
        for fam in ("flux", "ernie", "flux2", "zimage", "qwen21", "krea2"):
            self.assertIn(fam, ns["REGIONS_BY_PARTS"])
        self.assertIn("family in REGIONS_BY_PARTS", eng)
        app = (root / "app" / "renderer" / "app.js").read_text()
        js = re.search(r"const REGIONS_BY_PARTS = \[([^\]]*)\]", app).group(1)
        self.assertEqual(sorted(re.findall(r'"(\w+)"', js)), sorted(ns["REGIONS_BY_PARTS"]))  # the two lists agree


if __name__ == "__main__":
    unittest.main()
