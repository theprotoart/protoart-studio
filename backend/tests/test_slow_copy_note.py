"""🐢 A standard-engine copy picked (Load anyway) on a Mac with less memory than it needs says it will swap, and offers
the same model on the fast engine (ERNIE-Image Turbo 6-bit on an 8 GB Mac looked stuck)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def test_note():
    if not shutil.which("node"):
        return
    src = (R / "app.js").read_text()
    fn = re.search(r"^    fullModelNote\(\) \{.*?^    \},\n", src, re.S | re.M).group(0)
    js = "const M = {" + fn + "};\n" + """
      const models = [
        {id: "ernie_turbo_q6", label: "ERNIE-Image Turbo · 6-bit", family: "ernie", engine: "torch", min_ram_gb: 16, download_gb: 9.8},
        {id: "ernie_turbo_mlx_q4", label: "ERNIE-Image Turbo · 4-bit · ⚡ fast engine", family: "ernie", engine: "mlx", min_ram_gb: 8, download_gb: 6.6},
        {id: "ernie_base_mlx_q4", label: "ERNIE-Image Base · 4-bit · ⚡ fast engine", family: "ernie", engine: "mlx", min_ram_gb: 16, download_gb: 6.2}];
      const vm = (id, ram) => ({ currentModel: models.find((m) => m.id === id), models, sys: {ram_gb: ram}, isPC: () => false,
                                 isInstalled: () => true, ramBlocked: () => false });
      const a = M.fullModelNote.call(vm("ernie_turbo_q6", 8)), b = M.fullModelNote.call(vm("ernie_turbo_q6", 32));
      console.log(JSON.stringify([a && a.pick && a.pick.id, a && a.text, b && b.text]));"""
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
    pick, text, big = json.loads(r.stdout)
    assert pick == "ernie_turbo_mlx_q4" and "swaps to disk" in text and "8 GB" in text
    assert not big or "swaps" not in big
