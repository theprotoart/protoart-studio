"""🦴 Krea 2 pose control (krea2_pose.py): the skeleton drawn exactly as the authors' renderer draws it (a fixed
test picture, its SHA-256 taken from their MIT renderer at commit 46a2cf7), pose.py's points mapped back to COCO-17,
the checkpoint pinned by SHA-256, and the fast engine loading it as Krea 2's Control-LoRA."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

import krea2_pose

ROOT = Path(__file__).resolve().parents[2]
ENG = (ROOT / "backend" / "engine.py").read_text()
WORKER = (ROOT / "backend" / "mlx_worker.py").read_text()
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()
NOTICES = (ROOT / "THIRD_PARTY_NOTICES.md").read_text()
PEOPLE = [[[71.389388, 108.845845, 0.369955], [181.176012, 125.144061, 0.065529], [3.950397, 167.493816, 0.259354], [70.299288, 199.128967, 0.470264], [250.938435, 95.270642, 0.639068], [45.184927, 126.972132, 0.868045], [156.954363, 148.250371, 0.671411], [19.209431, 151.646049, 0.5911], [90.380298, 6.20235, 0.865527], [141.824727, 143.764785, 0.878813], [214.238845, 184.219734, 0.394963], [240.272631, 88.924211, 0.935587], [263.659998, 19.490862, 0.135969], [65.096082, 193.096028, 0.436162], [187.994487, 60.20524, 0.507243], [115.759878, 70.182098, 0.585074], [175.275538, 180.840354, 0.681982]], [[278.68368, 171.280113, 0.99099], [201.382063, 32.619924, 0.860638], [289.389884, 180.939197, 0.569108], [214.145106, 42.224997, 0.831608], [172.059706, 56.991492, 0.063461], [256.182747, 197.961203, 0.088518], [240.178596, 82.092365, 0.150765], [88.167374, 153.758377, 0.872767], [13.257018, 122.906506, 0.04494], [215.532143, 66.190829, 0.880905], [294.190727, 101.084075, 0.998509], [92.901016, 15.394141, 0.599763], [9.413329, 39.476971, 0.407936], [183.140137, 31.239798, 0.042436], [260.33371, 62.766104, 0.958659], [268.997892, 75.557848, 0.46041], [156.021895, 128.777744, 0.59565]]]
REFERENCE_SHA = "16a8c6457a5b9e67ceef3d8fc6745016e30e2b0d4940ef569800122bdf27f2bd"


def test_the_skeleton_is_drawn_as_trained():
    a = np.asarray(krea2_pose.render_coco17_people((300, 200), PEOPLE))
    assert hashlib.sha256(a.tobytes()).hexdigest() == REFERENCE_SHA


def test_pose_finder_points_go_back_to_coco():
    import pose
    coco = [[10.0 * i, 5.0 * i, 0.9] for i in range(17)]
    op = [(0.0, 0.0, 0.0)] * 18
    for ci, oi in pose._COCO_TO_OP.items():
        op[oi] = tuple(coco[ci])
    assert krea2_pose.coco17_from_op18(op) == coco
    r = krea2_pose.raster([op], (200, 100), (400, 200))
    assert r.size == (400, 200) and np.asarray(r).max() == 255


def test_a_skeleton_map_is_used_as_it_is():
    assert krea2_pose.looks_like_a_skeleton(krea2_pose.render_coco17_people((256, 256), PEOPLE))
    assert not krea2_pose.looks_like_a_skeleton(Image.new("RGB", (64, 64), (200, 180, 160)))


def test_pinned_and_wired():
    assert krea2_pose.SHA256 == "6d97e9c2e102e07928fc8864346401a0d2e6082d610ca6b037c4704102e3f8d1"
    assert krea2_pose.FILE == "release/krea2-pose-control-mix025.safetensors" and krea2_pose.MIN_RAM_GB == 24
    assert 'str(variant or "").startswith("control:")' in WORKER and "Krea2Controlnet" in WORKER
    assert 'kw["depth_image_path"] = a["control_image"]' in WORKER
    assert "k2pose = self._krea2_pose_prepare(args, width, height)" in ENG and 'req["control_image"] = k2pose["image"]' in ENG
    assert '["flux2", "ernie", "krea2"].includes(this.family)' in APP and "args.pose_strength" in APP
    assert "form.cc.krea_strength" in HTML
    assert "Krea-2 Pose Control" in NOTICES
