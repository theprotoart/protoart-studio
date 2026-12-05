"""Trainer extras (ideas from ZenTrainer, MIT; no code from it): ⏯ Save now and learning speed while training,
fast-engine checkpoints copied out for 📸 See it learn, and the 🎯 likeness score."""
import json
import zipfile
from pathlib import Path

import numpy as np


def test_save_now_and_learning_speed_between_steps(tmp_path):
    import trainer
    trainer._control_reset()

    class Sched:
        base_lrs = [1e-4, 1e-4]

    sched, saved, events = Sched(), [], []

    def save(path, done):
        Path(path).write_text(str(done))
        return str(path)

    trainer._control_step(10, sched, 1e-4, save, "cat", tmp_path, saved, events.append)
    assert not saved and sched.base_lrs == [1e-4, 1e-4]                  # nothing asked: nothing changes
    trainer.control("lr", 0.5)
    trainer.control("save")
    trainer._control_step(20, sched, 1e-4, save, "cat", tmp_path, saved, events.append)
    assert sched.base_lrs == [5e-5, 5e-5] and saved == [str(tmp_path / "cat-step20.safetensors")]
    assert {"type": "train_checkpoint", "path": saved[0], "step": 20} in events
    trainer._control_step(30, sched, 1e-4, save, "cat", tmp_path, saved, events.append)
    assert len(saved) == 1                                                # one Save now, one checkpoint
    for bad in (("lr", 9), ("lr", 0.1), ("explode", None)):
        try:
            trainer.control(*bad)
            raise AssertionError(bad)
        except trainer.TrainError:
            pass
    trainer._control_reset()
    assert trainer.CONTROL == {"save_now": False, "lr_factor": 1.0, "applied_factor": 1.0}


def test_fast_engine_checkpoints_are_copied_out(tmp_path):
    import mlx_train
    import trainer
    trainer._control_reset()
    out, loras = tmp_path / "work", tmp_path / "loras"
    out.mkdir()
    loras.mkdir()
    header = json.dumps({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    header += b" " * ((8 - len(header) % 8) % 8)
    blob = len(header).to_bytes(8, "little") + header + b"\0\0\0\0"
    with zipfile.ZipFile(out / "0000050_checkpoint.zip", "w") as zf:
        zf.writestr("0000050_adapter.safetensors", blob)
    events = []
    final = loras / "cat.safetensors"
    none = mlx_train._export_new(out, final, "cat", {"a": 1}, set(), events.append, every=False)
    assert none == set() and not list(loras.iterdir())                  # neither Save every nor Save now: nothing
    done = mlx_train._export_new(out, final, "cat", {"a": 1}, set(), events.append, every=True)
    step = loras / "cat-step50.safetensors"
    assert step.exists() and len(done) == 1 and {"type": "train_checkpoint", "path": str(step), "step": 50} in events
    raw = step.read_bytes()
    meta = json.loads(raw[8:8 + int.from_bytes(raw[:8], "little")])["__metadata__"]
    assert meta["ss_steps"] == "50" and meta["ss_output_name"] == "cat-step50" and meta["a"] == "1"
    assert mlx_train._export_new(out, final, "cat", {}, done, events.append, every=True) == done  # once only
    trainer.control("save")                                               # 💾 Save now hands over the newest
    with zipfile.ZipFile(out / "0000100_checkpoint.zip", "w") as zf:
        zf.writestr("0000100_adapter.safetensors", blob)
    mlx_train._export_new(out, final, "cat", {}, done, events.append, every=False)
    assert (loras / "cat-step100.safetensors").exists() and not trainer.CONTROL["save_now"]


def test_likeness_score():
    import likeness
    rng = np.random.default_rng(1)
    person = rng.normal(size=512)
    refs = [person + rng.normal(scale=0.6, size=512) for _ in range(8)]
    same = likeness.score(refs, person + rng.normal(scale=0.6, size=512))
    stranger = likeness.score(refs, rng.normal(size=512))
    assert same["score"] >= 70 and stranger["score"] <= 10 and same["cosine"] > stranger["cosine"]
    assert likeness.score(refs, None) == {"score": None, "cosine": None}


def test_control_and_likeness_are_wired():
    import bee_backend
    r = bee_backend.handle_quick("train_control", {"action": "lr", "value": 2})
    assert r["lr_factor"] == 2
    bee_backend.handle_quick("train_control", {"action": "lr", "value": 1})
    assert "lora_likeness" in bee_backend.HEAVY
