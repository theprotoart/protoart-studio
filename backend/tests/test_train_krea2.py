"""🎓 Krea 2 LoRA training (mflux's Krea2 trainer) and training on your own Klein file's 4-bit copy."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mlx_train  # noqa: E402


def test_krea2_kind_and_targets():
    spec = {"family": "krea2", "engine": "mlx", "mlx_base": "krea-2", "label": "Krea 2"}
    assert mlx_train.kind_of(spec) == "krea2"
    assert mlx_train.kind_of(dict(spec, krea2_mixed=True)) is None
    cfg = mlx_train.build_config(model_path="/m", data_dir="/d", out_dir="/o", steps=100, n_samples=10, lr=1e-4, rank=16,
                                 res=768, targets="attention", save_every=0, ram_gb=64, spec=spec)
    assert cfg["model"] == "krea-2" and cfg["training_loop"]["timestep_high"] == 8
    paths = {t["module_path"] for t in cfg["lora_layers"]["targets"]}
    assert paths == {f"blocks.{{block}}.attn.{n}" for n in ("wq", "wk", "wv", "wo")}
    assert all(t["blocks"] == {"start": 0, "end": 28} for t in cfg["lora_layers"]["targets"])
    full = mlx_train.build_config(model_path="/m", data_dir="/d", out_dir="/o", steps=100, n_samples=10, lr=1e-4, rank=16,
                                  res=768, targets="full", save_every=0, ram_gb=64, spec=spec)
    assert len(full["lora_layers"]["targets"]) == 8


def test_small_mac_refused():
    try:
        mlx_train.train(spec={"family": "krea2", "engine": "mlx", "label": "Krea 2"}, items=[], caption_for=None, args={},
                        name="x", final_path="/x", work_dir="/tmp/x", emit=lambda m: None, cancel_event=None, ram_gb=16)
        assert False
    except mlx_train.TrainError as e:
        assert "32 GB" in str(e)


def test_own_klein_model_dir(tmp_path=None):
    import tempfile
    import klein_ckpt
    with tempfile.TemporaryDirectory() as d:
        os.environ["PROTOART_HOME"] = d
        try:
            f = os.path.join(d, "my_klein.safetensors")
            open(f, "wb").write(b"x" * 10)
            spec = {"family": "flux2", "engine": "mlx", "klein_file": f, "mlx_repo": ""}
            assert mlx_train.model_dir(spec) is None  # (its copy isn't made yet)
            out = klein_ckpt.out_dir(f)
            out.mkdir(parents=True)
            (out / ".protoart-done").write_text("{}")
            assert mlx_train.model_dir(spec) == str(out)
        finally:
            os.environ.pop("PROTOART_HOME", None)
