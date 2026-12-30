"""🧱 A recipe / turbo LoRA from Hugging Face when Python's connections are blocked (a firewall or VPN on the Mac):
found and downloaded with curl instead."""
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_blocked_python_falls_back_to_curl():
    import bee_backend as bb
    import net
    saved = (bb.civitai_destinations, net.curl_download, bb._hf_curl_find, net.strict, net.is_online, net.set_online,
             sys.modules.get("huggingface_hub"), dict(bb.loras.NAME_FAMILY), bb.library.set_setting)
    with tempfile.TemporaryDirectory() as d:
        got = {}

        def blocked(*a, **k):
            raise OSError(9, "Bad file descriptor")

        fake_hub = types.SimpleNamespace(hf_hub_download=blocked, HfApi=lambda: types.SimpleNamespace(list_repo_files=blocked))
        try:
            sys.modules["huggingface_hub"] = fake_hub
            bb.civitai_destinations = lambda info: [{"path": d}]
            bb._hf_curl_find = lambda repo, name: "loras/" + name.split("|")[0]
            bb.library.set_setting = lambda *a, **k: None

            def curl(url, dest, **k):
                got["url"] = url
                Path(dest).write_bytes(b"x")
                return dest
            net.curl_download = curl
            net.strict = False
            net.is_online = lambda: False
            net.set_online = lambda v: None
            eng = types.SimpleNamespace(emit=lambda ev: None, cancel_event=None)
            r = bb.lora_hf_job({"repo": "lodestones/Kromoss", "file": "*8-steps-dmd2-lora.safetensors|lora_dmd2.safetensors|8-steps-dmd-lora.safetensors",
                                "save_as": "moss_base_8steps_dmd2_lora"}, eng)
            assert got["url"] == "https://huggingface.co/lodestones/Kromoss/resolve/main/loras/8-steps-dmd2-lora.safetensors"
            assert r["name"] == "moss_base_8steps_dmd2_lora" and (Path(d) / "moss_base_8steps_dmd2_lora.safetensors").exists()
        finally:
            (bb.civitai_destinations, net.curl_download, bb._hf_curl_find, net.strict, net.is_online, net.set_online,
             hub, fam, bb.library.set_setting) = saved
            bb.loras.NAME_FAMILY.clear(); bb.loras.NAME_FAMILY.update(fam)
            if hub is not None:
                sys.modules["huggingface_hub"] = hub
            else:
                sys.modules.pop("huggingface_hub", None)
