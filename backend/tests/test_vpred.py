"""v-prediction checkpoints (NoobAI-XL V-Pred…): the right scheduler."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_v_prediction_checkpoint_gets_its_scheduler(tmp_path):
    """A v-pred SDXL checkpoint (a "v_pred" key, as NoobAI-XL V-Pred has) gets a v-prediction scheduler with zero
    terminal SNR and trailing steps; an ordinary one is left alone."""
    import json
    import struct
    from engine import _use_v_prediction

    def file(name, keys):
        hdr = json.dumps({k: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for k in keys}).encode()
        p = tmp_path / name
        p.write_bytes(struct.pack("<Q", len(hdr)) + hdr)
        return p

    class Sched:
        def __init__(self, config):
            self.config = config

        @classmethod
        def from_config(cls, config, **kw):
            return cls({**config, **kw})

    class Pipe:
        scheduler = Sched({"prediction_type": "epsilon", "timestep_spacing": "leading"})

    p = Pipe()
    assert _use_v_prediction(p, file("v.safetensors", ["v_pred", "ztsnr", "model.diffusion_model.x"]))
    assert p.scheduler.config["prediction_type"] == "v_prediction" and p.scheduler.config["rescale_betas_zero_snr"]
    assert p.scheduler.config["timestep_spacing"] == "trailing"
    q = Pipe()
    q.scheduler = Sched({"prediction_type": "epsilon"})
    assert not _use_v_prediction(q, file("e.safetensors", ["model.diffusion_model.x"]))
    assert q.scheduler.config["prediction_type"] == "epsilon"
