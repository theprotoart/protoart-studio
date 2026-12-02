"""A negative prompt that fights the prompt: "realistic, photorealistic, photo, real life" left in the negative
from an earlier cartoon prompt while the prompt asks for a photo (both pictures came out smeary and half-painted),
or Pony's score_4 / score_5 words on a model that isn't Pony. Create says so under the negative box, with a Fix."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEG = "score_4, score_5, score_6, lowres, bad anatomy, bad hands, text, watermark, signature, realistic, photorealistic, photo, 3d, real life, deformed face, asymmetrical eyes, cross-eyed, bad teeth"


def _clash(prompt, negative, family, flavor=None):
    js = (open(ROOT / "app" / "renderer" / "negative_prompt.js").read().replace("window.", "globalThis.")
          + f"\nconsole.log(JSON.stringify(globalThis.NegativePrompt.clashes({json.dumps(prompt)}, {json.dumps(negative)}, "
          f"{{family: {json.dumps(family)}, flavor: {json.dumps(flavor)}}})));")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-600:]
    return json.loads(r.stdout)


def test_photo_prompt_with_anti_photo_negative():
    if not shutil.which("node"):
        return
    c = _clash("score_9, score_8_up, Photorealistic photo of a woman with pink hair", NEG, "sdxl", "pony")
    assert c["style"] == ["realistic", "photorealistic", "photo", "real life"] and c["score"] == []  # ("3d" is fine)
    assert "realistic" not in c["fixed"].split(", ") and "score_4" in c["fixed"] and "bad hands" in c["fixed"]


def test_score_words_on_a_model_that_isnt_pony():
    if not shutil.which("node"):
        return
    c = _clash("A young woman sits on a subway seat, raw snapshot photograph", NEG, "moss")
    assert c["score"] == ["score_4", "score_5", "score_6"] and "photo" in c["style"]
    assert "score_5" not in c["fixed"] and "lowres" in c["fixed"]


def test_no_clash_no_warning():
    if not shutil.which("node"):
        return
    c = _clash("anime girl, cel shading", NEG, "sdxl", "pony")
    assert c["style"] == [] and c["score"] == []


def test_create_shows_it():
    h = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "negClash()" in h and "fixNegClash()" in h
