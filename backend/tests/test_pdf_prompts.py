"""📄 Prompts from a PDF (asked for: drop a PDF and get a prompt list to use in Create). The prompts are picked out of
the PDF's text: "Prompt:" lines (with their "Negative prompt:"), numbered lists, quoted prompts, prompt-like
paragraphs. Each once, in order."""
import importlib.util

import pdf_prompts

BOOK = """Chapter 2 · Portraits
These work well with Z-Image Turbo at 9 steps.

Prompt: a weathered fisherman with a grey beard, yellow raincoat, harbour at dawn, soft golden light,
35mm film grain, shallow depth of field
Negative prompt: blurry, lowres, watermark
Steps: 9, Sampler: Euler, CFG scale: 1

Prompt 2: an elderly woman knitting by a window, warm afternoon light, cosy cottage interior, detailed wool
texture, photorealistic
Negative: cartoon, 3d render

Prompt: a weathered fisherman with a grey beard, yellow raincoat, harbour at dawn, soft golden light, 35mm film grain, shallow depth of field
"""

LIST = """My favourite landscapes
1. a misty pine forest at sunrise, rays of light through the trees, dew on ferns, cinematic
2. a desert canyon at golden hour, red sandstone walls, a lone hiker, wide shot, dramatic sky
3) a lighthouse on a cliff during a storm, crashing waves, moody blue tones, long exposure
4. Short one
"""

QUOTES = 'Try “a tiny dragon curled up in a teacup, pastel colours, soft studio lighting, macro photo” for a cute result.'


def test_labelled_prompts_keep_their_negative():
    got = pdf_prompts.find_prompts(BOOK)
    assert len(got) == 2, got  # the repeated one is listed once
    assert got[0]["prompt"].startswith("a weathered fisherman") and got[0]["prompt"].endswith("shallow depth of field")
    assert got[0]["negative"] == "blurry, lowres, watermark"
    assert "Steps" not in got[0]["prompt"] and "Steps" not in got[0]["negative"]
    assert got[1]["prompt"].startswith("an elderly woman") and got[1]["prompt"].endswith("photorealistic")
    assert got[1]["negative"] == "cartoon, 3d render"


def test_numbered_list_and_quotes():
    got = [x["prompt"] for x in pdf_prompts.find_prompts(LIST)]
    assert got == ["a misty pine forest at sunrise, rays of light through the trees, dew on ferns, cinematic",
                   "a desert canyon at golden hour, red sandstone walls, a lone hiker, wide shot, dramatic sky",
                   "a lighthouse on a cliff during a storm, crashing waves, moody blue tones, long exposure"], got
    q = pdf_prompts.find_prompts(QUOTES)
    assert [x["prompt"] for x in q] == ["a tiny dragon curled up in a teacup, pastel colours, soft studio lighting, macro photo"]
    assert pdf_prompts.find_prompts("Just a sentence. Nothing else here.") == []


def test_a_real_pdf(tmp_path):
    # only where a PDF maker and the reader are already installed (never downloads anything in a test)
    if not (importlib.util.find_spec("reportlab") and importlib.util.find_spec("pypdf")):
        return
    from reportlab.pdfgen import canvas
    path = tmp_path / "prompts.pdf"
    c = canvas.Canvas(str(path))
    y = 800
    for line in LIST.splitlines():
        c.drawString(40, y, line)
        y -= 18
    c.showPage()
    c.save()
    r = pdf_prompts.scan(path)
    assert r["pages"] == 1 and len(r["prompts"]) == 3 and not r["note"], r
    blank = tmp_path / "scan.pdf"
    c = canvas.Canvas(str(blank))
    c.rect(10, 10, 100, 100)
    c.showPage()
    c.save()
    r = pdf_prompts.scan(blank)
    assert not r["prompts"] and "no text" in r["note"], r
