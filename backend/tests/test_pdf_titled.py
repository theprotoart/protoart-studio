"""📄 A doc of prompts saved as PDF ("01. Title" ↵ paragraph, section headings, a tips list): one clean prompt each."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pdf_prompts  # noqa: E402

TEXT = """Tips
• On the 8 GB Mac, make at 832 × 1248, then use Enhance for print, which needs about 2400 × 3600 pixels.
January: New year, new problems
01. The New Year's Eve arrest
A photorealistic police mugshot photo. s_bird stands against a grey wall with a height chart, wearing a
sequin dress and a crooked crown, vertical 2:3 portrait.
02. The resolution that lasted 24 hours
A glossy gym advertisement gone wrong. s_bird sits in a massage chair eating cake while a treadmill runs on its

own, vertical 2:3 portrait.
February: Love, drama and bad decisions
06. Valentine's Day prisoners
A Valentine's Day mugshot parody, two people in front of a height chart, trying hard not to smile, vertical 2:3 portrait.
"""


def test_titled_prompts():
    got = pdf_prompts.find_prompts(TEXT)
    assert [x["name"] for x in got] == ["The New Year's Eve arrest", "The resolution that lasted 24 hours", "Valentine's Day prisoners"]
    assert got[1]["prompt"].endswith("runs on its own, vertical 2:3 portrait.")  # a page break mid-paragraph
    assert not any("February" in x["prompt"] or "Enhance" in x["prompt"] for x in got)


def test_plain_numbered_list_still_works():
    got = pdf_prompts.find_prompts("1. a red fox in the snow, soft light, watercolour, cosy\n2. a lighthouse at dusk, oil painting, waves, gulls\n")
    assert [x["prompt"] for x in got] == ["a red fox in the snow, soft light, watercolour, cosy", "a lighthouse at dusk, oil painting, waves, gulls"]


ROUGH = """JANUARY – NEW YEAR, NEW PROBLEMS
01. THE NEW YEAR'S EVE ARREST
Style & Aesthetic: Photorealistic police mugshot photography, party parody, cinematic comedy.
Core Subjects: s_bird in a black sequin dress and a crooked party crown, holding a booking board.
Action: Both face the camera with completely deadpan expressions.
02. THE RESOLUTION THAT LASTED 24 HOURS
Style & Aesthetic: Luxury fitness advertising parody, high-end gym photography.
Action: She sits in a massage chair, eating a giant slice of chocolate cake.
"""


def test_rough_labelled_fields_and_tidy():
    got = pdf_prompts.find_prompts(ROUGH)
    assert [x["name"] for x in got] == ["THE NEW YEAR'S EVE ARREST", "THE RESOLUTION THAT LASTED 24 HOURS"]
    t = pdf_prompts.tidy(got[0]["prompt"])
    assert "Style & Aesthetic" not in t and "Action:" not in t and t.startswith("Photorealistic police mugshot")
    assert "crooked party crown, holding a booking board. Both face" in t


def test_modes():
    assert len(pdf_prompts.find_prompts(ROUGH, "lines")) == 8
    assert pdf_prompts.find_prompts(ROUGH, "labelled") == []
    assert len(pdf_prompts.find_prompts(ROUGH, "titled")) == 2
