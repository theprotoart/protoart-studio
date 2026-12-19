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
