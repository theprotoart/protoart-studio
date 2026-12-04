"""✨ Enhance in several tiles doesn't repeat the picture's subject in every tile (the "extra cats" after Chain's
Enhance & upscale): the picture's own prompt only goes along when it's one tile."""
from pathlib import Path

import engine


def test_tile_count_follows_the_macs_budget():
    assert engine.enhance_tiled((768, 768), 2)  # 1536 px on an 8 GB Mac: several tiles
    assert not engine.enhance_tiled((384, 384), 2)  # 768 px: one tile
    assert engine.enhance_tiled((768, 768), 2, 16384) and not engine.enhance_tiled((512, 512), 2, 16384)


def test_subject_prompt_only_for_one_tile():
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert 'subject = (src["prompt"] or "") if not enhance_tiled(' in src
    assert '"masterpiece, best quality, highres, " + (subject or "sharp focus, fine detail")' in src
    assert 'style_words, subject.strip()]' in src
