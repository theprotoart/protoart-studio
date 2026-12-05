"""📋 Character sheet: the H3 Character Sheet Designer's prompt builder (vendor/h3_character_sheet, MIT)."""
from pathlib import Path


def test_every_sheet_has_a_prompt_and_a_shape_this_mac_can_draw():
    import charsheet
    for sheet, (label, views, expressions) in charsheet.SHEETS.items():
        r = charsheet.plan(sheet, ram_gb=8)
        assert "<Picture 1>" in r["prompt"] and r["label"] == label and r["views"] == len(views)
        assert r["width"] % 32 == 0 and r["height"] % 32 == 0
        assert r["width"] * r["height"] <= 2.0e6 + 1  # about 2 MP on an 8 GB Mac…
        assert abs(r["width"] / r["height"] - r["full_width"] / r["full_height"]) < 0.12  # …in the designer's shape
    five = charsheet.plan("five", ram_gb=8)
    assert (five["full_width"], five["full_height"]) == (3168, 1280)  # the designer's own 5-view size
    assert charsheet.plan("five", size="full", ram_gb=8)["width"] == 3168
    assert charsheet.plan("five", ram_gb=24)["width"] * charsheet.plan("five", ram_gb=24)["height"] > 3.5e6
    assert "expression sheet" in charsheet.plan("expressions")["prompt"]
    assert "anime" in charsheet.plan("basic", style="anime")["prompt"].lower()
    assert charsheet.plan("basic", extra="She holds a sword.")["prompt"].endswith("She holds a sword.")
    for bad in ({"sheet": "nine"}, {"style": "neon"}):
        try:
            charsheet.plan(**bad)
            raise AssertionError(bad)
        except charsheet.SheetError:
            pass


def test_only_the_mit_code_is_included():
    """The designer's pictures (the mannequin atlas, its artwork) are outside its MIT grant: not in the app."""
    d = Path(__file__).resolve().parents[1] / "vendor" / "h3_character_sheet"
    assert (d / "LICENSE.txt").exists() and (d / "NOTICE.md").exists() and (d / "README-protoart.md").exists()
    assert not [p for p in d.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".webp", ".js")]
    assert not list(d.glob("*_node.py"))  # the ComfyUI nodes (PyTorch) are left out


def test_plan_command():
    import bee_backend
    r = bee_backend.handle_quick("charsheet_plan", {"sheet": "turnaround"})
    assert r["views"] == 3 and "<Picture 1>" in r["prompt"]
