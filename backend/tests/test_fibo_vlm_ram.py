"""✍️ FIBO-vlm (Detailed caption, Remix) is refused on Macs under 16 GB: it alone peaks at ~8.5 GB."""
import engine


def test_detailed_caption_needs_16gb():
    e = engine.Engine.__new__(engine.Engine)
    old = engine.total_ram_gb
    try:
        engine.total_ram_gb = lambda: 8.0
        for args in ({"prompt": "a cat on a chair", "detailed": True}, {"prompt": "", "image": "/nope.png"}):
            try:
                if args.get("image"):
                    import pictures
                    oldp = pictures.prepare
                    pictures.prepare = lambda p: p
                    try:
                        e.fibo_caption(args)
                    finally:
                        pictures.prepare = oldp
                else:
                    e.fibo_caption(args)
                raise AssertionError("FIBO-vlm should be refused on 8 GB")
            except engine.UserError as err:
                assert "16 GB" in str(err)
    finally:
        engine.total_ram_gb = old
