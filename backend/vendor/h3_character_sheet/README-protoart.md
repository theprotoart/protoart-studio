# H3 Character Sheet Designer (prompt builder only)

From https://github.com/ukr8b3g-cmyk/H3-Character-Sheet-Designer at commit
e6db999aa4c3014bcef1a3f08544d66dac811a86 (package v1.5.4), © 2026 ukr8b3g-cmyk, MIT (see LICENSE.txt, NOTICE.md).

Only the Python files of `h3_character_sheet/` are included, unchanged. Its pictures (`web/assets/`, the mannequin
atlas and the other artwork) are not included: the NOTICE keeps them outside the MIT grant, so Protoart Studio never
renders the "Layout Image" guide and uses the designer's prompt-only mode. The ComfyUI node files that need PyTorch (`*_node.py`) are left out
(`node.py` stays: the package's `__init__` loads it, and it needs nothing but the standard library); `backend/charsheet.py` calls `compile_minimax_image_state` directly.
