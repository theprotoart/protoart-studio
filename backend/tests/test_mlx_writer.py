"""⇄ Convert / ✨ Enhance with the small writer on the Apple GPU (mlx_text): the parts that run without MLX."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_chat_format_is_qwens():
    import mlx_text
    t = mlx_text.chatml([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
    assert t == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n"


def test_picking_words_like_transformers():
    import mlx_text
    rng = np.random.default_rng(0)
    logits = np.array([5.0, 4.0, 1.0, -2.0, 0.0])
    assert mlx_text.pick(logits, set(), rng, temperature=1.0, top_p=0.01) == 0              # top-p keeps only the best
    assert mlx_text.pick(logits, {0}, rng, temperature=1.0, top_p=0.01, rep=2.0) == 1       # 5/2 < 4: penalised
    assert mlx_text.pick(logits, set(), rng, top_p=0.01, banned=np.array([0, 1])) == 2      # blocked (non-English) ids
    hist = [7, 0, 2, 7, 0]                                                                    # "7 0 2" seen: after "7 0",
    assert mlx_text.pick(np.array([0, 0, 9.0, 8, 0, 0, 0, 0]), set(), rng, top_p=0.01, ngram=3, history=hist) == 3  # not 2
    picks = {mlx_text.pick(np.array([1.0, 1.0, -50]), set(), rng, temperature=1.0, top_p=0.99) for _ in range(50)}
    assert picks == {0, 1}                                                                    # samples, never the tail


def test_enhancer_uses_the_fast_writer_and_falls_back():
    from postprocess.prompt_enhance import PromptEnhancer
    pe = PromptEnhancer("mps")
    got = {}

    def fast(messages, limit, temperature, top_p, rep, ngram):
        got.update(limit=limit, temperature=temperature, rep=rep, ngram=ngram, system=messages[0]["content"][:20])
        return "a red fox sitting in deep snow under the pine trees at dusk"
    pe.fast = fast
    out = pe.enhance("fox, snow, pine trees, dusk", family="to_natural")   # (PyTorch never loads: none here)
    assert out.startswith("a red fox") and got["temperature"] == 0.3 and got["rep"] == 1.1 and got["ngram"] == 0
    assert got["limit"] == 150

    def broken(*a):
        raise RuntimeError("no MLX")
    pe.fast = broken
    try:
        pe.enhance("fox, snow", family="to_natural")
    except Exception:  # noqa: BLE001  (PyTorch isn't installed here: it got as far as trying it)
        pass
    assert pe.fast is broken  # fell back once: tried again next time
    try:
        pe.enhance("fox, snow", family="to_natural")
    except Exception:  # noqa: BLE001
        pass
    assert pe.fast is None  # twice: not again this session
