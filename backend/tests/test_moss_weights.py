"""⚖️ MOSS-Image word weights (moss_weights.py): parsing, the masks, and how the worker uses them."""
import math

import moss_weights as W


def test_only_words_with_a_number_are_weights():
    plain, spans = W.parse("a woman in a (red leather jacket:1.4) holding a (hat:0.3), (85mm) lens")
    assert plain == "a woman in a red leather jacket holding a hat, (85mm) lens"
    assert spans == [(13, 31, 1.4), (42, 45, 0.3)]
    assert plain[13:31] == "red leather jacket" and plain[42:45] == "hat"
    assert W.parse("(dog:9)")[1] == [(0, 3, 3.0)] and W.parse("(dog:-5)")[1] == [(0, 3, -1.0)]  # kept in range
    assert W.parse("(dog:1.0)") == ("dog", [])  # (1 is no weight at all)
    assert not W.has_weights("a (very) nice day") and W.has_weights("a (very:1.2) nice day")


class _Tok:
    """A stand-in tokenizer: a chat template around the prompt, one token per word (with its offsets)."""
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        return "<|user|>\n" + msgs[0]["content"] + "\n<|assistant|>"

    def __call__(self, text, truncation=True, max_length=4096, return_offsets_mapping=False):
        import re
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        out = {"input_ids": list(range(len(spans)))}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out


def test_token_weights_and_masks():
    plain, spans = W.parse("a (red jacket:2) and a (hat:0.5)")
    w = W.token_weights(_Tok(), plain, spans)
    assert w == [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 0.5, 1.0]  # <|user|> a red jacket and a hat <|assistant|>
    bias, scale = W.masks(w)
    assert math.isclose(bias[2], math.log(2)) and bias[6] == 0 and scale[6] == 0.5 and scale[2] == 1.0


def test_the_negative_prompt_is_never_weighted():
    assert W.arm([1.0, 2.0, 1.0], negative_length=5) and W.STATE["length"] == 3 and W.STATE["boost"]
    assert not W.arm([1.0, 2.0, 1.0], negative_length=3) and W.STATE["weights"] is None  # same length: left off
    W.disarm()
    assert W.STATE["weights"] is None and W.STATE["keys"] is None


def test_the_worker_reads_prompts_without_the_numbers():
    src = open("moss_worker.py").read()
    assert "moss_weights.parse(prompt)" in src and "moss_weights.parse(a.get(\"negative_prompt\") or \"\")[0]" in src
    assert "moss_weights.install()" in src and "moss_weights.disarm()" in src
    assert 'not a.get("refs")' in src  # (editing with pictures: unweighted)
