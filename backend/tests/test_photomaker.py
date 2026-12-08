"""👤 PhotoMaker V2: the trigger word, the expanded prompt and where the person's tokens are; style strength."""
import photomaker_v2 as P


class Tok:  # one token per word, a start token, padding to 77 (like CLIP's)
    model_max_length = 77

    def __init__(self):
        self.vocab = {}

    def _id(self, w):
        return self.vocab.setdefault(w, 100 + len(self.vocab))

    def __call__(self, text, padding=None, max_length=None, truncation=False, add_special_tokens=True):
        ids = [self._id(w) for w in text.replace(",", " ,").split()]
        if add_special_tokens:
            ids = [1] + ids + [2]
            ids = (ids + [0] * 77)[:77]

        class R:
            pass
        r = R()
        r.input_ids = ids
        return r


def test_trigger_is_added_after_the_person_word():
    assert P.split_prompt("a woman on a beach at sunset") == ("a woman img on a beach at sunset", "woman")
    assert P.split_prompt("portrait of a man img, studio light") == ("portrait of a man img, studio light", "man")
    assert P.split_prompt("a watercolour painting") == ("a person img, a watercolour painting", "person")
    try:
        P.split_prompt("a man img and a woman img")
        raise AssertionError
    except ValueError:
        pass


def test_text_only_and_expanded_prompt():
    p, c = P.split_prompt("a woman on a beach")
    assert P.text_only(p) == "a woman on a beach"
    assert P.id_prompt(p, c, 3) == "a woman woman woman woman woman woman on a beach"
    assert P.text_only("a man img, smiling") == "a man, smiling"


def test_class_mask_marks_the_repeated_words():
    t = Tok()
    p, c = P.split_prompt("a woman next to a woman statue")
    exp = P.id_prompt(p, c, 2)
    m = P.class_mask(t, exp, c, 2)
    assert len(m) == 77 and sum(m) == 4
    assert m.index(True) == 2  # (start token, "a", then the 4 copies; the statue's "woman" isn't marked)


def test_merge_step():
    assert P.merge_step(20, 30) == 6
    assert P.merge_step(50, 30) == 15
    assert P.merge_step(90, 30) == 18  # (at most 60 %)
    assert P.merge_step(0, 30) == 0
