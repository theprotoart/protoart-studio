"""🎬 Prompt guards for MiniMax-H3 video: short plain sentences added to a prompt against mistakes people reported on
MiniMax-H3 (it has no negative prompt, so a sentence in the prompt is the only way to ask it not to).

  ellipsis  "…" and "..." inside the spoken words become a comma or a full stop: ellipses make speech hard to
            understand (ComfyUI's H3 prompt guide). The only change ever made to the words someone says.
  spoken    someone speaks and nothing in the prompt sings: "Every line is spoken in a natural talking voice, not
            sung." (H3 sometimes sings every line)
  hands     hands in the shot and no rings, gloves or jewellery asked for: "Every hand in the shot is bare, with no
            rings or jewellery on any finger." (H3 adds wedding rings to bare hands)

Spoken words are what's inside H3's own <d>…</d> tags, or inside quotes ("…", “…”) when the prompt has a word for
speaking (says, asks, whispers…): a quoted sign or title isn't speech. Each sentence goes at the end of the
prompt, at most once, and never when the prompt already asks for the opposite.

These guards and their sentences come from Phosphene's h3_prompt_guards.py (MIT, github.com/mrbizarro/phosphene),
which chose these three by a matched-seed A/B; this is the app's own shorter version for plain prompts.
"""
import re

SPOKEN = "Every line is spoken in a natural talking voice, not sung."
HANDS = "Every hand in the shot is bare, with no rings or jewellery on any finger."

_SPEECH = re.compile(r"<d>(.*?)</d>|\"([^\"\n]{2,})\"|“([^”\n]{2,})”", re.I | re.S)
_ELLIPSIS = re.compile(r"\s*(?:\.\s?){2,}\.|\s*\.{2,}|\s*…+")
_SINGING = re.compile(
    r"(?<!birds )(?<!bird )\b(?:sing|sings|sang|sung|singing|chant\w*|singer\w*|songs?|lyrics?|choir|choral|rapp\w*|"
    r"serenade\w*|croon\w*|karaoke|a cappella|vocalist|vocals|melod\w*|opera\w*|aria|ballad|anthem|musical|hum\w*)\b",
    re.I)
_HANDS = re.compile(r"\b(?:hands?|fingers?|fingertips?|palms?|fists?|knuckles?|wrists?|thumbs?)\b", re.I)
_HANDHELD = re.compile(r"\bhand[- ]?held\b", re.I)
_JEWELLERY = re.compile(
    r"\b(?:rings?|wedding band|engagement|jewel\w*|bracelets?|bangles?|signet|gloves?|gloved|mittens?|manicure\w*|"
    r"nail polish|painted nails|tattoo\w*|wristwatch\w*|(?:a|his|her|their|gold|silver) watch|henna|bandage\w*)\b", re.I)


def _fix(words):
    def repl(m):
        before, after = words[:m.start()].rstrip(), words[m.end():]
        nxt = after.lstrip()[:1]
        if not before:
            return ""
        if not nxt:
            return "" if before[-1] in ".!?,;:" else "."
        if nxt in ".,!?;:":
            return ""
        if before[-1] in ".!?,;:":
            return "" if after[:1].isspace() else " "
        return ("." if nxt.isupper() else ",") + ("" if after[:1].isspace() else " ")
    return _ELLIPSIS.sub(repl, words).lstrip()


def fix_ellipses(prompt):
    """Ellipses inside the spoken words replaced; nothing else changes."""
    def span(m):
        whole = m.group(0)
        i = next(k for k in (1, 2, 3) if m.group(k) is not None)
        inner = m.group(i)
        if "…" not in inner and ".." not in inner and ". ." not in inner:
            return whole
        a, b = m.start(i) - m.start(0), m.end(i) - m.start(0)
        return whole[:a] + _fix(inner) + whole[b:]
    return _SPEECH.sub(span, prompt or "")


def _outside(prompt):
    return _SPEECH.sub(" ", prompt or "")


_SPEAKS = re.compile(r"\b(?:say|says|said|saying|ask\w*|whisper\w*|shout\w*|tell\w*|told|speak\w*|spoke|talk\w*|"
                     r"repl\w*|yell\w*|call\w* out|exclaim\w*|mutter\w*|announc\w*|dialogue|voice)\b", re.I)


def speaks(prompt):
    """Someone speaks: H3's <d> tags, or quoted words with a word for speaking (a quoted sign or title isn't speech)."""
    p = prompt or ""
    return bool(re.search(r"<d>", p, re.I)) or bool(_SPEECH.search(p) and _SPEAKS.search(_outside(p)))


def wanted(prompt):
    out = _outside(prompt)
    want = []
    if speaks(prompt) and not _SINGING.search(out):
        want.append("spoken")
    scene = _HANDHELD.sub(" ", out)
    if _HANDS.search(scene) and not _JEWELLERY.search(scene):
        want.append("hands")
    return want


def apply(prompt):
    """-> (the prompt with its guards, the guards used)."""
    p = (prompt or "").rstrip()
    used = []
    fixed = fix_ellipses(p)
    if fixed != p:
        used.append("ellipsis")
    p = fixed
    for g in wanted(p):
        sentence = {"spoken": SPOKEN, "hands": HANDS}[g]
        if sentence not in p:
            p = p + ("" if p.endswith((".", "!", "?")) else ".") + " " + sentence
            used.append(g)
    return p, used
