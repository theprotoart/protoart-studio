"""📜 Can I sell what I make with it? A plain answer for each model, from its licence (the "license" in engine.MODELS).

  ok       ✅ pictures may be used commercially (Apache-2.0, MIT, CreativeML OpenRAIL: these still forbid some uses)
  terms    📜 commercial use with conditions (a revenue limit, countries left out, credit): read the terms first
  nc       🚫 personal and research use only
  unknown  ❔ not known (your own files, models added from Hugging Face): check the page you got it from

This is a reading of each licence's headline terms, not legal advice: the badge links to the licence's own name, and
the note says what to check.
"""
import re

# (pattern on the licence text, use, note): the first match wins
_RULES = [
    (r"minimax", "terms", "Free for commercial use under US$20 million yearly revenue, with credit. Not covered in the "
                          "US, EU, UK or South Korea: there, selling what you make needs MiniMax's paid licence."),
    (r"krea", "terms", "Free for commercial use by individuals and small teams; bigger companies need Krea's enterprise "
                       "licence, and anyone offering it to others must filter what it makes. Read Krea's terms."),
    (r"kommunity|under us\$", "terms", "Commercial use only under the revenue limit in its licence; otherwise personal "
                                       "use. Read the licence before selling pictures."),
    (r"non-?commercial|\bnc\b|by-nc|research", "nc", "Personal and research use only: don't sell pictures made with it "
                                                     "or use them in paid work."),
    (r"community", "terms", "Its own community licence: commercial use has conditions. Read it before selling pictures."),
    (r"open ?rail", "ok", "OK to use your pictures commercially. The licence forbids some uses (harming people, "
                        "impersonation, deceiving others)."),
    (r"apache|\bmit\b|bsd|cc0|cc[ -]by(?!-nc)", "ok", "OK to use your pictures commercially."),
]

LABELS = {"ok": "✅ OK to sell", "terms": "📜 Conditions", "nc": "🚫 Personal only", "unknown": "❔ Licence unknown"}


def classify(licence):
    """{"use": ok / terms / nc / unknown, "label": the badge, "note": one sentence}."""
    text = str(licence or "").strip()
    if text:
        for pat, use, note in _RULES:
            if re.search(pat, text, re.I):
                return {"use": use, "label": LABELS[use], "note": note}
    return {"use": "unknown", "label": LABELS["unknown"],
            "note": "Not known here: check the page you got it from (Civitai and Hugging Face show the licence on the "
                    "model's page) before selling pictures."}


def for_spec(spec, model_id=""):
    """The answer for a model of engine.all_models(): your own files and added models are unknown unless they say."""
    lic = spec.get("license") or spec.get("licence")
    out = classify(lic)
    out["licence"] = str(lic or "")
    return out
