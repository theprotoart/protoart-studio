"""📄 Prompts from a PDF: a prompt book, a guide or a list saved as PDF. Its text is read (pypdf, BSD licence,
installed into the app's own folder the first time it's needed) and the prompts in it are picked out:
- "Prompt: …" / "Positive prompt: …" (with its "Negative prompt: …" kept beside it),
- numbered or bulleted prompts ("1. a red fox in the snow, …"),
- quoted prompts (“…” / "…"),
- otherwise, paragraphs that read like prompts (several comma-separated descriptions).
Nothing is sent anywhere; pages that are only a picture (a photographed page) have no text to read."""
import re
import subprocess
import sys
from pathlib import Path

PYPDF = "pypdf>=5,<7"
MAX_PROMPTS = 300

LABEL = re.compile(r"^\s*(?:positive\s+)?prompt\s*(?:#?\s*\d+)?\s*[:：]\s*", re.I)
NEG = re.compile(r"(?:^|\s)negative(?:\s+prompt)?\s*[:：]\s*", re.I)
SETTINGS = re.compile(r"\b(?:steps|sampler|cfg scale|seed|size|model hash|model)\s*:\s*\S", re.I)
NUMBERED = re.compile(r"^\s*(?:\(?\d{1,3}[.)\]]|[•●▪◦\-–*])\s+")
TITLED = re.compile(r"^\s*\d{1,3}[.)]\s+(.+?)\s*$")


def _is_title(t):
    """A short name line ("The shark rider", "Titanic: the ship's bow"), not the start of a prompt sentence."""
    t = t.strip()
    return 1 <= len(t.split()) <= 10 and not re.search(r"[.,;!?]$", t) and t.count(",") <= 1


QUOTED = re.compile(r"[“\"]([^”\"]{25,1500})[”\"]")


def _lib_dir():
    import paths
    return paths.HOME / "pylib"


def _pypdf():
    try:
        import pypdf  # noqa: F401
        return pypdf
    except ImportError:
        pass
    d = _lib_dir()
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    try:
        import pypdf  # noqa: F401
        return pypdf
    except ImportError:
        pass
    d.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                        "--target", str(d), PYPDF], capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError("Couldn't install the PDF reader (it downloads once, about 1 MB): connect to the "
                           "internet and try again." + (f"\n{r.stderr.strip()[-300:]}" if r.stderr else ""))
    import importlib
    importlib.invalidate_caches()
    import pypdf
    return pypdf


def pdf_text(path, max_pages=400):
    """The PDF's text, one string per page."""
    pypdf = _pypdf()
    reader = pypdf.PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:  # noqa: BLE001
            raise ValueError("That PDF is password-protected: open it, save a copy without the password, and try again.")
    return [(p.extract_text() or "") for p in reader.pages[:max_pages]]


def _clean(t):
    t = t.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)  # a word split at the end of a line
    return t


def _flat(t):
    return re.sub(r"\s+", " ", t).strip(" \t\n\"“”'")


def _promptish(p):
    words = p.split()
    return 6 <= len(words) <= 400 and (p.count(",") >= 2 or len(words) >= 12) and not SETTINGS.search(p[:60])


MODES = ("auto", "labelled", "titled", "numbered", "quoted", "paragraphs", "lines")
# 🧹 Tidy: a field label at the start of a line or sentence ("Style & Aesthetic:", "Core Subjects:", "Lighting & Mood:")
FIELD = re.compile(r"(?:(?<=^)|(?<=[.!?”\"]\s)|(?<=\n))\s*[A-Z][A-Za-z&/'\- ]{1,38}:\s+")


def tidy(p):
    """A prompt written as labelled fields, joined into one flowing description: the labels go, each field ends with
    a full stop, spaces are tidied."""
    parts = [x.strip(" .;") for x in FIELD.split(p) if x.strip(" .;")]
    out = ". ".join(parts)
    out = re.sub(r"\s+", " ", out).strip()
    return out + ("" if re.search(r"[.!?”\"]$", out) else ".") if out else p


def _paragraphs(lines):
    """Paragraphs in PDF text with no blank lines between them: one ends at a blank line, or at a line that ends a
    sentence and is clearly shorter than the full lines around it (a paragraph's last line)."""
    width = max((len(l.strip()) for l in lines), default=0)
    paras, cur = [], []
    for line in lines:
        st = line.strip()
        if not st:
            if cur:
                paras.append(" ".join(cur))
                cur = []
            continue
        cur.append(st)
        if re.search(r"[.!?”\"]$", st) and len(st) < 0.8 * width:
            paras.append(" ".join(cur))
            cur = []
    if cur:
        paras.append(" ".join(cur))
    return paras


def find_prompts(text, mode="auto"):
    """[{"prompt", "negative", "name"}] found in the text, in order, each once. `mode` picks one way of reading
    (MODES); "auto" tries them in turn."""
    mode = mode if mode in MODES else "auto"
    use = lambda m: mode in ("auto", m)  # noqa: E731
    text = _clean(text)
    out = []
    lines = [l.rstrip() for l in text.splitlines()]

    # 1. labelled: "Prompt: …" up to the next label, a blank line or a settings line; "Negative prompt: …" beside it
    labelled, cur, part = [], None, None
    for line in lines + [""]:
        if LABEL.match(line):
            if cur:
                labelled.append(cur)
            cur, part = {"prompt": LABEL.sub("", line, count=1), "negative": ""}, "prompt"
            m = NEG.search(cur["prompt"])
            if m:
                cur["prompt"], cur["negative"], part = cur["prompt"][:m.start()], cur["prompt"][m.end():], "negative"
            continue
        if cur is None:
            continue
        m = NEG.match(line) or (NEG.search(line) if part == "prompt" else None)
        if m:
            cur["prompt"] += " " + line[:m.start()]
            cur["negative"] += " " + line[m.end():]
            part = "negative"
        elif not line.strip() or SETTINGS.match(line.strip()):
            labelled.append(cur)
            cur, part = None, None
        else:
            cur[part] += " " + line
    if use("labelled"):
        out += [{"prompt": _flat(x["prompt"]), "negative": _flat(x["negative"])} for x in labelled]

    if not out and use("titled"):
        # 2a. titled prompts: a short numbered title line, then its prompt paragraph ("01. The shark rider" ↵ "An
        # underwater photo of …"), as a prompt book or a doc saved as PDF has them. A PDF's text has no blank lines
        # between paragraphs, so a section heading after a finished sentence ("February: Love and drama") ends one
        titled, cur = [], None
        for line in lines + [""]:
            st = line.strip()
            m = TITLED.match(line)
            if m and _is_title(m.group(1)):
                if cur:
                    titled.append(cur)
                cur = {"name": _flat(m.group(1)), "text": ""}
            elif cur is None:
                continue
            elif not st or re.fullmatch(r"(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?", st, re.I):
                # a blank line ends it once its sentence is done (a page break mid-paragraph doesn't); page numbers skipped
                if st or not cur["text"] or not re.search(r"[.!?”\"]$", cur["text"].strip()):
                    continue
                titled.append(cur)
                cur = None
            elif cur["text"] and re.search(r"[.!?”\"]$", cur["text"].strip()) and _is_title(st) and len(st.split()) <= 8:
                titled.append(cur)  # a heading after the paragraph ended
                cur = None
            else:
                cur["text"] += " " + st
        if cur:
            titled.append(cur)
        found = [x for x in titled if _promptish(_flat(x["text"]))]
        if len(found) >= (1 if mode == "titled" else 2):
            out += [{"prompt": _flat(x["text"]), "negative": "", "name": x["name"]} for x in found]

    if not out and use("numbered"):
        # 2. numbered / bulleted items (a wrapped item carries on until the next number, bullet or blank line)
        items, cur = [], None
        for line in lines + [""]:
            if NUMBERED.match(line):
                if cur:
                    items.append(cur)
                cur = NUMBERED.sub("", line, count=1)
            elif cur is not None and line.strip():
                cur += " " + line
            elif cur is not None:
                items.append(cur)
                cur = None
        out += [{"prompt": _flat(x), "negative": ""} for x in items if _promptish(_flat(x))]

    if not out and use("quoted"):
        # 3. quoted prompts
        out += [{"prompt": _flat(m.group(1)), "negative": ""} for m in QUOTED.finditer(text) if _promptish(_flat(m.group(1)))]

    if not out and mode == "auto":
        # 4. paragraphs that read like prompts
        for para in re.split(r"\n\s*\n", text):
            p = _flat(para)
            if _promptish(p) and p.count(",") >= 3:
                out.append({"prompt": p, "negative": ""})

    if mode == "paragraphs":  # every paragraph of 6 or more words
        out += [{"prompt": _flat(p), "negative": ""} for p in _paragraphs(lines) if len(p.split()) >= 6]
    if mode == "lines":  # every line of 4 or more words, as it stands
        out += [{"prompt": _flat(l), "negative": ""} for l in lines if len(l.split()) >= 4]

    seen, unique = set(), []
    for x in out:
        k = x["prompt"].lower()
        if len(x["prompt"]) >= 12 and k not in seen:
            seen.add(k)
            unique.append({"prompt": x["prompt"][:4000], "negative": x["negative"][:4000], "name": x.get("name", "")[:60]})
    return unique[:MAX_PROMPTS]


def scan(path, mode="auto", tidy_up=False, tidy=None):
    p = Path(str(path or ""))
    if not p.is_file() or p.suffix.lower() != ".pdf":
        raise ValueError("Pick a .pdf file.")
    pages = pdf_text(p)
    text = "\n\n".join(pages)
    prompts = find_prompts(text, mode)
    if tidy_up or tidy:  # 🧹 labelled fields joined into one flowing prompt
        prompts = [dict(x, prompt=globals()["tidy"](x["prompt"])) for x in prompts]
    note = ""
    if not text.strip():
        note = ("This PDF has no text in it, only pictures of pages (a scan or photo): the app can't read those yet. "
                "Save it as text first (Preview → File → Export, or a PDF with selectable text).")
    elif not prompts:
        note = "No prompts found: the text didn't have “Prompt:” lines, a numbered list or prompt-like paragraphs."
    return {"name": p.name, "pages": len(pages), "prompts": prompts, "note": note, "mode": mode, "tidy": bool(tidy_up or tidy), "path": str(p)}
