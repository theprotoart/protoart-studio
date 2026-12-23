"""📚 Builds app/renderer/style_library.js (the 🎨 Styles → 📚 Library tab) from the SDXL Prompt Styler JSON files in
wolfden/ComfyUi_PromptStylers (MIT, Copyright (c) 2023 twri; used and adapted with the authors' OK).

    python3 packaging/tools/build_style_library.py <path to the cloned ComfyUi_PromptStylers repo>

What it does to them (so they suit FLUX.2 Klein, Z-Image and the other new models as well as SD/SDXL):
  · left out: the artists file (styles named after real artists), adult styles, a few hateful/torture ones, the
    instructions line, and every duplicate (the same prompt in several files, "Variant" / "(2)" copies, …)
  · brand, studio, game and franchise names (cameras, animation studios, games, fictional places, magazines) and the
    few artists named inside prompts are replaced by plain descriptions of the look, in the names and the prompts
  · cleaned: SDXL weights "(word:1.2)" and extra brackets, <hypernet:…> / <lora:…> tags, "RTX, 8k, 3840 x 2160" filler,
    double spaces and stray commas; names lose creators' tag prefixes and underscores
  · each becomes {name, cat, pre, post, neg}: your prompt goes between pre and post (a style with no {prompt} slot goes
    after your words); neg is used only on models that read a negative prompt
"""
import json, os, re, sys, collections

SRC = sys.argv[1] if len(sys.argv) > 1 else "/tmp/stylers/repo"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "app", "renderer", "style_library.js")

FILES = [  # (file, category) in the order they're read: the first copy of a prompt wins
    ("original", None), ("lighting", "Lighting"), ("mood", "Mood"), ("tod", "Time of day"), ("themes", "Themes"),
    ("subject", "Subject"), ("environment", "Environment"), ("composition", "Composition"), ("filter", "Filters"),
    ("depth", "Focus & depth"), ("focus", "Focus & depth"), ("camera", "Camera"), ("fashion", "Fashion"),
    ("sports", "Sports"), ("street", "Street"), ("wildlife", "Wildlife"), ("fs", "Fantasy settings"),
    ("mc", "Mythical creatures"), ("wyvern", "Wyverns"), ("cs", "Cyberpunk surrealism"), ("sr", "Steampunk"),
    ("qr", "Quantum realism"), ("gothrev", "Gothic revival"), ("celticart", "Celtic art"),
    ("irishfolkart", "Irish folk art"), ("viking", "Viking art"), ("contempnordic", "Nordic contemporary"),
    ("iclandiccontemp", "Icelandic contemporary"), ("romanticnat", "Romantic nationalism"),
    ("impressionism", "Impressionism"), ("surrealism", "Surrealism"), ("horror", "Horror"), ("mh", None), ("misc", None),
]
PREFIX_CAT = {"sai": "Classic looks", "artstyle": "Art movements", "futuristic": "Futuristic", "game": "Games",
              "misc": "More looks", "papercraft": "Papercraft", "photo": "Photo looks", "ads": "Advertising"}
SUFFIX_CAT = {"Location": "Places", "Uncategorized": "More looks", "Retro": "Retro", "Portraiture": "Portraits",
              "Photography": "Photo looks", "Architecture": "Architecture", "Horror": "Horror", "Animation": "Animation",
              "Occult": "Occult", "Gothic": "Gothic", "Culture": "Culture", "Surrealism": "Surrealism",
              "Still Life": "Still life", "Sci-Fi": "Sci-fi", "Digital Media": "Digital media", "Fashion": "Fashion",
              "Fantasy": "Fantasy", "Tattoo Art": "Tattoo art", "Nature": "Nature & landscape", "Landscape": "Nature & landscape",
              "Games": "Games", "Sculpture": "Sculpture", "Horror & Dark": "Horror", "Graffiti": "Street",
              "Folk Art": "Folk art", "Dystopia": "Sci-fi", "Comics": "Comics", "Lifestyle": "Lifestyle", "Event": "Lifestyle",
              "Pop Culture": "Culture", "Artist": "More looks"}

# brand / studio / game / franchise / artist names → a plain description of the look (names and prompts, any case)
RENAME = [
    (r"studio ghibli", "hand-painted Japanese anime film"), (r"\bghibli\b", "hand-painted Japanese anime film"),
    (r"disney animation", "classic hand-drawn animated feature"), (r"\bdisney(land)?\b", "classic animated feature"),
    (r"\bpixar\b", "3D animated feature film"), (r"\baardman\b", "claymation"), (r"\blaika\b", "stop-motion film"),
    (r"\btoei\b", "classic TV anime"), (r"\bupa\b", "1950s limited animation"), (r"\bxilam\b", "French cartoon"),
    (r"\bankama\b", "French flash animation"), (r"my little pony", "pastel cartoon pony"),
    (r"bubble bobble", "cute bubble arcade game"), (r"super mario|\bmario\b", "colourful platform game"),
    (r"the legend of zelda|\bzelda\b", "top-down fantasy adventure game"), (r"pok[eé]mon", "creature-collecting game"),
    (r"minecraft", "blocky voxel game"), (r"grand theft auto|\bgta\b", "open-world crime game"),
    (r"street ?fighter", "2D arcade fighting game"), (r"\bsnatcher\b", "1980s cyberpunk adventure game"),
    (r"\bvogue\b", "high-fashion magazine"), (r"bikini bottom", "undersea cartoon town"),
    (r"gotham city|\bgotham\b", "gothic crime city"), (r"\bbatman\b", "a caped vigilante"), (r"\bsuperman\b", "a caped hero"),
    (r"\bhogwarts\b", "wizarding school castle"), (r"harry potter", "boy wizard"), (r"middle-earth", "epic fantasy realm"),
    (r"lord of the rings", "epic fantasy saga"), (r"unreal engine( \d)?", "real-time 3D render"),
    (r"octane( render)?", "3D render"), (r"world cup", "international football tournament"),
    (r"\b(salvador )?dal[ií]'?s?\b", "surrealist"), (r"rumiko takahashi|yoshihiro togashi|tomomi mochizuki|tsutomu shibayama", "1980s manga artists"),
    (r"\btesla\b(?!punk)", "electrical"), (r"\bsub anaheim\b", "Sub Orange Grove"),
]
CAMERA = [  # the Camera file: each make and model → the kind of camera it is
    (r"gopro|hero\d", "Action camera"), (r"hasselblad|gfx|645|pentax 645", "Medium-format camera"),
    (r"leica (m|q)|\bx100", "Rangefinder-style camera"), (r"instax|polaroid|instant", "Instant camera"),
    (r"coolpix p\d|sx\d|fz\d|powershot sx|bridge|finepix s", "Superzoom bridge camera"),
    (r"coolpix|powershot|rx100|finepix|cyber-shot|tough|g7 x|zs\d|tg-\d|lumix (tz|zs|lx)", "Compact camera"),
    (r"eos r|\bz ?\d|alpha|a7|a6\d|x-t|x-s|x-e|lumix (g|s)|e-m|om-|eos m|zv|nex|gh\d", "Mirrorless camera"),
    (r"eos|\bd\d{2,4}|rebel|k-\d|pentax|dslr|a99|a77", "DSLR camera"),
]
DROP_NAME = re.compile(r"klimt|fragonard|hate crime|tortur|erotic|naturist|boudoir|hentai|\bsex|nude|naked|^use these|^enhance$|^sai-enhance$|^sai-base$|girlz", re.I)
ADULT = re.compile(r"\b(nude|naked|nsfw|erotic\w*|porn|lingerie|topless|nipple|seductive|sensual|fetish|bdsm|hentai|cleavage)\b", re.I)
JUNK = [r"<[^>]*>", r"\bRTX\b,?", r"Ray Tracing On,?", r"\b\d{3,4} ?x ?\d{3,4}( pixels)?,?", r"\b(4|8|16)k( resolution)?\b,?",
        r"\(f_stop [\d.]+\),?", r"\(focal_length [\d.]+\),?", r"trending on artstation,?", r"\bartstation\b,?", r"\bdeviantart\b,?",
        r"Excrement and ", r"\bExcrement\b,?"]

SPOOKY = re.compile(r"horror|creep|eerie|sinister|haunt|ghost|zombie|vampire|demon|blood|skull|macabre|grotesque|terror|nightmare|undead|corpse|witch|occult|monster|spook|curse|ominous|ritual|grave|cemetery|werewolf|scream|dread|rot|decay|fiend|possess|asylum|ghoul|wraith|phantom|crypt|mummy|reaper|plague|cult|evil|sinister|gore|fear|menac|unsettling|nightmar", re.I)

def s(v): return v if isinstance(v, str) else ""

def tidy(t):
    t = s(t)
    for j in JUNK: t = re.sub(j, "", t, flags=re.I)
    for a, b in RENAME: t = re.sub(a, b, t, flags=re.I)
    for _ in range(3): t = re.sub(r"\(([^()]*?):\s*[\d.]+\)", r"\1", t)  # (word:1.2) → word
    t = re.sub(r"[()\[\]]", "", t)                                       # the rest of SDXL's brackets
    t = re.sub(r"\s+,", ",", t); t = re.sub(r",\s*,+", ",", t); t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip(" ,;")

def tidy_name(n, file):
    n = s(n).strip()
    n = re.sub(r"^[a-z]{3,10}_(?=[A-Z])", "", n)              # creators' tag prefixes (carpint_, citz_, …)
    n = re.sub(r"\s*Variant\b", "", n); n = re.sub(r"\s*\(\d\)", "", n)
    for a, b in RENAME: n = re.sub(a, b, n, flags=re.I)
    if file == "camera":
        low = n.lower()
        n = next((b for a, b in CAMERA if re.search(a, low)), "Digital camera")
    return re.sub(r"\s{2,}", " ", n.replace("_", " ")).strip(" -")

def main():
    out, seen_prompt, seen_name, dropped = [], set(), set(), collections.Counter()
    for f, cat0 in FILES:
        for x in json.load(open(os.path.join(SRC, f"sdxl_styles_{f}.json"), encoding="utf-8")):
            raw_name, prompt, neg = s(x.get("name")), s(x.get("prompt")), s(x.get("negative_prompt"))
            if not prompt.strip() or raw_name.lower().startswith("none") or raw_name == "No option":
                continue
            if DROP_NAME.search(raw_name) or ADULT.search(raw_name + " " + prompt):
                dropped["left out (adult / hateful / junk)"] += 1; continue
            cat = cat0
            name_part = raw_name
            if cat is None:  # Mile High / misc / original: the category from the name's prefix or suffix
                m = re.match(r"^([a-z]+)-(.+)$", raw_name)
                if m and m.group(1) in PREFIX_CAT:
                    cat, name_part = PREFIX_CAT[m.group(1)], m.group(2)
                else:
                    parts = [p for p in raw_name.split("_")]
                    tail = [p for p in parts[1:] if p]
                    cat = next((SUFFIX_CAT[p] for p in tail if p in SUFFIX_CAT), "More looks")
                    name_part = parts[0] if len(parts) > 1 and parts[0] else raw_name
            name = tidy_name(name_part, f)
            name = name[:1].upper() + name[1:]
            p, n = tidy(prompt), tidy(neg)
            if not p or not name:
                continue
            key = re.sub(r"[^a-z0-9]+", " ", p.lower().replace("{prompt}", " ")).strip()
            nkey = (cat, name.lower())
            if key in seen_prompt or nkey in seen_name:
                dropped["duplicates"] += 1; continue
            seen_prompt.add(key); seen_name.add(nkey)
            if "{prompt}" in p:
                pre, post = p.split("{prompt}", 1)
                pre, post = pre.rstrip(" ,") + (" " if pre.strip() else ""), post.lstrip(" ")
                post = ("" if not post.strip() else (post if post[0] in ".,;" else ", " + post))
                post = post.replace("{prompt}", "")
            else:
                pre, post = "", ". " + p
            if cat == "Horror" and not SPOOKY.search(name + " " + p):
                cat = "More looks"  # (the horror file is mostly a copy of the mixed one: only the spooky ones are Horror)
            out.append({"name": name, "cat": cat, "pre": pre, "post": post.rstrip(" ,"), "neg": n})
    MERGE = {"Portraits": "Art movements", "Fantasy": "Fantasy settings", "Gothic": "Gothic revival", "Occult": "Horror", "Nature & landscape": "Environment",
             "Sculpture": "Art movements", "Tattoo art": "Art movements", "Digital media": "Art movements", "Lifestyle": "More looks",
             "Animation": "Classic looks", "Folk art": "Irish folk art" if False else "Culture"}
    for S in out: S["cat"] = MERGE.get(S["cat"], S["cat"])
    SORT = [  # "More looks" (1,300 from the mixed files) sorted by what the name says
        (r"^Art for\b", "Art for a purpose"), (r"\bmusic\b|\bjazz\b|\bblues\b|\brock\b|\bhip.?hop\b|\bopera\b", "Music"),
        (r"^(Sub|Under|Underground) ", "Places"), (r"photograph|\bphoto\b|camera|lens", "Photo looks"),
        (r"architect|interior|building|city\b|house|temple|cathedral", "Architecture"), (r"fashion|dress|clothing|wear\b|jacket|textile", "Fashion"),
        (r"film|cinema|movie|animation|cartoon|comic|manga|anime|storyboard|stop.motion", "Film & animation"),
        (r"poster|print|typograph|graphic|design|logo|flyer|card\b|signage|sign\b|label", "Design & print"),
        (r"sculpt|craft|weav|bead|mask|pottery|ceramic|carv|quilt|origami|paper|wood|glass|metal|textile|embroider", "Crafts & sculpture"),
        (r"ism\b|realism|expression|impression|cubis|surreal|nouveau|deco|bauhaus|baroque|rococo|renaissance|romantic|gothic|minimal|abstract|pop art|dada|brut|painting|school\b|movement", "Art movements"),
        (r"african|asian|native|indigenous|aztec|maya|egypt|japanese|chinese|indian|mexican|celtic|nordic|tribal|folk|aboriginal|islamic|persian|polynesian|tiki|luau", "Culture"),
        (r"cyber|sci.?fi|futur|robot|space|galact|tech|mech|digital|vr\b|\bar\b|virtual|glitch|data|internet|vapor", "Sci-fi"),
    ]
    for S in out:
        if S["cat"] == "More looks":
            S["cat"] = next((c for r, c in SORT if re.search(r, S["name"], re.I)), "More looks")
    JUNK_NAMES = {"stfhgff", "gayz", "hoop", "coolio", "greatz", "gsssggg", "jinxed", "mkkk", "getting there", "kjkjkjj", "fine", "provocative"}
    n0 = len(out)
    out[:] = [S for S in out if S["name"].lower() not in JUNK_NAMES and not re.match(r"(Sub|Under|Underground) ", S["name"])]  # (test names; the Sub/Under city triplets)
    dropped["left out (adult / hateful / junk)"] += n0 - len(out)
    for S in out:  # RuleOfThirds → Rule of thirds
        if re.fullmatch(r"[A-Z][a-z]+(?:[A-Z][a-z]+)+", S["name"]):
            w = re.findall(r"[A-Z][a-z]+", S["name"]); S["name"] = " ".join([w[0]] + [x.lower() for x in w[1:]])
        if S["name"] == "Hdr": S["name"] = "HDR photo"
    seen2, kept = set(), []
    for S in out:  # (sorting can put two of the same name in one category: the first stays)
        k = (S["cat"], S["name"].lower())
        if k not in seen2: seen2.add(k); kept.append(S)
    dropped["duplicates"] += len(out) - len(kept); out[:] = kept
    # the Camera file: a dozen kinds of camera, not a hundred models
    cams, keep = set(), []
    for S in out:
        if S["cat"] == "Camera":
            if S["name"] in cams: dropped["duplicates"] += 1; continue
            cams.add(S["name"]); S["pre"] = "Photograph of "
            S["post"] = ", taken with " + ("an " if S["name"][0].lower() in "aeiou" else "a ") + S["name"].lower()
        keep.append(S)
    out = sorted(keep, key=lambda S: (S["cat"], S["name"].lower()))
    banned = re.compile(r"ghibli|disney|pixar|aardman|laika|zelda|\bmario\b|pok[eé]mon|minecraft|\bgta\b|street ?fighter|vogue|hogwarts|gotham|\bcanon\b|nikon|\bsony\b|fujifilm|leica|hasselblad|(?<!mount )olympus|panasonic|gopro|rumiko|togashi|\bdal[ií]\b|hentai|erotic|klimt|fragonard", re.I)
    bad = [S for S in out if banned.search(S["name"] + " " + S["pre"] + " " + S["post"])]
    assert not bad, [b["name"] for b in bad[:10]]
    cats = collections.Counter(S["cat"] for S in out)
    lic = open(os.path.join(SRC, "LICENSE"), encoding="utf-8").read().strip().replace("*/", "* /")
    head = ("/* 📚 Style library for 🎨 Styles: generated by packaging/tools/build_style_library.py from the SDXL Prompt Styler\n"
            " * files in wolfden/ComfyUi_PromptStylers, used and adapted with the authors' OK. Thanks to twri, wolfden and\n"
            " * Three Headed Monkey. Adapted for Protoart Studio: artists, brands, franchises and adult styles left out or renamed,\n"
            " * cleaned for FLUX.2 Klein / Z-Image (no SDXL weights or filler). The original licence, in full:\n *\n"
            + "\n".join(" * " + ln if ln else " *" for ln in lic.splitlines()) + "\n */\n")
    js = head + "window.LIB_STYLES = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n"
    js += "window.LIB_STYLE_CATS = " + json.dumps(sorted(cats.items()), ensure_ascii=False) + ";\n"
    open(OUT, "w", encoding="utf-8").write(js)
    print(len(out), "styles in", len(cats), "categories ·", dict(dropped), "·", os.path.getsize(OUT) // 1024, "KB")
    print(sorted(cats.items(), key=lambda kv: -kv[1]))

if __name__ == "__main__":
    main()
