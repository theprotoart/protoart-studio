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
    (r"\btesla\b(?!punk)", "electrical"), (r"\btwin peaks\b", "small-town surreal mystery"), (r"Roy Lichtenstein, Andy Warhol", "comic-panel pop"),
    (r"\bOBEY posters", "propaganda-style posters"), (r"iconic Great Wave", "iconic breaking waves"), (r"Van Gogh Museum", "museums"),
    (r"often for Pre-Raphaelites, Turner,", "often for Pre-Raphaelites, misty seascapes,"), (r"often for Rembrandt,", "often for golden chiaroscuro,"), (r"david lynch's creation", "dreamlike unease"),
]
CAMERA = [  # the Camera file: each make and model → the kind of camera it is
    (r"gopro|hero\d", "Action camera"), (r"hasselblad|gfx|645|pentax 645", "Medium-format camera"),
    (r"leica (m|q)|\bx100", "Rangefinder-style camera"), (r"instax|polaroid|instant", "Instant camera"),
    (r"coolpix p\d|sx\d|fz\d|powershot sx|bridge|finepix s", "Superzoom bridge camera"),
    (r"coolpix|powershot|rx100|finepix|cyber-shot|tough|g7 x|zs\d|tg-\d|lumix (tz|zs|lx)", "Compact camera"),
    (r"eos r|\bz ?\d|alpha|a7|a6\d|x-t|x-s|x-e|lumix (g|s)|e-m|om-|eos m|zv|nex|gh\d", "Mirrorless camera"),
    (r"eos|\bd\d{2,4}|rebel|k-\d|pentax|dslr|a99|a77", "DSLR camera"),
]
# blanks and copies of the original pack's (enhance = the Classic looks one); two left out for good: explicit sex mixed with
# schoolgirl / youthful cues (kjkjkjj, jinxed), which no switch makes OK
DROP_NAME = re.compile(r"^use these|^enhance$|^sai-enhance$|^sai-base$|^kjkjkjj|^jinxed", re.I)
# adult and gory styles stay, marked nsfw: they show only while Hide NSFW is off
ADULT = re.compile(r"\b(nude|naked|nsfw|erotic\w*|eroticism|porn\w*|lingerie|topless|nipples?|seductive|sensual|fetish\w*|bdsm|hentai|cleavage|"
                   r"boudoir|naturist|sex|sexual\w*|fuck\w*|breasts|tits|torture|tortured (?!souls)\w+|mutilat\w*|viscera|gore)\b", re.I)
# a sexual style may never carry a sign of youth
YOUTH = re.compile(r"\b(school|schoolgirl|uniform|teen\w*|young|youth|loli\w*|child\w*|kid|kids|minor|girlish|petite|underage|as-young\w*)\b", re.I)
SEXUAL = re.compile(r"\b(nude|naked|erotic\w*|eroticism|porn\w*|lingerie|topless|nipples?|seductive|sensual|fetish\w*|bdsm|hentai|boudoir|naturist|sex|sexual\w*|fuck\w*|breasts|tits)\b", re.I)
# (base name, lower case) → a rewrite: a plain name and, where the source was test junk or named an artist, a clean prompt
RW = {
    "lynching": ("Medical torture", "Horror", "{prompt}, medical torture, a grim surgical theatre, rusted instruments, restraints, horror", True),
    "twin peaks": ("Small-town surreal mystery", "Film & animation", "Small-town surreal mystery {prompt}, often for mystery, dreamlike unease, red curtains, damp pine forests, surreal imagery", False),
    "valve": ("Narrative game CGI", "Games", None, False),
    "wallace and gromit": ("British claymation comedy", "Film & animation", None, False),
    "hate crime": ("Haunted site of past violence", "Horror", "{prompt}, haunting scene of past violence, an empty place that still remembers, cold light, eerie stillness", False),
    "gustav klimt": ("Gilded Secession portrait", "Art movements", "{prompt} in decadent ornamental patterning, gold leaf, mandala-like designs, flat jewel-like mosaic backgrounds", False),
    "jean-honore fragonard": ("Rococo romance painting", "Art movements", "{prompt} in playful romance, Rococo delights, breezy brushwork, pastel gardens, pleasure-seeking aristocrats", False),
    "girlz": ("Gothic dress portrait", "Fashion", "{prompt}, gothic dress, facing the camera, detailed CGI character render, delicate hands, parted lips, close up", False),
    "gayz": ("1980s anime screencap", "Film & animation", "{prompt}, 1980s anime screencap, hand-painted cel animation, clean lines, highly detailed keyframe, simple background, intricately detailed eyes", False),
    "getting there": ("1980s anime screencap", "Film & animation", None, False),
    "greatz": ("1980s anime screencap", "Film & animation", None, False),
    "gsssggg": ("1980s anime, sunny day", "Film & animation", "{prompt}, 1980s anime screencap, bright sunny day, simple background, intricately detailed eyes and face, soft cel shading", False),
    "coolio": ("Hand-painted 3D anime", "Film & animation", "{prompt}, hand-painted textures on a high-resolution 3D anime model, keyframe, intricately detailed eyes, red lips, close up", False),
    "hoop": ("Anime profile portrait", "Film & animation", "{prompt}, face turned to the side, coat hanging over the arms, anime screencap, clean edges, hyper-detailed side of the face", False),
    "mkkk": ("Bright anime character art", "Film & animation", "{prompt}, high-quality digital anime artwork, brightly coloured hair, anime character design, soft features, vibrant anime colours, keyframe", False),
    "stfhgff": ("Elderly portrait photo", "Photo looks", "Photograph of {prompt}, subject in focus, an elderly face, natural light, fine skin detail", False),
    "fine": ("Fine art black and white photography", "Photo looks", None, False),
    "provocative": ("Provocative surreal photography", "Photo looks", None, False),
    "elegant": ("Elegant erotic photography", "Photo looks", None, True),
    "glamorous": ("Glamorous erotic photography", "Photo looks", None, True),
    "intimate": ("Intimate naturist photography", "Photo looks", None, True),
    "kool": ("1980s anime, adult tentacle", "Film & animation", "{prompt}, tentacle hentai, adult characters, 1980s anime screencap, clean lines, blu-ray remaster, intricately detailed eyes", True),
}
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
    out, seen_prompt, seen_name, dropped = [], {}, {}, collections.Counter()
    # 🎨 the artists file, renamed: each artist's look in plain words (packaging/tools/artist_looks.txt); same look → one style
    import unicodedata
    ACATS = {"P": "Painters' looks", "I": "Illustration & comics looks", "F": "Photographers' looks",
             "S": "Sculpture, design & architecture looks", "D": "Digital & concept art looks"}
    GENERIC = re.compile(r"^(fantasy|digital|painterly|realist|landscape|portrait|illustration|concept|art|painting|figure|cover|"
                         r"character|environment|surreal|abstract|expressive|dark|ethereal|colourful|bright|fantasy card|fantasy cover|editorial)"
                         r"(\s+(fantasy|digital|painterly|realist|landscape|portrait|illustration|concept|art|painting|figure|cover|character|environment|card|game|photography|photo|figure painting))*$", re.I)
    looks, ALOOK = {}, {}
    for ln in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "artist_looks.txt"), encoding="utf-8"):
        if not ln.strip() or ln.startswith("#"): continue
        artist, c, look, words = [x.strip() for x in ln.split("|", 3)]
        ALOOK.setdefault(unicodedata.normalize("NFC", artist).lower(), None)
        if GENERIC.match(look) or len(words.split()) < 3:
            dropped["artists too plain to describe (left out)"] += 1; continue
        if look.lower() in looks:
            ALOOK[unicodedata.normalize("NFC", artist).lower()] = looks[look.lower()]
            dropped["artists sharing a look (merged)"] += 1; continue
        cat = ACATS[c]
        if c == "P":  # (670 painters: split by era)
            t = look + " " + words
            if re.search(r"renaissance|baroque|rococo|gothic altar|medieval|flemish|dutch golden|dutch|venetian|mannerist|neoclassical|academic|victorian|"
                         r"pre-raphaelite|romantic|hudson river|biedermeier|18th|17th|old.master|court|altarpiece|fresco|still life|chiaroscuro|barbizon|salon|veduta|regency|colonial", t, re.I):
                cat = "Painters' looks: old masters to 1800s"
            elif re.search(r"impressionis|expressionis|cubis|fauv|symbolis|surreal|futuris|pointill|nabis|brücke|blue rider|art deco|modernis|precisionis|"
                           r"abstract|abstraction|colour field|color field|suprematis|constructivis|new objectivity|magic realism|ashcan|regionalis|naive|tonalist|"
                           r"luminist|secession|art nouveau|vorticist|rayonism|dada|purism|cobra|op art|pop art|metaphysical|neo-", t, re.I):
                cat = "Painters' looks: modern movements"
            else:
                cat = "Painters' looks: contemporary & other"
        S = {"name": look, "cat": cat, "pre": "", "post": ", " + words, "neg": "", "aka": []}
        if ADULT.search(look + " " + words): S["nsfw"] = True
        looks[look.lower()] = S
        ALOOK[unicodedata.normalize("NFC", artist).lower()] = S
    art = json.load(open(os.path.join(SRC, "sdxl_styles_artists.json"), encoding="utf-8"))
    described = {unicodedata.normalize("NFC", ln.split("|")[0].strip()) for ln in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "artist_looks.txt"), encoding="utf-8") if "|" in ln}
    dropped["artists not described (writers, film makers, others)"] += sum(1 for x in art if s(x.get("prompt")) and unicodedata.normalize("NFC", s(x.get("name")).strip()) not in described)
    for f, cat0 in FILES:
        for x in json.load(open(os.path.join(SRC, f"sdxl_styles_{f}.json"), encoding="utf-8")):
            raw_name, prompt, neg = s(x.get("name")), s(x.get("prompt")), s(x.get("negative_prompt"))
            if not prompt.strip() or raw_name.lower().startswith("none") or raw_name == "No option":
                continue
            base = re.sub(r"^(mh|misc)[- ]", "", raw_name).split("_")[0].strip().lower()
            if DROP_NAME.search(base):
                dropped["left out (blank, copies, or sex with youthful cues)"] += 1; continue
            rw = RW.get(base)
            if rw and rw[2]: prompt = rw[2]
            nsfw = bool(rw[3]) if rw else bool(ADULT.search(raw_name + " " + prompt))
            if nsfw and SEXUAL.search(raw_name + " " + prompt) and YOUTH.search(raw_name + " " + prompt):
                dropped["left out (blank, copies, or sex with youthful cues)"] += 1; continue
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
            if rw: name, cat = rw[0], rw[1]
            al = False if rw else ALOOK.get(unicodedata.normalize("NFC", re.sub(r"^(mh|misc)[- ]", "", raw_name).split("_")[0].strip()).lower(), False)
            if al is None:  # (an artist we left out: the style goes too)
                dropped["artists not described (writers, film makers, others)"] += 1; continue
            if al:
                name, cat = al["name"], al["cat"]; al["used"] = True
            if re.match(r"(Sub|Under|Underground) ", name):  # the 400 underground-city styles: their own category
                name, cat = re.sub(r"^(Sub|Under|Underground) ", "Underground ", name), "Underground cities"
                prompt = re.sub(r"^\W*(Sub|Under|Underground) ", "Underground ", prompt.strip())
            p, n = tidy(prompt), tidy(neg)
            if not p or not name:
                continue
            key = re.sub(r"[^a-z0-9]+", " ", p.lower().replace("{prompt}", " ")).strip()
            nkey = (cat, name.lower())
            if key in seen_prompt or nkey in seen_name:
                first = seen_prompt.get(key) or seen_name.get(nkey)
                alt = tidy_name(re.sub(r"^[A-Za-z]+-", "", raw_name).split("_")[0], f)
                alt = re.sub(r"\b(Uncategorized|Variant)\b", "", alt).strip(" -")
                if first and not rw and not RW.get(first["name"].lower()) and first["name"] not in {v[0] for v in RW.values()} and len(alt) > 2 and alt.lower() not in (first["name"].lower(), *[x.lower() for x in first["aka"]]) and alt.lower() not in first["name"].lower():
                    first["aka"].append(alt)  # (its other names: still found by search)
                dropped["duplicates (word-for-word the same prompt)"] += 1; continue
            if "{prompt}" in p:
                pre, post = p.split("{prompt}", 1)
                pre, post = pre.rstrip(" ,") + (" " if pre.strip() else ""), post.lstrip(" ")
                post = ("" if not post.strip() else (post if post[0] in ".,;" else (" " if re.match(r"(in|with|by|as|on|under|of)\b", post) else ", ") + post))
                post = post.replace("{prompt}", "")
            else:
                pre, post = "", ". " + p
            if cat == "Horror" and not SPOOKY.search(name + " " + p):
                cat = "More looks"  # (the horror file is mostly a copy of the mixed one: only the spooky ones are Horror)
            S = {"name": name, "cat": cat, "pre": pre, "post": post.rstrip(" ,"), "neg": n, "aka": []}
            if nsfw: S["nsfw"] = True
            seen_prompt[key] = S; seen_name[nkey] = S
            out.append(S)
    for S in looks.values():
        if not S.pop("used", False): out.append(S)
    # no artist's name anywhere: not in a style's words, nor among the old names search knows
    full = sorted({k for k in ALOOK if len(k.split()) > 1 or "." in k}, key=len, reverse=True)
    NAMES = re.compile(r"\b(" + "|".join(re.escape(k) for k in full) + r")('s)?\b", re.I)
    for S in out:
        for k in ("pre", "post", "neg"):
            t = re.sub(r"\bH\.P\. Lovecraft\b", "cosmic horror", S[k])
            t = NAMES.sub("", t)
            S[k] = re.sub(r"\s+([,.])", r"\1", re.sub(r"[ \t]{2,}", " ", t)).lstrip() if k != "pre" else re.sub(r"[ \t]{2,}", " ", t).lstrip()
        S["name"] = re.sub(r"\bH\.P\. Lovecraft\b", "Cosmic horror", S["name"])
        S["aka"] = [a for a in S["aka"] if not NAMES.search(a) and a.lower() not in ALOOK]
    for S in out: S.pop("used", None)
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
    for S in out:  # RuleOfThirds → Rule of thirds
        if re.fullmatch(r"[A-Z][a-z]+(?:[A-Z][a-z]+)+", S["name"]):
            w = re.findall(r"[A-Z][a-z]+", S["name"]); S["name"] = " ".join([w[0]] + [x.lower() for x in w[1:]])
        if S["name"] == "Hdr": S["name"] = "HDR photo"
    seen2, kept = set(), []
    for S in out:  # (sorting can put two of the same name in one category: the first stays)
        k = (S["cat"], S["name"].lower())
        if k not in seen2: seen2.add(k); kept.append(S)
    dropped["duplicates (word-for-word the same prompt)"] += len(out) - len(kept); out[:] = kept
    # the Camera file: a dozen kinds of camera, not a hundred models
    cams, keep = set(), []
    for S in out:
        if S["cat"] == "Camera":
            if S["name"] in cams: dropped["camera models folded into their kind"] += 1; continue
            cams.add(S["name"]); S["pre"] = "Photograph of "
            S["post"] = ", taken with " + ("an " if S["name"][0].lower() in "aeiou" else "a ") + S["name"].lower()
        keep.append(S)
    out = sorted(keep, key=lambda S: (S["cat"], S["name"].lower()))
    banned = re.compile(r"ghibli|disney|pixar|aardman|laika|zelda|\bmario\b|pok[eé]mon|minecraft|\bgta\b|street ?fighter|vogue|hogwarts|gotham|\bcanon\b|nikon|\bsony\b|fujifilm|leica|hasselblad|(?<!mount )olympus|panasonic|gopro|rumiko|togashi|\bdal[ií]\b|hentai|erotic|klimt|fragonard|"
                        r"rembrandt|picasso|van gogh|monet|warhol|banksy|mucha|lichtenstein|vermeer|caravaggio|michelangelo|basquiat|kahlo|hokusai|"
                        r"\bescher|magritte|matisse|pollock|rothko|giger|frazetta|rockwell|moebius|miyazaki|\bobey\b|\bvalve\b|gromit|\bturner\b|rutkowski", re.I)
    for S in out:
        if not S["aka"]: del S["aka"]
    sfw_only = re.compile(r"hentai|erotic", re.I)  # (words only an NSFW style may use)
    bad = [S for S in out if banned.search(re.sub(sfw_only, "", S["name"] + " " + S["pre"] + " " + S["post"]) if S.get("nsfw") else S["name"] + " " + S["pre"] + " " + S["post"])
           or (not S.get("nsfw") and SEXUAL.search(S["name"] + " " + S["pre"] + " " + S["post"]))
           or (S.get("nsfw") and SEXUAL.search(S["name"] + " " + S["pre"] + " " + S["post"]) and YOUTH.search(S["name"] + " " + S["pre"] + " " + S["post"]))]
    assert not bad, [b["name"] for b in bad[:10]]
    cats = collections.Counter(S["cat"] for S in out)
    lic = open(os.path.join(SRC, "LICENSE"), encoding="utf-8").read().strip().replace("*/", "* /")
    head = ("/* 📚 Style library for 🎨 Styles: generated by packaging/tools/build_style_library.py from the SDXL Prompt Styler\n"
            " * files in wolfden/ComfyUi_PromptStylers, used and adapted with the authors' OK. Thanks to twri, wolfden and\n"
            " * Three Headed Monkey. Adapted for Protoart Studio: artists, brands, franchises and adult styles left out or renamed,\n"
            " * cleaned for FLUX.2 Klein / Z-Image (no SDXL weights or filler). The original licence, in full:\n *\n"
            + "\n".join(" * " + ln if ln else " *" for ln in lic.splitlines()) + "\n */\n")
    js = head + "window.LIB_STYLES = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n"
    safe = collections.Counter(S["cat"] for S in out if not S.get("nsfw"))
    js += "window.LIB_STYLE_CATS = " + json.dumps([[c, n, safe[c]] for c, n in sorted(cats.items())], ensure_ascii=False) + ";  // [category, all, without NSFW]\n"
    open(OUT, "w", encoding="utf-8").write(js)
    print(len(out), "styles in", len(cats), "categories ·", dict(dropped), "·", os.path.getsize(OUT) // 1024, "KB")
    print(sorted(cats.items(), key=lambda kv: -kv[1]))

if __name__ == "__main__":
    main()
