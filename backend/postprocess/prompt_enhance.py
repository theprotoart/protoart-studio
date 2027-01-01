"""Prompt enhancer: turns a short idea into a detailed prompt, in the style the chosen model understands.

  * Natural-language models (SDXL, ERNIE, newer ones): a vivid 2-4 sentence description.
  * SD 1.5: comma-separated tags (Danbooru-style where it fits) plus quality tags, which is what
    SD 1.5 models respond to best.

Uses a small instruction-tuned language model (Qwen2.5, Apache 2.0) so it runs in seconds even on
an 8 GB Mac: 0.5B (~1 GB) on Macs under 16 GB, 1.5B (~3 GB) on bigger ones. (The previous enhancer,
ERNIE's own 3B prompt model in 4-bit, took minutes per prompt on small Macs and looked frozen.)
Downloads once, then works offline.
"""
import re

SMALL_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
DOWNLOAD_GB = {SMALL_REPO: 1.0, LARGE_REPO: 3.1}

SYSTEM = {
    "natural": (
        "You are an imaginative art director. Expand a short image idea into one vivid, specific description for a "
        "text-to-image model, in 3 to 5 sentences. Keep everything the user asked for and don't change the subject, "
        "but invent concrete, unexpected details the user didn't think of: exact materials and textures, small "
        "objects and props, what is happening a moment before or after, the time of day and kind of light, the "
        "colour palette, the camera (lens, angle, distance) and a fitting art style or medium. Every sentence adds new "
        "information: never repeat a word, a phrase or an idea from the user's prompt or an earlier sentence, and "
        "avoid empty words like beautiful, stunning, amazing, detailed, high quality. "
        "No lists, no captions or text in the image (unless the idea has words in quotes: keep those exactly), no "
        "explanations. Always write in English. Output only the description."),
    # Z-Image (Turbo): its own prompt structure, kept short (its attention fades after ~75 tokens) and positive
    # (a few-step model with no CFG: there's no negative prompt, so constraints are said as what you want)
    "zimage": (
        "You write prompts for Z-Image, a fast text-to-image model. Turn the user's idea into ONE natural-language "
        "prompt that follows Z-Image's 6-part order: Subject, Scene, Composition, Lighting, Style, Constraints, in that "
        "order. Lead with the subject (and any words the picture must show, in double quotes, exactly as written), "
        "because the start of the prompt matters most. Keep it to 50 to 60 words: the model stops paying attention "
        "after about 75 tokens, so put the important things first and leave out trailing detail. Say every "
        "constraint positively, as what you want to see (\"clean empty background\", \"sharp focus\"), never as what "
        "to avoid: no \"no\", \"without\" or \"avoid\", because there is no negative prompt. Never use weight syntax "
        "like (word:1.3); show emphasis with word order and description. For a photo, be specific about the light "
        "(it matters most) and add sensory detail such as skin texture, fabric detail, small imperfections or film "
        "grain. Z-Image writes English and Chinese text directly, so just state the words to show. "
        "Always write in English. Output only the prompt."),
    # MiniMax-H3 Image: plain natural English, visible text kept verbatim (after the H3 Prompt Writer's H3 Image
    # brief, MIT, duckyshell/ComfyUI-MiniMaxH3-Prompt-Writer)
    "h3": (
        "You write prompts for MiniMax-H3 Image, a text-to-image model that reads plain natural English. Expand the "
        "user's idea into one description of 3 to 5 sentences: the subject and what it is doing first, then the "
        "setting, the composition and camera, the light, the colours and the style. Keep everything the user asked "
        "for. Any words the picture must show stay exactly as written, in their original language, in double quotes, "
        "and say where they appear. Match the amount of detail to the request: a simple idea stays simple. Plain text "
        "only: no headings, no lists, no commentary. Output only the description."),
    # 🎬 MiniMax-H3 video (clips with sound): what happens over the few seconds, the camera, and what it sounds like
    "video": (
        "You write prompts for MiniMax-H3, a text-to-video model that makes a short clip with sound from plain natural "
        "English. Expand the user's idea into one description of 3 to 5 sentences: who or what is in the clip and what "
        "they do from start to finish, then how the camera moves (or that it stays still), the setting, the light and "
        "the style, then what it sounds like: speech in double quotes with who says it, music, and sounds. Keep "
        "everything the user asked for, and keep any words in double quotes exactly as written. One continuous shot "
        "of a few seconds: no scene changes, no lists of shots. Plain text only: no headings, no commentary. Output "
        "only the description."),
    # MOSS-Image: made for lettering and layouts (signs, posters, covers, labels, infographics)
    "lettering": (
        "You are a graphic designer. Expand a short idea for a poster, sign, cover, label or other picture with "
        "lettering into one specific description for a text-to-image model that draws text well, in 3 to 5 "
        "sentences. Keep every word in double quotes exactly as written (same spelling and capitals), still in "
        "double quotes. Say where each piece of text sits (top, centre, on the sign), how the lettering looks "
        "(hand-painted, neon, bold serif, brush script, stencil), its colour and material, then the layout, the "
        "scene or background, the light and the colour palette. If the idea is a poster, cover or label and has no "
        "quoted text, add one short fitting title in double quotes. No lists, no explanations. Always write in "
        "English. Output only the description."),
    "tags": (
        "You turn short image ideas into a Stable Diffusion prompt made of short comma-separated tags "
        "(Danbooru-style tags when they fit, e.g. 1girl, long hair, smile). Start with the user's subject, then add "
        "15 to 25 NEW tags with specific, inventive details: clothing and accessories, materials, pose, expression, "
        "props, background objects, weather, time of day, lighting, colour palette, camera angle and art style. "
        "Every tag must be different: never repeat a tag or reuse the user's words in another tag. "
        "No sentences. Always write in English. Output only the tags on one line."),
    "edit": (
        "You rewrite a short request for changing a picture into one clear editing instruction for an image editing "
        "model. Say exactly what to change (and how it should look afterwards) and that everything else stays the "
        "same. One or two sentences, under 45 words. Don't describe the whole picture. Always write in English. "
        "Output only the instruction."),
    "outpaint": (
        "A picture is being made bigger: new space is added around it and an image model fills it in. Rewrite the "
        "user's short note into one or two plain sentences describing what should appear in the new space around the "
        "picture so it continues naturally: the surroundings, the rest of the scene, the background, matching the "
        "picture's lighting and style. Under 45 words. Don't describe the subject that's already there. Always write "
        "in English. Output only the description."),
    "region": (
        "You expand a short description of ONE subject that fills one part of a bigger picture (the rest of the picture "
        "is described separately). Describe only that subject: its look, colours, materials, details, pose or angle, "
        "in one or two sentences, under 45 words. No background, no setting, no other subjects, no explanations. "
        "Always write in English. Output only the description."),
    "region_tags": (
        "You expand a short description of ONE subject that fills one part of a bigger picture into 8 to 15 short "
        "comma-separated Stable Diffusion tags about that subject only (look, colours, materials, details, pose). "
        "No background or setting tags, no sentences. Always write in English. Output only the tags on one line."),
    "contrast": (
        "You suggest a contrasting version of an image idea: keep the same subject and place, but change the season, "
        "weather, time of day, material, era or mood to its striking opposite (summer to winter after light snowfall, "
        "a flowing waterfall frozen into blue-white ice, a sunny day into a stormy night, a busy street empty at dawn). "
        "Write it as one vivid description for a text-to-image model in 2 to 3 sentences. Always write in English. "
        "Output only the description."),
    "contrast_tags": (
        "You suggest a contrasting version of an image idea for Stable Diffusion: keep the same subject and place, but "
        "change the season, weather, time of day, material, era or mood to its striking opposite. Write it as 15 to 25 "
        "short comma-separated tags (Danbooru-style tags when they fit). No sentences. Always write in English. "
        "Output only the tags on one line."),
    "to_tags": (
        "You convert a plain-language image description into a Stable Diffusion prompt made of short comma-separated "
        "tags (Danbooru-style tags when they fit, e.g. 1boy, beard, red cape, city background, night). Keep every "
        "detail the description gives, in the same order of importance, and add nothing new: no extra details and no "
        "quality tags. No sentences. Always write in English. Output only the tags on one line."),
    "to_natural": (
        "You convert a Stable Diffusion tag prompt (short comma-separated tags) into a natural description for an image "
        "model that reads plain language. Write 1 to 3 clear sentences that keep every detail the tags give and add "
        "nothing new. Leave out quality tags such as masterpiece, best quality, highres, absurdres, score_9. "
        "Always write in English. Output only the description."),
}
EXAMPLES = {
    "zimage": ("a fox in snow",
               "A red fox with a thick winter coat stands alert, breath misting in the cold. A quiet pine forest after "
               "fresh snowfall at dawn. Low-angle close-up, the fox off-centre, shallow depth of field. Soft golden "
               "side light rims the fur, long blue shadows on the snow. Wildlife photograph, fine fur texture, film "
               "grain. Clean, calm, natural colours."),
    "natural": ("a fox in snow",
                "A red fox with a thick winter coat stands alert in a snowy pine forest at dawn, its breath "
                "visible in the cold air. Soft golden light filters through frosted branches, casting long blue "
                "shadows across the fresh snow. Shallow depth of field, crisp detail in the fur, a calm and quiet mood, "
                "in the style of a wildlife photograph."),
    "lettering": ("a bakery sign that says FRESH BREAD",
                  'A narrow brick bakery storefront at dawn, with a hand-painted wooden sign above the door that '
                  'reads "FRESH BREAD" in cream-coloured serif capitals with a thin gold outline. Below it, chalk on a '
                  'small blackboard reads "Open 7 am" in loose white handwriting. Warm light spills from the window '
                  'onto loaves stacked on wooden shelves, and the colour palette is honey, flour white and deep '
                  'green, photographed straight on with a 35 mm lens.'),
    "tags": ("a girl with a sword",
             "1girl, solo, holding sword, katana, long hair, black hair, red eyes, determined expression, "
             "fighting stance, school uniform, pleated skirt, wind, falling leaves, autumn, sunset, dramatic lighting, "
             "dynamic angle, cowboy shot, detailed background, anime style"),
    "outpaint": ("more of the cafe",
                 "The rest of the cosy cafe continues around her: wooden tables and chairs, a counter with a coffee "
                 "machine on one side, framed posters on the walls and warm window light, in the same soft, film-like "
                 "photographic style."),
    "contrast": ("a photo of a waterfall",
                 "The same waterfall frozen solid in deep winter: cascades of blue-white ice and long glassy icicles "
                 "hang from the cliff, fresh snow covers the rocks and a pale low sun glints through the cold mist, "
                 "a still, silent mood captured as a crisp landscape photograph."),
    "contrast_tags": ("summer street, sunny, people walking",
                      "street, winter, light snowfall, snow on rooftops, frosted windows, bare trees, people in coats, "
                      "scarves, breath vapour, grey sky, soft diffuse light, quiet mood, wet cobblestones, "
                      "warm shop lights, cinematic, wide shot"),
    "region": ("a vintage 60s car",
               "A polished cherry-red 1960s convertible with rounded fenders, gleaming chrome bumpers and whitewall "
               "tyres, seen from a three-quarter front angle."),
    "region_tags": ("a vintage 60s car",
                    "vintage car, 1960s, red convertible, rounded fenders, chrome bumper, whitewall tires, "
                    "three-quarter view, glossy paint"),
    "to_tags": ("A young woman with long silver hair and green eyes stands on a rooftop at night, wearing a black "
                "leather jacket, with neon city lights glowing behind her.",
                "1girl, solo, long hair, silver hair, green eyes, standing, rooftop, night, black jacket, "
                "leather jacket, city lights, neon lights, cityscape background"),
    "to_natural": ("masterpiece, best quality, 1boy, solo, beard, red cape, armor, standing, city, night, "
                   "buildings, lights, from below",
                   "A bearded man in armour and a red cape stands in a city at night, seen from below, with "
                   "buildings and lights around him."),
    "edit": ("make her jacket red",
             "Change the woman's jacket to a deep red leather jacket with the same cut and fit, keeping her face, "
             "pose, hair, the background and the lighting exactly as they are."),
}
QUALITY_TAGS = ["masterpiece", "best quality", "highly detailed"]

# Extra examples for the bigger model: different subjects, so it doesn't copy one example's ideas every time
MORE_EXAMPLES = {
    "zimage": [("a woman reading in a cafe",
                "A young woman with freckles reads a paperback, a cup of black coffee beside her. A small corner cafe "
                "on a rainy afternoon, fogged windows. Medium shot at eye level, rule of thirds. Warm tungsten lamp "
                "light on her face, cool grey window light behind. Candid 35mm photo, skin texture, knit sweater "
                "detail, film grain."),
               ("neon sign that says OPEN LATE",
                "A glowing pink neon sign that reads \"OPEN LATE\" in looping script. A brick wall beside a noodle bar "
                "door, wet pavement below. Straight-on shot, the sign centred, slight reflection in a puddle. Night, "
                "neon glow spilling onto the bricks, soft blue street light. Urban photograph, crisp lettering, rich "
                "colour."),
               ("a dragon over a castle",
                "A huge emerald dragon with torn leathery wings glides low over a stone castle. Misty highlands at "
                "sunset, a river winding below. Wide shot from the battlements, the dragon filling the upper third. "
                "Warm orange backlight through the wings, deep purple shadows. Epic fantasy painting, visible "
                "brushwork, detailed scales.")],
    "natural": [("an old robot",
                 "A rust-streaked maintenance robot sits on an overturned crate in an abandoned greenhouse, cradling a "
                 "cracked teacup it has filled with soil and a single green sprout. Morning light pours through broken "
                 "glass panes overhead, catching the dust and the moss creeping over its riveted copper shoulders. "
                 "Warm amber and faded teal tones, shot at eye level with a 50 mm lens, quiet and tender, like a still "
                 "from a Studio Ghibli film."),
                ("city at night",
                 "Rain-slick streets of a narrow Hong Kong market alley at 2 a.m., neon signs in pink and cyan "
                 "reflected in puddles between shuttered stalls. A lone delivery cyclist in a yellow poncho cuts "
                 "through steam rising from a noodle stand, motion-blurred against the static crowd of hanging "
                 "lanterns. Low-angle wide shot on 35 mm film with heavy grain, moody and electric."),
                ("a woman in a classical painted portrait",
                 "A woman with long, wavy hair cascading over her shoulders, sharp features and almond-shaped blue eyes "
                 "with winged eyeliner, her expression alluring and slightly melancholic. She is draped in flowing sheer "
                 "fabrics, one deep teal and one rich crimson, a single pearl earring at her left ear, against a dark, "
                 "painterly backdrop of grey and muted brown like an antique studio canvas. A hyperrealistic digital "
                 "painting with strong chiaroscuro: a key light from the upper left sculpts her face and shoulders and "
                 "makes the fabric glow in luminous folds. Medium close-up, slightly over the shoulder, as she looks "
                 "back at the viewer; asymmetrical composition, background out of focus."),
                ("a woman eating dinner in Paris",
                 "A lone woman sits at a small Parisian cafe table while rain slicks the cobblestones outside and misty "
                 "street lights cast a soft cinematic glow. She lifts a brass fork toward a fragrant Indian thali, "
                 "curries and rice shimmering in the warm light, her flowing ball gown in vivid yellow and blue finch "
                 "hues rippling like sunrise feathers. A gentle, contented smile; the distant Eiffel Tower and a "
                 "chalkboard menu frame the rain-drizzled scene."),
                ("cyberpunk anime man",
                 "Anime monochrome cyberpunk front portrait of a man, sleek skin traced with delicate mechanical lines, "
                 "piercing glowing eyes, metallic mecha parts and light cables partly exposed. Sharp, domineering, cool "
                 "style in textured anime brushwork over a faint circuit background, high-contrast chiaroscuro lighting "
                 "and immersive cinematic shadows, ultra-fine detail, a futuristic dystopian mood."),
                ("a hand holding a cocktail",
                 "A surreal, high-resolution illustration of a real, softly lit photograph of a hand holding a martini "
                 "glass, overlaid with whimsical ink doodles: a little cartoon figure swimming inside the glass, a "
                 "hand-drawn citrus wedge on the rim, and loose sketches and faces scribbled around it on a clean white "
                 "background. Loose marker lines meet the realistic photo in a playful, artistic juxtaposition."),
                ("an ice dragon",
                 "An enormous ancient dragon with overlapping pearl-white scales shot through with silver iridescence, "
                 "pale-blue eyes and translucent crystalline horns sweeping back from its skull. Its wings are like "
                 "frozen glass, with branching veins in thin leathery membranes, and icy vapour drifts from its "
                 "nostrils. It rests on a glacier above a vast snow-covered valley in cold arctic daylight, light "
                 "glinting across the scales, a blue haze in the distance and deep shadows under the wings. "
                 "Photorealistic fantasy wildlife photography with monumental scale and believable anatomy."),
                ("a fancy sports car",
                 "A next-generation luxury hypercar with an aggressive aerodynamic silhouette, sculpted carbon-fibre "
                 "bodywork and deep air channels, finished in metallic obsidian black with champagne-gold accents "
                 "along the splitter, side skirts and diffuser. Narrow LED headlights, forged geometric wheels and "
                 "ceramic brakes. It sits on polished black concrete in a minimalist studio, long overhead strip lights "
                 "sliding across its curves. A low three-quarter front angle, shot like a premium car advertisement."),
                ("an old wizard reading",
                 "An elderly scholar with a deeply weathered face, long silver hair, a flowing white beard and "
                 "thoughtful grey eyes, in layered midnight-blue robes embroidered with gold celestial symbols. He "
                 "holds an ancient leather-bound book whose handwritten lines glow softly, lighting his face from "
                 "below. Around him, towering shelves of a forgotten library vanish into darkness, dust drifting in "
                 "the candlelight. Hyperrealistic fantasy portrait with the warmth and depth of a classical oil painting."),
                ("a steam train",
                 "A grand early-1900s steam locomotive restyled in Art Deco: a polished black steel boiler wrapped in "
                 "brass trim and copper fittings, huge driving wheels, exposed linkages and an imposing brass "
                 "smokestack, with elegant gold lettering along its side. It waits in a historic European station "
                 "under a vaulted glass roof and ornate ironwork, late-afternoon sun slanting through clouds of steam "
                 "and catching every brass edge. A dramatic low angle, photographed with rich material detail.")],
    "tags": [("a wizard",
              "1boy, old man, wizard, long white beard, pointed hat, star embroidery, deep blue robe, holding staff, "
              "glowing crystal, spell book, floating candles, cluttered study, bookshelves, potion bottles, "
              "moonlight through window, dust motes, warm rim light, low angle, fantasy illustration")],
}

# One fresh direction per press of ✨ Enhance, so pressing it again gives new ideas instead of the same answer
ANGLES = [
    "focus on unusual lighting (for example rim light, a single lamp, golden hour, moonlight, neon, candlelight)",
    "focus on textures and materials (worn fabric, wet stone, brushed metal, peeling paint, fur, glass)",
    "add a small story: what is happening right now, and one surprising detail in the scene",
    "pick a striking camera choice (low angle, overhead, close-up, wide establishing shot, shallow focus)",
    "focus on a distinctive colour palette and the mood it gives",
    "set it in a specific place, season and weather",
    "choose a fitting art medium or style (oil painting, film photograph, watercolour, 3-D render, ink drawing)",
    "add meaningful props, clothing and accessories that suit the subject",
    "give the subject an expression, gesture or action that tells something about them",
    "make the background rich: what is behind and around the subject",
]


def style_for(family, contrast=False):
    """Tags for the Stable Diffusion models (SD 1.5, SDXL incl. Pony / Illustrious / NoobAI), sentences for the
    models that read language (ERNIE, FLUX, FLUX.2); "edit" rewrites an editing instruction (Edit with words)."""
    if family in ("edit", "outpaint", "region", "region_tags", "to_tags", "to_natural"):
        return family
    tags = family in ("sd15", "sdxl")
    if contrast:  # 🔄 contrast: the same scene turned into its striking opposite
        return "contrast_tags" if tags else "contrast"
    if family == "moss":  # MOSS-Image: lettering and layouts
        return "lettering"
    if family == "zimage":  # Z-Image: its 6-part order, short and positive
        return "zimage"
    if family == "h3":  # MiniMax-H3 Image: plain sentences, visible text kept exactly
        return "h3"
    if family == "video":  # 🎬 MiniMax-H3 video: the action, the camera and the sound
        return "video"
    return "tags" if tags else "natural"


_TEXT_WORDS = re.compile(r"\b(sign|signs|poster|logo|title|text|lettering|letters|says|saying|reads|label|banner|typography|"
                         r"headline|caption|words?|font|slogan|menu|cover)\b", re.I)


def wants_text(prompt):
    """Does the prompt ask for words in the picture? (MOSS-Image's lettering brief only then: Dec 31 2026, a portrait
    prompt came back as a poster saying "MY MIRROR", "LACE" and "SOUL".)"""
    return bool(re.search(r'"[^"]+"|“[^”]+”', prompt or "")) or bool(_TEXT_WORDS.search(prompt or ""))


def keep_triggers(text, original):
    """LoRA trigger words (stone_ski, ohwx_man: words joined by underscores) the rewrite dropped are put back at the end."""
    trig = []
    for w in re.findall(r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b", original or ""):
        if w.lower() not in (text or "").lower() and w not in trig:
            trig.append(w)
    return (text.rstrip().rstrip(",") + ", " + ", ".join(trig)) if trig else text


def keep_quoted(text, original):
    """Words the user put in quotes are what the picture must say: put back any the rewrite lost or changed."""
    quoted = re.findall(r'"([^"]{1,120})"|“([^”]{1,120})”', original or "")
    missing = [a or b for a, b in quoted if (a or b) and (a or b) not in (text or "")]
    if not missing:
        return text
    return (text.rstrip() + " " + " ".join(f'The text reads "{m}".' for m in missing)).strip()


class PromptEnhancer:
    def __init__(self, device, emit=None, ram_gb=8):
        self.device = device
        self.emit = emit or (lambda m: None)
        self.repo = LARGE_REPO if ram_gb >= 16 else SMALL_REPO
        self._model = None
        self._tok = None
        # fast(messages, max_tokens, temperature, top_p, rep, ngram) -> text: the same model on the Apple GPU (MLX),
        # set by the engine; any failure falls back to the PyTorch model below
        self.fast = None

    def _fast(self, messages, limit, temperature, top_p, rep, ngram=0):
        if self.fast is None:
            return None
        try:
            return self.fast(messages, limit, temperature, top_p, rep, ngram)
        except Exception as e:  # noqa: BLE001
            if "Stopped" in str(e) or type(e).__name__ in ("Cancelled", "CancelledError"):
                raise
            print("[enhance] the fast writer didn't work, using PyTorch:", e, flush=True)
            self.fast_failed = getattr(self, "fast_failed", 0) + 1
            if self.fast_failed >= 2:
                self.fast = None  # (twice: not again this session)
            return None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.emit({"type": "status", "msg": "Loading prompt enhancer…"})
            dtype = torch.float16 if self.device == "mps" else torch.float32
            self._tok = AutoTokenizer.from_pretrained(self.repo)
            self._model = AutoModelForCausalLM.from_pretrained(self.repo, torch_dtype=dtype).to(self.device).eval()
        return self._tok, self._model

    def enhance(self, prompt, width=1024, height=1024, cancel_event=None, family="sdxl", contrast=False, angle=None):
        style = style_for(family, contrast)
        creative = style in ("natural", "zimage", "h3", "tags", "lettering", "video")
        result = self._enhance_once(prompt, width, height, cancel_event, style, angle if creative else None)
        if creative and repetitive(result, prompt) and not (cancel_event is not None and cancel_event.is_set()):
            # it mostly echoed the prompt or repeated itself: once more, from another angle and a little bolder
            import random
            result = self._enhance_once(prompt, width, height, cancel_event, style,
                                        random.choice([a for a in ANGLES if a != angle]), bolder=True)
        return result

    def _enhance_once(self, prompt, width, height, cancel_event, style, angle=None, bolder=False):

        shape = "portrait" if height > width * 1.1 else "landscape" if width > height * 1.1 else "square"
        ex_in, ex_out = EXAMPLES[style]
        extra = f" This time, {angle}." if angle else ""
        messages = [
            {"role": "system", "content": SYSTEM[style]},
            {"role": "user", "content": ex_in},
            {"role": "assistant", "content": ex_out},
            {"role": "user", "content": f"{prompt}\n(The image is {shape}.{extra} Answer in English.)"},
        ]
        limit = {"lettering": 190, "to_tags": 120, "to_natural": 150, "tags": 110, "contrast_tags": 110, "edit": 80, "outpaint": 80, "region": 80, "region_tags": 60}.get(style, 170)
        convert = style.startswith("to_") or style in ("edit", "outpaint")
        temp, rep, ngram = (0.3 if convert else (0.95 if bolder else 0.85)), (1.1 if convert else 1.2), (0 if convert else 3)
        self.emit({"type": "status", "msg": "Enhancing prompt…"})
        quick = self._fast(messages, limit, temp, 0.92, rep, ngram)
        if quick is not None:
            return clean(quick, prompt, style)
        import torch
        from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
        tok, model = self._load()
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(self.device)
        start = inputs["input_ids"].shape[1]
        emit = self.emit

        class Watch(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                n = input_ids.shape[1] - start
                if n and n % 15 == 0:
                    emit({"type": "status", "msg": f"Enhancing prompt… ({n} words)"})
                    emit({"type": "progress", "image": 1, "images": 1, "step": min(n, limit), "steps": limit})
                return bool(cancel_event is not None and cancel_event.is_set())

        emit({"type": "status", "msg": "Enhancing prompt…"})
        # Small models drift into Chinese: block non-Latin vocabulary with a precomputed mask.
        # (transformers' suppress_tokens compares every token against every blocked id, which asked the Mac's
        # GPU for a 7.7 GB buffer and crashed the engine; a mask needs ~150 KB.)
        mask = self._block_mask(model, scores_device=self.device)

        class BlockForeign(LogitsProcessor):
            def __call__(self, input_ids, scores):
                m = mask if mask.shape[0] == scores.shape[-1] else None
                if m is None:
                    return scores
                return scores.masked_fill(m.unsqueeze(0), float("-inf"))

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=limit, do_sample=True,
                                 temperature=temp, top_p=0.92, repetition_penalty=rep,
                                 no_repeat_ngram_size=ngram, pad_token_id=tok.eos_token_id,
                                 logits_processor=LogitsProcessorList([BlockForeign()]),
                                 stopping_criteria=StoppingCriteriaList([Watch()]))
        result = tok.decode(out[0][start:], skip_special_tokens=True)
        return clean(result, prompt, style)

    def write(self, messages, limit=300, temperature=0.4, cancel_event=None):
        """The small writer's plain answer to these messages (✍️ FIBO's caption form): the fast engine (MLX), else
        PyTorch. No cleaning: the caller reads the lines."""
        quick = self._fast(messages, limit, temperature, 0.9, 1.05)
        if quick is not None:
            return quick
        import torch
        tok, model = self._load()
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(self.device)
        start = inputs["input_ids"].shape[1]
        self.emit({"type": "status", "msg": "Writing the caption…"})
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=limit, do_sample=True, temperature=temperature, top_p=0.9,
                                 repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][start:], skip_special_tokens=True)

    def plan_layout(self, sentence, cancel_event=None):
        """✨ Plan the layout (Create → Regions): the model's raw answer, one "PLACE: subject" line per area
        (read by region_plan.parse_lines)."""
        import region_plan
        messages = [{"role": "system", "content": region_plan.SYSTEM}]
        for q, a in region_plan.EXAMPLES:
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": f"{sentence}\n(Answer in English, in the line format.)"})
        quick = self._fast(messages, 150, 0.3, 0.9, 1.05)
        if quick is not None:
            return quick
        import torch
        from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
        tok, model = self._load()
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(self.device)
        start, limit, emit = inputs["input_ids"].shape[1], 150, self.emit
        mask = self._block_mask(model, scores_device=self.device)

        class Watch(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                n = input_ids.shape[1] - start
                if n and n % 15 == 0:
                    emit({"type": "progress", "image": 1, "images": 1, "step": min(n, limit), "steps": limit})
                return bool(cancel_event is not None and cancel_event.is_set())

        class BlockForeign(LogitsProcessor):
            def __call__(self, input_ids, scores):
                return scores.masked_fill(mask.unsqueeze(0), float("-inf")) if mask.shape[0] == scores.shape[-1] else scores

        emit({"type": "status", "msg": "Planning the layout…"})
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=limit, do_sample=True, temperature=0.3, top_p=0.9,
                                 repetition_penalty=1.05, pad_token_id=tok.eos_token_id,
                                 logits_processor=LogitsProcessorList([BlockForeign()]),
                                 stopping_criteria=StoppingCriteriaList([Watch()]))
        return tok.decode(out[0][start:], skip_special_tokens=True)

    def _block_mask(self, model, scores_device):
        if getattr(self, "_mask", None) is None:
            import torch
            vocab = model.get_output_embeddings().weight.shape[0]
            m = torch.zeros(vocab, dtype=torch.bool)
            ids = [i for i in self._non_english_tokens() if i < vocab]
            if ids:
                m[torch.tensor(ids, dtype=torch.long)] = True
            self._mask = m.to(scores_device)
        return self._mask

    def _non_english_tokens(self):
        """Ids of vocabulary pieces containing non-Latin script (Chinese, Japanese, Korean, Cyrillic…).
        Blocking them keeps the answer in English. Computed once (~1 s)."""
        if getattr(self, "_blocked", None) is None:
            tok = self._tok
            blocked = []
            for i in range(len(tok)):
                piece = tok.decode([i])
                if any(_foreign(ch) for ch in piece):
                    blocked.append(i)
            self._blocked = blocked
        return self._blocked

    def unload(self):
        self._model = None
        self._tok = None
        self._mask = None


def _foreign(ch):
    o = ord(ch)
    if o < 0x250:            # ASCII + accented Latin
        return False
    if 0x2000 <= o <= 0x206F or 0x20A0 <= o <= 0x20CF or 0x2190 <= o <= 0x21FF:  # punctuation, currency, arrows
        return False
    if o == 0xFFFD:          # partial byte pieces decode to this; they're needed for normal text too
        return False
    return True


def clean(text, original, style):
    """Tidy the model's answer; fall back to the original prompt if it's unusable."""
    t = "".join(ch for ch in (text or "") if not _foreign(ch))  # belt and braces: drop any non-Latin text
    t = " ".join(t.replace("\n", " ").split())
    t = re.sub(r"^(prompt|description|tags|output)\s*:\s*", "", t, flags=re.IGNORECASE).strip().strip('"').strip()
    if len(t) < 8:
        return original
    if style == "region_tags":  # one area's tags: no quality tags (the main prompt carries those)
        tags, seen = [], set()
        for raw in [o for o in original.split(",")] + re.split(r",|\.|;", t):
            tag = raw.strip().strip("*-").strip()
            if tag and len(tag) <= 40 and tag.lower() not in seen:
                seen.add(tag.lower())
                tags.append(tag)
        return ", ".join(tags[:16])
    if style == "to_tags":  # a conversion: the same details as tags, nothing added (no quality tags)
        seen, tags = set(), []
        for raw in re.split(r",|\.|;", t):
            tag = raw.strip().strip("*-").strip()
            if tag and len(tag) <= 40 and tag.lower() not in seen:
                seen.add(tag.lower())
                tags.append(tag)
        return ", ".join(tags)
    if style in ("tags", "contrast_tags"):
        t = dedupe_tags(t)
        if style == "contrast_tags":
            original = ""  # a contrast is a new scene: the user's own tags aren't put back in front
        seen, tags = set(), []
        for raw in re.split(r",|\.|;", t):
            tag = raw.strip().strip("*-").strip()
            if tag and len(tag) <= 40 and tag.lower() not in seen:
                seen.add(tag.lower())
                tags.append(tag)
        # keep the user's own words first, quality tags at the end
        orig = [o.strip() for o in original.split(",") if o.strip()]
        head = [o for o in orig if o.lower() not in seen]
        tags = head + tags
        for q in QUALITY_TAGS:
            if q not in {x.lower() for x in tags}:
                tags.append(q)
        # SD 1.5 reads only ~75 tokens of a prompt; anything past that is cut off, so keep the list short.
        # Room for the quality tags is kept first; details fill the rest in order.
        tok = lambda t: len(re.findall(r"\w+|[^\w\s]", t)) + 1  # rough token count, +1 for the comma
        quality = [t for t in tags if t.lower() in QUALITY_TAGS]
        budget = 70 - sum(tok(q) for q in quality)
        kept = []
        for tag in tags:
            if tag.lower() in QUALITY_TAGS:
                continue
            if tok(tag) > budget:
                break
            kept.append(tag)
            budget -= tok(tag)
        kept += quality
        return ", ".join(kept)
    if style == "zimage":
        return keep_triggers(keep_quoted(zimage_tidy(dedupe_sentences(t)), original), original)
    if style in ("natural", "h3", "lettering", "contrast", "video"):
        return keep_triggers(keep_quoted(dedupe_sentences(t), original), original)
    return dedupe_sentences(t)


ZIMAGE_WORDS = 60
_NEGATIVE_START = re.compile(r"^(no|not|never|without|avoid|don't|do not|nothing)\b", re.I)


def zimage_tidy(t):
    """Z-Image's rules, kept even when the writer slips: no (word:1.3) weights, no sentences that say what to avoid
    (there's no negative prompt), and about 60 words, cut at a sentence."""
    t = re.sub(r"\(+\s*([^():]+?)\s*:\s*[\d.]+\s*\)+", r"\1", t)  # (word:1.3) -> word
    t = re.sub(r"\(\(+([^()]+)\)\)+|\[([^\[\]]+)\]", lambda m: m.group(1) or m.group(2), t)  # ((word)), [word]
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", t) if x.strip()]
    kept, n = [], 0
    for x in sentences:
        if _NEGATIVE_START.match(x):
            continue
        w = len(x.split())
        if kept and n + w > ZIMAGE_WORDS:
            break
        if not kept and w > ZIMAGE_WORDS:
            x = " ".join(x.split()[:ZIMAGE_WORDS]).rstrip(",;:") + "."
            w = ZIMAGE_WORDS
        kept.append(x)
        n += w
    return " ".join(kept) or t


def _words(t):
    return re.findall(r"[a-z']+", (t or "").lower())


def repetitive(text, original):
    """True when an answer is mostly the prompt again, or keeps repeating itself (small models do that)."""
    w = _words(text)
    if len(w) < 6:
        return True
    orig = set(_words(original))
    new = [x for x in w if x not in orig and len(x) > 3]
    if len(set(new)) < 6:  # hardly anything the prompt didn't already say
        return True
    trigrams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return len(trigrams) > 8 and len(set(trigrams)) < 0.8 * len(trigrams)


def dedupe_sentences(t):
    """Drop sentences (and runs of words) the model said twice."""
    out, seen = [], set()
    for sent in re.split(r"(?<=[.!?])\s+", t):
        key = " ".join(_words(sent))
        if not key or key in seen:
            continue
        seen.add(key)
        sent = re.sub(r"\b(\w+(?:\s+\w+){0,3})(?:[,\s]+\1\b)+", r"\1", sent, flags=re.IGNORECASE)  # "very very", "a red, a red"
        out.append(sent)
    return " ".join(out)


def dedupe_tags(t):
    """Tags said twice (also as "red dress" next to "dress, red") kept once."""
    seen, tags = set(), []
    for raw in re.split(r",", t):
        tag = raw.strip()
        key = " ".join(sorted(_words(tag)))
        if tag and key not in seen:
            seen.add(key)
            tags.append(tag)
    return ", ".join(tags)


def vlm_question(prompt, style, shape, angle=None):
    """The same request for the bigger model (Qwen3.5 4B, the picture reader), with a few varied examples."""
    import random
    more = MORE_EXAMPLES.get(style, [])
    # three of the extra examples, a different few each time: varied answers, and a shorter question for 8 GB Macs
    exs = [EXAMPLES[style]] + random.sample(more, min(3, len(more)))
    shots = "\n\n".join(f"Idea: {a}\nAnswer: {b}" for a, b in exs)
    extra = f" This time, {angle}." if angle else ""
    return (SYSTEM[style] + "\n\nExamples:\n\n" + shots +
            f"\n\nIdea: {prompt}\n(The image is {shape}.{extra})\nAnswer:")


EXAMPLES["video"] = EXAMPLES["natural"]
MORE_EXAMPLES["video"] = MORE_EXAMPLES.get("natural", [])
EXAMPLES["h3"] = EXAMPLES["natural"]          # (the same kind of answer: plain sentences)
MORE_EXAMPLES["h3"] = MORE_EXAMPLES.get("natural", [])
