"""🧪 Prompts for the Plato's Key test: a varied, repeatable set (seeded) to fit the map on, and a few hand-written test
prompts it never sees (photo, drawing, text in the picture, several subjects, long and short)."""
import random

SUBJECTS = ["a weathered fisherman", "a young woman with freckles", "an elderly man in a tweed coat", "a little girl in a raincoat",
            "a samurai in lacquered armour", "a ballet dancer", "a street musician", "a chef plating a dish", "an astronaut",
            "a knight on horseback", "a red fox", "a snow leopard", "a golden retriever puppy", "a barn owl", "a koi fish",
            "a tiny dragon", "a robot made of brass", "a lighthouse", "a vintage motorcycle", "a steaming bowl of ramen",
            "a glass perfume bottle", "a pair of leather boots", "a stack of old books", "a bonsai tree", "a sailing ship",
            "a cathedral", "a neon-lit noodle bar", "a mountain village", "a desert canyon", "a bamboo forest",
            "a crystal chandelier", "a sports car", "a cupcake with pink frosting", "a cyberpunk hacker", "a witch with a black cat",
            "a jazz trio", "a medieval market", "a greenhouse full of orchids", "a polar bear", "a hummingbird"]
ACTIONS = ["standing", "sitting by a window", "walking through the rain", "looking over the shoulder", "laughing",
           "reading a letter", "in mid-jump", "resting", "holding a lantern", "surrounded by flowers", "under a streetlamp",
           "on a wooden table", "floating in the air", "half in shadow", ""]
PLACES = ["in a misty forest", "on a busy Tokyo street", "in a sunlit kitchen", "on a stormy beach", "in a snowy alpine valley",
          "inside an abandoned factory", "in a Parisian café", "on the surface of the moon", "in a library at night",
          "in a field of sunflowers", "against a plain grey backdrop", "in a coral reef", "on a rooftop at dusk",
          "in a candle-lit temple", "in a futuristic city", "in an autumn park", ""]
STYLES = ["photograph, 85mm lens, shallow depth of field", "cinematic still, anamorphic, film grain", "oil painting, thick brushstrokes",
          "watercolour illustration", "anime key visual", "3D render, octane, soft studio light", "pencil sketch",
          "studio product photo on a seamless background", "vintage 1970s polaroid", "comic book art, bold ink lines",
          "ukiyo-e woodblock print", "pixel art", "claymation", "fashion editorial", "documentary photo, natural light", ""]
LIGHT = ["golden hour light", "soft overcast light", "dramatic rim light", "neon reflections", "candlelight", "harsh midday sun",
         "moonlight", "volumetric god rays", "backlit with lens flare", ""]
DETAILS = ["highly detailed", "muted colours", "vibrant colours", "high contrast", "pastel palette", "black and white",
           "intricate textures", "minimalist composition", "wide shot", "close-up", "from a low angle", "symmetrical", ""]
SIGNS = ["OPEN LATE", "FRESH BREAD", "HELLO WORLD", "NO PARKING", "SALE 50%", "WELCOME HOME", "CAFÉ LUNA", "EXIT"]

TEST = [
    "A close-up portrait photo of an old fisherman with a grey beard and a yellow raincoat, harbour at dawn, soft golden light, film grain",
    "An anime girl with long silver hair and a red scarf standing on a train platform in the snow, cel shading, soft light",
    "A neon sign that says \"OPEN LATE\" above the door of a small ramen shop on a rainy night street, reflections on the wet road",
    "A red cube on the left, a blue sphere in the middle and a green cone on the right, on a white table, studio light",
    "A cosy living room with a green velvet sofa, a tall fiddle-leaf fig, a round mirror and afternoon sun through linen curtains",
    "A tiny dragon curled up asleep in a teacup, pastel colours, macro photo",
    "Poster for a jazz festival: a saxophone player in silhouette against a giant orange moon, bold title text \"BLUE NIGHTS\", art deco style",
    "A bowl of ramen with a soft-boiled egg, chashu and spring onions, steam rising, top-down food photo",
]


def make(n=1500, seed=0):
    r = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        kind = r.random()
        subj = r.choice(SUBJECTS)
        if kind < 0.45:  # a sentence
            parts = [subj, r.choice(ACTIONS), r.choice(PLACES)]
            p = " ".join(x for x in parts if x).capitalize()
            extra = [x for x in (r.choice(STYLES), r.choice(LIGHT), r.choice(DETAILS)) if x]
            p = p + (", " + ", ".join(extra) if extra else "")
        elif kind < 0.7:  # tag style
            tags = [subj] + r.sample([x for x in ACTIONS + PLACES + STYLES + LIGHT + DETAILS if x], r.randint(3, 8))
            p = ", ".join(tags)
        elif kind < 0.8:  # text in the picture
            p = f"A sign that says \"{r.choice(SIGNS)}\" {r.choice([x for x in PLACES if x])}, {r.choice([x for x in STYLES if x])}"
        elif kind < 0.9:  # two subjects and where they are
            a, b = r.sample(SUBJECTS, 2)
            p = f"{a.capitalize()} on the left and {b} on the right, {r.choice([x for x in PLACES if x])}, {r.choice([x for x in LIGHT if x])}"
        else:  # long and descriptive
            a = r.sample(SUBJECTS, 2)
            p = (f"{a[0].capitalize()} {r.choice([x for x in ACTIONS if x])} {r.choice([x for x in PLACES if x])}. "
                 f"In the background, {a[1]} {r.choice([x for x in ACTIONS if x])}. The scene is lit by {r.choice([x for x in LIGHT if x])}. "
                 f"{r.choice([x for x in STYLES if x]).capitalize()}, {r.choice([x for x in DETAILS if x])}.")
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out
