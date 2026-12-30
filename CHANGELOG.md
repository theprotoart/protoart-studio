# Changelog

## 1.6.57 (not released yet)
- ⚡ MOSS-Image · best quality (`moss_mlx`) loads with its 4-step mini turbo by default (user: "looks great, make this the default … allow users to disable it"): `MOSS_MINI` (BakaPotatoLord's rank-1 cut of akhaliq/MOSS-Image-SFT-4-steps v2.0, Apache-2.0, Civitai 3077665 @ 3507917, 4.7 MB). `mossMiniApply` (end of `onModelChange`) adds it with 4 steps, guidance 1, ER-SDE; when it isn't on the Mac it's fetched once with the Civitai downloader (it says so if Civitai wants an API key, and runs at 50 steps). ✕ on its chip (`loraRemove`) turns it off and remembers (`protoart.mossMiniOff`), back to 50 steps / guidance 3; adding it back turns it on. Label now "MOSS-Image · best quality (⚡ 4 steps with its mini turbo, or 50)". Licence list updated. UI check `create-moss-mini`.
- ⚡ Few-step (turbo) LoRAs: `loras.few_steps_of` reads the step count from a LoRA's name or its file's notes (`source`, `ss_output_name`; 1–12 steps, e.g. "4step", "8-steps", "8steps"); the list carries it as `few_steps`. Added to a MOSS-Image model (both families moss), `loraTurboApply` sets steps to it, guidance 1 and ER-SDE (the makers' settings) and asks to take out a second turbo LoRA. Tried with the user's copy of BakaPotatoLord's *MOSS-Image-SFT Mini Turbo* 4-step (rank-1 SVD cut of akhaliq/MOSS-Image-SFT-4-steps v2.0, Apache-2.0, 4.7 MB): kohya format, 252 modules, all read by `moss_lora`, detected as moss. Not bundled. Test `test_lora_few_steps.py`.
- 🔍 Mac test of ★ Sharp with the user's own FLUX.2 Klein 9B file + 3 LoRAs on 8 GB: 816 × 1376, 190 s a step, 30 minutes, 85 GB swapped. Fixes: (1) a 9B Klein (`klein_size` / `mlx_base` 9b) on a Mac under 12 GB treats Sharp as Standard (and the normal memory guard), with a status line saying so; Full size still forces it. (2) The size an edit draws at is now always sent as `drawn_size`, so the ⏱ speed report records it and `memory.fits_px` learns what swaps (edit rows had width/height null, so nothing could be learned). (3) 🌾 Steppe ×2 on a picture too big to double on this Mac (Mac error: "up to about 1024 × 1024 px goes in" on 816 × 1376) now takes it down to what doubles and doubles that (~1.7×), with a status line; only a picture already at the limit is refused.
- ⛓ Chain's page cleaner (Mac feedback: "why are they showing at all on the bottom?"): the “Which model can do which step?” fold-out moved from under the canvas into 📚 Templates → 🧠 By model. `flowCapRows` puts your own files (`file:` checkpoints, `tdict:` DiffusionBee models, ~40 on the test Mac) in one row per kind and ability (“Your SD 1.5 models · 28”, names in small text); inpainting models get “🖌 fills painted areas only: Image to image → Inpaint” in place of three dashes. The empty canvas's welcome is drawn at 1 ÷ zoom, so it stays readable zoomed out (it was tiny at 40%). UI check `chain-empty-zoom`.
- ◑ ✒️ Separate line art → **Darkness → see-through** (`method: "exact"`; Paint and Chain's 🖌 step), the Procreate way the user described (a black layer, the picture inverted as its mask): alpha = (paper − brightness) / (paper − ink), ink colour or the lines' own colours; Lines sets the paper point (0.62–0.98), so a scan's off-white paper drops out. Keeps thin strokes, antialiased edges and pencil greys exactly (the default 🔍 Find the lines thickens thin strokes and cuts at a threshold, but drops flat colour fills). The user chose **◑ as the default** (`DEFAULTS.method: "exact"`; "I'm ok with them being gray"); 🔍 Find the lines and Auto are the other choices (the 📒 colouring page template asks for 🔍, for pure black lines). New **💪 Ink strength** (`inkx` 1–4): a′ = 1 − (1 − a)^N, the same as duplicating the layer and merging it N − 1 times (paper stays clear, black stays black). **Auto** (`lineartMethod`): under 3% of the picture coloured (max − min channel > 0.16) → Darkness → see-through, else Find the lines. Tried on the blue-helmet picture, Darkness → see-through turned the orange bike and the 02 into grey ink, so a coloured picture keeps Find the lines; the user's black-and-white Procreate drawing gets Darkness → see-through. Paint shows Auto · ◑ / 🔍; Chain's 🖌 step has a Lines by choice. Tests `test_darkness_to_see_through`, `test_auto_picks_the_way_by_colour`.
- 📚 Chain → Templates reorganised (Mac feedback: "many windows now, a bit cluttered"): the 12 big kind tiles are one row of tabs (`.flow-tpl-tab`, each with its template count and its description as the tip, the chosen one's description under the row); the search and ✕ Close sit above it. 10 kinds: Bigger + Expand canvas → **Bigger & wider** (`bigger`), Layers → **Mockups & layers** (`mockup`); a kind remembered as `expand` / `layers` still opens. Faces & people, Fix & restore and Style & look show their templates under headings (`TPL_GROUPS`, `flowTplGrouped`; none while searching). The empty canvas hides its start cards and kind list while the templates are open. Tests `test_template_groups.py`, UI check `flow-tpl-groups`.
- 🙂 ⛓ Chain → 🎯 Select gets the face parts (Face / Eyes / Mouth / Nose / Head + hair, `n.facePart`): when the chain runs, `flowFaceFind` (faceswap_faces + face_outlines) and `flowFaceMask` draw the part of every face as the step's selection (the same grown outlines as Image to image's `selFacePolys`; ovals for Head + hair or when the face points can't run). Part of the step's signature, so changing it re-runs. Also: the "clear the selection" link only shows for a hand-made selection. UI check `chain-select-face`.
- 🔍 Edit with words → **Detail** (`edit_detail`: standard / sharp / full; new `edit_work_side`): ★ Sharp, the new default, edits at the picture's own size (√ of its pixels) up to 1280 (2048 with 24 GB+), never below 1024; Full size up to 1536 (2048); Standard is the old 768 / 1024. Mac test: an 828 × 1792 picture was edited at 512 × 1120 and enlarged, so the helmet came out soft; now 816 × 1776. With Sharp / Full the halve-then-🌾-Steppe memory guard uses new defaults (`edit_words_hq`: 2.4 MP under 12 GB, 4.2 MP under 24 GB) and still lowers them once this Mac's ⏱ reports show swapping. Krea 2 keeps its own sizes, MiniMax-H3 its Work size. Sent with every edit from `call()` (Image to image's choice, `protoart.editDetail`), so Chain steps, looks and recipes use it. Tests `test_edit_detail.py`, UI check `i2i-edit-detail`.
- 🔍 Chain pictures are sharp: a step's result (and its 🖼 Picture and SnapBack's What changed) was drawn from the 384 px library preview, so in a wide step or on a Retina screen it looked blurry even though the saved file is sharp (Mac test: "SnapBack still looks blurry"; the file matched the original's sharpness everywhere it was put back). New `flowPicSharp(n, path)`: the full-size file when the step shows it wider than 300 screen pixels.
- 🧲 SnapBack shows what it did (first Mac test: "it doesn't appear to change anything", as it puts back pixels that look the same): the step now says how much of the picture was put back, and shows **What changed** (`changes_view`: grey where the original came back, full colour with an amber edge where the model's change was kept; saved beside the result as `…_changes.jpg`). The empty Chain canvas's template-kind buttons wrap long names (they spilled out). Checked: ⌘Z in a Chain step's words box brings the words back (new UI check `chain-words-undo`).
- 🧲 SnapBack, a new ⛓ Chain step (`snapback`, group finish; no model) and template `snapback` (🩹 Fix & restore: Picture → ✏️ Edit → 🧲 SnapBack). Backend `snapback` → `pixel_perfect.snap_back`: a local change runs AVS Pixel Perfect (`restore_rgb8`: every pixel the step didn't really change back exactly, its share reported); a whole-picture change (median shift over `WHOLE_SHIFT`) runs the new `detail_back`: the edit's low frequencies (colour, light) plus the original's fine detail (Gaussian σ = side/340) where local structure (contrast-normalised) didn't change. Its original: an optional `original` port, else `flowBeforeOf(n)` = the ⇆ Before of the step feeding it (past other SnapBacks and bypassed steps), so Edit → SnapBack pairs chain. Setting: Whole-picture changes: keep the original's detail (on).

## 1.6.56 (released December 28, 2026: Mac and PC)
- 🎯 Face points: a blank area or a plain oval no longer gets a made-up face outline (the Mac's self-test caught it: `test_face_crop_paste`). `plausible()` now also needs the model to be sure (median spread of the face points under 5 % of the box: ~1 % on real faces, 14-43 % on a blank picture or an oval) and is checked against the face finder's own box (it was compared to a box made from the points themselves, so it always passed).
- 🙂 Quick face bar under Image to image's picture (`quickFaceSelect`): Face / Eyes / Mouth / Nose / Head + hair select that part of every face in one click (Faces stays the tool for ⌥-clicks). Fix: `face_outlines` was missing from the renderer's HEAVY list, so its answer never came back and the selection fell back to ovals. And `face_points.ensure` now opens the connection for its download (`net.set_online(True)` while it downloads, unless Strict offline), as the app's other downloads do: it checked `net.is_online()`, which is closed between jobs, so the model never came. The reason it can't run is shown in the status line. Tested on the Mac: 🎯 Face and Eyes outline exactly.
- 🎯 Face points: `backend/face_points.py` runs Google GLR v4 small (google/glr-v4, `v4_0/tflite/glr_head_small`, Apache-2.0, 33 MB, SHA-256 checked; downloaded once to weights/glr_v4_small) with LiteRT (`ai-edge-litert==2.5.0` + `backports.strenum==1.2.8`, added to requirements; "Install face points.command" puts them in an existing backend/.venv before a rebuild). 729 points from a 448 crop (box grown 20 %, as its metadata.json says); `face_points_parts.json` groups them (made from the metadata's connectivity: face mesh, eye rings, irises, lips, tongue, nostrils, ears, neck). `outlines()` (face / eyes / mouth / nose), `plausible()`, `expression()` (mouth openness only: the eye rings don't measure eyelids reliably). New `face_outlines` command; Image to image's 🙂 Faces selection has Head + hair / 🎯 Face / Eyes / Mouth / Nose; `detailer.face_crop` uses `exact_face()` (Keep faces, Face detail, face close-ups) when the model is here, else the oval; `_face_points_once()` downloads it once when online.
- 😀 Copy an expression: recipe `tf_copy_expression` (`chain: true`, `keep_faces: false`) and ⛓ template `copyexpr`: `_expression_prepare` makes the face in Picture 1 the only area that may change (its exact outline grown 6 %, or an oval; crop-stitched), cuts Picture 2 to a close-up of its face, and adds the measured mouth in words.
- 📺 Retro TV-movie still, fifth Mac test: a woman came out as a bearded man. The words named "beard" (in the keep list) and menswear examples (wide-collared shirt, suede jacket): both gone; now "1970s clothes that suit them … Keep the same person with the same face, skin colour, hair, glasses, jewellery, expression and pose; add nothing to the face." (Menswear / Glamour still add their own clothes.)
- 🎛 Tools → Adjust → Film Grain: each slider's ends are named under it (Intensity: Subtle … Strong, Grain size: Small … Big, Softness: Hard … Soft; any filter slider with `ends`), and the same under Restore faces → 🎞 Match the picture (None … Strong, Small … Big, Hard … Soft).
- 🙂 Tools → Restore faces: Which faces (All / 🙂 Choose faces: `faceswap_faces` boxes shown as tickable squares; `face_pick` boxes → `face_restore.pick_indices` keeps only the detected faces whose centre is in a picked box) and 🎞 Match the picture (`face_grain`, `face_grain_size`, `face_soft` → `face_restore.blend_in`: blur and mid-tone-weighted film grain applied only where the restored face differs from the original, grown and feathered). Also with Enhance + restore faces; Chain's 🙂 step and other callers get the grain / softness through `faceArgs()`.
- 📺 Retro TV-movie still has its example picture on its Image to image card (`assets/presets/tf_retro_tv.jpg`, 240×320, from the fourth Mac test, with permission of the person in it).
- 📺 Retro TV-movie still, fourth Mac test: the person stayed, but only the colours and the room changed (the hoodie stayed: "keep the person exactly the same" covered the clothes, and 🎨 Kept the original's colours put the photo's colours back over the film look). The words now ask for each change as an instruction (replace the modern clothes with 1970s ones, with examples; the faded 35 mm look: warm yellow-orange cast, soft focus, low contrast, glow, grain) and keep only the face, skin colour, hair, beard, expression and pose. The recipe sets `match_colors: false`, which Image to image now honours (`rec.set.match_colors === false`).
- 📺 Retro TV-movie still: the words are now short ("Turn this photo into a still from a late-1970s TV movie… Keep the person exactly the same: the same face, skin colour, hair, beard, expression and pose."), as suggested: with Klein, each feature a long prompt describes (hair, makeup, skin, clothes) is something it redraws; the choices add one short sentence each. 🙂 Keep faces stays on.
- 📺 Retro TV-movie still, third Mac test (Klein 9B): a man, but a different one: lighter skin and long straight feathered hair in place of short curly hair ("styled with period volume" and the warm grade). The words now lead with "the same real person, not a new actor", keep the exact skin colour ("do not lighten, darken or recolour"; the warm light "falls on their own skin colour without changing it"), keep the hair's colour, texture, length and hairline (only groomed), piercings and tattoos; the recipe sets `keep_faces` (each face redone close up with the original as a second picture), and a ⛓ Edit with words step running a recipe with `set.keep_faces` now sends `keep_faces` too.
- 📺 Retro TV-movie still, second Mac test (Klein 4B): the man and his beard stayed, but he still got red lipstick, makeup and satin puffed sleeves (small models follow the words they see, not "a woman: … / a man: …"). The base prompt now names no gendered styling ("their own hair… period clothes in warm, rich colours"); a new Period styling choice adds the words: To suit them (default, nothing added), Glamour (curls, makeup, satin dress) or Menswear (no makeup, no lipstick, nothing satin). "Never change a man into a woman" is gone too (naming it pulled that way); instead the face shape, jaw, brows, lips and skin texture are kept unsoftened, and no makeup is added unless a choice asks for it.
- 📺 Retro TV-movie still: first Mac test turned a bearded man into a woman (the makeup / curls / satin-sleeves line). The prompt now keeps gender, age, ethnicity, build and facial hair explicitly ("never change a man into a woman…") and gives separate period styling for a woman (curls, makeup, satin dress) and a man (his own hair and facial hair styled the period way, sideburns, no makeup, wide-collared shirt / patterned knit / wide-lapel suit).
- 📺 Image to image look `tf_retro_tv` (Retro TV-movie still; `chain: true`, so ⛓ Edit with words lists it in Recipe): a late-70s / early-80s 35 mm TV-movie frame (warm tungsten colour, halation, grain, milky blacks; period makeup, curled hair, satin costume, cluttered vintage set), with the face, expression, pose and jewellery kept; What changes (full / Only the film look) and an optional set. ⛓ template `retrotv` (one 🖼 → 🪄 with that recipe, Klein 9B first).
- ⛓ Chain template `threestyles` (🎨 Style & look): one 🖼 picture fanned out to three 🪄 Edit with words steps (FLUX.2 Klein first): anime cel, realistic 3D figure, hand-painted illustration; each prompt ends with the same keep-the-subject sentence.
- 🖌 Paint: 💧 Watercolour rebuilt as nested glazes (`nG` = 3 + Detail×2 brightness cuts over the picture's own 2–98% range, each a noise-wobbled, speck-cleaned hard-edged mask with a dried-edge rim, multiplied in a colour lifted to mid value; bled tint; granulation only darkening; broken pencil line). ✏️ Colour pencil and ✎ Pencil sketch: `kind: "engrave"` with `scratch` + `pencil` (layered see-through strokes in graphite or the area's colour, tooth-modulated). New `kind: "chalk"` (🖍 Pastel: wide strokes along the form on toned paper, streaked grain, per-stroke colour) and `kind: "pointil"` (⚫ Dots: separate pure-colour dots). 🖼 Oil / 🎨 Thick paint: new `kind: "flatbrush"` (alla prima, after Hertzmann 1998 with flat brushes: coarse-to-fine square-ended marks in random order on a loose underpainting, finer passes only where the canvas is still far from a Kuwahara-simplified picture, bristle streaks, dry-brush ends, a height buffer lit from the top left; flat areas get longer, calmer marks). The old stroke path keeps coherence-scaled curvature and a finer canvas weave.
- 🖌 Paint: ⭐ My settings (`paintFavs` in localStorage `protoart.paintFavs`; save / use / remove; Chain's 🖌 step can apply one). Paint opens with a quick 720 analysis, then a sharp 1280 one at screen pixels (`paintRender(sharp)`), thumbnails at 200.
- 🎨 Style transfer: `style_swatch` (default on, Use from the style picture → Only its look): backend `style_swatch.py` cuts the style picture into 16 small, shuffled, flipped pieces from its busiest areas, so the edit model copies the look and not the subject; both options also tell the model to add no hair, ears, face or clothes from it.

## 1.6.55 (never released on its own: everything below is in 1.6.56)
- Fixed: 🎨 Style transfer (`tf_style_transfer`) made flat styles look like claymation: its prompt always carried "If the style is three-dimensional (stop-motion clay…)". `tfBuild` now adds `STYLE_3D_LINE` only when the style words match `STYLE_3D_RE` (clay, felt, toys, 3D render…), else `STYLE_2D_LINE` when they match `STYLE_2D_RE` (illustration, anime, ink…), and strips the old line from a saved prompt; vlm.py's style description leads with digital illustration, not clay.
- Fixed: Chain's `style` template (IP-Adapter) had no base picture: now two 🖼 Picture steps (your picture, the style) into a 🔄 Redraw (strength 0.62, 🖼 reference on at 0.8, SDXL / SD 1.5, a visible prompt); the words-only version is `stylewords`. The style templates are now named for beginners: `styleeasy` (new: Copy a style: Easy, FLUX.2 Klein Style transfer step), `style` (Copy a style: Plus, IP-Adapter on your own SD 1.5 / SDXL model), `styletransfer` (Copy a style: Plus Plus).
- 🖌 Paint quality: the preview at 1280 (was 640) and the look buttons at 240 (was 150); new helpers `boxMean`, `kuwahara` (Kuwahara 1976: the calmest of four squares), `bilinear`, `smooth01`. 💧 Watercolour rewritten (two Kuwahara passes for washes, noise-displaced edges, dried edge rims, granulation in the darks, blooms, bare paper in the lights, Edges fade, pencil underdrawing, splatters); 💥 Comic rewritten (Kuwahara flat colour, luminance cel bands with soft steps, anti-aliased halftone, newsprint Texture); new `kind: "engrave"` (lines along a widely smoothed structure-tensor direction, blended between four angles; width by tone; second and third crossing sets; solid blacks; tones from half equalised + local contrast on the unlevelled brightness), used by the new 🪵 Engraving look and by 🖋 Pen and ink, which with `scratch: true` instead rasterises thousands of short tapered strokes per grid cell (direction along the form, turned per noise patch, up to three crossing passes by tone, trimmed where light) (Colour → hand-tinted over a Kuwahara colour layer). ✎ Pencil outline: less grain; ✒️ line art: firmer lines. The disk-space note: shorter, larger, darker text and a readable link.
- 🖌 Paint: wider slider ranges (`paint_tool.js` SIMPLE / MORE): brush 0.3–4, detail 0–1.5, hatch / texture / lines 0–3, colour −1–1, level 0.02–0.98 (and the engine's stencil / line art clamps), length 0.2–3.5, curve 0–2.5, coverage 0.4–2.2, hatch spacing 0.3–4; Chain's ✒️ Lines slider too.
- ✒️ Separate line art: a new 🖌 Paint look (`kind: "lineart"` in paint_engine.js, no AI): a grey-level closing minus the picture (`rankFilter` dilate then erode, radius `side × 0.006 × Thickest line kept`, a "black-hat") keeps dark lines thinner than the radius and drops flat fills and shading; Lines (`level`) sets the threshold, Detail pre-smooths grain, `solid` keeps big black areas, `colour` > 0 keeps the lines' own colours, `clear` (default on) writes alpha for a transparent PNG (off: on `sheet`). The Paint preview shows a checkerboard; thumbnails go on white. Also ⚡ Quick tools → ✒️ Separate line art, and Chain's 🖌 step (Lines slider, See-through background, ⬛ Solid blacks).
- Image to image → 🎨 Restyle: `tf_fx_lineart` (✏️ Line art / colouring page, Simple / Medium / Detailed), `tf_fx_sketchclean` (🧹 Rough sketch → clean line art), `tf_fx_colorin` (🖍 Colour in line art, with Colours).
- Chain: a ✒️ Line art & colouring template group (`lineartsep`, `coloringpage`, `sketchink`, `lineartcolour`, `sketchcolour`) and 🩹 `removebg` (✂ Cut out → a see-through PNG).

## 1.6.54 (released December 27, 2026: Mac and PC)
- 🫧 Glossy bubble: a new `TEXT_FX` text style (Fill a shape → Word): inflated, candy-gloss 3D plastic lettering with a raised darker rim, on a matching background (pink by default; the colour words are in the boxes).
- Fixed: a 9B-only recipe LoRA (🧬 Smart character swap, 👤 Replace character) ran on the built-in Klein 9B instead of your own Klein 9B file: Image to image's `recipeEditArgsBase` (and the 🎭 looks tile maker) now pick `recipeKleinModel(r, file)` (your own Klein file when it's the LoRA's size); Chain's `flowRecipeFile` / `flowRecipeModel` count `flowOwnKlein9(id)`, and `flowPreferred` gives a Klein 9B template your own Klein 9B file when the built-in 9B isn't installed (instead of offering its download).

## 1.6.53 (released December 27, 2026: Mac and PC)
- Fixed: Compose's brush (`cpsBrushDown`) painted 35%-strength dots only at pointer events (gaps on quick strokes): dabs at 85% centre, interpolated every 0.3 × radius. Image to image's / Chain's mask brush: `maskCapture` (a refused pointer capture no longer throws before the stroke starts). Smoke case `brush-accuracy` checks where paint lands at several zooms and that a quick stroke has no gaps.
- 💪 Picture 1's Likeness: `picture_likeness` (0.5–2) becomes the first weight of the refweights plan (`ref_weights = [pic_like] + …`), in Image to image's Edit with words (`form.pic_likeness`, `picLikenessOn`: Klein, FLUX 3, FIBO 2, not Krea 2) and Chain's Edit step (`n.picLikeness`, in its signature).
- Fixed: Inpaint with FLUX.2 Klein (and your own Klein files) stopped at the image-to-image check (“For FLUX.2 or FLUX 3 Klein use ✨ Edit with words”): a Klein job with a painted mask now goes on to `mlx_inpaint`.
- Inpaint's fast list (`fastPaintModels`) always includes your own Klein files (`editModelsOwnKlein`, as Edit with words does; a client's NSFW-marked 9B merge was hidden by Hide NSFW); other hidden ones are counted (`fastPaintHidden`).
- Chain template `inpaintfast` (Fix & restore): Picture → Select (“the eyes”, or painted) → Redraw at strength 1.0 (“realistic glasses”), preferring Z-Image Turbo, then Klein 9B / 4B, Krea 2, SDXL, SD 1.5; the Select's mask reaches `generate`, which now inpaints on the fast engine (smoke check).
- 🖌 Inpaint on the fast engine with a model not made for it (Z-Image Turbo first): `backend/mlx_inpaint.py` wraps mflux's `LinearScheduler` / `FlowMatchEulerDiscreteScheduler.step` for one picture so the latents outside the mask are reset to the picture noised to the next sigma (same noise as the start; mask packed like the latents); `mlx_worker` passes `inpaint_mask` (strength 1.0 starts from noise), `engine._generate_mlx` saves the mask, composites the picture's own pixels outside it and records `settings.inpaint`; Image to image's Inpaint offers ⚡ FLUX.2 Klein (its own img2img latent prep: patchify + batch-norm, `_flux2_latents`), Z-Image, Krea 2, FLUX.1 and ERNIE, Turbo and full (`FAST_INPAINT`; picking one stays in Inpaint; Krea 2's own Euler / ER-SDE steppers wrapped too, ERNIE's picture latents batch-norm normalised; `backend/tests/mlx_inpaint_check.py` checks each with MLX). Checked with real mflux 0.24 schedulers on MLX (CPU) with a stand-in model.
- Chain: 🧷 `surface` tool (Design port; `place_surface` command + `backend/place_surface.py`: the Select mask's quadrilateral via convex hull + approxPolyDP, a homography warp of the design, fill / fit / stretch, the surface's blurred luminance as shading, feathered edge; saved to the Library with the corners) and 📐 `straighten` tool (`perspective_auto` → `PerspectiveLogic.solveUpTo` → `perspective_save`); templates `billboard`, `straightenup`; category renamed “Mockups & perspective”.
- Chain: 🧥 `mockup3d` tool (`gm3Render` in mockup3d.js: a hidden viewer, garment / colour / fabric / wash / light / side / view / scale / shape, `mockup3d_save` into the Library) and 📷 `angle` tool (Klein 9B/4B `edit_words` with `camPrompt` + `camera`, az / el / zoom); tool group "Mockups & angles"; template category `mockup` with `mockup3dtee`, `mockup3dpattern`, `angles`, `anglemockup` (+ `wrapshirt` moved there). Smoke case `chain-mockup3d` renders a design headlessly.
- Fixed: the Library picker opened behind 🧥 3D Mockup / the 3D viewer (`.d3-back`, z 900): `lib-over` also when `gm3.open` / `d3.open`, at z 950 (`.lib-pick-back`); smoke case `mock3d-library`.
- 🛡 Keep what I paint: `mask_keep` on any job turns the painted / selected mask round (`bee_backend.keep_mask`, before the job runs), so Edit with words, Redraw and the rest change everything except it. Image to image's Edit with words (`mask.keep`, ✏️ Change what I paint / 🛡 Keep what I paint) and Chain's Select step (`n.keep`: ✏️ Change it / 🛡 Keep it; carried as `keep` with the mask). `settings.edit.kept_painted` in the picture info.
- Fixed: a missing comma in What's new (app.js) stopped the window's script, so the app stayed on “Starting the engine…”. New test `test_renderer_syntax` runs `node --check` on every window script.
- Fixed: 🌀 Hidden picture (and 🔤 Fill a shape, 🔁 Seamless pattern) came back as an ink drawing of the shape: Edit with words' pixel keep (`keep_untouched`, since 2026-12-19) pasted the black-and-white shape's "untouched" parts back over the scene. These recipes are now in `whole_recipes` (no pixel keep). The soft-guide experiment was taken out again: the input goes in as it did before.
- 🌀 Hidden picture's settings in the picture info (Library → Picked): `illusionInfo` (shape + Threshold/solid/light, scene, model, How visible, size, invert) from Image to image's `shapeOpts` and Chain's `flowIllInfo` (sent as `recipe_opts`); engine records `settings.edit.stencil` when the picture was made black and white first; `recipe_opts` values up to 120 letters, 12 entries.
- Chain 🌀 Hidden picture panel rebuilt to match Image to image's card: `n.ill` (how word/ready/pic, word, font, stack, ready, size, rot, flips, invert, thrOn/thr/solid/lightIsShape); `flowIllDraw` / `flowIllInput` draw the word or shape with app.js `shapeDraw(cv, W, H, st)` (+ `shapeSoften` for Klein) or run `make_shape` at the Threshold; In is optional for word/ready; preview via `flowIllPrevUrl` (`shapeThresholdDraw`). `illusion_bw` only for your own picture (Image to image and Chain): a drawn word/shape's soft Klein guide isn't re-stencilled.
- Chain templates: removed `illusion` (Klein-drawn stencil + illusion; `hidden` now makes the stencil itself), `illusionclip` rebuilt on the Hidden picture step (picture → tf_illusion → camera) and renamed “Hidden picture → a moving clip”; `hidden`, `illusionclip`, `wrapshirt` (now 👕) and `colourlayer` tips start with what you get. Hints no longer compare to another app by name (test).
- 💬 Tips: `tips.js` `fallbackTip` for controls with no title or table entry (cards → title: description; picks in a segment / numbers → setting: value; selects, sliders, tick boxes → what they set and the current value; summaries; action verbs), `contextOf` (nearby label / heading). A smoke audit (`UI_TIPS=1`) found 558 controls with no tip before; Chain's add-a-step menu items and the model type filter buttons got titles.
- Fixed: `:value` + `@change` text / number boxes were reset by re-renders while typing (Chain width × height, × variations, LoRA trigger words, Hidden picture scene): `editBuf` holds what's typed until Return / click-away; a test checks no such box is left.
- Fixed: Chain Hidden picture's “Black shape step” went in off the canvas's left edge; it's placed under the step and scrolled into view.
- 🌀 Hidden picture: `edit_words` with recipe `tf_illusion` turns a picture that isn't black and white (`is_black_and_white`: under 85% of pixels near black / white) into a stencil first (`illusion_stencil`: grey, Gaussian blur, Otsu, open / close; flipped if nearly all black), unless `illusion_bw` is false (◐ Make it black and white first, in Image to image and the Chain step).
- Fixed: Chain Hidden picture's scene box was disabled while the chain ran and was reset by re-renders while typing (it updated only on change): now `@input` with no `disabled`; the words box updates the scene box (`flowIllusionFromWords`), and your own words aren't rewritten by Draw with.
- 🖼 Create: Picture look for models with no picture input (everything but FLUX.1 Redux and SD 1.5 / SDXL IP-Adapter): `lookPic` reads the reference's style with `interrogate` mode `style` into an editable box; ＋ Add to my prompt appends it (`lookPicInsert`); nothing is added unseen.
- 🌀 Chain: Hidden picture as in Image to image: ＋ 🌀 Hidden picture in ＋ Add a step (`flowAddIllusion`: after the picked step, else with a new Picture step) and in each picture / QR / tool step's Next row; an Edit with words step with recipe `tf_illusion` gets a panel (`flowIsIllusion`): Hide it in (`n.scene` → the recipe's Klein or Qwen wording, `flowIllusionWords`), Draw with Klein 9B / Qwen-Image 2.1 (`flowIllusionDraw`), 🌀 How visible 0.3–2.5 with Subtle / Balanced / Bold (`n.recipeWeight`, sent as the LoRA's strength, in the step's signature), ◼ black shape first (`flowIllusionShapeFirst`: a Black shape tool step put in before it). Picking the recipe in the menu sets this up; template `hidden` (Picture → Hidden picture).

## 1.6.52 (released December 26, 2026: Mac and PC)
- Fixed: a template or ⭐ saved chain added below the canvas was placed 380 px under the lowest step's top, so it landed on top of tall Make / Edit steps; it now goes under the steps' real bottom (`flowCanvasBottom`).
- ⛓ Chain guide start/end (`guideStart` / `guideEnd`, 0–0.6 / 0.4–1, sent as ControlNet start/end, in the step's signature); template `qrklein` (▦ QR code on white → Edit with words, recipe `tf_illusion`: FLUX.2 Klein 9B or Qwen-Image 2.1 with the Optical Illusion LoRA, as Image to image's 🌀 Hidden picture); `qrart` stays for SD 1.5 + the QR Code Monster ControlNet. ▦ step → 🖼 Use my own QR picture (`flowQrOwn`: becomes a Picture step, cables kept).
- ▦ Chain: QR code step (`qr`: `Logic.qrModules` / `qrLayout` from vendor/qrcode.js (qrcode-generator 2.0.4, MIT), UTF-8, error correction M/Q/H, 16 px modules where they fit, white quiet zone on a #808080 or white background; saved via `adjust_save` editor "QR code") and template `qrart` (QR code → SD 1.5 Make with guide `qrcode`, scale 1.3). ControlNet `qrcode`: QR Code Monster v2 (monster-labs/control_v1p_sd15_qrcode_monster, `v2/` subfolder, OpenRAIL++, downloaded on first use; `controlnet.SUBFOLDER`), its map is the picture as it is (nearest-neighbour). ⏻ on each workflow's first step and ⏻ Turn off/on picked (`flowPickedOff`). Templates / ⭐ saved chains are added below the canvas by default (`tplAdd` true, remembered; `tplJoin` off by default, remembered).
- Fixed: jobs re-sent by `sendBack` (⤵ Run the others first / ▶ Now) and `holdJobs` (engine restart) were tagged with the tab open at re-send time, so a Create job showed in Image to image's queue; they now carry `job_tab` = their original tab. A `generate` with no `init_image` sent from Image to image is Create's.
- Fixed: `seedvr2_upscale` (and FIBO-vlm captions) called `self.mlx.install()` with no fast engine made yet (`self.mlx` is None until a fast job runs); `Engine._mlx_ready()` makes and installs it.
- 🧪 Compose: Blend if moved to a dock under the picture (`.cps-dock`, one copy for both modes, bars side by side); its rows' number column no longer resizes the bar (the bar shrank as numbers grew, so handles jumped); a drag updates the handles at once (`cpsBifLive`) and redraws at most every 80 ms. 🖌 Brush size ring (`cpsBrushRing` / `cpsBrushHover` / `cpsBrushShow`, also while the size slider moves); ↶ brush Undo (`cpsMaskKeep` / `cpsMaskUndo`, 30 strokes, clear included; ⌘Z / Ctrl+Z via `cpsKey` outside text boxes).
- ⛓ Chain: `flowProblem` ignores bypassed steps (an uncabled ⏸ step blocked ▶ Run chain with "Cable a picture into its In"); in the run a bypassed step with no picture coming in, and every step fed only by it, is passed over (`dead`). Separate workflows: `Logic.groups`, `flowReadyGroups`; ▶▶ on each workflow's first step / right-click runs only it (`flowRunGroup`, `flowRun({only})`); ▶ Run chain runs the ready workflows and lists the ones left out with their ⚠ (`flowBlocked` is clear when any workflow is ready).
- 📐 Perspective: guide points may go to −1×…2× the picture's size (were clamped to its edges, so a rectangle corner outside the photo couldn't be placed); `ppersp.zoom` (− / ＋ / Fit, ⌘/pinch `perspZoomWheel`) scales the guide view (`perspScale`), the stage and guide SVG no longer clip. The backend warp already took points outside.
- Fixed: ERNIE-Image Turbo 6-bit (GGUF Q6_K) failed on the first step (`F.conv2d`: MPSBFloat16 input, MPSByte weight): diffusers' GGUF loader only unpacks quantized weights in `GGUFLinear`; `_gguf_unpack_others` dequantizes any other `GGUFParameter` (the `x_embedder` patch Conv2d) to bf16 at load.
- 🐢 `fullModelNote`: a PyTorch build (`engine` torch) picked on a Mac below its `min_ram_gb` (Load anyway) says it will swap and look stuck, and offers the same family's fast-engine (MLX) copy that fits (same base label first), e.g. ERNIE-Image Turbo 6-bit / 4-bit (smallest) on 8 GB → ERNIE-Image Turbo · 4-bit · ⚡ fast engine.
- 📐 Chain: a Make step's own size (`n.size = {shape, side}`; `flowMakeSize` uses Create's `sizeForShape` (plain multiples of 64), SD 1.5 sides × 0.625; `flowMakeSizeSet` / `flowMakeSizeTurn`), or typed in (`{shape: "custom", w, h}`, `flowMakeSizeCustom`, rounded to 16, 256–4096); sent as width/height with `use_init_size` off, and part of the step's signature. None = Create's size (unchanged).
- 🎚 Blend if (Compose → Place on a surface and Double exposure): `o.bif = {top, under}`, each `[lo0, lo1, hi1, hi0]` 0–255 (`bifRamp`, `bifAlpha` on Rec. 601 luma); `surface()` multiplies each pixel's alpha, `doubleExposure` runs `applyBlendIf` on the placed layer before compositing. Two handle bars per mode (`cpsBifDown`); each handle is two half-triangles: **⇹ Split** per bar (`cpsBifSplitToggle`, `o.bifSplit`) or ⌥-drag moves the halves separately, double-click joins them (`cpsBifJoin`). Off ([0,0,255,255]) costs nothing (`bifOn`).
- 🔍 Compose window zoom (`cps.zoom`, CSS zoom on `.cps-stage`; − / ＋ / Fit, ⌘/pinch wheel `cpsZoomWheel`); points may go to −150 %…250 % of the photo (`cpsPoint`).
- Fixed: Compose's 📚 Library button opened the Library picker behind the Compose window (`lib-over` now also when `cps` is open).
- Fixed: 🏢 Corners & walls: a wall's height parameter along a shared corner now uses the average of both walls' homographies, eased across each wall (`foldT`, undone in `flatToImage`), so a band crossing a corner no longer steps.
- Fixed: 📐 Perspective could save a blank picture: a correction whose horizon crosses the picture (w ≤ 0 at a corner, or corners' w ratio < 0.2) or leaves under 12 % of it is rejected in `Logic.solve`; `Logic.solveUpTo` finds the strongest Intensity that works (binary search), the preview and 💾 use it (`intensity: s.used`) and `perspLimitText` says so. `perspective.warp` refuses a fold-over with a clear message.
- Fixed: 📦 Models' **Try anyway** button was greyed out on a model that needs more memory unless Load anyway was already on, so it couldn't be pressed; it now turns Load anyway on and picks the model (`tryAnyway`), and says so.
- ✨ Z-Image Turbo 8-bit (`zimage_turbo_mlx_q8`: mflux-community/z-image-turbo-mflux-q8 @ 4ccff28, Apache-2.0, ~11 GB, 16 GB+ or Load anyway): `sharper_of` the 4-bit copy; Create's note under the model offers it where it fits (`fullModelNote`), and on the 8-bit one offers the 4-bit back. On the PC it's the same original files (`pc_models.DUPLICATES`).
- On 8 GB Macs the note under Z-Image Turbo 4-bit says the 8-bit copy exists and how to try it (Load anyway), since Create's menu lists only downloaded models.
- Fixed: `look_info` recorded `h3_preset` (a MiniMax-H3 layout left picked) on pictures from other models, so their info said "🧠 Layout: …"; it's kept only for MiniMax-H3 pictures.

## 1.6.51 (released December 26, 2026: Mac and PC)
- 🌗 🎨 For image-to-image redraws and inpaints with any model (Z-Image Turbo, ERNIE, SDXL…): `Engine._redraw_finish` (fast engine, SDXL on MLX, PyTorch) applies `fix_cast` (`redraw_cast_fix`) and `graft` (`redraw_graft`, inside the mask or what changed) before saving. Image to image → Change it / Inpaint, and Chain's Redraw step (`graft` / `castFix`; other picture steps send "all" / off).
- 🌗 Keep the original's light (`color_match.graft`, written for the app from the idea in Spectral Graft's README; its code is PolyForm Noncommercial and wasn't used): in Lab, inside the changed area (the painted / SAM mask, else `change_matte`), "light" = the original's low-frequency L + the edit's detail and colours, "texture" = also the original's low-frequency colour. `graft` in Image to image and Chain's Edit step.
- 📍 A picture kept to its area: `refweights` regions (a box per picture; the drawing's tokens laid out as rows from its size): inside at its Likeness, outside at Likeness × 0.08 (`OUTSIDE`). Areas (`REF_AREAS`: anywhere, face, body, halves) chosen per card and per Chain picture (`ref_areas` / `picAreas`); `Engine._area_boxes` finds the face (face finder) on the picture as it goes to the model, the body below it. 😶 Face only and outfit roles set the area. Not Krea 2.
- 🎨 Colour cast fix (`color_match.fix_cast`, written for the app): where the result keeps the original's detail structure (local correlation of high-passed luminance), the Lab mean and spread are measured and the shift taken off the whole picture. `cast_fix` in Image to image and Chain's Edit step (`castFix`).
- ✨ Adonis (n8te0/adonis_flux2klein, FLUX.2 Klein 9B LoKr; no licence stated: fetched on use, never shipped): recipes `tf_adonis` (adonis_refine) and `tf_adonis_post` (adonis_post) with our own words, both in Chain; Chain template "Upscale and rebuild detail (Adonis)" (upscale → refine → polish).
- 💪 Likeness per extra picture (`backend/refweights.py`, written from scratch): log(w) is added to the drawing's attention scores for that picture's tokens, so its share of attention is multiplied by w (0–2, 1 = unchanged); only the drawing's rows change. Mac: MLX's `scaled_dot_product_attention` (and mflux modules that imported it) routed through it only while the transformer runs (`mlx_watch`), with the pictures found from the transformer's inputs (FLUX.2 time coordinates, FLUX 3 layers, FIBO 2.0 context latents); layouts `tail` (FLUX.2 Klein, FIBO 2.0) and `after_draw` (FLUX 3); KV-cached steps handled. Krea 2: multiplies its own `boosts`. PC: diffusers' FLUX.2 `dispatch_attention_fn` with an additive mask (`torch_install` / `torch_watch`). Not Qwen-Image 2.1 (its pictures sit inside the words) or MiniMax-H3. Checked against the softmax maths and on small FLUX.2 / FLUX 3 / FIBO 2.0 / diffusers transformers.
- ⛓ Chain: an Edit with words step has the same role menu and 💪 slider for each picture wired into Picture 2–4 (`flowPicRole` / `flowPicWeight`, kept in the step as `picRoles` / `picWeights`; the roles' sentences added to the step's words).
- 🧩 What each picture brings, for every edit model (was MiniMax-H3 only): the role menu (`H3_ROLES`, new 😶 Face only) on each More pictures card; outside H3 its sentence (`refRoleWords`) is shown under the picture and added to the words (`refRoleSentences`); `ref_roles` to the engine: 😶 Face only sends a face crop (`_face_only_refs`), and 🔍 face close-ups skip pictures that bring an outfit, place or style.
- ⛓ Chain: a step's ＋ LoRA… is a menu (`flowLoraPickOpen` / `flowLoraShown` in flow.js) with a ★ on each LoRA and a find box; ★ favourites (Create's `favLoras`, shared) come first.
- 🕶 Swaps: the face & skin sentence is off unless **🕶 Add face & skin words for me** is on (`swapFaceWords`, saved; sends `swap_face_items` / `read_marks`, both now False by default in the engine; Person swap's `prompt_for(..., face=False)` adds nothing). The words used are saved with each result.
- 🕶 Person swaps keep skin markings and stop adding glasses: a new picture-reader style `marks` (vlm.py) reads the new person in Picture 2 ("Glasses: yes/no", "Skin: …" such as vitiligo patches, freckles, birthmarks, tattoos), `person_swap.read_marks` / `marks_words` turn it into words that name only what they have (the word "glasses" never appears when they wear none: it alone made models add glasses), and skin is kept "in exactly the same pattern and places… don't even out or smooth". Used by 🎭 Person swap (`prompt_for(words, how, marks)`) and every 🕺 swap recipe (`Engine._read_marks`, remembered per file; setting `read_marks`, on). Without the picture reader, `SWAP_FACE_ITEMS` keeps skin patches and no longer mentions glasses. 🎭 Swap anything no longer says "matching Picture 1's skin tone" (it painted the old person's even skin over the new one's patches). "skin tone" in the Person swap words became "their skin exactly as it is (its colours and any patches or markings)".
- ✨ Ready-made looks (💥 SFX, 🪙 Chrome, 💡 Neon, 🔨 Pressed, 🧊 Glass) moved out of the closed "Bevel, glow & colour" section to right under the text's basics, in both text panels (Text & balloons, and Image to image's Text tool): the Glass look was hard to find.
- 🗑 Paint: a "Clear canvas" button beside ✕ (`paintClear`: the photo off, the look and its settings kept).
- ↔ Image to image: a finished result shows **Before / after** by default (a line to drag across, drawn in one canvas the result's size, like Tools' Split), or Result, or Side by side (`i2iSlide`, `i2iSlideDraw`, `i2iSlideDrag`).
- 🎚 Edit with words: your own edit model (a FLUX.2 Klein / Krea 2 / Qwen file you added) takes its family's LoRAs (`editLoraFamily` reads the model's family); before, its LoRA list said "takes no LoRAs", also in 🎭 Person swap.
- 🎭 Person swap: SAM 3.1 isn't fetched again when it's already on the Mac (the folder it went to is remembered in ~/.protoartstudio/sam3.1_folder.txt; no network call or "Downloading" message when it's there; the job asks again online the first time instead of failing).
- 🧊 Glass text look (Text & balloons → Ready-made looks): `text_tool.js` gains `fillOpacity` (Photoshop's Fill Opacity, for every text) and a `glass` effect (`glassBody`): the letters' fill at 0, a drop shadow (Multiply 15 %, knocked out by the letters), a pillow emboss from a float-blurred height map lit at the glass angle / 30° through a ring-double gloss contour (highlights added like Linear Dodge 80 %, shade Multiply 10 %), a white inner glow (Screen) and a fine light edge. Sliders: rim, shine, light angle, tint. Tuned side by side against the recipe's picture.
- 🎭 3D pose stage (`app/renderer/poser3d/`, made by `packaging/vendor_poser3d.py` from 3D Poser for ComfyUI at commit dc09895, Apache-2.0; button "🎭 3D stage" beside 🧍 Pose library in Create's 🦴 Follow a pose and 🎛 ControlNet): its Three.js editor in a frame, up to 4 adult CC0 MakeHuman mannequins (no child body), bodies read from protoart_glb.js (a file page can't fetch()), ComfyUI routes answered locally, auto-sync off, and `protoart_bridge.js` adds 🦴 Use for Pose / 🌊 Use for Depth (postMessage → `poser3d_save` writes the OpenPose, depth, mannequin and normal passes, with `<picture>.keypoints.json` beside the pose and mannequin pictures). Klein / ERNIE get the depth render (soft grey figures; the flat-lit mannequin pass loses the limbs), Krea 2 the exact points (its PoseBridge skeleton drawn from them), SD 1.5 / SDXL the skeleton or depth as an already-made ControlNet map. CSP: frame-src 'self' file:. Smoke case stage3d.
- 🦴 Krea 2 pose control (`backend/krea2_pose.py`; Create → 🦴 Follow a pose with a Krea 2 model, 24 GB+ Macs): the Krea-2 Pose Control-LoRA (adhit-420, MIT, `release/krea2-pose-control-mix025.safetensors`, SHA-256 pinned, downloaded once) runs on mflux's Krea2Controlnet (the same layout as Krea 2's depth Control-LoRA: first.weight/bias + blocks.i.target.A/B). The pose picture's people (pose.py) are drawn as its PoseBridge skeleton (the authors' renderer, ported; byte-identical in the tests) at the size drawn; a skeleton map is used as it is. Strength slider 0.5-1.5 (1.0 default). mlx_worker: load variant "control:<file>|<strength>", generate `control_image`. Not yet on the PC edition or for depth.
- ⚡ Fast vision (`backend/fastvision.py`, Settings → Options, on): ✂ Cut out's BiRefNet (lite), 🌊 Depth Anything V2 Small (`_depth_of`) and 🔍 Real-ESRGAN x4plus / x2plus / anime 6B / general x4v3 (`postprocess/realesrgan.upscale`) run through fastforks 0.5.0 on CUDA or MPS (its kernels on RTX 30+). Only an MIT / BSD / Apache subset of the fastforks-core wheel is vendored (`backend/vendor/fastforks`, made by `packaging/vendor_fastforks.py` from the pinned wheel, SHA-256 checked; no SAM / DINOv3 / Sapiens2 code). Weights: BiRefNet lite and DA V2 Small once from their authors (pinned SHA-256, into ~/.protoartstudio/fastforks); Real-ESRGAN reuses the app's files (checked: exactly the same pixels). Any failure turns that model off for the session and the app's own path runs; nothing non-commercial (FASTFORKS_COMMERCIAL_ONLY=1); Strict offline respected.
- 🎭 Person swap (SAM 3.1) (`backend/person_swap.py`, recipe `person_swap` in 🕺 Swap a character → How): SAM 3.1 (transformers' Sam3Model, Apache-2.0; Meta's weights under the SAM License from unsloth/sam3.1 at a pinned revision, ~1.7 GB on first use) finds the person (the one under a ▭ box / 🖌 paint, else the biggest; "Who to find" words go to SAM), the area is grown, filled, painted black and the person's OpenPose skeleton (pose.py) drawn on it; the picture reader (new vlm style `pose`) writes their pose and expression into the instruction; the edit runs on any edit model with crop-and-stitch, and the result goes onto the original, not the blacked-out picture. Falls back to the painted area when SAM finds nobody.
- 🕶 Person swaps (Replace subject, Smart character swap, Replace character, Standard, Body swap, Head swap…) now add SWAP_FACE_ITEMS to their words: everything on the face (birthmarks, moles, freckles, scars, face tattoos, makeup, glasses, piercings, facial hair) comes only from the new person, in the same place (the old person's glasses used to stay and a birthmark got lost).
- ↕ Chain: a grab bar under each step's words box (`.fn-grip`, uses `flowResizeNode(…, "s")`): drag it down to make the box and the step taller and see a long instruction whole; double-click resets. Documented in What's new and How to.
- 🎭 Transform a person → 🔥 Clothes on fire, ❄ Cool glamour, ✏️ Graphite portrait and ◼ Charcoal & chalk study now have their example pictures on their tiles (assets/presets/tf_fx_fire.jpg, tf_fx_glamour.jpg, tf_fx_graphite.jpg, tf_fx_charcoal.jpg, made with the looks themselves).
- 🖥 Protoart Studio PC, finishing touches: the "one more step" PyTorch banner floats at the bottom of the window instead of squeezing the tabs; 🔍 Enlarge 2× works on MiniMax-H3 clips on the PC (Real-ESRGAN on every frame, ➕ Continue still works); the Video tab hides what the PC engine doesn't have (3-step and H3-Tiny quality, 2 s clips, 🌾 Steppe for clips, the Mac's Model copy and Decoder rows). Smoke: pc-look-create / -video / -train screenshots.
- 🖥 Protoart Studio PC, the remaining Mac features: **LTX-2.5** (Lightricks/LTX-2.5-Diffusers, its own distilled schedule, 64 GB+); **✍️ FIBO captions** (briaai/FIBO-vlm with transformers; message layout and sampling as mflux's FiboVLM, MIT); **🌾 Steppe** for pictures (TensorForger's PyTorch code already in vendor/steppe: FLUX.2 VAE latents 2×2-packed and batch-norm normalized as diffusers' Klein pipeline does); **MOSS-Image** SFT and Base (OpenMOSS's own diffusers pipeline bundled in its repos, `custom_pipeline="pipeline_moss_image"`, Apache-2.0; the Mac's Turbo id runs the SFT model; Kromoss stays Mac-only); **✂️ see-through Klein pictures** (`alpha_torch.py`: AlphaAnything's alpha branch in PyTorch beside diffusers' FLUX.2 decoder, walked block by block; checked to give exactly `vae.decode`'s colours); **➕ continue an H3 clip** (the new part starts from the clip's last frame and is joined after it, sound too; `settings.pc_continue`) and **🧬 RefMods** (each decoded to its picture with the pipeline's video VAE and given as a reference picture; `<Subject k>` → `<Picture n>`); MiniMax-H3 references as diffusers' `MiniMaxH3ImageReference` (5–15 s clips); **🎓 LoRA training** for FLUX.2 Klein 4B / 9B, FLUX 3 Klein, Z-Image, ERNIE, Qwen-Image 2.1, Krea 2, MOSS-Image and Ideogram 4 with Ostris's AI Toolkit (MIT, `pc_train.py`: pinned commit 6eb28f0 fetched as a GitHub archive into ~/.protoartstudio/ai-toolkit, its own venv with PyTorch for CUDA and its requirements (git+ lines as archives, no git needed), a job file per LoRA, progress from its step counter, the LoRA copied to your LoRA folder). The PC's page reads "this PC" where the Mac's says "this Mac" (`pcWords`, text and tips, as the page changes); the Train tab's groups say NVIDIA. Still Mac-only: 🌱 SeedVR2. Tests: test_pc_edition (9).
- 🖥 Protoart Studio PC, the full model range: the PC keeps the Mac's model ids, and every fast-engine model runs on the NVIDIA card through `backend/pc_worker.py`, which speaks the Mac fast engine's JSON protocol (`mlx_engine.MlxEngine` starts it in the app's own Python on the PC; `supported`/`installed` true, `mflux_version` (99, 99), no SIGSTOP on Windows). `pc_worker.BASES` maps each mflux base to its maker's diffusers repo and pipeline: FLUX.1 Schnell / Dev / Krea-dev (+ Fill, Redux), FLUX.2 Klein 4B / 9B / Base, FLUX 3 Image Klein and Base (modular, ComponentsManager auto offload), Z-Image Turbo / Base, ERNIE-Image Turbo / Base, Qwen-Image 2.1 / Turbo, Krea 2 Turbo / Raw, FIBO 2.0 Dev / Edit Turbo, Ideogram 4. generate: text to picture, image to image (`strength = 1 − image_strength`; FLUX / Z-Image img2img pipelines), inpaint (FLUX / Klein / Z-Image inpaint pipelines), edits with reference pictures (Klein, FLUX 3, Qwen 2.1, FIBO), FLUX.1 Fill and Redux, your LoRAs (load_lora_weights + set_adapters); control_generate (Add detail's Z-Image Tile / FLUX.1 upscaler, Fix hands) as image to image without the ControlNet for now; model CPU offload under 16 GB of video memory. `pc_models.to_pc`: original repos, "· NVIDIA" labels without the Mac memory notes, the Mac's 3/4/8-bit copies listed once (`kept_as`, their ids still work), MOSS-Image hidden. MiniMax-H3 on the PC: `pc_h3.py` with diffusers' MiniMaxH3Image / MiniMaxH3 modular pipelines (pictures and edits; clips with sound from words, first / last picture or ⭐ references, LoRAs), 64 GB+. LTX-2.3 and Wan 2.2 5B: `pc_video.py` (diffusers/LTX-2.3(-Distilled)-Diffusers, Wan-AI/Wan2.2-TI2V-5B-Diffusers), 32 GB+, sound written as .wav; the Video tab is back on the PC. The PC package pins diffusers 0.43.0, transformers 5.27.1, huggingface_hub 2.7.0 (+ hf-xet, kernels, tomlkit); PyTorch's folder goes on PYTHONPATH so helper processes find it. Not on the PC yet (they say so): MOSS-Image, LTX-2.5, SeedVR2, 🌾 Steppe, FIBO captions, ✂️ see-through Klein pictures, ➕ continuing H3 clips, RefMods, and LoRA training for the fast-engine models (SD 1.5 / SDXL training works). Nothing of this changes the Mac app. Tests: test_pc_edition (7, including pc_worker's request mapping with a stand-in pipeline); the whole suite as the PC edition: 10 Mac-catalogue checks differ, as expected.
- 🖥 **Protoart Studio PC** (Windows, NVIDIA), from the same code as the Mac app, now "Protoart Studio Mac" (badge "Studio · PA-1 Mac" / "PA-1 PC"). Backend: `platform_info.py` (edition from the OS, `PROTOART_EDITION=pc|mac` to force it; RAM through GlobalMemoryStatusEx on Windows; `torch_device` cuda → mps → cpu; `half_dtype`), every `… if device == "mps" else float32` choice also takes CUDA, SD's MLX route only where `has_mlx()`. `pc_models.py`: on the PC the model list drops Mac-only models (MLX, MiniMax-H3, MOSS) and adds FLUX.2 Klein 4B and Z-Image Turbo through diffusers (`Flux2KleinPipeline`, `ZImagePipeline`, bf16 on the card, model CPU offload under 16 GB of video memory; LoRAs not yet); SD 1.5, SDXL, ERNIE and Anima run on PyTorch as before. `pc_setup.py`: PyTorch 2.14.1 + torchvision for CUDA 12.8 installed once on first run into ~/.protoartstudio/pc-torch (a 🖥 banner with ⬇ Set it up now, job `pc_setup`). Engine messages and the app's status line say "this PC". Electron: python.exe paths, no process groups on Windows (taskkill /T for Force stop, windowsHide), PYTHONIOENCODING utf-8, window title "Protoart Studio PC", updates look for Protoart-Studio-PC-*.zip, Video tab hidden on the PC for now. Build: `packaging/build_pc_app.py` / "Build PC version.command" (runs on the Mac): Electron win32-x64 and Python 3.12.7 for Windows (python-build-standalone), each SHA-256-checked, the lock file's libraries as Windows wheels (pure-Python sdists built locally), → dist/Protoart-Studio-PC-<version>.zip (~450 MB) + .sha256. Not yet run on Windows or an NVIDIA card. Tests: test_pc_edition (5); run_tests.py takes test file names; the Mac suite runs as the Mac edition (`PROTOART_EDITION=mac` by default); smoke pc-edition.
- 🎬 Other video decoders for MiniMax H3 (16 GB+): `vid.h3dec` (Decoder row: Standard / ⚡ Faster / ✨ Crisp) → `h3_decoder`. backend/h3_fast_vae.py downloads on first use the CrispVAE authors' plain-PyTorch decoder (dheeai/ComfyUI-H3-CrispVAE @ c965088: crispvae.py + LICENSE, SHA-256-checked; GPL-3.0, so never shipped or modified) and the weights (Efficient-Large-Model/Sol-H3-VAE sol_h3_vae.safetensors; indhic-ai/MiniMax-H3-CrispVAE minimax_h3_crispvae_int8_convrot, 1,671,838,006 bytes), each pinned to the commit of its first download (X-Repo-Commit, recorded with size and SHA-256 in h3_fast_vae.json). The video worker's last stage hands the latents to h3_fast_vae_run.py (our own runner, a separate process: MPS, bf16 or fp16) and reads back uint8 frames; audio, loudness, ➕ continue and the rest unchanged. The clip's settings note `decoder` (and `precision` when not 4-bit). Tested here with small random-weight Sol and Crisp files through the real loader (CPU); not yet run on a Mac's GPU. Tests: test_h3_fast_vae (4); smoke video-h3-copy checks the row.
- Queue fix (found by the Mac's self-test): a picture for another model now stops a model warm-up (preload) even when it arrives while the engine is still starting (the first job after launch): `make_way` marks the running preload (`stop`) as well as setting the engine's cancel, and the worker checks the mark under the queue lock once it has its engine. Before, the warm-up ran to the end and the picture waited for the wrong model.
- 🧱🧱 MiniMax-H3 full BF16 on 64 GB+ Macs. Picture: `opts.h3_bf16` (settings `h3_bf16`, Create under ⚡ Speed) → engine `full="bf16"` when RAM ≥ `h3_engine.BF16_MIN_RAM` (64); `_h3_get_bf16` downloads the vendored h3-image-mlx BF16 manifest's DiT (Comfy-Org minimax_h3_image_pruned_bf16, 40.2 GB) and prompt reader (qwen3vl_32b_minimax_h3_bf16, 51.5 GB), pinned revisions, size-checked, HF then ModelScope (`download(precision="bf16")`); `_paths("bf16")` + request `precision` → h3_worker passes `precision="bf16"` to h3-image-mlx's denoise (its own BF16 path). Falls back to 8-bit / 4-bit with a status line if the files aren't whole. Video: `vid.h3prec` (Model copy row, 32 GB+: 4-bit / 🧱 8-bit / 🧱🧱 Full BF16) → `h3_precision`; `h3_video_engine.precision_for` gates by RAM (8-bit 32, BF16 64, else the next one down); 8-bit reads the downloaded INT8 ConvRot DiT (no 4-bit copy needed) and the 8-bit prompt reader; BF16 downloads Comfy-Org/MiniMax-H3 diffusion_models/minimax_h3_fl2va_pruned_bf16 @ 692fad8 (size from the server, SHA-256 checked, `.ok` note) and uses the BF16 prompt reader when Create's is here. Smaller copies are never deleted. Licences unchanged (MiniMax community licences, files fetched on the Mac, never re-hosted). Tests: test_h3_bf16 (5).
- 📐 Each model starts on its own ★ size: `starSizeFor(ratio)` (the family's ★ tier capped by RAM: <12 GB 1024, <24 1280, <48 1536; the shape you were on; if that shape has no ★ size there, the nearest ★ one the same way round, e.g. MiniMax-H3 2:3 → 1088 × 1456) applied in `onModelChange` after the model's defaults (steps / guidance / sampler unchanged; 💾 saved model defaults still win); the 8 GB Medium rule keeps the shape too. `useStarSize` (★ Use it beside “Best for …”). `onModelChange` no longer throws on a model without `defaults`; `loadSamplers` copes with an empty list. Smoke create-model-star-sizes.
- 🔥 Queue flame colour fixed: `.job-engine { filter: none !important }` (against theme glows) also wiped `.flame-*`; now only flames without a colour are cleared and the colours are `!important`. A running job with no time yet (still loading) is red. Smoke queue-flame-colour (fails on the old stylesheet).
- 📐 Create → Size rebuilt: shape tiles (sizeShapes/shapeTiles; the model's preset when within 6% of the shape and 11% of the tier, else the 64-multiple pair nearest the tier's pixels within 3%, 16-multiples within 1.5%; twins resolved to the nearer shape), Small/Medium/Large via pickTier (keeps the shape), ⇄ Turn, ★ on makers' sizes, and an all-sizes list (allSizes: tiny 256–640, each tier, the model's other sizes) labelled W×H (a:b). Replaces the Max size dial, the three shape cards and the More grid. currentTier tolerance 12%.
- ↶ Undo / redo in text boxes: renderer/text_undo.js keeps a per-box history (typing merged into words; app-side changes such as Styles / Enhance / presets found on focus or ⌘Z as their own step), applied with an input event so v-model follows. ⌘Z / ⇧⌘Z (keydown, capture) and Edit → Undo / Redo (now custom items sending menu:action "undo"/"redo" → editUndo: the text box, else Adjust, else Puppet warp, else execCommand) and the right-click menu use it. The browser's own undo lost the history whenever the app set the prompt. Smaller LoRA ✕ in Create / Image to image.
- 🎬 More video models (backend/video_more.py): LTX-2.3 q4/q8, LTX-2.5 q4/q8 (dgrauet/ltx-2-mlx @ 8c3558b, MIT) and Wan 2.2 TI2V-5B q8 (Blaizzy/mlx-video @ 87db56a, MIT; weights Anes1032/Wan2.2-TI2V-5B-mlx-q8, Apache-2.0), RAM-gated (16/32/32/64/96 GB; LTX --low-ram below roomy_gb). Each engine in its own venv (venv-ltx, venv-wan) from GitHub archives at pinned commits; weights via huggingface_hub at a revision recorded on first download (video_more.json); generation offline (HF_HUB_OFFLINE). Runs the ports' CLIs as subprocesses with Stop and the memory guard; tqdm / [phase] lines become progress. LTX licence accepted in-app; LTX needs the Mac's own ffmpeg (not bundled: GPL builds), a chosen file or Homebrew/MacPorts paths; sound split to .wav for the player; poster from the first frame. engine.make_video → _make_video_more for model ids; video_status returns "more"; Video tab Model row, setup card, per-model size/length/quality; H3-only rows hidden. Tests: test_video_more.py; smoke video-more-models. Not run on real hardware yet (needs a 16 GB+ Mac).
- 🔍 Refiner LoRA in Create's Hi-res fix (SD 1.5 / SDXL, PyTorch): form.hires.loras [{name, weight}] + keep_main; hiresLoraChoices / hiresLoraAdd; cleanExtras sends them. engine.generate passes the picture's LoRAs (+ Fast/PhotoMaker extras) as hires["_main"]; _hires_fix applies keep + refiner LoRAs (a refiner of the same name re-weights it), runs the pass (_hires_pass, split out), and always restores the picture's LoRAs (finally). Image info: "🔍 Hi-res fix + refiner LoRA …". Tests: test_hires_refiner_lora.py; smoke create-hires-lora.
- 📚 Style library: app/renderer/style_library.js (window.LIB_STYLES / LIB_STYLE_CATS = [cat, all, without NSFW]; ~3,870 styles in 54 categories) built by packaging/tools/build_style_library.py from wolfden/ComfyUi_PromptStylers (MIT, twri; permission confirmed by the author on Discord). Artists file → packaging/tools/artist_looks.txt: each artist's look written in plain words (no names in the app), sorted into painters (by era), illustration & comics, photographers, sculpture/design/architecture, digital & concept; same look merged, too-plain ones and non-artists (writers, film makers…) left out. Adult and gory styles kept with `nsfw: true` (shown only while Hide NSFW is off; LIB_CATS counts follow it; applyZStyle refuses them while hidden); a sexual style with any sign of youth is never included (two entries left out). Junk test entries rewritten into clean styles, "Hate Crime" → "Haunted site of past violence", Klimt / Fragonard → plain looks, Sub/Under city styles → Underground cities. Duplicate names kept as `aka` for search (libMatch). Brand/franchise/camera names renamed; SDXL weights and filler stripped. 🎨 Styles: 📚 Library tab (category select + search; main search lists library matches after ours); applyZStyle / stylePromptFor / zstyleTip handle `lib` styles (negative only for SD families or CFG > 1.5); library ids prefixed lib-.
- Edit recipe 🫥 Find hidden parts (tf_amodal): nomadoor's Klein 9B Schematic amodal-segmentation LoRA (FLUX non-commercial, downloaded from Hugging Face), "Generate an amodal segmentation mask of [TARGET] in the input image."; base9 recipes run on Klein 9B Base when installed, else the fast 9B. Chain step and Image to image edit sampler menus grouped as Create's (samplerPicksFor, stepSamplerMenu; samplerOpt/samplerSteps take the step's model).
- 🏷 Fix a LoRA's type from where LoRAs are picked (Head swap's LoRA menu, Edit with words, Add detail, the own-LoRA boxes, Chain steps): a small window (ltFix) with search, the current type, the type buttons (the one the place needs outlined) and Move into that type's folder; uses setLoraFamily, unlocking a locked type first.
- Image to image: a recipe with its own LoRA (🧑 Head swap, character swap…) can use your own LoRA instead (LoRA menu; remembered per recipe in protoart.recipeOwn): it runs on the edit model of its type, and the recipe's LoRA isn't downloaded for it.
- Image to image Recolour: the live colour is drawn in the big Preview too (until a result is saved; a change shows it again); the picture's crop / straighten / remove links spaced; the smoke test brings its own picture (it borrowed an earlier test's).
- Image to image: 🔍 Add detail takes your own LoRAs for its engine (Z-Image / FLUX.1 / SD; detail_upscale passes them to the fast engine); Add detail and Face swap can hand an edit-model LoRA (Klein, Qwen-Image 2.1, FLUX 3, MOSS, MiniMax-H3, Krea 2) to ✨ Edit with words, set up with the matching edit model, written words and, for a swap, the face photo as picture 2.
- Chain, Create, Image to image and Edit with words: LoRAs can be reordered (▲ ▼); Chain: a step's LoRAs and their weight saved as the default (☆ / ★, ↺), shared with Create's saved LoRA weights; a LoRA added to a step starts at its saved weight.
- Home: Create's card shows the prompt ("a sleeping fox, cozy warm scene") on masking tape over the fox it made, in place of the mummy picture.
- 🧪 Compose window (compose_engine.js, compose_tool.js; Tools → ⚡ Quick tools: 🎞 Double exposure, 🧷 Place on a surface, 🔥 Fire trail). Double exposure: the canvas's own blend modes (screen, lighten, multiply, overlay, soft-light, darken, difference, luminosity, normal), opacity, move (✥ handle) / size / turn / flip, fade (linear or soft edges, destination-in gradient), black & white either picture, a brushed mask (hide / show). Place on a surface: step edges found inside the 4-corner quad (the quad straightened by a square-to-quad homography, each row scored for straight lines, a slope search, where the light changes the same way all along; light→dark going down = a step's nose, dark→light = its foot; two the same way in a row means a thin far step was missed, so the best opposite edge between them is put back). Every tread and riser is its own plane with its own homography: feet lie on the corner lines, noses straight above the foot below (risers stand upright), so the picture does not jump sideways at each fold. The planes are unfolded into one strip (risers 1 tall, treads `depth`, cut-off end planes a share), the picture is placed on the strip (✥ position, size, turn) and inverse-mapped per pixel with bilinear sampling. Shading = (photo light ÷ its 80th percentile in the quad)^amount, so paint on a riser in shade is darker; "worn paint" lets the dark grain show through. Checked against a ray-traced staircase painted in 3D. Words can sit on an arrow-shaped band. 🏢 Corners & walls: points along the top and bottom of the walls (➕/➖ folds), one homography per wall; each wall's true width-to-height from its homography (|K⁻¹h1| / |K⁻¹h2|), with the focal length found from the walls' right angles (h1ᵀωh2 = 0, the median over the walls); checked against a ray-traced building (focal 1101 vs 1100, both wall widths exact). ▭ Flat = no step finding. ✏️ Draw the planes: a chain of lines across the step edges (bottom to top), one homography per plane, all as wide as the stairs and as long as their true aspect says (same focal estimate); ➕ Next step up extrapolates the line two below by one step (steps alternate front / top); 🪜 → ✏️ "Fix the lines by hand" turns the found steps into that chain. ▦ Grid: equal real-size squares drawn on every plane (preview only). On a real photo, step finding took a stone lip for a whole step; drawn planes matched the vanishing-point planes. 🛢 Round: left/middle/right points on the top and bottom rims (each rim a half-ellipse), a pixel's place found by a few fixed-point steps (across between the sides, down between the rims), the angle round from asin(2u − 1), unfolded width = π·diameter / 2 in heights; grid drawn along the curves. Blend modes for the placed picture: painted on (as before), multiply, overlay, soft light, light projection (b·(0.25 + 1.6g) + 0.12g²), screen. 🖌 Keep things in front: the Double exposure brush mask, applied over the result (black = the photo shows). Tried on a concrete tower (round), a cyberpunk block (overlay at the corner) and an illustrated building. Text & balloons (Tools and Image to image) gets "Wrap onto the photo": 🏢 Round a building, 🪜 Down the stairs, ▭ On a wall or floor. The Compose side panel scrolls on short screens instead of squashing its rows. Fire trail: the shape (words, or a picture's see-through or bright parts) drawn 140 times (60 in the live preview) along a quadratic curve through three handles, fainter, wider and blurrier with distance, wobbling across the path, added up, normalised, modulated by value noise and gradient-mapped (fire, blue, green, purple, smoke), the shape glowing on top. Saved through `adjust_save` with editors "Double exposure" / "Place on a surface" / "Fire trail" (suffix `composed`). Names use `cps` (the app's Compare already uses `cmp…`): test_compose.py checks for collisions. Smoke: compose-fire, compose-double, compose-surface.
- 🖌 Paint ✎ Pencil outline (`kind: outline`): grey ÷ blurred grey (the colour-dodge sketch, +0.03 against dark noise), Sobel find-edges above a threshold, levels gamma, light paper grain. ◩ `split` / `split_at` for every look: `render` now wraps `renderLook` and draws the photo across the lower-left of a slanted line with a white edge. Chain's 🖌 Paint step has the switch; templates photopencil, photopencilsplit.
- 🧴 Skin texture rebuilt (adjust.js `skin` shader): a depth field (soft pit pores at two sizes, faint broken Voronoi creases, fine value-noise bumps) lit from the top left by its slope (dimples with a shadowed and a lit rim), plus soft uneven redness (`skRed`) and skin lines (`skLines`); pore size reaches close-up scale (cubic term). Starting points ADJ_SKIN_PRESETS (Whole face, Close-up, Rough / older). Named 🧴 Skin detail brush; also in ⚡ Quick tools.
- 🔗 Chain templates sketchrender (sketch → finished 3D render, material in brackets) and sketchflat (sketch → clean colour artwork with gradients, then vectorized), on FLUX.2 Klein 9B first.
- 🏠 Home's 🖌 Paint a photo card shows the woman with the afro as a ✏️ Graphite portrait (assets/home/paint_after.jpg, made by the app's own engine at default settings), framed on her face, and the card opens Paint on Graphite.
- 🖌 Paint: ✏️ Graphite portrait and ◼ Charcoal & chalk (`kind: graphite`): tone from half-levelled luminance, softened by Brush size, local contrast by Detail; strokes from a line-integral blur of noise along a diagonal hatch (−0.95 rad) that turns to follow strongly lined places (coherence × edge strength), a crossing set in the darks, made at up to 2.2× the work size (`q`) so full-size saves are crisp; paper tooth at the output size; `fade` (Edges) gives out towards the sides with a ragged noise edge; charcoal: grey paper, white chalk on the lights. Sliders shown per look (Hatching, Edges, Stroke length, Hatch spacing; no Colour). `paintSlVal` gives a slider the look's own default. Image to image Restyle recipes `tf_fx_graphite`, `tf_fx_charcoal`; `paintLookFor` maps them to the Paint looks. test_paint.py, smoke home-paint.
- 📁 My chains folders ask first: a chain dropped on the middle third of another (`flowMineCenter`, was 28-72 %) opens “Put these two chains together in a folder?” (`flowUi.mergeAsk`: name it, 📁 Make the folder, ↔ No, just move it here, Cancel); a drop on a folder asks too. Don't ask me again (`protoart.mineAskMerge`; back on from a chain's right-click menu). A “📁 drop to make a folder” label while hovering. A dragged folder moves all its chains (`mineDragFolder`) and is never stacked into another. Smoke: mine-merge-ask.

## 1.6.50
- 🖌 Paint: ◐ Stencil look (`kind: stencil`: the levelled picture smoothed by Brush size × (1.4 - Detail), local contrast by Detail, cut at the Threshold `level` with a one-pixel soft edge sampled bilinearly (clean when enlarged), 1-3 `tones`, `ink` / `sheet` colours, Texture = spray grain, Colour → the photo's own flat colours). Hatching (`hatch` 0-2, `hatch_gap`) for Pen and ink and the pencils. Looks show only the sliders they use (`paintShows`, look-specific names `paintSlLabel`). 📚 From the Library (`paintFromLibrary`, the Library picker above the Paint window: `.lib-over`). 🖌 Paint in the menu bar. 👁 Hold to compare at the painting's on-screen size (`paintHoldStart`, the photo kept at 1600 px). Saved paintings no longer go into Create's session. test_paint.py.
- 🧱 Full (Base) models for Macs with more memory, as mflux-community's ready-made 4-bit fast-engine copies (mflux 0.24 runs each by its base name): Z-Image Base (`zimage_base_mlx_q4`, z-image), ERNIE-Image Base (`ernie_base_mlx_q4`, ernie-image), FLUX.2 Klein 4B Base (`flux2_klein_base4b_mlx_q4`, pinned) and FLUX 3 Image Klein Base (`flux3_klein_base_mlx_q4`) on 16 GB; FLUX.1 Dev 4-bit (`flux_dev_mlx_q4`, 16 GB); FLUX.2 Klein 9B Base (`flux2_klein_base9b_mlx_q4`, 32 GB: ~22 GB peak at 512 px) and Krea 2 Raw (`krea2_raw_mlx_q4`, 48 GB). Each has `full_of` (its fast version): Create's model line offers the full version when it fits this Mac (`fullModelNote`) and back. 25-50 steps, guidance 4. FLUX 3 Klein Base gets real guidance on the fast engine (the distilled one still none). Edit with words on any FLUX.2 Klein uses its own guidance (`edit_cfg`). MiniMax-H3-Image 🧱 Full 8-bit model (setting `h3_full`, 32 GB+): reads the downloaded INT8 ConvRot files directly (h3-image-mlx's own W8A8 path) instead of the 4-bit copy, falling back to it if they're gone (`h3_engine._paths`). MOSS-Image's 50-step model is marked as Turbo's full version. test_klein_workflows.py.
- 🧩 FLUX.2 Klein edit workflows from ComfyUI's templates (Comfy-Org/workflow_templates, MIT: image_flux2_klein_text_to_image, image_flux2_klein_image_edit_4b_base / _4b_distilled), done the app's way (no ComfyUI needed): the app already edited with Klein 4B / 9B and extra pictures as references, as those workflows do (`ReferenceLatent` per picture). New two-picture recipes from their examples: 🏷 Logo on a product (product + logo → the product in the logo's colours with the logo on it) and 🛋 Person into a room (person + room). Your own Klein *Base* file (`klein_file`, the un-distilled one) now edits with its own guidance (`edit_cfg` from its defaults) instead of 1, as the Base workflow's guidance 5 does. test_klein_workflows.py.
- ⚡ Faster start on 8 GB Macs (from your logs: the LoRA list took 48–72 s, system info 15–46 s, the fast-engine check up to 29 s, the model list 23 s). The LoRA list keeps what it learned about each file (family, clip skip, flavour…) in `lora_list_cache.json`, so a file that hasn't changed (same modified time and size) isn't opened again (`loras._row_facts`). Your model folders' checkpoints are remembered the same way between runs (`model_scan_cache.json`), and the check for diffusers folders is asked once per folder, not once per file. `system_info` no longer imports PyTorch and diffusers before answering: it starts that import in the background (the first picture starts sooner too) and shows last run's versions until it's done; the window asks again for Settings' version line. The fast-engine check, which waited in line behind it, answers at once. test_lora_list_cache.py, test_model_scan_cache.py.
- A LoRA or add-on made for another model or size now says so in plain words (“doesn't fit this model… turn the LoRAs off, or pick ones made for this model”) instead of “mat1 and mat2 shapes cannot be multiplied…”.
- 🖌 Paint: a photo as a painting or drawing in a second, no AI, adjusted live. Nine looks (oil paint, thick paint, watercolour, pastel, colour pencil, pencil sketch, pen and ink, comic, dots), our own engine (paint_engine.js) from published methods: painterly strokes that follow the picture's directions, coarse to fine (Hertzmann 1998; the direction from a smoothed structure tensor), XDoG lines (Winnemöller 2012), procedural hatching, halftone, pigment and wet edges, paper grain and canvas weave, thick-paint relief lit from the top left. Fast the way desktop painting filters are: the picture analysed once, the preview painted at screen size, a newer slider move cancels the older one, full size (up to 2400 px) only on 💾 Save. Made for beginners (paint_tool.js): a window with 1 Pick a look (each look shown on your own photo), 2 Adjust (four plain sliders: Brush size, Detail, Texture, Colour; ▸ More controls), 3 Keep it (💾 always in view), 👁 Hold to compare, drag-and-drop. Easy to find: a Home card (painted by the engine itself), Tools → ⚡ Quick tools, 🖌 on every picture (Create, Library, right-click, Image to image's result and its 🎨 Restyle, Tools' original and result), a 🖌 Paint step and a “Paint it, then let AI refine it” template in Chain, and a 🖌 button when a painted 🎨 Style or 🧭 Atlas look is picked. ✨ Make it richer with AI (optional) sends the painting to Image to image → 🔄 Change it at 30% with the look's words. Saved through `adjust_save` (editor “Paint”). test_paint.py, UI smoke home-paint.
- 🦶 Fix feet and 🦵 Fix arms & legs, beside 🖐 Fix hands (Image to image → 🖐 Fix hands & feet, and Chain's 🖐 Fix hands & feet step: Hands / Feet / Arms & legs). Feet are found by Florence-2 (“foot”, then “feet” or “shoe”: `foot_boxes`), arms and legs come from a box you draw (▭ on Chain's 🖼 step); each is cut out with room, redrawn and put back (`face_redraw` target feet / limbs, `BODY_PARTS`). The newer edit models are told what to fix (`_fix_words`: five separate toes, one foot per leg; no fused, extra or missing limbs): FLUX.2 Klein (9B first, 6 steps), FLUX 3 Klein and now Qwen-Image 2.1 Edit too (also for hands). Chain templates Fix feet (and hands), Fix fused arms or legs. test_fix_feet.py, UI smoke i2i-fix-feet.
- Fixed: a FLUX.2 Klein 4B LoRA with no training notes and no size in its name, used on Klein 9B, stopped the job with “[matmul] … (1,7614,4096) … (3072,32)”. `klein_lora_size` now reads the size from the LoRA's own layers when nothing else says it (3072 wide = 4B, 4096 = 9B), so it's left out with a note, as other-size Klein LoRAs already were. test_klein_lokr.py.
- 📄 Paper lettering (Tools → ⚡ Quick tools; no picture needed): type words and get them as cut and folded paper, drawn on a canvas (paper_text.js, no AI, so every letter is what you typed): ⤵ Peel down (cut out and folded down at the foot, the flaps' backs upside down below), ⤴ Fold up (each letter's foot folded up in front of a coloured sheet), 🚪 Swing open (each letter opened on its left edge onto a starry sheet), 🎀 Ribbon fold (folded at the middle, grey shadow layer) and ⬇ Pressed in (white on white). Your colours, fold, font, size and capitals; paper grain and soft shadows from one light; saved to the Library (`adjust_save`, editor “Paper lettering”). test_paper_text.py, UI smoke tools-paper-text.
- 🎛 ER-SDE on every model that can change sampler, not only MOSS-Image: SD 1.5 / SDXL (er_sde_sched.py: diffusers' Euler with the ER-SDE update in its VE form, Karras σ, ε or v prediction) and the fast engine's FLUX, Klein, Z-Image, Qwen, ERNIE and FIBO (`mflux_samplers` kind `er_sde`). From the paper (Cui et al. 2023; its reference code qinpengcui/er-sde-solver is MIT). test_er_sde_everywhere.py.
- ➕ Chain template “Add a person to a group picture”: box the empty space on the group picture (▭ Mark a face or area), who joins in the second 🖼 step; one ✏️ Edit with words step (FLUX.2 Klein, 9B first, face close-ups) redraws only the boxed area. test_swap_loras.py.
- 🌙 Moondream 2 as a picture reader (vikhyatk/moondream2, Apache-2.0, its 2025-06-21 release, ~3.9 GB; mlx-vlm 0.7.4 reads it in the Qwen reader's environment), and a “read by” menu in 🖼 From image → Describe beside the Settings one (Qwen3.5 4B, Moondream 2, VisionPsy2, Inkling 2 Mini). `vlm.SMALL` entries can pin their own revision and chat-template switches. test_vlm_visionpsy2.py.
- 🎬 Video export format (Settings, like Draw Things'): 💾 Save video as… (Video tab, and 🎬 in a clip's details) saves a copy as H.264 (.mp4, a straight copy), HEVC, ProRes 422 or ProRes 4444 (.mov; ProRes on 16 GB Macs and up), made by macOS's exporter (`/usr/bin/avconvert` presets, or the same AVFoundation presets from a JavaScript for Automation script), with the clip's .wav beside it. main.js `video:saveAs`. test_video_export_format.py.
- 🎛 Samplers: all of Draw Things' list on every model that can change sampler. SD 1.5 / SDXL already had the 20; flow models (FLUX, Klein, Z-Image, Qwen, ERNIE, FIBO, MOSS) now list DPM++ 2M Karras, PLMS, DDIM, LCM, TCD (+ Trailing), and the Trailing / AYS names, run as Draw Things runs them there (`flow_samplers.resolve`: Trailing / AYS / Karras are the model's own schedule, DDIM is Euler); new flow kinds `lcm`, `tcd` (γ 0.3) and `plms` (Adams-Bashforth on the velocity). MOSS-Image also gets the DPM++ SDE names. A flow model's sampler no longer shows SD's step counts (45 for DDIM on Klein). test_dt_sampler_names.py. ★ Recommended settings for each: SD 1.5 / SDXL step ranges (`RECOMMENDED_STEPS`, ER-SDE 20), guidance 1.5 for LCM / TCD (`SAMPLER_CFG`) and a one-line note (`SAMPLER_NOTE`: “Align Your Steps: as good in 10 steps…”); on flow models the model's own step count times the sampler's factor (`FLOW_STEP_FACTOR`: multistep ×0.75, DPM++ SDE ×0.5, Substep capped at 9) worked out by `recSteps`. The Sampler menu now says which to use: ⚡ Fastest and ★ Best quality at the top (flow models: Euler Substep, the model's own Euler, UniPC; DPM++ 2M, ER-SDE, Euler A; SDXL's best quality adds ER-SDE), the rest grouped by what they're for (⚡ Under 10 steps, 📐 Align Your Steps, 🧪 With an LCM or TCD LoRA, ↘ Trailing, All other), and every line shows its recommended steps and a short note (`samplerOpt`, `samplerSteps`).
- 🧭 Atlas (Create → prompt tools): a prompt built from menus. Who (subject, age, heritage, build, hair, hair colour, eyes, facial hair, make-up, outfit, accessory, expression, pose, gaze), Where (place, time, weather & season, era), How (style, mood, lighting, colours, framing, camera, composition, detail), and 60 one-click Looks with ★ My looks. Sentences or SD tags (`naturalPrompts`), “🎲 any” menus become {a|b} wildcards, 🎲 Surprise me keeps your own picks. Our own lists (atlas_data.js; the idea of ComfyUI's Style Atlas, which has no licence, so none of its text or files), no brand, character or artist names. atlas.js, test_atlas.py, UI smoke create-atlas.
- A recipe's LoRA is fetched only once your LoRA list has been read (`lorasReady`): on 8 GB the list takes up to a minute after opening, and a recipe picked in that time went to Civitai / Hugging Face again for a LoRA already on the Mac. Once downloaded, a recipe LoRA is used offline.
- Fixed: 🧍 Body swap (Qwen-Image 2.1 / Krea 2), 🧑 Head swap on Krea 2 and 🧬 Smart character swap said "That LoRA isn't one of the recipes' LoRAs" when getting their LoRA: their files were missing from the backend's download list. A test now checks every recipe LoRA the app offers is on it.
- Fixed: on 8-12 GB Macs a job that uses no model (🎭 Face swap and others) waited minutes behind the app getting a Create model ready in the background; any job now stops that load there. A getting-ready SDXL / Pony load that fails on the fast engine (a GPU timeout when memory is short) no longer goes on to a slow PyTorch load; the model loads when you make a picture.
- ↔ Expand with ✨ Klein 9B zooms out from the picture itself (like MiniMax-H3: `zoom_out_prompt`, your picture found with `locate_in` and put back): on a green border with no LoRA it handed the green back. The ⚡ list only shows models Expand can redraw with (Z-Image, ERNIE, FLUX.1, Qwen-Image, Krea 2; not MOSS-Image or FLUX.1 Fill twice), with longer names where two read the same (`expandFastName`). test_qwen_expand_krea_route.py.
- ↔ Expand: ✨ Klein 9B (`outpaint_klein` with `edit_model` 9B: no 4B outpaint LoRA, `KLEIN9_OUTPAINT_PROMPT` on the green border) and a ⚡ button for every fast model on the Mac (`expandFastModels`, `form.expand_fast_id`), not only the one at the top. test_swap_loras.py, UI smoke i2i-expand-top-klein.
- ↔ Expand with “The model at the top” when it's FLUX.2 Klein (or FLUX.1 Fill, Qwen-Image 2.1, MiniMax-H3, a ⚡ fast model): that model's own way of expanding (`outpaintAuto`), instead of “Image to image works with SD 1.5 and SDXL models” and a greyed-out Expand. UI smoke i2i-expand-top-klein.
- 🖐 Fix hands on FLUX.2 Klein: 6 steps for each hand's crop (`HAND_STEPS_KLEIN`; Klein's default is 4), the most reported fix for Klein's hands, in a smaller square on 8-12 GB Macs (`HAND_WORK_SMALL` 576, was 768; 768 on bigger Macs, was 1024), so a hand takes less time than before (9B on 8 GB: ~8 min with 6 steps at 768 → ~4).
- 👥 More person-swap LoRAs, as Edit with words recipes (Image to image's 🕺 card and Chain): 🧬 Smart character swap (Klein 9B, Hugging Face ameno-tech, Apache-2.0, trigger jhuangswap), 👤 Replace character (Klein 9B, Civitai 2829085 v3192138, FLUX non-commercial), 🧍 Body swap (BFS, MIT: Qwen-Image 2.1 Edit, and Krea 2 experimental), and BFS's Krea 2 head swap v1.1 for 🧑 Head swap. Recipes can have a `krea2` file and a `prompt_krea2` wording; Qwen/Krea-only recipes switch the edit model (and back), 9B-only ones run on 9B (Chain too: `flowRecipeModel`).
- ⤓ A recipe's LoRA is fetched as soon as it's picked (and by ✨ Edit if it's still missing), instead of a button to press; 🎚 Use its LoRA (on by default; `recipeLoraOffs` / a Chain step's `recipeLoraOff`) runs the recipe's words alone. Chain templates: Smart character swap (Klein 9B), whole body (BFS, Qwen-Image 2.1). test_swap_loras.py.
- 🧑 Person swaps blend only what the model really changed (`change_matte`: the colour difference, the big connected shape of the new person with its holes filled, a photo-like edge, never outside the painted / boxed area). Before, a ▭ box was faded in over ~5 % of the picture: soft halos round the new hair and a seam where it crossed the other person. test_char_swap_card.py.
- 🕺 Swap a character with two people in Picture 1: a painted or boxed person bigger than ~45 % of the picture was edited as the whole picture, the model changed the other person and only the (unchanged) painted area was kept, so nothing changed. Every person recipe (`PERSON_RECIPES`: head swap, character swap, replace subject, 🎭 swap anything, into pose) now cuts close around the painted person, says which side they're on (`painted_side`: “Only the person on the left of Picture 1 changes”), and warns when the painted area comes back unchanged (`painted_unchanged`). The card picks 🔁 Replace subject first (the closest likeness, as in the boxing-ring test), with a tip to ▭ box one of several people; the Chain template uses it too, on Klein 9B first.
- 🕺 Swap a character: a recipe kept from before came back without its words, so ✨ Edit said “Describe the change in the prompt”. `charWords` refills them when the card or a way is picked, and Edit with words uses the recipe's own words when the prompt is empty. UI smoke i2i-char-swap.
- 📐 Perspective (perspective.js `PerspectiveMixin` / `PerspectiveLogic`, backend perspective.py, commands perspective_auto / perspective_save in NET_QUICK): guides for ⇕ verticals, ⇔ horizontals, ✥ both or ▭ a rectangle, ⚡ Auto (OpenCV line segment detector, the longest far-apart upright / level edges, drawn longer), Intensity, a live result (CSS matrix3d of the homography), ✂ crop to the biggest inscribed rectangle (same grid method in JS and Python) or keep whole with see-through corners; saved with OpenCV's warpPerspective (Lanczos) as a new Library picture (suffix “straightened”). From Tools (Quick tools tile and beside ✂ Crop), Image to image (📐 straighten), the Library's menu and picture details. test_perspective.py (JS homography = OpenCV's, every mode straightens its guides, Auto + warp makes a leaning building upright), UI smoke tools-perspective.
- 📐 Create → Size: one table in `sizeTiers` (Small, Medium, Large, the makers' ideal side, then XL / 16 MP for big-picture models); the ideal tier is labelled “★” and `idealTier` shows a line under the knob. “Draft” / “Best” are gone. FLUX.1 / FLUX.2 768–1280 (was 512–1024), FLUX 3 Large 1448 (BFL's 1.5K), FIBO 2 gains Large (1216 ★), Qwen-Image 2.1 Small / Medium / Large. test_model_sizes.py (every model type: Small < Medium < Large and an ideal among its sizes), UI smoke create-size-ideal.
- 🕺 Image to image → Swap a character (`I2I_GROUPS` "people", `CHAR_SWAP` in i2i_canvas.js: swap = into_pose / replace_subject / character_swap / swap_anything, pose = copy_pose / pose_transfer; `pickCharSwap`, `pickCharMethod` (remembered per job in protoart.charMethod.*), `charSwapPictures` ⇄, `leaveCharSwap`; the other recipe lists hidden there; box captions “who goes out / who goes in”). Chain templates swapperson and copyposesimple. test_char_swap_card.py, UI smoke i2i-char-swap / i2i-char-card.
- 🧠 Queue rows name the model of jobs without a "model" (`job_model_label`: the edit model, else the default edit model; `model_label` in the snapshot; `jobModel` in both queues).
- ↔ ↕ Chain steps: wider grab strips with visible grips, side edges also change the height when dragged up or down, `NODE_W_MAX` 900 → 1600; the Next row centred. UI smoke chain-resize-drag checks the edges can really be grabbed.
- 🎚 LoRA rows with the on/off tick: five columns (`.lora-row:has(> .lora-on)`), so ✕ stays small at the end (it wrapped onto a wide line of its own). UI smoke create-lora-x.
- FLUX.2 Klein: a LoRA made for the other size is left out with a status note (`klein_size_fit`, `klein_lora_size` in engine.py) instead of stopping the job in the worker. test_klein_lokr.py.

## 1.6.49
- Create's top bar: Hide NSFW and Hide People side by side on their own line under the preset (`.slot-hide`), so the preset menu keeps its width.
- 📁 Folders in My chains (`flowFolders` in protoart.mineFolders; drop on a card's middle = new folder, on a folder = add; ⤴ / drop on “← My chains” = take out; Unstack; one-chain folders empty themselves). UI smoke mine-folders.
- Queue: ⤒ Next and ▶ Now on each waiting job (`runNext`, `runNow`: the running job is sent back with `_queue_at` 0, `JobQueue.put_at`). test_queue_put_at.py.
- 🔒 Seed lock (`form.seed_lock` / `seed_locked`, a watcher puts it back unless typed; `toggleSeedLock`). 🔥 Queue flame colour (`flameKind`: running by share left, waiting by length; `jobEtas` gains `est`). UI smoke seed-lock.
- 🖼 MOSS-Image image to image: `moss_worker._INIT` (start part-way down from the picture encoded by FLUX.2's encoder, `moss_engine.vae_encoder_dir`; a mask keeps the rest, re-noised each step, then pasted back exactly), from `generate` (`_moss_init`); Change it, Denoise, Expand, Chain Redraw, regions by parts when an area has a LoRA; turbo copies use the original model (24 steps, CFG 3). FAST_I2I, DENOISE_FAMILIES, REDRAW_FAST gain moss; three_people prefers MOSS. test_moss_i2i.py.
- 🧷 Keep the untouched parts pixel-perfect after Edit with words (`postprocess/pixel_perfect.py`, AVS Pixel Perfect, MIT: SIFT alignment, change mask, 5 px blend with border colour matched); `pixel_keep` (on), skipped with a painted mask, Combine, Camera angle and whole-picture recipes; whole-picture changes left alone. Needs numba + OpenCV (in the app). test_pixel_perfect.py.
- 🗺 Prompt sets in the prompt list (`batchSets`: scene line + area lines, sets split by ===): one job each with Regions (area LoRAs kept), else one prompt. UI smoke batch-sets.
- 🎚 LoRA per 🗺 region (`regions.loras`, by-parts models): each area's redraw gets the whole picture's LoRAs plus its own (strength at least 0.5; refine 0 is raised to 0.5 when an area has one). test_region_loras.py.
- 🎚 LoRA on/off tick in Create and Image to image (`l.on`; `cleanExtras` and `generate` drop unticked ones).
- 👥 Chain template `three_people` (make → select 1st/2nd/3rd of 3 → redraw each with its own prompt and LoRA → enhance). 🎯 Select: `which` / `of` (find_words keeps the column of that person, `person_column`: borders half way between faces, else even). test_person_column.py.
- 📊 How to → Speeds: `OTHER_SPEEDS` (M5 Pro 24 GB from a tester's 1,840 pictures, M1 8 GB from the developer's log), notes for M4 Pro (about 20% slower) and battery; 📊 Work out my speeds (`speed_report.py`, command `speed_report`: median minutes per picture by model and size from logs/speed.jsonl) and 📋 Copy for Discord. test_speed_report.py.
- Queue: ▾ Fold moved to the left of the queue head (Create and Image to image; `.queue-title` takes the middle).
- 📋 Ticked list: ☑ Select all / ☐ Deselect all; for a PDF, “Split by” (`pdf_prompts.MODES`: auto, titled, numbered, labelled, quoted, paragraphs, lines) and 🧹 Tidy (`tidy`: labelled fields → one flowing prompt), read again with `pdfReread`. Tests in test_pdf_titled.py.
- Chain: ■ Stop chain / ■ Stop all chains (were ■ Stop / ■ Stop all), titles say other tabs' jobs keep going; a `.flow-scope` line counts them; header Queue / Time left titles say every tab.
- 👁 MOSS live preview with ER-SDE / UniPC / DPM++ 2M / Euler A / Substep: `_flow_sample` hands its picture guess to `_LivePreview` (`_GUESS`); before, its own `mx.eval` wasn't watched, so nothing showed. test_moss_preview_own_samplers.py.
- 📄 A PDF or .txt dropped on Create's prompt box or Tools queues every prompt at once with Create's settings (`pdfPrompts(…, {queue:true})`); dropped on the list window or picked, it shows as a ticked list (`batchRows`, `batchToggle`, `batchAll`; unticked = "# " line). UI smoke batch-ticks.
- 📋 Prompt list: drop a .txt / PDF on the window (`onBatchDrop`). `pdf_prompts` reads titled prompts (numbered short title line + paragraph, headings and page numbers skipped, pages joined mid-paragraph), with `name`. pypdf added to requirements (bundled; the first-use download failed offline / on VPN). test_pdf_titled.py.
- A LoRA missing from the folders (renamed after it was picked) no longer reads "can't be used with Z-Image": `missing_lora_text` names the likely renamed file (all old words kept, else difflib). test_missing_lora.py.
- ⚡ ⚖ ✨ `SPEED_RECIPES` (app.js): per-model sampler / steps / size / guidance for the speed buttons. Z-Image Turbo from the user's tests (Euler Substep 9, UniPC 18, DPM++ 2M 25 at 832 × 1216); ERNIE Turbo (Baidu's sizes), Krea 2 Turbo, FLUX 3 Klein, Juggernaut XL, DreamShaper XL Turbo, Pony from their model cards. `qualityTier` compares as strings (sampler).
- Edit steps: the 12-step cap is gone (Chain number box, `flowEditSteps`, and the three `min(12, …)` in engine.py edits) — now up to 150.
- ⚡ Fast → Euler Substep on the fast engine's flow models (`setQualityTier`; first in `SAMPLER_PICKS` fast for ernie / flux / flux2 / zimage / qwen21); Balanced / Best go back to the model's own. 🔬 Compare and picture details show the sampler by name (`samplerName`). UI smoke fast-substep.

## 1.6.48
- 🔗 Chain's live preview: a job is Chain's only when a Chain step sends it (`from_chain`); one sent while the Chain tab is open (Create's queued jobs re-sent at start-up) is Create's, so its preview no longer shows in a waiting Chain step.
- 🎛 Image to image: a Sampler menu for the edit model (`form.edit_sampler`, `i2iSamplers`, sent by `h3EditArgs` with every edit). Chain's sampler menu now finds the edit model by id even before it's downloaded (`flowSamplers` uses the whole model list). UI smoke i2i-sampler.
- 🎛 Chain: a Sampler menu on Make, Redraw, Hi-res, Edit with words and Style steps (`flowSamplers`, `flowSamplerCache` from `list_samplers`; `n.sampler` in the request and the step's signature). `edit_words` on the fast engine passes Draw Things' flow samplers (`EDIT_FLOW_SAMPLERS`). UI smoke chain-sampler; test in test_library_search_words.py.
- 🖼 A live preview for every fast-engine model (Qwen-Image 2.1, Krea 2, FLUX 3, Ideogram 4, FIBO 2, and any added later through fast_models.json): `preview.to_grid` (latents of any layout → channels × grid), `preview.learn` (after each finished picture, the least-squares channel → colour mix, kept per model in `preview_colours.json`), `_pca_rgb` before that; Krea 2's own `denoised` guess when given (`call_in_loop(..., denoised=None)`), else the flow x0 guess. FIBO 2 too (its loop is in `fibo2_core._generate`, which calls `in_loop`; latents (1, 32, h/8, w/8)). Test: test_any_model_preview.py.
- 🖼 Live preview for Z-Image on the fast engine (`mlx_worker.PREVIEW_GENERIC`, `preview.zimage_latents`: its (16, 1, h, w) latents, FLUX.1's autoencoder colours, the finished-picture guess); the generic-class models were left out, so it said "the live preview shows here after the first steps…" to the end. Test: test_zimage_preview.py.
- 🔍 Library search: `library.search_terms` + SQLite function `words_match` (whole words in the prompt only, plurals, "phrases", prefix*; a number also matches the seed) instead of a substring of prompt or negative prompt. 🎛 Queue rows show the sampler, steps and CFG (`samplers.label`, `_public` sampler / cfg, `jobSampler`). Tests: test_library_search_words.py, UI smoke queue-sampler.
- 🔬 Compare with fast-engine (Z-Image, FLUX…), MOSS, H3 and Anima models: `Engine._keep_from` puts the saved pictures in `keep` (those paths returned records only, so the grid ended in "no images"). 📂 `model_hub.scan_model_dirs` gives a scan up to 10 min old at once and redoes it in the background (`STALE_OK_S`, `_scan_lock`); `estimate` runs in its own thread (`LIB_QUICK`): it took 3-6 s and held up the app's other messages. Test: test_compare_keep_scan.py.
- 🖼 Library at start-up: the unfiltered first page kept in localStorage (`LIB_CACHE_KEY`, `libToCache` without settings, `libFromCache` in mounted, not with Hide NSFW / SFW mode / Hide People; "as last time, updating…" while shown). `LIB_QUICK` (library reads in their own threads) and `SCAN_QUICK` (folder listing: list_models, list_loras… in one lane of its own) so the reader thread never waits on an external drive; `[slow] <cmd> took Ns` in the log for quick commands over 3 s; "Loading your pictures…" (`libLoading`, `libEverLoaded`). Test: test_library_lane.py.
- ⚡ Quicker start on Macs under 12 GB: the start-up model preload waits 20 s (was 1.5 s). 🖼 Chain's step pictures use the Library's 384-px thumbnails (`thumbs_for_paths`, `Library.ids_for_paths`, `flowPic`) instead of full-size files. Tests: test_chain_thumbs.py, UI smoke chain-thumbs.
- 🔬 VisionPsy2 picture readers (`vlm.SMALL`: qvac/VisionPsy2-850M, qvac/VisionPsy2-490M, BF16, revision main, not pinned yet): run by the Qwen reader's venv (mlx-vlm 0.7.4 reads qwen3_5 HF checkpoints, `sanitize`), `template_kw` enable_thinking False; `reader_set` visionpsy2 / visionpsy2_490. Tests: test_vlm_visionpsy2.py, UI smoke reader-visionpsy2.
- ✂ BiRefNet-V2 finders in `postprocess/cutout.py` (`V2`, `v2_file`): ZhengPeng7/BiRefNet-V2-{DIS5K, _lite-DIS5K, HRSOD, COD} official ONNX exports (`onnx/model.onnx`; `model_quantized.onnx` for the full-size ones under 16 GB), same pre/post-processing as v1 (logits → sigmoid). Weights MIT + DINOv3 License, downloaded on first use.
- 🎲 Chain × variations (`flow.vars` 1-20, `flow.varHow` next / random): the whole chain once per seed (seed, +1, +2… or random), crossed with a 📋 prompt list; tool steps with the same signature are re-used between variations; Create's seed is put back afterwards. UI smoke chain-variations.
- 🧬 RefMods for 🎬 Video: `h3_refmod.py` (written from Luisacaotica/ComfyUI-MiniMaxH3Mod, MIT: `H3RefMod.ref_block`, `_blur_latent`, `_ref_blocks`); image-kind RefMods' latents `(1, 24, 1, h, w)` join the Ref2VA reference rows after pictures and keyframes, no vision block (prompt names `<Subject N>`); strength = blur mix, copies = repeated references; `refmod_list` / `refmod_add` (files in `~/.protoartstudio/refmods`); `make_video` `refmods`; counted as a person for the adult-LoRA clip check; refused with ⚡ Fast draft. Tests: test_h3_refmod.py, UI smoke video-refmods.
- 📐 Fit-to-memory drawing for every fast-engine family (Z-Image, ERNIE, FLUX.1…), not only FLUX.2/FLUX 3: on Macs under 24 GB a picture over `memory.fits_px` is drawn at `memory.fit_size` and enlarged with Real-ESRGAN (`_h3_enlarge`); `estimate` returns `fit.how = "esrgan"`; settings record `drawn_at` and `enlarged_with`. 💽 `memory.disk_low` (< 8 GB free on the startup disk, Macs under 24 GB) → `disk_low` event and a note with a button to Settings → Models kept on this Mac. Tests: test_fit_disk.py.
- 💥 Z-Comics styles in `FILM_LOOKS` (group "💥 Z-Comics", ids `zc_*`): martin-rizzo/AmazingZImageWorkflow @ c1c271d `src/z-comics.txt` (Unlicense), the spicy-content switch left out, brand names replaced.
- 🌾 Steppe-H3-Video (`backend/vendor/steppe_h3`, ComfyUI-Steppe @ 42e290d, MIT): `h3_video_worker` stage `steppe` doubles `latents.npz` (24 × frames × h × w) on the GPU into `latents_big.npz`, which the `vae` stage decodes; `h3_video_engine.STEPPE` / `steppe_file`, `clip(enlarge="steppe")`; engine `enlarge_how`, refused for ➕ continue; Video form `vid.enlargeHow`. Test `test_h3_video_steppe`; UI smoke `video-steppe`. THIRD_PARTY_NOTICES: Steppe, Kromoss, SeedVR2 7B.
- 🎨 From Draw Things (`drawthings_import.py`, command `drawthings_scan`): reads Draw Things' Models folder (its sandbox, or one you pick), `custom.json` / `custom_lora.json` and its catalogue file names; each file → this app's download of the same model (`CATALOGUE`), "add your original file" (imported models, by Draw Things' `version` → `VERSION_FAMILY`), "Export from Draw Things" (LoRAs) or a helper. Window `dt` in Models (`dtScan`, `dtGet`). Test `test_drawthings_import`; UI smoke `models-drawthings`.
- 🧪 Kromoss (`kromoss_mlx`: `moss_file_hf` = lodestones/Kromoss `diffusion_models/kromoss_bf16_OPD-priming.safetensors`, downloaded by `engine._moss_hf_file`, converted once by `_moss_converted`, MOSS-Image SFT's reader / decoder); its 8-step DMD LoRA in `RECIPE_HF_LORAS`; Create's Full / Mix / Turbo (`kromossMode`, `kromossSet`). UI smoke `create-kromoss`.
- 🎓 Training: Krea 2 (`mlx_train.KINDS["krea2"]`, `_krea2_targets` (blocks.N.attn.wq/wk/wv/wo; full adds attn.gate and mlp), 32 GB+ (`KREA2_MIN_RAM`), not the mixed copy); `mlx_train.model_dir` trains on your own Klein file's 4-bit copy or a folder of yours. Test `test_train_krea2`.
- 🎯 CFG-Zero* for MOSS-Image (`flow_samplers.cfg_zero_star`, `ZERO_INIT_STEPS`; `moss_worker._flow_sample(cfg_zero=)`, Euler runs through the app's loop when it's on; `form.cfg_zero`, sent only with guidance > 1 and not on Turbo). Tests `test_cfg_zero_star`, UI smoke `create-cfg-zero`.
- 🌐 Languages (`i18n.js`, `window.ProtoI18n`): es, fr, de, pt, it, ja, zh, ko; "auto" follows `navigator.language`, kept in localStorage `protoart.lang`. A MutationObserver swaps known labels in text nodes and `placeholder` / `title` / `aria-label` (the words between leading symbols and trailing non-letters; " · " parts one by one; never inside inputs, textareas, prompts or `.no-translate`), and puts English back when switched. Menu in the settings row (`setLang`, `langAutoLabel`). UI smoke `lang-es`.
- 🗺 Image to image → Edit with words → Areas (`i2iAreas`, `i2iAreaAdd`, `i2iAreasRun`): a list of {selection, words}; each runs as a masked, crop-and-stitch `edit_words` job on the previous result. UI smoke `i2i-areas`.
- 🧩 Moodboards (`backend/moodboard.py`: grid / masonry / hero layouts with no overlaps, shapes, gap, rounded corners, title, a k-means colour strip with a farthest-point start; command `moodboard_make`, preview as data or into the Library). Library select bar → 🧩 Moodboard window (`moodboard.js`, `MoodboardMixin`); Chain step `moodboard` (In + `m2`…`m6`, `Logic.moodCount`, `flowSetMood`) and templates `moodlook`, `moodmake`. Tests `test_moodboard`; UI smokes `lib-moodboard`, `chain-moodboard`.
- 🔍 Video → Make a video bigger (`engine.video_upscale`, job `video_upscale`): frames out with OpenCV, 🌱 SeedVR2 frame by frame in the fast worker (`seedvr2_frames`: loaded once on 16 GB+ Macs, again per frame below, one seed for every frame) or Real-ESRGAN (`h3_video_engine.UPSCALER_RUN`), sound kept (`faceswap_video.extract_audio`), a Library video. SeedVR2 7B (`AbstractFramework/seedvr2-7b-8bit`, Apache-2.0; 32 GB+, also in Enhance as `seedvr2_7b`, `seedvr2_upscale(size=)`). Tests `test_video_upscale` (stand-in worker), the worker loop checked with a stand-in SeedVR2 under MLX; UI smoke `video-upscale`.
- 🎚 Mockup: Blend If · underlying layer (`mockup.blend_if`, `place.under` = [black, black split, white split, white]) and a 🎨 colour layer (`place.color`: a flat layer over the area, no design needed; wrap skipped); UI in the Mockup panel (`mock.under`, `mockUnder`, `mock.colourOn`) and Chain's Wrap step (`wrapColourOn`, `wrapColour`, `wrapShadows`; no design input while the colour is on), template `colourlayer`. Tests `test_mockup_blendif`, UI smokes `i2i-mockup-blendif`, `chain-recolour`.
- 🧩 Your own Qwen-Image 2.1 files (`qwen21_ckpt.py`, on `klein_ckpt.convert` now taking a reader / info / name map): one .safetensors (ComfyUI prefix, bf16 / fp16 / fp8 / int8 with row scales) or a split diffusers transformer (`MultiReader`), renamed (`modulation.N` → `modulation.layers.N`) and 4-bit quantised in the ready-made `mflux-community/qwen-image-2-1-mflux-q4` layout, its text encoder / VAE / tokenizer linked; NF4 and GGUF refused with a plain reason. Hooks as Klein's: `model_hub.inspect_local` / `scan_model_dirs` / `local_to_spec` (`qwen21_file`), `file_add.classify`, `engine._qwen21_prepare` in `_mlx_load`. Fixes: `model_hub._looks_mflux` — a repo named like a fast-engine model but not an mflux copy (chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized) is listed file by file instead of installed as one; `_family_from_keys` calls a file SD 1.5 only with SD's `input_blocks` (ComfyUI Klein / Qwen files share the `model.diffusion_model.` prefix); `model_local_add` keeps `klein` / `qwen21_own` (and `local_to_spec` works them out for older entries). Test `test_qwen21_ckpt` (conversion run with MLX on CPU).
- 🎛 Draw Things' sampler set. SD 1.5 / SDXL (`samplers.UNET_SAMPLERS`): Euler A / DPM++ 2M / DPM++ SDE / DDIM / UniPC / TCD Trailing (`timestep_spacing="trailing"`), Euler A / DPM++ 2M / DPM++ SDE / UniPC AYS and Euler A / DPM++ SDE Substep (`dt_schedules.py`: NVIDIA's published AYS timestep lists stretched in log-σ, Draw Things' 999, 899… nodes under 10 steps; fed through each scheduler's `_convert_to_karras`, or after Euler A's `set_timesteps`), PLMS label on PNDM. Flow models (`samplers.FLOW_DT`): `flow_samplers.FlowMultistep` (Euler A, DPM++ 2M, UniPC bh2 with corrector; matches diffusers' DPM-Solver++ / UniPC to 1e-4 in `test_flow_multistep`) and Substep; on the fast engine through mflux's scheduler hook (`mflux_samplers.py`, the model's own linear / flow-match schedule kept; FLUX.1, FLUX.2 Klein, Qwen-Image, Z-Image, ERNIE, FIBO), on MOSS-Image in its own loop (`moss_worker.MOSS_KINDS`). Picture records keep the sampler used. Tests `test_dt_samplers`, `test_flow_multistep` (mflux schedulers checked on z_image_turbo, flux2_klein_4b, dev, qwen_image configs with MLX on CPU).
- 📁 Chain → My looks (`flowLooks`, kept in localStorage `protoart.flowLooks`; `flowLookCatAdd/Rename/Remove`, `flowLookAdd/Remove/Use`): your own categories of named prompts; using one fills the selected step's prompt or adds an `edit` step cabled after the last one. UI smoke `chain-my-looks`.
- 🔬 Compare: your own values on every number axis (`cmpKeys`, `cmpNumeric`, `cmpEditStart`, `cmpEditDone`): double-click or right-click a key to change it, ＋ to add one; numeric lists stay sorted. The advanced keys now pass "x"/"y" to `cmpToggle` (they passed the axis name, so they never sorted). UI smoke `create-cmp-own-weight`.
- ☕ Donate links (Buy Me a Coffee and PayPal): How to → Community & support (also ▶ YouTube), Help → Buy Me a Coffee…, README, `.github/FUNDING.yml` (GitHub's Sponsor button).
- 🧪 Compare settings: the simple way first, "Test a LoRA" (`cmp.simple`, `cmpSimpleSet`): one LoRA's weights across, optionally a second LoRA's down (`y_lora`, passed to the backend's `compare`, whose down axis now changes that LoRA). The old Across / Down panel is under "More ways to compare". Fixed: `data()` had two `cmp` keys, so the Library's side-by-side compare (zoom, split…) replaced the grid's settings; it's `cmpv` now. UI smoke `create-lora-test`.
- 🧩 3D Mockup: your own 3D models (`backend/model3d_import.py`): GLB / glTF (node transforms, interleaved buffers), OBJ, STL (binary and text), PLY (binary and text) and 3MF read with numpy alone (no new package); joined, welded, thinned by vertex clustering to ≤ 60 000 triangles, glTF / OBJ / PLY taken as y-up and STL / 3MF as z-up (⤒ Stand it up switches), widest side to the front (⟳ Turn it: 90° steps), about a unit tall, wound outward, smooth normals, the garments' front / back print mapping, stored in the garments' format in `~/.protoartstudio/models3d/own_<id>.json` (`mockup3d_import` / `_models` / `_model_get` / `_model_redo` / `_model_remove`). A glTF's credit (author, licence) shows under the model. Tests `test_model3d_import.py`, UI smoke `tools-mockup3d-own`.
- 🧥 Tracksuit and Sneakers garments (CC BY 4.0, THIRD_PARTY_NOTICES): `import_garments.py` gains them (the sneakers turned a quarter from their widest side: `yaw="auto+90"`).
- ✂ Crop (`crop.js`, `CropMixin` / `CropLogic`, names prefixed `pcrop` beside the style-thumbnail `cropEd`): a window with a draggable, resizable box and fixed shapes; backend `crop_save` cuts the source file's own pixels (box clamped inside it, no resampling) and saves it through `edits.import_into_library` (suffix "cropped", `settings.crop`, linked to the original). From Image to image (the cropped picture is used there), Tools, a Library picture's details and right-click menu. Tests `test_crop.py`, UI smoke `crop-window`.
- 🏷 Library colour tags: an `images.color` column (migrated), `Library.set_color` / `library_color`, `query(color=…)` (a colour or "any"); swatches in the Library bar (filter), the right-click menu, the details and Select's bar, and a dot on each tile. Tests `test_library_color.py`, UI smoke `lib-colors`.
- 🔒 Create's width/height link is labelled "lock ratio" / "locked" (it already kept the shape).
- 🎛 MOSS-Image: DPM++ SDE (`flow_samplers.DpmppSde`, written from k-diffusion's `sample_dpmpp_sde` as ComfyUI runs it on flow models: λ = log((1-σ)/σ), midpoint r = ½, η = 1, fresh Gaussian noise instead of ComfyUI's Brownian tree), wired through `moss_worker._flow_sample` (now shared with er_sde, whose timesteps and noise are unchanged). Two model calls a step. Tests: it lands on the data and has the schedule's noise part way. "AYS" (Align Your Steps) schedules are published for SD 1.5 / SDXL / SVD only, not for flow models, so none was added for MOSS.
- Samplers: `list_samplers` takes the model's engine; the fast-engine ERNIE offers only flow Euler (the scheduler table is the standard engine's, so its other three were ignored).
- ■ Stop per tab: Chain's `flowStop` cancels only the chain's jobs (`jobIsChain`), running or waiting, not whatever runs now (it stopped a Create picture when the chain's step was waiting behind it). Create's and Image to image's ■ Stop / Stop all use `runningHere` / `stopHere` (that tab's `queueHere` jobs, waiting ones first; the engine's `cancel_all` only when nothing else is queued). UI smoke `stop-per-tab`.
- 🎬 Video: ■ Cancel (`vidJobs` / `vidCancel`: its `make_video` jobs). 📐 Queue rows show the size and shape (`jobSize`: "832×1216 · 2:3", the nearest common ratio within 3 %); the queue snapshot carries width/height for `make_video` and `edit_words` too. UI smoke `queue-size-video-cancel`.
- Create: while a Create picture is being made and no live preview has come yet, a frame the picture's shape (`createRunningHere`, `createRunAspect`) holds the preview's place with the step count, so the preview's spot doesn't come and go. UI smoke `create-preview-wait`.
- A LoRA trigger word you turn on by hand is taken off the random-mix list (`loraRand.words`), so 🎲 New random mix every time I press Generate no longer removes it. UI smoke `create-trigger-stays`.
- 🧩 Image to image: your own FLUX.2 Klein files (`m.klein`, not the ready-made two: `editModelsOwnKlein`) are ✨ Edit with words models, as in Chain: their own group in the model list, value `edit:<id>` (the plain entry stays 🔄 Change it), `editModelId()` returns them, `isKleinEdit` / `kleinSize` replace the two hard-coded Klein ids (Klein-only looks, 9B recipe LoRAs). UI smoke `i2i-own-klein`.
- 🩹 Spot healing brush: a 🩹 Heal tool (`HEAL_TOOL`, key H) in Image to image's selection toolbars and in a Chain 🖼 Picture step's 🖌 window (`selToolsHeal`, `healAllowed`). The stroke is painted on its own (the selection put aside and brought back), and on release it goes to 🩹 Remove's `heal` job (the method set there, `grow: 2`); the healed picture replaces the one being painted (`healSetPicture`: Image to image's picture, or the Chain window's, which becomes the Picture step's on Use / Keep), the selection carried over; ↶ Undo heal (`heal.undo`, up to 30, only for the picture on screen). Each heal is saved in the Library as healed, as Remove's are.
- ⊕ Expand / ⊖ Contract / ◌ Feather the selection by a number of picture pixels (`selMod`, `maskModify`) in every selection toolbar (Image to image's, Tools' painting bar, Chain's window). Expand and contract use the exact Euclidean distance transform (`MaskMod.edt`, Felzenszwalb & Huttenlocher), so the grow is round, not square; feather is a Gaussian blur of the selection (σ = half the pixels), its soft edge passed on as the mask's alpha. UI smoke `sel-modify-heal` (stubbed heal job).
- 🖌 Chain: select by hand. A 🖼 Picture step's **🖌 Select what to change…** and a 🎯 Select step's **🖌 Select on the picture…** open Image to image's selection tools (brush, erase, lasso, box, polygon, wand, object, text, words, faces, 👤 subject; ＋/－, Invert) in a window over that picture (the Select's: the picture coming into it, `flowInPath`). The selection is kept on the step (`n.paint` = {data, for, at}, the same pink-on-clear mask Image to image sends) and passed on as the step's `mask`: the next ✏️ Edit with words / 🔄 Redraw / 🎨 Style / 🌈 Gradient map changes only that part. A Select with a hand-made selection needs no words and runs no model; `flowSig` includes it, so changing it runs the steps after it again. The painting tools learned a third place (`maskTab()` "flow", `maskTarget()` the window's picture, `maskZoom()`), so Image to image's and Tools' paintings are kept apart and come back. UI smoke `chain-select-paint`.

## 1.6.47
- 🧥 3D Mockup: **All-over print** (`designs.all`: the picture tiled over the whole texture in garment units, before the wash, with tile size, turn and shift); **🧥 On a 3D garment** in the Library's picture view (`gm3OpenWith`; a 🔁 seamless pattern, `tf_pattern` or 🧱 Seamless, goes all over: `gm3IsPattern`); print Size up to 300%. The cap is mapped as a dome (`map: "dome"`: around by angle, up by elevation), so a print follows the crown, front and back meet at the sides, and nothing is smeared on the sides (the jagged top edge, the cut-off print and the streaky wash came from the flat front-on mapping). Garments' outsides found by light (`outward`: `ao_bake.c` with a one-sided mode, each piece turned to the side more light reaches, each triangle on its own where it's clear): the hoodie's pocket and cuffs had shown the inside colour. UI smoke `tools-mockup3d-allover`.
- 🧥 3D Mockup garments, seams fixed (from the first real use): a print no longer wraps round the side (the T-shirt's front and back now split at its own side seams: `import_garments.py` keeps which pattern piece each triangle came from, `panels`, simplifying each piece on its own with its edges kept, then welding them, which also closes the seams: 2,988 → 701 open edges, the rest the hem, cuffs and neck); no light dashes along the seams, neckline and hem (the tee's thin edge strips, the cloth's thickness, are left out); every garment's triangles face outwards (`outward`: one winding per piece, turned to face away from the garment's middle), so smooth shading doesn't cancel at seams; and the inside, seen through the hem, sleeves or neck, is plain fabric a little darker, not the print mirrored (`uInside`, `gl_FrontFacing`). UI smoke `tools-mockup3d-tee-close` (a dark tee, prints both sides, six angles incl. from below).
- 📷 Z-Photo styles (Create → 🎞 Film): the 18 styles of “Amazing Z-Photo” v4.0 (martin-rizzo/AmazingZImageWorkflow @c1c271df, Unlicense / public domain, made for Z-Image Turbo) as Film looks with a `wrap` (the prompt goes in for `{$@}`; its “spicy” placeholder taken out; brand names, film stocks and a phone maker, swapped for plain words; “Lomography” is 🌈 Toy Camera). **＋ Photo refiner** = the workflow's photo refiner on our Hi-res fix (1.5×, strength 0.25), which runs on the fast engine. Not taken: its own step schedule (Karras sigmas, a set first sigma), which needs changes inside mflux that can only be tried on the Mac. Fixed on the way: taking off a look whose wrap ends at the prompt emptied the prompt. UI smoke `create-zphoto`.
- 🌈 Gradient map in two stages (Tools): **1 · Main colour** (`post.gradmap`, `base_on`) and **2 · Colour areas** (`post.gradmap.areas`, up to 12): each area its own painting (`toolMasks["gmArea:<id>"]`), colour, Opacity, Blending, Lift, Contrast, Reverse, on/off. Blending modes Normal / Colour / Multiply / Screen / Overlay / Soft light (`gradient_map.BLENDS`, `blend_with`, W3C formulas, the same in `gmapRender`). The engine's `gradient_map` job takes `base_on` and `areas: [{mask, …}]`, applied in order on the result so far. Live preview rebuilt for layers (`gmapRender`: every layer on a ≤1600 px copy, each painting read and softened as `decode_mask`), shown in the Tools views and, new, **while painting** a selection (`gmPaintLive` under a faint paint, `gm-faint`), in Tools and in Image to image. Image to image's 🌈 Recolour has its own settings (`gmI2i`): before, it shared Tools' (a change in one changed the other). UI smoke `tools-gradmap-areas`, `i2i-recolor-live`, `mask-tabs-apart`; tests `test_blending_modes`.
- 🧅 Chain's Peel step, **All into layers** (new steps' default, `peelOut: "all"`): every part named (comma-separated) or the selection cabled in is peeled in turn from what's left, then one layered .psd and each layer in the Library (`engine.chain_peel_layers`, job `chain_peel_layers`, reusing `peel` and `peel_save`), as Image to image's Peel layers; Out: the filled-in background. Parts named in words are now found with **⚡ Quick** (`_peel_quick_find`: Florence-2 as 🔍 Words, seconds, 8 GB) instead of AlphaAnything on FLUX.2 Klein 9B (slow on 8 GB Macs), which stays as **✂️ Smart**. Test `test_peel_all_into_layers`, UI smoke `chain-peel-all`.
- Fixed: 🧥 3D Mockup clips showed in Create's "This session" strip (a quick command with no job: now told apart by the record's `3d_mockup` model).
- 🌈 Gradient map, live: in Tools every change to the colour, Lift, Contrast, Amount, Gradient map / Colour only and Reverse shows on the picture at once, like a Gradient Map layer, in the Original / Result / Split / Side by side views (● Live preview), inside the selection. The recolour depends only on each pixel's brightness, so `gmapTable` works out the 256 colours as `gradient_map.apply` does (contrast, Levels lift, the gradient, Colour only through sRGB → LAB as OpenCV's float conversion) and `gmapLiveDraw` uses them on a ≤1600 px copy with the selection read and softened as `detailer.decode_mask`; checked against the backend on a grey ramp: within 2/255. 🌈 Recolour still makes the full-size picture in the engine. 👁 Live preview (on by default) in the module. UI smoke `tools-gradmap-live`.
- Fixed (first runs on the Mac): 🧹 Photo repair stopped at the end with "Something went wrong: 'repair'" (the saved picture had no kind: now `repaired`); and every settings change failed (`set_settings`: "cannot access local variable 'settings'") because the 🎬 3D Mockup clip code named its picture details `settings` inside the same command handler (now `meta`). 🌙 Brighten + clean the noise now downloads the denoiser when it isn't there yet instead of failing offline. New tests: test_backend_names.py (no handler may make `settings` local; every postprocess action has a saved-file kind).
- Fixed (self-tests on the Mac): the 🧹 Photo repair networks ran their input on the GPU (MPS) while a network made on the CPU stayed there ("Input type (MPSFloatType) and weight type (torch.FloatTensor)"); `restore_net` now sends the picture to the device the network's weights are on (`_dev_of`). The SwinIR downloads are now pinned by SHA-256 (taken from the authors' v0.0 release files; all nine checked to load with a strict key match) and their sizes corrected (JPEG fix ~100 MB, denoise ~120 MB a level, not 50 MB).

- 🌈 Gradient map (new `postprocess/gradient_map.py`, job `gradient_map`, side lane): each pixel's brightness (after Lift, a Levels gamma, and Contrast) picks a colour along a gradient (12 presets, or one colour made dark → colour → light; Reverse), as it is or Colour only (LAB a/b on the picture's light), mixed by Amount, only inside the soft-edged selection (none: the whole picture). Tools module 🌈 Gradient map (its own painting, `toolPaintStart("gradmap")`, `toolGradmap`), Image to image → 🎨 Restyle → 🌈 Recolour (mode `recolor`, the painting tools on the picture), Chain Tool step `gradmap` (a Select's mask or a ▭ area) and template `recolour`. Shared settings `post.gradmap`, `gmapArgs`; `GRADMAP_PRESETS` mirrors the backend's. Tests: test_gradient_map.py, UI smoke `i2i-recolor`.
- SwinIR (Apache-2.0; `postprocess/swinir_arch.py`, `realesrgan.swinir_net` builds each model as the authors' test script does; models in `realesrgan.MODELS` from the authors' release v0.0, no published checksums, so loaded with `weights_only` and a strict key check; `fetch` checks a checksum only when there is one): 🧹 Photo repair → 🧱 Fix JPEG (color CAR, quality 10 / 20 / 30 / 40 by how bad the blocks are) and Denoise → Model: SwinIR (color DN, noise 15 / 25 / 50) next to NAFNet (`restore_net.swin_id`, `swin_load`, 192 px tiles); ✨ Enhance → ⏩ Instant upscalers SwinIR and SwinIR-L (real-world x4, BSRGAN-trained). Tests in test_restore_net.py.
- 🧹 Photo repair (new Tools module, action `repair`; new `backend/restore_net.py`): 🔇 Denoise (NAFNet-SIDD-width64, 464 MB once), 🫨 Fix blur (NAFNet-REDS-width64, 272 MB once; 384 px tiles, the authors' TLC in effect), 🌙 Brighten (Retinexformer LOL-v2-real, 7 MB once; worked on a copy of up to 1280 px, its brightening carried to the full picture as a smooth gain and colour shift), with Amount and “then remove the noise”. Our own inference copies of the MIT networks (checked equal to the originals), overlapping tiles with soft joins, freed after use on 8 GB Macs. Tests: test_restore_net.py.
- 🧴 Adjust retouching filters: Smooth skin (frequency separation: tones blurred at the pore size and smoothed again where there's no edge, the texture put back; Smoothing / Size / Texture), 🔆 Dodge and 🌑 Burn (brighter / darker in light where painted; nothing until painted). All three open the brush when switched on (`paintFirst`, `paintTip`), and work with the 🎯 masks.
- 🎯 Adjust masks: ☁ Sky (new `smart_mask.sky`: smooth areas split by the picture's edges that reach the top, bright or bluish and not mostly low in the frame, small holes filled, a soft edge; no model; command `adjust_mask`), 👤 Subject / 🏞 Background (✂ Cut out's mask; cached per picture, `maskBaseCache`), ▭ Linear and ◯ Radial gradients (drag on the picture, `adjGradMode` / `adjGradDown`, Softness for radial), ＋ Grow / － Shrink (`maskMorph`, a separable max / min) / ◌ Feather / ⇆ Invert, on the mask of the step picked under Control points. Masks made with these buttons are kept as steps (`p.smartMasks[target]`): kept settings on another picture, a preset (`adjCurrentSet` saves them, `adjApplyPreset` rebuilds them) and Library batch export (`bx`) find the sky / subject again on each picture (`adjMasksAgain`, `adjMaskBuild`); brushing by hand or ✕ Clear paint makes it an ordinary painted mask again (`adjMaskForget`). Tests: test_fast_fill_and_sky.py, UI smoke `tools-adjust-masks`.
- 🩹 Remove: 🚀 Fast fill (`method: "fast"`): MI-GAN (MIT, the authors' ONNX `andraniksargsyan/migan` @ 1538c13, ~30 MB once; `heal.migan_session`, `_run_migan` handles the bare generator and the pipeline export), in the same 512 px windows as LaMa.
- 📜 Torn paper (Image to image → 🧩 Combine → 📜 Torn paper; no AI): `mockup.torn` (blend `"torn"`): the second picture, lined up over the whole picture (Fill, then scale / nudge), shows through a hole torn along the painted area (the signed distance to the paint plus three scales of smooth noise, `_noise`), inside a strip of off-white paper fibre (`edge` 0–1, greyer fibres at the torn edge) with a soft shadow; `seed` tears it another way. The Mockup window's `mock.torn` mode (`mockKind`): Shows through the tear, Paper edge, Scale, 🎲 Tear it again, the painting tools as “Where it tears”. Tests in test_mockup.py.
- ❄ Cool glamour (`tf_fx_glamour`, 🎭 Transform a person): the same look drawn by the edit model, for photos to restyle.
- 🔥 Clothes on fire (`tf_fx_fire`, 🎭 Transform a person): a named piece of clothing (default their jacket) turned into flames with its shape kept, the face lit by it.
- 🖌 Remove what you paint (`tf_remove_painted`, 🛠 Edit, restore & technical; `paint: true` shows a “🖌 Paint over what to remove” button, `pickPaintArea`): the edit model removes what's named in the painted area; `edit_words` grows that recipe's paste-back area by 1/120 of the short side. Chain template `removething` (🎯 Select “the fence” → Edit with words).
- ❄ Adjust: Bloom has `blKind` (Round / Motion: `_streak`, a blur along `blAngle`), `blWarmth` (the light's colour) and `blSoft` (core vs halo); new Look “Cool glamour” (Motion bloom at 180°, cool, a light Glamour Glow, grain 15 % / size 25 % / softness 50 %).
- 🧥 3D Mockup (new, Tools → 🎛 All modules): a design printed on a 3D T-shirt, hoodie, pants, shorts, tote bag or cap you turn with the mouse, no AI. New `app/renderer/mockup3d.js` (`Mockup3D`: three.js r170 viewer, `Mockup3DMixin`: the window, state `gm3`): the garment's 4096 × 2048 picture (front half, back half) is its colour, a wash (vintage / acid) and each side's design drawn in garment units in its print area (`print_areas`, `half_units`), so prints keep their shape and follow every fold; fabrics are normal maps drawn in code (jersey, twill, fleece) with sheen; five lights (RoomEnvironment light plus a key spotlight, with a window, blinds or palm-leaf pattern cast through it); 🔄 Turn and 🌬 Wind (a vertex-shader ripple). 📸 Save picture (1:1, 4:5, 9:16, 16:9 at 1080 px, ×2 for Large) → `mockup3d_save` → Library; 🎬 Save a video (3–12 s at 24 fps, frames rendered with the draw loop stopped and sent one by one) → `mockup3d_clip` (`start` / `frame` / `end` / `cancel`; new `backend/mockup3d.py`, written as it arrives with `faceswap_video.open_writer`) → Library video. The garments are free CC BY 4.0 models made in cloth-simulation software by 3D clothing artists (Sketchfab: T-shirt by funlab117, hoodie by Virtual Pandora, sweatpants by andrei.ilie, shorts by kanesk06, tote bag by eeelabvisual, cap by jomalon; credited in THIRD_PARTY_NOTICES.md and under the garment buttons, `gm3.credit`), turned into the app's format by `packaging/garments/import_garments.py`: only the garment kept (the shorts' body dropped), the inner copy of a two-layer panel dropped, the pieces welded (a mesh simplified in pieces opens gaps), turned to face the camera and scaled to real size, simplified (fast-simplification, gentle, borders kept) to 5k–70k triangles, soft shadow baked into the folds (`ao_bake.c`: depth maps from 160 directions, no GPU, smoothed), new texture coordinates for the prints (front and back seen flat, a 2:1 picture, vertices split at the side seams where the cloth's middle is), stored as 16-bit positions and UVs, 8-bit normals (kept from before the split, so no line at the seams) and shadow: 0.1–1.2 MB each, about 5 MB for all six. They replace the first, home-made inflated outlines (`make_garments.py`, removed). The viewer reads the normals and the shadow (a vertex colour) and sizes the fabric's weave by each garment's real size. The camera frames each garment by its bounding box; the cap gets a ¾ view. `vendor/three.min.js`: three.js r170 (MIT) + RoomEnvironment, bundled with esbuild as `window.THREE`. Tests: test_mockup3d.py, UI smoke `tools-mockup3d`, `tools-mockup3d-hoodie`, `tools-mockup3d-all` and `tools-mockup3d-back` (every garment, front and back, with a print).
- 🧑 Head swap ran with an unrelated prompt left in Image to image's box (a library scene: it drew a library in the head's box). A look with its own LoRA (`r.files`) whose wording isn't in the prompt gets its wording back when picked (`pickEditRecipe`: `lost`) and again when Generate is pressed (with a status line). A ▭ box (`_is_box`) on a swap is pasted back with a wide soft edge inside the box (5 % of the picture) instead of 3 px, so no straight seam shows. `generate` (Create) works on Create's own prompt even when Image to image has the prompt box (a 🎲 new random prompt each time was written into whichever box was open).
- 🧑 Head swap / Character swap / Replace subject with a ▭ box or painting: `edit_words` crops to that person with little room (`crop_around(..., context=0.12, min_side=256, most=0.92)`), so a box around one of several people is edited on its own (the usual crop needed the area under 45 % of the picture, and a whole-picture edit could change a different head). The recipe card has a big “▭ Draw a box around the head to swap” button (Character swap / Replace subject: “…the person to change”) (`pickPersonBox`: the Box tool, the picture scrolled into view, what to do; turns green with ✓ Head picked, and ✕ clear the box).
- 🌀 Wrap onto shape is easier to find: Image to image → 🧩 Combine says “wrap a design onto a shape” and its button reads “🛹 Mockup & 🌀 Wrap”; Chain's 🌀 Wrap onto shape step is in Simple view's ＋ Add a step too.
- 🏠 Home: the Tools card shows the Tools patchbay (`assets/home/tools_patchbay.jpg`) and the Chain card a chain of Edit with words steps (`assets/home/chain.jpg`, replaced), both from screenshots of the app; the Library card a picture made in the app (`assets/home/library.jpg`, was a preset's picture).
- 🖼 Create: the Images slider goes to 25 and typed amounts to 100 (`generate` caps at 100; was 16 on the slider and 64 typed). Create shows only the latest 20 pictures (`SESSION_SHOWN`) and keeps 60 in memory (`SESSION_KEEP`); every picture is in the Library.
- ⚖️ MOSS-Image word weights: new `moss_weights.py`. `(words:number)` is parsed out of the prompt (`parse`; brackets without a number stay), the words' tokens in the chat-templated prompt are found with the tokenizer's offsets (`token_weights`), and the picture model's attention is patched (`install`: `dit.attention` / `dit._attention32`, and `MOSSImageTransformer.__call__` to set the masks for the prompt's call only, told from the negative's by its length): weight > 1 adds log(weight) to those keys' scores (a mask, only then), < 1 scales their values. Weights clamp to −1…3; editing with pictures is left unweighted. `moss_worker.generate` reads both prompts without weight syntax. Create shows a hint for MOSS-Image. The idea follows KJNodes' MOSS-Image Prompt Weight / ComfyUI-MOSS-PromptWeight; the code is our own.
- 🏠 Home: the "Your latest pictures" strip is gone (`homeRecent` and its styles removed); Home shows only the app's cards.
- 😀 Face swap stalled on "step 0 of 1" on an 8 GB Mac: RetinaFace ran on each picture at full size. New `detailer.detect_scaled` looks at a copy no bigger than `FIND_SIDE` (1600 px) and scales boxes and landmarks back; used by `faceswap.find_faces` and `FaceFinder.find`. The stall warning for a face swap suggests fewer people / likeness photos / Detail: Normal instead of Klein 4B.
- 😀 Face swap: each model in the Model list (Image to image and Chain) says what it's best at and its licence (`swapModels[].short`), e.g. “AlphaFace · 256 px — for faces turned or tilted (non-commercial)”.
- Image to image: the header's Model box shows `i2iOwnModel()` in modes with their own model (😀 Face swap: the swap model's name; 🛹 Mockup, 🩹 Remove, 💡 Relight) instead of the edit-model list (it showed Qwen-Image 2.1, which a face swap doesn't use). `memory.make_room`: face swap needs 3.0 GB free (was 1.5), and on Macs under 12 GB every job's need is ×1.5 (macOS's "available" counts pages it would compress or swap out), so a held fast-engine model is stopped first.
- 🖐 Fix hands: the redrawn crop's colours are matched with `color_match.match_around` (Reinhard stats measured outside the redrawn rectangle) instead of `keep_tones`, which blurred the old picture's local colours onto moved fingers (grey, dirty fingertips over a dark jacket). Hand shape is opt-in (`hand_shape` must be true; the Image to image and Chain checkboxes start off, marked experimental) and needs `hand_shape.confident` (mean score ≥ 0.5, at most 2 points < 0.3); `hand_shape.hand_size` sizes fingers from the palm, knuckle span and finger lengths (thin, rake-like fingers on hands seen from the back); Klein's picture 2 is `hand_shape.skin_guide` (the crop with the hand painted in its own skin colour, shaded by the depth, at 512 px) instead of the grey depth map, which turned fingers grey / bluish.
- ⏱ MOSS-Image Base: ★ Best (25 steps) / ⚡ Faster (16 steps) in Create under the prompt tools (`mossBaseSpeed`, `mossBaseSet`; sets the steps and ER-SDE), with Faster recommended below 16 GB and a note on Guidance 2.5 and the negative prompt.
- 🌀 Wrap onto shape (Photoshop's Displace): `mockup.compose` takes `wrap_x` / `wrap_y` (0–2; 100 % moves up to `WRAP_REACH` = 4 % of the long side) and `wrap_map` ("light": the product's own luminance; "depth": a depth map), and `area` (a painted print area, used as the outline instead of `product_mask`). `wrap_map` blurs the map a little (σ 0.4 % of the side); `wrap` remaps the placed design by (map − its mean over the print area) × the reach (`cv2.remap`). `mockup_preview` / `mockup_save` read `area` (a data URL, `detailer.decode_mask`) and `place.depth`; new heavy job `mockup_depth` (`Engine.mockup_depth`: Depth Anything V2, saved once per picture as `tmp/wrap_depth_<hash>.png`). Image to image → 🛹 Mockup: 🌀 Wrap Flat / Light & shade / Depth with ↔ Horizontal and ↕ Vertical (`mock.wrap`, `mockWrap`), and the painting tools on the picture for 🖌 Print area (`mockArea`; mockup is a paintable mode now). Chain: new step `wrap` (🌀 Wrap onto shape, a **design** port; `Logic.wrapMap`, `Logic.wrapPlace`; a 🎯 Select's mask or a ▭ box is the area; calls `mockup_depth` and `mockup_save`), and the template `wrapshirt`.
- 🖌 FLUX.1 Fill keeps what it drew: new `fill_fix.py`. `paste_area` pastes back the painted area plus what the model clearly changed (> 40 levels) within 6 % of the side around it and joined to it, so a new digit spilling past the paint is kept whole and the result matches the live preview (it composited the painted area only, so a "34" came back as "24"). `describe` reads instructions as the result Fill needs ("change the jersey number to "34"" → "the jersey number "34", clearly printed"; `fill_rewrite: false` turns it off; the status says how it was read; settings keep `prompt_asked`). `grow` (`fill_grow` px, 🖌 Grow the painted area in Edit with words when the model is Fill, `fillGrow`). A status tip for numbers and lettering.
- Fix: a MOSS-Image Base picture could still be drawn with Flow Euler: `loadSamplers` now resets to the model's own sampler (`defaults.sampler`, er_sde for Base) wherever it resets, not only when the model is picked in Create.
- Fix: MOSS-Image Base's downloaded part showed in the model list as “diffusion pytorch model-00001-of-00003 (your MOSS-Image file)”: `model_hub._scan_dirs` skips the Hugging Face cache inside the downloads folder (`models--…`) and split parts (`-00001-of-00003`). Test in test_moss_base_er_sde.py.
- 🧬 MOSS-Image Base (`moss_base_mlx`; OpenMOSS-Team/MOSS-Image-Base, Apache-2.0): for LoRAs trained on Base (Civitai's trainer). Its `transformer/` folder (~10 GB, `moss_base_repo`, downloaded with the model or at first use) is converted once into the app's format like a single-file checkpoint (`_moss_converted(name=…)`, `moss_ckpt.Reader` now reads a folder of .safetensors parts); MOSS-Image's reader and decoder come from the SFT copy. Defaults 25 steps, CFG 2.5, er_sde (Civitai's settings); the model's own sampler is picked with it (`onModelChange`). Not used for ✏️ MOSS edits. Its card says ~10 GB when MOSS-Image's reader and decoder are already on this Mac (23 GB otherwise).
- 🎛 er_sde sampler for MOSS-Image (`samplers.table_for("moss")`; new `flow_samplers.py`: ER-SDE up to stage 3 for flow models, ComfyUI's noise scaler; `moss_worker._er_sde_sample` stands in for moss-image-mlx's Euler `_sample` for that picture, same model calls / CFG / skipped layers, seeded noise). Turbo keeps its own schedule. tests/test_moss_base_er_sde.py.
- ⭐ Chain: a dropped or opened ComfyUI workflow is no longer saved to ⭐ My chains by itself (`flowImportComfy` called `flowSaveMine`); it and a dropped chain .json (`flowImportText` with `importName`) offer **⭐ Save as a preset…** beside the message instead (`flow.offer` "save", `offerName`, `offerSource`; `flowSaveMineAsk(name)`), cleared once saved. Test in test_comfy_klein_import.py.
- ⚡ Krea 2 edits: ★ Best quality / ⚡ Faster (`krea2_speed`; engine `k2fast`: 6 steps and a 640 px side on 8 GB Macs, 864 above, instead of 8 steps at 768 / 1024), in Image to image (`form.krea2_speed`, minutes by `krea2Minutes` from the first runs: 19½ min for one picture, 26 with two, on an 8 GB Mac) and Chain (`n.krea2Speed`); `DEFAULT_JOB_S` for Krea 2 edits; settings `edit.krea2_speed`. Test in test_qwen_expand_krea_route.py. (First runs on the Mac: the identity LoRA's 768/768 keys matched; the pictures read by Krea's own text_encoder.)
- 📚 Image to image: 📁 Choose a file… and 📚 From Library buttons under “Drop a picture here” (`personFromLibrary`), and 📚 From Library beside More pictures' + add (`editRefFromLibrary`).
- Fix: ✏️ Krea 2 editing stopped with “needs its edit LoRA” when it hadn't been downloaded with its button first: `runJob` now fetches the LoRA for the kind of edit before the edit (`krea2EditEnsure`), as Chain already did.
- 🖐 Fix hands follows a correct hand shape (HandRefiner's idea, MIT, without MeshGraphormer / MANO): new `hand_shape.py` — `HandPose` (RTMPose-m hand ONNX, tasmulaev/rtmpose-m-distill, Apache-2.0, on onnxruntime's CPU; `crop_for` / `_warp` / `decode` as rtmlib: a 1.25× square crop, ImageNet mean/std in RGB, SimCC argmax / 2), `usable` (most of the 21 points found, the hand not tiny, inside its box), `render` (a domed palm hull and five capsule fingers, widths in proportion to wrist → middle knuckle, as a depth map, plus a mask), `to_crop`. Engine: `_hand_pose`, `_hand_maps` (per box, in `detailer.box_crop`'s crop), `_zunion_file` (Z-Image Union ControlNet 2.1 lite, `ZTILE_CONFIG`'s layout; None if it can't be had); `face_redraw` with `target: "hands"` and `hand_shape` (default on): Z-Image → `control_generate` kind `zimage_depth` (the map at 0.75, from the crop, 30 % more redrawn than without; a hand with no skeleton goes through with the control at 0), Klein → the map as picture 2 with words to match it; settings `hand_fix.shaped`. Worker: `control_generate` kind `zimage_depth` (`ControlType.depth`, `control_image`). UI: ✋ Follow a correct hand shape (Image to image `hf.shape`, Chain `n.handShape`). tests/test_hand_shape.py.
- ▭ Create → Size: shape cards (`aspectCards`: 3:2, 1:1, 2:3 at the current size, from the model's own `sizePresets` when one is within 5 % of the shape and 20 % of the size, else rounded to 16; the shape drawn, the ratio and the size), and More (`sizeMore`, remembered) opens the shape grid, which is now folded by default; More shows the typed shape when it's none of the three. Smoke `create-shape-cards`.
- ✏️ Krea 2 editing (Image to image → Edit with words, Chain ✏️ Edit steps), the method of lbouaraba's ComfyUI-Krea2Edit (Apache-2.0) with conradlocke's edit LoRAs (`conradlocke/krea2-identity-edit`, V2 `krea2_identity_edit_v2_r64` / `krea2_general_edit_v2_r64`: personal / non-commercial use and the Krea 2 Community License; in `RECIPE_HF_LORAS`, family krea2, downloaded when asked, never shipped). New `krea2_edit.py`: `settings(kind, two)` (the V2 recommendations: Turbo, 8 steps, guidance 1, ref_boost 2 identity / 4 general, a second picture beside the drawing with boost 2.5 and the first aligned at 1), `fit_reference` (the LoRAs' "fit" geometry), `ref_positions` / `place` (centred RoPE positions on frame i+1; aligned or beside), `install()` (Krea2Transformer takes `edit_refs`: [text | pictures | drawing], a log-bias on the drawing's attention to each picture, only the drawing's tokens out; unchanged without them), `encode_refs` (clean VAE latents), `find_vision` / `load_vision` (Qwen3-VL's vision tower from Krea's own text_encoder download or Qwen3-VL-4B-Instruct), `encode_grounded` (the instruction read with the pictures at 768 px: vision features in the image pads, deepstack into the first layers, mRoPE, Krea's 12 tapped layers, template prefix cut), `cache_key`. Worker: `_krea2_edit_read` (reader + vision tower with the picture model out of memory, then it's loaded again; the same edit again reads nothing), `generate` sets `transformer.edit_refs` from `krea2_edit` (places, boosts) and clears them after. Engine: Krea 2 allowed in `edit_words` (`krea2_kind`, the LoRA as an app LoRA via `_krea2_edit_lora`, `_krea2_reader_dir`, 1 More picture, no 🙂 Keep faces pass). UI: Krea 2 in Image to image's model list (Edit with words only), 🧑 Keep the person / ✏️ Follow the words and ⬇ Get its edit LoRA in the edit panel (`krea2EditGet`), Chain's Edit step the same (`flowKrea*`; the chain's download question lists the LoRA). tests/test_krea2_edit.py (transformer tests need mlx/mflux), tests/test_qwen_expand_krea_route.py, smoke `i2i-krea-edit`, `chain-krea-edit`. Still to check on a Mac: the LoRA's keys against mflux's Krea 2 layer names, and Qwen3-VL-4B-Instruct's vision tower as a stand-in for Krea's own.
- 👗 Change outfit (`tf_outfit`): a choice slot `transfer`, 🧍 Keep the pose (default) / 👗 Stronger transfer (copy each piece exactly, the pose may move a little), as in the Qwen-Image 2.1 try-on workflows.
- 💡 Z-Image Turbo tips in Create (under the prompt tools when the model is Z-Image): `ZI_REAL_TAGS` (snapshot, skin, lens) as chips that add / take out one tag (`ziToggleTag`, `promptHasTag`), and 🧴 Real skin (`ziRealSkin`: the snapshot and skin tags together). Smoke `create-zimage-tips`.
- ↔ Expand with Qwen-Image 2.1 Edit: Expand's ✏️ Qwen-Image 2.1 button sends `outpaint.edit`; `outpaint_klein` gives the edit model the soft-bordered canvas (`detailer.outpaint_canvas`) with `QWEN_OUTPAINT_PROMPT`, then lines it up and pastes the original back as for Klein (settings engine `qwen21_edit`). Without `edit` a Qwen-Image 2.1 Expand is the ⚡ redraw as before. tests/test_qwen_expand_krea_route.py, smoke `i2i-expand-qwen`.
- ✏️ More pictures: Qwen-Image 2.1 edits take 5 More pictures on 16 GB+ Macs (3 below), FLUX 3 the 9 its list offered (`edit_words` cut every model but MiniMax-H3 to 3), Krea 2 one (`editRefMax`, Chain's ＋ picture).
- Fix: Create's size buttons 768×1344 / 1344×768 (Z-Image) were cut off in their narrow cells: long labels wrap at the × (`.shape-grid .chip.long`).
- UI smoke: `UI_EL=<selector>` also saves that part of the screen on its own.
- Fix: Chain's ▭ marked area changed the whole picture in Edit with words / Redraw / Style transfer. `Logic.boxMask` drew white on opaque black and the engine reads an RGBA mask's alpha ("opaque = change it"), so the mask was everywhere. The box mask is now white on see-through, and `detailer.decode_mask` reads an RGBA mask that's opaque all over by its light instead (old chains and any other canvas mask made that way). tests/test_box_mask.py.
- Fix: the texture-fix / UltraFlux VAE on a model whose VAE is quantized too (mflux-community/z-image-turbo-mflux-q4) failed at decode, after every step, with "[quantized_matmul] The weight matrix should be uint32 but received bfloat16": `qwen21_vae_fix.unquantize` turns the VAE's QuantizedLinear layers back into nn.Linear (de-quantized, in the scales' precision) before `apply_to` loads the full-precision weights. tests/test_vae_fix_quantized.py.
- 💎 Chain's Detail Extractor shows its picture beside its sliders, live: with ⚙ settings open the step widens to 640 px (`sideBySide` in `nodeW`, so cables follow), the picture coming in (`flowInPath`) is drawn by Adjust's own engine on a canvas on the left (`flowExtractCanvas`, 720 px preview) and redrawn once a frame as a slider moves (`flowExtractDraw`, `flowSetOptLive`); press and hold it for the picture without the filter. The step's run uses the same settings (`flowExtractSet`). Engines of closed previews are freed. Smoke `chain-extract-live`.
- ⬚ Chain: pick several steps and move them together, as in ComfyUI. ⌘/Ctrl + drag on the empty canvas draws a box (`flowUi.selBox`) and picks every step it touches (`flowUi.picked`; ⇧ + drag adds); ⇧/⌘-click a title adds or takes out one; dragging any picked step moves the group (`flowDragNode`, it stops as one at the top/left edge); ⌘A picks all, Delete removes the picked steps, Esc unpicks; a ⬚ Select toggle makes a plain drag draw the box (trackpads). A plain background drag still pans. Smoke `chain-pick-many` (box, group drag, ⇧-click).
- 🧑 Head swap on Qwen-Image 2.1: the `head_swap` recipe has a `qwen21` file (BFS `bfs_head_v1.1_qwen_2.1`, MIT; Alternative: `bfs_head_v1.1_alternative_qwen_2.1`), picked when the edit model is Qwen-Image 2.1, in Image to image (`editRecipeFile`) and Chain (`flowRecipeFile`; picking the recipe no longer switches a Qwen step to Klein, and its check accepts Qwen). Both files added to `RECIPE_HF_LORAS` (family qwen21). tests/test_head_swap_qwen.py.
- ✋ Touch up step: an optional **original** input (`Logic.ports`); a picture cabled there opens beside the result instead of the chain's first photo (`flowOriginalOf`: the cabled step's picture, else `Logic.chainStart`), on the run, on ↗ Open again and with the step's ✋ button afterwards; cabling it opens it even with "Open my original photo too" off. The card names what will open (`flowFaceFromLabel`). tests/test_face_back.py.
- ✋ Touch up in PhotoCraft without a step: the button on every step with a picture (was "✏️ Edit in PhotoCraft with the original", now a real button) and the right-click item open the picture and the original together and the save becomes that step's picture (`flowEditOut`); Tools ▾ → ✋ Touch up does that for the last picture (`flowTouchUpLast`), and only adds a ✋ step when nothing is made yet; ＋ ✋ Touch up in Next / ＋ Then… only on steps not run yet. 🙂 Original face back lost its "then touch it up" tick (an option on its own; `thenHand` kept for old chains).
- ↕ Chain steps resize every way: edges right, left (grows to the left), bottom, and the two bottom corners (`flowResizeNode(ev, n, dir)`, `flowResetSize` on double-click); `n.h` is a minimum height (nothing cut off), a taller step gives its words box and pictures the room (`.flow-node.tall`, `--fn-h`), and the steps under it move down (ResizeObserver). Smoke `chain-resize-drag` drags the bottom and left edges.
- ✋ Touch up in PhotoCraft from 🧰 Tools ▾ (a "By hand" group at the top) and first in right-click ＋ Then…: `flowAddTouchUp` puts it after the selected step or the chain's last picture (`flowLastPicStep`) with the original attached (`handOriginal`, `Logic.chainStart`), and says so; the bar's ＋ goes through it too. Its own ▶ runs it (the steps before re-used). tests/test_face_back.py.
- 🙂/✋ simpler for new users: Original face back needs no cable (its Face port is now an optional "original"; the run takes `Logic.chainStart` when nothing is cabled, and ＋ Original face back no longer adds a cable), its card is one sentence, the Original face slider and a tick box **✋ Then let me touch it up in PhotoCraft** (`thenHand`: after the face goes back, `flowHandWait` on the result in the same step); Face from and "Use an AI face swap instead" moved under More. 🖌 Finish by hand is now **✋ Touch up in PhotoCraft**: three numbered lines, a real tick box (it looked like a button), and while it waits a highlighted "✋ Your turn" with ↗ Open again / ⏭ Skip (`handWaiting`). tests/test_face_back.py.
- ⏳ Chain's queue as rows: each queued chain (`flow.pending`) on its own line with its models (`flowQueueModels`, from `flowStepModel`: a step's model by its short name, Face swap's swapper or Photo blend, the picture editor for Finish by hand), ▸ its steps in run order (`flowQueueSteps`: title, model, words, LoRAs, the picture's file name; `flowUi.qOpen`), ↑ ↓ (`flowQueueMove`) and ✕ Cancel. The ⏳ Running line shows the running step's model. tests/test_chain_queue.py, smoke `flow-queue`.
- 🖌 Finish by hand (Chain step `hand`): `flowHandWait` opens the picture coming in, and the chain's starting picture (`Logic.chainStart`, `handOriginal`), in the picture editor (`editWithOriginal` / `editIn`) and waits; `flowAdoptEdits` carries on with the record saved there whose `edited_from` is that picture (a save of the original doesn't count); `flowHandDone` (↗ Open again, ⏭ Carry on as it is) and `flowStop` end the wait. ＋ 🖌 Finish by hand in PhotoCraft in Next and ＋ Then… (`flowHandItem`) after a step whose picture started from a 🖼 Picture. Re-used like any step while nothing before it changes. tests/test_face_back.py.
- 🙂 Original face back (Chain): `flowFaceBackItem` offers ＋ 🙂 Original face back in a step's Next buttons and right-click ＋ Then… when its picture started from a 🖼 Picture (`flowStartPic`, following In cables back); `flowAddNext` makes a Face swap step with `faceback`, Photo blend and Face cabled from that Picture. Its run sends `faceswap` with `swapper: "blend"`, `by_place`, `amount` (`facebackAmount`, 20–100 %), no CodeFormer, no consent prompt (the picture's own faces). Backend: `faceswap.same_place` (each face gets the photo's face whose box centre was nearest, in 0..1 of each picture, within a quarter of the picture; others left as they are), `identity_of` keeps every face of the photo for Photo blend, `swap(by_place, amount)`, `swap_face(amount)` → `face_blend.blend_face(amount)`; engine `faceswap` passes them and says so when no face was in the same place. Its own card in the step (Faces from, How much, Use an AI face swap instead). tests/test_face_back.py, smoke `chain-faceback`.
- ↔ Chain steps can be widened: a `.fn-resize` strip on a step's right edge (below its title bar; `flowResizeNode`, double-click resets) sets `n.w` (240–900 px, `nodeW`, saved with the chain and its exports); cables, the canvas size, new-step placement and wire drawing use the step's own width (`NODE_W` → `nodeW(n)`). `flowSetNodeW` moves the steps to its right with the edge. Steps no longer cover each other: `flowUnstack` after a template or a ComfyUI workflow is placed (measured heights, not 330 px rows), and a `ResizeObserver` (`flowKeepApart`) moves the steps under a step that grew taller or wider. Pictures in a step scale with its width (`--fn-w`); Peel's layer/rest choice is two halves; Stack's sliders grow. UI smoke: scenario `chain-wide` (every step type and tool at 420/600/900 px; `UI_NODE_SHOTS=1` saves each one), checks for anything sticking out of a Chain step, words drawn over each other inside one, and steps on top of each other; `UI_ONLY` picks screens.
- ⏱ Time left on a model's first run: `DEFAULT_JOB_S` has Qwen-Image 2.1 edits (Turbo 900 s, full 2400 s) and `DEFAULT_SPS_PER_MP` / `DEFAULT_LOAD_S` have `qwen21` and `krea2` (from the speed log; a family with no default falls back to 12 s/MP and 60 s instead of NaN). The running line says when it's a guess, and “getting ready” shows the time so far.
- ⚡ Qwen-Image 2.1 on 8 GB Macs with the model on an external drive: reading the prompt stopped with “GPU Timeout Error” (its ~4 GB text reader was read from the drive inside one GPU step). `mlx_worker._read_in_first` reads the reader's weights into memory on the CPU first, for making and for editing.
- 💽 Copies of models on an external drive kept on an 8 GB Mac's own drive (`_internal_copy`) now leave at least 15 GB free (it was 3 GB: Krea 2's 9.3 GB copy left a Mac with 2 GB, and macOS needs room to swap memory while big models run), and a copy older than its original (Krea 2 remade with the detail fix) isn't used: the original is read instead.
- ⚡ After a GPU error the fast engine closes itself (it's started fresh for the next job): macOS ignores a process's GPU work after a timeout (“SubmissionsIgnored”), so the jobs after one crashed with “The fast engine stopped unexpectedly”.

## 1.6.46

- 🧅🧩 Layers in Chain: step types `peel` (🧅 Peel layer: `describe`, or a 🎯 Select coming in; Out `peelOut` "layer" / "rest"; `peelFill`) and `stack` (🧩 Stack layers: In = the bottom, ports `l1`…`l6` by `layerCount`, `layerOpts` per layer: opacity, dx, dy, scale; `psd`). Engine `chain_peel` (engine.peel, both parts saved in the Library as `layer` records; the layer keeps the picture's colours under its see-through parts) and `chain_stack` (each layer cut by its own alpha, or, made solid on the way, by the outline of the 🧅 Peel it came from (`Logic.peelOf`); moved / sized / faded; saved as `stack`, plus a layered .psd). Two Peel steps with the same input and words peel once (`_flowPeels`). In Simple view's ＋ Add a step; templates 📚 → 🧅 Layers (`peellayers`, `peelmove`). tests/test_chain_layers.py, smoke "chain-layers".
- 🔔 Models → Downloads available for your models: `modelExtras` (installed models' missing 🧽/🔬 decoders, one row per download, and 🩹 Krea 2's detail fix for an older copy), `getExtra` (job `vae_fix_get`, switches the decoder on; or the remake), `refreshExtras` (↻ Check again). A 🔔 on the More menu for ones not seen yet (`extrasSeen`, localStorage), a note at start-up. Smoke "models-extras".
- 📦 The decoders are asked about at the model's Download: list_models' `vae_fix` (engine `vae_fix_info`: kind, size, licence, setting, whether it's here), app `vaeFixAsk` before the model's download and job `vae_fix_get` (engine `download_vae_fix`) after it; yes to UltraFlux switches it on, no to the texture-fix switches it off. The download itself is shared with the first-picture path (`_vae_fix_folder`).
- 🖌 FLUX.1 Fill [dev] (`flux_fill_mlx`, gated, FLUX.1 [dev] Non-Commercial): `flux_fill_copy.py` makes a shrunk copy once from BFL's originals on the CPU (`Flux1Fill(quantize=…)` + `save_model`; 3-bit under 14 GB, 4-bit under 30 GB, 8-bit above; `copy_dir` beside the downloads folder); engine `flux_fill_dir`, `_flux_fill_prepare` (download_model), `_mlx_load` reads the copy with variant `fill` (no texture/UltraFlux VAE: Fill reads the picture through its own encoder); `_flux_fill_edit` (crop and stitch for small painted areas, Expand via `detailer.outpaint_canvas`, the original's pixels kept outside the mask, guidance 30, 20 steps), routed from `edit_words` (edit_model), `outpaint_klein` (Expand → 🖌 FLUX.1 Fill) and `generate` (Inpaint with it picked). Worker: `Flux1Fill`, `fill_image` / `fill_mask` → `image_path` / `masked_image_path`. list_models marks it `inpaint` (out of Create's lists) and `flux_fill`. UI: Image to image's model list, Expand's 🖌 button, a Download confirmation. tests/test_flux_fill.py.
- 🩹 Krea 2 small copy: detail fix (format 2; format 1 copies still load). `krea2_mixed.lowrank_split` keeps a rank-64 (2-bit layers) / rank-32 (3-bit) part of each weight in bf16 and rounds only the rest (randomized SVD `_svd_r`, 2 alternating passes of round-then-SVD, as SVDQuant / LoRaQ, weights only); `split_lowrank` rounds each layer right after its split (never all residuals in memory); saved in `lowrank/`, put back by `attach_detail_fix` after the LoRAs (`LowRankAdd`: base(x) + x·bᵀ·aᵀ); `apply_plan` skips layers already rounded. ~340 MB, ~2% more work per step. 📦 Models → 🩹 Remake with the detail fix (`model_download` with `remake`, list_models `krea2_detail_fix`). `krea2_mixed.py measure <originals>` reports the error on Krea's real layers. Synthetic weight-like layers: 47-58% less error than plain rounding. tests/test_krea2_detail_fix.py (MLX ones skipped without MLX).
- 🔬 UltraFlux decoder option for Z-Image and FLUX.1 (Owen777/UltraFlux-v1 `vae/`, Apache-2.0, 335 MB; setting `ultraflux_vae`, off by default; Create's 🔬 switch): `qwen21_vae_fix.ULTRAFLUX` (its own vae/ folder read as it is, `files_of`), applied with `ZImageWeightDefinition` / `FluxWeightDefinition`. All 244 weights land in place (checked against a diffusers `AutoencoderKL` of the FLUX.1 design, the same 335 MB).
- 🧽 Texture-fix VAE for Krea 2 too (madebyollin/texture-fix-vae-for-qwen-image-1-and-krea-2, Apache-2.0, 254 MB; both Krea 2 copies): `qwen21_vae_fix.FIXES` per family, `apply_to(family="krea2")` reads it with `Krea2WeightDefinition` into Krea 2's `QwenVAE`. Checked against diffusers' `AutoencoderKLQwenImage`: max difference 1.7e-6. The 🧽 switch shows for Krea 2 too.
- 🧽 Texture-fix VAE for Qwen-Image 2.1 (madebyollin/texture-fix-vae-for-qwen-image-2.1; Qwen research licence, non-commercial like the model; each Mac downloads it): `qwen21_vae_fix.py` reads its diffusers folder with mflux's own VAE weight list (`Qwen21WeightDefinition` for txt2img, `QwenImage21WeightDefinition` for editing) and puts it in place of the model's VAE, kept at the stock VAE's precision. Checked against diffusers' `AutoencoderKLQwenImage21` on the CPU: max difference 4e-6 for both VAEs. engine `_texture_vae_root` (1.35 GB, downloaded once; offline before it's here → the model's own VAE), the worker's `load(vae_fix=…)` (part of its key; kept across the prompt-reading reloads, `self.key[:5]`), setting `texture_vae` (on by default; Create's 🧽 switch under a Qwen-Image 2.1 model). tests/test_qwen21_vae_fix.py.
- 💎 Chain Tool step `extract` (Detail Extractor): Adjust's Detail Extractor filter alone (`extractOn` with `deAmount`, `deContrast`, `deSaturation`, `deRadius` in ⚙ settings), run by the new `flowAdjustSet` (also used by `flowAdjust`); on the bar (`QUICK`, `SIMPLE_QUICK`) and in Tools ▾ → Sharper & bigger.
- 🎚 WebGL 2 on 8-12 GB Macs: main.js no longer calls `app.disableHardwareAcceleration()` there (that removed WebGL, and Adjust, the Chain's Adjust steps, the puppet warp and the 3-D view failed with “This Mac's graphics don't support WebGL 2”). It appends `disable-gpu-compositing` and `disable-gpu-rasterization` instead (the window still draws on the processor), plus `enable-unsafe-swiftshader` so WebGL can fall back to the processor; the window loads only the app's own pages. window.log records `webgl2` with the compositing status.
- ✏️ MOSS-Image's edit LoRA (chinoll/Moss-Image-Edit) loads: `moss_lora` reads PEFT/kohya keys saved without `.weight` (`<module>.lora_A` / `.lora_B`); it stopped edits with “adapter_model.safetensors isn't a LoRA this app can read for MOSS-Image”. Test in test_lora_types.py.
- 🧰 Chain: ＋ 🧰 Tools ▾ menu (`TOOL_GROUPS`, `FLOW_TOOL_GROUPS`, `flowToolInfo`, `flowUi.toolsMenu`, `.flow-tools-menu`) in place of ＋ Other tool; the Tool step's list grouped by the same groups; QUICK + Adjust, Simple view's bar + Add detail and Adjust. UI smoke: `chain-tools-menu` (every tool is in the menu).
- 🔍 Chain ⇆ Before / after zooms: `flowCmpWheel` (around the pointer, 1–16×), `flowCmpDrag` pans when zoomed (the divider by its handle), `flowCmpPan` keeps the picture covering the frame, `flowCmpZoom` / `flowCmpFit` (−, %, ＋, double-click); both pictures share one transform and the divider clips the before picture in the frame. UI smoke: `chain-compare-zoom`.
- ✂️ Right-click in a text box, or on selected text, always reaches main.js's Cut / Copy / Paste menu: a capture-phase `contextmenu` listener stops the event before an element's own menu handler can preventDefault (Chain steps, queue rows…).
- 🎚 Chain Tool steps for the Tools tab's adjusters: `adjust` (an Adjust Look or saved preset, worked out in the page by `ProtoAdjust.AdjustEngine` and saved with `adjSaveVersion`: `flowAdjust`, `flowAdjustChoices`), `colorize` (postprocess colorize), `detail_lora` (`detailArgs` → generate), `harmonize`, `fx` (engrave / glass; the painted ones refused with a message) and `paper` (papercut). `flowToolBase` gives each Tools' settings; ⚙ settings for all but the paper cut-out. UI smoke: `chain-adjust-tools`.
- 🗺 Regional prompts by parts for Z-Image, Qwen-Image 2.1 and Krea 2 (both copies) too: `engine.REGIONS_BY_PARTS` (FLUX.1, ERNIE, Klein + `FAST_I2I_FAMILIES`) / app.js `REGIONS_BY_PARTS`, used by `generate` → `regions_by_parts`, `regionsByParts()` and the args filter.
- ✏️ Qwen-Image 2.1 Turbo editing on 8-16 GB Macs too (Image to image → Edit with words, Chain's Edit steps): with `low_ram`, `mlx_worker._qwen21_edit_without_reader` builds `QwenImage21Edit` as `QwenImage21Initializer.init` does but with `QwenImage21NoTextEncoderWeightDefinition` and no reader, its `_encode_prompt` pointed at `q21e_cache`; before an edit, `_qwen21_edit_read` loads the Qwen3-VL-8B reader alone and reads the prompt with the reference pictures, prepared exactly as `generate_image` prepares them (`_q21e_pictures`: oriented, RGBA, resized for output_resolution 1024), kept by the words and the pictures' bytes (`_q21e_key`). `edit_min_ram_gb` taken off Qwen-Image 2.1 (the mechanism stays for other models). Test: `test_qwen21_split.py`.
- 🪶 Create's memory check before drawing on the fast engine uses `low_memory_min_ram_gb` when a model has one: Qwen-Image 2.1 on an 8 GB Mac stopped with “needs about 24 GB of memory”.
- 🪶 Krea 2 Turbo · mixed 2/4-bit for 8 GB Macs (experimental, `krea2_turbo_mlx_mixed`, `krea2_mixed: True`): `krea2_mixed.py` makes a copy once from krea/Krea-2-Turbo (pinned 98e0fe11, `turbo.safetensors` + VAE + text encoder + tokenizer, ~36 GB, gated) downloaded by `Engine._krea2_mixed_prepare` into the chosen folder (`krea2_mixed_dir` setting / command; `krea2_mixed.dirs`). The model is loaded unshrunk and lazily as `Krea2Initializer` does, then `nn.quantize` with per-layer bits (`bits_for`: blocks 0-1 and 26-27 4-bit, other blocks' attention wq/wk 3-bit and wv/wo/gate + feed-forward 2-bit, text fusion / time / text layers 4-bit, `first` and `last.linear` kept; group 64): ~4.75 GB; Qwen3-VL-4B text reader 8-bit (~4.3 GB). Written ~1 GB at a time (`save_parts` empties the module as it goes) with `protoart_quant.json` (each layer's bits); `load_picture_parts` / `load_reader` rebuild and fill it. `mlx_worker._krea2_mixed_build` (no reader; LoRAs as live adapters) and `_krea2_read_prompt` with the copy's reader, through the existing Krea 2 split. 📦 Models: the Download asks for the folder and explains (`krea2MixedAsk`), 📁 Its folder…, no 🗑 Delete (its folder is removed from Finder). Tests: `test_krea2_mixed.py` (the plan, the folder, a made-and-read-back copy identical when MLX is here — checked with mlx[cpu] 0.32.2 and mflux 0.24.0 — and the worker's steps).
- 🪶 Krea 2's small copy is worked out on the CPU (`mx.set_default_device(mx.cpu)` in `krea2_mixed.convert`): on an 8 GB Mac with the originals on an external drive, a GPU step waiting on the disk hit macOS's GPU time limit (“[METAL] … GPU Timeout Error”) on the first layer.
- 🪶 Krea 2's small copy loads from an exFAT drive: `krea2_mixed.read_parts` reads the files the copy lists in `protoart_quant.json` (else only its numbered files), never macOS's `._0.safetensors` companions, which made loading stop with “Invalid json header length”.
- 🪶 Krea 2's small copy: `krea2_mixed._fill` checks every weight is there by name and loads without the shape check, because mflux's loader leaves the picture decoder's attention norms as (384,) where a fresh `QwenVAE` has (384, 1, 1) (“Expected shape (384, 1, 1) but received shape (384,)”).
- 🪶 …and leaves the rotary tables (`inv_freq`, worked out, not learned) out of that check: the copy's text reader stores one the fresh reader doesn't list.
- 🪶 Qwen-Image 2.1 / 2.1 Turbo on 8-16 GB Macs (`low_memory_min_ram_gb: 8`, labels without "24 GB+"): with `low_ram` (under 20 GB) and not editing, `mlx_worker._qwen21_without_reader` builds the model as `Qwen21Initializer.init` does but with `Qwen21NoTextEncoderWeightDefinition` (transformer + VAE, ~4.8 GB of the 4-bit download) and no text encoder; a new prompt (and a negative one with guidance) is read by `_qwen21_read_prompt` (the Qwen3-VL-8B reader alone, ~5 GB at 4-bit, `Qwen21PromptEncoder`, evaluated, then freed) into `q21_cache`, shared as the model's `prompt_cache` across reloads. Same weights, same pictures. Editing (`QwenImage21Edit`, which reads the pictures with the reader) stays 24 GB+: `edit_min_ram_gb` in the catalogue and `list_models`, a clear message in `_mlx_load`, `editRamBlocked` in Image to image and 🌀 Hidden picture. Test: `test_qwen21_split.py` (mflux stood in for). APP_VERSION 1.6.46.
- 💿 Install window (DMG): no white border when the window is made bigger. Finder pins the background picture to the top left, so `dmg_background.py` now draws a 1800×1200 picture (3600×2400 @2x) with the layout in the window's 660×460 and the same dark panel and amber stripe past it.
- 💿 Install window: the Applications shortcut's icon is never blank. Finder sometimes doesn't draw it in a disk image window, so `make_dmg.sh` turns macOS's own Applications folder icon into a PNG (`sips`, from CoreTypes.bundle) and `dmg_background.py` draws it exactly under the shortcut; when Finder does draw its icon, it covers this one. Without the icon file, the window is drawn as before.

## 1.6.45

- ✕ Video → Your clips: ✕ Clear clips and a ✕ on each clip (`vidClearAll`, `vidHide`, `vidShowAll`, `vidShown`): `vid.hideUpTo` (a Library id) and `vid.hidden`, kept with the Video settings, so cleared clips stay off the screen after a restart while new ones show; nothing is deleted (`vidStopAll` pauses a playing clip first). UI smoke: `video-clips-clear`.
- ↔ ⭐ My chains in your order: the cards are draggable (`flowMineDragStart` / `DragOver` / `Drop` / `DragEnd`, `flowUi.mineDrag` / `mineOver`, `.drop-before` / `.drop-after` bars); `flowMineMove` reorders and `flowMineKeepOrder` saves the names (`protoart.mineOrder`); `flowMineSorted` applies it when the list loads (chains not in it, newest first, come first); a rename keeps its place. `flowMineLoad` copes with an empty answer. UI smoke: `chain-mine-order`.
- 📜 Licence badges: `licences.py` (`classify` / `for_spec`: ok / terms / nc / unknown with a one-line note) from each model's `license`; `list_models` rows carry `use`; the catalogue entries without one get theirs (SD 1.5 CreativeML OpenRAIL-M, SDXL Open RAIL++-M, ERNIE-Image Apache-2.0). 📦 Models cards: `.use-chip` (`use-ok`, `use-terms`, `use-nc`, `use-unknown`). Tests: `test_verify` (badges, every catalogue model has one).
- ✔ Download check: `verify.py` compares each file of a model's Hugging Face cache with the fingerprint its blob is named by (sha256 for LFS files, git blob sha1 for small ones), remembered in `verified.json` (size + mtime) so it isn't read twice. `download_model` checks after downloading (`check` in its result); jobs `model_check` (`Engine.check_model`, ✔ Check files) and `model_redownload` (`redownload_model`: `verify.mark_damaged` renames only fingerprint-named blobs inside the cache to `.damaged`, `download_model(again=True)`, then `drop_damaged` once the new files pass). 📦 Models: ✔ Check files / ⟲ Download again · N damaged (`modelCheck`, `checkModel`, `redownloadModel`). Civitai downloads were already checked against their published SHA256. UI smoke: `models-licence-check`.
- 🔗 Stack saved chains: ⭐ My chains honours ＋ Keep the steps already on the canvas (`flowOpenMine` → `flowMineAdd(c, join)` when `flow.tplAdd`), and with 🔗 Start it from the last picture (`tplJoin`) the added chain's first 🖼 Picture (the one cabled to a step's main In) is replaced by a cable from the canvas chain's last picture, as templates already did. Right-click a saved chain: 🔗 Add after my chain.
- 🎚 LoRA strength sliders −10…10 (Create, edit LoRAs, Chain, Video and its number box, Tools → Detail; were −4…4 and −2…3); the video engine's clamp too (`engine` ±10).
- ▾ Queue fold on Create / Image to image: `queueFold` (kept as protoart.queueFold), `queueShown` (only the running job when folded), `queueFoldToggle`, “N folded” in the head.
- Fixed: 🕺 Pose transfer (and any MiniMax-H3 picture with the LCM sampler) came out as coloured noise: the vendored `dit.py` LCM step took the clean guess as `patches - sigma * velocity`; the model's velocity points toward the picture (the Euler step adds `(sigma - next) * v`), so it is `patches + sigma * velocity`. Kohya-style MiniMax-H3 LoRA names (`lora_unet_blocks_0_attn_qkv_proj`, as the Pose Transfer LoRA is written) were copied with their underscores and never matched the model's `blocks.0.attn.qkv_proj`, so the LoRA was silently unused: `video_loras.KOHYA_BLOCK` maps them; the cached copies are made again (`-h3names2-`).

## 1.6.44

- 🎨 Chain step colours: `.flow-node.tinted .fn-head` is a lit gradient of the colour (was a 22 % tint), a 2 px outline with a glow, white title text (dark on yellow / orange: `fc-<colour>` class). UI smoke: `flow-colours`.
- ⚡ Chain Edit / Style steps: `n.speed` (fast / '' / best) and `n.steps` (1–12) → `flowEditSteps(n, m)` (`steps` from the model's `defaults.steps` × 0.75 / × 1.5, or the number; MiniMax-H3: `h3_speed` when `h3SpeedEdit()`), in the job and the step's signature; `.fn-speed` row with a number box (`flowEditStepsShown`). UI smoke: `flow-edit-speed`.
- ⏱ Time left for long first steps: an Edit with words job is timed per edit model (`perfModelOf`: the backend's queue entry carries `edit_model`; `perf.jobs["edit_words:<model>"]`, `perf.pace` keyed the same), MiniMax-H3 edits start from 30 min (`DEFAULT_JOB_S["edit_words:h3_image"]`) instead of Klein's few minutes; past the estimate on its first step with no learned pace, `jobEtas` marks it `unknown`: TIME LEFT shows --:-- and the queue's “all done in” is hidden (it sat at 00:01 / ~1 s for many minutes). MiniMax-H3's first-step line says how long its steps take on smaller Macs.
- ↔ Chain templates: `TPL_CATS` gains `expand` (Expand canvas); templates `expand` (moved from Fix), `expandtall`, `expandall`, `expandtwice`, `expandup`. Step right-click menu: `flowCtxThen(n)` (＋ Then…: expand, edit, redraw, upscale, face fix, face swap, cut out → `flowAddNext`). `.flow-tpl-close` is a full-width grid row (it covered the last category card). 🗑 Edit presets from a Chain Edit step: `flowUi.editDel` / `editDelAsk`, `flowEditPresetDelete` (two clicks). Image to image's two-picture boxes: `p1` / `p2` for `pose_transfer`, `character_swap`, `face_repair`, `head_swap`, `copy_pose`, `replace_subject`, `mid_transform`, `depth_ref`; `pairTitle(n)` titles the empty box; `pairFromLibrary(n)` (📚 on each box, `openLibPicker`). UI smoke: `i2i-pose-pair`, `flow-ctx-then`, `flow-tpl-expand`, `flow-preset-del`.
- ↔ `comfy_chain`: `ImagePadForOutpaint` (and other outpaint pad nodes) → an `expand` step with `pads` {left, top, right, bottom}; the sampler filling in the padded picture (VAEEncode / VAEEncodeForInpaint of it) joins that step and gives it its prompt. IP-Adapter nodes on the model path (`model_of(ref, ipa)`) → the step's `ref` / `ref_scale` (SD 1.5 / SDXL Make, Redraw, Hi-res); an inpaint ControlNet is skipped instead of becoming a depth guide. Chain: `Logic.exactPads`, the Expand step uses a workflow's exact padding (shown under it; Sides / By switch back). Tests: `test_comfy_outpaint`.
- 🕺 Pose transfer's LoRA moved: the original Hugging Face repo was removed by its author, so `pose_transfer` and `RECIPE_HF_LORAS` now use Z4z3's re-upload (`Z4z3/Minimax-H3-Image-Pose-Transfer-Lora`, same file name), credited to both. `net.hf_auth_problem` now says a repo is gone, renamed or private for `RepositoryNotFoundError` / "Repository Not Found" (Hugging Face answers 401 for those when a token is saved, which was shown as "turned the download down"), and recipe LoRA downloads use it.
- ✍️ FIBO-vlm (Detailed caption, 🔁 Remix) needs 16 GB+: `fiboVlmTooBig()` greys the buttons with the reason, and `Engine.fibo_caption` refuses it under 16 GB (it peaks at ~8.5 GB alone; on 8 GB the Mac swapped to a crawl). Tests: `test_fibo_vlm_ram`.
- FLUX Redux downloads mflux's pinned commit and file list (`_redux_files`), so the engine finds it offline.
- 🧲 FLUX.1 Redux: `form.redux` {images (≤4), strength}; engine `_redux_args` (FLUX.1 only, no start picture; pictures prepared to PNG, strengths 0.05–2) → `_mlx_load(variant="redux")` → worker builds mflux `Flux1Redux` (after `_redux_files`: `black-forest-labs/FLUX.1-Redux-dev` image_encoder + image_embedder, gated, a clear message on 401/403) and passes `redux_image_paths` / `redux_image_strengths`; settings record `redux`. Create card (FLUX.1 family), Chain Make steps on FLUX.1 use their reference as Redux (`flowRefStep`, `Logic.need`). Tests: `test_redux`.
- ✏️ Qwen-Image 2.1 Turbo as an Edit with words model (`mlx_edit_class` QwenImage21Edit, `editModelQwen`, Chain `EDIT_IDS`, LoRA family `qwen21`); 🌀 Hidden picture's `files.qwen21` (Civitai 2432921 v3381026, QRQwen21, 152 MB, 1.0) with `prompt_qwen`, picked by “Draw with”; Chain template `illusionclip` (illusion → 🎬 3D camera move). The LoRA's H3 Ref2V version isn't wired: it edits a source video, which the H3 video engine doesn't take yet.
- ▭ Face / area box on Chain Picture steps: `n.box` {x0,y0,x1,y1} (0–1), overlay `flowBoxOpen/Down/Move/Up/Save`; carried on through steps that keep the framing (`out.box`, not Make / Expand); Edit / Redraw / Style get `Logic.boxMask(box)` (a soft-edged PNG data URL) when no Select mask comes in; Face swap gets `which: "box:x0,y0,x1,y1"` → `faceswap.faces_in_box` (faces whose centre is inside, else the one overlapping most). Tests: `test_face_box`.
- 🔗 Chain controls: `flowRunStep(n)` (`flowRun({resume, until})`: only the step and `Logic.upstream`, stops after it); `flowGroupOff` / `n.off` (a connected workflow, `Logic.group`, skipped by Run and by problems); `flowStopAll` (stop + empty the queue), the queue folds (`flowUi.queueFold`) and has ✕ Clear the queue; 🎲 seed on the bar (`form.seed`, random, ♻ `flowLastSeed`).
- 📚 Templates: `bymodel` category with `TPL_MODELS` / `Logic.tplModels` / `flowTplModelHave`; new `poseoutfit`, `swapanything`, `illusion` (stencil pass, then `tf_illusion` marked `chain: true`), `restyle`; joining a template to the canvas's last picture (`flow.tplJoin`). New 🦴 Pose map tool (`postprocess` action `pose`, OpenPose via `control_map`). Edit recipe `swap_anything` (painted area, no LoRA); `character_swap` wording fuller.
- ⭐ My chains: `chain_rename` / `chain_duplicate` (`my_chains.rename/duplicate`), right-click menu (open, add to the canvas with new ids, rename, duplicate, save as a file, remove). Library pictures dragged / sent into Chain offer their embedded chain (`flowOfferChainOf`). Tests: `test_my_chains_rename`.
- 📥 `comfy_chain`: `flatten()` opens subgraphs (nested, bypassed ones stay bypassed); MiniMax-H3 image conditioning (`images.image_N` → refs), Qwen Image Edit Plus (`image1..3` → refs, edit), `InpaintModelConditioning` → edit with `area`, SAM 3 / GroundingDINO / CLIPSeg words → a Select step, OpenPose / DWPose → the pose tool, `LoadImageWithFilename` and loaders with their own image box, rgthree Power LoRA Loader, StringReplace / RegexReplace / if-else switches in prompts, prompt boxes of group nodes, split-step samplers (DisableNoise) kept as one step, identical steps merged; `video_of()` → H3 video workflows open in 🎬 Video (`flowImportVideo`), others get a clear message. `settings_import` flattens subgraphs too; Create's 📥 settings opens a workflow without plain settings in Chain. Tests: `test_comfy_workflows2`.
- Readability: `.slot-line select` keeps room for its arrow; Models tables wrap long names / paths; `.shape-grid .chip.fav.on` uses the lit ink; light-mode colours for Chain's status lines, queue, messages and seed. UI smoke: `flow-facebox`, `flow-bymodel`, `flow-queue-light`, `flow-mine-ctx` (the harness resets the box, menus and theme).
- 🩹 Face repair from photos: Edit recipe `face_repair` (no LoRA; Image 1 the damaged photo, Image 2… clear photos of the person; `set.keep_faces` false); Chain template `facerepair` (3 Picture steps → Edit with the recipe, 2 extra pictures, face close-ups → Face swap HyperSwap with Face = photo 1, same face 2 = photo 2 → Restore faces → Enhance); `flowFaceRepairFrom(path)` from Tools → Restore faces (🩹 Repair with photos of them…); `flowTemplate` writes the extra-photos line for recipe steps with 2+ pictures. Tests: `test_face_repair`.
- 🔄 Edit recipe `character_swap` (MiniMax-H3, `h3: true`, euler; akhaliq/MiniMax-H3-Image-Character-Swap `lora/h3_character_swap_v1.5.safetensors`, 155 MB, the adapter only, in `RECIPE_HF_LORAS`); `lora_hf_job` saves a file from a repo folder under its own name; `_h3_edit_loras` reads H3 LoRAs named another way through `video_loras.ready` (renamed copy in cache/loras-h3); the swap safeguard and the recipe name in the picture's settings for it (and `pose_transfer`). Chain: `flowRecipeFile` takes `files.h3`, `flowPickRecipe` picks MiniMax-H3-Image for an H3 recipe, the step sends `pose_first` / `recipe_sampler`, `flowProblem` asks for MiniMax-H3; template `charswap`. Tests: `test_character_swap`.
- ✏️ Edit with its original: `originalOf(r)` (settings.init_image or edited_from), `editWithOriginal(r, original)` opens the original then the picture with `editIn` (working copies; the saved picture is imported as before). Picture details: ✏️ Edit with its original. Chain: ✏️ Edit in PhotoCraft with the original (under a step's picture and in its right-click menu, with the chain's start picture via `FlowLogic.chainStart`) and ✏️ Edit in PhotoCraft; `flowEditOut` / `flowAdoptEdits` (from `adoptEdits`): the saved edit becomes the step's picture (`n.override`, now for any step, handed on by ▶ Run; ↻ or ↺ use the made one clears it). Test in `test_edit_presets`.
- 💾 Edit presets (`edit_presets.py`, `<data>/edit_presets.json`; `edit_presets_list` / `_save` / `_delete`; keys edit_model, recipe, prompt, loras, keep_faces, match_colors, face_refs, h3_*): Image to image's Edit with words card (`editPresetApply` / `editPresetSave` / `editPresetDelete`, incl. words optional) and a Chain Edit step's 💾 Edit preset… / 💾 save as preset (`flowEditPresetApply` / `flowEditPresetSave`). 🎚 Edit with words' own LoRAs in Image to image (`form.edit_loras`, `editLoraFamily` / `editLoraOptions` / `editLoraArgs`: a recipe's LoRA first, yours of the edit model's type after). UI smoke `i2i-edit-presets`; tests `test_edit_presets`.

## 1.6.43

- Build: `make_dmg.sh` makes the disk image straight from the staged folder (`hdiutil create -srcfolder … -format UDRW`) and mounts it only to lay out the window; the 1.6.43 build stopped half-way when the mounted image went away during the minutes-long `ditto` (every file after that: “Permission denied” / “No such file”). The old way (sparse image + ditto, now `-nobrowse`) is the fallback, and says plainly when the image was ejected.
- 📌 Depth map library panel (`.flow-depthlib`: Chain ⋯ menu, a Picture step's 📌 Saved depth map…): ＋ Import (`flowDepthImport`, several files → `depth_save` each, name from the file), ✕ → Delete? (`flowUi.depthDel`), 📂 Show in Finder (`depth_saved_list` returns `folder`). 🎚 Adjust (`flowDepthEdit` / `flowDepthDraw`: a canvas at ≤ 768 px with a LUT for Far cut-off / Near white / Depth contrast (gamma) / Invert and a CSS blur for Smooth; `flowDepthEditSave` → `depth_save` with `data` (`depth_library.save(data=)`), then the editor starts again from the saved map; a Picture step takes its path, a depth Tool step `n.override`, which `flowRun` hands on instead of running the step). Tools → Depth map's result: 🎚 Adjust & save to the depth map library. Face swap's Keep their expression: a tick box (0.8 when ticked) with the slider under it. UI smoke `flow-depthlib`, `flow-depthedit` (the harness resets `flow.running` / `pending` between scenarios). Tests in `test_depth_library`.
- Fixed: 🔁 Face swap with 😊 Keep the expression stopped with “The truth value of an array with more than one element is ambiguous” (`self._try(…restore_expression…) or bgr` asked numpy whether a picture was true); the result is now used when it isn't None.
- 🔁 Face swap downloads (`faceswap._fetch`): the swapper (GhostFace v1–v3 ~0.5–0.9 GB, AlphaFace, HyperSwap…), ArcFace, GhostFace's converter and the extras (XSeg, the face parser, LivePortrait) report “Downloading … N of M MB” and the progress bar through `net.hf_progress` (GhostFace v3 only said “Downloading…” for minutes and looked stopped). An extra not on the Mac while the app was offline is raised (`_offline_miss`) so the job retries online, instead of “occlusion skipped”. Test in `test_rate_limit`.
- ＋ Chain queue: `flow.pending` (not saved), `flowQueueAdd` (a snapshot of the canvas: steps without `rec` / `status`, links, `next`, a label from the first words), `flowQueueRemove`, `flowQueueNext(force)` (called from `flowRun`'s finally: the next snapshot onto the canvas and run; held after ■ Stop, a step that didn't finish or an error, until ▶ Run next). ＋ Add to queue beside ■ Stop; `.flow-queue` strip with ✕ per item. UI smoke `flow-queue`; test in `test_new_user_simplify`.
- Hugging Face “429 Too Many Requests” (it limits how many files one address fetches in a short time; seen with GhostFace v3 and LivePortrait): `RATE_LIMITED` / `rate_limit_message` in `download_problem`, and Face swap's model download error, say to wait a few minutes or save a free Hugging Face token (Settings → Models), not “check the internet connection”. Tests: `test_rate_limit`.
- 🎚 Slider ranges widened: `illusionStrength` 0.3–2.5 (was 0.8–1.6; labels barely there / well hidden / balanced / bold / very bold), shape Threshold 1–254, Video LoRA −4…4, Tools Detail LoRA −2…3, IP-Adapter 0–2, ControlNet (Create, Image to image, Enhance, Chain guide) 0–2.5, Chain reference 0–2, denoise-type strengths (Hi-res, Face detailer, Detail, Tiled, Enhance, Inpaint, Chain Redraw / Face detail / Enhance) down to 0.05 and up to 0.85–1. Defaults unchanged.
- 📌 `depth_library.py` (`depth_saved_list` / `depth_save` / `depth_saved_delete`): depth maps saved by name in <data>/depthmaps as `<name>_depth.png` (greyscale, long side ≤ 768, numbered when the name is taken; `isMapFor` takes them as maps); Chain: 📌 Save this depth map under a depth step's result (`flowDepthSave`), 📌 Saved depth map… on a Picture step (`flowDepthPickOpen` / `flowDepthUse` / `flowDepthDelete`). 🌀 Hidden picture: the How visible slider between “more hidden · looks like a normal scene” and “shape stands out · can look painted on” (`.slider-ends`), Subtle 1.0 / ★ Balanced 1.25 / Bold 1.45 chips (replace reset) and a best-results tip; Fill a shape's Threshold between “only the darkest parts” and “lighter parts too”. Templates `replacesubject` and `copypose` (Faces & people: two pictures → Edit with the recipe's Klein LoRA, no face close-ups → Enhance). A command's own ValueError is logged as one line, not a traceback (the shape threshold's “No shape found” filled the log). Tests: `test_depth_library`.
- ⏳ `jobEtas`: a running job past its estimate with steps left (`progress.steps`) is re-estimated at its own pace so far (elapsed ÷ (steps done + 1) × steps left − ½), with `slow` {step, steps, quiet (since the last progress, `timing.lastAt`), stalled (> 5 min)}; `etaText` says which step and, when stalled, that memory may be short and what to try. Chain: a ⏳ Running line (`.flow-next.running`: the step, `etaText(runningJob)`, ■ Stop) replaces 👉 Next while a chain runs (it said ✓ Ready during a run). ✨ `flowEnhance(n)` (enhance_prompt with the step's model / family, `edit` for Edit with words; another take when pressed on its own answer; `promptUndo`; `enhancing` / `_enhTo` not saved) under Make / Redraw / Hi-res / Edit / Style / Face detail words. Template `depthref` (pic → depth → Make with guide depth 0.8 + reference 0.6 ← pic, SD; → faces → enhance); 📚 🔍 `flowTplShown()` / `flowUi.tplQ` across every kind. Steps placed `NODE_W + 110` apart (extra In labels covered the step on the left); `.fn-head > span:not(.fn-tools)` one line (the 🎨 dot made the old `:first-child` rule miss the title). Tests in `test_new_user_simplify`.
- 👉 Chain: `flowTodo()` (the first ⚠ in run order via `FlowLogic.order`, its step number, how many more) and `flowFixKind` / `flowFix` (pick a picture, Models tab, focus the step's words, or go to the step) replace the ⚠ / ⓘ bar with one `.flow-next` line (✓ Ready when nothing stops the run; ▾ all lists each issue with its own button); a template's description `.flow-msg.clamp` on one line (click for all); the template list and the bars `flex-shrink: 0`; plainer words (♻ Skip steps that haven't changed, 🦴 follow a pose / shape, 🖼 copy a picture's look, keep the steps already on the canvas); ▶ Run chain's tooltip points at 👉 Next. ⛔ Image to image: `i2iModeWhy(mode)` (edit / camera / combine / try-on / mix / head swap need an edit model installed; Change it a model that can start from a picture; Inpaint an SD model or an inpainting model; Expand with the model an SD model): such modes get `.cant` (greyed, zigzag lines from two 25% gradients) and a ⛔ line under the modes; still clickable. ⚡ / ⚖ / ✨ speed switch (`qualityValues`, `qualityTier`, `setQualityTier`; `.speed-row`) in Create and Image to image, from `m.defaults` (steps; Create also size, aspect kept, ×0.6 / ×1 / ×1.3 on 16 GB+). UI smoke: `i2i-cant`, `create-speed`. Tests: `test_new_user_simplify`.
- 🎨 VAE in Image to image (`.i2i-vae`, SD 1.5 / SDXL, not Klein; `rememberVae` shared) and per Chain step (`n.vae`, `flowVaes(n)`, Make / Redraw / Hi-res / Face detail under ▾ more options, in the step's signature and `flowAdv`; `extras()` sends the step's VAE, else `vaeFor(m)`, only for SD non-MLX); `vaeFor(m)`: a model's remembered VAE if it fits its family; the three style helpers that use another model send `vae: this.vaeFor(m)` (they sent ""). ⚡ FLUX.2 Klein img2img: `_generate_mlx` no longer refuses a FLUX.2 `init_image` (mflux 0.24 `image_path` / `image_strength`); `FAST_I2I` and Chain `REDRAW_FAST` gain flux2 (Face detail's fast kinds don't); a ComfyUI Klein redraw / hires opens as 🔄 Redraw again. ⏱ Klein 9B with under 12 GB: Edit with words' extra pictures and face close-ups at 512² (`ref_area`), and a ⏱ hint by the model. Tests: `test_vae_everywhere`.
- ✏️ MOSS-Image edits (`moss_edit.py`, in the MOSS worker): FLUX.2's VAE encoder in MLX (diffusers layout; MOSS's own vae/ when it has `encoder.*` weights, else `OpenMOSS-Team/MOSS-Image-SFT` vae/, Apache-2.0), references at long edge 512 packed / normalised as the inverse of moss-image-mlx's unpacking; their keys and values per block computed once at timestep 0 (references see only each other, RoPE r = i + 1, t = 0) and joined to every block's attention (the "Moss-Image-Edit" layout, from ComfyUI's model for the shapes); `MOSSImageTransformer.__call__` patched only while `REFS` is set. `moss_engine.EDIT_LORA` (chinoll/Moss-Image-Edit, PEFT rank 64; no licence stated) attached first; 30 steps, CFG 4, empty negative, no Steppe. `engine._moss_edit` (Edit with words on a `moss` spec; picture + up to 3 extras; MOSS LoRAs only); UI: Image to image's model list, `editModelMoss`, Chain `EDIT_IDS`, template `mossedit` (edit + ⬆ Upscale 4×). ComfyUI import: a PiD / Pixel Diffusion decoder becomes ⬆ Upscale 4× (`scale`). Untested on a Mac. Tests: `test_moss_edit`.
- 🕺 Edit recipe `pose_transfer` (MiniMax-H3, `h3: true`): LoRA `supermansundies/Minimax-H3-Image-Pose-Transfer-Lora` / `minimax-h3-image_pose-transfer_v2.safetensors` in `RECIPE_HF_LORAS` (family h3; no licence stated on its page: MiniMax H3 Community License), its trained prompt with `<Picture n>`, `pose_first` (engine swaps pictures 1 and 2 so the pose is first, both at the work size) and `recipe_sampler` lcm; H3 edits now take the MiniMax-H3 LoRAs in `loras` (`_h3_edit_loras`, others skipped). Picking it switches Edit with words to `h3_image` (back when left).
- Threshold sliders: Image to image's shape (`shapeLiveDraw`: the threshold / solid fill / light parts drawn on a canvas at ≤640 px as the slider moves; the backend `make_shape` on release). Chain: ⚙ settings for ✂ Cut out (threshold, grow), ✏️ Edge map (low / high) and the new ⬛ `shape` tool (`make_shape`: threshold, solid, light); range sliders in tool steps update live (`flowSetOptLive`) and save on release. Tests: `test_pose_transfer_thresholds`.
- 🐶 5 remade previews bundled with their new subjects (Modern Pin-Up Illustration, Architecture Photo, Ancient Cave Painting, Antique Silver Coin, Marble Statue; 109 in `STYLE_THUMBS`); Architecture Photo's subject puts the corgi closer to the camera (it still came out small). Dramatic Dark Lighting has no bundled preview yet.
- 🧩 Face swap model `blend` (Photo blend, no AI; `face_blend.py`): the source face lined up by a 5-landmark similarity (its mirror image when that fits better), a landmark oval contracted 6 %, Lab mean / spread colour match inside it, `cv2.seamlessClone` (NORMAL_CLONE, padded so faces at the edge work), a feathered edge. `FaceSwapper` loads no ONNX for it (`needs()` empty); `identity_of` returns the photo and its landmarks; Keep what's in front still applies (XSeg); likeness / expression don't. Tests: `test_face_blend`. Chain: a 🔁 Face swap step's own Model (`n.swapModel`, "" = Image to image's; in its signature), template 🧩 `faceblend`; a 🧰 Tool step's list has Faces → 🔁 Face swap / 🧩 Photo blend (`flowToolPick` turns the step into a Face swap step, cables kept). Dramatic Dark Lighting is a retired style (no card), so its preview subject is gone.
- 🐶 The 6 weak bundled previews (Antique Silver Coin, Marble Statue, Ancient Cave Painting, Modern Pin-Up Illustration, Architecture Photo, Dramatic Dark Lighting) are out of `assets/styles` and `STYLE_THUMBS` (104 left), so they count as missing and 🐶 Make previews draws them with their new subjects.
- ⏱ TIME LEFT after a job's first step: the steps left at the learned pace of that job kind and model (`perf.pace`, kept at the end of a job with 2+ timed steps), else the typical job time shared out per step, instead of elapsed × steps (the loading time made it jump). Test: `test_picked_info`.
- 🐶 Style previews: ↻ on a card remakes that style's corgi (`makeStylePreviews(false, S)`, no question asked; it wins over the bundled one); 🐶 Make previews leaves out styles with a bundled picture (it matches the "missing" count, so the button and its list agree); `STYLE_PREVIEW_SUBJECTS` gives the coin, marble statue, cave painting, both pin-ups, architecture and dramatic dark lighting a subject that fits the style. Ancient Cave Painting: the `<!--` / `-->` around the subject are gone (the subject was inside a comment mark).
- 🧊 Depth in 3D (ideas from gokayfem/ComfyUI-Depth-Visualization, GPL-3.0: none of its code used): `postprocess/depth3d.py` (`grid` at 160 / 256 / 400 along the long side, `triangles` leaving out cells whose depth jumps more than 0.06, `write_glb` binary glTF 2.0 with POSITION / COLOR_0 RGBA ubyte / uint32 indices, `write_ply` binary point cloud), job `depth_3d` (`engine.depth_3d`: the grid as base64 for the viewer, or `save` glb / ply into images/3D; the depth kept for the same picture and model). `depth3d.js` (`Depth3DMixin`): a WebGL 2 viewer (orbit, pan, zoom, depth −100…150 %, detail, clean edges, 📸 the view as a PNG via `save_drawing`), from Tools → 🌊 Depth effects and a Chain step's right-click menu. Depth map looks Turbo / Viridis / Magma / Plasma (`controlnet.DEPTH_COLORMAPS`); Chain's depth step always makes the grey map. Tests: `test_depth3d`.
- 🧭 Chain for new users: the empty canvas has three start cards (`flowStartWith`: template / picture / words) and a one-line "a chain is a recipe"; 🧭 Simple view (`flow.full` false by default, saved with the chain state; `flowSetFull`): ＋ Add a step lists `SIMPLE_STEPS` / `SIMPLE_QUICK` with ▾ all steps (`flowUi.allSteps`), and a step's LoRAs and guide / reference toggles show only in Full view, after ▾ more options (`n.adv`) or once used (`flowAdv`); `flowNext` / `flowAddNext`: "Next:" chips (`NEXT`) under a step nothing is cabled out of. 🗑 Clear the canvas is out of ⋯ at the toolbar's right end and asks first (`flowClearAsk`). A step's live preview / result sits above its words (CSS `order`).
- 🔗 A chain's recipe inside the pictures it made: `chain_embed.py` (PNG text chunk `protoart_chain`, other chunks kept, written through a .part file; JPEG untouched); `chain_embed` command after a run (pictures under the images folder only; skipped with Settings → embed none); a picture dropped on an empty canvas with one opens its chain (`comfy_chain` probe returns `{chain}`), on a canvas with steps it's a Picture step. `flowChainData` leaves out `before` / `resultMask` / `resultText` (local paths).
- 📂 ComfyUI import: bypassed / muted nodes (`mode` 4 / 2, `comfy_chain.off`) pass their same-kind input through (`THROUGH`) and aren't outputs or samplers; `ConditioningZeroOut` is an empty negative; `text(side=)` follows ControlNetApplyAdvanced's negative; ImageScaleToMaxDimension and image_scale_pixel_v2 pass through; `controlnet_of`: Apply ControlNet / ControlNetApplyAdvanced → `guide` / `guide_type` (by the ControlNet's file name) / `guide_scale` / `controlnet`, opened as the step's 🦴 guide with a guide cable. In Chain: a FLUX.2 / Klein redraw or hires step opens as ✏️ Edit with words; a missing model's closest name is looked for only among models of the same family (`familyOf`); LoRAs only among the step model's family, and `closest` ignores rank / training tokens (r128, 1200iter…). Template 🏛 `depthcn`. Tests: `test_comfy_klein_import`.
- Depth Anything 3 Small / Base ONNX exports take `extrinsics_in` / `intrinsics_in` too: `depth_models.camera_input` gives an identity camera and a plain lens.
- 🎨 The style previews come with the app: 110 corgis (256 × 256 WebP, 1.4 MB, made with Z-Image Turbo on an 8 GB Mac) in `app/renderer/assets/styles`, listed in `style_thumbs.js`; one made on your own Mac still wins.
- 🎨 Create → Styles → Run your prompt in ★ Favourites / This tab / All styles (`runStyles`, `styleRunList`, `styleBase`; Create's settings, one seed, your negative prompt kept). A job can say whose it is (`job_tab`): 🐶 style previews and style runs stay Create's when you move to another tab (they showed in Image to image's preview).
- Create's LoRA trigger words: a long one (some LoRAs' are whole sentences) ran out of its row; trigger chips now stay one line inside the row, cut with …, the whole text in the tooltip.
- 🔗 Chain: ⇆ Before / after (a step's `before` input kept at run; per step, right-click, and the top bar's whole-chain compare via `FlowLogic.chainStart`; a slider overlay), 🎨 step colours (`FLOW_COLORS`, the title dot or right-click, shift-click or → for every step after it via `FlowLogic.downstream`; cables take the colour), and a ⚠ / ⓘ bar over the canvas (`flowIssues`: `flowProblem` plus `flowNotes`: LoRA made for another model type, too little memory, a guide / reference a newer model ignores, a recipe LoRA to download, an unconnected step; click to go to it).
- 📸 Create → prompt tools → Real photo (`REAL_FIXES`: light with 4 kinds, skin, flaws, camera, film colour; comma-free phrases toggled with `realToggle`; `realTemplate` for SUBJECT / POSE / … lines).
- 🌊 Depth Anything 3 (Small, Base, Mono-Large: the Apache-2.0 sizes, SpatialHub/depth-anything-3-onnx on ONNX Runtime; `depth_models.DA3`, its answer turned to near = white by agreeing with V2 Small, `orient`) and Marigold v1.1 (diffusers MarigoldDepthPipeline, 1 or 4 runs averaged) as depth models everywhere (`controlnet.DEPTH_MODELS` / `DEPTH_LABELS` / `depth_is_big`). Tests: `test_depth_models`.
- 🌊 Depth: `postprocess/depth_fx.py` (lens blur by depth with disc blurs, fog, near/far mask with an automatic split, normal map, stereo anaglyph / side by side / Magic Eye autostereogram, camera-move frames); postprocess actions `lens_blur` / `fog` / `normal` / `stereo` (kinds depthfx / normal), jobs `depth_mask` (a mask data URL for Chain) and `depth_video` (push / pull / orbit / rise, .mp4, Library video); Tools → 🌊 Depth effects card, ⚡ Quick tool Lens blur; Chain 🧰 Tool steps for each with ⚙ settings, the Depth map step takes Tools' settings, and a `_depth` / `_canny` map cabled into a 🦴 guide is sent with `already_map` (`FlowLogic.isMapFor`); 📚 Templates → 🌊 Depth (6 chains). ✨ Edit with words recipe `depth_ref` (thedeoxen RefControl depth LoRA for Klein 4B, Apache-2.0, `RECIPE_HF_LORAS`; a colour Picture 1 is turned into its depth map first; its trigger word leads the step's words); Create → 🦴 Follow a pose → 🌊 Depth & layout (`pose_kind: depth`, `DEPTH_PROMPT`, for Klein and ERNIE through Klein). Tests: `test_depth_fx`.
- 🧑 Head swap → Version: Standard / Alternative (`EDIT_RECIPES` head_swap `alt`; `recipeFiles` / `recipeIs9b` / `setRecipeAlt`, kept as protoart.recipeAlt; Chain's `flowRecipeFile` follows it): BFS's bfs_head_v1.1_optional_flux-klein_4b and bfs_head_v1_flux-klein_9b_step3500_rank128, added to `RECIPE_HF_LORAS`.
- 🎬 Video → 🎚 LoRAs: your MiniMax-H3 LoRAs on the video model (`video_loras.py`, `engine._video_loras`): a turbo / few-step one by name (`is_speed`) replaces the built-in 8-step turbo LoRA (8 steps; not with 🚀 3 steps; one at a time); up to 4 others on top at their strengths (`h3_video.SeveralLoras`, request `loras`, `denoise(extra_loras=)`; left out by ⚡ Fast draft / H3-Tiny). Layers named another way (lora_down/up, transformer., model.diffusion_model.) get a renamed copy in ~/.protoartstudio/cache/loras-h3; a LoRA with no usable layers is refused. An adult LoRA (name, training tags, Civitai's or your mark) with ⭐ Reference / 🖼 Start / 🏁 End pictures (or a clip continued from one): the finished clip is checked a frame a second with `_swap_safeguard` (`_check_clip`) and an explicit one isn't saved. Civitai's "MiniMax H3" base model maps to the h3 family. Tests: `test_video_loras`.
- 🔁 Face swap → 🎞 Videos and more pictures (the idea of ExoFi-Labs/Nexface, which has no licence: none of its code is used): `faceswap_files` job (`engine.faceswap_files` / `_faceswap_video`, `faceswap_video.py`): up to 50 pictures and videos; pictures go through `faceswap()`; a video (≤ 5 min, frames ≤ 1920 px) is read with OpenCV, each frame swapped with the identity worked out once (`FaceSwapper.swap(prepared=, quiet=)`), tidied with the chosen Restore faces model if asked, checked by `_swap_safeguard` on the first frame and every 2 s (an explicit result deletes the file), written as .mp4, its sound taken out with macOS's afconvert into a .wav beside it, saved as a Library video; a frame without a face is kept; time left in the status. Face swap's model loading is `_swapper_ready()`. Tests: `test_faceswap_video`.
- Models VisoMaster-Fusion uses (its code is GPL-3.0 and isn't used; each model is FaceFusion's ONNX file on Hugging Face, downloaded on first use and fed as FaceFusion's processors feed it): 🔁 Face swap `faceswap.MODELS` gains `alphaface` (models-3.9.0 alphaface_256, arcface_128 template, raw ArcFace identity, 0..1; non-commercial) and `ghost1`/`ghost2`/`ghost3` (models-3.0.0 ghost_N_256, arcface_112_v1 template, identity through crossface_ghost.onnx from models-3.4.0, -1..1; Apache-2.0); `kind` / `tpl` per model, `needs()` / `download_mb()`, `MODEL_FILES` for the saved settings; the likeness slider balances with the raw target identity for GhostFace. Keep what's in front → 🔍 Thorough (`occlusion: "many"`): XSeg 1, 2 (models-3.1.0) and 3 (models-3.2.0), the minimum of the three (`occlusion_mode`). The Model picker is a list with each model's size and licence. 🙂 Restore faces: `face_restore.MODELS` `gpen512` / `gpen1024` (gpen_bfr_512/1024.onnx; faces cut out at 512 or 1024 by a facexlib helper per size; -1..1; non-commercial) in Create, Tools, Chain and picture details. 🎨 Tools → Colourise (`colorize.py`, postprocess action `colorize`, kind `colorized`, also a Quick tool): DDColor / DDColor artistic (Apache-2.0) at 256 / 384 / 512, the ab channels joined with the picture's own full-size lightness, an Amount blend. Tests: `test_visomaster_models`.
- 👤 PhotoMaker V2 (Create → 👤 Your person, SDXL): `photomaker_v2.py` — photomaker-v2.bin downloaded once, sha256-checked, read with `torch.load(weights_only=True)` and kept as id_encoder / lora .safetensors (the .bin deleted); the ID encoder (PhotoMaker's model_v2 + resampler, no einops) fuses each photo (CLIP ViT-L/14 + antelopev2 glintr100 identity via `instant_id.face_info`) into the class word repeated 2× per photo; the trigger "img" is added after the person word; the text-only embeddings run first, the person's from the style-strength step on (the prompt-edit switch in `on_step`); its UNet LoRA goes in through `apply_loras(extra=)`. Not with a start picture, mask, ControlNet, Instant look or Keep the face.
- 🔁 ComfyUI workflows with ZenID / InstantID face swap (ApplyZenID, ApplyInstantID, ZenIDCombineFace: an identity adapter on the sampler): a 🔁 Face swap step after the picture made, its Face the face photo given to the adapter; their nodes and files (antelopev2, InstantID) are the app's own in the link check.
- 🔁 ComfyUI workflows with ReActor: `comfy_chain.SWAP_NODES` (ReActorFaceSwap / Opt, roop, inswapper) → a 🔁 Face swap step with input_image as its In and source_image as its Face; ReActorRestoreFace / FaceBoost → the faces tool; a workflow of tools only (no sampler) opens too. `link_import.OWN_NODES` / `OWN_FILES` list ReActor's nodes and models (inswapper, codeformer, gfpgan, retinaface…) as done the app's own way.
- 🎚 Chain: each step LoRA gets a slider under its name (−4…4, less / more); the number box allows −10…10 like Create's.
- ⭐ Chain → My chains: `my_chains.py` (`chain_list` / `chain_save` / `chain_get` / `chain_delete`; ~/.protoartstudio/chains/<name>.json, names cleaned, written through a .part file); 📚 Templates has a ⭐ My chains category with open and ✕; ⋯ → ⭐ Save to My chains… (a name box); a ComfyUI workflow opened in Chain is kept there under its file name.
- 🔗 Chain ✏️ Edit with words: your own FLUX.2 Klein files and Klein-with-your-reader models can be picked (`list_models` gives `klein` and `own_file`; `Logic.caps` edit); a workflow's Klein edit model is matched against them by name.
- Saving a Hugging Face token said "cannot access local variable 're'": `handle_quick` imported `re` and `shutil` again in one branch, which made them local to the whole function (a bug since 1.6.2x); removed, and `test_local_imports` checks every backend file for it. Hugging Face links with spaces (%20) in the file name, and without https://, are read.
- 🔗 Chain, ComfyUI workflows: model and LoRA names lose their Windows folder ("Flux Klein 9B\\klein_snofs_v1_2"), then the closest of yours by name is used (`Logic.closest`: shared words, leaving out the ones every Klein / FLUX file has) and said so ("using your SNOFS_Flux2klein9B (the closest name)"); a Klein model not found falls back to your Klein of the same size (9B / 4B).
- 🖥 The blank window while a picture was made: `jobDrawMp` (the MiniMax-H3 time-left helper, new in this version) sat among the computed values, so `jobEtas` threw "this.jobDrawMp is not a function" as soon as a picture was queued and the whole page stopped drawing. Moved to methods; the UI check now draws a queue with pictures in it. Fast-engine parts (mflux shards such as transformer/0.safetensors) are no longer listed as your Klein checkpoints.
- 🎬 ➕ Continue a clip (our own code; the idea of carrying the previous clip's end as latents is NikoDemon80's H3 Motion Context, GPL-3.0, none of whose code is used): `h3_video.denoise(hold=)` sets the new clip's first `HOLD_LATENTS` (7 = 22 frames, the same 1/4-frame rhythm as the previous clip's last 7) video latents and `HOLD_AUDIO` (37) audio rows per channel to the previous clip's end at every step (noised to that step's time with the same noise) and exactly at the end. Worker: the held frames / samples left out, the part levelled, then joined after the clip so far (`write_joined` streams the old .mp4; `read_wav`). Each clip keeps `<stem>.motion.npz` (its latents) and, when enlarged, `<stem>.made.mp4`; settings `latents`, `base_video`, `parts`, `part_seconds`. Video tab: ➕ Continue under each clip, a "Continuing …" banner, the next ➕ continues the whole clip.
- 🎨 Styles 184 → 100: `STYLE_RETIRED` (84 near-copies; `styleRetired`: kept when its preview exists, bundled or made on this Mac) left out of the grid, search and 🐶 Make previews; `Z_STYLES` unchanged, so presets / saved settings naming one still apply it, and ♥ Favourites still lists yours. ★ Popular: Nostalgic Golden Hour, Manga and Pixel Art 16-bit replace three retired ones.
- 🎬 Video: ⭐ references and 🖼 start / 🏁 end pictures together. `h3_video.positions`: `anchors` may hold None for a reference; references take their integer slots first, keyframes sit at the first / last frame of the clip that starts after them (refs-only and keyframes-only sequences unchanged). `encode_references(exact=)` per picture; the worker sends references then keyframes (Picture 1 stays the reference); `REF_OR_FRAMES` checks removed (engine, `h3_video_engine.clip`, Video tab). Video How to: the dark-scene and several-people tips.
- 📥 `file_add.py`: files dropped anywhere on the window (capture-phase `drop` for .safetensors / .gguf, outside the Convert module; an unclaimed .json / .zip → Open in Chain). `classify(header)`: LoRA (`loras.LORA_KEY_MARKERS`, LoKr / LoHa / OFT), embedding, picture model (`_family_from_keys`, `klein_ckpt.detect`; MOSS int8 refused), VAE (FLUX.2's 32-channel one refused: built in), ControlNet, Qwen3 text reader. `file_check` (quick) / `file_add` job: copy into `paths.STORE` folder (`cp -c` clone on APFS, `.part` then rename; never touches the source; already-in-a-watched-folder → nothing).
- 🔤 `klein_te.py`: your own FLUX.2 Klein text reader. `detect_file`: Qwen3 by its layers (every layer full attention; width 2560 → 4B, 4096 → 9B; GGUF arch qwen3 / qwen2 only). Own GGUF reader (v2/v3, numpy): F32 / F16 / BF16 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / Q4_K / Q5_K / Q6_K, checked against llama.cpp's dequantize loops; llama.cpp names → Hugging Face's. `convert`: the ready-made Klein's reader layout (its files, names, 4-bit packing) matched layer by layer by role (`role`), lm_head from the embedding when tied; the rotary table (`rotary_emb.inv_freq`, F32) kept as the ready-made one's (Mac check: all 399 of Klein 9B's reader layers placed); transformer / VAE / tokenizer linked. `klein_ckpt.REF_ALSO`: the app's own Klein 4B (ar9av, same layout) counts as the 4B reference, so nothing extra downloads. New `paths.TEXT_ENCODERS_DIR` (`text_encoders`, moves with the other model files); `model_hub.klein_readers` lists each as “FLUX.2 Klein 4B · with reader …” (`klein_te` spec); `engine._klein_reader_prepare`. `engine._klein_reference` / `_fast_convert` shared with `_klein_prepare`.
- 📥 Hugging Face: a single file that isn't SD 1.5 / SDXL, or a repo without `model_index.json`, → `kind="files"` (`model_hub._files_found`, headers read with `get_safetensors_metadata`, up to 16 files), each classified, with Install (`link_install` `picked`: `link_import.PICKED_DIRS` adds text_encoders and embeddings; .gguf only for text readers, re-checked after download and removed if it fits neither Klein). CivArchive links → Civitai's numbers (`civitai.parse_ref`, `link_import.kind_of`); a removed model says where to get it.
- 🖥 Blank window on 8 GB Macs: `app.disableHardwareAcceleration()` when the Mac has ≤ 12.5 GB (`PROTOART_GPU_UI=1` keeps it on); `render-process-gone` → reload after 0.8 s, the GPU process gone → `invalidate()` and reload; `unresponsive` logged.
- 🔗 Chain: a workflow `.zip` (as Civitai packs them) dropped on the canvas or picked with 📂 Open: `comfy_chain` unpacks it safely (`link_import.workflow_files`), opens the biggest workflow and names the others.
- ✒️ Unlimited-SVG: an attribute written twice in one tag (the model's correction, e.g. fill then fill="none") is kept once, the last one: the file was invalid XML and browsers refused it. Mac test after the 8 GB fix: the café portrait as a photo, 16,962 words of code (414 shapes, 203 colours, 42 KB) in 5.6 min of writing at ~54 a second, peak 4.8 GB, no restart.
- ✒️ Unlimited-SVG on 8 GB Macs: mlx-vlm pins ("wires") the model while it writes, up to macOS's whole recommended working set; the Mac froze and restarted as the photo run started. Under 12 GB nothing is pinned now, the cache stays at 1 GB and memory is capped at 5.5 GB. (Logo run after the single-load fix: loaded once, 21 s of writing, peak 4.8 GB.)
- ✒️ Unlimited-SVG works on the 8 GB Mac: a test logo redrawn as 10 clean shapes (circle, star, badge and the letters as paths) in 35 s of writing (774 words of code, ~71 a second, peak 7.8 GB). Baidu's `auto_map` (PyTorch code) is removed from the copy's settings so mlx-vlm loads it once (it failed, then loaded twice: ~4 min lost); a processor built by hand stays as the fallback; the SVG is shown at the picture's own size.
- ✒️ Unlimited-SVG: the tokenizer / processor files are copied beside the 8-bit weights (mlx-vlm's conversion left them out and the model couldn't load); a copy without them fetches only those (small). Revision pinned (b639846). 🎨 Kandinsky ImageSR build pinned (ac6513c). Mac test: ×4 of a 512 portrait in 377 s (9 tiles, ~42 s each), peak 9.9 GB; skin, freckles, eyelashes and hair redrawn sharply.
- ✒️ Unlimited-SVG set-up: the 8-bit conversion runs on the processor (the Mac test hit a GPU Timeout saving a part). Mac tests: 🫥 cut-outs and a see-through butterfly at 1024 work (~9 min a cut-out, ~4.5 min the butterfly, peak 10.3 GB with swap); 🎬 🚀 3 steps: the 2 s puppy clip in 19.5 min (8 steps: ~27), 155 s a step; 🔊 its sound levelled from -12.8 to -16 LUFS.
- 🎨 `kandinsky_sr.py`: Kandinsky ImageSR 2.0 as an ⏩ Instant upscaler (`upscaler="kandinsky"`, `creativity` 0–8): vanch007's MLX runtime (pinned commit, installed from its archive into `venv-kandinsky`) and 4-bit build, one short-lived process; ×1–2 → ×2, ×3–4 → ×4, resized to the exact factor; everything else unloaded first. Creativity slider and tile count in Enhance.
- 🫥 `alpha_mlx`: the alpha branch's cross-attention runs in query slices (~0.5 GB of scores each): at 1024 it asked Metal for one 8 GB buffer (limit 4 GB) and the transparent picture failed on 8 GB Macs. Mac test: the Klein checkpoint copy (9B DARE merge, ComfyUI int8) converted in 288 s and drew in 241 s at peak 6.4 GB, the same as the ready-made Klein 9B.
- 🧩 `klein_ckpt.py`: single-file FLUX.2 Klein 4B / 9B checkpoints (BFL or diffusers names; bf16 / fp16 / fp32, fp8 e4m3 / e5m2 with scale, ComfyUI int8 with row or tensor scale) → a 4-bit fast-engine copy laid out exactly as mflux-community's (same files, keys, group size), fused q/k/v split, final adaLN halves swapped, every layer and shape checked; text reader / decoder / tokenizer linked from the ready-made Klein (downloaded if missing). `model_hub`: detected in models folders and LoRA folders (> 3 GB) → `klein_file` spec (4 steps, or 28 / CFG 3.5 for "base" names); `engine._klein_prepare` runs it on first use (fast engine's Python, progress, Stop); preload skips it until made. Civitai: Klein checkpoints allowed.
- 🌱 Chain tool `seedvr2` (postprocess enhance, instant SeedVR2; `short_side` / `max_side` → factor 1–4×). `comfy_chain`: SeedVR2VideoUpscaler → that tool with its resolution / max_resolution (API names or widget order); PreviewImage and other show/save nodes pass through (also read as outputs). `link_import.analyse` → `own`: custom nodes and model files the app does itself (SeedVR2, Depth Anything, Canny preprocessor), not listed as can't-run.
- 🌊 ✏️ Chain tools `depth` (postprocess `depth`, Depth Anything V2 Small) and `canny` (new postprocess action `canny`, `controlnet.canny_image`: the picture's size, ComfyUI's 0–1 thresholds scaled). `comfy_chain`: DepthAnything / MiDaS / Zoe / Canny nodes → those tools (Canny thresholds kept); ReferenceLatent on a sampler's conditioning → an `edit` step from the first reference picture, more on p2–p4.
- FLUX.2 Klein LoKr (ai-toolkit, BFL names): `lokr_mlx.targets` maps double_blocks img/txt qkv → to_q/k/v and add_q/k/v_proj (each wrapper keeps its third of the fused change: exact), attn proj, mlp 0/2 and single_blocks linear1/linear2 onto mflux's FLUX.2 layers. `mlx_worker._klein_size_check`: a LoRA for the other Klein size (from `ss_base_model_version` or its name) stops with a plain message.
- 📥 Civitai "Workflows" pages: `civitai.describe` → `kind="workflow"` (`_pick_workflow`: .json, then .zip, then a picture); the panel hands the file to `link_check` with `as_file` (Civitai key sent only to Civitai's own addresses). `link_import`: extension from the first bytes (`_named`), `.zip` unpacked flat and safely (`workflow_files`: .json / .png only, size-capped, no paths), the biggest workflow opened, the rest listed; results carry `path`. 🔗 Open in Chain on the workflow card. `comfy_chain` reads `Flux2Scheduler` (steps, size).
- 🎬 🚀 3 steps (`quality="fast3"`): TaoMate-H3's 3-step adapter (Kijai's rank-19 ComfyUI copy, pinned revision, size + SHA-256 checked, `download_fast3`) in place of the 8-step turbo LoRA, on its distillation schedule (`h3_video.SCHEDULES["fast3"]`: points 0, 16, 33, 49 of `linspace(1, 0, 50)`, shift 12 / 3). Estimates use 3 steps.
- 🔊 `h3_loudness.py`: BS.1770 integrated loudness (K-weighting, 400 ms blocks, -70 / -10 gates) on the decoded stereo, plain gain to -16 LUFS, held under a -1.5 dBFS sample peak; near-silent (< -40 LUFS) and within 0.5 LU left alone. Reported as `stages.sound`.
- 🛡 `h3_guards.py`: ellipses in spoken words fixed; "spoken, not sung" and "bare hands" sentences appended when they apply. Used in `h3_video_engine.clip`; the guards used are kept in the clip's settings. Schedule, targets and guards follow Phosphene (MIT).
- ✒️ Vectorize → 🧠 AI redraw: Baidu Unlimited-SVG (MIT code and weights; DeepSeek-OCR, 3.3B MoE, ~0.5B active) in `svgmake.py`, its own environment (`venv-svg`, mlx-vlm 0.8.3). One-time `svg_setup` job: download the full-size model, `mlx_vlm.convert` to 8-bit (vision kept bf16), delete the full-size copy. `vectorize` with `method="ai"`: letterboxed 2048 picture on white, prompt `<image> SVG:`, 30,000-token limit, temperature 0 (drawing) / 0.6 (photo), 8-bit KV cache under 12 GB, image models unloaded under 16 GB; the answer is cut to `<svg>…</svg>`, closed off if cut short, scripts / event handlers / outside links removed, and the view cropped back to the picture. `svg_status` / `svg_remove`.
- ✏️ FIBO 2.0 in Edit with words: `mlx_edit_class` (Fibo2Edit) used for `variant="edit"`; the worker passes `image_paths` (and `mask_path`) to a generic model whose `generate_image` takes them; Image to image's model list has FIBO 2.0 Edit Turbo.
- 🔁 Remix: `fibo_caption` with `image` → FIBO-vlm `inspire` (the prompt, if any, as the change); Create's FIBO card.
- 🫥 Transparent background (Create, FLUX.2 Klein): `transparent` → Klein 9B + AlphaAnything T2RGBA LoRA (`_alpha_files`) and `rgba` on the request; the RGBA picture is saved as PNG. ✂️ Smart cut-out on 8 GB (`ALPHA_MIN_RAM` 7.5); 🧅 Peel layers `describe` lifts the described part with AlphaAnything.
- Klein 9B first for 🖐 Fix hands and FIBO's hand fix when it's on this Mac. 🎨 Styles on a FIBO caption set `style_medium` / `artistic_style` (put back on the next click). Quoted words → `text_render`.
- 📁 Restore a folder (`restore_batch.py`, `restore_folder` job): mirrored output, scanner-edge trim (only at a clear edge; white print borders kept), black-and-white kept or colourized, optional SeedVR2 2×, `.part` writes, `_restore_attempts.json` / `_restore_failed.txt`; `edit_words(_return_image)` keeps these out of the Library.
- FIBO 2.0 Edit Turbo: the ready-made mflux-community 4-bit copy (`fibo2_turbo_mlx_q4`, 7.2 GB, pinned revision, `min_ram_gb` 8, no load-time shrinking); Dev the same, 16 GB Macs. Sizes Draft 768 / Medium 1024 / Best 1216; ★ 1216 preset.
- ✍️ FIBO captions: `fibo_caption` job; quick = the small prompt writer fills a labelled-line form (`fibo_caption.py`, `PromptEnhancer.write`), the JSON is built in code (falls back to `short_description`); detailed = FIBO-vlm (`mlx_worker` `fibo_caption`: mflux FiboVLM 4-bit, picture model let go first). Create card under the prompt with ↩ my words.
- 🙂 🖐 FIBO: `fiboFix` after each picture: `face_redraw` faces (Z-Image Turbo, 30%) then hands (FLUX.2 Klein 4B), on by default (`form.fibo_fix`).
- 🌱 SeedVR2 3B 4-bit as a ⏩ Instant upscaler (`seedvr2_upscale`, `mlx_worker` `seedvr2`: transformer let go before decoding, 256-px decoder tiles; it ran out of graphics memory on 8 GB otherwise).
- 🎨 One styles panel: the Style presets card (name buttons beside the preview) is gone; 🐶 Make previews is a button at the top of 🎨 Styles, shown only while a tab has pictures missing; previews that come with the app (`assets/styles/<id>.webp`, listed in `style_thumbs.js`) show when this Mac has made none.
- ⏱ MiniMax-H3 time left counts the size really drawn (`jobDrawMp`); its tooltip and notes no longer say "about 10 minutes".

## 1.6.42

- 👗 Combine → Try on clothes (`pickTryOn`: Edit with words + `tf_outfit`) and 🧩 Mix two pictures (`pickMix`, `i2iMix`: the two-picture recipes); `isCombineEdit` shows them under Combine with only their own card.
- ⬆ MiniMax-H3 Create above `H3_UPSCALE_ABOVE` (2560², ~6.5 MP) draws at `H3_DRAW_PX` (~2 MP; 4 MP with Best) in the same shape (`h3_draw_size`) and enlarges with Real-ESRGAN general x4v3 (`_h3_enlarge`); `h3_upscale: false` draws full size. Size list: exact 3:4 / 4:3 at 1, 2, 3 and 16 MP. Time left (`jobDrawMp`, and the queue's `h3_best` / `h3_upscale`) counts the size really drawn (it said ~4 h for a 16 MP picture drawn at 2 MP).
- 🎨 Styles phase 3: 35 of our own appended to `zimage_styles.js` (Photo 6, Illustration 7, new categories Art 12 and Design 10), each with a `STYLE_TAGS` tag form and negative (184 in all); Art and Design tabs; 7 added to `STYLE_POPULAR`; How to → 🎨 Styles.

## 1.6.41

- ▭ Face swap → Mark by hand: drag a box over a face (`swapFaceFromBox`, the default `swapView.boxing`); the job sends `mark_boxes` and the engine's `faceswap.refine_in_box` finds the face's 5 landmarks inside the box (unless you moved its markers, `mark_moved`).
- 🌀 Hidden picture (Fill a shape → `tf_illusion`): FLUX.2 Klein 9B + the Optical Illusion LoRA (cranpeach, Civitai 2432921 / version 2735539, `QRCodeMonster_000002750`, 9B only: `editRecipeFile` falls back to `files["9b"]`), its own trigger wording with `[SCENE]`, strength `shp.ill` 0.8–1.6 (default 1.25, `illusionStrength`); the shape is drawn as Picture 1 as in Fill a shape, never in two steps. Tested on an 8 GB Mac: ~5 min at 768 × 768 from a copy on the Mac's drive.
- Fast engine: a picture stopped by macOS's GPU watchdog (`GpuTimeout`) is tried once more in a fresh worker with the last model loaded again (`MlxEngine.request`); each worker has its own event queue (a killed worker's "exit" reached the next one and stopped it starting).
- ⤢ Fill a shape: `shp.size` (20–160 %, around the middle) for ready shapes, patterns and words.
- 🧠 MiniMax-H3: 16 MP sizes (`h3_engine.SIZES` 3552 × 4736 / 4736 × 3552, `MAX_SIDE` 5632; Create tier `xxl`, Edit work size `4096`, `snap` to 32 up to 5632 for h3); at 8 MP or more the references go in at 2 MP (Picture 1) and 1 MP (the rest) (`_h3_ref_sides`, `h3_engine.mp_side`), as in MiniMax's ComfyUI write-ups.
- 🧠 MiniMax-H3 sampler: `h3_sampler: "lcm"` sets `H3_LCM=1.1,0.9` in the worker; vendored `dit.py` gets an LCM path (clean guess, fresh noise for the next level at s_noise 1.1 → 0.9, ComfyUI's SamplerLCM), Euler unchanged (SOURCE.txt notes the change).
- 🎨 Styles phase 2: card grid (`zcard`, No Style first), tabs Popular (`STYLE_POPULAR`) / All / Favourites (`protoart.styleFavs`) / categories, search; 🐶 Make previews (`makeStylePreviews`: corgi, seed 7, 768 (SD 1.5 512), the Create model) → `style_preview_save` (`backend/style_previews.py`, 256 px WebP in `~/.protoartstudio/style-previews/`), the full picture to the Trash; `style_previews` lists them.
- 🎨 Styles phase 1: `style_tags.js` (`STYLE_TAGS` "cat/name" → [tags, negative] for all 149, `STYLE_LABELS` clearer names, saved names unchanged); `applyZStyle(name, cat)` on SD families puts the tags after your words and the negative in the negative prompt (both taken off again); the 123 count is now 149.
- v-prediction checkpoints: `_use_v_prediction` (a `v_pred` key in your own SDXL file) sets `prediction_type=v_prediction`, `rescale_betas_zero_snr`, `timestep_spacing=trailing` on the scheduler every sampler is built from.
- The engine stopping because the app was replaced while open (`appReplaced`: Info.plist version ≠ the running one, or a missing standard module) says to quit and reopen instead of "stopped again".

## 1.6.40

- 🔁 Chain Face swap → Face from (`flowSetFaceFrom`: a Picture step cabled into Face); template `faceposed` takes the face from the character picture (two pictures instead of three).
- 🖐 Fix hands, Find hands and Select by words download Florence-2 once if it isn't here (`_florence_ready`, online for that download only): Fix hands stopped at "Loading Florence-2".
- 🖐 Fix hands (Image to image): 🔍 Find hands (`find_hands` job → boxes 0..1), pick or ✚ draw boxes; `face_redraw` takes `boxes` (no finding then). The hand prompt is pre-filled (`HAND_PROMPT`); the engine adds its own only when the words don't mention a hand.
- 🏠 Home: the Chain card picture is `home/chain.jpg` (a character-into-pose chain on the canvas).
- 🔗 Chain: `flowRun({ skip })` passes over ⚠ steps (▶ Run without that step, `flow.offer`), `flowRun({ resume })` re-uses finished steps after a stop or error (▶ Continue the run).
- 🖐 Fix hands: `detailer.box_crop` mask has a solid core (box + 20%) and feathers out to box + 42% (the soft edge crossed the hand: ghost fingers); img2img models redraw hands at strength + 0.15; a hint in Image to image when the model isn't Klein.
- 🖐 Find hands found no hands: `hand_boxes` used Florence-2's outline search (one region, no boxes); now phrase grounding (`find_words(..., boxes_only=True)`), a box per hand, whole-person boxes left out.
- 🔁 Image to image: Face & head swap is its own group (`I2I_GROUPS` id `faces`), out of Restyle, with 🧑 Head swap (`pickHeadSwap`: edit mode + the `head_swap` recipe, `isHeadSwap` keeps the group lit); Chain bar ＋ 🧑 Head swap (`flowAddHeadSwap`); the mode bar hides for a one-mode group; Canvas no longer wide (six cards, three rows).
- 🖐 Fix hands with Klein: `_fix_words` says where the hand is in its crop (a hand at the picture's edge isn't in the middle) and to keep the photo's look; the Image to image tip no longer gives an object as its example.
- 🔤 Chain: `flowTextEdit` (🔤 Change its text under a result, and on right-click) opens Image to image → Text & balloons with the picture and finds the writing.

## 1.6.39

- 🔍 Chain tool `detail` (Add detail, Z-Image Tile first via `DetailLogic.fastJob`), on the quick bar and as template `zdetail`.
- 👥 Chain Face swap `which: "each"` (Replace several people): `persons` (photos per face), ports `p{i}_{j}` labelled A1, A2, B1… (`FlowLogic.persons` / `people` → the job's `people`); 🙂 Replace one person / 👥 Replace several people as the first choice there and in Image to image; faces lettered A, B… in 🔍 Which face is which?; Picture steps show where they're cabled (`flowPicTags`); several photos dropped at once (`flowDropPhotos`, a Picture step each on the canvas). Templates renamed and `faceeach` is one Face swap step.
- 🖐 Image to image mode `hands` (Fix and extend): `face_redraw` with `target: "hands"`, the Chain step's models (FLUX.2 Klein first).
- Chain: ✋ hold Space (or the middle button) to pan from anywhere (`flowHandDown`, `flowSpace`), steps fold up (`n.min`), ✕ Close / Hide templates ▴ on the templates.
- 🧱 Z-Image Tile starts from the picture (`Worker._ztile_from_picture`: mflux's img2img latents + the Tile ControlNet each step; `image_strength` 0.95 − 1.25 × change, 0.35–0.7) instead of noise, which redrew the subject (a fox became a cat).
- 👥 Image to image → Face swap: 🙂 One face · 👥 A face for each person as two big choices (`swapMode`): faces found at once and all given a row, each row with a crop of its face (`swapCropStyle`). Restyle's card says "or swap faces".
- 🖱 Chain right-click menus (`flowUi.ctx`, `flowCtx`, `flowCtxDo`, `flowDuplicate`): steps, cables (take out), canvas (the add-step menu). Face swap's 🔍 Which face is which? (`flowFindFaces` → `faceswap_faces` on the picture coming in, boxes sorted left to right; click sets `which: left:N`). Template `faceeach` (Group photo: the right face on each person).
- 🔗 Library → Chain: `sendToChain(r)` (Library tile 🔗 Chain, right-click menu, details), Library tiles draggable onto the Chain tab or canvas (`text/x-protoart-image`), 📚 From the Library… on Picture steps (`flowLibPick`).
- 🧱 Z-Image Tile on 8 GB: `memory.NO_IMAGE_MODEL` includes `detail_upscale` (the PyTorch SD model is freed; need 4.5 GB), and the worker reads every weight in (`mx.eval` per array) before the first step (a "GPU Timeout Error" otherwise).
- 🧱 Z-Image Tile, FLUX.1 upscaler and 🌾 Steppe downloads: `Engine._download_once` lets the app online for the one-time file (it stayed offline, so Z-Image Tile always fell back to the Z-Image redraw).

## 1.6.38

- 🧱 `detail_upscale` engines: `ztile` (default in Add detail, Tools → Tiled upscale and Chain; mlx_worker `control_generate` kind `zimage_tile`: mflux 0.24's `ZImageTurboControlnet` on a folder of links to the Z-Image model + `controlnet/` with `Z-Image-Turbo-Fun-Controlnet-Tile-2.1-lite-2601-8steps.safetensors` (alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1, Apache-2.0) and VideoX-Fun's lite layout (control layers 0/10/20); the picture passed through as the control, 8 steps, 4-bit; the prompt is encoded once per job so the text encoder can go on small Macs). Falls back to the Z-Image redraw when it fails (`fell_back_from` in the settings). `fluxup`: `Flux1Controlnet` with mflux's `dev-controlnet-upscaler` (jasperai/Flux.1-dev-Controlnet-Upscaler) on FLUX.1 Dev, 32 GB Macs only, licence recorded in the settings and shown in the UI. TTPlanet SDXL Tile Realistic v2 (openrail) installed with `link_install` into ControlNets; `DetailLogic.tileFor` prefers it for SDXL.

- 🔍 Image to image mode `detail` (Fix and extend): `DetailLogic` in i2i_canvas.js. 🎨 SD Tile: a `generate` with the built-in Tile ControlNet (`tile`, or `union:tile` on SDXL), strength amount+0.1, 20 steps, long side 640 (<14 GB) / 896; ⚡ Z-Image: `detail_upscale` with `scale: 1` (new: the same size, no Real-ESRGAN step; pictures under 512 px grow to 512) or 2. A pre-filled detail prompt; the Tile ControlNet guide (`CN_GUIDES.tile.set.prompt`) fills an empty prompt too.
- ⚡ `Engine._warn_if_short_of_memory` → also makes room: on Macs under 16 GB with under need+1 GB free, `_step_aside_for_pytorch` stops the fast engine / fast SDXL / MOSS workers and drops the helper models before a PyTorch SD picture (an 8 GB Mac with FLUX.2 Klein still loaded ran a Tile ControlNet picture at ~200 s a step).
- 👥 `faceswap` takes `people: [{which, face, more}]` (up to 8): swapped one after another on the same picture, each with its own photos; `faceswap.likeness_photos` is then a list. Image to image: `form.swap.each` / `form.swap.people` (`SwapPeople.list`). Chain: Face swap `facePics` → ports `f2`…`f5` → `more_faces`.
- 🔗 Chain toolbar: 📚 Templates · ＋ Add a step ▾ (`flowUi.add`, the palette) · ⋯ (`flowUi.more`: save, open, clear, re-use, zoom) · ? How it works · ▶ Run chain. Tool steps: `n.opts` over Tools' settings (faces / enhance / tiled; `tiledJobArgs(cur, over)`), in the step signature. Templates: `FlowLogic.pickModel` picks the first preferred model even when not installed (an id, or `OFFER.zimage` = `zimage_turbo_mlx_q4`, ≤ 12 GB) so ▶ Run's download question offers it; `flowModels(type, keep)` lists it, `flowProblem` accepts downloadable models.

- 🖐 Chain step `handfix` → `face_redraw` with `target: "hands"`: `hand_boxes` (Florence-2 "hands", MIT; Bingsu's YOLO hand model isn't used: running it needs AGPL code), `detailer.box_crop` (square crop 2.5× the box, a feathered RECTANGLE mask a third bigger: the Impact-Pack hand-fix finding that bbox beats tight masks, denoise 0.5); FLUX.2 / FLUX 3 Klein edit the crop ("Fix the hand…", `image_paths`), fast-engine models redraw it at `strength`. Templates `fixhandsfaces`, `makefix`.
- 🔁 Face swap `which: "left:N"` (the Nth face from the left; `faceswap.FaceSwapper.swap`), Chain's Face swap step "Which face".
- 📚 Chain templates grouped by `cat` (`TPL_CATS`: faces · fix · style · make · bigger); the template panel and the empty canvas open on the five goals.
- ✏️ Chain Edit steps: a recipe's words get a managed line naming Pictures 3–4 (`flowSyncExtraLine`); own words get a tip for unnamed pictures (`flowUnnamedPics`).
- ⬇ `flowDownloadsFirst`: ▶ Run chain asks once for every model and recipe LoRA the chain will download (the download prompt), then fetches recipe LoRAs before the first step.
- Image to image's preview names the tab of the job that's running ("see Chain", not always "see Create").
- 🎬 Video: each stage and step is written to the backend log too (`[video] …` with the time): a clip's progress used to show only in the app.
- 🔍 `edit_words` `face_refs`: `_add_face_closeups` adds a 768 px crop (padding 2.2, RetinaFace via the face detailer's FaceFinder) of the biggest face of each extra picture after them, within the model's picture limit, and names them in the prompt; skipped for close-ups and pictures without a face. Image to image (More pictures, `faceRefs`, remembered) and Chain Edit steps (`n.faceRefs`, default on). After xb1n0ry's Klein 9B workflow ("one full-sized high quality crop of the face").
- 🔗 Chain Edit steps: `n.recipe` (Image to image's two-picture `EDIT_RECIPES`: wording, LoRA for Klein 4B / 9B, `recipe` id; ⤓ `flowRecipeDownload` from Hugging Face or Civitai; a problem until it's downloaded or when the model isn't Klein) and the step's own LoRAs. Templates `headswap` (recipe `head_swap`, BFS, MIT) and `faceposed` (recipe `into_pose`).
- 🎭 `face_redraw` job (Chain Face detail on Z-Image / ERNIE / FLUX.1 / Qwen-Image / Krea 2): each face (up to 6) cropped at 1.8× with the hair (768 px under 12 GB, else 1024), redrawn by the fast engine at `strength` (0.3), `color_match.keep_tones` to the original crop, blended back with the soft oval; no faces → the picture passes through. After the pastebin Z-Image workflow (face crop redrawn at 0.3). Face swap / pose templates prefer Z-Image for it. Tests: test_face_tools.py, test_flow_chain.py.

- 🔗 Chain: 📚 Templates → "＋ Add it to the chain on the canvas" (`flow.tplAdd`; `flowTemplate(id, add)` places the template under the existing steps instead of clearing them, to cable two together); template `faceposed` (pose + character + face → Klein pose edit → Face swap → Face detail → Upscale).
- 🧱 Canvas: 🧲 Snap (`cnv.magnet`, on by default; `CanvasLogic.magnet` pulls the frame within a tenth of its size onto the board's edges, half off a side, or just touching), and a frame over an empty gap inside it (`ragged`) is filled with a masked Edit with words of the gap (Klein or H3) instead of an error.

- 🔗 Chain: step types `faceswap` (ports in + `face`; runs `faceswap` with Image to image's swap settings, asks the one-time consent) and `style` (ports in + `style`; an edit with the style as Picture 2, `FlowLogic.stylePrompt` with `styleAmount` subtle / balanced / strong from the Style transfer recipe; edit models only). Templates after common ComfyUI practice (swap → FaceDetailer at low denoise → upscale; SDXL then FLUX img2img at 0.3–0.5 (civitai "SDXL with Flux"); two-pass pose (ComfyUI docs, 0.4–0.6); Klein head swap wording (RunComfy); restore → faces → upscale → colourise last (Comfy's restore guide)): `faceswap`, `headswap` (wording after xb1n0ry's Klein 9B reference-latent face swap: "replace the head, face and hair"; a big face crop as the reference), `styletransfer`, `oldnew`, `posenew`, `restorefull`. Tests: test_flow_chain.py.

- 🛹 Mockup: Blend Multiply (Texture = `print`) · Soft light (Pegtop) · Overlay · Normal (`mockup.blend`), and Opacity (`opacity` 0–1) for all of them.
- 🧱 Canvas: its own wide big choice in Image to image (`I2I_GROUPS` id `canvas`, no modes; `pickI2iGroup` opens it), a link from ↔ Expand, and on the Home card; no longer a small chip under Fix and extend (a user couldn't find it).
- ✂ Cut out on Macs under 12 GB: `_room_for_tool` puts the picture models away first (SD 1.5 in PyTorch + SDXL on the fast engine + BiRefNet ran an 8 GB Mac out of memory; macOS closed the engine). Test: test_room_for_tools.py.

- 🛹 Image to image → Combine → Mockup (new mode `mockup`, `mockup.js` MockupMixin, `backend/mockup.py`, commands `mockup_preview` / `mockup_save`): a design printed on a blank product with no AI. Outline: a cut-out's alpha, else the plain background (median border colour, biggest piece, holes filled; "not found" on busy backgrounds → whole picture + a note). Placement: Fill / Fit / Stretch in the outline's box, `auto_turn` (a quarter turn when design and product run different ways), scale, drag to move (`dx`/`dy` in fractions of the box), tilt; or 4 corner pins (`warpPerspective`, clipped to the outline when found). Print: the product's luminance over its 92nd percentile multiplied over the design (`print` 0–1). Preview at 900 px (pictures cached by mtime), save at full size through `edits.import_into_library` (editor "Mockup", suffix "mockup"). Tests: test_mockup.py.

- 🧭 Streamlining (nothing removed): top bar `nav-more` (Train, Models, Settings, How to under More ▾; the button shows the open one); Home Video card (`home/video_bear.jpg`/`.mp4`, plays on hover); Create: 3 visible prompt tools + `ptoolsMore` (remembered), presets one menu with 💾 Save… (`presetSaveOpen`); Image to image: `I2I_GROUPS` (i2i_canvas.js) four big choices over the existing mode buttons (`inI2iGroup`, `pickI2iGroup`, `pickI2iMode`), Basic/Advanced there too (`.i2i.basic .adv-only` hides steps, LoRAs, ControlNet note); Tools: `toolsView` quick/patch (`QUICK_TOOLS`, `quickTool`; the patchbay and its lever unchanged, `patch.on` kept in step), Force stop/quit behind “Engine options…” unless busy or stopped; Models: `RECOMMENDED_MODELS` row by RAM (`recommendedModels()`); Add from link / Civitai / Hugging Face merged into one 📥 Add a model panel (`#mp-add`, `addFrom` link · civitai · hub; `mpanels.link` is its open flag; `openModelsPanel('civitai'|'hub')` and `linkCheck` switch the side); Settings: 🔍 `settingsSearch` (hides sections without every typed word; collapsed hits open; cleared on leaving Settings). UI smoke clicks the More menu and captures create-drop and settings-search.

- 🖼 Create: a picture dropped on the prompt box asks what it's for (`dropChoice`): ✏️ Edit this picture (`useAsStart` + Edit with words, the typed Create prompt carried across the prompt swap), 🧭 Use as a guide (Change it, start from the picture) or 📝 Write a prompt (`imageToPrompt`); `DropLogic.suggest` lights the likeliest (instruction verbs → edit, a 4+ word description → guide). `dropMode` auto · draw · edit (remembered, `protoart.dropMode`).

- 🧱 Image to image → Canvas (`i2i_canvas.js` CanvasMixin, `backend/canvas_fill.py`, command `canvas_prep`): the board is a canvas in the page; the frame's area (PNG with see-through empty parts) → `canvas_fill.prep` → start picture (empty part pre-filled with a normalised blur of what's there + noise), firm mask (empty part grown 24 px into the picture) and a soft paste-back alpha; then `generate` as an inpaint (strength 1 for empty parts, Change for an all-picture frame; the inpainting model when there is one; SD 1.5/SDXL only, switched to one if needed). The result is pasted through the alpha; the board grows (`CanvasLogic.grow` = `canvas_fill.grow`). Pictures are read as bytes (`readImageBytes` → `createImageBitmap`) so the canvas isn't tainted. Undo (8), save via `adjust_save` (`editor: "Canvas"`, suffix "canvas"), use as the starting picture. Fill with (`cnv.engine`, remembered): ✨ FLUX.2 Klein + outpaint LoRA (default), ⚡ the fast model at the top (`expandFastModel`), 🧠 MiniMax-H3, 🎨 SD / SDXL. `CanvasLogic.route`: the non-SD ones expand the frame's picture part outwards (`edit_words` + `outpaint` pads, the same as ↔ Expand; `canvas_fill.inner` gives the part and pads, `ragged` when an empty corner sits inside it), edit an all-picture frame (Edit with words, Klein or H3) or make a new picture for an empty board. Tests: test_canvas.py.

- 🎬 Video: 🏁 End on this picture (`last`: H3's FL2VA last keyframe; with 🖼 Start, the clip goes from one to the other); ⭐ Star of the video renamed ⭐ Reference; a Reference can't be combined with start/end pictures (`REF_OR_FRAMES`, the page clears the other kind); Enlarge 2× on by default.

- 🎬 Video: 🖼 Start from this picture sets the Size to the picture's shape by itself (`VideoLogic.matchSize`: the nearest shape; of those the biggest not bigger than the size picked, else the smallest; only sizes that fit the Mac), with a ✓ note. Test: `test_start_picture_picks_its_own_size`.

- 🎓 Train extras (ideas from [ZenTrainer](https://github.com/Nynxz/ZenTrainer), MIT; no code from it): ⏯ `trainer.CONTROL` / `train_control` (💾 Save now → `<name>-stepN` + `train_checkpoint` event; learning speed ¼–4× by scaling LambdaLR's `base_lrs`, SD 1.5 / SDXL / ERNIE loops via `_control_step`); fast engine: checkpoints copied out of mflux's zips as `<name>-stepN` when Save every is set or on Save now (`mlx_train._export_new` / `export_step`), listed in the result's `checkpoints`. 📸 See it learn (same prompt + seed per saved step, a ←/→ strip). 🎯 `lora_likeness` (ArcFace identities via `face_id.identity`; `likeness.score` maps cosine 0.15→0, 0.65→100). 📋 Your recipes (saved settings by name). UI check covers the live, See-it-learn and H3 sheet screens. Tests: `test_train_extras.py`.

- 📋 H3 sheet designer (Image to image → 📷 Camera angle → Make): the [H3 Character Sheet Designer](https://github.com/ukr8b3g-cmyk/H3-Character-Sheet-Designer)'s prompt builder (MIT, vendored unchanged in `backend/vendor/h3_character_sheet/`, without its non-MIT artwork and its PyTorch ComfyUI nodes; prompt-only mode, no Layout Image guide) via `backend/charsheet.py` (`plan`: Standard 5 / Basic 4 / Turnaround 3 / Head 6 / Expressions 6 / All 13, 10 styles, your prompt appended; the designer's shape at ~2 MP under 12 GB, 4 MP above, or its full size) and `charsheet_plan`; drawn by `generate` with MiniMax-H3-Image, your picture as <Picture 1>. Credited in THIRD_PARTY_NOTICES and Settings → Licences. Tests: `test_charsheet.py`.

- ⏳ `runJob`: when the engine sends nothing for 25 s after a job is sent (`_heardAt`, set by every engine event), `engineQuiet` shows a note in the status line, and in the Chain for its jobs (still starting / a busy or sleeping drive / Restart engine). Chain: a dropped picture is probed with `comfy_chain {probe: true}` → `{found: false}` for a plain picture (no ValueError traceback in the log). Tests: `test_a_job_the_engine_never_answers_says_so`, `test_plain_picture_probe_answers_without_an_error`, `test_picture_dropped_on_a_picture_step_fills_it`.

- 🎬 Video tab: 🎯 Best motion (original MiniMax-H3, 8 steps + turbo LoRA, 4-bit copy) or ⚡ Fast draft (H3-Tiny few-step, 6 steps, no LoRA; downloaded with only the two decoders, `hve.download(only_decoders=True)`, then `h3_tiny.make_four`). ⭐ Star of the video (`refs`, Ref2VA; "The subject of <Picture 1> is the star of this clip." is put in front when the description doesn't name Picture 1: `hve.star_prompt`) or 🖼 Start from this picture (`first`, FL2VA keyframe), one or the other; Choose… or drop on the slot. 🔍 Enlarge 2× after (`hve._enlarge`: h3_video_upscale.py with Real-ESRGAN x2plus in the fast engine's Python; the poster is enlarged too). Library records keep quality / enlarge / refs / first / made size; ↺ Use again restores them. Time estimate recalibrated to the 4-bit copy on the Mac's drive (8 GB M1: 0.85) plus Fast, Enlarge and picture terms. New Photo sizes 480×320, 672×448, 320×480, 448×672 (3:2 and 2:3, for 🖼 Start from this picture). Tests: `test_video_choices_reach_the_worker`, `test_video_tab_sizes_and_estimates`.

- 🎬 Labs: "Make H3 picture video.command" makes the bear clip small (480x320) and enlarges it 2x with Real-ESRGAN x2plus (the most natural fur of the three upscalers tried on the bear; general x4v3 painted it, 4xNomos8kSC was softest).

- 🎬 Labs: "Compare H3 original video.command" reuses the H3-Tiny puppy test's prompt embedding (same prompt and text reader; the text file is now on the slow external drive) and warns when the 4-bit copy had to go on the external drive.

- 🎬 Labs: `h3_video_upscale.py` names its output by upscaler (video_2x_<id>.mp4 for all but the default). "Try other upscalers on the bear.command": the small bear clip enlarged with 4xNomos8kSC and Real-ESRGAN x2plus, to compare with general x4v3 (which smoothed the fur). First result: 480x320 then 2x took 52 min against 81 min at 672x448 (video model 44 min vs 72; upscale 27 s).

- 🧠 Bigger picture reader for 16 GB+ Macs: Inkling 2 Mini (thinkingmachines, Apache-2.0), community MLX builds by VisualInference pinned by revision: 2-bit (~10.4 GB) under 32 GB, 4-bit (~16.5 GB) from 32 GB (`vlm.BIG`, `big_variant`). Its own environment `venv-vlm-inkling` with `mlx-vlm==0.8.2` (Inkling support landed after 0.7.4; Qwen's `venv-vlm` stays on 0.7.4). Picked in Settings → Options → 🧠 Pictures are read by (`reader_status` / `reader_set`, saved in `picture_reader.json`; falls back to Qwen on smaller Macs). Describe, ✨ Enhance on Automatic and layout planning use the chosen reader (`vlm.label()`, `vlm.ready()`); the image model is freed first under 48 GB (`vlm.needs_room`). The worker passes `reasoning_effort="none"` and `prefill_step_size=256`. Untested on a 16 GB+ Mac yet. Tests: `test_bigger_reader_is_picked_by_memory_and_choice`, `test_worker_passes_the_readers_own_options`.

- 🎬 Labs: make a video small and enlarge it after. `backend/h3_video_upscale.py` puts every frame of a clip's video.mp4 through a Real-ESRGAN upscaler (default realesr-general-x4v3, the ⏩ Instant one; no prompt, so no new subjects) and writes video_2x.mp4. "Make H3-Tiny bear video small + upscale.command": the bear at 480x320 (half the area of 672x448), reusing the first run's prompt and picture stages, then 2x to 960x640. Tests: `test_h3_video_upscale.py`.

- ⚡ SDXL Base 1.0 · 8-bit (and Quantize copies) on MLX again: newer diffusers/SDNQ saves keep `quantization_config` inside `unet/config.json` instead of `unet/quantization_config.json`, so `sdxl_mlx._folder_parts` handed the int8 UNet over as plain weights and `ops.Weights` failed ("[quantize] Only real floating types can be quantized but w has type int8"), falling back to PyTorch. Both places are read now; the worker also unpacks int8 + `.scale` pairs from a plain UNet folder. Test: `test_where_the_weights_come_from`.

- 🔗 Chain: ✏️ Edit with words takes extra pictures (`n.pics`, ports `p2`–`p4`, ＋ / － picture buttons; they go to the edit as `refs`, Picture 2–4, the picture into In is Picture 1). New template 🐈 "Your character, a pose, a new style" (`posestyle`): a pose picture and a "who" picture into Klein's edit, then Enhance & upscale; Picture steps can carry a name in their title. UI smoke check covers it. Test: `test_edit_takes_extra_pictures`.

- ✨ Enhance & upscale no longer adds extra copies of the subject (extra cats, faces in the background): when the picture is redrawn in several tiles (`engine.enhance_tiled`, finegrain's tokens-per-tile budget), each tile gets quality words only, not the picture's prompt ("a tabby cat…" in every tile drew a cat in every tile). One-tile pictures still reuse their prompt. Test: `test_enhance_tiles.py`.

- 🔗 Chain: the live preview of a step's job shows in that step (`flowLive`, `jobIsChain`), never in Create; Chain jobs are left out of Create's and Image to image's queue lists ("+n in … / Chain"); a Chain's Enhance job is named by its file in the queue ("Enhance & upscale · cat_1.png", was "image #None"). 🔄 Redraw's tip warns that above about 70% the pose and layout can change (65–70%, or ✏️ Edit with words keeps the pose). Tests: `test_chain_step_shows_its_own_live_preview`, `test_enhance_from_a_chain_is_named_by_its_file`.

- ⏱ Time left when work reports every few steps (a file conversion reports every 16 parts): each report's time is divided by how many steps it moved (`onProgress`), and between reports the clock counts in that rhythm (`genLeft`), so a 3-minute conversion no longer shows "37 min left". Test: `test_steps_reported_in_jumps_are_timed_one_by_one`.

- ⏱ A one-time conversion before a picture (your own MOSS-Image file into MOSS-Image's format) now shows as "Converting <file> (one time) · part 65/462 · … left for this, then the picture" instead of "step 65/462" (progress events carry `phase` / `label`); its pace isn't learned as the model's drawing speed, and the time left starts again when the drawing starts.

- 🔗 Chain: every job a step starts carries `from_chain`, so it belongs to Chain wherever you are (`jobTab` "flow"); its pictures no longer also land in Image to image's preview (they're on the steps and in the Library). 🔄 Redraw shows a 💡 tip (`FlowLogic.redrawTip`): an instruction-style prompt ("turn this … into …") gets "describe the result, or use ✏️ Edit with words"; a style prompt under 70% change gets "try 70–85%". Test: `test_chain_jobs_are_tagged_and_redraw_tips`.

- 🐻 Video tests with a colour photo: `Make H3 picture video.command` now animates the bear (first frame, original model, 5 s at 672×448), and `Make H3-Tiny bear video.command` uses it as <Picture 1> (H3-Tiny, 5 s at 672×448): he gets up from the rock and walks to a pond to drink.

- 🔗 Chain: ▶ Run chain is dimmed while a step still needs something, and its tooltip says which step and what (`flowBlocked`); the bar's help line says where Run chain is. 🦴 guide / 🖼 reference toggles show only on SD 1.5 / SDXL steps (`flowSDStep`; still shown while switched on, to switch off), and a guide or reference on another model says first that it needs an SD model, instead of asking for a guide cable. Test: `test_guide_on_a_model_that_cannot_use_it_says_so_first`.

- 🔗 Chain: a picture dropped from Finder onto a 🖼 Picture step becomes that step's picture (`flowDrop` looks for the step under the drop); before, it always added a new Picture step. The step says "or drop a picture here" while it's empty. Test: `test_picture_dropped_on_a_picture_step_fills_it`.

- 🏠 Home: the Image to image card's "after" picture is now the white-blazer outfit change (assets/home/i2i_after.jpg), the same character, pose and street as the "before".

- 🖼 Video from your picture (FL2VA first frame, test only, not in the app yet): `h3_video.positions(..., anchors=)` places keyframes on the clip's own grid at the first (or last) frame's time without moving the clock (diffusers' build_packed_sequence); `fit_keyframe` stretches the picture onto the canvas (LANCZOS); `encode_references(exact=True)` encodes it at the clip's size; the worker takes `first` / `last` in request.json (the same "<Picture i>: " vision presentation, the same t = 0.999 hold). `h3_video_test.py` takes a first-frame picture; `Make H3 picture video.command` (your cat, cropped, with the original model's 4-bit copy and turbo LoRA); `Compare H3 original video.command` (the motion comparison). Tests: keyframe layout against a re-typed diffusers packing, the canvas stretch.

- 🐱 Video reference pictures (Ref2VA, test only, not in the app yet): `h3_video.encode_prompt_refs` (each picture as "<Picture i>: " plus its Qwen3-VL vision block through MiniMax-H3-Image's reader, h3-image-mlx's vision.py, then the prompt; hidden state after layer 50; per-row tags), `encode_references` (the video VAE's encoder, identical to MiniMax-H3-Image's, via h3-image-mlx's ref_vae), and `denoise(refs=, tags=)`: `[text | references | audio | video]`, references noised to t = 0.999 and held there with their own modulation row (few-step: r = t), positions and segments per diffusers' build_ref2va_packed_sequence (`positions(..., refs)`, `segments`). Worker stage `refs`; `h3_video_test.py` takes comma-separated reference pictures. `Make H3-Tiny cat video.command`: the cat in the puppy's meadow. Tests: layout against a re-typed diffusers packing, segments, labels.

- ⚡ H3-Tiny video test (not in the app yet): `h3_video.denoise` reads the block count from the file (`block_names`: 50 in MiniMax-H3, 42 in H3-Tiny) and H3-Tiny's few-step files (`is_fewstep`: each step's modulation from its time t and endpoint r, `emb(t) + emb_r(r − t)` through the rank-8 AdaLN factors, `fewstep_times` / `fewstep_acts` / `adaln_mods`, after fuyi25/minimax-h3-tiny's ComfyUI loader, Apache-2.0; no LoRA). `backend/h3_tiny.py` finds the few-step INT8 file in H3-Tiny/MiniMax-H3-Tiny-ComfyUI from the Hugging Face listing, pins its revision and size (`h3-tiny/file.json`), downloads it resumably after the MiniMax H3 licence is accepted, and makes its 4-bit copy. `Make H3-Tiny test video.command`: download, 4-bit copy, then the same 2 s 480×480 clip (same prompt and seed) at 6 steps. `h3_video_test.py` takes `none` for the LoRA. Tests: `tests/test_h3_tiny.py` (block count, endpoints, the few-step embedding matches the curve H3-Tiny's converter tabulates, dense and low-rank AdaLN agree, file pick, pinned resumable licence-gated download, where the 4-bit copy goes).

- 🪶 FLUX.2 Klein 9B on 8 GB Macs (`low_memory_min_ram_gb: 8`): `mlx_worker` builds it without its Qwen3-8B text reader (`_flux2_without_reader`, mflux 0.24's no-text-encoder weight list) when RAM < 14 GB, reads each new prompt with the reader on its own with the picture model out of memory (`_flux2_read_prompt` into the FLUX.2 prompt cache), then reloads the picture model; the prompt cache now survives a reload of the same model and variant. 8 GB Macs only use 9B when it's picked (Ultra-detail no longer switches to it there). Test: `test_flux2_split`.

- 🔗 Chain, ComfyUI-style: 📚 14 templates (`FlowLogic.TEMPLATES`, each picking the best-fitting installed models); typed ports (`FlowLogic.ports`: picture · words · selection; Make's In takes words; 🦴 guide = ControlNet `control` + `control_image`, 🖼 reference = `ip_adapter`, both SD 1.5 / SDXL; one cable per input; `order` waits for every input); new steps 🎭 Face detail (`face_detailer` on a 5% redraw), 🎯 Select (`find_words` → the next Edit with words / Redraw gets `mask`), ↔ Expand (`edit_words` outpaint), 💡 Relight, 📝 Describe (`interrogate` → the next prompt), 📋 Prompt list (the chain runs once per line); per-step LoRAs (also filled from a ComfyUI workflow); ＋ 🧩 Tiled upscale on the bar; the add buttons grouped Start · Change · Finish; `FlowLogic.need` says what a step lacks before ▶ Run.

- 🔗 Chain: 🔍 Hi-res fix step (`hires`: the picture enlarged ×1.5 / ×2 via `FlowLogic.hiresSize`, long side ≤ 2048, SD 1.5 ≤ 1536, then a light redraw at that size with any model that can redraw) and one-click ＋ 🙂 Face fix / ＋ ⬆ Upscale on the bar (`FlowLogic.QUICK`, Tool steps with their tool chosen); Tool steps are titled by their tool; a ComfyUI latent-upscale hires fix imports as a Hi-res fix step with its scale (`comfy_chain`).

- ⚡ Video speed-up: a 4-bit copy of the video model (`h3_video_engine.make_four`, h3_worker's ConvRot→MLX 4-bit, 12.5 GB instead of 21) and a copy of the turbo LoRA, on this Mac's drive when it keeps 8 GB free after (else beside the downloads), made once before the first clip; `h3_video.denoise` reads it through `h3_worker.patch()`. Each step reads the whole model: from the external drive that was 6 of a step's 10 minutes on an 8 GB M1. `Make H3 test video fast.command` makes the copy and times the same clip.

- 🎬 Video tab (`video.js`, `h3_video_engine.py`, `engine.make_video`, job `make_video`, quick `video_status`): MiniMax-H3 text-to-video with sound in the app. Licence card (MiniMax H3 Community License, `h3-video-licence.json`), one-time ~28.7 GB download with the first clip (resumable, `h3_engine._fetch`), sizes 480–1344 and lengths 2–15 s limited by this Mac's memory (`VideoLogic.fits`), a time estimate from the 8 GB M1 measurements that learns from each clip, the clip in the queue (Stop and the memory guard through `h3_engine._run`), saved as a Library record of kind `video` (poster .png; settings.video .mp4 and settings.audio .wav, played together), the Library viewer plays it. How to → Video, What's new, licences list.

- 🎬 MiniMax-H3 video, first full pipeline (test only, not in the app yet): `backend/h3_video.py` (prompt through the 32B reader to layer 50; the video model streamed block by block with h3-image-mlx's loop, video and audio on their own shift-12 / shift-3 schedules, 8-step turbo LoRA; decoders), `vendor/h3_video_mlx` (PipeNetwork/minimax-h3-mlx's audio decoder, Apache-2.0; its video decoder re-ordered to read each of the 36 blocks once for every tile and chunk, so it fits an 8 GB Mac), `h3_video_worker.py` (one stage per process), `h3_video_test.py` + `Make H3 test video.command`. Plato's Key worker: stops at the last layer it needs.

- 🎬 MiniMax-H3 video, groundwork (not in the app yet): `Download H3 video.command` (FL2VA pruned INT8, video and audio decoders, 8-step turbo LoRA, about 29 GB, to the external drive) and `Time H3 video.command` / `backend/h3_video_bench.py` (one of the 50 blocks timed on a full packed text | audio | video sequence, ×50 = one step; positions checked against PipeNetwork/minimax-h3-mlx's packing).

- 🏠 Home: new card pictures. Create shows a finished picture (assets/home/create_mummy.jpg); Image to image shows a before / after split of an outfit change (the line slides when you point at the card). Card pictures now live under assets/ with an optional focus point (`pos`).

- 🔗 Chain → 📂 Open / drop a ComfyUI workflow (`comfy_chain.py`: API and saved formats, reroutes, LoRA chains, SamplerCustomAdvanced guider/noise/scheduler parts, LatentUpscale hires fix, VAEEncode img2img, KSamplerAdvanced refiner start step, LoadImage; upscale / FaceDetailer / rembg-type nodes → Tool steps; use-everywhere prompts through `settings_import`; a PNG's embedded workflow). The frontend lays the steps out by depth, picks your model with the same name or the same kind, and moves size / seed / negative into Create.

- 🧪 Labs → Plato's Key test (`platos_key.py`: Procrustes rotation + global scale from running sums, and a ridge linear map as the yardstick; `h3_platos_worker.py`: Qwen3 / Qwen3-VL hidden states streamed one layer at a time with a whole chunk of prompts per layer, checked against h3-image-mlx's own `encode` first; `labs_platos.py`: Qwen3-VL-4B-Instruct download (Apache-2.0, language part merged into one file), 1,500 seeded prompts, best layer per map on held-out prompts, the 32B reader's first-token states kept by id, 8 held-out test prompts drawn three ways with one seed at 768², a contact sheet in the Library and report.json). `h3_engine.picture(embedding=…)` draws from a ready embedding (no reader stage, no cache write).

- 🔗 Chain tab (`flow.js`, a Vue mixin): node canvas with Picture / Make / Redraw / Edit with words / Tool steps, cables (SVG), branches, no loops, run in dependency order; `FlowLogic.caps` decides which models each step lists (make: not inpaint; redraw: SD 1.5 / SDXL / Anima on torch or the fast engine's Z-Image, ERNIE, FLUX, Qwen-Image 2.1, Krea 2; edit: FLUX.2 Klein 4B/9B, FLUX 3 Klein, MiniMax-H3). Saved in localStorage. Image to image's Model chain card now opens its steps there. ComfyUI-style canvas: wheel zoom around the pointer, background drag to pan, double-click / cable dropped on the canvas → searchable add-step menu (connected), Delete / ⌘↵ / Esc, ⏸ bypass, ♻ re-use of steps whose signature (`flowSig`: settings, Create's prompt/size/seed when used, Tools settings, incoming signature) is unchanged, ↻ to redo one, ⤓ Save / 📂 Open as `protoart_chain` .json (unknown types, dangling cables and loops dropped on open), pictures dropped on the canvas become Picture steps.
- 🏠 Home tab: cards with the app's own example pictures and this session's latest pictures; `opts.start_home` (Settings → Options) chooses Home or Create at start.
- 📄 Prompts from a PDF (`pdf_prompts.py`; pypdf, BSD, installed into `~/.protoartstudio/pylib` on first use): "Prompt:"/"Negative prompt:" lines, numbered/bulleted lists, quoted prompts, prompt-like paragraphs → 📋 prompt list; drop on Create's prompt box, Tools, Image → Prompt, or pick in 📋 List / 📂 From file.
- ★ Z-Image size presets: 1536 × 1536 with 9 steps / guidance 4 (presets can carry steps and guidance now), 768 × 1344 and 1344 × 768.
- Civitai: the recommended LoRA strength (`settings.strength`, or "strength 0.8" / "weight 0.6–0.8" in the description) is saved in `.civitai.info` and used when the LoRA is added (unless you saved your own weight); a file already in the folder is reused, not an error.
- LoRAs: `loras.structure_family` tells ERNIE-Image (`mlp.gate_proj/linear_fc2`, `self_attention`) from Z-Image (`attention.to_q`, `feed_forward.w1`, refiners); the fast engine refuses a mismatched LoRA with a clear message. `lora_fix.py`: a file with the same layers under two naming styles gets a cached copy with each layer once (fixes mflux's "both map to"). LoRAs trained in the app (`beestudio_family`) keep their type over their folder's type; Use it in Create explains when the LoRA can't be listed.
- Queue: ≡ drag handles instead of ▲ / ▼. Tools and Models: collapse all / expand all; Models → Add from link starts folded; Fix a type rows are a two-column grid (no gap with long names).

- 🔤 Fill a shape: full-frame illusion patterns drawn on the canvas (spiral, bold spiral, rings, checker 2/4/5/8, QR-style, nested corners) and ↻ Rotate / ⇋ / ⇵ Flip for every ready shape (`shp.rot`, `shp.flipH`, `shp.flipV`); checked in a real browser canvas.
- ✨ More Enhance writers (`zengineer.MODELS`, now with per-model sizes and minimum memory): Qwen3.5 9B Defiant Fable (16 GB+; DavidAU's original, pinned, shrunk to 4-bit MLX on set-up, the full-size download deleted) and Qwen3.6 27B Fable Fusion (32 GB+; a ready 4-bit MLX copy, pinned), both Apache-2.0; general writers get the built-in writer's brief for the model (`system=pe.SYSTEM[style]`). 🦙 Ollama (`ollama_writer.py`): the models pulled in Ollama on this Mac (127.0.0.1 only) are listed as writers. GGUF files run in Ollama; the app's own writers stay MLX.
- ✨ Enhance for MiniMax-H3 Image: its own style (plain sentences, visible text verbatim in its language, detail matched to the request; after the H3 Prompt Writer's H3 Image brief, MIT).
- 🧩 Single-file MOSS-Image checkpoints (ComfyUI's format, fp8 with scale_weight / weight_scale, fused or separate q/k/v): recognised (before SD 1.5: they use "model.diffusion_model." too), listed as MOSS-Image models, allowed from Civitai, converted once on first use (`moss_ckpt.py` reads one tensor at a time from a memory map; `moss_worker.convert` re-stores each layer like the MOSS-Image copy on this Mac, 8-bit or the 8 GB mix, saves in ~1 GB parts, checks by loading strictly, links MOSS-Image's prompt reader, tokenizer, scheduler and decoder). "Turbo" files start at 8 steps / CFG 1. Tested end to end on a tiny MOSS-shaped fp8 checkpoint with a numpy stand-in for MLX.
- ⚠ Negative prompt check (`NegativePrompt.clashes`): style words the prompt asks for (left in the negative from an earlier prompt) and Pony's score_ words on other models, shown under the negative box with a Fix.
- ✨ Enhance for Z-Image: its own style (6-part order, 50–60 words, positive constraints, no weights; `zimage_tidy` enforces the rules on any writer's answer); the negative box says Z-Image Turbo doesn't use it.
- 🔍 The picture viewer zooms with the mouse wheel (and pinch), drags when zoomed, double-click / Fit / 1:1, and starts at Fit per picture.
- 📂 From file… in Create → Saved and Image to image's 📒 My prompts (`promptFromText`: settings .json, settings list, prompt list, .txt).

## 1.6.37

- ▶ Run every look on one photo: a ✕ Deselect button (shown while a look is picked) un-picks it, as clicking its tile again does.
- Fix: the 📚 Library picker's tiles overlapped in a big Library (square tiles in a grid squeezed into the window: its rows shrank under them). Fixed 132 px rows; the UI smoke check now opens it with 60 pictures and fails if any tiles overlap.
- The picked 🎭 Transform look shows a faint yellow zigzag over its thumbnail (`.tf-tile.on::after`): the border alone was hard to see.
- The picture boxes (👗 Change outfit's boxes, More pictures) show the whole picture (`object-fit: contain`) instead of cropping a full-length character to its middle.

## 1.6.36

- ⚡ MOSS-Image's light prompt reader (Create, a tick under MOSS-Image): `moss_light.LightReader` reads the prompt with Qwen3.5-2B (Apache-2.0, 4-bit, moss_image_mlx's reference Qwen3.5 layers) and maps its last hidden states to Qwen3.5-9B's with a Plato's Key (`nynxz/PlatoKeys` moss_image ridge key: `(x − mu_x)·Wᵀ + mu_y`; ComfyUI-PlatoKeys by Nynxz, Apache-2.0; Hazy Research's closed-form map). The worker swaps it in for the 9B (`_load_text_encoder`), with its own prompt cache, and doesn't read it in pieces on 8 GB Macs. Off by default (close to, not the same as, the 9B). `Check light prompt reader.command` (`check_moss_light.py`) compares the two on this Mac.
- 🌾 Steppe 2× upscaler on the fast engine (`steppe_mlx.py`): an MLX port of TensorForger's Steppe-Flux.2 network (MIT; `vendor/steppe` is their PyTorch code, unchanged, used as the reference by `check_steppe.py` / `Check Steppe.command`). The worker's `steppe` command encodes the picture with the FLUX.2 VAE (the loaded FLUX.2 Klein / FLUX 3 model's, or only the VAE of one on this Mac: `_flux2_vae_only`), normalizes it (`normalize_latents`), runs the 1-step student once per doubling and decodes in strips. `engine.steppe_upscale` (job `steppe_upscale`, Tools → Tiled upscale → 🌾 Steppe, 2× / 4×), capped by `steppe_limit_px` (4.2 MP on 8 GB Macs). Matched an NCHW transcription of the reference to 1e-6 on random weights; the Mac check compares with the real weights.
- 📐 The size that fits (plan step 3): `memory.fits_px` learns from `logs/speed.jsonl` the biggest size a model drew on this Mac without swapping (500 MB+ swapped = too big), else 1.1 MP (Create) / 0.6 MP (Edit with words) under 12 GB. FLUX.2 Klein / FLUX 3 pictures bigger than that are drawn (or edited) at half the size and doubled by Steppe (`drawn_at` in the settings; `drawn_size` tells the ⏱ report the size really drawn). Off with ⚡ Fast mode (`fit_memory: false`), and when Steppe isn't on the Mac and it's offline.
- 🧠 `memory.make_room` (plan step 2): before a Tools job on a Mac under 24 GB, when free memory is under what the job needs (`NEEDS`), the fast engines stop (biggest first), then the Create image model for jobs that never use it; the ⏱ report lists what was stopped.
- Edit with words tells the ⏱ report its own model (`job_model`).
- ⏱ Said before it starts (plan step 5): Create shows how long a picture of this model at about this size took on this Mac (`jobclock.estimate`: the middle of the last 5 similar jobs in `speed.jsonl`, the `estimate` command), and marks it when memory ran out on most of them.
- ✂️ Smart cut-out (AlphaAnything, Apache-2.0, on FLUX.2 Klein 9B; Macs with 16 GB+): a Cut out finder (`alphaanything`, also for Split into layers and everything that uses the cut-out matte) that cuts out what you describe, keeping see-through parts. `engine.alpha_anything` downloads WLuLi/AlphaAnything's image-to-RGBA bundle, loads Klein 9B's edit variant with its LoRA (weight from `alpha_mlx.lora_scale`, matching their loader's alpha / rank), and asks for the picture at ~1 MP with their extraction prompt; the worker keeps the final latents (`call_after_loop`) and decodes them through `alpha_mlx.decode_rgba`: mflux's block decoder in strips, with the alpha branch (`AlphaBranch`, an MLX port of their BlockTriangularAlphaDecoder: LoCon injections from each decoder block, a cross-attention at the bottleneck, learned upsampling, the Endpoint-Aware score head → sin²) reading each block. Matched an NCHW transcription of their code to 2e-6 on random weights. Hidden below 16 GB (a note says why); never in the side lane.
- 📋 One table of what the fast engine can do (plan step 4, `capabilities.py`): `SD_FAST` lists each reason an SD 1.5 / SDXL picture goes to PyTorch (id, words, test on flags). The engine builds the flags from what it prepared (`capabilities.sd_used` → `sdxl_mlx.why_not`); Create's 🔥 / 🐌 line asks the new `fast_check` command (`quick_flags` from the request alone, debounced on form changes) instead of keeping its own copy, and keeps its 🔥 fix buttons by id.

- ⏱ Where the time went (`jobclock.py`): every picture job (Create, Edit with words, Tools…) is timed by part: loading (`Engine.load`, the fast engine's `load` requests), drawing (from the progress events: seconds a step, the untimed first step of each run guessed at the same pace), the rest; macOS's swap-outs during the job (`vm_stat`), the fast engine's peak GPU memory (`peak_gb` on the workers' `done`), the engine and, for 🐌, why (`job_engine` carries `why_not`'s reason). The backend sends `job_report` at the end and keeps a line per job in `logs/speed.jsonl` (the newest 2000; nothing leaves the Mac). Picture info gains a **Time** row (`speed_report` by picture); when memory ran out (500 MB+ moved to disk) the status line says so and what helps.
- ♻️ Step reuse on the fast engine (FLUX 3, FLUX.2 base, Qwen-Image 2.1, FIBO 2; runs of 10 steps or more): as mflux's own `StepCache` (TeaCache-style), a planned quarter of the steps reuse the model's last answer (after guidance) and the sampler still takes its normal step. `mlx_worker.reuse_steps` spreads them evenly, never two in a row, never in the first or last tenth; FLUX.2 / FLUX 3 get it by wrapping the model's `_predict` (`_reusing_predict`), the others through mflux's `step_cache_ratio`. On by default (`engine.step_reuse`, 0.25; Create and Edit with words); switching ⚡ Fast mode off sends `step_reuse: false` (the Create row `stepReuseOk` for these models). FLUX 3 Klein's 16 steps run the model 12 times. Recorded in the picture's settings. 4-step models reuse nothing.
- mflux models in low-memory mode (8 GB Macs): the VAE encodes and decodes in tiles (`_vae_tiles`: mflux's `TilingConfig`, as its own `--low-ram` sets) where the VAE allows it (`may_tile_implicitly`). The FLUX.2 VAE (FLUX.2 Klein, FLUX 3) opts out, as tiles shift its colours; mflux already decodes it in bf16 row strips (`DECODE_LOW_MEMORY`), and FLUX 3 edits keep references at 640 px under 12 GB (`_edit_fit`), which is what stopped the 8.4 GB `[metal::malloc]` error.
- 👤 Face detailer on the fast engine (SD 1.5 / SDXL / Pony): `_face_detail_mlx` finds the same faces and makes the same crops, masks, strength and steps as `_face_detail`, and each crop is redrawn as a masked redraw by the worker (the new inpaint path), then pasted back with its soft mask; it's no longer a reason for 🐌.
- 📥 Add from link / settings from a ComfyUI workflow: workflows made with cg-use-everywhere (its nodes send to every matching input with no wires) import properly. Its nodes aren't listed as missing custom nodes (`settings_import.UE_NODES`), and a saved workflow's positive / negative prompt now comes from where each prompt box is plugged in: the sampler's own positive / negative input, a Prompts Everywhere's +ve / -ve, or version 7's per-node `input_regex`, before the old guess from the box's title. A prompt typed in a string node plugged into the text box is read too, and Seed Everywhere gives the seed.
- 🔁 Face swap extras (`faceswap.py`; FaceFusion's models from Hugging Face on first use, run by this app's own code from their published inputs and outputs): **Keep what's in front of the face** (XSeg occlusion mask on the aligned face, on by default), **Only the face itself** (BiSeNet face parser: skin, brows, eyes, glasses, nose, mouth, lips), **Likeness** slider (FaceFusion's face swapper weight: 0.5 as the model makes it, the identity mixed toward or away from the person already there) and **Keep their expression** (LivePortrait: the swapped face redrawn with its keypoints moved toward the original's expression). Masks combine with the soft square edge; an extra that fails is skipped (named in the picture's details) and the swap still finishes.
- 📥 Add from link: a repository that's a program of its own (run.py / requirements.txt / package.json…, like roop) now says so plainly instead of “nothing to install”, and points at the app's own tool when it does the same thing (`link_import.standalone_note`, `BUILT_IN`: face swap, upscaling and face fixing, cut-outs, removing things; whole-word matches).
- 👤 Keep the face (IP-Adapter FaceID Plus v2, SD 1.5; Style transfer → Made with → 👤 Keep the face on Macs under 16 GB) on the fast engine: `face_id.mlx_file` keeps h94's .bin once as .safetensors; the identity (zeros on the negative side) and the lined-up face's CLIP features (`_ip_embeds`, Plus) go to `IPAdapter.tokens` (diffusers' IPAdapterFaceIDPlusImageProjection with Plus v2's shortcut); `UNet.set_ip` takes several adapters (the style picture's, then the face's, each at its own strength, as `set_ip_adapter_scale([style, face])`). On once the image prompt check has passed; `check_fast_ipadapter.py` now also compares a whole SD 1.5 step with FaceID. InstantID (SDXL, 16 GB+ Macs) still uses PyTorch. FaceID's file also holds a LoRA for every attention layer (`ip_adapter.<n>.to_q/k/v/out_lora`, numbered over self- and cross-attention: `attn_names`), which diffusers applies at weight 1: the worker adds it to the UNet's LoRAs (`set_loras(extra=)`) while FaceID is in use.
- 💾 Fast engine, a checkpoint on an external drive (/Volumes/…): the parts it reads are kept on this Mac after the first load, in half precision, in the quantized folder (`load_msg` `local_copy`, worker `_load_from`; one copy per set of parts read, made only with 10 GB to spare, an earlier version of the same file replaced). Later loads read the copy instead of the drive.
- 🖌 Inpaint and ↔ Expand with SD 1.5 / SDXL / Pony models on the fast engine: as diffusers' inpaint pipelines do with an ordinary (4-channel) UNet, the mask is made 0 / 1 at the picture's size and taken every 8th pixel; after each step the unpainted part is put back as the picture noised to the next step's level (the plain picture after the last), with `sampling.sample` / `lcm_sample` callbacks able to hand back a changed x; a full redraw (Expand, strength 1) starts from pure noise. The result gets the same colour match and composite as with PyTorch, and is filed as inpaint / outpaint. Inpainting models (9-channel) and Only the painted part still use PyTorch.
- 🖼 Instant look (IP-Adapter: basic, Plus and Plus Face; SD 1.5 and SDXL / Pony) on the fast engine: `engine._ip_embeds` makes the picture's CLIP ViT-H embeddings once in PyTorch (diffusers' encode_image: image_embeds, or the second-to-last hidden states with an all-zero picture for the negative side), cached by picture; `mlx_sd/ip_adapter.py` reads h94's files (ImageProjection / the Plus Resampler, `ip_adapter.<2n+1>` per cross-attention layer in diffusers' down / up / mid order) and `UNet.set_ip` adds scale × attention over the image tokens to each cross-attention (InstantStyle's style-only / layout-only layers as `ip_scale`). Used once `Check fast image prompt.command` (`backend/check_fast_ipadapter.py`: embeddings, SD 1.5 / SDXL tokens and a whole SD 1.5 step against diffusers) has matched on this Mac (`fast_ip_ok.json`; `PROTOART_FAST_IP=1` skips that); `system_info.fast_ip` tells Create's 🔥 / 🐌 line.
- ⚡ Fast mode on by default for SD 1.5 / SDXL / Pony / Illustrious models (`fastDefault`, saved as `protoart.fastDefault`): on when the app opens and whenever you pick such a model, until you switch it off yourself (that choice sticks); your saved model defaults keep their size and CLIP skip but not steps / CFG / sampler while it's on.
- 🔥 / 🐌 in both queues: the engine says which engine made a job's picture (`job_engine` events: `MlxEngine.request` → mlx, `Engine.load` of a PyTorch model → torch); a waiting Create job shows what it's expected to use. The line above Generate uses 🔥 / 🐌 too.
- Fix: a ▶ Run every look (or any run of edits) that queued its next look after you moved to Create showed that job in Create's queue. `call()` files `edit_words` / `heal` / `peel` with a picture under Image to image (Tools with `from_tools`), whatever tab is open when it's queued.
- 📚 Pick from the Library: every picture box of the ✨ Edit with words looks (👗 Change outfit's person, top, trousers, shoes, accessory, whole outfit, and the other looks' boxes) has a 📚 button opening a Library picker (`libPicker`: search, pages of 60, the whole picture in each tile). The UI smoke check opens it.
- Library: the square tiles show the whole picture (`object-fit: contain`): tall full-length characters were cropped to their middle.
- Fix: Tools → ✨ Enhance / 🙂 Restore faces on a see-through picture (a ✂ cut-out) came out on white: `postprocess` now uses `split_alpha` / `put_alpha` (not for depth maps).
- Fix: an edit saved in ✏️ PhotoCraft (or another editor) of the picture open in Tools now becomes the picture there (`adoptEdits`: the new Library record whose parent is Tools' picture, or edited from its file); Enhance and the other tools used the original.
- Fix: Tools' Split view sat at the left of its box with the rest empty: the stage shares `.cmp-split`'s class name (inline-block); `.cmp-stage.cmp-split` is a full-width, centred flex box again.
- Fix: ✂ Split a character sheet's 📂 Show in Finder ran out of its panel: the button row wraps.
- Fix: FLUX.2 Klein's photo edit (Image to image) stopped with "Flux2KleinEdit._predict() missing 1 required positional argument: 'transformer'": ♻️ step reuse wrapped the class's `_predict`, a static method in text-to-picture but a normal method in the edit model. `mlx_worker.install_reuse` now wraps the model's own (bound) `_predict`, once.
- Fix: 🧩 Tiled upscale (Z-Image, SD model) and 🌾 Steppe on a see-through picture (✂ cut-outs): the colour hidden under the transparent part came back as a background, and the result lost its transparency. `engine.split_alpha` draws the picture on black (as the app shows it) and `put_alpha` puts the transparency back on the bigger picture.
- Fix: Z-Image's detail words no longer ask for "photograph detail" (on drawings it drew sketchy photo-like texture over the lines): "fine detail, crisp clean edges, same style and colours".
- Fix: Tools shows the before / after when a 🧩 Tiled upscale or 🌾 Steppe finishes (`toolTiled` sets `tool.latest`).
- Fix: opening a 📐 quick big picture's info blanked the window. FLUX.2 / FLUX 3 / MOSS-Image save `drawn_at` as `[w, h]` and `pickedInfo` called `.replace` on it (only MiniMax-H3's "WxH" text worked); it now reads both and says "📐 Quick big picture: drawn at 512 × 512, then made 2× bigger".
- Fix: Tools → 🌾 Steppe stopped with "key(): incompatible function arguments" when the seed was random (-1): MLX's `random.key` takes only 0…2⁶⁴-1, so the seed is taken `% 2**32`.
- 📐 Quick big picture for MOSS-Image too, and shown before it starts: past ~0.6 MP on Macs under 16 GB (each MOSS-Image step takes ~35 s at 768 on an 8 GB Mac), it draws at half the size and 🌾 Steppe doubles its latents right before its own decoder (`moss_worker.steppe_double`: MOSS-Image's packed latents are FLUX.2's), so the picture comes out at the size picked. Create shows "📐 Quick big picture: drawn at 512×512, then 🌾 Steppe makes it 1024×1024" under the size (the `estimate` command now says the size it's drawn at), with a tick to draw at full size instead (`fit_draw`). `engine.fit_size` is the one rule for FLUX.2 Klein / FLUX 3 / MOSS-Image.
- Fix: the time left no longer sits frozen near zero when a step takes longer than the ones before it (MOSS-Image Turbo's first steps are quick, the rest ~35 s each on an 8 GB Mac: it showed "19 s left" for minutes). `genLeft` counts the remaining steps at least at the current step's pace.
- 🎲 Small change and 🧱 Seamless on the fast engine (SD 1.5 / SDXL / Pony): the worker blends the seed's starting noise towards the variation seed's (`slerp`, as `engine._slerp`; `var_seed` / `var_strength` per picture), and `Weights.circular` makes every convolution of the UNet, VAE and ControlNet wrap around the edges (`wrap_pad` then no padding, as PyTorch's `padding_mode="circular"`, LoRA convs too). Both left the capability table, so they no longer send a picture to PyTorch (🐌).

## 1.6.35

- Models → Fix a type: Pony, Illustrious and NoobAI buttons (after SDXL) for LoRAs and base model files: family `sdxl` plus the kind (`loras.NAME_FLAVOR` / `model_hub.MODEL_FLAVOR`, saved as `lora_flavors` / `model_flavors`, rows marked `flavor_set`), so quality tags and the LoRA list's matching follow your pick.
- 🕹 ControlNet on the fast engine (SD 1.5 / SDXL / Pony, Create's 🦴 Pose & ControlNet and Image to image → ControlNet): `mlx_sd/controlnet.py` (diffusers' ControlNetModel at any depth — full, mid, small, plain middle block — and ControlNetUnionModel: control-type embedding, task embedding, the one-layer transformer with nn.MultiheadAttention's batch_first=False attention across the batch kept as it is, spatial_ch_projs), sharing the UNet's down / middle blocks (`UNet._temb/_down/_mid`; layers per block now read from the weights) and adding its residuals (`UNet(..., control=)`). The worker keeps one ControlNet (`set_controlnet`, 8-bit on SDXL under 16 GB; let go on 8 GB Macs when a picture has none) and runs it only for diffusers' `controlnet_keep` steps (start / end), at the conditioning scale. `controlnet.mlx_file` finds weights it reads (Union ProMax's file, official SD 1.5 .safetensors in the Hugging Face cache, your diffusers-layout files); the rest (downloads, DiffusionBee and older-layout files, Tile's .bin) still use PyTorch. The map is made in the app (depth / pose models), with the Large depth model run while the picture model is out of memory on 8 GB Macs. `list_types` marks `fast`; Create's ⚡ line counts a ControlNet only when it isn't. `Check fast ControlNet.command` / `backend/check_fast_controlnet.py` compare its outputs with diffusers' on the same inputs; the fast engine is used for a kind (union / sdxl / sd15) only once it matched there (`fast_controlnet_ok.json`; `PROTOART_FAST_CONTROLNET=1` skips that).
- 📥 Add from link: GitHub's API limit (about 60 checks an hour without signing in; a 403) no longer shows as “couldn't reach huggingface.co”. `curl_json` reads the status (`RateLimited`, 404 → not found); when GitHub says no, `_github_without_api` looks for protoart-addon.json / a ComfyUI pack's files on raw.githubusercontent.com, and `addons._github_public` takes the newest commit from the repo's commits.atom feed. link_check's errors are raised outside the except block, so `download_problem` doesn't read them as a Hugging Face problem.
- Codeberg (codeberg.org, Forgejo) in 📥 Add from link: `link_import.FORGES` / `repo_api` (the same contents listing for workflows and add-ons), /src/… file pages → /raw/…; add-ons: `addons.inspect(host=)` (newest commit from `branches/<default>`), `archive_url` (codeberg.org/<o>/<r>/archive/<sha>.tar.gz), the host kept in installed.json and checked by `addon_install`.
- 🧩 Add-ons (`addons.py`, `addon_runner.py`, docs/ADDONS.md, example docs/addon-example/pixel-art): a GitHub repository with `protoart-addon.json` (id, name, version, author, description, licence, entry, pinned requirements, network, inputs: image / number / choice / text / toggle) checked in 📥 Add from link (`addons.inspect`: the default branch's newest commit, its manifest by the GitHub API; `check_manifest` refuses ../ entries, links or flags as requirements, unknown input types) and installed by job `addon_install` at that exact sha (codeload tarball, `_safe_extract`: plain files only, nothing outside its folder) into ~/.protoartstudio/addons/<id> with its own venv (`pip --only-binary :all:`), swapped in only when ready. Job `addon_run` runs `run(inputs, ctx)` in that venv with `python -I` under `sandbox-exec` (writes only in its folder, the job folder and the temp folder; `(deny network*)` unless `network`), a minimal environment, JSON progress lines; only pictures inside the job folder are kept, saved to the Library (kind `addon`, the add-on's id, version, commit and settings). Quick commands `addon_list`, `addon_remove`. Tools shows a card per add-on with controls made from its inputs (image = the picture in Tools), Run and Remove.
- ↔ Expand the background (Image to image → ✨ Edit with words → 🛠 Edit, restore & technical): a tile that zooms out around the subject with any edit model (what's around it: a picture, words or nothing); the ↔ Expand mode is still there for exact pixels.
- 📥 Add from link (Models, first panel; `link_import.py`, quick command `link_check`, job `link_install`): a Civitai / Hugging Face link opens in its panel; a GitHub repository is checked through the GitHub API (a `protoart-addon.json` → add-on; workflow .json / .png files at the top or in workflows/ → a list; a ComfyUI custom-node pack → said plainly); a workflow file (GitHub blob → raw, Hugging Face blob → resolve; https only, at most 20 MB, curl) is read with `settings_import.read` and `link_import.analyse` (UI and API formats, subgraphs; the files each loader names with their ComfyUI folder; download links from the workflow's `models` lists; custom nodes by `cnr_id` or outside ComfyUI's own nodes; a model-type guess; known recipes, e.g. bfs_head → 🧑 Head swap). Missing LoRAs / checkpoints / VAEs / ControlNets install into Protoart's folders only from Hugging Face (.safetensors) or Civitai (its own download, API key, hash check). `settings_import` also reads split samplers (BasicScheduler / Flux2Scheduler steps, KSamplerSelect, FluxGuidance / CFGGuider, RandomNoise) and EmptyFlux2LatentImage; checked against ComfyUI's own example workflows.
- ⚡ Fast mode on the fast engine (SDXL / SD 1.5): the LCM LoRA added like any LoRA and diffusers' LCMScheduler (`sampling.lcm_timesteps` / `lcm_sample`: the distillation schedule's evenly spaced picks, the consistency guess with c_skip / c_out, noise back to the next timestep; image to image by DDPM noising). No longer a reason for PyTorch.
- Create → Size, SDXL (and Anima / FLUX): 21:9 1536×640 and 9:21 640×1536 (Civitai's SDXL list), with Large 1984×832 / 832×1984.
- Fast engine log: each LoRA's layers, 3×3 conv layers and rank, and memory in use / the Mac's free memory and swap at the start of each picture (two SDXL pictures with one LoRA ran at 21.6 s/step instead of 9.6). The prompt writer loads layer by layer (a single GPU job timed out on a busy 8 GB Mac) after freeing the picture engine's cache, and is tried again after one failure (turned off only after two).
- ⚡ Fast engine for SD 1.5 too (`sdxl_mlx.load_msg` for `family` sd15; worker `sd15` mode: one text reader read after its final norm with A1111's CLIP skip numbering, no pooled / size conditioning, an empty negative encoded (`force_zeros_for_empty_prompt` only when the recipe says so), `emb_params` embeddings, kohya `lora_te_` LoRAs; half precision, no 8-bit). Model folders (SDXL Base 8-bit, Quantize copies, Hugging Face downloads, your folders) go through `_folder_parts` (an SDNQ int8 picture model is read as it is; other compressions use PyTorch); SDNQ layers are unpacked in the text readers and VAE too (`_sdnq`). SD 1.5 tokenizer folders with only vocab.json + merges.txt use transformers' CLIPTokenizer (`Tok`). DiffusionBee (.tdict) models and inpainting models stay on PyTorch.
- 🔍 Hi-res fix on the fast engine (SDXL / Pony / SD 1.5): the picture resized with `_hires_plan` (shared with PyTorch's `_hires_fix`) and redrawn with the worker's image to image at that size; no longer a reason for PyTorch.
- ⇄ Convert / ✨ Enhance (small model) / edit rewrites / ✨ Plan the layout: the prompt writer (Qwen2.5 0.5B / 1.5B Instruct, the same files) runs on MLX in the SDXL fast engine's worker (`mlx_text.py`: Qwen2 with GQA, q/k/v biases, rotate-half RoPE, SwiGLU, tied output, KV cache; `pick` = transformers' sampling: repetition penalty over prompt + answer, blocked non-English ids (worked out once, kept in `cache/writer_block_*.json`), no-repeat n-grams, temperature, top-p; `chatml`). `PromptEnhancer.fast` (set by `engine._mlx_write`, worker command `write`) is tried first with the same settings; any failure falls back to PyTorch for the session. A Convert took ~2 minutes on an 8 GB Mac with PyTorch. `PROTOART_NO_MLX_WRITER=1` turns it off.
- ⚡ SDXL fast engine, lighter loading: a single-file checkpoint is read part by part (`_load_some`, safetensors `framework="mlx"`; the whole file only if that fails), skipping the picture model when its 8-bit copy is used (Pony read all 6.9 GB from the drive: 51 s); each source is let go as soon as it's converted; the log gives memory after loading and the loading peak, and the picture's own peak.
- Time left: learned per model *and* engine (`perfKey`; Create's ⚡ jobs carry `ui_engine: "mlx"`), so SDXL's estimate no longer comes from PyTorch's speed (1 h 13 min shown for a 5-minute picture).
- Civitai ⤓ All N in this pack: embeddings you already have are skipped (`skip_existing`), not an error.
- ⚡ SDXL fast engine: ✨ FreeU (`UNet._freeu`, diffusers' `apply_freeu`: half the backbone channels × b, the skip's centre 2×2 of the spectrum × s, on up blocks 0 and 1; the mask is ifftshifted instead of shifting the spectrum, checked equal) — your FreeU setting no longer sends SDXL to PyTorch. Create shows above Generate whether SDXL / Pony runs on the fast engine (`fastEngineBlockers`: Fast mode, other samplers, Hi-res fix, face detailer, Instant look, Pose & ControlNet, Small change, Seamless, regions, [a:b] edits) with ⚡ turn them off (`fastEngineFix`).
- Preload (picking a model) for SDXL / Pony / Illustrious loads it on the fast engine (`_sdxl_mlx_preload`) instead of PyTorch, which Create then had to unload again (the log showed `loaded sdxl_int8` in PyTorch before an MLX job). `_sdxl_mlx_load` and `_sdxl_vae_file` are shared by preload and Create.
- Civitai: after an embedding download, Models → Embeddings, VAEs & ControlNets opens on Embeddings with the new one searched (`showEmbeddings`; a pack shows its type); the status says where it is.
- Create → Size: SDXL's shapes (shared by Anima and FLUX / FLUX.2 / FLUX 3) get a Large row at about 1280² (1280², 1056×1536, 1120×1440, 960×1680 and their landscape versions, multiples of 16, ratios matching the Medium columns), so the Max size dial's Large has buttons; MOSS keeps its own Large square.
- Civitai: an embedding page with several versions (a pack) lists them in `inspect` (`pack`: each downloadable version's name, size and link); Check shows ⤓ All N in this pack (`civDownloadPack`, one queued `civitai_download` per version).
- ⚡ SDXL fast engine: SDXL embeddings (.safetensors with clip_l / clip_g) work: `engine._sdxl_embeddings` finds the ones the prompts name and passes them; the worker (`set_embeddings`) adds their vectors as new token rows in both text readers and `Tok.set_extra` turns each name into its tokens; the pooled vector is taken at the first end token (`clip.CLIPText(ids, eos=)`), not the highest id. .pt and DiffusionBee embeddings still use PyTorch.
- ControlNet: "When it guides the picture" → **What to copy from the map**: Exactly / Closely / Just the layout / Just the fine lines (same start–end steps as The whole time / Mostly / Layout only / Details only), one plain sentence for each (`controlTimingText`); the fine-tune sliders say they're advanced.
- Fix: ControlNet depth with Depth Anything V2 Large on Macs under 16 GB: `_get_depth_estimator` unloads the image model to make room, so `_controlnet_pipe` then hit `self.pipe` = None ("'NoneType' object has no attribute 'unet'"). `generate` now makes that map before `self.load` and passes it in `control["_map"]`.
- ⚡ SDXL / Pony / Illustrious on MLX (Create and Change it): `sdxl_mlx.py` decides per picture (`why_not`: samplers Euler / Euler Karras / Euler a / DPM++ 2M (Karras) / DPM++ 2M SDE Karras; not with ControlNet, image prompts, Keep the face, inpaint/expand, Hi-res fix, face detailer, regions, Seamless, Fast mode, [a:b] edits, .pt embeddings, layout boxes) and where the weights come from (`load_msg`: SDXL Base 8-bit's own folder, or a .safetensors checkpoint plus its Low-memory 8-bit UNet copy when there is one; not v-prediction, inpainting or DiffusionBee files). `sdxl_mlx_worker.py` runs in venv-mlx: lazy `mx.load`, SDNQ int8 (int8 x per-row scale) read directly, 8-bit `mx.quantize` linears and 8-bit OpenCLIP under 16 GB, `prompt_weights` chunks and A1111 weights, pooled + size conditioning, k-diffusion samplers (`mlx_sd/sampling.py`, "leading" spacing, Karras sigmas), CFG rescale, bf16 VAE, finished-picture live preview. `mlx_sd/convert.py`: single-file (LDM) names -> diffusers without torch (rules from diffusers' single_file_utils, Apache-2.0; checked against dreamshaper_8 and the 8-bit copies' headers), also used to find kohya LoRA layers; `mlx_sd/lora.py` adds kohya / PEFT LoRAs at run time (`ops.Weights.set_loras`, y += s·up(down(x)), linear and conv) so the 8-bit weights stay shared; LoHa / LoKr / DoRA are refused. `mlx_sd/clip.py`, `mlx_sd/vae.py`, `mlx_sd/ops.py` (shared layers; the 1.6.1 `unet.py` now builds on them). `engine._generate_sdxl_mlx` frees the PyTorch model first, saves pictures like the other engines (`engine: mlx`), and on any engine error stops the worker, remembers the model + LoRAs for the session and returns None so `generate` carries on with PyTorch; the PyTorch path stops the worker before loading. `idle_free` counts the worker. Set `PROTOART_NO_SDXL_MLX=1` to turn it off.
- Layout: long choice buttons wrap inside their box (🖌 SDXL · InstantStyle in Style transfer ran past it); the selection tools' Polygon label fits (it ran 3–5 px out, then showed "POLYG…"); 🏆 Gold game title → 🏆 Gold title (cut off).
- 🎨 Style transfer: with a style picture and nothing in "Or describe the style", `styleWords` runs `interrogate` in the new `style` mode first (`vlm.STYLES["style"]`: the medium, 3D or flat, material, sculpting, light, palette, finish; never the subject, artists or brands) and fills that box (once per style picture; replaced when the picture changes). The prompt says a 3D style (clay, plasticine, felt, toys, a render) stays sculpted 3D, never a flat cartoon. Its boxes show right under the Style transfer button (`<Teleport defer to="#sx-card-here">`), not after all the looks.
- 👤 Keep the face (Style transfer → Made with → `face`): under 16 GB, `styleFace` runs SD 1.5 with IP-Adapter FaceID Plus v2 (`face_id.py`: RetinaFace + ArcFace w600k_r50 identity and the 224 px face for CLIP; `_load_face_id` loads the style picture's IP-Adapter Plus and FaceID together, `_face_id_embeds` sets Plus v2's `clip_embeds`/`shortcut` and passes `ip_adapter_image_embeds`) with Change it and line-art ControlNet for Exact layout. 16 GB+ with an SDXL model, `styleInstantId`: SDXL · InstantStyle first, then InstantID image to image (`instant_id.py`: glintr100 from InstantX's InstantID space, pinned; its ip-adapter.bin through diffusers' `load_ip_adapter` as an IP-Adapter Plus Resampler; IdentityNet as a ControlNet whose forward is given the 16 face tokens, as InstantID's pipeline does; `draw_kps` from InstantID, Apache-2.0). Results carry the licence (non-commercial research).
- Fix: the 8-bit SDXL (and other quantized models) with a ControlNet, image to image or inpaint stopped with "Casting a quantized model to a new dtype is unsupported" (SDXL · InstantStyle hit it): `_from_pipe` builds those pipelines without casting the quantized parts (diffusers' `from_pipe` always casts to one dtype).
- 👤 Keep the face on 8 GB: the face and style pictures are read once per job, and the picture encoder (~1.3 GB) goes back to the CPU while it draws; the status says "Drawing, keeping the face…" once the downloads are done. SD 1.5 / SDXL: a first step not done after 90 s says the Mac is short of memory (with the swap in use) and what to do, instead of nothing.
- 8 GB freezes with Style transfer (👤 Keep the face, SDXL · InstantStyle) and ControlNet jobs: the ControlNet's attention is now sliced like the image model's (`_tune_for_size`; pipe-wide slicing never reached it, and at 768 px one step took 15 minutes while the Mac swapped); on Macs under 16 GB Keep the face works at up to 640 px and InstantStyle at up to 832 px (`max_side`). Fix: the slow-first-step watch reused a name the step timer uses (`'Event' object does not support item assignment`).
- Image to image: Size Full · ¾ · ½ (`size_scale`; `engine.init_size`; buttons drawn as pies, `.size-pie`, the lit slice = the size kept), always shown in Change it, ControlNet and Inpaint (a click also ticks "Use the picture's size") and in Style transfer with SDXL · InstantStyle or 👤 Keep the face.
- A job before its first step says "getting ready: loading, or working on the first step…" (it said "loading the model (and any first-time download)", which looked like a download that was already done). A first step not done after 90 s also writes where each thread is to the Backend log (`faulthandler`), to find why some SD 1.5 jobs stall on 8 GB Macs.
- UI check (`packaging/ui_smoke/smoke.js`) now also finds words running out of a button with visible overflow, words cut short with "…" (measured to a part of a pixel), and opens all 80 Transform looks and 🛠 edits in Image to image, at each width; run it before every build, also in other looks (`UI_LOOKS=powder:light`).

## 1.6.34

- 👗 Change outfit (`tf_outfit`): five boxes instead of one (top or jacket, trousers or skirt, shoes, hat / bag / jewellery, whole outfit), each a picture, words or both, added as its own line ("Shoes: the shoes shown in Picture 3."); only the pieces given change.
- ControlNet (`controlnet.load`): the official ControlNet is used when it's already in the Hugging Face cache (`_official_cached`), and a kind whose DiffusionBee file failed to convert is remembered in `controlnet_dbee_failed.json` (`_dbee_failed`) and skipped; `clean_from_unet` runs before the 1.4 GB file is read, so a model with extras (an IP-Adapter projection) fails at once. Before, a depth map on an 8 GB Mac spent about 1.5 minutes converting the file, failed, then loaded the official one with almost no memory left.
- Live preview (fast engine, `mlx_worker`): FLUX / FLUX.2 / ERNIE previews show the finished-picture guess `latents - sigma * v`, with `v` from two steps in a row (`_keep_latents` keeps the last step's latents, about 1 MB; `_finished_guess`). With 4 steps the raw latents were mostly noise until the end.
- Live preview for MiniMax-H3-Image and MOSS-Image (their vendored samplers stay unmodified): the workers watch the sampler's per-step `mx.eval` and starting noise through a module proxy (`h3_worker.LivePreview`, `moss_worker._LivePreview`) and send the finished-picture guess (`preview.x0_guess`). MOSS uses the FLUX.2 autoencoder's colour table; MiniMax-H3's 24-channel latent has none, so `learn_colours` fits one (`preview.fit_factors`) to each finished picture, averaged into `h3_preview_colours.json`: no preview until the first MiniMax picture is done. `preview.rgb_to_data_url` scales up with bicubic.
- Review fixes (a multi-angle code review: speed on 8 GB, reliability, new users, security):
  - Civitai: `describe` keeps each file's SHA256 and `download` checks it (`sha256_of`), deleting a file that doesn't match; curl redirects only to https (`--proto-redir =https`) and a URL holding the API key goes to curl in a private config file (`-K`), not on its command line.
  - 🔏 Signed updates: `packaging/release_key.js` (`new` makes an Ed25519 key in `~/.protoart-release`, the public half in `app/update_key.pub`; `sign` writes `<dmg>.sig`), `Make signing key.command`, `make_dmg.sh` signs each DMG (and refuses when the app has a key but the Mac doesn't), `build_mac_app.sh` copies the public key in; `update:download` refuses a release without a valid `.dmg.sig` once the app has a key.
  - Engine: `reader` handles each message in `_handle_line` inside try/except (a bad message answers with an error instead of stopping the listening thread); `friendly_error` words memory, disk-full, GPU timeout, permission and missing-file errors plainly (used by jobs, quick commands and the reader); the fast engine's crash message no longer includes its log tail. The backend runs in its own process group (`detached`) and is stopped with `SIGCONT` + `SIGTERM`/`SIGKILL` to the group, so a paused (SIGSTOPped) worker ends too. After a third crash `holdJobs` ends every wait and keeps the waiting jobs for Restart engine (`restartBackend` also holds them); crash banners no longer show the log tail.
  - Memory: stopping a fast-engine `load` kills the worker at once (`mlx_engine._request_loop`); FLUX.2 Klein reloads only its text encoder for a new prompt (`_reload_flux2_text_encoder`, falling back to a full reload); `idle_free` lets the model go after 10 idle minutes on Macs under 16 GB (`model_unloaded`).
  - MiniMax-H3: reference pictures cached beside the prompt cache (`refs-*.safetensors`); `h3EditMinutes` / `h3TimeNote` estimate an edit's minutes from the work size and pictures (learned from finished edits, `perf.h3_k`), shown under Work size, and `h3LongCheck` asks before an edit over ~15 minutes (once per batch).
  - Image to image: `i2iPicsCheck` takes off pictures that are gone (your picture, ControlNet picture, More pictures, the face photo, a look's boxes) with a plain note.
  - Updates: free-space check before downloading, write errors and a 60 s stall end the download with a plain message (the `.part` is removed); a failed install reports `disk-full` / `damaged` / `no-permission` from `install.log`.
  - Words: one name, **How much to change**, for Denoise / Change strength (with Light touch / Restyle / Mostly new chips in Image to image too); Create's 🎚 section is **Start from a picture**. Basic view folds Instant look and ControlNet and hides the model sort / kind / fix-a-type. Film looks, Z-Image style presets and hints no longer use brand names (Kodak, Fujifilm, Polaroid, Ilford, CineStill, Holga, Lomo, Studio Ghibli, Pixar, Instagram) or "like Photoshop / ComfyUI" comparisons; factual compatibility notes (files that open in other apps, model folders of other apps) stay.

## 1.6.33

- 🛠 Edit, restore & technical (was Restore & technical): the remaining Quick edits are tiles (`tf_outfit` 👗 Change outfit, `tf_into_scene`, `tf_together`, `tf_remove_people`, `tf_remove_one`, `tf_tidy_bg`, `tf_game_cover`) with boxes for the second picture or words (an item slot's `noun` names what it holds: "the outfit shown in Picture 2"); `EDIT_QUICK` and `H3_QUICK` are empty and the Quick edits row hides; 🎨 Style of picture 2 is covered by 🎨 Style transfer. `LOADING_ART` moved above the recipes.
- Queue: a running job past its estimate with no step done yet says it's still loading (`jobEtas` `loading`), not "almost done".
- 📈 `packaging/download_stats.py` and `Download stats.command`: today's GitHub download counts per release (and Hugging Face's last-30-days and all-time) added to download-stats.csv, so the numbers stay even if a release is deleted; no account needed.

## 1.6.32

- ↻ Install and restart (`update:install`): the slow part (mount the DMG, `ditto` the new app to `….app.updating`, clear quarantine) now runs while the app is still open and shows Installing…; only then does the app quit and a tiny script swap the folders and open the new app. Before, the copy ran after quitting, and a friend who reopened the app during it stayed on the old version (the script's `open` just brought the running old app forward). If the copy fails nothing changes and the installer opens. `install.log` in the updates folder records each step.
- Models: a model that runs on less memory in parts (Krea 2 Turbo) shows "needs 16 GB RAM (32 GB+ is faster)" (`needRamText`), not 32 GB.
- What's new: the 1.6.31 list no longer names the ★ starred looks twice.
- 🍬 Sweet treat (`tf_sweet`, Transform): an object or simple shape rebuilt as peppermint candy, sugared gummy, jelly, cupcake, layer cake or chocolate (a `choice` slot whose options carry their own wording), or your own treat; text in an item box picks ✏️ My own (a choice with an `own` option gives way to a filled-in box). Prompt only, no LoRA.
- 🍬 Sweet treat: Made of is a row of picture tiles (`thumbs: "tf_sweet"` on the choice slot, `CHOICE_THUMBS`, `choiceThumb`, assets/presets/tf_sweet_<treat>.jpg); every treat has its picture (✏️ My own shows its emoji); the Sweet treat tile uses the peppermint one. The treats are textures and materials on the object's own shape and form (nothing added or cut away), after a first try made an ordinary cupcake and a square slice of cake.
- 🎭 Choice buttons write their wording into the prompt box (`tfStartPrompt`, `tfChoose`, `tfChoiceText`): a look starts with each choice's line, a click swaps it; `tfBuild` adds a line only if it isn't there already (and the ✏️ own-treat switch replaces the picked line). Before, the lines were only added when it ran, so the prompt box never changed. If the picked line was edited away (e.g. by ✍ Write the prompt from the pictures), a click restores the look's wording with the new pick (`undoPrompt` keeps yours).
- Image to image → Change it (`generateI2I`, `skipCN`): with a fast-engine model a picked ControlNet no longer stops the run ("…changes your picture with Change it only…"): the picture is changed without it, with a note; a Pose ControlNet with Start from this picture off goes to Klein's / ERNIE's own pose method (`pose_image`, as Create's 🦴 Follow a pose); FLUX.2 Klein with another ControlNet points to ✨ Edit with words.
- Create: 🎛 ControlNet (SD 1.5 / SDXL) and 🦴 Follow a pose (FLUX.2 Klein, ERNIE) moved up under 🖼 Instant look and out of the Advanced-only view (`.adv`), with ON / OFF switches (Instant look too); with other models a one-line note says which models take them.
- Create (`createPicsCheck`): before a picture is made, Denoise's start picture, the Pose & ControlNet picture and the Instant look picture are checked (`file_exists`); one that's gone (a working copy `tmp_cleanup` removed after a day, a moved file) is taken off with a note instead of failing with "Couldn't open the start image for image-to-image". 🎚 Denoise got the same ON / OFF switch as Regions.
- 🔁 Face swap: the "I have permission" tick box is gone; a one-time box (licence, permission, about 0.5 GB to download) asks before the first swap, remembered in `protoart.swapConsent`.
- 🗺 Create → Regions: an ON / OFF switch (`.onoff`) in the section's title replaces the "Use regional prompts" tick; switched off, only a one-line note shows.
- 🖼 Create: the Image prompt (IP-Adapter) is now "🖼 Instant look" (also in its notes, buttons and the picture info), right under the prompt (it was below the regional prompts and hidden in the simple view, `.adv`); folded it says what it's for; with a model it doesn't work with, a one-line note links to 🎨 Style transfer.
- 🎨 Style transfer (`tf_style_transfer`, `sec: "style"`): a wide button above the Transform looks; your picture (content) + a Style picture or style words, with How much style (Subtle / Balanced / Strong) and Keep (Exact layout / Freer) `choice` slots. The wording follows the instruction content-preserving style-transfer models are trained on ("redraw Picture 1 in the style of Picture 2, keeping the content and characteristics of Picture 1"), takes only the style (medium, line, simplification, palette, light, finish) and never the style picture's subject; no face pasting, no colour matching. Left out of ▶ Run every look. Made with (`engine` choice): ✨ Edit model, or 🖌 SDXL · InstantStyle (`styleSdxl`): Change it with an SDXL model (`sdxlForStyle`: the picked one, else one on this Mac), strength 0.45 / 0.6 / 0.75 and the IP-Adapter on the style block only (`take: "style"`, scale 0.65 / 0.85 / 1.0); Exact layout adds ControlNet Union canny at 0.45 until 70% of the steps; the style words become the prompt; the model's own steps and CFG.
- 🛠 Restore & technical: the Quick edits Repair & colourize, Repair keep black & white, Colourize, Sharpen & restore detail (`EDIT_QUICK`) and MiniMax's Exploded view, Blueprint, CAD views, Product shot, Render → film still and Map → game view (`H3_QUICK`) are Transform tiles now (`sec: "fix"`, their own row under the looks, with 🔬 Ultra-detail upscale, left out of ▶ Run every look), with the same wording (`Picture 1` for `<Picture 1>`), so they work with every edit model.
- 🙂 Faces selection tool (`selFindFaces`, `selFaceAt`, key F): the face swap's finder (`faceswap_faces`) outlines the faces; a click adds an oval round that face (with hair and chin) to the painted area, ⌥ takes it away; for repairing only some faces.
- 🔤 Fill a shape: the own-font picker moved from ⚙ More options to under the font buttons.
- Tools: module titles shrink and wrap between words so they never run under the ↺ reset and lamp (seen with the Mac's own fonts).

## 1.6.31

- 🎭 Picking another look empties its boxes (`form.tf`): words left in a box (same slot id) carried over and changed the next look (roses on 🗽 Statue).
- 🎭 A look's wording that you didn't change now follows the app's updates (`recipe_prompt`): before, a look picked in an older version kept its old wording.
- ✨ 23 photo-effect Transform looks (double exposure made bolder (the scenery fills the whole silhouette edge to edge and runs through the face, white background, high contrast) after a first try left it faint; the last 9: dispersion (made stronger after a first try overlaid grey shards on an intact person: a third of the subject is really gone, broken into pieces of its own skin, hair and fabric; a ← Left / Right → / ↑ Up / ↓ Down choice for the way it breaks away, a new `choice` slot kind (an option can carry its own wording); Subtle / Medium / Extreme, Extreme breaking the face too; the pieces are glass-like shards (the first wording, kept after tries with skin pieces and photo fragments looked wrong); painting / selecting an area limits it to that area, as for any edit), glitch, statue (one material everywhere, white marble unless the box names another; every part the same carved stone and only what's in the photo, after tries put roses on it), low-poly, ink splash, stained glass, hologram, embroidered patch, layered paper cut — prompts only, no LoRA; also 9 more Create → Effects styles) (`tf_fx_*`, group transform, `head` for a person, thing or place): winter storm, soaked in rain, concept-art painting, dramatic light, double exposure ([PLACE] box takes a picture or words), made of water, apocalypse, made of smoke, pencil sketch, watercolour splash, cartoon portrait, torn paper, sparkler light trail, fluted glass; the same 15 (with line engraving) as Create 🎨 Styles category "Effects" (`zimage_styles.js`). Quick edits that duplicated Transform looks (Turnaround sheet, Comic panel, Crime-game art) removed.
- ✨ Effects lab (`postprocess/fx.py`, Tools `rack-fx`, patchbay `fx`): sparkler trail along the thinned centre line (Zhang-Suen) of a painted path (`sparkle` painting) with glow, sparks, night and light spill on nearby surfaces (albedo × light colour × blurred distance); line engraving / halftone dots; fluted glass in a placed shape or a painted / selected area (`glassArea`). `fx` job (side lane) and `fx_preview`.
- ▭ Box selection tool (`rect`) in the painting tools.
- 🔤 Fill a shape → text styles for a word (`TEXT_FX`: graffiti 3D, chrome, gold game title, neon, ice, fire, foil balloons) with their own lettering wording (`TEXT_FX_PROMPT`), always one pass.
- ⬛ Use as a shape: `make_shape` takes `threshold` and `solid` (holes inside the outline flood-filled); Fill a shape keeps the original (`shp.src`) for a live Threshold slider, ⬛ Solid silhouette and Light parts are the shape.
- 🎭 ▶ Run every look on one photo (`tileMakeAll`, under the Transform tiles): all the Transform looks or your ★ starred ones (`tfStars`, a ☆ in each tile's corner, kept in `protoart.tfstars`), run on the photo in 1 · Picture one after the other (its own wording with the boxes' examples; LoRA looks with their LoRA on Klein, skipped if not downloaded; Klein-only looks only with Klein; not the upscale); results go to the Library. Tile pictures are built into the app only: people can pick looks but not change their pictures. Built-in tile pictures for the sparkler, fluted glass, winter storm, pencil sketch, watercolour splash, cartoon portrait, torn paper, made-of-smoke, made-of-water, apocalypse, dramatic-light, concept-art, soaked-in-rain, embroidered-patch, layered-paper-cut, hologram, stained-glass, ink-splash, low-poly, glitch, double-exposure, dispersion and statue looks.
- Cut out's rembg finders fall back to a Hugging Face copy (`tomjackson2023/rembg`) when GitHub can't be reached; every file is checked against the SHA-256 of rembg's own release.
- Edit with words (FLUX.2 / FLUX 3 Klein): the picture and the extra pictures go in at the working size (`_edit_fit`; extras up to 640² under 12 GB, 1024² above). FLUX 3 reads them at the size they come in: a big shape guide plus a style picture asked an 8 GB Mac for one 8.4 GB Metal buffer (`[metal::malloc] … greater than the maximum allowed buffer size`).
- 🔁 Face swap: HyperSwap 1c (`facefusion/models-3.3.0/hyperswap_1c_256.onnx`, 403 MB, ResearchRAIL) is the default swapper (`swapper` arg, `faceswap.MODELS`); fed as FaceFusion does (normalised ArcFace w600k_r50 identity, the arcface_128 template at 256 px, -1..1 in and out); pixel boost tiles at 512. inswapper_128 stays as a choice. Records name the swapper and its licence.
- ↺ Use these settings on an edit (`word_edit`, `combined`, `camera_angle`) → `reuseEdit`: Image to image with `init_image`, `user_prompt`, `edit_refs`, `recipe_state` (Fill a shape card / pattern card / a look's boxes, now saved by `edit_words`), edit model, `h3_speed`, `h3_side`, seed; `file_exists` says when the start picture is gone.
- Queue time left: a step-counted job past its typical time projects from the steps done (`elapsed × steps / step`) instead of sitting at 1 s, then reads “taking longer than usual”.
- Under 16 GB, edits send no `h3_speed` and hide its buttons (`h3SpeedEdit`): Draft's 2048 work size ran out of memory on an 8 GB Mac; a 2048 size it set is reset at start.
- Picture info → **Picked** (`pickedInfo`): the recipe and its card's choices (`recipe_opts`, sent by Fill a shape, Seamless pattern and the Transform looks; `engine.recipe_opts` keeps up to 10 short pairs), MiniMax-H3's `h3_preset` (now in `look_info`), `h3_speed` (recorded with Create and edits), `drawn_at`, Tools' film look and paper cut-out settings. `film` records get a kind label.
- ⚡ MiniMax-H3 speed fixes: the pDMD LoRA in the user's own LoRA list is left out (`_is_fast_lora`) and never recorded: it ran twice on Draft (double strength, a coarse dotted texture) and with ★ Best's 6 steps. Balanced is 4 steps (the LoRA's page: 3-4 when 2 drift). Picking Draft / Balanced sets the size the LoRA is made for (`h3SetSpeed`: Create ticks 🧠 Best quality, edits set `h3_side` 2048); below ~2048 px (`_h3_steps(args, w, h)`) the picture is drawn with 6 steps and no LoRA, with a status line (it speckled at 1024-1440 px).
- 🎞 Film look (Tools module `rack-film` and patchbay node `film`, copies keep their own look): `backend/postprocess/film.py` emulates five stocks named by their look (soft portrait colour negative, 2000s disposable, clean slide, pushed fast B&W, tungsten cinema film without anti-halation) with an S-curve (toe lift, shoulder), skin / green saturation, split toning, B&W channel mix, vignette, halation (screened red-orange blur of the highlights) and mid-tone-weighted grain; strength / grain / halation controls, a live 640 px preview (`film_preview`), the `film` job on the side lane. No brand names. Test: `test_film.py`.
- 🪶 Krea 2 Turbo on 16 GB Macs (`low_memory_min_ram_gb: 16`; 32 GB+ before): with `low_ram` (Macs under 20 GB) `mlx_worker` builds Krea 2 without its full-precision Qwen3-VL-4B text encoder (`_krea2_without_reader`: Krea2Initializer's steps with a weight definition minus `text_encoder`), and a new prompt is encoded by the text encoder alone with the picture model released first (`_krea2_read_prompt`, into a prompt cache kept across reloads), then the ~6.5 GB transformer + VAE reload. Peak ~9 GB instead of ~16, the same pictures (the text encoder isn't quantized). Test: `test_krea2_split.py` (mflux stood in for).
- ⚡ MiniMax-H3 speed: the 2-step choice is labelled **⚡ Draft** (in tests it looked grainy and plastic with a fine dotted texture up close); its tip and How to say to make the final picture with Balanced or ★ Best.
- 🔁 Seamless pattern (Image to image → Edit with words, recipe `tf_pattern`, its own card): from words (an edit of a blank square), inspired by a picture, or your own picture made to tile; for fabric / wallpaper / game texture; 1, 2 or 4 in a run. `backend/pattern.py`: the picture is shifted by half (wrapping), so its edges meet in a cross and its new edges already join; the cross is softened and repainted with a masked edit (`crop_stitch: false`), so nothing near the edges changes. New quick commands `pattern_prompt` / `pattern_prep`; the card previews the latest tile 3 × 3. Works with FLUX.2 Klein and MiniMax-H3. Test: `test_pattern.py`.
- ⚡ MiniMax-H3-Image speed (`h3_speed`: fast 2 steps / balanced 3 / best 6): the pDMD 2-NFE LoRA (akhaliq/minimax-h3-image-pdmd-2step, `minimax_h3_pdmd_2nfe_comfyui.safetensors`, Apache-2.0, ~2 GB, downloaded on first use into the Hugging Face cache, `h3_engine.fast_lora`) runs beside the quantized weights with h3-image-mlx's few-step grid (`H3_STEPS`, `H3_SHIFT=12`, as tested upstream on Macs). In Create, Edit with words and Fill a shape; records keep the steps used.
- How to → 🔤 Fill a shape rewritten for the 4-step card; Library → About describes today's app and credits FLUX.2 [klein], MiniMax-H3-Image and the fonts.
- 🔤 Fill a shape, a simpler card: 1 Pick a shape (Word / Shape / Your own, with its preview), 2 Fill it with, 3 Put it on, one line of help; 4 Speed (⚡ Quicker: 1 step / ✂ More accurate: the 2-step exact outline); your own font, stacking, ◐ Invert and a look to follow are under **More options**; the painting tools, Keep faces / colours, More pictures and Quick edits are hidden while it's picked.
- 🔤 Fill a shape: **✂ Exact outline** (on by default for a word or a ready shape, `shapeExact`): step 1 the background on a blank picture, step 2 the material in the shape only (a paint mask from `shapeMask`; `mask_light: false` so the material keeps its colours, `crop_stitch: false`). The outline is exact; flowers no longer spill into a blob or get a black border.
- 🔤 Fill a shape with FLUX.2 Klein: the guide is the shape in mid grey with soft edges (Klein copied the hard black edges as black outlines round the letters), and the wording forbids outlines, borders and drop shadows round the shape.
- Edit with words: the 🧩 Two pictures → one, 🎭 Transform a person and 🔤 Fill a shape groups fold (keys `pair2`, `transform`, `shapes` in the Image to image folds, with collapse all / expand all), showing the picked look when folded.
- 🔤 Fill a shape always uses its own wording with your boxes (an older prompt left in the prompt box had been used instead, so “yellow flowers” came out as red roses), and the wording now starts with the background, which must fill the whole frame (no white left), then the shape. The 3 · Prompt box is hidden while Fill a shape is picked (its boxes are the prompt).
- The installer build's tests no longer leave a `tmp…` folder (with `models--a--b` / `models--c--d` inside) in your home folder each time: `test_download_retry.py` now uses the system temp folder and cleans up.

## 1.6.30

- 🔤 Fill a shape: **Your own font…**: any font installed on this Mac (the Replace text list), or a .ttf / .otf / .woff file loaded for the session (`FontFace`).
- 🔤 Fill a shape no longer keeps the guide's black and white: 🎨 Keep the original's colours is never used for it (it had turned red roses black and kept the background white), and its prompt asks for full natural colours and a background that fills the frame.
- A look's own settings (🔬 Ultra-detail turns on 🙂 Keep faces and 🎨 Keep colours) now only last while that look is picked (its switch to Klein too).
- Image to image's earlier results: the ✕ to close one was hidden under the ★; they now sit side by side, like in Create.
- The picture window's "Made with" names the edit model used (MiniMax-H3-Image, FLUX 3 or FLUX.2 Klein), not always Klein.

## 1.6.29

- Fill a shape with a word or a ready shape no longer stops at "Add a picture first." (the shape is drawn as Picture 1 when you press Generate).
- Image to image's results have a ✕ to close each one (like Create's), and the latest result a ✕ Close button; they stay in the Library.
- 🔤 Fill a shape (`tf_shape`, group "shape", its own card in Edit with words): 1 the shape (a word in one of 6 built-in thick fonts, optionally stacked; 8 ready shapes `SHAPES`; or your own black shape on white), with a live preview, drawn at 1024–1536 px (`shapeDraw` / `shapeRender`); 2 the material, 3 the surroundings (defaults: red tulips in a green meadow seen from above); an optional style picture. Recipes can have their own Picture 1 line (`head`). ◐ Invert (white shape on black: the material fills around it; for your own shape via `make_shape` `negative`). ⬛ Use as a shape now sends a picture's outline to Fill a shape. Removed the word / shape tools from Create → 🎚 Denoise (`dnWord`, `dnWordRec`, `dnWordApply`, `onShapePicked`): they rarely kept the outline.
- Two new Protoart fonts for it, also in Replace text: **Protoart Block** and **Protoart Bubble** (`packaging/fonts/build_comic_fonts.py`, which can now build only named fonts), OFL like the others.
- 🔬 Edit with words tile "Ultra-detail upscale" (`tf_ultra_detail`, with its example picture) (the user's 4K enhancement prompt, reordered so identity comes first and with "do not beautify"); recipes can carry settings (`set`), applied when picked: this one turns on keep_faces (which now also runs for a recipe that asks for it) and match_colors. It runs on FLUX.2 Klein only (`klein: true`: picking it switches the edit model to Klein 9B or 4B, and H3 / FLUX 3 are refused), since MiniMax-H3 over-sharpened skin and changed small features at 1:1.
- 🎭 Transform a person: 4 more looks, `tf_pop_art`, `tf_editorial`, `tf_surreal` and `tf_graffiti` (27 in all), each with a style box and item boxes (colours / speech bubble; outfit / set; the dream; tag word / wall). Pop art, Editorial, Graffiti and Surreal have example tiles. The surreal look's prompt avoids famous paintings' motifs (its first version produced melting clocks and a floating apple), and pushes it further: one shared space and light, wrong scale and gravity (a floating island, an upward waterfall, a shadow of birds), dream things in the air rather than on the clothes.
- 🧊 Make 3D (hidden for now: `splatOn` false until it's been tested on a 16 GB Mac), as a 3D Gaussian splat with Speridlabs' Idol (`idol3d.py`, `idol_worker.py`; pinned
  commit of github.com/speridlabs/idol-sdk, Apache-2.0), only on Macs with 16 GB or more (greyed out below).
  Installed on first use like the old Hunyuan3D engine: Idol's code and plyfile, plus a small stand-in for
  `tensordict` (so no compiled library has to match the app's PyTorch). Weights `speridlabs/idol`, Meta's gated
  DINOv3 ViT-H+ (licence acceptance + the saved Hugging Face token; the module has a token box), and the FLUX.2 VAE
  from the ungated `black-forest-labs/FLUX.2-klein-4B` instead of FLUX.2-dev. Runs on MPS in its own process.
  Quick / Standard / Best (10/20/30 steps, 65,536 Gaussians on 16 GB; up to 50 steps and 262,144 on 24 GB+).
  Output: `.ply` in the images folder's 3D folder, a preview picture in the Library (`kind="splat3d"`), a WebGL
  point viewer (`splat_points`), 💾 Save .ply… (`splat:saveAs`), and 🧊 View in 3D in the picture's details.
  Tests: `test_idol3d.py`.

## 1.6.28

- ⏱ MiniMax-H3-Image progress (`_h3_picture`): the bar counts only the 6 drawing steps (the prompt, pictures and
  finishing stages show as status text), so the time left no longer starts at ~3 min and jumps to ~20 min; for other
  step-showing jobs (Edit with words…) the queue keeps the typical time until two steps are timed. How to has a
  "seems stuck on step 1 or 2" entry.

## 1.6.27

- 🎞 Hand-drawn anime still: Create preset (ERNIE, H3) and Transform-a-person look (`tf_anime_still`, 22 looks), described
  by its look (no studio name).
- ↔ Invert in ✂ Cut out (`invert`): keeps the background and takes the subject out, in the preview and when saved;
  touch-ups apply after it.
- ⬛ Any picture as the shape (`make_shape`): a see-through picture's outline, or its dark (or light) parts, filled solid
  at the picture's size, as the starting picture in Create; ⬛ Use as a shape in the picture window and after a Tools
  result, 📂 Import a shape in Create → 🎚 Denoise.
- 🔤 A word as the shape (Create → 🎚 Denoise, `dnWord`): the word drawn in big letters (one line or stacked and staggered,
  dark or light) at the picture's size, saved (`save_drawing`) and used as the starting picture. ★ Recommended
  settings (`dnWordRec` / `dnWordApply`): Denoise 0.8–0.85, steps / CFG per model, a 2:3 (stacked) or 3:2 shape.
- 🍝 Food lettering preset (ERNIE and H3): a word built of a cuisine's foods, letter by letter.
- 🌗 Half anime, half real face: as a Create preset (ERNIE, H3, original character) and a Transform-a-person look
  (`tf_half_anime`, 21 looks now).
- 💬 Chat sticker pack: 24 captioned chibi stickers in a 4 × 6 grid, as a Create preset (ERNIE, H3) and a Transform-a-person look
  (`tf_sticker_pack`); captions written for the app, in English.
- 🪞 Anime vs real split preset (ERNIE and H3): a 16:9 two-halves comparison, anime on the left, live action on the right.
- 📓 Manga draft page preset (ERNIE and H3): original characters and lines (the example given named a real series and its
  characters, so it was rewritten generically); ERNIE presets can carry speech-bubble `lines` ({L1}…).
- Basic / Advanced mode for Create (`opts.ui_mode`, `.create.basic .adv` hidden; `advOn` lists advanced settings that
  are on but hidden, above Generate). New installs start Basic, existing ones Advanced.
- Create tidy-up: ＋ Add a model button for the model sources; Regions starts folded; Size & steps' reset / recommended /
  save-defaults and knob help under “More”.
- ▶ Tutorials: Watch links at the top of Create, Image to image and Tools (YouTube parts 1–3), a Video tutorials and
  a Keyboard shortcuts card in How to, and a Help menu in the Mac menu bar (`menu:action` → `menuAction`).
- 🧍 Character turnaround look (`tf_turnaround`, 23 looks): four views plus four expression close-ups, background, expression and "what the photo
  doesn't show" boxes (idea from a community ComfyUI workflow, our own wording); Camera angle's sheet layouts now use
  four views (front, three-quarter, side, back), same size, never overlapping.
- 🔍 Tiny human diorama: scale described plainly (the model drew buildings in the cup and a bus-pencil from the comparisons); rewritten to force a new tiny-scale picture (edit models were keeping the photo's framing and size).
- Lettering presets: empty name / title boxes default to real words (the descriptions were being printed as text).
- Fold arrows moved to the left of every title (Create sections, Image to image panels, every folding panel), in
  the accent colour.
- Queue: a job sends its whole prompt (`_public` → `prompt`, `recipe`); click its name or ▾ to read it underneath
  (wrapped, scrolls past 220 px, 📋 copy); recipe jobs are named after their look (`jobTitle`).
- 🎬 Storyboard sketch preset (ERNIE_PRESETS and H3_PRESETS): pencil storyboard page, title, three framed shots with
  notes; ERNIE presets can carry an `example` subject and `title` ({T}) used when the prompt is empty.
- 🎭 Transform a person: the presets are picture tiles; all 23 have an example made with the preset (`assets/presets/<id>.jpg`,
  240 × 320 JPEG, `TF_THUMBS`), the rest show their emoji.
- Every panel with a title folds (`setupPanelFolds`: `.card > h3`, `.cn-guide-head > h3`, `.mod-head > h3`; a data
  attribute and a MutationObserver, remembered by title in `protoart.panelFolds`; `.i2ifold`, Create's sections and
  `data-nofold` keep their own).
- 📝 ERNIE-Image presets (`ERNIE_PRESETS`, 12 of Protoart's own prompts in the spirit of ernieimageprompt.com's
  categories; the gallery's prompts are by many different authors with no licence given, so they're linked, not
  copied). Switching presets keeps the subject.
- MOSS-Image, from its USERGUIDE: the guide's negative prompt when none is given; tips for English prompts, CFG 3–6,
  1–2 MP, tag order and line breaks. (Its skip-layer guidance isn't in the MLX build used here.)

- MiniMax-H3-Image: ★ best-results shapes 1088 × 1456 (3:4) and 1456 × 1088 (4:3) first in its shape list, shown
  in gold (`.chip.fav`).
- Image to image: the ✨ Edit with words and 2 · ControlNet is off panels fold (`i2ifold`, keys `editinfo` / `cnoff`,
  remembered like the others).

## 1.6.26

- 🧩 Split a character sheet (✂ Cut out, `cutout` mode "sheet", `engine._cut_sheet`, `postprocess/sheet.py`): figures
  are found on the sheet's matte (connected pieces, joined when close; touching figures parted by the sheet's rows and
  columns from its coverage profile, `profile_cuts`, odd narrow strips joined, `_even`), or on an even Grid. Each
  is matted again at full detail on its own crop, pieces of neighbours dropped (`keep_main`: mostly outside the cell,
  or cut off at the crop's edge), trimmed, optionally centred on a square; saved to the Library and copied to
  `Pictures/Sheets/<sheet> <time>/<sheet>_NN.png`. Test `test_sheet`.
- 🎭 Transform a person (✨ Edit with words): 19 presets (`EDIT_RECIPES` with `group: "transform"` and `slots`):
  action figure, claymation, figurine on a desk, vinyl art toy, brick minifigure, 3D caricature, anime character,
  1990s film snapshot, tiny human diorama, crime-game cover art, retro 32-bit game, trading card, 16-bit pixel sprite, comic book cover,
  fighting-game select screen, bobblehead, crochet doll, animated-movie hero, oil-painting portrait (named by the look, no
  trademarks). Boxes: the person (Picture 1), an optional style picture, and item boxes
  (picture and / or words) that fill the prompt's [PLACEHOLDERS] or add a line (`tfBuild`); the pictures go in as
  Picture 2… in order; too many for the edit model is caught before running. Recorded as the picture's recipe.
  Test `test_transform_recipes`.
- 🧩 Split a character sheet, fixed and checkable: figures that overlap their neighbours came out two to a picture;
  the sheet's grid is now also found from how its figures repeat (`grid_cuts`, autocorrelation of the coverage
  profile), and a joined neighbour's slice outside the figure's cell that runs to the crop's edge is trimmed
  (`keep_main`). 🔍 Find the figures (`cutout` mode "sheet_find") shows the boxes on the sheet to move, resize,
  remove or add; the split uses them (`boxes`). Shrink the edge (default 2 px, `shrink`), a crisper edge (softness
  ≤ 0.06) and specks cleaned, against the halo / coloured fringe; touching a figure up starts with the same shrink.
- A sheet that's already see-through (a PNG with transparency) keeps its own edges: its alpha finds the figures and
  cuts them out (no finder, so no redrawn outline or fringe); faint leftover slivers along the crop and neighbours'
  bits that cross the figure's cell are dropped. Each figure is cut from a crop 35 % wider than its cell (was 4–8 %),
  so hands reaching past the cell aren't cut off. Tried on two real 4 × 4 sheets: 16 figures each.
- ✍ Touch up in ✂ Cut out: 🖌 Add / 🧽 Remove brushes and ➰ Add / Remove lassos on the preview (a red / blue layer at
  preview size, 20 undo steps), applied live in `cutAlpha` and on 💾 Save (`fix`, `cutout.apply_fix`, after the
  threshold / clean-up, so touch-ups always win).
- Split sheets' figures can be fixed one by one: the split returns each figure's box on the sheet; clicking a figure
  opens that part of the sheet (`sheet_crop`) in Cut out with its neighbours left out (`inner` / `edges` →
  `keep_main` on the matte); 💾 Save replaces the figure's file in the sheet's folder (only inside Sheets).
- Create's shape buttons in a grid (`sizeGrid`): Square in one row; Portrait and Landscape share ratio columns (2:3
  over 3:2); a row per size tier by pixel count.

## 1.6.25

- 🎚 Denoise in Create (ComfyUI KSampler denoise): `form.dn` {image, value, use_size}; below 1.00 the picture is sent
  as `init_image` with `strength` = denoise (and `use_init_size`), for `DENOISE_FAMILIES` (sd15, sdxl, anima, zimage,
  ernie, flux, qwen21, krea2). Drop a picture or ↩ Use my last picture; chips 0.30 / 0.50 / 0.75 / 1.00; starts folded.
  Image to image's Change strength is labelled Denoise and steps by 0.01.
- Sizes for every model type: `sizeTiers` and `sizePresets` from each model's published sizes: Z-Image Turbo (its
  demo's 1024 set; Draft 768 → Best 1536), Ideogram 4 (256–2048, multiples of 16; Best 2048; banners), Qwen-Image 2.1
  (half its native-2K list, plus 1536 and 2048), MiniMax-H3 (`h3_engine.SIZES`), MOSS-Image (SDXL shapes + 1456),
  FIBO 2 (Bria's 1K list + 2K), Krea 2 (1024–2048 a side), FLUX 3 (FLUX's). The width / height list gains 1456, 1792
  and 2048.
- Samplers: `samplers.ONE_FLOW` (flux, flux2, flux3, zimage, qwen21, krea2, fibo2, ideogram4, moss, h3) offer Flow
  Euler with model-default steps (they listed only "Model default", so FLUX 3 / Ideogram 4's picks never showed);
  `SAMPLER_PICKS` entries for each. Test `test_model_sizes`: every catalog model type has sizes, shapes and sampler
  picks; shapes stay within 256–2048 and multiples of 8; Denoise is wired.
- LoRAs for MiniMax-H3-Image: new LoRA family `h3` (detected by `modelspec.architecture` "minimaxh3image", or its
  `blocks.N.attn.qkv_proj` + `mlp.fc1` / `token_refiner` keys), applied in the picture stage through h3-image-mlx's LoRA
  side path, several at once with their strengths (`h3_worker.use_loras`); recorded in the picture's info.
- New models' LoRAs: `loras.NAME_HINTS` maps words in a LoRA's metadata or file name to a family (h3, ideogram4, moss,
  zimage, qwen21, krea2, fibo2, flux3, flux2, ernie); a "diffusion_model." LoRA no longer falls straight to ERNIE.
  `ideogram4` is a LoRA family; a test checks every catalog model type has a LoRA type (Anima excepted).
- LoRA strength: the slider goes from −4 to 4 (was −2 to 2) and the number box from −10 to 10 (Create, Image to image
  and Random LoRAs).
- Fixed: MOSS-Image pictures made with your LoRAs said "LoRAs: none" in their info (the LoRAs were applied, just not
  written down).
- 🗺 Regions on FLUX.1 / FLUX.2 Klein / ERNIE (redrawn by parts) take 📦 Boxes too (`area_boxes` with the drawn boxes),
  so templates like 🎮 Game cover collage keep their layout there instead of turning into thin columns. The live
  preview says when it shows one area being redrawn.

## 1.6.24

- 🌴 Crime-game loading-screen art: two of Protoart Studio's own 🎨 style presets (Illustration: Crime Game Loading
  Screen, Crime Game Character Portrait), a ✨ Edit with words quick edit (🌴 Crime-game art) and 🎮 Game cover collage
  (a quick edit for several pictures, and a 🗺 Regions template of 8 panels + title as 📦 Boxes). Named by the look,
  not by any game (no trademarks or logos).
- 🕺 Character into pose (two-picture recipe, no LoRA): Picture 2's character in Picture 1's pose, scene and light.
- 📦 Boxes: up to 10; region templates can set boxes (`layout: "free"`).
- ⚡ Models kept on this Mac (Settings): `kept_list` (downloaded Hugging Face models, size, on an external drive or not,
  most used first by `library.model_use_counts`), `model_keep` job (copy to / remove from
  `fast-copies/models--org--name--<revision>`, `kept.py`; only app-made copies are removed). SD / SDXL pipelines load
  from a kept copy; the fast engine's automatic first-use copy (small Macs) can be turned off (`auto_keep_copies`).
- 🧩 Tiled upscale leaves plain tiles as they are (`plain_tile`: mean Laplacian under 2/255 on a 128 px grey copy).
- 🙂 Restore faces (CodeFormer / RestoreFormer): faces are found on a copy with an 800 px short side on big pictures
  (RetinaFace on the processor was the slow part), then restored from the full picture; a timing line is logged.
- `find_words` / `find_text` jump the queue; `drop_helpers` also lets go of LaMa's session and the cut-out sessions.
- 🩹 Remove: runs in the side lane on every Mac (LaMa ~1 GB, seconds), ONNX Runtime on all performance cores, each
  painted spot worked separately (`_parts`), and long thin spots (thickness under 30% of 512 px) in overlapping
  full-resolution 512 px windows along their length (`_windows`) instead of one shrunk square.

## 1.6.23

- 🔍 Select by words (painting tools: `words` tool, `find_words` job): Florence-2's referring-expression segmentation
  outlines what the words name; when it gives only a phrase-grounding box, the outline inside it comes from ⬚ Object's
  GrabCut. Stamped as a selection like 👤 Subject.
- 🖼 Image prompt "take" (SDXL): 🎨 Style only / 📐 Layout only (`ip_scale`: InstantStyle's per-block IP-Adapter
  scales, up block 0 / down block 2).
- ✨ FreeU (`freeu`, `pipe.enable_freeu` with the authors' SD 1.5 / SDXL values) and 🎚 CFG rescale (`cfg_rescale` →
  `guidance_rescale` where the pipeline takes it), SD 1.5 / SDXL; recorded in the picture's settings.
- Picture info names the 🎨 style preset / 🎞 film look put on the prompt (`style`, `film_look`, `look_info`) and
  lists the extras used (image prompt and its part, ControlNet, Regions, FreeU, CFG rescale, enhanced prompt,
  hi-res fix, faces, tiled upscale, kept colours).


- 🆕 FLUX 3 Image Klein (`flux3_klein_mlx_q4`, family `flux3`): mflux-community's 4-bit MLX conversion (5.3 GB, pinned,
  not gated), on mflux 0.24's `Flux3Klein` / `Flux3KleinEdit`. 16 steps, no guidance; the Qwen3-VL text encoder is
  dropped while drawing on small Macs (its own prompt cache keeps the prompt). ✨ Edit with words with up to 9 More
  pictures; 🗺 Regions become its layout boxes in the prompt (`regions.flux3_boxes`, [top, left, bottom, right] on
  0–1000); `flux3` LoRAs (mode_blocks / image_cond / ref_time_in keys). No live preview for it yet.
- 🎨 Styles (Create's prompt tools): 123 ZImagePowerNodes v1.0 style templates (photo / illustration / wild; MIT,
  Martin Rizzo) in `app/renderer/zimage_styles.js`, wrapping the prompt like 🎞 Film look (`applyZStyle`); their
  optional extra-content switch is left out.
- ✨ Flow-DPO for Z-Image Turbo (F16/z-image-turbo-flow-dpo, `zit_fdpo_v1`, Apache-2.0): downloaded on request and
  added at 0.6. `RECIPE_HF_LORAS` now maps each allowed Hugging Face LoRA to its model type (folder and type).
- ➕ Two-picture recipes show Picture 1 ＋ Picture 2 ➜ Result as big drop boxes (`pair-layout`, `pairDrop`); new
  LoRA-free recipes 📸 Anime → Real and 🎨 Real → Anime (`files: null`, any edit model: Klein, FLUX 3, MiniMax-H3).
- Z-Image's Qwen3 text encoder is the 4-bit one (2.2 GB, `quantization_level` 4 in the files) — checked, no change.
- 🧩 LoRAs for MOSS-Image: `loras.FAMILIES` gains `moss` (recognised from `layers.N.proj.(q|k|v|o|ffn_up_gate|ffn_down)`
  keys or a "moss" base model in the metadata; these used to be listed as ERNIE). MOSS pictures attach your LoRAs
  unmerged in their own group (`moss_worker` → `moss_lora.apply`), reading kohya, PEFT and LyCORIS LoKr files (LoKr as
  W1·X·W2ᵀ, never building the Kronecker matrix); LoHa / Tucker LoKr give a clear message.
- MOSS LoRAs made for the original PyTorch model target its fused `proj.qkv`; the MLX port splits it into q / k / v,
  so `moss_lora.split_targets` puts the adapter on all three, each taking its rows of the fused output (FameGrid's
  LoKr failed with "doesn't match MOSS-Image's layers (layers.0.proj.qkv)").
- MOSS-Image Turbo's own adapters (turbo_student, destripe) no longer appear in the LoRA list now that MOSS LoRAs are
  listed: they're always on already, and adding them doubled them.
- Fix a type and Settings → LoRA folders build their type buttons from `LORA_FAMILIES` (app.js), kept equal to
  `loras.FAMILIES` by a test, so a new base model can't be left out again (FIBO 2 and MOSS were missing).
- 🆕 Ideogram 4 (`ideogram4_mlx_q4`, family `ideogram4`) for 24 GB+ Macs: the official gated
  `ideogram-ai/ideogram-4-fp8` files, quantized to 4-bit on load by mflux 0.24's `Ideogram4` (generic fast-engine
  path). 12 / 20 / 48 steps pass Ideogram's sampler presets (V4_TURBO_12 / V4_DEFAULT_20 / V4_QUALITY_48) so its
  guidance schedule is used; other step counts use a constant guidance. Ideogram 4 Non-Commercial licence.
  `ideogram4_mlx_q3`: the same files at 3-bit (16 GB Macs, experimental). Both are shrunk once and saved with mflux's
  `save_model` to `fast-copies/<org>--<name>-q<bits>` (`mlx_save_copy`; not with LoRAs, skipped without 12 GB free);
  the fast engine's load key now includes the bit width, so switching between them reloads.
- 🧩 Tiled upscale with Z-Image Turbo (`detail_upscale`, now the Tools default): Real-ESRGAN enlarge, then per-tile
  img2img on the fast engine (768 / 1024 px tiles, 1/6 overlap, linear-ramp blend, `keep_tones` per tile so tiles
  can't drift), with Flow-DPO (zit_fdpo_v1 at 0.6) downloaded and applied by default (`flow_dpo`). The SD
  MultiDiffusion version stays (`tup.engine` "sd").
- 📦 FLUX 3 move / remove / add with boxes (`move_boxes` → `regions.flux3_edit_boxes`): BFL's edit layout rows
  {id, from: ref_image_0 | target, src_bbox, tgt_bbox, desc} after a sentence per item; drawn on the picture (`mvDown`).
- ✂ Crop and stitch for ✨ Edit with words with a painted area (`crop_around`: the painted box + 60% context, ≥ 384 px,
  only when under 45% of the picture; `crop_stitch: false` turns it off): edited at full work size, pasted back.
- Fixed: ✨ Flow-DPO (and other LyCORIS LoKr files) failed on the fast engine ("240 of the 240 layers … could not be
  applied": mflux reads plain LoRAs only). LoKr files are now taken out of mflux's LoRA list and attached by the app
  after the model loads (`lokr_mlx`: W1 · X · W2ᵀ wrappers on the transformer's linear layers, unmerged).
- 🎨 Keep the original's colours (`match_colors`, `color_match.match_global`: Reinhard Lab mean/std transfer at 0.8)
  for whole-picture edits.
- 🎨 Style presets as a card in Create (`zstyle-card`, like the MiniMax-H3 presets; Z-Image, FLUX.2 Klein, FLUX 3;
  foldable via `hidden_guides` "zstyles"), on top of the 🎨 Styles prompt tool.
- Image to image: the two-picture recipes moved to the top of ✨ Edit with words ("🧩 Two pictures → one"), new LoRA-free
  recipe 🏞 Character into scene; 🧩 Combine shows the same Picture 1 ＋ Picture 2 ➜ Result boxes (Scene / Character,
  `pairCap`); a picture dropped on box 2 with none yet goes through `addEditRefs` (so Combine gets its place box).
- 📦 Boxes (🗺 Regions layout "free", `regions.boxes` = [x0, y0, x1, y1] fractions): draw / move / resize areas on
  the region map (`regDown`), up to 8. Offered for the models that read layouts from the prompt
  (`regionsLayout`: FLUX 3, Ideogram 4, MOSS-Image); `regions.layout_prompt` writes them after ✨ Enhance (it used to
  run before, so Enhance rewrote FLUX 3's box table): FLUX 3 → text with `<obj_N>` + JSON rows (ids now `obj_N`, as
  BFL / ComfyUI's builders), Ideogram 4 → its JSON caption (high_level_description + compositional_deconstruction
  elements, `text` type for quoted words), MOSS-Image → its JSON layout (summary + items, pixel bbox from the centre,
  `abs_centralized` / `yxyx`). Formats follow ComfyUI-KJNodes' FLUX.3 / Ideogram 4 / MOSS prompt builders (read for
  the format only; no code taken, it's GPL-3.0).
- Fixed: FLUX 3's 🗺 Regions were dropped by `cleanExtras` before reaching the backend.
- Create's model-type chips and the Models tab's type list gain FLUX 3 (and MiniMax-H3 in the Models tab); a test
  checks that every catalog model type has both.

## 1.6.22

- 💡 Relight's Background choices renamed (Tools and Image to image): Mine → Character, Mine, relit → Character +
  Light, New one → All, under the heading “Relight”. Same settings underneath (`keep`, `keep_relit`, `new`).
- 🛡 Protect from Enhance: ⇄ Invert in the Tools paint bar (all Tools painting modes) and ⇄ invert beside “🛡 set”
  (`enhProtectInvert`, swaps the stored protection without repainting).
- Image to image's waiting preview and the two busy hints showed the app-wide `status` line, so the Library's
  “Deleted 2 images” appeared over a running edit. They now show `progressText` (the job's own progress, or the
  engine's last message before the first step).

## 1.6.21

- 📁 Settings → Image folder was refused with “Wait for the queue to finish” while the startup preload loaded a
  model (84 s from an external drive in a user's log), so the folder had to be picked 4–5 times. `set_images_dir` now
  only waits for real work (`busy_with_work`); a preload saves no pictures. A successful change clears the old error.

## 1.6.20

- 🧠 MiniMax-H3-Image ↔ Expand painted the new area as a blur: it keeps whatever it's shown (a green border stayed
  green, a smudged one stayed blurry). It now gets your picture as it is and is asked to zoom out to the new frame
  (`zoom_out_prompt`); your picture is found in its result at any position and 0.55–1.3× the size (multi-scale
  template matching, `locate_in`), the result is scaled and moved so your picture sits exactly in its place, and your
  original is pasted back as usual. If it can't be found clearly, the whole MiniMax picture is kept and the app says so
- 📷 Camera angle: the top-down ring and the side arc can be dragged (`camDialDown`): the yellow dot follows the pointer around the ring (azimuth) or along the arc (elevation, −30–60°); ⇧ snaps to 45° / 15°; double-click resets that dial. The card drag and scroll still work

## 1.6.19

- 🧠 MiniMax-H3-Image Expand froze an 8 GB Mac at 1280 (1024×1568 drawn plus the same canvas read as Picture 1,
  with 6 GB already in swap). Under 12 GB, Expand now caps at 1024 and reads Picture 1 at 768. New memory watchdog in
  `h3_engine._run`: if swap grows 3 GB during a stage and RAM is nearly gone (`starving()`), the worker is stopped with a
  clear message instead of freezing the computer. Preload skips H3 (it used to fail with a TypeError).
- Steadier on 8–12 GB Macs: the Tools side lane (heal, cutout, harmonize, papercut, peel) only runs beside a
  generation on Macs with 16 GB or more (`SIDE_LANE_RAM_OK`); on smaller ones those jobs queue. Two models in memory
  at once could push macOS into heavy swapping and freeze the computer.
- 🎯 Match colours (Tools): like Photoshop's Match Color. The subject is found with ✂ Cut out's finder and its light and
  colour moved to the background right around it (Lab mean / spread transfer, spreads limited to ×0.6–1.6;
  `color_match.match_subject`), or the background to the subject, or either to another picture. Strength and Light
  (how much of the brightness change) sliders; nothing is redrawn, so details stay. `harmonize` job (side lane)

- Adjust → Paint: the painted area shows as an outline (a light-and-dark dashed edge) instead of a 45 % amber fill
  that hid the change being painted; ◌ Outline / 🟧 Tint (now 20 %) / 👁 Off, and hold Option (⌥) to hide it
- Fix: an upscaler that isn't downloaded yet (UltraSharp V2…) tried to download during the job's offline pass and
  showed a raw network error ("nodename nor servname"); it now asks for the online retry, and a failed download says
  the Mac couldn't reach huggingface.co and names the upscalers already on this Mac
- Fix: ↔ Expand with 🧠 MiniMax-H3-Image came back with a green bar: it was given the outpaint LoRA's pure green
  border, which only Klein's LoRA is trained on. It now gets the smudged-edge canvas (as the fast models do) and is
  asked to paint real detail there
- 🎁 Updates (Settings → Updates, and a bar under the header): asks once whether to check daily (no answer, no check;
  never in Strict offline); Check now any time. A newer GitHub release can be downloaded (to ~/.protoartstudio/updates,
  checked against its .sha256; refused without one) and installed: a small script waits for the app to close, mounts
  the DMG, copies the app beside the old one, swaps them (the old one goes back if that fails), clears the quarantine
  flag and reopens it. A copy that isn't writable (or runs from the DMG) opens the installer instead. PRIVACY.md lists it
- 📁 Image folder: its own section at the top of Settings ("where your pictures and Library are saved") with Choose
  image folder…, Show in Finder and Use the default folder
- Models: Make default for <type> (FLUX, Klein, Pony, SD 1.5…; `opts.default_models`, Pony / Illustrious / NoobAI
  apart from plain SDXL): picking that type in Create's list picks it, and Image to image uses the default SD 1.5 /
  SDXL when it needs one. The old Make default is now ▶ Start with this (the model Create opens with)
- Fix: in a narrow window (one column) Image to image's preview was drawn over the controls (the left column, being
  sideways-clipped, sized its grid row to almost nothing); rows now take their full height and the preview comes first

## 1.6.18

- MiniMax-H3-Image (`h3_image`, family `h3`, engine `h3`): MiniMax's 33B create-and-edit model on 8 GB Macs.
  `h3_engine.py` downloads Comfy-Org's pruned INT8 ConvRot files (pinned, resumable, Hugging Face then ModelScope) to
  `<downloaded-models>/h3-image`, then `h3_worker.convert` writes a 4-bit copy (MLX affine, group 64, still rotated) to
  `~/.protoartstudio/h3-image-4bit` one tensor at a time (~27 GB). Pictures run with h3-image-mlx (vendored unmodified in
  `backend/vendor/h3_image_mlx`, Apache-2.0; its INT8 route is M5-only-fast) plus `h3_worker.patch()`: the input is
  rotated by the same H256 and multiplied with `mx.quantized_matmul`. Four short processes (prompt reader, reference
  pictures, picture model streamed per block, decoder): peak <2 GB; 1024² in 4.2 min on an 8 GB M1 (measured).
  Prompt embeddings are cached per prompt + pictures (`h3-prompts/`)
- Edit with words / Camera angle can use it (`edit_model: h3_image`): the picture and More pictures are its references,
  `h3_engine.edit_prompt` adds "Edit <Picture 1>." when the prompt doesn't name them; painted areas composite as before
- Licence gate: nothing downloads or runs before `h3_licence {accept: true}` (card in Create / Image to image);
  MiniMax-H3-Image Community License: not in the US, EU, UK or Republic of Korea; outputs can't improve other models
- H3 edits work at 768 on Macs under 12 GB (measured 1024 edit: 12 min on an 8 GB M1; each reference picture costs as
  much as the drawn one); 🧠 Full size (`h3_full`) keeps 1024
- 💡 Relight → Speed → 🧠 H3: the whole picture relit by one H3 edit from the light words (direction, subject) or a
  reference picture's light (`relightH3Prompt`: "Relight <Picture 1> … keep everything else"); no SD 1.5 model needed.
  📷 Camera angle sheets (turnarounds, expression sheets, development boards) use H3 when it's the picked edit model
- 🧠 Best quality (`h3_best`, Create): drawn at ~4 MP in the same shape and shrunk to the size asked for (MiniMax's
  pipeline never draws under 2048²; at 768-1024 the model looks soft and waxy). `drawn_at` saved in the settings
- Fix: a picture made without a starting picture went to Image to image's results when that tab was open; the
  waiting status under the spinner was unreadable on light looks (now on a dark backing)
- H3 edits take up to 15 More pictures (16 in all; Klein stays at 3; `editRefMax`), and Quick edits gain H3's
  multi-picture recipes (`H3_QUICK`): put people together, into this scene, outfit / style from picture 2, turnaround
  sheet, comic panel, product shot
- H3 reference pictures go in at the size asked for (`h3_worker.size_refs`; h3-image-mlx enlarged each to ≥1024:
  6 pictures = ~6,000 tokens a step, 44 min measured): picture 1 at the work size, More pictures at 512 (768 with
  "More pictures in more detail"). Edit work size 768 / 896 / 1024 (`h3_side`, replaces `h3_full`)
- 🧩 Compose with pictures (H3 in Edit with words): starting points (`H3_COMPOSE`: fashion try-on, people together,
  characters in a scene, person into a place, furnish a room, style & light), a role per picture (`H3_ROLES`: person,
  character, outfit, top, skirt / trousers, shoes, accessory, hairstyle, pose, place, object, style, lighting) and
  ✍ Write the prompt (`h3ComposePrompt`): "Make one picture of the person from <Picture 1>, wearing the top from
  <Picture 2>…", your own words kept after it, and what to keep the same
- 🧠 MiniMax-H3-Image presets in Create (`H3_PRESETS`, 20 layouts around your subject: exploded view, blueprint, CAD
  sheet, infographic, magazine cover, movie poster, comic page, character sheet, product ad, isometric diorama,
  sticker sheet, design sketch sheet, recipe card, surreal editorial, environment concept, tarot card, oil painting,
  watercolour, gongbi, studio portrait) and more H3 quick edits (exploded view, blueprint, CAD views, render → film
  still, map → game view), after MiniMax's showcase
- 🎲 Random prompt with H3 in Create: the picked preset (or any, with 🎲 any layout) around a subject that suits it
  (`H3_SUBJECTS` by kind: machines for exploded views, places for dioramas, characters for sheets…)
- Create's Max size switch for H3: Draft 1024 / Medium 1280 / Large 1536 / Best 2048
- Fix: going to Image to image with H3 in Create switched Create's model to SD 1.5 (it stayed after coming back):
  H3 now stays (Edit with words uses it), and any model Image to image swaps in is swapped back on return to Create
- H3 presets: press the picked one again (or ✕ None) to stop using it; 🎲 any layout is its own choice; ✕ folds the
  card away (🧠 Show H3 presets brings it back)
- H3 edit Work size also 1280 / 1536 / 2048 (about 17 / 25 / 45 min with one picture on 8 GB)
- ↔ Expand → Fill with 🧠 MiniMax-H3-Image: one H3 edit of the green-bordered canvas ("continue the scene"), lined up
  and your picture put back as with Klein; its own Work size row (768-1536)
- ↔ Expand → Fill with ⚡ the fast-engine model at the top (Z-Image Turbo, ERNIE, FLUX.1, Qwen-Image, Krea 2): the
  smudged-edge canvas (`detailer.outpaint_canvas`) redrawn at image strength 0.3 from the prompt, lined up and the
  original put back. MOSS-Image can't start from a picture, so it stays Create-only
- 🧩 Compose: your picture shows as slot 1 with its role, and the starting point's parts show as labelled drop boxes
  (👚 Top, 👖 Skirt / trousers, 👟 Shoes…; `h3EmptySlots`): a picture dropped on one gets that role. Pressing the
  starting point again turns it off. Fix: the rack look's fixed 84 px squares hid the role menus
- Quick edits (Klein and H3): 🚶 Remove people, 🧍 Remove one person (say which, or paint them), 🧹 Tidy the background
- Example prompts: a new "Comics & lettering" group (a 4-panel comic page and a character turnaround sheet for H3)
- Tests: `test_h3.py` (4-bit file layout with metadata kept, licence gate, edit prompts, catalog)

## 1.6.17

- Fix: ✨ Enhance was much slower with Z-Image Turbo than with Klein on 8 GB Macs: the fast-engine worker (~6 GB) stayed
  in memory next to the 4B prompt writer and the Mac swapped. Below 12 GB any loaded image model (PyTorch, fast engine
  or MOSS-Image worker) is put away first (`Engine._holds_model`); the next picture loads it again

## 1.6.16

- Fast-engine training ends by itself when the app goes away (`mlx_train._TRAIN_WRAPPER` watches its parent); a
  stuck trainer kept running after Stop
- Train: Z-Image Turbo on a Mac under 14 GB asks first (`trainSmallAsk`): tested on 8 GB it never got past step 1 in
  15 minutes; Klein 4B or SD 1.5 are suggested (Try anyway stays)
- Fix: Z-Image training "Could not find LoRA file 'zimage_turbo_training_adapter_v2.safetensors'": mflux's trainer
  reads that helper only from its own LoRA folder; the app copies it there (`MFLUX_CACHE_DIR` = `~/.protoartstudio/mflux-cache`)
- Fix: training on the fast engine said a downloaded Z-Image / Klein / ERNIE "isn't downloaded yet" (it looked the
  model up without the pinned revision); it also uses the model's internal-drive copy (`mlx_train._fast_copy`).
  Training errors show on the Train tab (they appeared in Create)
- 💡 Model guide cards (`MODEL_GUIDES`, `modelGuide`/`applyModelGuide`) for Z-Image Turbo (Create, Change it) and MOSS-Image
  (Create); Enhance: a `lettering` style for MOSS-Image, quoted words kept for every sentence style
  (`prompt_enhance.keep_quoted`); Image to image lists the fast-engine group first when Change it can use it
- Fixes for Change it on the fast engine: opening Image to image no longer swaps Z-Image/ERNIE… for an SD model
  (`openI2I`), and their pictures are saved as image to image (kind `img2img`, with the source and strength)
- Image to image → Change it offers fast-engine models that start from a picture (`FAST_I2I`: Z-Image, ERNIE, FLUX.1,
  Qwen-Image 2.1, Krea 2); the backend already took `init_image` on the fast engine, the list only showed SD 1.5/SDXL
- Fast engine on Macs under 14 GB: a model kept on an external drive is copied to the Mac's own drive once
  (`mlx_worker._internal_copy`, `~/.protoartstudio/fast-copies`): a freshly downloaded Z-Image Turbo read from a
  37 MB/s drive made its first step wait past macOS's GPU watchdog ("GPU Timeout Error")
- Downloads try again (3 times) after a network hiccup, e.g. "Consistency check failed: file should be of size …"
  (a file cut short); that model's partial files are cleared first (`_retry_download`)
- MOSS-Image cards on Macs under 14 GB say "8 GB version (4/8-bit)" instead of the original's "8-bit MLX"
- MOSS-Image 8 GB version: parts linked from an external drive are copied to the Mac's own drive once
  (`moss_engine.slow_parts`/`localize`): the encoder streams weights while the GPU waits, and at 37 MB/s (measured, an
  external drive) one layer took over 5 s, so macOS's GPU watchdog stopped every run ("GPU Timeout Error")
- Fix: fast-engine and MOSS-Image workers kept running after the app closed when they were mid-step (a 7 GB MOSS
  worker left behind starved an 8 GB Mac: GPU timeouts even for Klein). Workers now exit as soon as the app's pipe
  closes, and a quit they can't reach in 3 s ends them
- MOSS-Image on 8 GB Macs: the text encoder is streamed (`cpu_encode` → `_EvalEach`): its lazily loaded layers run on
  the GPU one at a time and are dropped after (~1 GB resident instead of ~7). Held whole it swapped and hit macOS's GPU
  watchdog ("GPU Timeout Error"); on the CPU it thrashed for 15+ minutes. Embeddings are cached: once per prompt
- MOSS-Image's 8 GB version comes ready-made: `moss_engine.SMALL_REPO` = brushpenbob/moss-image-sft-mlx-8gb pinned
  to commit 06f43b78 (Apache-2.0); downloaded to an external drive it is copied to `fast-copies/` once
  (`ready_made_local`, same GPU-timeout reason as `localize`);
  `small_ready_made()`, falling back to making it on the Mac. "Upload MOSS 8GB version.command" →
  `backend/tools/upload_moss_small.py` publishes the Mac's copy (hard-linked real files, model card with the
  Apache-2.0 credits and what was changed, LICENSE and NOTICE required; write token asked each time, never saved)
- MOSS-Image and Z-Image Turbo on 8 GB Macs (`min_ram_gb` 8). MOSS: below `SMALL_RAM_GB` (14) a small copy of the DiT is
  made once by the worker's `shrink` command from the compact download (`moss_small.small_spec`: 4-bit g64 with
  q/k/v/o, the text embedder and the first/last blocks at 8-bit; one layer at a time on the CPU, self-checked; the
  text encoder, VAE, tokenizer and scheduler are symlinked) in `~/.protoartstudio/quantized/`; the turbo student loads in
  bf16 there. Z-Image: encoded prompts cached (`_cache_zimage_prompts`), the text encoder dropped before the loop on
  low-RAM Macs and reloaded alone for a new prompt (`_reload_zimage_text_encoder`, whole-model reload as fallback)
- Fix: Create's ControlNet kept an SD 1.5 type after switching to Pony/SDXL and the run failed ("This ControlNet is made for
  an SD 1.5 model"); `ccTypeNow` maps it to the same kind for the new model type (openpose → union:openpose), a `family`
  watcher switches the picked button, and `createSkips` explains when there's no match
- Relight speed (`speed`: turbo ≈6 steps with the SD 1.5 LCM LoRA of Create's fast mode, its conv_in weights dropped for
  IC-Light's wider first layer (`relight.lcm_for_iclight`, `_relight_lcm_file`), LCM sampler, CFG ≤ 1.5, falls back to
  Fast if it can't load / fast 12 steps without the detail pass / standard 20 / best 30, `relight.speed_plan`; it was
  25 + a 1.5× detail pass of 25 more, ≈ 3× the work of one pass)
- Fix: brush lag with the Christmas look: its snow animated `background-position` with `mix-blend-mode` over the top
  panel (a repaint every frame); now still snowflakes (an SVG tile) behind the controls, and holiday animations pause while painting
  (`html.hd-still`). 6× CPU throttle: 24.6 → 17.5 ms per brush move (plain look 17.1)
- Fix: the picture viewer opened from Tools' Results has ‹ › (and ← →): `detailList` had no Tools list
- Fix: the text tool's session belongs to the tab it was opened in (`tx.where`, `txIn()`): a text open in Image to image
  showed over Tools' picture after Library → Send to Tools (Tools showed the Image to image picture). A new picture in a
  tab closes that tab's text session
- Fix: pictures dropped from a temporary place (screenshot thumbnail, browser, Photos, Messages) are copied to
  `imports` (`pictures.keep`, `is_temporary`; the renderer sends such PNG/JPEG paths to `image_prepare` too): macOS deleted
  the original and Text & balloons → Clear it failed with "Couldn't open that file". Missing files now get a plain
  message naming the file (`pictures.gone_message`)
- Fix: Tools' Split view redraws when its canvas is made again (`@vue:mounted`, and on returning to Tools); it was
  black until the line was dragged
- Fix: `APP_VERSION` 1.6.16 (diagnostics showed 1.6.15); `test_version.py` keeps it in step with package.json
- Security audit (SECURITY.md has the full table): `zengineer.folder` only takes known ids (an id with `../` could
  reach a folder outside); the Civitai key only goes to https civitai.com / civitai.red (`civitai.key_goes_to`); the data
  folder is made owner-only (0700) and its database 0600 (`paths.private`). Tests: `test_security_audit.py`
- 🎃 Holiday looks: Halloween, Thanksgiving, Christmas, New Year's (`SKINS` in rack.js, `SKIN_LIST` with `holiday`, a separate
  emoji group in Settings → Look). `app/renderer/holiday.css` is generated by `packaging/skins/build_holiday_css.py` (all
  art original SVG): colours, themed lamps (`.led`, the launch screen's lamps), stickers on fixed spots of the top panel
  (`.holiday-deco`, `.holiday-corner`), Christmas snow, and themed VU meters (Halloween jack-o'-lantern, Christmas snow
  globe: `.vu-holiday` in `RackVu`, lit by `--vu` progress, with a progress line)
- Text blending modes (`blend`, `ProtoText.BLENDS`, the canvas's `globalCompositeOperation`): a blended text is drawn whole
  on its own sheet and composited once (so its outline and fill don't blend with each other); the preview draws the
  picture under the text when any text blends
- Text: Opacity moved under Colour (always shown); text chips are dark keys (lit when picked), readable on light looks;
  plainer Wrap round hint
- ✥ Free transform for text (`tx.free`): draggable corner pins (`quad`, offsets in text sizes on top of the slider
  perspective, `quadOf`), slant bars and a warp handle on the picture; `ProtoText.geometry` / `toLocal` place them and turn
  the pointer back into the text's frame; ↺ Reset shape
- Image to image: the right side (preview) is sticky with its own scroll, like the Tools picture
- 📐 Text perspective (`perspH`, `perspV`): a projective map from the flat text to a four-sided shape
  (`squareToQuad`, Heckbert), drawn as a grid of small affine cells overlapping by a pixel (no clipping, so no seams);
  combines with a warp (warp first, on a taller canvas)
- 🔤 Replace text → **Text & balloons** (Tools module and Image to image mode): an always-visible *Add to the picture* row
  (✏️ Words and every balloon, `txQuick`) opens the text tool on the picture as it is and adds the text or balloon at once;
  Find / Clear / Type moved under *Replace words already in the picture (optional)*
- Replace text: turn a text with a handle (the green dot, like balloons), slant (`skewX` / `skewY`, CSS `skew` in the
  pick box, `ctx.transform` when drawing) and warp (`warp`: bottle / bulge / wave / rise, `warpAmt`): the text and its
  effects are drawn flat on their own canvas (`layerBody`) and bent onto the picture in 2 px columns (`warpOnto`); only
  the words bend. The effect sections are three button-style headers (Outline & shadow · Bevel, glow & colour ·
  Turn, slant & warp); `.mod-more > summary` styled as a button everywhere (it was plain text in Image to image)

## 1.6.15

- Powder (Light) easier to read: a deeper cornflower (`alu` [74,118,200], plate #4a76c8: white text 4.5 : 1, was 2.8 : 1),
  pure white text, white links with a yellow underline, and dark words on lit (yellow) switches and chips again (the
  skin's white `label` rule had turned them white)
- Replace text: text effects. Bevel & emboss (raised/pressed, light angle, softness, highlight/shade colours), inner
  shadow, outer glow, second outline, two-colour gradient fill, drop shadow colour/direction/softness, arc, ALL CAPS,
  and ready-made looks (Comic SFX, Chrome, Neon, Pressed). The preview is now a canvas drawn by the same code as the
  saved picture (`text_tool.js` `draw()`), so what you see is what is saved; a new text copies the last one's effects
- Replace text: balloons and shapes turn (`rot`: a turn handle, an Angle slider; the tail tip stays put; corner
  handles and resizing follow the turn)
- Powder look (`data-skin="powder"`, ported from ProtoArt Dandelion's palette): cornflower-blue powder coat (Light) /
  burnt orange (Dark), white printing, yellow lamps; Settings → Look on one row (Match macOS first; `.look-row .seg`
  no longer wraps; swatch-only themes and icon-only Tips/Sounds/SFW on narrower windows)
- Patchbay rows: seven jacks a row (`PATCH_PER_ROW`, `PATCH_ROW_Y`, `patchH`), the panel grows downwards
- Tools rack: `.module-rack { align-items: start }`, Relight's finishing options in a `details`
- Tools Split view: `cmpDraw` draws again when its canvas was replaced or a picture wasn't ready (it stayed black
  until the line was dragged)
- Relight finishing (`relight.finish`): full-size results (Real-ESRGAN general x4v3 back up to the original's crop),
  Mine, relit with depth shading (`depth_shading` from Depth Anything V2 small normals), a cast shadow away from the
  light (`cast_shadow`, light from the chosen side or the bright side of IC-Light's background), Blend in
  (`blend_in`), Warmth and Light colour (`warm_and_tint`); Relight mode in Image to image; shorter Relight labels and
  wrapping light ideas (they stuck out of the module)
- Downloads: `net.curl_download` resumes a `.part` file and reports MB of MB (the upscalers); `net.hf_progress`
  reports a Hugging Face download's progress (IC-Light)
- Patchbay: Keep only the final picture (the in-between pictures to the macOS Trash)
- 📋 Copy diagnostics (error boxes, Settings → Backend log): version, Mac, error, log tail; user name, e-mails and
  keys removed
- `packaging/ui_smoke/smoke.js`: Playwright check of every tab and Image to image mode with a pretend backend,
  reporting cut-off or overflowing controls; `tests/test_ui_copies.py` keeps the two Replace text control blocks equal
- Three original comic fonts made for Protoart Studio: Protoart Speech (regular and bold), Protoart Kaboom and
  Protoart Chatter (`packaging/fonts/build_comic_fonts.py`: hand-placed letter skeletons drawn with a round, square or
  bouncy pen and merged into clean outlines; SIL OFL 1.1), first in Replace text's Font list and used by the balloons
- Replace text: a bundled comic lettering pack (12 SIL OFL / Apache 2.0 fonts in `app/renderer/assets/fonts`, licences
  beside them), the Mac's installed fonts in the Font list (`fonts:list` IPC, `system_profiler SPFontsDataType`), any
  family name accepted (`ProtoText.stack`), corner handles to resize a text or shape, and 💬 balloons & shapes
  (speech, thought, shout, whisper, box, caption, burst; SVG paths shared by the preview and the saved canvas, drawn
  under the text, with a draggable tail), in Tools and Image to image
- Double-click a `.mod-val` number to type a slider's value (`installTypeIn`; `data-free` lets the text size pass the
  slider's end)
- Relight: Background Keep mine (default; `relight.place_back` composites the relit subject on the original with the
  matte), Keep mine, relit (`relight_background`: a soft per-colour light map from IC-Light's background, subject
  left out, multiplied into the original background) or New from Relight; Light like a reference picture (IC-Light `iclight_sd15_fbc`, 12-channel conv_in, the
  reference's latent concatenated and used as the start picture); the Relight button moved into the module foot (its
  hint no longer sits under a screw); two light ideas (winter snow, rainy manga Tokyo)
- Patchbay: TILED, RELIGHT, CUT OUT and PAPER modules
- Make 3D removed from Tools for now (it never completed on an 8 GB Mac); its backend code stays unused. How to and
  Troubleshooting entries removed; What's new says where its downloads can be deleted
- Relight: 512 only on Macs under 12 GB RAM (UI buttons disabled with a note; the backend clamps too)
- Photo info: an "Upscaled" line (⏩ Instant · upscaler · factor, or the enhancer's solver / factor / steps); the instant
  4x-UltraSharp path records `upscaler`; the Sampler line is hidden when a picture has none (imported)
- Make 3D: Hunyuan3D's DINOv2 image-encoder weights renamed from transformers 4 to transformers 5 names while loading
  (`mesh3d_worker.dinov2_new_names`: query/key/value -> q/k/v_proj, output.dense -> o_proj, SwiGLU weights_in split
  into gate_proj + up_proj, weights_out -> down_proj), fixing "Error(s) in loading state_dict for SingleImageEncoder"
- Relight: `_tune_for_size` before each pass (attention slicing, VAE tiling at 960 px): it swapped to a standstill on
  8 GB Macs ("frozen")
- Models tab header: the 15 family buttons became one grouped "All model types" select, the three Add buttons one
  "+ Add a model…" select (`SHOP_FAMILIES`, `addModelFrom`)

## 1.6.14

- ⏩ Instant upscalers: Real-ESRGAN x4plus, x2plus, general x4v3, x4plus Anime 6B and AnimeVideo v3, plus 4x-AnimeSharp
  (Kim2091, CC BY-NC-SA 4.0) and 4xNomos8kSC (Phhofm, CC BY 4.0) (`postprocess/realesrgan.py`: RRDBNet with a 2×
  pixel-unshuffle variant, SRVGGNetCompact, and the old ESRGAN layout; .pth or .safetensors; weights downloaded from each
  author's release on first use, sha256-pinned, curl first). Troubleshooting entry for failed upscaler downloads.
- ⏩ Instant: 4x-UltraSharpV2 (DAT2) and UltraSharpV2 Lite (RealPLKSR) by Kim2091 (CC BY-NC-SA 4.0) and
  4xNomosWebPhoto RealPLKSR by Philip Hofmann (CC BY 4.0). Network code from spandrel (`postprocess/sr_arch.py`: DAT,
  RealPLKSR, DySample; inference only, no einops / timm; settings read from the checkpoint), run in float32, with a CPU
  fallback if the GPU can't run it. The Upscaler buttons became a grouped list (For everything / Photos / Anime) with
  each one's speed, plus ⚡ Fastest and ★ Best quality quick picks like the sampler's.
- Image to image → 🔤 Replace text mode (`i2i_mode: "text"`): Find (Florence-2) / Clear (heal job) / Type, with the
  Tools Typesetter's controls and stage (shared `tx` state; the stage in the i2i preview, saved into `i2iResults`).
  Selecting text in other modes offers to switch to it

- Train: fast-engine LoRAs for FLUX.2 Klein 4B / 9B and Z-Image Turbo (`mlx_train.KINDS`, mflux targets from its
  examples; Z-Image's training adapter fetched in the app first); RAM limits warn instead of blocking; FLUX.1 / MOSS
  explain why they can't be trained
- Pony / Illustrious / NoobAI / Animagine / SDXL as separate kinds (`sdKind`): model filters, "Your …" groups, Train groups
- Civitai `family_of`: Pony V7 (AuraFlow), NoobAI before Illustrious, Animagine, Klein, Krea 2/3, Z-Image, Qwen, FIBO,
  Anima, MOSS, Chroma / HiDream / other image, video
- `net.ensure_downloads_work`: always curl on macOS (VPNs that accept the connection then abort it, Errno 53);
  Make 3D downloads only `config.yaml` + `model.fp16.safetensors`
- Make 3D: the worker gets the downloaded snapshot's own folder (an absolute path) as the model path, so Hunyuan3D's
  `smart_load_model` doesn't call `snapshot_download` for the whole subfolder offline (IncompleteSnapshotError on
  `model.fp16.ckpt`)
- ⏩ Instant's upscaler list and quick picks fit the Enhance module (they were cut off at its right edge)

## 1.6.13

- 🧊 Make 3D setup: libraries are picked from PyPI's JSON (newest release with a wheel for this Python on Apple Silicon),
  downloaded with curl (sha256 checked) and installed with `pip --no-index --no-deps --target`; the model downloads in the
  main process (curl-routed when Python is blocked), the worker runs offline. pip's own connections failed behind a VPN
  (`[Errno 9] Bad file descriptor`), leaving setup stuck

## 1.6.12

- 🧊 Tools → Make 3D: Hunyuan3D 2 mini shape model (`tencent/Hunyuan3D-2mini`, `hunyuan3d-dit-v2-mini`, fp32 on MPS) in a
  short-lived worker (`mesh3d_worker.py`); `mesh3d.setup` fetches hy3dgen from a pinned GitHub commit and pip-installs
  einops/trimesh/scikit-image/pymeshlab into `<data>/hunyuan3d/site` (after the app's own packages on `sys.path`);
  floater / degenerate-face removal, face reduction, .glb + .obj + a numpy/PIL shaded preview; licence acceptance required
- 💡 Tools → Relight: IC-Light (fc) on the user's SD 1.5 model: `postprocess/relight.py` (8-channel `conv_in`, offsets
  merged tensor by tensor from `lllyasviel/ic-light` `iclight_sd15_fc.safetensors`, hooked UNet forward with
  `concat_conds`), `engine.relight` (BiRefNet matte on grey, direction gradient start at 0.9 strength, DPM++ 2M SDE Karras,
  cfg 2, 25 steps, optional 1.5× second pass at 0.5); the patched model is cached as `("relight", id)`

## 1.6.11

- Fix: the engine's first `ready` no longer rejects pending calls (the start-up `init()` requests, queued in the engine's
  stdin, were rejected, leaving the model list empty with "The engine restarted before this finished"). Lost calls are
  now ended in `onEngineExit` / `forceStop` (`endLostCalls`), queued jobs excepted (Force stop re-adds those)

## 1.6.10

- 🎞 Create → Film: 38 film / camera / damaged-film looks (`FILM_LOOKS`, our own wording) applied as prefix + suffix with an
  opposite-look negative, reversible
- The two-photo reunion example switches to Image to image → Edit with words (Create and Image to image keep separate prompts)
- 📒 Saved → example prompts (`EXAMPLE_PROMPTS`, 16 sentence prompts in `EXAMPLE_GROUPS`, incl. a two-photo reunion for Edit
  with words); eight join ✨ Enhance's extra examples for the bigger writer, which now gets 3 of them at random per press
- 🎬 📷 Camera angle layout `devboard`: a character development board (hero portrait, 5-view turnaround, 6 head studies,
  swatches, material close-ups, silhouette) in one Klein edit, condensed from a full art-direction brief to fit Klein's prompt

## 1.6.9

- Segmented buttons (`.seg`) wrap onto a second row instead of being cut off at a card's edge in narrow windows
  (Train → What do you want to make?, Merge LoRAs → Model type)

## 1.6.8

- Pending calls are rejected when the engine sends `ready` again (they were orphaned on a restart, leaving recipe
  downloads on "Downloading…"); `downloadEditRecipe` re-checks the LoRA list after an error, names compared
  case-insensitively
- ✂ Cut out finders: `postprocess/cutout.FINDERS` adds rembg's ONNX models (isnet-anime, isnet-general-use,
  u2net_human_seg, u2net; MIT tool, Apache-2.0 models) downloaded from rembg's GitHub release on first use (curl first),
  `finder` argument on `cutout`; cache key includes the finder
- 😀 📷 Camera angle layouts `expressions` and `turn_expr` (`camPrompt` gains an expressions list; `EXPRESSIONS`, up to 12)
- 🧩 Train → Build a training set from one picture: Klein `edit_words` jobs for 10 angles, 6 expressions and 5 scenes,
  then `train_set_make` copies them with caption files into `<data>/training sets/<name>` and selects it
- 📷 Angles button on Library tiles and in the viewer (`useForAngles`)

## 1.6.7

- Settings → Image folder didn't take effect: the `images_dir_set` command's `if` line was missing in `handle_quick`
  (the call fell through), restored
- `paths.ensure_dirs` no longer stops the backend when a folder in the data folder is a Finder alias, a file or a link
  to an unplugged drive (images then go to `images (Protoart)`; logged)
- ⬇ Ask before downloading a model (`downloadCheck` in `runJob`: generate / compare / preload / edit_words, ERNIE poses'
  Klein; `dlAsk` box with size, licence, downloads folder and free space; Settings → Options switch,
  `protoart.askDownloads`)
- 🧑 Head swap recipe (BFS Best Face Swap Klein 4B / 9B LoRAs, MIT, `lora_hf_download` job with an allow-list,
  `RECIPE_HF_LORAS`); `head_swap` and `replace_subject` results go through `_swap_safeguard`
- FIBO 2.0 (Bria) on the fast engine (mflux 0.24 `Fibo2`, generic loader): `fibo2_turbo_mlx_q4` (Edit Turbo, 4 steps)
  and `fibo2_dev_mlx_q4` (Dev, 30 steps, cfg 5), official gated repos shrunk to 4-bit while loading, 24 GB minimum,
  CC BY-NC 4.0; family `fibo2` in the model groups, filters and LoRA families; no image to image
- 📦 Settings → Model files the app keeps: `store_move` job moves LoRAs, embeddings, checkpoints, VAEs, ControlNets,
  8-bit copies and converted models (`paths.STORE`, new `EMBEDDINGS_DIR` / `CONVERTED_DIR`) to `<drive>/Protoart
  models` or back, entry by entry with progress, re-pointing references with `relink_folder`; `model_store` setting
  applied at start (`paths.apply_store`; a missing drive falls back with a warning); `store_info`; refuses a place inside a
  folder the app already reads (LoRA / model / embedding folders, main folder) so nothing is listed twice
- ✨ Enhance with Z-Engineer V4 / V6 (`zengineer.py`, BennyDaBall, Apache-2.0): one-time `zeng_setup` job downloads
  the full-size model, converts it with mlx-lm to 4-bit MLX in the downloads folder (`protoart-mlx/`, moved with it) (in the picture reader's environment, mlx-lm
  installed if missing) and deletes the full-size download; `zeng_status` / `zeng_remove`; `writer` in
  `enhance_prompt` (Settings → Options → ✨ Enhance writes with, `protoart.enhanceWriter`); natural-language styles only
- ✨ Edit with words quick edits (`EDIT_QUICK`: repair & colourize, repair B/W, colourize, sharpen)
- README: Terminal `xattr` alternative for the first launch (after a checksum match), keep the app on the startup disk,
  keeping models and pictures on an external drive, "the backend is not running"

## 1.6.6

- 🧍 Pose library pictures download with curl first (`poselib._fetch`; Python's own connection was cut on a Mac
  with a VPN: Errno 53), thumbnails several at once; picker: ✕ for ones that failed, ↻ Try again, double-click to use
- 🦴 Follow a pose on the fast engine (Create, `poseFast`): `pose_image` (Create's ControlNet picture) makes
  `Engine._klein_pose_pass` draw each prompt with FLUX.2 Klein in the pose of the picture (`image_paths`, `POSE_PROMPT`;
  Klein's output size follows the pose picture's shape, `_pose_size`); for ERNIE the Klein picture is the starting
  point of an ERNIE image-to-image pass (`pose_ernie_change`, default 0.55). The 🧍 Pose library fills it in too
- ✨ Enhance prompt: uses Qwen3.5 4B (`vlm.chat`, now with sampling: temperature / top_p / repetition penalty passed
  to `vlm_worker`) when the picture reader is set up, with varied examples (`MORE_EXAMPLES`, `vlm_question`); a random
  creative direction per press (`ANGLES`); the small enhancer samples hotter with `no_repeat_ngram_size=3`, retries
  once from another angle when the answer mostly echoes the prompt (`repetitive`); repeated sentences / tags removed
  (`dedupe_sentences`, `dedupe_tags`); system prompts ask for specific new details and no repeated words; pressing
  Enhance again on its own answer rewrites the original prompt (`_lastEnhance`)
- ✨ Edit with words recipe 🦴 Copy pose (Copy Pose [Qwen & Klein] LoRA, 4B / 9B, from Civitai on request)

- ▶ Continue a stopped training: `trainer.remember_stop` / `stopped_info` / `continue_args` (`train_stopped.json` in the
  data folder), `train_stopped` / `train_stopped_forget` commands, `continue_stopped` in `train_lora`, the Train tab's
  ⏸ card (`loadStoppedTraining`, `continueTraining`). SD 1.5 / SDXL continue from the `-stopped-step` LoRA for the
  remaining steps; ERNIE (fast engine) resumes mflux's checkpoint (`--resume`, optimizer included), saved every 50
  steps (`build_config`), older checkpoints pruned, the work folder moved out of `tmp` (`train_work/ernie`)
- 🧍 Pose library (`poselib.py`, `data/shisei_poses.json`: Shisei's "general" poses, CC0, pinned commit; pictures
  fetched from GitHub on first use and cached in `poselib/`): `poselib_list` / `poselib_thumbs` / `poselib_get`,
  Create → 🎛 ControlNet → 🧍 Pose library (🦴 Pose from the photo or line render, 🧊 Depth from its depth map with
  `already_map`); ＋ Add your own (`poselib_add` / `poselib_remove`, copies in `poselib/mine`, listed as ★ My poses)
- ✨ Edit with words two-picture recipes (`EDIT_RECIPES`: Mid Transformation, Replace Subject 4B / 9B LoRAs downloaded
  from Civitai on request, never bundled); `recipe` and `loras` in `edit_words`; Replace subject results go through
  `Engine._swap_safeguard` (shared with face swap)
- Queue: a running job without step progress shows the engine's last status, not the app's own notes ("Deleted …")

## 1.6.5

- 🔤 Type: ＋ Add text button and a hint for several texts; clicking an empty spot always adds a new text (it used to only
  deselect); an untouched new text is dropped; the typing box takes the keys after the click (`txAdd`)
- Tools picture jumping between two sizes (Type text and elsewhere) when macOS shows scroll bars always: `scrollbar-gutter: stable` on the Tools picture column and the other scrolling panes

## 1.6.4

- 🔤 Find the text returned an opaque black/white mask, stamped as paint over the whole picture (Clear it then filled
  everything): `find_text` now returns an RGBA selection like 👤 Subject's, and `asSelection` normalises any picked area
- Tools split view drawn into one canvas (`cmpDraw`): the clipped overlay `<img>` flickered on busy Macs
- Tools paintings kept apart (`tool.paintFor`, `toolMasks`, `toolPaintStart/Keep/Stop/For`): Remove, Enhance's area,
  Protect from Enhance, the patchbay's Protect; painting tools moved under the picture (`.tool-paintbar`)
- 🙂 Keep faces skips faces gone from the result and faces under 4.5 % of the short side (`Engine._faces_to_keep`)
- Queue time left for running non-generate jobs from their progress (`jobEtas` uses `genLeft`)
- 🧴 👤 Select the skin (`adjSelectSkin`: YCbCr skin ellipse, Skin match, optional Cut out subject mask)
- Depth map Threshold / Near white (`controlnet.depth_levels`)
- Create's ControlNet types loaded at start; Adjust save buttons wrap (`.adj-actions`) with the enhance time
- ⚡ New fast-engine catalog entries (greyed out under `min_ram_gb`): FLUX.2 Klein 9B (16 GB), Z-Image Turbo (16 GB),
  Qwen-Image 2.1 / 2.1 Turbo (24 GB, Turbo needs mflux 0.24 via `mflux_min`), Krea 2 Turbo (32 GB), all pinned revisions
- `mlx_worker`: generic loader (`GENERIC` family → `module:Class`, or a spec's `mlx_class`, restricted to the `mflux`
  package) using `ModelConfig.from_name`; FLUX.2 9B/base names; new families in `loras.FAMILIES`, the frontend
  (`FAMILY_LABEL`, `SD_FAMILIES`, `NEW_FAST`, model groups and filters)
- Fast engine pinned to `mflux==0.24.0`; existing installs update once (`MlxEngine._update_if_needed`, retried daily offline)
- ✨ Edit with words can use Klein 9B (`edit_model`, flux2 MLX models only; outpaint stays on 4B)
- Future models: `model_hub.inspect` recognises fast-engine (MLX) repos by name (`FAST_ALIASES`) and pins the revision;
  `fast_models.json` in the data folder (`model_hub.fast_file_models`) lists any fast-engine model, validated
- 🙂 Face detailer: per-face prompts (`||`, left to right), max faces, min face size %, confidence, mask grow / blur,
  include the hair (`detailer.face_prompts`, `face_crop(grow, blur, hair)`)
- Resilience: `tmp_cleanup` (data folder `tmp`, items older than a day) at start; saved forms / presets / training
  settings merged with defaults (`mergeDefaults`); brush rings moved directly instead of through reactive state;
  `createSkips` note above Generate

## 1.6.3

- 🔤 Replace text: `vertical` layers (columns right to left, upright letters one em apart; HTML preview built as columns by
  `ProtoText.columns` so it matches `draw`), ⟲ 90° button
- 🔁 Face swap check: the result and its mirror image averaged, blocked at `nsfw.FACESWAP_THRESHOLD` (0.8) instead of 0.5
  (plain portraits often scored 0.5–0.7); the score is logged
- 🧴 Skin texture: an Adjust filter (`skin` shader: seeded procedural pores of varying size and depth, fine bumps, optional
  freckle clusters; mid-tone weighted, shading only) that starts in paint mode (`paintFirst`); 🧴 Skin texture brush
  buttons in Tools and Image to image (`openSkinTexture`)
- 🔁 Face swap ✚ Mark by hand in steps (eyes → nose → mouth, ✓ Done / Skip; click or paint: a stroke's middle, or a mouth stroke's ends, become the points), draggable markers, missing points filled
  in from ArcFace template proportions (`swapFivePoints`); marks are `{eyes, nose, mouth}`
- 🎛 ControlNet in Create (`form.cc`, `.cc-sec`, `ccTypes`, goal buttons `ccGoals` / `ccPick` with `CN_GUIDES` settings,
  `ccPreview` via `control_preview`): `createArgs`
  sends `control` + `control_image` (Create's own size); "Which one should I use? → Use ControlNet…" stays in Create
- ✨ Edit with words: one progress bar for the whole job (`phase` in `edit_words`' `on_event`: `_more` / `_next`
  add each 🙂 Keep faces pass and each camera retry to the same total), clearer Keep faces status and hint
- 🛡 Protect from Enhance (`patch.enhProtect`, `patchProtect(on, "enhance")`, `enhProtectArgs`): `protect` mask on
  `postprocess` enhance (alone, Run chain and the patchbay's ENHANCE); `Engine._enhance_protect` puts the picture as
  it was (upscaled) back there with a soft edge
- 🎚 Adjust: Dehaze (dark-channel haze estimate, `dehaze` shader), Texture (small-radius midtone local contrast),
  Color mixer (`mixer` shader, 8 hue bands × hue / saturation / luminance, `mh_` / `ms_` / `ml_` keys), Color grading
  (`grade` shader: shadows / midtones / highlights hue + amount, balance); sections can start `folded`; paint layers
  get `opacity` (`layerOp` in `pointMask`) and their own remembered brush size / strength (`adjLayerBrush`)
- 🔤 Replace text (Tools module `#rack-text`): 1 · Find the text (`txFindText` → `selAutoText`), 2 · Clear it
  (`toolHeal`), 3 · Type (`tx` state, `text_tool.js` `ProtoText.style` for the HTML preview and `ProtoText.draw` for
  the full-size canvas, same maths); saved through `adjust_save` with `editor: "Text"` (kind suffix `text`,
  `settings.text.layers`)
- ↻ Continue training a LoRA: `trainer.read_resume` (rank from the tensors, alpha from `ss_network_alpha` or the
  `.alpha` keys, attention/full and text encoder from the keys) and `load_resume` (Kohya `lora_unet_`/`lora_te_` or
  diffusers `unet.`/`text_encoder.` keys copied into the fresh PEFT adapter); `ss_steps` adds the earlier steps;
  Train → 3 · LoRA `train.resume` picker (`trainResumeList`, same family), name `…-more`
- 🔁 Face swap: `more_faces` (up to 4, ArcFace identities averaged, `FaceSwapper.identity_of`), `which` as a list of
  indexes (👆 Pick faces, `faceswap_faces` job → normalised boxes), `marks` (✚ Mark by hand: 5 points per face,
  eyes/nose/mouth corners, sorted left→right) used instead of detection; `faceswap.find_faces`
- ⚥ Swap gender (`gender_swap.js`, `swapGender`): gendered words, plurals, Danbooru tags, her → his/him heuristic
- Detail with a LoRA: own model (`post.det.model`, `detModels`, `detModel`, `detLorasAll`); sampler / VAE / CFG reset
  when its family differs from Create's
- ✨ Enhance → 🖌 Only a painted area (`tool.enhArea`, `mask` arg): `Engine._enhance_area` crops to the painting
  (+6 % room), enhances that, `_enhance_area_paste` puts it into the upscaled whole with a soft edge
- Run chain lists the hidden patchbay chain and runs it (`.run-patch-list`)
- 📄 Paper cut-out live preview from the backend (`papercut_preview`, quick thread, cached matte, ≤ 720 px);
  ✂ Cut out preview applies Clean up (`cleanBits`) and Crop
- Image → prompt: Metal / MPS out-of-memory falls back to Florence quick describe (`_out_of_memory`)
- Tiled upscale progress per tile; `engineStatus` (backend status lines) reset when the running job changes, so
  "Deleted…" no longer lands on the queue line
- Errors are shown on the tab whose job failed (`errorTab`, `errorHere`); Tools' live preview only for Tools' jobs
  (`toolPreviewMine`); sampler chips wrap; Select text no longer needs the mask canvas (`selStampOffscreen`)

## 1.6.2

- Image to image → Earlier results: “· N pictures · clear all” beside the heading (`clearI2iResults`, like Create's)

- 📷 Camera angle turns further: `camPrompt` says what each of the 8 directions shows (`CAM_SEE`) and keeps only "Same character, outfit, colours and art style; change only where the camera is" (1.6.1's long keep-list made Klein barely move the camera); no "the camera has moved" line for the front view
- The picture viewer's ‹ › arrows sit on the edges of the picture box (half on it) instead of out by the window's edges (the box is at most 1200 px wide; `.detail-nav` positions use that)

## 1.6.1

- 📷 Camera angle: `camPrompt` no longer names black and white (it made Klein drop the colours), and `edit_words` retries once in colour when `compose.turned_grey` (chroma of the result < 35% of the original's), noted as `camera.colour_retried`
- ⇄ Invert in every mask editor
- Image to image's sampler picks on two labelled rows (`chipLabel` drops the bracketed notes)
- Create's ↺ reset all / undo / presets / ↺ reuse keep Image to image's picture and settings (`I2I_FORM_KEYS`, `I2I_PICTURE_KEYS`)
- The duplicate `form.init_image` watcher (the picture's size was never measured) merged
- `.lora-row` columns no longer crop the ✕
- A Tools module's `⚙` patchbay badge no longer squeezes its title

## 1.6.0

- 🔨 `Rebuild installer.command` (double-click): runs every backend self-test (`packaging/run_tests.py`, offline),
  asks before building if any fail, then `make_dmg.sh`; logs to `tests.log` / `dmg.log`, plays a sound and shows the
  new DMG and its SHA-256 when done
- 🧩 Combine (Image to image mode `combine`): the scene + up to 3 pictures to add, through `edit_words` with a
  `combine` dict (`postprocess/compose.py`, `Engine._combine_prepare`): optional BiRefNet cut-out of each picture
  (the reference Klein sees is the cut-out on white, cropped to it), light matching, and the prompt built by
  `combine_prompt` (picture 1 = the scene). ✋ I'll place it: normalised boxes dragged on the scene (`place-box`,
  `placeDown`), each cut-out fitted in its box standing on the bottom edge, pasted, and only the area around it
  (`blend_area`, with room for a contact shadow) redrawn; the rest is the original. Saved as kind `combined`
- 💡 Match the scene's light (`compose.match_light`): LAB mean / contrast transfer towards the scene (or the area
  around where it's placed), the subject's own colours and shading kept, strength slider
- Samplers: `dpmpp_2m_sde_exp`, `dpmpp_3m_sde_exp`, `dpmpp_2m_lu`, `euler_beta`, `sa_solver` (with recommended steps;
  an older diffusers without a class falls back to the default); picks show 3 fastest + 3 best quality, no overlap
- More testing fixes: per-tab queue lists (`queueHere`, `jobTabOf`) and live previews; `currentTab` set on start so
  jobs are filed under the right tab; Space can't scroll Tools / Image to image (held keys repeat); Camera angle panel
  check (`compose.panel_seams` / `largest_panel`): one retry with another seed, then the biggest panel; prompt keeps
  clothes colours; Paper cut-out live border preview (`paperPreview`, chamfer distance); ★ detail LoRAs
  (`opts.detail_loras`, name guesses); Model merger moved to Train (mode `models`); 🔤 Text selection (`find_text`,
  Florence-2 `<OCR_WITH_REGION>`); Adjust own-settings layers folded under their filter (`adjSelectLayer`); model
  kind filter in Create; Random prompt mixes in Ideas (`rnd.ideas`), now also for sentence models (FLUX, FLUX.2, ERNIE, MOSS: an "Extra details" sentence, skipping framing/hair/eyes they already set) and for animals/scenery (framing and style only), with the picks named in the status line; the Images fader's readout is typeable (`RackFader` `typeMax`, Images up to 64; the engine's cap went from 16 to 64); error boxes above the pictures get a ✕ (`.error-box.closable`); the NSFW **Show picture** button kept its centring when pressed (`.nsfw-reveal:active`); 🗺 Regional prompts and 🖼 the image prompt switch each other off (watchers on `form.regions.on` / `form.ip_adapter.image`, the other one parked in `ipaParked` / `regionsParked` and put back, with a `.mutex-note`), so the engine's "can't be combined" error no longer reaches users; viewer ‹ › beside the picture
- 📚 Ideas (Create prompt tools): `tag_dictionary.js` (window.TAG_DICT, 11 categories read from Corneo's visual
  Danbooru tag guides, safe-for-work entries only), chips to add, 🎲 Suggest one / 🎲 Mix; 🎲 Random prompt
  (tags and sentences) draws from it too
- 🙂 Keep faces (Edit with words, `keep_faces`, default on): `_klein_faces` finds faces (RetinaFace) and redoes each
  close up (`detailer.face_crop`, the original crop as both pictures), colour-matched and pasted back; small pictures
  are worked on at up to 2× and keep the bigger result when nothing was painted. Embedding roles (`embedding_role`,
  library setting `embedding_roles`, checkpoints share their embedding's role): Train → Use it in, Models →
  Embeddings ✏️ / 🚫, right-click in Create
- Fixes from testing: Camera angle prompt asks for one single view (no panels / split / extra copies); Make: one angle
  or 🔄 all 8 around (Around greyed out, one shared seed), ↺ Reset camera, Picture layout (one view / 🗯 comic panels /
  🧍 character sheet), kind `camera_angle`; ⇄ Convert (enhancer styles `to_tags` / `to_natural`, LoRA tags kept);
  Create and Image to image keep their own LoRAs (`create_loras` / `i2i_loras`, swapped with the prompts); pictures go
  to the tab their job was started from (`jobTab`), Tools jobs (cut out, paper cut-out, layers) stay out of Create;
  Library details: Made with + LoRAs (or none); embeddings split into prompt / negative by name (`is_negative_name`);
  the app's `.union-promax` link folder isn't listed as a user ControlNet, clearer Union message; Tools picture panel
  sticky; ↺ module buttons don't cover titles; the Generate bar stays above the Images fader; Cut out says the
  download is first-time only
- Models that need more memory than the Mac has (`enough_ram` false) are greyed out and can't be picked or downloaded
  (`ramBlocked`: Create list, Image to image and chain selects, start-up preload, Models tab), unless Settings →
  Load anyway (`force_load`); a saved model that's too big is swapped for one that fits. MOSS-Image docs: 16 GB
- 📷 Camera angle (mode `camera`): orbit card (CSS 3-D) with drag / scroll, top-down and side dials, sliders and
  preset lists; snapped to the 8 × 4 × 3 multi-angle naming (`camWords`) and sent to `edit_words` as a plain-words
  Klein prompt (`camPrompt`, identity kept) with `camera` recorded in the settings; 🔄 All 8 views queues a turnaround
- 🧅 Peel layers (mode `peel`; jobs `peel`, `peel_save`, side lane): the selection lifted onto an RGBA layer
  (optionally following the Cut out matte inside it), the hole filled with LaMa, repeatable, undo / rename / hide /
  reorder; saved as a layered .psd (`compose.write_psd`: 8-bit RGB, raw channels, Unicode names, layers cropped to
  their content) plus each layer in the Library (kind `layer`). Working files in `~/.protoartstudio/tmp/peel`,
  removed after 3 days; `peel_save` only reads files from there

## 1.5.1

- **MOSS-Image** (`moss_turbo_mlx`, `moss_mlx`; family `moss`): OpenMOSS's 5B lettering / layout model through
  moss-image-mlx (felix-ab, Apache-2.0) pinned at commit da75091 in its own venv (`~/.protoartstudio/venv-moss`,
  installed from the commit's source archive), worker `moss_worker.py` (JSON lines, progress, cancel), engine
  `moss_engine.py` (subclass of `MlxEngine`, which now takes `python` / `worker_script`). Weights
  VisualInference/MOSS-Image-SFT-MLX-compact at a pinned revision; Turbo = the pinned student + destripe adapters.
  Text to image only; low-memory staged loading; prompt embeddings cached in `moss-prompts`; the worker is stopped
  after each job on Macs under 24 GB
- Create: the Images control is a vertical studio fader (`rack-fader`); every range slider has a fader cap and a
  printed scale
- Train: problem pictures outlined with reasons (`trainIssues`: small / no caption / short caption / can't show),
  Show only these; time estimates per speed key (`ernie_fast` separate), resolution-aware, and a warning before
  trainings over 4 hours; ★ Recommended uses 300–600 steps for fast-engine ERNIE under 16 GB
- Adjust: ↶ / ↷ history (`adjHist`: setting bursts and per-stroke paint snapshots), ⌘Z / ⇧⌘Z; brush ring
- Paper cut-out: Threshold and Grow / shrink (shared with Cut out, sent as `threshold` / `grow`), outline preview
- How to shows the app's version (`APP_VERSION`)
- 🎨 Procreate files (`procreate.py`): keyed-archive document, LZO1X tiles (pure-Python decoder, bottom-up rows),
  un-premultiplied, Display P3 → sRGB via the file's ICC profile; `pictures.prepare` opens a .procreate as its
  flattened picture; `procreate_layers` job saves each visible layer as an RGBA PNG (kind `layer`)
- Cut out → 🗂 Split into layers (`cutout` mode `layers`): subject RGBA + LaMa-filled background
- Adjust: 🔒 lock the filter order (`opts.adj_order_lock` / `adj_order`, applied by `adjLockedOrder`)

## 1.5.0

- ✂ **Cut out** (Tools; `cutout` job, `postprocess/cutout.py`): BiRefNet lite (MIT, onnx-community/BiRefNet_lite-ONNX,
  pinned revision, ~224 MB, ONNX Runtime on the CPU). Modes: `matte` (a working PNG the window refines live:
  threshold / softness smoothstep, grow / shrink square max / min window, mirrored by `cutAlpha`), `mask` (a selection),
  `save` (clean small bits, edge colours from inside the subject, crop, transparent PNG or a colour). The matte is
  cached for the last two pictures. `_save` keeps RGBA pictures as PNG. Runs in the side lane like Remove
- 👤 **Subject** selection tool (key S) everywhere you paint, from the same model
- 📄 **Paper cut-out** (`papercut` job, `postprocess/papercut.py`): torn-paper sticker from the cut-out (distance-field
  border with fractal-noise wobble and a fibrous rim, paper grain, shadow, Photo / Poster (k-means) / Mono print,
  None / Paper / Picture / colour background)
- 🪡 **Puppet warp** reworked: three lit steps (choose what bends → pin and bend → blend and save); mesh overlay
  (`PuppetEngine.mesh`, only over the subject); modes Rigid / Normal / Distort (MLS rigid / similarity / affine);
  Density; Expansion and Feather (`shapeMatte`); Show background; joints (a pin's `rot` adds four helper control points
  that turn with it; turn handle, ⌥ + drag, Rotate slider, auto); ↶ / ↷ undo history (⌘Z, ⇧⌘Z), Enter saves, Delete
  removes; the filled background is blended in with a soft grown mask (no outline where the subject was); opens from
  Cut out with the subject already separated; tooltips on every button
- 🎚 Adjust: **own settings per point or painted layer** (`p.layers[step] = [{key, own}]`; the step runs again with
  `own` and is blended in by that layer's points / paint); **Blur** filter (Blur / Soft focus)
- Tools: a ↺ reset on every module (`resetToolPart`); ↺ Reset Tools settings resets every module (Tiled upscale,
  Smaller copy, Merger, Convert, Remove method, Puppet warp and Adjust too), with undo
- Image to image → Inpaint: inpainting models listed first, the others greyed out (`i2iInpaintOnly`, `i2iInpaintPick`)
- Train: ★ Recommended preset by kind and model (`trainRecommended`); Pony / Illustrious and ERNIE ⚡ fast engine
  groups; learning rate 0.00003
- Create → 🗺 Regions → Templates (`REGION_TEMPLATES`): ten layouts with example prompts and a fitting size
- Tools → Image → prompt takes a dropped picture (`promptCardDrop`); Image to image's ✕ Clear selection / ⇄ Invert
  moved onto the Add / Subtract row; Models tab cards clamp long names to two lines and align their buttons;
  DiffusionBee model labels are unescaped (`_readable`: "%20" → space); seven selection tools on one row
- Fixes: [ ] showed the brush ring in the middle of the picture (it now stays under the pointer); Space didn't pan
  while a button had the keyboard; Convert's base list overflowed its column (`min-width: 0` on rack modules)

## 1.4.2

- Puppet warp: **✂ Separate the subject** (`pwSelectSubject` / `pwUseSubject`): the selection tools pick the subject;
  `heal` with `temp` + `grow` fills what's behind it (LaMa, not saved to the Library); `PuppetEngine.setSubject(matte,
  background)` draws the filled background, then only the subject, bent and cut out by its mask (blended), in the
  preview and the full-size export
- Adjust: **🖌 paint where a step shows** (`AdjustEngine.setPaint`, `pointMask` takes a painted texture as well as the
  points), Paint / Erase / Clear, brush size and strength, [ ] keys
- Enhance: **🎨 Keep the picture's style** (`keep_style`, `style_words`): no SDXLrender LoRA, more_details ≤ 0.3,
  creativity ≤ 0.25, resemblance ≥ 0.8, "photo…" negative, then `color_match.keep_tones` puts the original's broad
  colour and light back
- Edit with words and Inpaint: `color_match.match_to_original` corrects the redraw's broad light/colour to the
  original around the painted area (normalised-convolution blur of the difference) before compositing
- Convert → LoRA: resnet layers too (LoCon: in_layers / out_layers 3×3 convs, skip connections, time embedding;
  `res_kohya_name`, conv down with the layer's kernel + 1×1 up). Measured on a person model vs its closest base:
  covered 44 % → 95 %, overall kept ~28 % → ~57 % at rank 64; loads through diffusers (80 resnet layers attached).
  Person → size 64. 🔍 Find it can scan folders / drives (`models_in_folders`) and says match / sisters / none
  (`verdict`: a model is ~1.4× further from a sister than from their shared base)
- Convert → LoRA: **🔍 Find it** (`lora_base_find` job, `lora_extract.find_base`: relative weight difference over ~80
  sampled weights, .safetensors or .tdict); extraction reports `kept_pct` and `covered_pct`, and the UI warns when the
  base looks wrong
- [ ] / − + change the brush size wherever you paint
- 🔍 Zoom on Tools' picture (all its views) and Image to image's preview and painting picture (`zoom.{tools,i2i,i2iSrc}`,
  pinch / ⌘ / ⌥ + scroll, two-finger scroll, Space + drag; overlays and the brush ring account for the zoom)
- Library → Compare → ↔ Split: two pictures under one draggable line (picks which two with more than two), with zoom
- Fixes: Merge LoRAs listed nothing (a second `mergeFamily` computed property, from the model merger, replaced it;
  also `mergeJob`), now `mrgFamily` / `mrgJob`; embedding training with transformers 5 (`attach_words` via
  `set_input_embeddings`); a selection belongs to one tab (`mask.tab`, `maskIsFor`); Vectorize ✕ clear; the Library
  selection bar hides under Compare and full-window boxes sit above it

## 1.4.1

- Convert → LoRA: **What is it?** (Style / Person / Character / Not sure) tags the new LoRA as it's made
  (`content_mark` people, or the 🏷 style / character tag)
- Model → LoRA reads DiffusionBee **.tdict** models directly (`lora_extract.open_weights` / `_TDictWeights`: memory-mapped,
  one tensor at a time, original SD key names), as the model or the base. UI: **→ LoRA** next to a model in the
  DiffusionBee list, .tdict drops in LoRA mode (`cvtAddTdicts`), DiffusionBee models in its lists (`cvtModels`), the
  base guessed from the plain SD 1.5 / SDXL model (`cvtSetFile`)
- Tips on buttons that had none: Convert → LoRA size (rank 16–128), Hi-res ×1.5 / ×2, tiled upscale size, batch
  export size / format / dpi, and Image to image's ⚡ / ★ sampler picks
- Tools → Convert: **drag and drop** (`convertDrop`, paths via `webUtils.getPathForFile`): .tdict files and folders →
  `convert_list` (ticked), .ckpt / .pt / .pth → `ckpt_convert` one after another, .safetensors that are your models →
  the LoRA maker's model, then base
- Models: **💾 Keep a copy on this Mac** (right-click a `local:` .safetensors under /Volumes). `backend/local_copy.py`:
  free-space check (size + 3 GB), chunked read-only copy to `MODELS_DIR/<name>.part` → fsync → size check → rename,
  sidecars (.civitai.info, previews) copied if absent, never overwrites a different file, cancellable. `kept_copies`
  setting (original → copy). `all_models` makes the old `local:` id an alias of the `file:` copy (`kept_as`, not
  listed; old settings and queued jobs still work); the copy has `kept_from`. NSFW / People marks and a fixed type
  move to the copy; the UI moves favourite, default model, VAE choice, model defaults and chain steps
  (`renameModelId`). Trash the copy and the drive's file is listed again
- Image to image → LoRAs: the ★ favourites-only button, the order and the kind / ● People / Not People / 🏷 tag filter,
  shared with Create (one `pickLoras(search)` for both lists); ★ and ● can be set in its list
- LoRA lists: **Newest first / Oldest first**. Each LoRA row has `added` (`loras.added_time`: the later of st_mtime
  and st_ctime, so a copied or downloaded file counts from when it arrived)

## 1.4.0

- Adjust: **Bloom** filter (Procreate-style) and a Bloom look. `bloomPick` keeps the pixels above a threshold set by
  Transition (soft knee, in linear light), two Gaussian blurs (Size and 3.5× Size) give a core and a halo, screened back
  on; Burn adds the light linearly (can blow out). `withDefaults` / `fullOrder` add new filters to saved settings and
  presets (before Film Grain when that's last)
- VAE **Automatic** (Create → VAE, the default; `""` = Automatic, `"__own__"` = the model's own): `vaes.auto_for`
  picks the VAE a Civitai checkpoint comes with (`vae` in its `.civitai.info`), else SDXL fp16-fix for SDXL, else
  vae-ft-mse for an SD 1.5 .safetensors with no `first_stage_model.` weights (`has_own_vae` reads only the header);
  otherwise the model's own. An fp16-fix VAE is built with `force_upcast=False` (decoded in fp16: faster, less
  memory). Civitai downloads fetch a checkpoint's VAE file too (`download_vae`). `vae_auto` command for the UI;
  pictures record the VAE actually used (+ `vae_auto`)
- Regions: **✨ Plan the layout** (`plan_regions` job, `backend/region_plan.py`). Places said in the sentence ("on the
  left", "above", "in the bottom right", one "… with … above" split) are used as they are, with no model. Otherwise
  a language model writes `SCENE:` + `LEFT/RIGHT/TOP/… : subject` lines (few-shot): Qwen3.5 4B through the picture
  reader's worker when it's set up (`vlm.chat`, text only, no thinking; one retry), else the prompt enhancer's
  Qwen2.5. Plans that repeat one subject in several areas are refused (`_distinct`). Lines → cols / rows / grid
  (columns kept aligned, ≤ 4 areas) + the scene for the main prompt. Omost's idea without its 8B LLM. UI: a sentence
  box + button + ↩ undo in Create → Regions. On an 8 GB M1: ~10–20 s a plan with the 4B model
- Speed: cross-attention keys/values worked out once per picture (`backend/kv_cache.py`, attn2 only, self-attention
  keeps its slicing; off with an image prompt or `PROTOART_NO_KV_CACHE`), ~3% per step on SD 1.5, identical output
- Adjust: **◎ control points** per step (`p.points[base|filterId] = [{x, y, r, op}]`, up to 16): a step's result is
  blended back over the picture from before it by a `pointMask` pass (max of soft discs, full strength to 35 % of the
  radius). Add / Remove / move on the preview, Size and Opacity per point; looks and presets keep the points, presets
  and Last used don't store them
- Tools: **🪡 Puppet warp** (`app/renderer/puppet.js`): pins (x, y → tx, ty), moving-least-squares rigid deformation
  (Schaefer et al. 2006) on a 24–80 grid, drawn as a textured WebGL mesh over the original; full-size export to PNG,
  saved through `adjust_save` (`editor: "Puppet warp"`, suffix `_warped`)
- Library: 💾 Save prompt / ⧉ Copy prompt in picture details; saved prompts carry an `nsfw` flag (`prompt_flags`;
  older ones flagged once at start) and are hidden while Hide NSFW is on. Select → ⤓ Prompts .txt / ⤓ Settings .json
  (`settings_list`, read by 📥 Settings as its first item)
- Privacy: **🔒 Privacy mode** (`opts.privacy_mode`) hides the Hide NSFW / Hide People buttons in Create and the
  Library; both switches and the hidden / unchecked counts moved to Settings → Privacy (the Library shows only the
  picture count)
- 8 GB Macs: SDXL always loads with the 8-bit UNet when RAM < the model's `min_ram_gb`; with an IP-Adapter loaded
  only the self-attention layers are sliced (`_slice_self_attention`), instead of no slicing (90+ s/step on SD 1.5)
- Create → reset all: clears LoRAs, unloads the model (`unload_model`), returns to the ☆ default model, folds all.
  Reset Tools settings also clears the patchbay cables (undo restores them). Knob tips go above the knob and stay
  hidden while turning. Image prompt label says "downloaded" (`ip_status`). Convert: Embedding option removed
- Research (not in the app yet): `backend/mlx_sd/unet.py`, an MLX UNet for SD 1.5 / SDXL (diffusers weights,
  NHWC, fused attention in query chunks, optional 8/4-bit linear layers). Matches PyTorch (max diff 0.004 on SD 1.5).
  On an 8 GB M1: SD 1.5 512 px 1.3 s/step (same as PyTorch); SDXL 1024 px 16.5 s/step 4-bit vs 32.7 s/step today, but
  4-bit changes SDXL's output too much (9% mean difference) to ship as is. The real limit on 8 GB is memory: above
  ~3 GB of graphics memory the Mac swaps and steps take 15–25× longer

## 1.3.0

- Downloads: transformers' "Can't load image processor / configuration / tokenizer" now counts as a missing
  first-time download (the OpenPose finder, Depth Anything…), so the job retries online instead of failing with
  "couldn't reach huggingface.co". Download errors get a **⬇ Download it now** button (`allow_download`: the job runs
  with the connection open)
- Tiled upscale: a detail prompt (+ optional words) instead of Create's scene prompt, which made every tile redraw
  the scene (extra faces); gentler defaults (0.25), presets (Gentle / Detail / Creative / Print / Quick),
  CFG ≤ 6, a duplicate-subject negative prompt
- Regional prompts: areas use only their own prompt by default (`add_main`, off); the main prompt reaches them through
  the base blend. FLUX.1 / ERNIE (fast engine): regions by parts (`regions_by_parts`: positional prompt for the
  whole picture, then each area redrawn by image to image from its own prompt and feather-blended back; `refine`).
  FLUX.2 Klein too (each area refined with Klein's edit mode, `_klein_edit`; the slider sets the blend). Anima shows a
  note. ✨ per area: the enhancer's new `region` / `region_tags` styles describe one subject only
- Model chain: one module per step with its own LoRA + weight, extra words (a picked LoRA's trigger words added),
  reorder, and the step's result thumbnail
- Image to image: the prompt box's owner (Create / Image to image) is matched to the opening tab at start-up, and
  💡 suggest from the picture writes into Image to image's prompt even if you switched tabs
- Image to image: 💡 suggest from the picture in every mode (tags for Anima / Pony / Illustrious / NoobAI)
- Right-click menus: models (use, favourite, Reconnect… = `model_relocate` for a moved / missing file, Show in Finder,
  fix type, copy, remove), LoRAs, queue jobs, Settings folders; native Cut / Copy / Paste / spelling menu in text boxes
  (`dialog:locateFile`). `list_models` reports `missing`; loading a missing file says how to reconnect it
- Image to image: Picture / Model chain / ControlNet / Prompt cards fold like Sampler and LoRAs; collapse all · expand
  all; Model chain steps get a LoRA search box; FLUX.2 Klein as a chain step (`edit_words` with the step's words as
  the instruction and its own LoRA; `edit_words` now takes `loras`)
- Tools → Convert → Convert into: Copy / LoRA / Embedding. Model → LoRA (`backend/lora_extract.py`): per-layer
  (fine-tuned − base) of the UNet attention / feed-forward / proj layers and the first text encoder, SVD to rank
  16–128 with an outlier clamp (√S split between up and down), saved as a kohya-format LoRA with diffusers layer names (works on 8 GB: one
  tensor at a time). Embedding: explains it's trained from pictures and opens Train
- Model lists sort A → Z / Z → A / biggest (`opts.model_sort`; favourites first): Create's list, the Image to
  image model menu and the model chain
- Library: sticky selection bar and a 🗑 Delete button beside Compare; Tools → Detail with a LoRA: LoRA search
- Anima (CircleStone Labs, Cosmos-Predict2 2B + Qwen3 0.6B + Qwen-Image VAE) through diffusers' modular
  `AnimaModularPipeline` (`backend/anima.py`): official diffusers files; Anima Turbo = the official
  `anima-turbo-v1.1` ComfyUI file converted on load (`model.diffusion_model.` → Cosmos `net.` names → diffusers,
  plus its own `llm_adapter` → `text_conditioner` weights). 8 GB Macs: text encoder / transformer rotate out of GPU
  memory around their steps, VAE tiling. Text to image and image to image; `anima_turbo`, `anima_base` catalogue entries
  (bf16 only: fp16 overflows to black). The Qwen-Image VAE's `QwenImageCausalConv3d` gives wrong results on MPS
  (every picture flat grey); on MPS each one now runs as a sum of 2D convolutions, one per time tap
  (`anima.fix_vae_for_mps`, identical on CPU to 2e-6). Prompts get Anima's `safe` rating tag (and the other ratings
  in the negative prompt) unless they already name a rating
- Regional prompts (`backend/regions.py`): columns / rows / grid layouts, a cross-attention processor where the
  cond half attends per region (masks at each layer's resolution) blended with the whole prompt (`base`)
- Model chain (Image to image): sequential `generate` jobs across models; fast engine img2img for FLUX.1 / ERNIE
  (mflux `image_path` / `image_strength`)
- Tiled upscale (`backend/tiled.py`, MultiDiffusion): per-step averaged tile noise predictions with Gaussian
  weights, VAE tiling, SDXL per-tile time ids; attention slicing on small Macs (without it each tile step was ~10× slower on 8 GB)
- Face swap (`backend/faceswap.py`): RetinaFace landmarks (facexlib), ArcFace w600k_r50 identity → inswapper_128
  (fp16, ONNX Runtime, CPU), optional 256 px "pixel boost" (2 × 2 tiles), soft inverse-warp paste, CodeFormer tidy;
  consent required, NSFW-checked (explicit results refused), non-commercial labelling. New dependency: `onnx`
- ControlNet Union ProMax (SDXL): `union:<map>` types → `ControlNetUnionModel` + the Union (img2img) pipelines with
  `control_mode`; "Which one should I use?" guide (IP-Adapter Plus / Plus Face / Union)
- AnimateDiff was tried in the 1.3.0 test builds and taken out: far too slow on 8 GB Macs (about 11 minutes a step
  at 384 px). Protoart Studio stays focused on pictures
- Smaller copies: SDNQ int8 / int6 / uint4 UNet copies saved as model folders (`quantize_model`)
- Checkpoint merger (`backend/ckpt_merge.py`): weighted sum / add difference, streamed safetensors writer
- Prompt editing (`backend/prompt_edit.py`): `[a:b:when]`, `[a:when]`, `[a::when]`, switched via
  `callback_on_step_end` (`prompt_embeds`, SDXL `add_text_embeds`)
- Seamless tiling (`_set_seamless`: circular padding in UNet and VAE convolutions)
- Settings import (`backend/settings_import.py`): A1111 / Forge `parameters`, ComfyUI API graphs and workflows,
  InvokeAI, this app's own; PNG text chunks, EXIF user comments, .json; ⤓ Settings .json export
- Fixed: patchbay DETAIL step took the `generate` result list as one picture

## 1.2.2 (test version for friends)

- Speed / ControlNet: diffusers' `from_pipe` casts to float32 unless given a dtype, so every ControlNet, img2img and
  inpaint pipeline doubled its memory (8 GB Macs swapped: 20–75 s per step) and, in float32 on MPS, the ControlNet
  residuals made the latents diverge (std 1 → 9: grey Canny, Scribble noise). `_keep_dtype(pipe)` passes the shared
  model's dtype to all three `from_pipe` calls; Depth / OpenPose detectors are freed after making the map on Macs under 16 GB
- ControlNet: official models load with `use_safetensors=None` (Tile ships only a .bin); `download_problem` tells a
  file missing on Hugging Face (404 / EntryNotFound) from being offline
- Inpainting checkpoints (9-channel UNet): loaded as `StableDiffusion(XL)InpaintPipeline` with a local recipe
  (`local_configs.ensure_inpaint`), reused by `_inpaint_pipe`
- Patchbay: SELECT tab under each module (`patchSelect`, `patchPicked`, `patchPickLabel`) swaps a copy's settings into
  the rack unit (`patchCopyInit/Save`, `patchUnswap`) with a ⚙ badge, replacing the separate panel; ✕ `patchHide` /
  `patchUnhide` (`patch.hidden`, saved, part of flow presets); 🔎 DETAIL module (`post.det`, `detailArgs` → a `generate`
  img2img pass with one LoRA); 🛡 protect mask (`patchProtect`, backend `protect_merge` composites the original back);
  live preview in Tools (Finegrain `on_preview`)
- CodeFormer presets (`FACE_PRESETS`, `facePreset`) in Create and Tools
- 🔄 Contrast prompt: `prompt_enhance` styles `contrast` / `contrast_tags`, `enhance_prompt` arg `contrast`
- Per-model defaults (`modelDefaults`, `applyModelDefaults` after `onModelChange`) and per-LoRA default weight
  (`loraWeights`, `loraDefaultWeight`)
- Library right-click menu (`ctx`, `openCtx`); Tools image → prompt ⧉ Copy / 🖼 Use in Image to image (`promptToI2i`) /
  ✍ Use in Create
- `.ckpt` → `.safetensors` (`backend/ckpt_convert.py`): restricted unpickler (tensors and plain containers only, other
  globals become inert placeholders, every pickle read goes through it), optional fp16, written to
  `~/.protoartstudio/models`; `ckpt_list` / `ckpt_convert` (queued job); "Weights only load failed" now points to it
- Settings → Main folder (`main_folder_get/set`, Models / LoRAs / Embeddings / VAE / ControlNet sub-folders, existing
  A1111-style names reused, only missing ones created); "More model folders"; `paths.folder_access` → ⚠ for folders
  that are missing or not yet allowed by macOS; Refresh reloads models, LoRAs, embeddings and the image folder;
  `NSRemovableVolumesUsageDescription` in the app's Info.plist
- LoRA tags can also be saved as trigger words; LoRA list open state remembered; FLUX.2 [klein] 4B shown as "Klein 4B";
  outpaint LoRA hidden from LoRA lists (`loras.INTERNAL_LORAS`); active LoRAs highlighted
- Variation seed ("Small change"): `engine.variation_noise` (slerp of the seed's and the variation seed's noise,
  made the way diffusers makes it, so strength 0 is the same picture) passed as `latents` for SD 1.5 / SDXL
  text-to-image; `var_seed` / `var_strength` saved with the picture and restored by Use these settings
- 📒 My prompts export / import (.json, or .txt one per line; duplicates skipped, name clashes renamed)
- Save picture as… / Copy picture (`image:saveAs`, `image:copy` IPC) in the details window and right-click menus
- SD 1.5: Med+ (704) size tier, 704 / 768 × 1024 shapes; size warning only when both sides exceed 768 or one exceeds 1024
- Settings → Moved a folder? → Remove (`folder_forget`); Tools → Convert → Pick files or a folder… (`dialog:pickTdict`,
  `convert_list` with `paths`; picked roots allowed for this session)
- Library toolbar: Select / Deselect / Compare laid out in a grid (no absolute positioning), selection bar wraps
- Model libraries: one entry per folder even when found by two spellings (macOS is case-insensitive; dedupe by inode)
- Startup: a status note when reading folders waits on macOS's removable-volume permission
- Splash VU meter redrawn on one circle; prompt list button "Add prompts above to queue them"; detail window buttons
  no longer overlap the text

## 1.2.1 (test version)

- Expand with FLUX.2: reference saved at the exact output size (mflux centre-crops references to /16 at their own
  size); `Engine.align_to_original` (phase correlation, edge-padded shift, 1 − NCC) lines the result up before the
  blend; if it was redrawn (> 0.35) the whole FLUX.2 picture is kept; wider feather; result frame without black bars
- Expand: `initDims` read whenever the picture changes (was stale or 512 × 512, so presets used another picture's
  size); `expandAdvice` warnings; ★ wider / taller recommended; 💡 `suggestExpandPrompt` (Florence-2 description)
- Patchbay: click a module (`patchSelect`, `patch.sel`): rack unit lights up, copies get their own settings
  (`patch.copySettings`, used by `patchRun`); signal flow presets (`patch.presets`, Save flow / load / delete)
- 🏷 LoRA tags (`loraTags`, localStorage `protoart.loraTags`; Models → LoRA tags panel with batch tag / untag /
  rename): `tag:` filters in `loraKinds`, `#tag` search in Create and Image to image
- Expand with FLUX.2: model menu shows FLUX.2 Klein (`i2iUsesKlein`), "outpaint" enhancer style
  (`prompt_enhance.SYSTEM["outpaint"]`), results kept in Image to image (`I2I_KINDS` + inpaint / outpaint)
- Image to image: Picture card first; Sampler and LoRAs hidden when FLUX.2 is used
- Models tab: Embeddings, VAEs & ControlNets foldable (`shopFolds.extras`); Your model files moved to the bottom
- Tooltips: `tips.js` walks up from the pointer, borrows the label / hint next to sliders, menus and boxes, pattern
  tips (`BY_PATTERN`); titles added to ~30 menus and fields
- Create: collapse / expand and Reset all on one row (`.controls > .cfold-all` no wrap)
- ↔ Expand with FLUX.2 Klein + fal's outpaint LoRA (`Engine.outpaint_klein`, `green_canvas`, `OUTPAINT_LORA` pinned
  revision, 76 MB, Apache-2.0): pure-green border canvas, prompt "Fill the green spaces according to the image", LoRA
  scale 1.1, through the Edit with words queue entry (`edit_words` with `outpaint`); original pixels composited back.
  `_mlx_load(extra_loras=…)`. Image to image → Expand: `form.outpaint_engine` ("klein" default / "model")
- Model libraries from other apps (`backend/libraries.py`): finds Stability Matrix (its library.json / settings.json,
  Application Support, portable Data folders), ComfyUI (desktop config + extra_models_config.yaml base_path),
  Automatic1111 / Forge, InvokeAI and Fooocus; read-only (only listing and file sizes). "Existing model library
  detected" window (`libOffer`), Settings → Model libraries from other apps (`libraries_get/refresh/use/add/dismiss`).
  Using one adds its folders to `model_dirs`, `lora_dirs`, `embedding_dirs` and the new `vae_dirs` /
  `controlnet_dirs` (`vaes.EXTRA_DIRS`, `controlnet.EXTRA_DIRS`); Stop using removes only what it added
- Watched model folders: several at once, numbered list, ↻ Refresh (`refreshWatched`)
- Library: drag-to-select / box select in Select mode (`galDown`, `.sel-box`, autoscroll at the edges); picture
  details: ‹ › no longer close the window (the global `button:active` translate moved them off the pointer, so the
  click hit the backdrop); Close / Delete beside the facts (`.detail-facts`, `.detail-side`); Esc closes
- Reset all lever is momentary (`flipResetAll`, `resetFlip`): springs back, no undo; Deselect all centred under the
  Select button (`.sel-stack`); ⇆ Compare moved into the toolbar beside it
- Compare: linked zoom / pan (`cmp`, `cmpWheel`, `cmpZoomTo`, `cmpDown`, Fit, 1:1); Deselect all buttons;
  drag-select reworked: tile positions measured once, one update per frame, selection only touched when it changes,
  pointer capture once dragging, continuous edge scrolling, ends on pointercancel / window blur
- Picture details window: fixed size (`.modal > .detail`), picture fits inside, details scroll; Delete spaced away from
  Close
- Patchbay starts with no cables (`PATCH_DEFAULT = []`, one-time clear via `protoart.patchV2`); buttons ↺ reset /
  clear cables / example
- Train: ✕ Clear the chosen training pictures (`trainClearFolder`; files untouched)
- Patchbay: control bar moved above the panel; modules reorder by dragging the name plate or ‹ › (`patch.order`,
  `protoart.patchOrder`, `patchMoveModule`, `patchHeadDown`); ↺ default resets the order
- LoRA rows: DiffusionBee shown as "BEE"; tag and size in fixed columns (`loraTag`, `.l-meta`), under the name in a
  narrow panel (container query); Image to image rows get the same columns
- Create prompt tools: one toolbar (`ptools`, `ptool`, `togglePtool`) with Enhance / Saved / From image / Random /
  Wildcards / List panels; random subject "animal" (`natural_prompt.js` ANIMAL_KINDS, `prompt_generator.js`
  ANIMAL_TAGS); `rnd.every` new random prompt on each Generate
- Reset all: horizontal blue lever (`reset-toggle`): clears prompts, defaults, folds every section; flip back = undo
- Seed under the negative prompt; negative prompt presets (`kind: "negative"` in 📒 My prompts, `negPresets`)
- `recSettings`: ★ recommended steps / guidance for the sampler (fast: low end, best quality: higher)
- Image to image: sampler menu in Steps card; foldable cards (`i2iFolds`)
- Models tab: Refresh / Add from your Mac swapped; model groups as folding panels (`shopFolds`); Pony / Illustrious /
  NoobAI filters; "Model imported" note (`localOk`); Trigger words panel with batch add / remove / reset
  (`trigBatch`, `batchTriggers`)
- Library: Select in the middle; ⇆ Compare side by side (`compareView`); ‹ › and arrow keys in picture details
  (`detailList`, `detailStep`)
- Patchbay: extra module copies (`patch.extra`, `patchNodes`, `patchAddModule`); width follows the module count
  (`:view-box.camel`, the in-DOM template lowercased `viewBox`)
- How to: search (`helpQ`, `helpHits`)
- ControlNet: `controlnet.clean_from_unet` / `unet_base_state` build the ControlNet from the UNet without LoRA (PEFT)
  layers (".base_layer" / "lora_A"): DiffusionBee ControlNets failed with "Missing key(s) … Unexpected key(s) …
  lora_A" whenever a LoRA was on, then fell back to a download
- `bee_backend.download_problem`: plain message when a one-time Hugging Face download can't happen
- Inpainting checkpoints (`model_hub.is_inpaint_header`: 9-channel conv_in; DiffusionBee by name) flagged `inpaint`,
  labelled, hidden from Create, used for Inpaint / Expand (`inpaintModel`, `opts.use_inpaint_model`); generating a
  whole picture with one gives a clear error
- `dropMismatchedLoras`: LoRAs for another model family are left out of the picture with a note
- LoRA scan includes the watched model folders (`loras._extra_dirs`)
- Random LoRAs: a new mix replaces every LoRA in the list
- Hide People in the Library: `people_prompt` (prompt words, `nsfw.people_flag`) and `faces` (RetinaFace count on new
  pictures; `people_scan` job for older ones), `library.query(hide_people)`
- Image to image: Edit with words / Remove progress there (`i2i` on edit_words / heal jobs), ✕ Clear results, drop
  replaces the picture, enhance now writes into the tab that asked
- Embedding training: unloads everything first, text-encoder gradient checkpointing, 448 px under 16 GB, friendly
  out-of-memory error that saves progress
- LoRA rows: fixed marker and size columns; People / Not People filter; queue buttons no longer cover the text; left
  panels never scroll sideways
- Own application menu (`setAppMenu`): no Reload / Developer Tools in the installed app; `devTools: false` there
- How to: 📜 Model licences is a fold-out row under Troubleshooting (closed by default); the page says version 1.2.1
- Removed: QR code / pattern ControlNet support (pattern picker, `qr.js`, `patterns.js`, Tools → Shape maker, the QR
  and brightness guides, the experimental float32 retries). They gave flat grey pictures on Apple Silicon.
  `controlnet.is_pattern_name`: QR / pattern ControlNet files are listed in Models as not supported and aren't offered
- Image to image → ControlNet: picking one applies its guide's settings (`applyCnGuide(true)` from a watcher, with
  `undoCnGuide`); a "Recommended settings" box under the picker (`cnRecText`) warns about settings that spoil it
  (`cnGuideOff`: Start from this picture on, strength too low, too few steps)
- Fixed: SD 1.5 ControlNets you add yourself failed to load with “doesn't match an
  SD 1.5 ControlNet's layout (52 parts missing)”. `xl_config` no longer gives SD 1.5's last down block attention just
  because the middle block has it
- Models → Move to Trash: the list is refreshed at once (`list_models {fresh}` skips the 10 s folder-scan cache);
  your own model files that no longer exist aren't listed; Trash errors scroll the message into view
- ⏳ Slow-settings warning before Generate on Macs under 24 GB (`slowWarnings`, `slowCheck`): ControlNet size,
  SDXL ControlNet, full-precision SDXL, Hi-res fix with SDXL, big sizes, many SDXL pictures; one-click fixes;
  per-warning "don't warn again" (`protoart.slowWarnOff`), reset in Settings → Speed
- Your own ControlNets (SD 1.5 too) load through the empty-weights path, read tensor by tensor into float16
  (`controlnet._read_half`); memory released after loading
- Queue: ▲ / ▼ reorder waiting jobs (`queue_move`, `JobQueue.move`); Models tab: readable ★ default tag
- Depth map → ControlNet: `depthToControlNet` switches to Change it and an SD 1.5 model; ControlNet guide moved to the
  right-hand column; Library tile actions in one flex row (`.tile-acts`), 🗑 beside ★
- Image to image → ControlNet guides (`CN_GUIDES`, `cnGuide`, `cnModelPicks`, `applyCnGuide`): what it does, the picture
  to give it, best installed models (★ by name), steps, one-click settings; model groups say what they support; "Use ControlNet instead" from Edit with words
- Create and Image to image keep their own prompt / negative prompt (`swapPrompts`, synchronous tab watcher);
  Tools Remove results tagged `from_tools` so they stay out of Image to image's preview
- `recommendedVae` is a computed value (it was a method, so the ⤓ get link never went away)
- Train: leave pictures out (`skip` framing, `scan_dataset(include_skipped)`), crop by hand (`box:x,y,s`,
  `trainer.parse_box`, crop editor), striped tile for pictures the window can't show, caption buttons wrap
- Training checks free memory and swap first on Macs under 16 GB (`Engine._room_to_train`); a missing model file
  gets a plain message instead of diffusers' "Invalid pretrained_model_name_or_path"
- Queue: ⤵ Run the others first (`sendBack` / `resendSentBack`; generate jobs re-queue only their unfinished images)
- Narrow windows: Settings' Look controls drop their words under 1360 px
- Launch screen redesigned as a rack unit powering up (lamps, VU needle, amber display, READY before fading)
- README: screenshots (`docs/screenshots`)
- Fix: the window went blank (and flashed during ✨ enhance now) as soon as a job reported progress: `genLeft` had been
  put among the computed values instead of the methods
- Fast engine LoRAs: not baked on Macs under 24 GB (`mlx_worker.bake_loras`, `bake_lora=False`; override with
  `PROTOART_BAKE_LORA=0/1`). mflux re-quantizes every LoRA-touched q4 layer at q8 when baking, doubling the model:
  FLUX.2 Klein went from 16.7 to 108 s/step and ERNIE to 80–113 s/step on an 8 GB M1. Unbaked, the full LoRA applies
- Tools → 🔌 Patchbay (PATCHBAY toggle, `patch`, `PATCH_NODES`): an SVG back-of-rack panel with IN / OUT jacks for
  Remove, Faces, Enhance, Depth and Vector between PICTURE and RESULT; drag or click-click to patch, drag a plug or
  double-click to unplug; hanging cables (`cablePath`), one cable per jack, no loops, Vector last; ▶ Run patch runs
  the chain with each module's settings (`patchRun`, each step on the previous result's `image_id`), ■ Stop after a
  step; cables saved in `protoart.patch`; a plug click sound (`sounds.js`)
- Tools → Remove: `heal` runs in a side lane (`SIDE_LANE`, `run_side`) while a job is running, with its own progress
  events (`Engine.heal(emit=…)`); LaMa is ONNX on the CPU, so it doesn't compete with the graphics chip
- Object selection: GrabCut at ≤512 px with the mask scaled back up; "Finding the object…" on the picture; no outline
  found → the box itself is selected
- Marching-ants outline around the painted / selected area (`antsMake`, drawn on the selection layer at full opacity)
- Brush-size well follows the slider over its whole range (`brushWellPx`)
- Time left: one figure (`genLeft`) for the progress line, the queue and the TIME LEFT clock; counts down between
  steps; per-model after-last-step time learned (`perf.models[m].tail`) instead of a fixed 2 steps
- SDXL ControlNets: your own files (diffusers or original layout) built at their own size from the SDXL UNet config
  (`controlnet.xl_config`, empty weights + `assign`), `StableDiffusionXLControlNet(Img2Img)Pipeline`; files are
  inspected from their header (`inspect_file`: family, layout, unsupported Control-LoRA / LLLite / Union / T2I-Adapter);
  a name's map word (canny, depth, lineart, openpose…) picks the control map (`guess_map`); Civitai SDXL ControlNets
  allowed


## 1.2.0

- Compare: values are picked with keys (blue, shaded to match the look; lit when picked; typing still works)
- 🛡 SFW switch moved to the top of Settings, beside Tips and Sounds
- Selection tools wherever you paint a mask: Brush, Erase, Lasso, Polygonal lasso, Magic wand (tolerance, connected
  area, pixels read from the file), Object selection (box → OpenCV GrabCut, `select_object.py`, no download); Add /
  Subtract (⌥), keys B E L P W O, Esc / Enter; dashed outlines drawn on their own layer
- VAE: each model remembers its VAE (`protoart.vaeByModel`), a VAE for another model type is never kept, and Create
  offers the recommended one in one click (`vae_get`: vae-ft-mse-840000 for SD 1.5, sdxl-vae-fp16-fix for SDXL, MIT,
  pinned revisions)
- Create: 🎲 Random / { } Wildcards / 📋 List as three bevelled keys in one row
- 🛡 Safe-for-work mode (`settings.sfw_mode`, `bee_backend.sfw_check`): adult prompts, NSFW-marked or -named LoRAs and
  models refused in the engine; NSFW hidden and not openable; every picture checked; SFW lamp
- VAEs: Civitai "VAE" downloads to `~/.protoartstudio/vaes` (`vaes.py`), Create → Extras → VAE swaps the pipeline's VAE
  (`engine._apply_vae`, LDM files converted in place, no download); recorded in the picture's settings
- Your own SD 1.5 ControlNets: Civitai "Controlnet" downloads to `~/.protoartstudio/controlnets`, listed as `user:<name>`
  ControlNet types, converted in place like DiffusionBee's; they follow the picture as it is
- Models tab: Embeddings, VAEs & ControlNets section (filter by type, search, open folder)
- FLUX.1 Dev catalog entry (`flux_dev_mlx_q8`): official gated files (only the diffusers parts), 8-bit while loading
  (`mlx_quantize`, `mlx_patterns`), 32 GB+, FLUX.1 [dev] Non-Commercial License
- Tools: Original / Result / Split (draggable) / Side by side views in the picture window (`tool.view`, `cmpDrag`)
- Brush-size ring following the pointer while painting (`brushAt`), shown on slider moves (`brushPreview`); a recessed
  metal size well beside each brush slider
- LoRA list: sort (A–Z, Z–A, biggest, smallest; favourites first) and filter by kind / flavour (`sortLoras`, `loraKinds`)
- 🔔 Notification sounds (`sounds.js`, Web Audio, no files): finished pictures, training done, failures; Settings switch
- How to: Community & support (Discord, contact, report a problem, updates) and a model licence table
- Negative prompt ✨ suggest / 🎲 random (`negative_prompt.js`): tags for SD 1.5 / SDXL / Pony / Illustrious (flavour
  low-quality tags), plain words for ERNIE / FLUX, the opposite of the prompt's style, subject fixes; written
  automatically after 🎲 Random prompt and ✨ enhance unless you typed your own (`autoNegative`)
- Prompt enhancer: tags for SDXL too; new "edit" style rewrites Edit with words instructions; 📒 My prompts (saved
  prompt + negative pairs, `protoart.prompts`)
- A FLUX.1 LoRA can't be loaded into FLUX.2 (or the other way) even when its type was set by hand (checked against the
  file); the fast engine's "could not be applied" error is explained in plain words (`mlx_engine.friendly`)
- Two of your model files with the same name are told apart in the lists ("· in “SD1”", "· a copy")
- Remove buttons for added models are locked (🔒) until unlocked, and every remove asks first (`confirmAsk`)
- Library cards: 🗑 delete at the top left (asks first), ↺ Prompt at the bottom; Tools: ✕ Clear results
- Tips also for the toggle labels (Start from this picture, Use the picture's size, append, …)
- Image to image: ✨ Enhance prompt switch and "enhance now" in its Prompt card (not for Edit with words or Remove);
  its results (img2img, healed, word_edit) no longer appear in Create's session list (`createSession`, `I2I_KINDS`);
  Create's "clear all" leaves them alone
- 📝 Image → prompt "Describe": Qwen3.5 4B (Apache-2.0; `mlx-community/Qwen3.5-4B-MLX-4bit`, pinned revision 32f3e8e,
  ~3 GB) through mlx-vlm 0.7.4 in its own environment (`~/.protoartstudio/venv-vlm`, `backend/vlm.py`); a short-lived
  worker (`vlm_worker.py`) per picture so its memory is freed at once. Florence-2 is now "Quick"; the WD tagger "Tags".
  The Tools module shows the written prompt
- Header: a chrome bat-handle TIPS toggle (`.bat-toggle`, drawn from its own parts: nut, lever, ball; ON / OFF) beside
  bigger Power / Busy / Fault lamps
- Remove: "✨ Smart fill" (LaMa) / "⚡ Quick fill" with a one-line explanation; Image to image's picture keeps the same
  size in every mode (max 420 px high)
- Tools: Remove objects paints on Tools' own picture (`tool.healing`, `toolPaintRemove`, `toolHeal`; the mask code
  follows `maskTarget()`); bigger picture caption with "✕ Remove picture" and "✏️ Edit in …" buttons; shorter modules
  (icon beside the title; Enhance's Creativity / Resemblance under fine-tune)
- TIPS switch with a blue lamp beside Power / Busy / Fault in the rack header
- 🎲 Random prompt: natural-language scenes for FLUX / FLUX.2 / ERNIE (`natural_prompt.js`, `window.NaturalPrompt`;
  subject, detail and "with a look" options; the negative prompt is left alone); Danbooru tags stay for SD 1.5 / SDXL
- Image to image model list: "FLUX.2 (✨ Edit with words)" group; picking it turns on Edit with words, picking another
  model leaves it (`pickI2iModel`)
- ✨ Edit with words (Image to image → new first mode): FLUX.2 [klein] 4B edit (`Flux2KleinEdit`, same weights) on
  the fast engine; new queued job `edit_words` (`engine.edit_words`): the picture plus up to 3 extra pictures as
  references, ~0.6 MP on 8 GB Macs (1 MP otherwise), result resized back; an optional painted area is composited over
  the untouched original with a soft edge. Saved as kind `word_edit`. The worker loads FLUX.2 as `variant="edit"`
- Tools: every tool is a vertical rack module (`.module-rack`): Run chain (Enhance → Restore faces), Enhance (main
  controls up front, steps / work size / solver / seed / prompt under "fine-tune"), Restore faces, Depth map, Remove
  objects, Vectorize, Image → prompt, Convert: an even 4 × 2 grid (2 columns when narrow, container query); Convert's
  file list opens as a full-width panel under the rack
- Sampler picks: at most two "Fastest" and two "Best quality" chips
- New model: **FLUX.2 [klein] 4B** on the fast engine (`flux2_klein_mlx_q4`, family `flux2`): mflux `Flux2Klein`
  with the 4-bit conversion `ar9av/FLUX.2-klein-4B-mflux-4bit` pinned to revision 86214a1 (~4.6 GB), 4 steps, guidance 1,
  no negative prompt. On small Macs the Qwen3 text encoder is dropped while drawing; encoded prompts are cached in the
  worker (`_cache_flux2_prompts`). Live preview via the FLUX.2 autoencoder factors. Fast-engine downloads and cache
  checks accept a pinned `mlx_revision`
- FLUX.2 LoRAs: detected from metadata, Civitai base model "Flux.2 …", or the block count (5 double + 20 single
  blocks); a FLUX.2 type folder and filters in Models, LoRA folders and Fix a type
- 🩹 Remove (spot healing): Image to image → Remove mode (paint, press Remove) and Tools → Remove objects.
  `postprocess/heal.py`: LaMa (Apache-2.0; Carve/LaMa-ONNX `lama_fp32.onnx`, pinned revision c3c0c9e, ~208 MB,
  ONNX Runtime on the CPU; context box around the mask, 512 px, blended back with a soft edge) or OpenCV Telea "Quick".
  Saved as kind "healed" linked to the original. New queued job `heal`
- ✒️ Vectorize (Tools): `postprocess/vectorize.py`, k-means palette (2-24), speck cleanup, traced outlines with holes,
  simplified and drawn as smooth quadratic curves (sharp at the picture's edges), background colour from the border;
  SVG saved beside the pictures. New queued job `vectorize`
- ★ favourite LoRAs (listed first; ★ filter beside the search), stored in `protoart.favLoras`
- Tips: app-wide quick tooltips (`tips.js`; element titles plus explanations for untitled buttons) with a Settings switch
- 🎲 Random LoRAs laid out as a sentence; trigger-word hints explained
- LoRAs of another model type are put aside per type and restored on switching back (they used to be dropped); the
  default model is applied once per launch, not again when the window reloads (sessionStorage)
- Fix: Image prompt (IP-Adapter) on 8-bit / quantized SDXL UNets ("Casting a quantized model to a new dtype is
  unsupported"): `unet.to` only moves the device while the adapter loads; the adapter's own layers get the working dtype
- Civitai: downloads are queued (box freed at once; Downloads list with Stop / Remove); possible duplicates found by
  .civitai.info version id, same file name or same size (`civitai.find_duplicates`) and confirmed before downloading
- Create → "reset all" (everything but prompt, model and presets, with undo; `defaultForm()`); Tools → "Reset Tools
  settings" (`defaultPost()`, with undo)
- Restore faces: **CodeFormer** added as a second model beside RestoreFormer, in Create, Tools and the picture details,
  with a Fidelity slider (CodeFormer only). CodeFormer code (`backend/postprocess/codeformer_arch.py`) and weights are
  S-Lab License 1.0, non-commercial; CodeFormer is the default (listed first; saved settings switched once)
- Face models are verified against pinned SHA-256 hashes after download (and re-fetched if damaged), loaded with
  `torch.load(weights_only=True)`; the face detector is only prepared when faces are first restored
- Restored pictures record the face model, strength and fidelity in their settings; presets keep the face model
- Help → What's new and About updated

## 1.1.0

From the first testers' notes:

- Train → Square framing: per-picture Crop centre / top / bottom / left / right or Keep whole (blurred fill), one by one
  or for all (or only the non-square ones); tiles preview exactly what training sees. Saved per folder in
  `.protoart_framing.json` and used by LoRA (SD 1.5 / SDXL / ERNIE fast engine) and embedding training
  (`trainer.square`). "Save copies" writes square 512 / 768 / 1024 PNGs with captions to a new folder beside it
- Image to image: its own LoRAs card (add / weight / remove; shares Create's LoRA list, as both tabs use one model)
- Create: ✕ on each picture removes it from the screen (kept in the Library) and "clear all"; the model that made each
  picture is shown along its bottom. Results of Tools jobs (enhance, faces, depth) no longer appear in Create
- Library: Hide People switch (hides pictures made with ● People models or LoRAs) next to Hide NSFW
- Tools: Pause and Stop grouped in one column (Stop was pushed onto a cramped second row)
- Civitai: civitai.red links; a firewall / VPN block ("[Errno 9] Bad file descriptor", "connection abort") is retried
  once through macOS's curl; plain-language message; ⟳ Retry and Clear; Check and key checks run beside the command
  reader, so a slow or blocked site no longer freezes the app (they used to block every other command), and they no
  longer switch the whole engine online; the window gives up after 90 s instead of waiting forever
- "Your Mac is short of memory" note before SD 1.5 / SDXL pictures on Macs under 16 GB when little memory is free and
  several GB are already swapped (an 8 GB Mac with browsers open ran SDXL at 30-100 s a step)
- SDXL 8-bit: after the first-time conversion on Macs under 24 GB, the model is reloaded from the saved compact copy
  (conversion leftovers no longer linger); Image to image / inpainting pipelines no longer print progress bars to the log
- Stop: a job that hasn't stopped 2.5 s after Stop / Stop all is force-stopped automatically (engine restart; waiting
  jobs re-added, or dropped after Stop all). Training keeps the graceful stop (it saves a checkpoint) and the Force stop
  now button
- Version 1.1.0

## 0.3.0

- Train → Merge LoRAs (lora_merge.py): two or more LoRAs of one model type into one, each at its own weight. Exact
  (ranks stacked: identical to using them together) or Smaller (SVD to rank 16-128). kohya / PEFT / old diffusers
  layouts, linear + conv layers; LyCORIS (LoHa / LoKr / DoRA / LoCon-mid) and mixed layouts refused with a message.
  Saved fp16 into Protoart's LoRA folder for that type with merged trigger-word tags; queued job with progress
- Train → Embedding (ti_trainer.py): textual inversion for SD 1.5 (1-8 vectors, subject or style templates, starting
  word); latents cached and VAE freed, UNet frozen in fp16 with gradient checkpointing, only the new word's vectors
  trained (rest of the vocabulary restored every step); Pause / Stop (keeps progress) / checkpoints; saved as
  "emb_params" .safetensors in the embeddings folder
- Colour themes on shared tokens: Amber (classic charcoal and amber), Cream (warm cream, yellow lamps, deep red),
  Slate (blue-grey steel, ivory lamps) and Ember (black and red-orange), each in Light
  and Dark; faceplate metal tinted per theme (rack.js), lit controls, glows, Generate button and the light faceplate's
  painted parts follow the theme. Original designs inspired by studio hardware
- Lit state: radio choices are push buttons that light up fully; every "on" control glows a little more
- ★ Favourite models (kept on this Mac, files untouched): listed first in Create, ★ Favorites filter in Create and the
  Models tab; ★ ● ⚑ markers in a fixed column on every model / LoRA row (names clamp to two lines, full name on hover)
- Models tab: Your model files, Add from Civitai, Add from Hugging Face and Fix a type moved here from Settings
  (folded until opened); Settings → Model folders keeps watched folders and the downloaded-models folder
- Settings sections never spill into the next column (narrow windows)
- Content filter: many more explicit words recognised in LoRA / model names (also with version numbers and in
  run-together names), so Hide NSFW keeps them out of 🎲 Random LoRAs and the lists
- How to → Disclaimer & licences
- Picture details and confirmation pop-ups: no decorative screws (they looked like close buttons)
- make_dmg.sh: cleans up its temporary files even when it stops, removes leftovers of earlier failed runs, builds the
  install window in a sparse image (needs ~3 GB free, not 4+)
- ❚❚ Pause / ▶ Resume (Create, Image to image, the queue, Tools, Train): the running picture waits at its next step
  (diffusers: in the step callback; fast engine and fast-engine training: the worker process is suspended with
  SIGSTOP / SIGCONT), enhancing waits between tiles, training between steps, and no waiting job starts. Stop / Skip
  still work while paused; Stop all ends a pause. Time-left clocks don't count paused time
- ↺ Reuse prompt: on hover in Create / Image to image / Tools results and the Library (↺ Prompt), and in a picture's
  details (↺ Reuse prompt, ↺ Original prompt when Enhance prompt or wildcards changed it); ⚙ All settings on hover
- Sampler list: ⚡ Fastest and ★ Best quality picks for the chosen model's type (SD 1.5, SDXL, Pony / Illustrious,
  FLUX, ERNIE), as option groups and chips outlined in faint blue
- Fix a type: 🔒 lock per row (a type you pick locks itself), and Show all
- Image prompt (IP-Adapter) on a fresh install: “does not appear to have a file named …” is now recognised as “not
  downloaded yet”, so the adapter downloads instead of failing
- Pictures you drop or pick (Tools, Image to image, image prompt, image → prompt) can be HEIC/HEIF, TIFF, AVIF, PSD,
  JPEG 2000, GIF, BMP, TGA, EXR or camera RAW (DNG, CR2/CR3, NEF, ARW, RAF, ORF, RW2…), besides PNG / JPEG / WebP:
  converted once to PNG by macOS's own reader (sips / ImageIO, no new decoder libraries), cached, capped at 8192 px
  The same goes for 🎚 Adjust, Batch edit & export, Train (folders of HEIC / TIFF / RAW photos) and pictures saved
  back from an outside editor (PSD, TIFF, HEIC)
- Models and Library toolbars wrap onto more lines in a narrow window (the top panel grows) instead of being cut off;
  How to uses the full width of the window
- The name plate at the top (How to, Train…) is centred on the window, like the Look switch
- Library → 🗂 Batch edit & export (PhotoMill-style): resize (long/short side, fit in a box, percent, never enlarge),
  convert (same / JPEG / PNG / WebP / TIFF), sRGB, dpi, apply an Adjust Look or preset, rename from a pattern, keep or
  remove the details inside (removed by default), never overwrites; ready-made and your own export presets; progress,
  Stop and a size report
- 🗜 Compress (ported from ProtoArt Press): the smallest JPEG / PNG that still measures as looking the same (windowed
  SSIM incl. worst 64×64 region and brightness shift; JPEG budget relative to a q96 baseline; PNG lossless with exact
  palette / grey, optional invisible 256-colour version, verified pixel for pixel). From a picture's details or a
  selection
- Hugging Face access token (Settings → Models) for gated models: steps shown in place when a model needs it,
  checked when saved, sent only to huggingface.co (env only, never ~/.cache/huggingface; tokens saved by other apps
  are still never used); friendly messages for gated / 401 / 403 downloads everywhere
- Settings: the Look switch is bigger, its title sits over its description, and it's centred on the window
- 🎚 Adjust, in the Tools tab (also reachable from the Library's picture details and Image to image): Lightroom /
  Camera Raw-style Light, Color and Presence sliders and Color Efex-style filters (Detail Extractor, Dark Contrasts,
  Bleach Bypass, Glamour Glow, Film Grain, in a reorderable stack, switched with amber push buttons), plus one-click
  Looks; the picture on the left is the live preview (GPU, WebGL 2); saves an adjusted copy to the Library, linked to
  the original. Works even before the app is fully restarted after an update (reads/saves through the engine).
  Compare with Edited / Original / Split (drag the line; \\ flips), ✕ Close Adjust, your own named presets (kept in
  the library database), Save & enhance (the AI enhances the adjusted picture), Save & send to Image to image, and
  Several versions at once: one picture per preset, optionally enhanced (enhance once then filters, or filters then
  one enhance per version through the queue)
- Tools: 🖼 Send to Image to image for the original and for every result; How to has a "What's new" page
- Create: every section folds down to one line showing what's set (click its name; collapse all / expand all;
  remembered), like DiffusionBee. Settings starts with only This Mac and Models open (fold all / open all; links to a
  setting open its section)
- Civitai: most downloads now need a signed-in account. The Civitai card asks for the API key up front (with the steps),
  and again in place when a download is refused (Save & download); the key is checked with Civitai when saved, sent as
  a header only to civitai.com (never to the file server it redirects to); clearer messages for a missing vs refused
  key; Troubleshooting lists every Civitai message
- Enhance & upscale speed-ups from ProtoArt Beautify: a tile planner (fewest tiles that fit the Mac's memory; padded
  to 64 px and cropped back), GPU memory handed back to macOS after every pass, sliced attention, ESRGAN in small
  tiles on 8 GB Macs, Turbo now loads (the tile ControlNet is unplugged while it's attached), new ⏩ Instant speed
  (upscaler only) and "Work at" 512 / 768 px (Auto = 512 px for the quick speeds on Macs under 16 GB)
- Embeddings (textual inversions) for SD 1.5 and SDXL (Pony / Illustrious / NoobAI too): Settings → Embeddings adds
  files (copied into Protoart's embeddings folder) or folders (used in place), From Civitai downloads them
  ("Textual Inversion", .safetensors or .pt read weights-only), and embeddings left in LoRA folders are found and no
  longer listed as LoRAs. Create shows only the embeddings for the chosen model's type; click one or type its name
- Enhance & upscale is much faster: new 🚀 Turbo speed (distilled LCM add-on: 4–8 steps, no negative-prompt pass),
  the two detail LoRAs are merged into the model once instead of applied on every step, Fast now works on Apple
  GPUs, and the output size shown is the real one (pictures are worked at 768 px on the short side × the factor).
  "Enhance Speed Test.command" times Turbo / Fast / Standard on your Mac
- Fix a type (Settings → LoRA folders, or "fix a type" under Create's model list) covers your own base model files
  too (SD 1.5 or SDXL); "Show unknown type" lists everything the app couldn't identify
- LoRA lists show only LoRAs made for the chosen model's type (unknown-type LoRAs are no longer shown for every
  model; the list counts them and links to Fix a LoRA's type, which has an "Unknown type only" filter)
- How to and Troubleshooting updated for everything in this release (LoRA types and folders, moved folders,
  Civitai, stalled downloads, Pony 8-bit conversion, image prompt errors, large enhances, deleting models)
- From Civitai (Settings → Models; also in the Models tab and under Create's model list): paste a civitai.com link,
  Check, Download. LoRAs go to the folder set to their type, SD 1.5 / SDXL / Pony checkpoints to your checkpoints
  folder; trigger words saved alongside; only .safetensors; resumes; optional Civitai API key for downloads that
  need an account; Civitai's NSFW flag is applied
- Sort into type folders (Settings → LoRA folders): moves each LoRA of a folder into a sub-folder for its type,
  reusing ones you have (Flux, sdxl, SD1…) and making the rest; shows the plan first; suggested when you add a
  folder of mixed LoRAs. A new install starts with SD 1.5 / SDXL / FLUX / ERNIE folders in Protoart's LoRA folder
- Fix a LoRA's type (Settings → LoRA folders, or "LoRA missing or the wrong type?" in Create's LoRA list): pick
  SD 1.5 / SDXL / FLUX / ERNIE for any LoRA; optionally the file (and its trigger-word / preview files) moves into
  the LoRA folder set to that type. Unclear DiffusionBee .tdict LoRAs count as SD 1.5
- Moved a folder? (Settings): point the app at a folder's new place (e.g. a new drive) and everything that used it
  follows: LoRA folders and their types, watched folders, added models, ⚑/● marks, presets and the Library's model
  records. Missing folders are flagged at startup. Picking the wrong folder is refused
- Long LoRA names wrap instead of being cut off; the ● People marker sits after the name, next to ⚑
- Enhance & upscale: Speed presets (⚡ Fast 10 steps DPM-Solver · Standard · ★ Best 30 steps) next to the Look presets,
  and a warning when the result would be very large
- LoRA folders can be assigned a model type (SD 1.5 / SDXL / FLUX / ERNIE, or Auto); DiffusionBee .tdict LoRAs are
  read from your own folders too
- Settings no longer loses sections in a small window (one column when narrow); tabs form two even rows when narrow
- Create's model and LoRA lists: ⚑ marks NSFW (click to change); ● tags a model or LoRA as made of real people,
  and the new Hide People switch hides those. Settings sections fold away (click a heading); long lists fold too
- DiffusionBee .tdict LoRAs, models and embeddings are now read from your own folders too (LoRA folders and watched
  model folders), not only from ~/.diffusionbee. Adding or watching a models folder that also holds LoRAs makes it a
  LoRA folder as well. (Before, a message wrongly said such files were already listed.)
- Models tab: ☆ Make default (Create starts with it), 🗑 Delete downloaded models (shared files kept), Move your own
  model files to the Trash; ↻ Refresh in Create, the Models tab and Settings
- Fixed: Pony and other SDXL checkpoint files failed in Low-memory mode ("Cannot copy out of meta tensor"). They're
  now converted to 8-bit once and the copy is saved, so later loads are quick
- Fixed: downloads could hang forever on a silent connection (the enhancer's first download, FLUX). Stalled
  connections now give up after 2 minutes and the download resumes next time; downloads use plain resumable HTTP
- Pony / Illustrious / NoobAI quality tags can be put straight into the prompt (⤴ put in prompt)
- On/off switches are now push buttons that light up amber when on, matching the rest of the panel
- Speed: a model can be loaded in the background before you press Generate: when the app opens (the one you used
  last, by default) and as soon as you pick one in Create. Uses idle time only, never downloads; Create shows
  "getting ready…" / "loaded, ready"
- Content filter: a Hide NSFW switch in Create, Library and Settings hides NSFW pictures (left out of the Library,
  covered elsewhere, click to look), models and LoRAs. Pictures are judged by their prompt and, if you turn it on,
  an on-device picture checker (Falconsai NSFW detector, ~340 MB once); models and LoRAs by name and training
  tags. Your own marks (pictures, models, LoRAs) always win
- New look: the whole app is a studio rack unit. Brushed-aluminium faceplate with procedurally generated scratches,
  dings and wear (drawn on this Mac at launch, no image files), rack ears and screws, engraved labels
- Bakelite knobs for Steps, Guidance and Images (drag, scroll or use the arrow keys; type in the amber readout),
  a detented rotary switch for the maximum size, bakelite faders, chrome bat-handle toggles and LED push buttons
- Analog VU meter whose needle shows the running job's progress, amber readouts for time left and the whole queue,
  Power / Busy / Fault LEDs
- Prompts are written in marker on strips of masking tape
- FLUX.1 Schnell on the fast engine (4 steps): 3-bit for 8 GB Macs, 4-bit and 8-bit for bigger ones; FLUX LoRAs and live previews
- Pony, Illustrious and NoobAI SDXL models are recognised: labelled, their LoRAs listed first, and their quality tags added automatically (can be switched off)
- Train SDXL and Pony / Illustrious / NoobAI LoRAs: the built-in SDXL trains on its full-precision original; time estimates per model type
- Train ERNIE LoRAs on the fast engine (on top of the 4-bit model; experimental on 8 GB Macs)
- Settings: choose the downloaded-models folder (e.g. an external drive) and move existing downloads there
- Models tab: download any model ahead of time (with progress), including ones too big for this Mac
- Settings → Look: Dark (black anodised, the default), Light (brushed aluminium with orange rack ears and trim)
  or Match macOS
- How to / About is now a printed operator's manual taped to the rack: dark ink on paper, easy to read in either look
- Knob readouts take exact typed values (e.g. CFG 12.3); the knobs turn in steps
- Library: search by seed (seed box, or type a number in the search box); "find all with this seed" in the picture details

## 0.2.0

- Long prompts and `(word:1.3)` weights, wildcards, prompt lists, random LoRAs
- Hi-res fix, face detailer, image prompts (IP-Adapter), comparison grid
- Inpainting, expanding (outpainting), OpenPose ControlNet, Depth Anything V2 depth maps
- CLIP skip with per-model defaults; edit in PhotoCraft or any editor
- Downloads work behind per-app firewalls (curl fallback)
- Security: Electron 44, scoped IPC handlers, deny-by-default permissions, strict CSP in the packaged app,
  Electron fuses, verified Python download, pinned dependencies, no file paths in picture metadata,
  redacted logs, no personal paths in builds, DMG checksums
- Apache-2.0 licence; third-party notices

## 0.1.0

- First test version: SD 1.5, SDXL and ERNIE-Image, LoRAs, presets, library, DiffusionBee import, training, tools
