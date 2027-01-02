// 🔗 Chain: a node canvas (like a patchbay, or ComfyUI's workflows) where a picture flows from one step to the next
// along cables: Make (text to image) → Redraw (image to image) → Edit with words → Tools (enhance, faces, upscale,
// cut-out, film). A step's Out can feed several steps (branches); each In takes one cable.
// Each step only offers the models that can do it: some models only make new pictures (MOSS-Image), some change a
// picture with words (FLUX.2 Klein, FLUX 3 Klein, MiniMax-H3), some can start from a picture (SD 1.5 / SDXL, Z-Image,
// ERNIE, FLUX…). The pure parts (FlowLogic) have no Vue in them so the tests can run them in Node.
(function () {
  // in: true = takes a picture · "text" = takes words (optional) · false = nothing goes in
  // out: what comes out of it (a picture; words; a picture with a selection on it)
  const TYPES = [
    { id: "pic", icon: "🖼", label: "Picture", in: false, out: "picture", group: "start", tip: "Start from a picture of yours (or the Tools picture)" },
    { id: "qr", icon: "▦", label: "QR code", in: false, out: "picture", group: "start", tip: "A QR code from a web address or words, made here (no AI): cable it into a ✨ Make step's 🦴 Guide with QR Code Monster and the picture hides a code that still scans" },
    { id: "prompts", icon: "📋", label: "Prompt list", in: false, out: "text", group: "start", tip: "One prompt per line: the whole chain runs once for each line (a batch). Cable it into a Make step" },
    { id: "make", icon: "✨", label: "Make", in: "text", out: "picture", group: "start", tip: "Make a new picture from words (text to image). Its In takes words from a 📋 Prompt list or 📝 Describe (optional)" },
    { id: "redraw", icon: "🔄", label: "Redraw", in: true, out: "picture", group: "change", tip: "Redraw the picture coming in with another model (image to image): adds detail, changes the style" },
    { id: "hires", icon: "🔍", label: "Hi-res fix", in: true, out: "picture", group: "change", tip: "Bigger with real new detail: the picture is enlarged (×1.5 or ×2) and a model redraws it lightly at the new size (the classic hires fix)" },
    { id: "edit", icon: "✏️", label: "Edit with words", in: true, out: "picture", group: "change", tip: "Change the picture coming in by telling a model what to change (FLUX.2 Klein, FLUX 3 Klein, MiniMax-H3). After 🎯 Select, only the selected part changes" },
    { id: "select", icon: "🎯", label: "Select", in: true, out: "mask", group: "change", tip: "Selects what you name (“the shirt”, “the sky”); the next Edit with words or Redraw changes only that part (inpainting)" },
    { id: "peel", icon: "🧅", label: "Peel layer", in: true, out: "picture", group: "change", tip: "Lifts off the parts you name (“the bottle”, or several: “the person, the dog”) onto their own layers and fills in what was behind them. 🧅 All into layers (as Image to image's Peel layers): one step, a layered .psd file and each layer in the Library. Or one part: Out the layer or the rest, to change each on its own and put them back with 🧩 Stack layers" },
    { id: "moodboard", icon: "🧩", label: "Moodboard", in: true, out: "picture", group: "change", tip: "Puts the pictures cabled in (2 to 6) on one board: columns, a grid or one big one, with their main colours in a strip. No AI: give the board to ✏️ Edit with words as the look to follow (📚 Moodboard → a new picture in its look)" },
    { id: "stack", icon: "🧩", label: "Stack layers", in: true, out: "picture", group: "change", tip: "Puts layers back together: the picture into In is the bottom, then each layer cabled in on top (from a 🧅 Peel layer, or a step after one: its outline is kept). Move, size and see-through for each; a layered .psd too if you like" },
    { id: "faceswap", icon: "🔁", label: "Face swap", in: true, out: "picture", group: "change", tip: "Puts the face from the picture cabled into Face onto the people in the picture coming in (Image to image → Face swap's settings). Only faces you have permission to use" },
    { id: "style", icon: "🎨", label: "Style transfer", in: true, out: "picture", group: "change", tip: "Redraws the picture coming in in the style of the picture cabled into Style, keeping what's in it (FLUX.2 Klein, FLUX 3 Klein or MiniMax-H3)" },
    { id: "wrap", icon: "🌀", label: "Wrap onto shape", in: true, out: "picture", group: "change", tip: "Prints the picture cabled into Design onto the picture coming in and bends it with the shape under it: a logo on a shirt follows its folds, a label follows a mug's curve. After 🎯 Select (“the shirt”), only there. No AI: lettering stays sharp" },
    { id: "expand", icon: "↔", label: "Expand", in: true, out: "picture", group: "change", tip: "Makes the picture bigger on the sides you pick and fills in the new part (outpainting, FLUX.2 Klein)" },
    { id: "paint", icon: "🖌", label: "Paint (no AI)", in: true, out: "picture", group: "change", tip: "Turns the picture into a painting or drawing in a second or two, no AI: oil, thick paint, watercolour, pastel, colour pencil, pencil sketch, pen and ink, comic or dots. Put a ✏️ Redraw after it at a light strength for real strokes plus AI detail" },
    { id: "facedetail", icon: "🎭", label: "Face detail", in: true, out: "picture", group: "finish", tip: "Finds each face, redraws it bigger and puts it back (ComfyUI's FaceDetailer): with Z-Image, ERNIE or FLUX.1 (each face cut out, redrawn lightly, stitched back) or an SD 1.5 / SDXL model" },
    { id: "handfix", icon: "🖐", label: "Fix hands & feet", in: true, out: "picture", group: "finish", tip: "Finds each hand (or 🦶 each foot; or 🦵 the arms and legs in the area ▭ marked on the 🖼 step), cuts it out with room around it and draws it again properly (FLUX.2 Klein, FLUX 3 Klein and Qwen-Image 2.1 are told what to fix; Z-Image, ERNIE or FLUX.1 redraw it at about 50%), then puts it back (like ComfyUI's hand detailer)" },
    { id: "relight", icon: "💡", label: "Relight", in: true, out: "picture", group: "finish", tip: "Lights the subject again as you describe (Tools → Relight's settings, IC-Light on an SD 1.5 model)" },
    { id: "describe", icon: "📝", label: "Describe", in: true, out: "text", group: "finish", tip: "Writes a prompt from the picture (Image → prompt). The next step uses it when its own words are empty; into a Make step it re-imagines the picture" },
    { id: "snapback", icon: "🧲", label: "SnapBack (keep unchanged pixels)", in: true, out: "picture", group: "finish", tip: "After any step that changed the picture (any model: Edit with words, Redraw, Inpaint, Face swap, Style…), every pixel the step didn't really change is put back exactly from the picture that went into that step, so only the real change comes from the model: no colour drift, softening or tiny shifts anywhere else. After a change to the whole picture (new light, a new look) the new colours stay and the original's sharp detail comes back where the shapes didn't change. Put one after each edit: each result goes on as the next step's picture. Its Original is found by itself (the picture before the step in front of it); cable another one in to choose. No AI, a few seconds" },
    { id: "hand", icon: "✋", label: "Touch up by hand", in: true, out: "picture", group: "finish", tip: "The chain pauses here and opens the picture in PhotoCraft, with the original photo beside it. Fix it by hand (copy the original face over, for one), save (⌘S) and the chain carries on with your picture" },
    { id: "tool", icon: "🧰", label: "Tool", in: true, out: "picture", group: "finish", tip: "Enhance & upscale, SeedVR2 upscale, restore faces, tiled upscale, cut out, film look, depth map, edge map (Canny)" },
  ];
  const TOOLS = [
    { id: "enhance", icon: "✨", label: "Enhance & upscale", hint: "Sharper and bigger (Tools → Enhance's settings)" },
    { id: "faces", icon: "🙂", label: "Restore faces", hint: "Cleans up faces (Tools → Restore faces' settings)" },
    { id: "tiled", icon: "🧩", label: "Tiled upscale", hint: "Bigger with new detail, tile by tile (Tools → Tiled upscale's settings)" },
    { id: "cutout", icon: "✂", label: "Cut out", hint: "Takes the background away (Tools → Cut out's settings)" },
    { id: "shape", icon: "⬛", label: "Black shape (silhouette)", hint: "The picture's dark parts (or a cut-out's outline) as a black shape on white, with a Threshold slider in ⚙ settings: into ✏️ Edit with words to fill the shape, or as a mask" },
    { id: "film", icon: "🎞", label: "Film look", hint: "Colour, grain and glow of a film (Tools → Film look's settings)" },
    { id: "detail", icon: "🔍", label: "Add detail (Z-Image Tile)", hint: "More detail, the picture kept: Z-Image Tile, the newest (as Image to image → Add detail); same size or 2× bigger" },
    { id: "seedvr2", icon: "🌱", label: "SeedVR2 upscale", hint: "Bigger with real detail made up (SeedVR2 3B, 4-bit): 2× by default, a few minutes on 8 GB Macs" },
    { id: "depth", icon: "🌊", label: "Depth map (Depth Anything V2)", hint: "A grey picture of how far away everything is (near is light). Into ✏️ Edit with words (FLUX.2 Klein) it keeps the layout while the words change the rest" },
    { id: "canny", icon: "✏️", label: "Edge map (Canny)", hint: "White outlines on black. Into ✏️ Edit with words (FLUX.2 Klein) it keeps the shapes while the words change the rest" },
    { id: "pose", icon: "🦴", label: "Pose map (OpenPose)", hint: "The person's pose as a coloured stick figure on black. Into ✏️ Edit with words with a photo of someone: they take that pose" },
    // 🌊 what the depth can do (postprocess/depth_fx.py): each reads the picture's depth itself
    { id: "lens_blur", icon: "🔭", label: "Lens blur (portrait mode)", hint: "What's at the focus stays sharp; nearer and farther things blur like a real lens" },
    { id: "fog", icon: "🌫", label: "Fog & distance haze", hint: "Mist that thickens with distance (farther colours paler and cooler)" },
    { id: "depthmask", icon: "🎯", label: "Near / far (select by depth)", hint: "Picks the subject in front (or the background) by distance: the next ✏️ Edit with words or Redraw changes only that part" },
    { id: "normal", icon: "🧊", label: "Normal map", hint: "Which way each surface faces (RGB): for relighting in other apps, and 3-D and game textures" },
    { id: "stereo", icon: "👓", label: "Stereo 3D", hint: "A 3-D picture: red-cyan (glasses) or side by side" },
    { id: "straighten", icon: "📐", label: "Straighten (perspective)", hint: "Leaning buildings and walls made straight, as Tools → 📐 Perspective's ⚡ Auto: the picture's own upright and level edges are found and corrected, cut to a clean rectangle. ⚙ settings: which lines, how much" },
    { id: "surface", icon: "🧷", label: "Place on a billboard or sign", hint: "Your design laid onto a billboard, sign, screen or wall in perspective, keeping its light and shade (no AI). Cable a 🎯 Select (“the billboard”) into In and the design into Design" },
    { id: "mockup3d", icon: "🧥", label: "3D Mockup (on a T-shirt, hoodie…)", hint: "The picture printed on a 3D garment (T-shirt, hoodie, tote, cap…), front, back or all over, rendered as a photo like Tools → 🧥 3D Mockup. No AI: quick. ⚙ settings: garment, colour, fabric, light, view" },
    { id: "angle", icon: "📷", label: "New camera angle", hint: "The same subject seen from another side or height (as Image to image → 📷 Camera angle), drawn by FLUX.2 Klein. ⚙ settings: which side, how high, how close" },
    { id: "camera", icon: "🎬", label: "3D camera move (clip)", hint: "A few seconds of slow camera move from the picture and its depth (nearer things move more), saved as a video: the end of a chain" },
    // 🎚 the Tools tab's adjusters (each with Tools' settings, and its own in ⚙ settings)
    { id: "adjust", icon: "🎚", label: "Adjust (a look or your preset)", hint: "Light and colour from Adjust: one of its Looks (Punchy, Detail pop, Moody, Film…) or a preset you saved there. No model: quick" },
    { id: "extract", icon: "💎", label: "Detail Extractor", hint: "Adjust's Detail Extractor filter on its own: pulls texture out everywhere, an HDR-like look, the picture otherwise kept. No model: quick" },
    { id: "gradmap", icon: "🌈", label: "Gradient map (recolour)", hint: "New colour for clothes, hair or anything, its folds and shine kept (no model): after a 🎯 Select (“the dress”), or a ▭ area on the Picture step, only that part; else the whole picture. Colour in ⚙ settings" },
    { id: "colorize", icon: "🖍", label: "Colourise", hint: "A black-and-white picture in colour (Tools → Colourise's settings)" },
    { id: "detail_lora", icon: "🔎", label: "Detail with a LoRA", hint: "A light redraw with a detail LoRA on an SD 1.5 / SDXL model (Tools → Detail with a LoRA's model and LoRA)" },
    { id: "harmonize", icon: "🌈", label: "Match colours", hint: "The subject's colours and light matched to the background around it, or the other way (Tools → Match colours' settings)" },
    { id: "fx", icon: "🧪", label: "Effects lab (engrave, glass)", hint: "Engraving lines or dots, or a glass lens (Tools → Effects lab's settings; the sparkler needs painting, so it stays in Tools)" },
    { id: "paper", icon: "📄", label: "Paper cut-out", hint: "The subject as a paper cut-out with an edge and a shadow (Tools → Paper cut-out's settings)" },
  ];
  // the ones people look for by name, one click each on the bar (a Tool step with its tool chosen)
  const QUICK = [
    { tool: "faces", icon: "🙂", label: "Face fix", tip: "Cleans up faces (Tools → Restore faces' settings)" },
    { tool: "enhance", icon: "⬆", label: "Upscale", tip: "Sharper and bigger (Tools → Enhance & upscale's settings)" },
    { tool: "detail", icon: "🔍", label: "Add detail", tip: "More detail and sharper edges, the picture kept: Z-Image Tile (the newest), same size or 2× bigger" },
    { tool: "tiled", icon: "🧩", label: "Tiled upscale", tip: "Bigger with new detail, tile by tile, like ComfyUI's Ultimate SD Upscale (Tools → Tiled upscale's settings)" },
  ];
  QUICK.push({ tool: "extract", icon: "💎", label: "Detail Extractor", tip: "Pulls texture out everywhere, an HDR-like look (Adjust's Detail Extractor filter): no model, quick" });
  QUICK.push({ tool: "adjust", icon: "🎚", label: "Adjust", tip: "One of Adjust's Looks or your own Adjust preset: light and colour, no model (quick)" });
  // 🧰 ＋ Tools ▾: every Tool step, by what it does (so Enhance, Add detail, Adjust… are one click, not hidden in a step)
  const TOOL_GROUPS = [
    { label: "Sharper & bigger", tools: ["enhance", "detail", "extract", "tiled", "seedvr2", "detail_lora", "faces"] },
    { label: "Colour & look", tools: ["adjust", "gradmap", "film", "colorize", "harmonize", "fx"] },
    { label: "Cut out & shapes", tools: ["cutout", "shape", "paper"] },
    { label: "Depth & 3-D", tools: ["depth", "lens_blur", "fog", "depthmask", "normal", "stereo", "camera"] },
    { label: "Mockups, angles & perspective", tools: ["mockup3d", "angle", "surface", "straighten"] },
    { label: "Guides for editing", tools: ["canny", "pose"] },
  ];
  // 🧭 Simple view's ＋ Add a step: the steps most chains are made of (the rest behind “All steps”)
  const SIMPLE_STEPS = ["pic", "make", "redraw", "edit", "faceswap", "peel", "stack", "wrap"];
  const SIMPLE_QUICK = ["faces", "enhance", "detail", "extract", "adjust"];
  // ＋ what usually comes next, under the last step of a chain (one click: added after it and cabled)
  const NEXT = {
    pic: [["edit"], ["redraw"], ["tool", "enhance"]],
    make: [["tool", "faces"], ["tool", "enhance"], ["edit"]],
    prompts: [["make"]],
    describe: [["make"]],
    select: [["edit"], ["redraw"]],
    _: [["tool", "faces"], ["tool", "enhance"], ["edit"]],
  };
  // 🎨 step colours (right-click a step → Colour, or its ● dot): steps that belong together, at a glance
  const COLORS = [
    { id: "", label: "None", hex: "" }, { id: "red", label: "Red", hex: "#e5484d" }, { id: "orange", label: "Orange", hex: "#f08c2b" },
    { id: "yellow", label: "Yellow", hex: "#e2c21b" }, { id: "green", label: "Green", hex: "#3fae5a" }, { id: "teal", label: "Teal", hex: "#1fa6a0" },
    { id: "blue", label: "Blue", hex: "#3d7be0" }, { id: "purple", label: "Purple", hex: "#8e5ce0" }, { id: "pink", label: "Pink", hex: "#d9529a" },
  ];
  // 🌊 depth effects' starting settings (Tools → 🌊 Depth effects can change them; a step's ⚙ settings win)
  const DEPTH_FX_BASE = {
    lens_blur: { strength: 0.5, focus: "near", dof: 0.08 },
    fog: { amount: 0.6, start: 0.2, cool: true },
    depthmask: { keep: "near", threshold: "auto" },
    normal: { strength: 4, directx: false },
    stereo: { strength: 0.5, mode: "anaglyph" },
    camera: { motion: "push", seconds: 4, amount: 0.5 },
  };
  const GROUPS = [{ id: "start", label: "Start" }, { id: "change", label: "Change" }, { id: "finish", label: "Finish" }];
  // 📚 the templates by what you want to do (like Image to image's four big choices)
  const TPL_CATS = [  // (one row of tabs; the description is each tab's tip)
    { id: "mine", icon: "⭐", label: "My chains", text: "Saved by you, and workflows you opened" },
    { id: "faces", icon: "👤", label: "Faces & people", text: "Swap faces or heads, poses, portraits" },
    { id: "fix", icon: "🩹", label: "Fix & restore", text: "Hands, faces, old photos, one thing" },
    { id: "style", icon: "🎨", label: "Style & look", text: "Copy a style, a new look" },
    { id: "make", icon: "✨", label: "Make & refine", text: "New pictures, old model → new" },
    { id: "bigger", icon: "⬆", label: "Bigger & wider", text: "Upscale with detail, more picture around it (outpaint)" },
    { id: "lines", icon: "✒️", label: "Line art & colouring", text: "Separate the lines, colouring pages, ink a sketch, colour it in" },
    { id: "mockup", icon: "🧥", label: "Mockups & layers", text: "3D T-shirts, billboards, new angles, straighten; peel parts off onto layers" },
    { id: "depth", icon: "🌊", label: "Depth", text: "Layout, lens blur, fog, 3-D" },
    { id: "bymodel", icon: "🧠", label: "By model", text: "What each model can do" },
  ];
  // 📚 the bigger kinds in smaller groups, each under a heading (a template not listed goes under “More”)
  const TPL_GROUPS = {
    faces: [["Swap a person or character", ["swapperson", "swapsmart", "swapbody", "charswap", "replacesubject", "swapanything"]],
            ["Faces and heads", ["faceswap", "faceblend", "headswap", "copyexpr", "portrait"]],
            ["Groups of people", ["addperson", "faceeach", "three_people"]],
            ["Poses and outfits", ["copyposesimple", "copypose", "faceposed", "posestyle", "poseoutfit"]]],
    fix: [["Hands, feet and faces", ["fixhandsfaces", "fixfeet", "fixlimbs", "facerepair"]],
          ["Old photos", ["restore", "restorefull", "adonis"]],
          ["Change or remove one thing", ["snapback", "inpaint", "inpaintfast", "removething", "paintrefine"]],
          ["Cut out", ["removebg", "product"]]],
    style: [["Copy a style", ["styleeasy", "style", "styletransfer", "stylewords", "img2img", "threestyles", "moodlook", "moodmake"]],
            ["A new look", ["restyle", "retrotv", "reimagine", "mossedit"]],
            ["Sketch and pencil", ["sketchrender", "sketchflat", "photopencil", "photopencilsplit"]],
            ["Recolour", ["colourlayer", "recolour"]],
            ["Hidden pictures", ["hidden", "illusionclip", "qrklein"]]],
  };
  // 🧠 Templates by model: the model a template likes best (its steps' prefer lists) -> one of these
  const TPL_MODELS = [
    { id: "klein", label: "FLUX.2 Klein", test: /klein|^flux2$/, about: "Fast editing with words and pictures: swaps, poses, repairs, styles" },
    { id: "h3", label: "MiniMax-H3", test: /h3/, about: "Many pictures at once: characters, outfits, swaps (needs a 16 GB+ Mac to be quick)" },
    { id: "zimage", label: "Z-Image", test: /zimage|z_image/, about: "Photoreal pictures from words, detail passes" },
    { id: "flux", label: "FLUX.1", test: /^flux$|flux1/, about: "Pictures from words, older FLUX LoRAs" },
    { id: "sd", label: "SD 1.5 / SDXL", test: /^sd15$|^sdxl$/, about: "ControlNet poses and depth, IP-Adapter, your older checkpoints" },
    { id: "other", label: "Other (Ernie, Qwen, Moss)", test: /ernie|qwen|moss/, about: "Other picture models" },
    { id: "tools", label: "No model (tools)", test: null, about: "Upscale, depth, faces: no picture model needed" },
  ];
  const PORT_GAP = 30;  // the extra inputs sit under the main one
  // 📚 Ready-made chains, after the layouts people start from most in ComfyUI. Each step: its type, settings, where it
  // sits (col, row) and the kinds of model it likes best (the first one of those on this Mac is picked).
  const TEMPLATES = [
    { id: "hidden", cat: "style", icon: "🌀", label: "Hidden picture: your picture hidden in a scene", tip: "You get one picture: a scene (a village, a forest…) that shows your picture when you step back or squint. As Image to image → 🌀 Hidden picture: choose the picture to hide (a shape, a word, a logo, a QR code or a photo; ◼ Turn it into a black shape first, in the step, for a photo), say what scene to hide it in, and set 🌀 How visible. FLUX.2 Klein 9B or Qwen-Image 2.1",
      steps: [{ type: "pic", at: [0, 0], name: "the picture to hide" },
              { type: "edit", at: [1, 0], recipe: "tf_illusion", faceRefs: false, scene: "a beautiful Italian village", recipeWeight: 1.25, prefer: ["flux2_klein9b_mlx_q4", "qwen21"], prompt: "turn the image into a beautiful Italian village while preserving the outlines and shapes of the original image" }],
      links: [[0, 1]] },
    { id: "illusionclip", cat: "style", icon: "🌀", label: "Hidden picture → a moving clip", tip: "You get a short video: your picture hidden in a scene (as 🌀 Hidden picture), then 🎬 a slow 3D camera move through it. The picture itself isn't redrawn, so what's hidden stays. Type the scene in the Edit step",
      steps: [{ type: "pic", at: [0, 0], name: "the picture to hide" },
              { type: "edit", at: [1, 0], recipe: "tf_illusion", faceRefs: false, scene: "a misty pine forest at dawn with sunbeams", recipeWeight: 1.25, prefer: ["flux2_klein9b_mlx_q4", "qwen21"], prompt: "turn the image into a misty pine forest at dawn with sunbeams while preserving the outlines and shapes of the original image" },
              { type: "tool", tool: "camera", at: [2, 0] }],
      links: [[0, 1], [1, 2]] },
    { id: "mockup3dtee", cat: "mockup", icon: "🧥", label: "Your picture on a 3D T-shirt (two views)", tip: "You get two photos of a 3D T-shirt with your picture printed on the front: one straight on, one turned ¾ (no AI, quick). Change the garment (hoodie, tote, cap…), colour, fabric and light in each 🧥 step's ⚙ settings",
      steps: [{ type: "pic", at: [0, 0], name: "the design" },
              { type: "tool", tool: "mockup3d", at: [1, 0], opts: { side: "front", view: "front" } },
              { type: "tool", tool: "mockup3d", at: [1, 1], opts: { side: "front", view: "three" } }],
      links: [[0, 1], [0, 2]] },
    { id: "mockup3dpattern", cat: "mockup", icon: "🧥", label: "A pattern all over a 3D hoodie", tip: "You get a photo of a 3D hoodie covered in your pattern (a seamless tile works best: Image to image → 🔁 Seamless pattern). Change the garment, colour and tile size in the 🧥 step's ⚙ settings",
      steps: [{ type: "pic", at: [0, 0], name: "the pattern" }, { type: "tool", tool: "mockup3d", at: [1, 0], opts: { garment: "hoodie", side: "all", scale: 1 } }],
      links: [[0, 1]] },
    { id: "billboard", cat: "mockup", icon: "🧷", label: "Your design on a billboard (or a sign, a screen)", tip: "You get the photo with your design on the billboard, in its perspective and light (no AI). Picture 1 is the photo with the billboard, Picture 2 your design; 🎯 Select finds “the billboard” (change it to “the sign”, “the TV screen”, “the poster on the wall”)",
      steps: [{ type: "pic", at: [0, 0], name: "the photo with the billboard" }, { type: "pic", at: [0, 1], name: "your design" },
              { type: "select", at: [1, 0], words: "the billboard" }, { type: "tool", tool: "surface", at: [2, 0] }],
      links: [[0, 2], [2, 3], [1, 3, "design"]] },
    { id: "straightenup", cat: "mockup", icon: "📐", label: "Straighten a leaning building, then upscale", tip: "You get the photo with its leaning walls made upright and level (as Tools → 📐 Perspective's ⚡ Auto), cut to a clean rectangle, then sharpened and enlarged. Choose Verticals only, Horizontals only or Both in the 📐 step's ⚙ settings",
      steps: [{ type: "pic", at: [0, 0], name: "the photo" }, { type: "tool", tool: "straighten", at: [1, 0] }, { type: "tool", tool: "enhance", at: [2, 0] }],
      links: [[0, 1], [1, 2]] },
    { id: "angles", cat: "mockup", icon: "📷", label: "New camera angles: three-quarter, side and back", tip: "You get the same subject from three other angles (three-quarter, side and from behind), drawn by FLUX.2 Klein as Image to image → 📷 Camera angle does. Pick any side, height or distance in each 📷 step's ⚙ settings",
      steps: [{ type: "pic", at: [0, 0], name: "the subject" },
              { type: "tool", tool: "angle", at: [1, 0], opts: { az: 45 } }, { type: "tool", tool: "angle", at: [1, 1], opts: { az: 90 } }, { type: "tool", tool: "angle", at: [1, 2], opts: { az: 180 } }],
      links: [[0, 1], [0, 2], [0, 3]] },
    { id: "anglemockup", cat: "mockup", icon: "📷", label: "A new angle, then on a 3D T-shirt", tip: "You get your subject redrawn from a three-quarter angle (FLUX.2 Klein), then printed on a 3D T-shirt (no AI). Change the angle and the garment in their ⚙ settings",
      steps: [{ type: "pic", at: [0, 0], name: "the subject" }, { type: "tool", tool: "angle", at: [1, 0], opts: { az: 45 } }, { type: "tool", tool: "mockup3d", at: [2, 0] }],
      links: [[0, 1], [1, 2]] },
    { id: "restyle", cat: "style", icon: "🧸", label: "Rebuild a photo in a new look (toy, clay, comic…)", tip: "Picture 1 is rebuilt as a glossy plastic toy (or clay, a comic, a watercolour…: change the words in brackets), keeping the scene, pose, framing and faces",
      steps: [{ type: "pic", at: [0, 0], name: "your photo" },
              { type: "edit", at: [1, 0], faceRefs: true, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "h3_image"], prompt: "Rebuild picture 1 as a (glossy plastic toy), keeping the scene, pose, framing and faces of the original." },
              { type: "tool", tool: "enhance", at: [2, 0] }],
      links: [[0, 1], [1, 2]] },
    // 🌊 what a picture's depth can do
    { id: "depthchar", cat: "depth", icon: "🌊", label: "Your character in a depth map's pose", tip: "Picture 1 gives the pose and layout (a depth map, or any photo: its depth is made), Picture 2 is your character, creature or object: it comes out in Picture 1's shape with Picture 2's look (RefControl depth LoRA, FLUX.2 Klein 4B), then sharpened and enlarged",
      steps: [{ type: "pic", at: [0, 0], name: "the pose / layout" }, { type: "pic", at: [0, 1], name: "your character" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "depth_ref", faceRefs: false, prefer: ["flux2_klein_mlx_q4"] },
              { type: "tool", tool: "enhance", at: [2, 0] }], links: [[0, 2], [1, 2, "p2"], [2, 3]] },
    { id: "depthlayout", cat: "depth", icon: "🧊", label: "Same layout, a new picture (depth)", tip: "The picture's depth map keeps where everything is, near and far; FLUX.2 Klein draws your words on it: a new scene, style or season with the same layout",
      steps: [{ type: "pic" }, { type: "tool", tool: "depth" },
              { type: "edit", prompt: "Image 1 is a depth map: a new, fully detailed picture with exactly its layout and distances: a misty fantasy forest at dawn, warm light through the trees", prefer: ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4", "flux3_klein_mlx_q4"] }],
      links: [[0, 1], [1, 2]] },
    { id: "depthcn", cat: "depth", icon: "🏛", label: "A new picture that follows a depth map (SD ControlNet)", tip: "ComfyUI's depth ControlNet tutorial as one chain: the picture is a depth map (or any photo: its depth is made first), and an SD 1.5 / SDXL model draws your words with its layout, perspective and distances. Good for architecture, rooms, landscapes and products. Your words: Create's prompt, or the ✨ step's",
      steps: [{ type: "pic", name: "the depth map (or a photo)" },
              { type: "make", guideOn: true, guideType: "depth", guideScale: 0.9, at: [1, 0], prefer: ["sdxl", "sd15"],
                prompt: "a modern house with large windows, evening light, architectural photo, highly detailed" },
              { type: "tool", tool: "enhance", at: [2, 0] }], links: [[0, 1, "guide"], [1, 2]] },
    { id: "depthref", cat: "depth", icon: "🧭", label: "Depth map + reference picture (SD)", tip: "Picture 1 sets the layout, near and far (any photo: its depth map is made first); Picture 2 lends its look, colours and style; your words say what it is. An SD 1.5 / SDXL model with a depth ControlNet (follow a shape) and an image prompt (copy a picture's look), then faces fixed and enlarged",
      steps: [{ type: "pic", at: [0, 0], name: "the layout" }, { type: "tool", tool: "depth", at: [1, 0] },
              { type: "pic", at: [0, 1], name: "the look" },
              { type: "make", guideOn: true, guideType: "depth", guideScale: 0.8, refOn: true, refScale: 0.6, at: [2, 0], prefer: ["sdxl", "sd15"],
                prompt: "a cosy reading nook by a large window, soft afternoon light, highly detailed" },
              { type: "tool", tool: "faces", at: [3, 0] }, { type: "tool", tool: "enhance", at: [4, 0] }],
      links: [[0, 1], [1, 3, "guide"], [2, 3, "ref"], [3, 4], [4, 5]] },
    { id: "wrapshirt", cat: "mockup", icon: "👕", label: "A logo or number on a shirt (wrapped)", tip: "You get the same photo with your logo printed on the shirt, following its folds. Picture 1 is the photo, Picture 2 the logo or number (a PNG with a see-through background is best). 🎯 Select finds the shirt, 🌀 Wrap onto shape prints the design there and bends it with the folds (no AI, so it stays sharp). Change “the shirt” to where it goes (the mug, the cap, the left sleeve)",
      steps: [{ type: "pic", at: [0, 0], name: "the photo" }, { type: "pic", at: [0, 1], name: "the logo or number" },
              { type: "select", at: [1, 0], words: "the shirt" }, { type: "wrap", at: [2, 0] }],
      links: [[0, 2], [2, 3], [1, 3, "design"]] },
    { id: "colourlayer", cat: "style", icon: "🎨", label: "Recolour clothing or an object (colour layer, Multiply)", tip: "You get the same photo with the shirt in a new colour, folds and shading kept. 🎯 Select finds the shirt, then 🌀 Wrap's 🎨 Colour lays a flat colour on it in Multiply, a colour fill layer clipped to the selection: it keeps the folds and shading (no AI, so nothing else changes). Pick the colour on the Wrap step; 🎚 shadows keeps the darkest seams. Best on light clothes (Multiply only darkens)",
      steps: [{ type: "pic", at: [0, 0], name: "the photo" }, { type: "select", at: [1, 0], words: "the shirt" },
              { type: "wrap", at: [2, 0], wrapColourOn: true, wrapColour: "#c0392b", wrapMap: "off" }],
      links: [[0, 1], [1, 2]] },
    { id: "moodlook", cat: "style", icon: "🧩", label: "Moodboard → a new picture in its look", tip: "Picture 1 is a moodboard (🧩 Moodboard in the Library makes one from your pictures, or cable 2-6 pictures into a 🧩 Moodboard step first). ✏️ Edit with words makes a new picture with its colours, light, textures and mood, not a copy of any picture on it: say what the new picture shows in the step's words",
      steps: [{ type: "pic", at: [0, 0], name: "the moodboard" },
              { type: "edit", at: [1, 0], prompt: "A new photograph of [WHAT IT SHOWS], in the look of this moodboard: its colour palette, lighting, textures, styling and mood. A new scene and composition, not a copy or collage of the pictures on the board. No text, no borders, no grid." }],
      links: [[0, 1]] },
    { id: "moodmake", cat: "style", icon: "🧩", label: "Pictures → moodboard → a new picture in its look", tip: "Pictures 1-3 go on a 🧩 Moodboard (no AI), then ✏️ Edit with words makes a new picture in its look. Add more pictures with ＋ on the Moodboard step (up to 6); say what the new picture shows in the edit step's words",
      steps: [{ type: "pic", at: [0, 0], name: "picture 1" }, { type: "pic", at: [0, 1], name: "picture 2" }, { type: "pic", at: [0, 2], name: "picture 3" },
              { type: "moodboard", at: [1, 0], moodCount: 3 },
              { type: "edit", at: [2, 0], prompt: "A new photograph of [WHAT IT SHOWS], in the look of this moodboard: its colour palette, lighting, textures, styling and mood. A new scene and composition, not a copy or collage of the pictures on the board. No text, no borders, no grid." }],
      links: [[0, 3], [1, 3, "m2"], [2, 3, "m3"], [3, 4]] },
    { id: "portraitmode", cat: "depth", icon: "🔭", label: "Portrait mode (lens blur)", tip: "The subject in front stays sharp, the background blurs like a real lens, then a light film look",
      steps: [{ type: "pic" }, { type: "tool", tool: "lens_blur" }, { type: "tool", tool: "film" }], links: [[0, 1], [1, 2]] },
    { id: "newbackground", cat: "depth", icon: "🎯", label: "New background, same subject (near / far)", tip: "The background is picked by distance (no words needed) and only it is redrawn: the person or thing in front stays exactly as it is",
      steps: [{ type: "pic" }, { type: "tool", tool: "depthmask", opts: { keep: "far" } },
              { type: "edit", prompt: "Replace the background with a sunlit seaside town on a hill, matching the light", prefer: ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4", "flux3_klein_mlx_q4", "h3_image"] }],
      links: [[0, 1], [1, 2]] },
    { id: "moodfog", cat: "depth", icon: "🌫", label: "Atmosphere: distance haze and film", tip: "Mist that thickens with distance, then a film look: depth and mood for landscapes and streets",
      steps: [{ type: "pic" }, { type: "tool", tool: "fog" }, { type: "tool", tool: "film" }], links: [[0, 1], [1, 2]] },
    { id: "parallax", cat: "depth", icon: "🎬", label: "Photo to a 3D camera move", tip: "Enlarged with detail, then a few seconds of slow push-in from its depth (nearer things move more): a parallax clip without a video model",
      steps: [{ type: "pic" }, { type: "tool", tool: "enhance" }, { type: "tool", tool: "camera" }], links: [[0, 1], [1, 2]] },
    { id: "hires", cat: "make", icon: "🔍", label: "Text to image + Hi-res fix", tip: "The classic: make it, then enlarge it ×1.5 and redraw it lightly for real detail",
      steps: [{ type: "make", prefer: ["sdxl", "zimage", "ernie", "sd15"] }, { type: "hires", strength: 0.35, scale: 1.5, prefer: ["sdxl", "zimage", "sd15", "flux"] }], links: [[0, 1]] },
    // 🕺 the two simplest (like Image to image → 🕺 Swap a character): two pictures in, one step, no download
    { id: "swapperson", cat: "faces", icon: "🕺", label: "Swap a character: put this person in that picture", tip: "1) The picture to change: drop it in the first 🖼 step. Several people in it? Press the step's ▭ Mark a face or area… and drag a box around the one who goes out: only they change. 2) Who goes in: drop them in the second 🖼 step. 3) ▶ Run. The ✏️ step uses 🔁 Replace subject on FLUX.2 Klein (9B gives the closest likeness), with close-ups of the new face. Only people who agreed to it",
      steps: [{ type: "pic", at: [0, 0], name: "1 · the picture to change (▭ mark the person if there are several)" }, { type: "pic", at: [0, 1], name: "2 · who goes in" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "replace_subject", faceRefs: true, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4"] }],
      links: [[0, 2], [1, 2, "p2"]] },
    { id: "addperson", cat: "faces", icon: "➕", label: "Add a person to a group picture", tip: "Someone joins a picture that already has people in it. 1) the group picture: press the step's ▭ Mark a face or area… and drag a box over the empty space where the new person should stand, about as tall as the others; 2) who joins: a clear picture of them (full body is best); ▶ Run. Only the boxed area is redrawn, so everyone else stays exactly as they are. The ✏️ step uses FLUX.2 Klein (9B gives the closest likeness) with close-ups of the new face. Only people who agreed to it",
      steps: [{ type: "pic", at: [0, 0], name: "1 · the group picture (▭ box the empty space for them)" }, { type: "pic", at: [0, 1], name: "2 · who joins (full body is best)" },
              { type: "edit", pics: 1, at: [1, 0], area: true, faceRefs: true, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4"],
                prompt: "Add the person from Picture 2 into Picture 1, standing in the empty space beside the others: the same person (face, hair, build and clothes), at the same scale and height as the people next to them, from head to toe as far as the picture shows, facing the same way as the group, in the same light, colours, focus and film grain. Keep everyone and everything else in Picture 1 exactly as it is." }],
      links: [[0, 2], [1, 2, "p2"]] },
    { id: "swapsmart", cat: "faces", icon: "🧬", label: "Swap a character: Smart character swap (Klein 9B)", tip: "Like “put this person in that picture”, with the Smart character swap LoRA (Apache-2.0, fetched when the chain runs): it keeps hands, hair or things in front of the face in front. 1) the picture to change (▭ mark the person if there are several), 2) who goes in, ▶ Run. FLUX.2 Klein 9B. Only people who agreed to it",
      steps: [{ type: "pic", at: [0, 0], name: "1 · the picture to change (▭ mark the person if there are several)" }, { type: "pic", at: [0, 1], name: "2 · who goes in" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "smart_swap", faceRefs: true, prefer: ["flux2_klein9b_mlx_q4"] }],
      links: [[0, 2], [1, 2, "p2"]] },
    { id: "swapbody", cat: "faces", icon: "🧍", label: "Swap a character: whole body, clothes too (BFS, Qwen-Image 2.1)", tip: "The whole person from picture 2 (face, clothes, build) in picture 1's pose, place and light, with BFS's Body swap LoRA (MIT, fetched when the chain runs) on Qwen-Image 2.1 Edit. A full-body picture 2 works best. Only people who agreed to it",
      steps: [{ type: "pic", at: [0, 0], name: "1 · the picture to change" }, { type: "pic", at: [0, 1], name: "2 · who goes in (full body is best)" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "body_swap", faceRefs: true, prefer: ["qwen21_turbo_mlx_q4", "krea2_turbo_mlx_q4", "krea2_turbo_mlx_mixed"] }],
      links: [[0, 2], [1, 2, "p2"]] },
    { id: "copyexpr", cat: "faces", icon: "😀", label: "Copy an expression", tip: "Picture 1 is the person, Picture 2 a photo of the expression to copy (a smile, a laugh, surprise, a wink…). Only the face in Picture 1 changes, edited close up and stitched back, so the rest stays exactly as it was (FLUX.2 Klein 9B; 🎯 Google's face points outline the face and measure the mouth)",
      steps: [{ type: "pic", at: [0, 0], name: "1 · the person" }, { type: "pic", at: [0, 1], name: "2 · the expression to copy" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "tf_copy_expression", faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"] }],
      links: [[0, 2], [1, 2, "p2"]] },
    { id: "copyposesimple", cat: "faces", icon: "🦴", label: "Swap a character: copy a pose", tip: "Picture 1 is the person (they keep their face, hair and clothes), Picture 2 the pose to copy (a photo, a drawing or a 🧍 Pose library mannequin). One ✏️ Edit with words step with the Copy Pose LoRA (Civitai, non-commercial; downloaded the first time)",
      steps: [{ type: "pic", at: [0, 0], name: "the person" }, { type: "pic", at: [0, 1], name: "the pose to copy" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "copy_pose", faceRefs: false, prefer: ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4"] }],
      links: [[0, 2], [1, 2, "p2"]] },
    { id: "three_people", cat: "faces", icon: "👥", label: "Three people, each with their own LoRA", tip: "Like ComfyUI's regional “Moss Canvas” workflows: 1) one picture of the whole scene with three people side by side, from your words; 2) each person is selected on their own (🎯 the 1st, 2nd and 3rd from the left) and 🔄 redrawn with their own description and LoRA. In each 🔄 Redraw step: write that person's description and add their LoRA (🎚 + LoRA). Works with MOSS-Image, Z-Image, FLUX.2 Klein or SDXL, each with a LoRA of its own type (one model type for every step). A wide size (3:2) gives each person room; strength 0.5 keeps the pose and dress, higher gives the LoRA more say over the face",
      steps: [{ type: "make", at: [0, 0], prefer: ["moss", "zimage", "flux2", "sdxl"],
                prompt: "Candid amateur iPhone photograph of three adult women in their late twenties standing close together and embracing at an elegant rooftop bar at night, arms around each other's waists and shoulders, warm string lights and a softly blurred city skyline behind them, natural skin texture, soft golden light, framed from the knees up. On the left, a woman with long straight auburn hair in a forest-green satin slip dress. In the middle, a woman with long dark wavy hair in a black velvet off-the-shoulder evening gown. On the right, a woman with dark hair in a high bun in a champagne-gold sequined halter dress." },
              { type: "select", at: [1, 0], words: "the woman", which: 1, of: 3 },
              { type: "redraw", at: [2, 0], strength: 0.5, prefer: ["moss", "zimage", "flux2", "sdxl"], prompt: "[PERSON 1 + their trigger word]: a woman with long straight auburn hair in a forest-green satin slip dress, smiling at the camera, natural skin texture" },
              { type: "select", at: [3, 0], words: "the woman", which: 2, of: 3 },
              { type: "redraw", at: [4, 0], strength: 0.5, prefer: ["moss", "zimage", "flux2", "sdxl"], prompt: "[PERSON 2 + their trigger word]: a woman with long dark wavy hair in a black velvet off-the-shoulder evening gown, soft smile, natural skin texture" },
              { type: "select", at: [5, 0], words: "the woman", which: 3, of: 3 },
              { type: "redraw", at: [6, 0], strength: 0.5, prefer: ["moss", "zimage", "flux2", "sdxl"], prompt: "[PERSON 3 + their trigger word]: a woman with dark hair in a high bun in a champagne-gold sequined halter dress, laughing, natural skin texture" },
              { type: "tool", tool: "enhance", at: [7, 0] }],
      links: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]] },
    { id: "portrait", cat: "faces", icon: "🎭", label: "Portrait: face detail + upscale", tip: "Make a portrait, redraw each face bigger (FaceDetailer), then sharpen and enlarge",
      steps: [{ type: "make", prefer: ["sdxl", "sd15"] }, { type: "facedetail", strength: 0.4, prefer: ["sdxl", "sd15"] }, { type: "tool", tool: "enhance" }], links: [[0, 1], [1, 2]] },
    { id: "refiner", cat: "make", icon: "🔗", label: "Base model + refiner", tip: "One model makes it, a second one redraws it lightly for detail (SDXL's refiner idea), then faces are cleaned up",
      steps: [{ type: "make", prefer: ["ernie", "zimage", "sdxl", "sd15"] }, { type: "redraw", strength: 0.3, prefer: ["zimage", "sdxl", "flux", "sd15"] }, { type: "tool", tool: "faces" }], links: [[0, 1], [1, 2]] },
    { id: "restore", cat: "fix", icon: "🖼", label: "Old photo restore", tip: "Your photo: faces cleaned up, then sharpened and enlarged",
      steps: [{ type: "pic" }, { type: "tool", tool: "faces" }, { type: "tool", tool: "enhance" }], links: [[0, 1], [1, 2]] },
    { id: "adonis", cat: "fix", icon: "✨", label: "Upscale and rebuild detail (Adonis)", tip: "Your picture enlarged, then FLUX.2 Klein 9B with Adonis Refine rebuilds its detail (eyes, hair, skin texture, clean edges) keeping the same people and layout, then Adonis Polish cleans up what's left. For soft, small, noisy or printed (halftone) pictures. Needs FLUX.2 Klein 9B; the two Adonis files (~1 GB each) download the first time",
      steps: [{ type: "pic" }, { type: "tool", tool: "enhance" },
              { type: "edit", recipe: "tf_adonis", prefer: ["flux2_klein9b_mlx_q4"] }, { type: "edit", recipe: "tf_adonis_post", prefer: ["flux2_klein9b_mlx_q4"] }],
      links: [[0, 1], [1, 2], [2, 3]] },
    { id: "img2img", cat: "style", icon: "🎨", label: "Picture in a new style", tip: "Your picture redrawn by a model following your words (image to image), then upscaled",
      steps: [{ type: "pic" }, { type: "redraw", strength: 0.55, prefer: ["zimage", "sdxl", "flux", "sd15"] }, { type: "tool", tool: "enhance" }], links: [[0, 1], [1, 2]] },
    { id: "recolour", cat: "style", icon: "🌈", label: "Recolour clothes (gradient map)", tip: "🎯 Select finds “the dress”, then 🌈 Gradient map gives it a new colour that keeps its folds, shine and sequins (no model, quick). Change the words to what to recolour (the jacket, her hair, the car) and pick the colour in the step's ⚙ settings",
      steps: [{ type: "pic" }, { type: "select", words: "the dress" }, { type: "tool", tool: "gradmap", opts: { preset: "red", useColour: false, lift: 0.35 } }],
      links: [[0, 1], [1, 2]] },
    { id: "removething", cat: "fix", icon: "🖌", label: "Remove a thing (a fence, wires, a sign)", tip: "🎯 Select finds it by name (or paint it on the Select step's picture), then ✏️ Edit with words takes it out and draws in what was behind it; only that part changes. Change “the fence” in both steps to what you want gone",
      steps: [{ type: "pic" }, { type: "select", words: "the fence" },
              { type: "edit", recipe: "tf_remove_painted", faceRefs: false, prompt: "Remove the fence from the photograph completely, every part of it, and draw in naturally what was behind it, continuing the background, the subject and the light as if it had never been there.\nKeep everything else exactly the same: the same people, faces, fur, colours, light, focus and framing. Add nothing new.", prefer: ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4", "flux3_klein_mlx_q4", "h3_image"] }],
      links: [[0, 1], [1, 2]] },
    { id: "inpaintfast", cat: "fix", icon: "🖌", label: "Inpaint: paint a part, redraw only it (Z-Image, Klein…)", tip: "You get the same picture with only the part you mark redrawn, fitting its light and colours (like adding glasses). In 🎯 Select press 🖌 to paint it (or say what it is), write what goes there in 🔄 Redraw, and keep Change at 100% to draw it from scratch. Works with Z-Image, FLUX.2 Klein, Krea 2, FLUX.1, ERNIE (Turbo and full) and SD models: pick one in the Redraw step",
      steps: [{ type: "pic", at: [0, 0], name: "the photo" }, { type: "select", at: [1, 0], words: "the eyes" },
              { type: "redraw", at: [2, 0], strength: 1.0, prompt: "realistic glasses", prefer: ["zimage_turbo_mlx_q8", "zimage_turbo_mlx_q4", "flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "krea2_turbo_mlx_q4", "sdxl", "sd15"] }],
      links: [[0, 1], [1, 2]] },
    { id: "snapback", cat: "fix", icon: "🧲", label: "Edit, then SnapBack (only the change is new)", tip: "✏️ Edit with words (or swap it for any model step), then 🧲 SnapBack: every pixel the edit didn't really change is put back exactly from your picture, so small precise edits leave the rest untouched, with no colour drift or softening. Add more Edit → SnapBack pairs after it: each result is the next one's picture",
      steps: [{ type: "pic", at: [0, 0] }, { type: "edit", at: [1, 0], prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"] }, { type: "snapback", at: [2, 0] }],
      links: [[0, 1], [1, 2]] },
    { id: "inpaint", cat: "fix", icon: "🎯", label: "Change one thing (inpaint)", tip: "Select something by name, then change only that part with words",
      steps: [{ type: "pic" }, { type: "select", words: "the shirt" }, { type: "edit", prompt: "Make it a red leather jacket", prefer: ["flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "h3_image"] }], links: [[0, 1], [1, 2]] },
    { id: "posestyle", cat: "faces", icon: "🐈", label: "Your character, a pose, a new style", tip: "Picture 1 sets the pose and framing, Picture 2 is who it is (your cat, a person); an edit model paints them in your style, then it's sharpened and enlarged. Works with any style, on 8 GB Macs (FLUX.2 Klein)",
      steps: [{ type: "pic", at: [0, 0], name: "the pose" }, { type: "pic", at: [0, 1], name: "who" },
              { type: "edit", pics: 1, at: [1, 0], prompt: "The cat from Picture 2 in exactly the pose, framing and position of Picture 1, as a colourful Victorian oil painting: rich warm colours, visible brush strokes, an ornate gold frame. Keep the cat's markings and face from Picture 2.", prefer: ["flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "flux2_klein9b_mlx_q4", "h3_image"] },
              { type: "tool", tool: "enhance", at: [2, 0] }], links: [[0, 2], [1, 2, "p2"], [2, 3]] },
    { id: "faceswap", cat: "faces", icon: "🔁", label: "Replace one person's face + detail + upscale", tip: "Picture 1 is the picture to change, Picture 2 is whose face goes in: the face is swapped, each face is cut out, redrawn lightly at 30% by Z-Image (or ERNIE, FLUX.1, SDXL) for skin detail and put back, then it's sharpened and enlarged. Only faces you have permission to use",
      steps: [{ type: "pic", at: [0, 0], name: "the picture" }, { type: "pic", at: [0, 1], name: "the face" },
              { type: "faceswap", at: [1, 0] }, { type: "facedetail", strength: 0.3, prefer: ["zimage", "ernie", "flux", "sdxl", "sd15"], at: [2, 0] },
              { type: "tool", tool: "enhance", at: [3, 0] }], links: [[0, 2], [1, 2, "face"], [2, 3], [3, 4]] },
    { id: "peellayers", cat: "mockup", icon: "🧅", label: "Change the person and the background apart, then put them back", tip: "The person is peeled off as a layer and the background filled in behind them; each is changed on its own (the person's outfit with Edit with words, the background redrawn as a new place), then 🧩 Stack layers puts the person back on the new background, with their outline kept. Say what to peel off and what to change in each step; move or size the person in Stack layers",
      steps: [{ type: "pic", at: [0, 0], name: "the picture" },
              { type: "peel", at: [1, 0], describe: "the person", peelOut: "layer" },
              { type: "peel", at: [1, 1], describe: "the person", peelOut: "rest" },
              { type: "edit", at: [2, 0], prefer: ["flux2_klein_mlx_q4"], prompt: "Change the jacket to a red leather jacket, keep everything else the same." },
              { type: "edit", at: [2, 1], prefer: ["flux2_klein_mlx_q4"], prompt: "Make it a snowy city street at night, keep the layout." },
              { type: "stack", at: [3, 0], layerCount: 1 }],
      links: [[0, 1], [0, 2], [1, 3], [2, 4], [4, 5], [3, 5, "l1"]] },
    { id: "peelmove", cat: "mockup", icon: "🧩", label: "Peel something off, restyle it, and move it", tip: "What you name is peeled off as a layer, the picture filled in behind it; the layer gets a new look (Adjust) and 🧩 Stack layers puts it back where you like (move and size it there), with a layered .psd beside the picture for Photoshop",
      steps: [{ type: "pic", at: [0, 0], name: "the picture" },
              { type: "peel", at: [1, 0], describe: "the car", peelOut: "layer" },
              { type: "peel", at: [1, 1], describe: "the car", peelOut: "rest" },
              { type: "tool", tool: "adjust", at: [2, 0] },
              { type: "stack", at: [3, 0], layerCount: 1, psd: true }],
      links: [[0, 1], [0, 2], [1, 3], [2, 4], [3, 4, "l1"]] },
    { id: "mossedit", cat: "style", icon: "📐", label: "MOSS-Image edit + 4× upscale", tip: "RunComfy's MOSS-Image SFT edit workflow, the Mac way: MOSS-Image with its edit LoRA changes your picture as you say (colour, outfit, light, season, style; 30 steps), then ⬆ Upscale makes it 4× bigger (the app's own enlarger, standing in for the PiD 4× decoder, which needs a big graphics card). Say what to change in the edit step, and name pictures as image 1, image 2…",
      steps: [{ type: "pic", at: [0, 0], name: "the picture" },
              { type: "edit", at: [1, 0], prefer: ["moss_mlx"], prompt: "Make it a snowy winter evening, keep everything else the same." },
              { type: "tool", tool: "enhance", at: [2, 0], opts: { upscale_factor: 4 } }],
      links: [[0, 1], [1, 2]] },
    { id: "faceblend", cat: "faces", icon: "🧩", label: "Replace a face by blending a photo (no AI) + upscale", tip: "Picture 1 is the picture to change, Picture 2 is the photo whose face goes in: the real face is lined up, its colours matched and blended in seamlessly, then it's sharpened and enlarged. No AI look and nothing to download; best when both faces look the same way. Only faces you have permission to use",
      steps: [{ type: "pic", at: [0, 0], name: "the picture" }, { type: "pic", at: [0, 1], name: "the face" },
              { type: "faceswap", swapModel: "blend", at: [1, 0] }, { type: "tool", tool: "enhance", at: [2, 0] }],
      links: [[0, 2], [1, 2, "face"], [2, 3]] },
    { id: "faceeach", cat: "faces", icon: "👥", label: "Replace several people's faces (group photo)", tip: "The faces in the group photo are A, B, C… from the left (🔍 Which face is which? on the Face swap step shows the letters). Cable person A's real photo into A1 (more photos of them into A2, A3), person B's into B1…: each face gets its own person, then the faces get detail and it's enlarged. Only faces you have permission to use",
      steps: [{ type: "pic", at: [0, 0], name: "the group photo" }, { type: "pic", at: [0, 1], name: "person A" },
              { type: "pic", at: [0, 2], name: "person B" },
              { type: "faceswap", which: "each", persons: [1, 1], at: [1, 0] },
              { type: "facedetail", strength: 0.3, prefer: ["zimage", "ernie", "flux", "sdxl", "sd15"], at: [2, 0] },
              { type: "tool", tool: "enhance", at: [3, 0] }],
      links: [[0, 3], [1, 3, "p0_0"], [2, 3, "p1_0"], [3, 4], [4, 5]] },
    { id: "faceposed", cat: "faces", icon: "🕴", label: "A character in a new pose, with their own face", tip: "Picture 1 is the pose, Picture 2 is the character (body, clothes, look, face): FLUX.2 Klein puts the character in the pose, then the character's own face is swapped back in (the Face swap step takes it from Picture 2 by itself: pick another picture under Face from for a different face), the faces get detail and it's enlarged. Only faces you have permission to use",
      steps: [{ type: "pic", at: [0, 0], name: "the pose" }, { type: "pic", at: [0, 1], name: "the character" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "into_pose", faceRefs: true, prefer: ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4", "flux3_klein_mlx_q4", "h3_image"] },
              { type: "faceswap", at: [2, 0] }, { type: "facedetail", strength: 0.3, prefer: ["zimage", "ernie", "flux", "sdxl", "sd15"], at: [3, 0] },
              { type: "tool", tool: "enhance", at: [4, 0] }],
      links: [[0, 2], [1, 2, "p2"], [2, 3], [1, 3, "face"], [3, 4], [4, 5]] },
    { id: "replacesubject", cat: "faces", icon: "🔁", label: "Replace subject (keep the pose and background) + upscale", tip: "Picture 1 keeps its framing, pose and background; the person (or character) in Picture 2 takes their place: FLUX.2 Klein with the Replace Subject LoRA (Civitai, non-commercial; downloaded the first time), then sharpened and enlarged. Best when both are framed alike (same angle, same number of people)",
      steps: [{ type: "pic", at: [0, 0], name: "the scene (pose, background)" }, { type: "pic", at: [0, 1], name: "the new subject" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "replace_subject", faceRefs: false, prefer: ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4"] },
              { type: "tool", tool: "enhance", at: [2, 0] }], links: [[0, 2], [1, 2, "p2"], [2, 3]] },
    { id: "charswap", cat: "faces", icon: "🔄", label: "Character swap with MiniMax-H3 + upscale", tip: "Picture 1 keeps its background, light, camera, pose and everyone else; the whole character in Picture 2 (face, hair, outfit; a photo, a drawing or a 3D character) takes the person's place: MiniMax-H3-Image with the Character Swap LoRA (~155 MB the first time), then sharpened and enlarged. Only people who agreed to it",
      steps: [{ type: "pic", at: [0, 0], name: "the scene" }, { type: "pic", at: [0, 1], name: "the character" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "character_swap", faceRefs: false, prefer: ["h3_image"] },
              { type: "tool", tool: "enhance", at: [2, 0] }], links: [[0, 2], [1, 2, "p2"], [2, 3]] },
    { id: "poseoutfit", cat: "faces", icon: "🧍", label: "Person + pose + outfit → one picture", tip: "Picture 1 is the person, Picture 2 a photo of the pose (its 🦴 pose map is made), Picture 3 the outfit: the person comes out in that pose wearing that outfit (FLUX.2 Klein; like the Qwen Edit Plus OpenPose workflow). Name the clothes in the words for a closer match",
      steps: [{ type: "pic", at: [0, 0], name: "the person" }, { type: "pic", at: [0, 1], name: "the pose" }, { type: "pic", at: [0, 2], name: "the outfit" },
              { type: "tool", tool: "pose", at: [1, 1] },
              { type: "edit", pics: 2, at: [2, 0], faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "h3_image"],
                prompt: "The person in picture 1 is in the pose of the stick figure in picture 2, wearing the jacket, shirt and trousers of picture 3. Keep the face, hair, skin and body of picture 1, and a plain studio background." },
              { type: "tool", tool: "enhance", at: [3, 0] }],
      links: [[0, 4], [1, 3], [3, 4, "p2"], [2, 4, "p3"], [4, 5]] },
    { id: "swapanything", cat: "faces", icon: "🎭", label: "Swap anything (a face, hair, a top…) from another picture", tip: "Picture 1 is the picture to change, Picture 2 has what goes in: 🎯 Select names the part (the face and hair, the jacket…), or ▭ Mark an area on Picture 1 and take the Select out. Only that part changes (FLUX.2 Klein, like the Flux Swap-Anything workflow). Faces only of people who agreed to it",
      steps: [{ type: "pic", at: [0, 0], name: "the picture to change" }, { type: "pic", at: [0, 1], name: "what goes in" },
              { type: "select", at: [1, 0], words: "the face and hair" },
              { type: "edit", pics: 1, at: [2, 0], faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "flux3_klein_mlx_q4"],
                prompt: "Replace the selected part of picture 1 with the same part from picture 2, matching picture 1's skin tone, lighting, angle and expression. Keep everything else in picture 1 exactly as it is." },
              { type: "tool", tool: "faces", at: [3, 0] }],
      links: [[0, 2], [2, 3], [1, 3, "p2"], [3, 4]] },
    { id: "copypose", cat: "faces", icon: "🦴", label: "Copy a pose (keep the person) + upscale", tip: "Picture 1 is the person (face, clothes, look), Picture 2 the pose and framing (a photo, a drawing or a 🧍 Pose library mannequin): FLUX.2 Klein with the Copy Pose LoRA (Civitai, non-commercial; downloaded the first time), then sharpened and enlarged",
      steps: [{ type: "pic", at: [0, 0], name: "the person" }, { type: "pic", at: [0, 1], name: "the pose" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "copy_pose", faceRefs: false, prefer: ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4"] },
              { type: "tool", tool: "enhance", at: [2, 0] }], links: [[0, 2], [1, 2, "p2"], [2, 3]] },
    { id: "headswap", cat: "faces", icon: "🧑", label: "Head swap with an edit model + upscale", tip: "Picture 1 is the scene, Picture 2 is who: FLUX.2 Klein (or H3) puts the whole head in, hair and all, matching the light and skin tone (better than a face swap when the angle or hair differs), then faces are cleaned up and it's enlarged. For Picture 2 use a big, sharp, front-facing photo of the face: a small face loses its detail",
      steps: [{ type: "pic", at: [0, 0], name: "the scene" }, { type: "pic", at: [0, 1], name: "who" },
              { type: "edit", pics: 1, at: [1, 0], recipe: "head_swap", faceRefs: true, prefer: ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4"] },
              { type: "tool", tool: "faces", at: [2, 0] }, { type: "tool", tool: "enhance", at: [3, 0] }], links: [[0, 2], [1, 2, "p2"], [2, 3], [3, 4]] },
    { id: "oldnew", cat: "make", icon: "⏩", label: "Your SDXL / SD 1.5 look, finished by a newer model", tip: "Make it with an SD model (your LoRAs and styles), then a newer model (FLUX, Z-Image or ERNIE) redraws it at 40%: fixes hands, faces, text and adds detail while keeping the look, then it's enlarged",
      steps: [{ type: "make", prefer: ["sdxl", "sd15"] }, { type: "redraw", strength: 0.4, prefer: ["flux", "zimage", "ernie", "qwen21"] },
              { type: "tool", tool: "enhance" }], links: [[0, 1], [1, 2]] },
    { id: "posenew", cat: "make", icon: "🕺", label: "A pose with SDXL, finished by a newer model", tip: "A photo of a pose guides SDXL / SD 1.5 (ControlNet), then a newer model (FLUX, Z-Image or ERNIE) redraws it at 45% for realism and detail, faces are redrawn bigger and it's enlarged",
      steps: [{ type: "pic", name: "the pose" }, { type: "make", guideOn: true, guideType: "openpose", prefer: ["sdxl", "sd15"], at: [1, 0] },
              { type: "redraw", strength: 0.45, prefer: ["flux", "zimage", "ernie", "qwen21"], at: [2, 0] },
              { type: "facedetail", strength: 0.35, prefer: ["zimage", "ernie", "flux", "sdxl", "sd15"], at: [3, 0] }, { type: "tool", tool: "enhance", at: [4, 0] }],
      links: [[0, 1, "guide"], [1, 2], [2, 3], [3, 4]] },
    { id: "facerepair", cat: "fix", icon: "🩹", label: "Repair a damaged face with photos of the person", tip: "Picture 1 is the damaged photo (stains, paint, scratches, tears, blur over the face); Pictures 2 and 3 are clear photos of the same person. An edit model cleans the damage and rebuilds the face from those photos, 🔁 Face swap (HyperSwap) puts their exact likeness back from the same photos, then the face is restored and it's enlarged. Several people in the photo? ▭ Mark a face… on Picture 1 and only that face is repaired. Only people who agreed to it, or your own family's photos",
      steps: [{ type: "pic", at: [0, 0], name: "the damaged photo" }, { type: "pic", at: [0, 1], name: "a clear photo of them" }, { type: "pic", at: [0, 2], name: "another clear photo" },
              { type: "edit", pics: 2, at: [1, 0], recipe: "face_repair", faceRefs: true, prefer: ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4", "flux3_klein_mlx_q4", "h3_image"] },
              { type: "faceswap", facePics: 1, swapModel: "hyperswap", at: [2, 0] },
              { type: "tool", tool: "faces", at: [3, 0] }, { type: "tool", tool: "enhance", at: [4, 0] }],
      links: [[0, 3], [1, 3, "p2"], [2, 3, "p3"], [3, 4], [1, 4, "face"], [2, 4, "f2"], [4, 5], [5, 6]] },
    { id: "restorefull", cat: "fix", icon: "🧓", label: "Old photo: repair, faces, upscale, colour", tip: "In the order restorers use: an edit model repairs scratches, creases and fading first, faces are restored, it's enlarged, and colour is added last (take the colour step out to keep it black and white)",
      steps: [{ type: "pic" }, { type: "edit", prompt: "Restore this old photo: remove the scratches, dust, creases, stains and tears, and repair the faded and damaged areas. Keep every face, expression, detail and the composition exactly as they are. Don't add colour.", prefer: ["flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "flux2_klein9b_mlx_q4", "h3_image"] },
              { type: "tool", tool: "faces" }, { type: "tool", tool: "enhance" },
              { type: "edit", prompt: "Colourise this photo with natural, realistic colours for its era: true skin tones, believable clothing and background colours. Keep every detail, face and the composition exactly.", prefer: ["flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "flux2_klein9b_mlx_q4", "h3_image"] }],
      links: [[0, 1], [1, 2], [2, 3], [3, 4]] },
    { id: "styleeasy", cat: "style", icon: "🎨", label: "Copy a style: Easy (start here)", tip: "The simplest way: put your picture in the first box and the picture whose style you like in the second, then ▶ Run. Your picture is redrawn in that style, keeping what's in it (FLUX.2 Klein, fine on 8 GB Macs). Want to use your own SD 1.5 / SDXL model? Copy a style: Plus. Want extra detail and a bigger picture? Copy a style: Plus Plus",
      steps: [{ type: "pic", at: [0, 0], name: "your picture" }, { type: "pic", at: [0, 1], name: "the style you like" },
              { type: "style", styleAmount: "balanced", at: [1, 0], prefer: ["flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "flux2_klein9b_mlx_q4", "h3_image"] }],
      links: [[0, 2], [1, 2, "style"]] },
    { id: "style", cat: "style", icon: "🎨", label: "Copy a style: Plus (IP-Adapter, pick your own SD 1.5 / SDXL model)", tip: "Like Copy a style: Easy, but on 🔄 Redraw you choose the model: any SD 1.5 or SDXL model, your own checkpoints and LoRAs too (IP-Adapter carries the style). Your picture (the base) is redrawn in the style of the second picture. on 🔄 Redraw, Strength is how far it may move from your picture (0.5 keeps the shapes, 0.75 lets the style take over) and the 🖼 reference's strength how strongly it follows the style.",
      steps: [{ type: "pic", at: [0, 0], name: "your picture (the base)" }, { type: "pic", at: [0, 1], name: "the style to copy" },
              { type: "redraw", at: [1, 0], strength: 0.62, refOn: true, refScale: 0.8, prefer: ["sdxl", "sd15"],
                prompt: "the same picture redrawn in the art style, colours, brushwork and texture of the reference picture" }],
      links: [[0, 2], [1, 2, "ref"]] },
    { id: "styletransfer", cat: "style", icon: "🎨", label: "Copy a style: Plus Plus (with extra detail and a bigger picture)", tip: "Copy a style: Easy, then more: Picture 1 is what's in it, Picture 2 is the style: an edit model redraws Picture 1 in that style, a Hi-res fix adds detail at 1.5× the size, then it's sharpened and enlarged. On 8 GB Macs too (FLUX.2 Klein)",
      steps: [{ type: "pic", at: [0, 0], name: "the content" }, { type: "pic", at: [0, 1], name: "the style" },
              { type: "style", styleAmount: "balanced", at: [1, 0], prefer: ["flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "flux2_klein9b_mlx_q4", "h3_image"] },
              { type: "hires", strength: 0.3, scale: 1.5, at: [2, 0], prefer: ["zimage", "sdxl", "flux", "sd15"] },
              { type: "tool", tool: "enhance", at: [3, 0] }], links: [[0, 2], [1, 2, "style"], [2, 3], [3, 4]] },
    { id: "fixhandsfaces", cat: "fix", icon: "🖐", label: "Fix hands and faces + upscale", tip: "The way ComfyUI users fix a picture: each hand is drawn again (FLUX.2 Klein is told to fix it), each face is redrawn lightly for detail (Z-Image), then it's enlarged. Fix hands and faces before enlarging: it's much quicker at the small size. Hands that are badly wrong may need a few tries",
      steps: [{ type: "pic" }, { type: "handfix", strength: 0.5, prefer: ["flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "zimage", "ernie", "flux"] },
              { type: "facedetail", strength: 0.3, prefer: ["zimage", "ernie", "flux", "sdxl", "sd15"] }, { type: "tool", tool: "enhance" }], links: [[0, 1], [1, 2], [2, 3]] },
    { id: "fixfeet", cat: "fix", icon: "🦶", label: "Fix feet (and hands)", tip: "Each foot is found and drawn again with correct anatomy (fused or extra toes, twisted or melted feet), then each hand: FLUX.2 Klein (9B first) is told what to fix. On an 8 GB Mac each foot or hand takes a few minutes",
      steps: [{ type: "pic" }, { type: "handfix", part: "feet", strength: 0.5, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "qwen21", "zimage", "ernie", "flux"] },
              { type: "handfix", part: "hands", strength: 0.5, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "qwen21", "zimage", "ernie", "flux"] }], links: [[0, 1], [1, 2]] },
    { id: "fixlimbs", cat: "fix", icon: "🦵", label: "Fix fused arms or legs", tip: "Arms or legs fused together, an extra leg, a missing arm: press ▭ Mark a face or area… on the 🖼 step and box them with a little room. Only that area is drawn again, with correct anatomy, by FLUX.2 Klein (9B first) or Qwen-Image 2.1, and put back",
      steps: [{ type: "pic", name: "the picture (▭ box the fused arms or legs)" }, { type: "handfix", part: "limbs", strength: 0.6, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "qwen21"] }], links: [[0, 1]] },
    // ✏️ → 💎 a pencil sketch (a letter, a logo, a product idea) made into a finished picture: the shapes of the drawing kept
    { id: "sketchrender", cat: "style", icon: "💎", label: "Pencil sketch → finished 3D render", tip: "Picture 1 is your sketch (a letter, a logo, a character, a product idea: a phone photo of the paper is fine). FLUX.2 Klein makes it a finished 3D render with the exact shapes of your drawing: change the material in brackets (brushed copper, glossy plastic, marble, wood, gold, glass, clay…), then it's enlarged",
      steps: [{ type: "pic", at: [0, 0], name: "your sketch" },
              { type: "edit", at: [1, 0], faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Turn picture 1, a pencil sketch, into a finished, polished 3D render of the same object made of (smooth brushed copper with soft gradients). Keep exactly the shapes, outlines, proportions, folds and overlaps of the drawing and the same view. Remove the pencil lines, hatching and paper: smooth surfaces, soft studio lighting with gentle reflections and a soft shadow, on a plain light background. A clean product render." },
              { type: "tool", tool: "enhance", at: [2, 0] }],
      links: [[0, 1], [1, 2]] },
    { id: "sketchflat", cat: "style", icon: "🎨", label: "Pencil sketch → clean colour artwork (logo, icon)", tip: "Picture 1 is your sketch. It becomes clean flat artwork with smooth colour gradients, like a logo or icon drawn in a vector app: the exact shapes kept, the pencil gone. Change the colours in brackets",
      steps: [{ type: "pic", at: [0, 0], name: "your sketch" },
              { type: "edit", at: [1, 0], faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Turn picture 1, a pencil sketch, into clean finished vector artwork: the same shapes, outlines, proportions and overlaps exactly as drawn, filled with smooth linear colour gradients (in warm tan and caramel brown, lighter on the front faces, darker where shapes fold behind), crisp clean edges, no outlines, no pencil lines, hatching or paper texture, on a plain white background. A flat logo design." },
              { type: "tool", tool: "vectorize", at: [2, 0] }],
      links: [[0, 1], [1, 2]] },
    { id: "photopencil", cat: "style", icon: "✎", label: "Photo → pencil outline (no AI)", tip: "The classic photo-to-pencil trick (desaturate, invert, colour dodge, find edges, levels) in a second: clean grey pencil outlines on white. Pick ◩ the half-and-half version for a thumbnail (the photo on one side of a slanted line, the drawing on the other)",
      steps: [{ type: "pic" }, { type: "paint", look: "outline" }], links: [[0, 1]] },
    { id: "photopencilsplit", cat: "style", icon: "◩", label: "Photo → half photo, half pencil drawing (thumbnail)", tip: "Your photo across one side of a slanted line and its pencil outline across the other, like a before / after thumbnail. No AI, a second. Pick another look (✏️ Graphite portrait, Comic…) in the 🖌 step",
      steps: [{ type: "pic" }, { type: "paint", look: "outline", paintOpts: { split: true } }], links: [[0, 1]] },
    // ✒️ line art: lift a drawing's own lines off (no AI), make a colouring page, ink a rough sketch, colour line art in
    { id: "lineartsep", cat: "lines", icon: "✒️", label: "Separate line art (no AI, see-through PNG)", tip: "Your drawing's lines on their own, on a see-through background, in a second: each pixel keeps as much ink as it is dark (◑, the Procreate way: soft edges and greys stay; colours become grey), or pick 🔍 Find the lines on the 🖌 step to drop flat colours and shading. Ready to colour underneath in another app. Change Lines (fewer ↔ more) and ⬛ Solid blacks in the 🖌 step. For drawings, comics and sketches; a photo has no lines to keep: use 📒 Photo → colouring page",
      steps: [{ type: "pic", name: "your drawing" }, { type: "paint", look: "lineart" }], links: [[0, 1]] },
    { id: "coloringpage", cat: "lines", icon: "📒", label: "Photo or illustration → colouring page", tip: "Any photo or coloured illustration becomes a colouring page: FLUX.2 Klein redraws it as clean black outlines on white (no colour, no shading, closed shapes), then the 🖌 step cleans it to pure black lines on white (no AI). Say “simple, for young children” or “detailed, for adults” in the words",
      steps: [{ type: "pic", at: [0, 0], name: "the photo or illustration" },
              { type: "edit", at: [1, 0], faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Redraw picture 1 as clean black line art on a plain white background, like a page from a colouring book. Keep the subject exactly recognizable: the same shapes, proportions, features, pose and composition. Crisp, smooth, even black outlines; every shape outlined and closed so it can be coloured in. No colour, no grey, no shading, no hatching and no filled black areas: only black lines on pure white." },
              { type: "paint", at: [2, 0], look: "lineart", paintOpts: { method: "find", clear: false, sheet: "#ffffff", solid: false } }],  // (🔍: pure black lines, no greys)
      links: [[0, 1], [1, 2]] },
    { id: "sketchink", cat: "lines", icon: "🧹", label: "Rough sketch → clean line art", tip: "Your rough sketch (a phone photo of the paper is fine) inked by FLUX.2 Klein: one clean line where there were many loose ones, the drawing itself kept, the paper and smudges gone. Then its lines are lifted onto a see-through background (no AI): turn ◻ See-through background off in the 🖌 step for black on white",
      steps: [{ type: "pic", at: [0, 0], name: "your rough sketch" },
              { type: "edit", at: [1, 0], faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Picture 1 is a rough pencil sketch. Ink it as clean finished line art: keep the drawing exactly as drawn (the same shapes, proportions, poses, faces, overlaps and composition, nothing added or redesigned), replacing the loose, repeated pencil strokes with one smooth, confident black line each, of an even weight. Remove the construction lines, smudges, erased marks, paper texture and shadows. Pure black lines on a plain white background, no colour, no grey and no shading." },
              { type: "paint", at: [2, 0], look: "lineart" }],
      links: [[0, 1], [1, 2]] },
    { id: "lineartcolour", cat: "lines", icon: "🖍", label: "Line art → coloured in (your lines kept)", tip: "Your line art or colouring page coloured in by FLUX.2 Klein: every line stays where it is, flat colours with soft shading inside. Say the colours you want in the words (e.g. add “in pastel pink, mint and lilac”)",
      steps: [{ type: "pic", at: [0, 0], name: "your line art" },
              { type: "edit", at: [1, 0], faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Picture 1 is black line art. Colour it in as a finished illustration: keep every line exactly where it is (the same outlines, shapes, faces and composition, nothing redrawn, moved or added), clean flat colours filling each shape right up to its lines, with soft cel shading and gentle highlights. The black outlines stay crisp and visible on top of the colour. A simple background colour that suits the picture." }],
      links: [[0, 1]] },
    { id: "sketchcolour", cat: "lines", icon: "🎨", label: "Rough sketch → clean lines → coloured in", tip: "Two steps: your rough sketch is inked into clean line art, then coloured in with your lines kept (FLUX.2 Klein both times). The clean line art lands in your Library too, so you also have the colouring page",
      steps: [{ type: "pic", at: [0, 0], name: "your rough sketch" },
              { type: "edit", at: [1, 0], faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Picture 1 is a rough pencil sketch. Ink it as clean finished line art: keep the drawing exactly as drawn (the same shapes, proportions, poses, faces, overlaps and composition, nothing added or redesigned), replacing the loose, repeated pencil strokes with one smooth, confident black line each, of an even weight. Remove the construction lines, smudges, erased marks, paper texture and shadows. Pure black lines on a plain white background, no colour, no grey and no shading." },
              { type: "edit", at: [2, 0], faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Picture 1 is black line art. Colour it in as a finished illustration: keep every line exactly where it is (the same outlines, shapes, faces and composition, nothing redrawn, moved or added), clean flat colours filling each shape right up to its lines, with soft cel shading and gentle highlights. The black outlines stay crisp and visible on top of the colour. A simple background colour that suits the picture." }],
      links: [[0, 1], [1, 2]] },
    { id: "removebg", cat: "fix", icon: "✂", label: "Remove the background (see-through PNG)", tip: "The background taken away, the subject kept on a see-through background (no AI drawing: ✂ Cut out finds the subject). For drawings and anime pick the Anime & drawings finder in Tools → ✂ Cut out",
      steps: [{ type: "pic" }, { type: "tool", tool: "cutout" }], links: [[0, 1]] },
    { id: "paintrefine", cat: "fix", icon: "🖌", label: "Paint it, then let AI refine it", tip: "Your photo painted in a second (no AI: oil by default, pick another look in the 🖌 step), then redrawn lightly (30%) by an AI model with the words for that look: real brush strokes, the photo's faces and layout kept, AI detail on top",
      steps: [{ type: "pic" }, { type: "paint", look: "oil" }, { type: "redraw", strength: 0.3, prompt: "an oil painting with visible, blended brushstrokes on canvas", prefer: ["zimage", "flux2_klein_mlx_q4", "sdxl", "sd15"] }],
      links: [[0, 1], [1, 2]] },
    { id: "makefix", cat: "make", icon: "🧑‍🎨", label: "Make it, fix hands and faces, upscale", tip: "A new picture from your words, then its hands are drawn again and its faces get detail before it's enlarged: the usual fix for hands and faces that come out wrong",
      steps: [{ type: "make", prefer: ["zimage", "sdxl", "ernie", "sd15"] }, { type: "handfix", strength: 0.5, prefer: ["flux2_klein_mlx_q4", "flux3_klein_mlx_q4", "zimage", "ernie", "flux"] },
              { type: "facedetail", strength: 0.3, prefer: ["zimage", "ernie", "flux", "sdxl", "sd15"] }, { type: "tool", tool: "enhance" }], links: [[0, 1], [1, 2], [2, 3]] },
    { id: "pose", cat: "make", icon: "🦴", label: "Follow a pose (ControlNet)", tip: "A photo of a pose guides a new picture: same pose, your words",
      steps: [{ type: "pic" }, { type: "make", guideOn: true, guideType: "openpose", prefer: ["sdxl", "sd15"], at: [1, 0] }], links: [[0, 1, "guide"]] },
    // ▦ QR code art: make a QR code here (or bring your own: ▦ step → 🖼 Use my own QR picture), then the newer models
    // hide it in a scene with the Optical Illusion ("QR Code Monster") LoRA: FLUX.2 Klein 9B, or Qwen-Image 2.1 Edit
    { id: "qrklein", cat: "style", icon: "▦", label: "QR code hidden in a scene (FLUX.2 Klein 9B / Qwen-Image 2.1)", tip: "Write the web address in ▦ QR code (or press 🖼 Use my own QR picture there), and the scene in Edit with words: FLUX.2 Klein 9B (or Qwen-Image 2.1 Edit, picked in the step) with the Optical Illusion LoRA, the same as Image to image → 🌀 Hidden picture. Make a few and scan them: raise the LoRA strength if it doesn't scan, lower it if the code shows too much",
      steps: [{ type: "qr", prompt: "", qrLevel: "H", qrGray: false },
              { type: "edit", at: [1, 0], recipe: "tf_illusion", faceRefs: false, scene: "a beautiful Italian village", recipeWeight: 1.25, prefer: ["flux2_klein9b_mlx_q4", "qwen21"], prompt: "turn the image into a beautiful Italian village while preserving the outlines and shapes of the original image" }],
      links: [[0, 1]] },
    { id: "qrart", cat: "make", icon: "▦", label: "QR code art (SD 1.5 + QR Code Monster ControlNet)", tip: "The original QR Code Monster: an SD 1.5 Make step guided by the code (v2, grey background). Write the web address in ▦ QR code and what to draw in Make, then scan the results with your phone",
      steps: [{ type: "qr", prompt: "", qrLevel: "H" }, { type: "make", guideOn: true, guideType: "qrcode", guideScale: 1.3, guideStart: 0.1, guideEnd: 0.9, prefer: ["sd15"], at: [1, 0] }], links: [[0, 1, "guide"]] },
    { id: "threestyles", cat: "style", icon: "🎭", label: "One picture → 3 illustration styles", tip: "Put in one picture and ▶ Run: you get three versions side by side, each redrawn by Edit with words in a different style (clean anime cel art, a realistic 3D figure, a hand-painted illustration), with the subject, pose and outfit kept. Change the words in any 🪄 step to get a style you like better (FLUX.2 Klein, fine on 8 GB Macs)",
      steps: [{ type: "pic", at: [0, 1], name: "your picture" },
              { type: "edit", at: [1, 0], name: "anime cel style", faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Redraw picture 1 as a clean 2D anime illustration: crisp, confident black outlines of an even weight, flat bright colours, hard-edged cel shading with one shadow tone and sharp highlights, smooth and simple shapes like a cel from an animated series. Keep the same character or subject, face, expression, hairstyle, outfit, pose, proportions, framing, background and colours exactly as they are; only the way it is drawn changes." },
              { type: "edit", at: [1, 1], name: "realistic 3D figure", faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Redraw picture 1 as a realistic, high-detail 3D render, like a premium collectible figure or a modern game character: real materials with fine surface texture (worn metal and painted armour, stitched fabric, individual strands of hair), soft studio lighting, subtle reflections and ambient occlusion, no outlines. Keep the same character or subject, face, expression, hairstyle, outfit, pose, proportions, framing, background and colours exactly as they are; only the way it is drawn changes." },
              { type: "edit", at: [1, 2], name: "hand-painted illustration", faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"], prompt: "Redraw picture 1 as a hand-painted illustration: thin, loose ink lines under rich painted colour, soft gradients and visible brush and watercolour texture, gentle highlights, a slightly textured paper feel, like an artbook painting. Keep the same character or subject, face, expression, hairstyle, outfit, pose, proportions, framing, background and colours exactly as they are; only the way it is drawn changes." }],
      links: [[0, 1], [0, 2], [0, 3]] },
    { id: "retrotv", cat: "style", icon: "📺", label: "Retro TV-movie still (late 1970s)", tip: "Put in one picture and ▶ Run: it comes back as a still from a late-1970s TV movie (warm golden light, grain, glow, faded colours, 1970s clothes, a cluttered 1970s room), with the same face, skin colour, hair, glasses and pose (FLUX.2 Klein 9B; 🙂 Keep faces redoes each face close up). The words are Image to image's 📺 Retro TV-movie still: add to them in the 🪄 step (for glamour: big curls, bold makeup, a satin dress)",
      steps: [{ type: "pic", at: [0, 0], name: "the person or character" },
              { type: "edit", at: [1, 0], recipe: "tf_retro_tv", faceRefs: false, prefer: ["flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4", "qwen21_mlx_q4", "flux3_klein_mlx_q4"] }],
      links: [[0, 1]] },
    { id: "stylewords", cat: "style", icon: "🖌", label: "A new picture from words in a picture's style (IP-Adapter)", tip: "One picture gives the style; your words in the Make step say what to draw (SD 1.5 / SDXL with IP-Adapter). To restyle a picture you already have, use 🎨 Copy a style: Easy",
      steps: [{ type: "pic", name: "the style to copy" }, { type: "make", refOn: true, prefer: ["sdxl", "sd15"], at: [1, 0] }], links: [[0, 1, "ref"]] },
    { id: "reimagine", cat: "style", icon: "📝", label: "Re-imagine (image → prompt → image)", tip: "The picture is described in words, and another model makes a new picture from them",
      steps: [{ type: "pic" }, { type: "describe" }, { type: "make", prefer: ["zimage", "ernie", "flux2", "sdxl"] }], links: [[0, 1], [1, 2]] },
    { id: "product", cat: "fix", icon: "💡", label: "Product shot: cut out + relight", tip: "The subject cut out of its background, then lit like a studio photo",
      steps: [{ type: "pic" }, { type: "tool", tool: "cutout" }, { type: "relight", prompt: "soft studio light from the left, clean background" }], links: [[0, 1], [1, 2]] },
    // ↔ Expand canvas: more picture around it, the new part filled in to match (FLUX.2 Klein's outpaint LoRA)
    { id: "expand", cat: "bigger", icon: "↔", label: "Make it wider (outpaint)", tip: "More picture on the left and right, filled in to match: a portrait becomes a wider scene",
      steps: [{ type: "pic" }, { type: "expand", sides: "wide", amount: 256 }], links: [[0, 1]] },
    { id: "expandtall", cat: "bigger", icon: "↕", label: "Make it taller", tip: "More picture above and below, filled in to match: room for the sky, the feet, or a phone-shaped picture",
      steps: [{ type: "pic" }, { type: "expand", sides: "tall", amount: 256 }], links: [[0, 1]] },
    { id: "expandall", cat: "bigger", icon: "⛶", label: "Zoom out (all sides)", tip: "More picture on every side, as if the camera stepped back. Say what's around it in the step's words for a better fill",
      steps: [{ type: "pic" }, { type: "expand", sides: "all", amount: 256 }], links: [[0, 1]] },
    { id: "expandtwice", cat: "bigger", icon: "🔭", label: "Zoom out twice", tip: "Two zoom-outs one after the other (256 px on each side, twice): a much wider view than one big step gives, with less smearing at the edges",
      steps: [{ type: "pic" }, { type: "expand", sides: "all", amount: 256 }, { type: "expand", sides: "all", amount: 256 }], links: [[0, 1], [1, 2]] },
    { id: "expandup", cat: "bigger", icon: "⬆", label: "Expand, then upscale", tip: "Wider first, then ⬆ Upscale makes the whole picture sharper and bigger, so the new part and the old match in detail",
      steps: [{ type: "pic" }, { type: "expand", sides: "wide", amount: 256 }, { type: "tool", tool: "enhance" }], links: [[0, 1], [1, 2]] },
    { id: "zdetail", cat: "bigger", icon: "🔍", label: "Add detail with Z-Image Tile", tip: "More detail and sharper edges with the newest model, the picture kept (as Image to image → Add detail): the same size, or ⚙ settings → 2× bigger",
      steps: [{ type: "pic" }, { type: "tool", tool: "detail" }], links: [[0, 1]] },
    { id: "ultimate", cat: "bigger", icon: "🧩", label: "Ultimate upscale", tip: "Bigger with new detail, tile by tile (like ComfyUI's Ultimate SD Upscale)",
      steps: [{ type: "pic" }, { type: "tool", tool: "tiled" }], links: [[0, 1]] },
    { id: "batch", cat: "make", icon: "📋", label: "Batch from a prompt list", tip: "One picture for each line of the list, each with a Hi-res fix",
      steps: [{ type: "prompts", prompt: "a lighthouse on a cliff at dawn\na fox in a snowy forest\na neon-lit street in the rain" },
              { type: "make", prefer: ["zimage", "sdxl", "ernie", "sd15"] }, { type: "hires", strength: 0.35, scale: 1.5, prefer: ["zimage", "sdxl", "sd15"] }], links: [[0, 1], [1, 2]] },
    { id: "example", cat: "make", icon: "✨", label: "Make, add detail, finish", tip: "ERNIE makes it → Z-Image adds detail → an edit model finishes it → faces cleaned up",
      steps: [{ type: "make", prefer: ["ernie", "zimage", "sdxl", "sd15"] }, { type: "redraw", strength: 0.3, prefer: ["zimage", "sdxl", "flux", "sd15"] },
              { type: "edit", prompt: "Keep everything as it is; make the lighting cinematic and the textures crisp.", prefer: ["h3_image", "flux3_klein_mlx_q4", "flux2_klein_mlx_q4"] },
              { type: "tool", tool: "faces" }], links: [[0, 1], [1, 2], [2, 3]] },
  ];
  // 🎨 Style transfer: how much of the style (the words the edit model is given; Image to image's Style transfer recipe)
  const STYLE_AMOUNTS = {
    subtle: "Keep the photo's realism and detail; take on mostly the colour palette, the light and the surface texture of the style.",
    balanced: "Redraw it fully in the style: its medium, brushwork or line, shapes, colour palette, light and finish, while the content stays exactly the same.",
    strong: "Transform it completely into the style, as if the style's artist had made this picture from scratch: their medium, exaggeration, simplification, palette and finish everywhere, while the subject, the pose and the layout stay recognizable.",
  };
  // ✏️ Krea 2 edits with conradlocke's edit LoRAs (V2: personal / non-commercial use, and the Krea 2 Community License)
  const KREA2 = { ids: ["krea2_turbo_mlx_mixed", "krea2_turbo_mlx_q4"], repo: "conradlocke/krea2-identity-edit",
                  files: { identity: "krea2_identity_edit_v2_r64.safetensors", general: "krea2_general_edit_v2_r64.safetensors" } };
  const EDIT_IDS = ["flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4", "flux3_klein_mlx_q4", "h3_image", "moss_mlx", "qwen21_turbo_mlx_q4", ...KREA2.ids];  // (✏️ MOSS-Image with its edit LoRA)
  const REDRAW_FAST = ["zimage", "ernie", "flux", "qwen21", "krea2", "flux2", "moss"];  // fast-engine kinds that start from a picture

  const Logic = {
    TYPES, TOOLS, QUICK, GROUPS, TEMPLATES, TPL_CATS, TPL_MODELS, EDIT_IDS, PORT_GAP, STYLE_AMOUNTS, KREA2,
    stylePrompt(amount, extra) {  // 🎨 what a Style transfer step asks the edit model
      return "Picture 1 is the content, Picture 2 is the style: redraw Picture 1 in the style of Picture 2. " +
        (STYLE_AMOUNTS[amount] || STYLE_AMOUNTS.balanced) +
        " Keep everything that is in Picture 1: the same subject, faces, pose, layout and framing; take nothing that is in Picture 2 except its style." +
        (String(extra || "").trim() ? " " + String(extra).trim() : "");
    },
    // 🌀 Wrap onto shape: how it bends (flat, by light and shade, by depth) and Mockup's placement for it
    wrapMap(n) { return ["off", "light", "depth"].includes(n.wrapMap) ? n.wrapMap : "light"; },
    wrapPlace(n) {
      const how = Logic.wrapMap(n), num = (v, d, lo, hi) => Math.max(lo, Math.min(hi, Number.isFinite(+v) && v !== "" && v != null ? +v : d));
      return { fit: ["fill", "fit", "stretch"].includes(n.wrapFit) ? n.wrapFit : "fit", scale: num(n.wrapScale, 0.8, 0.1, 3), dx: 0, dy: 0, angle: 0, turn: 0,
               blend: ["multiply", "softlight", "overlay", "normal"].includes(n.wrapBlend) ? n.wrapBlend : "multiply",
               print: num(n.wrapTexture, 0.85, 0, 1), opacity: num(n.wrapOpacity, 1, 0, 1),
               ...(how !== "off" && !n.wrapColourOn ? { wrap_x: num(n.wrapX, 0.6, 0, 2), wrap_y: num(n.wrapY, 0.6, 0, 2), wrap_map: how } : {}),
               ...(n.wrapColourOn && /^#[0-9a-f]{6}$/i.test(n.wrapColour || "") ? { color: n.wrapColour } : {}),  // 🎨 a colour layer, clipped
               ...(num(n.wrapShadows, 0, 0, 255) > 0 ? { under: [num(n.wrapShadows, 0, 0, 255) * 0.6, num(n.wrapShadows, 0, 0, 255), 255, 255] } : {}) };  // 🎚 Blend If
    },
    isSD(m) { return !!m && ["sd15", "sdxl", "anima"].includes(m.family) && m.engine !== "mlx" && !m.inpaint; },
    // 🎭 Face detail on a newer model: the fast-engine kinds that start from a picture (each face cut out, redrawn, put back)
    faceFast(m) { return !!m && m.engine === "mlx" && REDRAW_FAST.includes(m.family) && !["flux2", "moss"].includes(m.family); },  // (Face detail's fast kinds: not Klein)
    canFaces(m) { return Logic.isSD(m) || Logic.faceFast(m); },
    // a step's inputs, top to bottom: its main In, then a 🦴 guide (ControlNet) and a 🖼 reference (IP-Adapter) when on
    ports(n) {
      const t = Logic.type(n.type);
      const out = [];
      if (t.in) out.push({ key: "in", kind: t.in === "text" ? "text" : "picture", optional: t.in === "text" || (n.type === "edit" && n.recipe === "tf_illusion" && !!n.ill && ["word", "ready"].includes(n.ill.how)),
                           // (✏️ with more pictures: the one coming into In is Picture 1, named as clearly as 2, 3, 4)
                           label: t.in === "text" ? "words" : n.type === "edit" && Number(n.pics) > 0 ? "picture 1" : "picture" });
      if (n.type === "snapback")  // 🧲 the picture to put back from (optional: else the one that went into the step before it)
        out.push({ key: "original", kind: "picture", label: "original", optional: true });
      if (n.type === "hand")  // ✋ the picture to open beside it (optional: else the photo the chain started from)
        out.push({ key: "original", kind: "picture", label: "original", optional: true });
      if (["make", "redraw", "hires"].includes(n.type)) {
        if (n.guideOn) out.push({ key: "guide", kind: "picture", label: "guide" });
        if (n.refOn) out.push({ key: "ref", kind: "picture", label: "reference" });
      }
      // ✏️ Edit with words reads more pictures: the one coming into In is <Picture 1>, these are Picture 2, 3, 4
      // (a character to put in, an outfit, a style), as in Image to image's extra pictures
      if (n.type === "faceswap" && n.which === "each") {  // 👥 a face for each person: A1, A2… go on face A (1st from the left)
        Logic.persons(n).forEach((cnt, pi) => {
          for (let j = 0; j < cnt; j++) out.push({ key: `p${pi}_${j}`, kind: "picture", label: Logic.LETTERS[pi] + (j + 1) });
        });
      } else if (n.type === "faceswap" && n.faceback) {  // 🙂 Original face back: the chain's starting picture, by itself (a cable only to pick another)
        out.push({ key: "face", kind: "picture", label: "original", optional: true });
      } else if (n.type === "faceswap") {  // 🔁 whose face goes in, and more photos of the same person (a closer likeness)
        out.push({ key: "face", kind: "picture", label: "face" });
        for (let i = 2; i < 2 + Math.min(4, Number(n.facePics) || 0); i++) out.push({ key: "f" + i, kind: "picture", label: "same face " + i });
      }
      if (n.type === "style") out.push({ key: "style", kind: "picture", label: "style" });  // 🎨 the look to take
      if (n.type === "wrap" && !n.wrapColourOn) out.push({ key: "design", kind: "picture", label: "design" });
      if (n.type === "tool" && n.tool === "surface") out.push({ key: "design", kind: "picture", label: "design" });  // 🧷 what goes on the billboard  // 🌀 what's printed on it (none with 🎨 Colour)
      if (n.type === "moodboard")  // 🧩 the board's other pictures (In is the first)
        for (let i = 2; i <= Logic.moodCount(n); i++) out.push({ key: "m" + i, kind: "picture", label: "picture " + i, optional: i > 2 });
      if (n.type === "stack")  // 🧩 the layers, bottom to top (the picture into In is under them all)
        for (let i = 1; i <= Logic.layerCount(n); i++) out.push({ key: "l" + i, kind: "picture", label: "layer " + i, optional: i > 1 });
      if (n.type === "edit")
        for (let i = 2; i < 2 + Math.min(3, Number(n.pics) || 0); i++) out.push({ key: "p" + i, kind: "picture", label: "picture " + i });
      return out;
    },
    // ↔ an Expand step's exact padding from a ComfyUI workflow ({left, top, right, bottom} px), or null
    exactPads(n) {
      const p = n && n.pads;
      if (!p || typeof p !== "object") return null;
      const out = {};
      for (const k of ["left", "top", "right", "bottom"]) out[k] = Math.max(0, Math.min(2048, Math.round(Number(p[k]) || 0)));
      return Object.values(out).some((v) => v > 0) ? out : null;
    },
    moodCount(n) { return Math.max(2, Math.min(6, Number(n.moodCount) || 3)); },  // 🧩 Moodboard's picture inputs (In + these)
    layerCount(n) { return Math.max(1, Math.min(6, Number(n.layerCount) || 2)); },  // 🧩 Stack layers' layer inputs
    // 🧩 the outline a layer cabled into Stack keeps: the 🧅 Peel layer (Out: the layer) it came from, through any steps
    peelOf(nodes, links, id) {
      const seen = new Set();
      let cur = nodes.find((x) => x.id === id);
      while (cur && !seen.has(cur.id)) {
        seen.add(cur.id);
        if (cur.type === "peel") return cur.peelOut === "rest" || cur.peelOut === "all" ? null : cur;
        const l = links.find((x) => x.to === cur.id && (x.port || "in") === "in");
        cur = l ? nodes.find((x) => x.id === l.from) : null;
      }
      return null;
    },
    portIndex(n, key) { return Math.max(0, Logic.ports(n).findIndex((p) => p.key === (key || "in"))); },
    // a Hi-res fix's size: the picture's, times the scale, in steps of 64, the long side at most `max` (2048; SD 1.5:
    // 1536, past that it repeats things)
    hiresSize(w, h, scale, max = 2048) {
      let k = Number(scale) || 1.5;
      k = Math.min(k, max / Math.max(w, h));
      const r = (v) => Math.max(64, Math.round((v * k) / 64) * 64);
      return { w: r(w), h: r(h) };
    },
    type(id) { return TYPES.find((t) => t.id === id) || TYPES[0]; },
    tplModels(t) {  // 🧠 the model kinds a template is made for (no model step: "tools")
      const prefs = (t.steps || []).flatMap((s) => s.prefer || []);
      const got = TPL_MODELS.filter((m) => m.test && prefs.some((p) => m.test.test(p))).map((m) => m.id);
      return got.length ? got : (t.steps || []).some((s) => ["make", "redraw", "edit", "hires", "style"].includes(s.type)) ? [] : ["tools"];
    },
    // ▭ an area marked on a picture {x0, y0, x1, y1} (0–1): a mask picture (white = change it, a soft edge), and the
    // Face swap's which ("box:…": the face in that area)
    boxMask(b, size = 512) {
      if (!b || typeof document === "undefined") return null;
      const c = document.createElement("canvas");
      c.width = c.height = size;
      const g = c.getContext("2d");
      if (!g) return null;
      // (see-through around the box, not black: the engine reads a mask's opaque part as "change it", so an opaque
      // black background made the whole picture change)
      g.clearRect(0, 0, size, size);
      g.filter = "blur(" + Math.round(size / 100) + "px)";
      g.fillStyle = "#fff";
      const x0 = Math.min(b.x0, b.x1), y0 = Math.min(b.y0, b.y1);
      g.fillRect(x0 * size, y0 * size, Math.abs(b.x1 - b.x0) * size, Math.abs(b.y1 - b.y0) * size);
      return c.toDataURL("image/png");
    },
    boxWhich(b) {
      const r = (v) => Math.round(Math.max(0, Math.min(1, v)) * 1000) / 1000;
      return `box:${r(Math.min(b.x0, b.x1))},${r(Math.min(b.y0, b.y1))},${r(Math.max(b.x0, b.x1))},${r(Math.max(b.y0, b.y1))}`;
    },
    // the kind of model a file name suggests (for a ComfyUI model that isn't on this Mac)
    // 📥 a ComfyUI workflow's file name -> the closest of yours by its words (folders, separators and case left out;
    // words every Klein / FLUX file has don't count). -> the item, or null when too few words are shared.
    closest(want, items, textOf) {
      const GENERIC = new Set(["flux", "flux2", "klein", "9b", "4b", "lora", "loras", "model", "safetensors", "v1", "v2", "v3", "fp8",
                               "bf16", "fp16", "the", "and", "for", "your", "file", "base", "dev", "fast", "engine", "bit", "mlx"]);
      const words = (x) => String(x || "").toLowerCase().replace(/\.(safetensors|ckpt|gguf|sft)$/, "").split(/[\\/]/).pop()
        .split(/[^a-z0-9]+/).filter((w) => w && !GENERIC.has(w) && !/^\d+$/.test(w)
          && !/^(r|rank|dim|e|ep|epoch|step|steps)\d+$/.test(w) && !/^\d+(img|iter|steps?|k)$/.test(w));  // (rank / training numbers say nothing about what it is)
      const w = words(want);
      if (!w.length) return null;
      let best = null, bestScore = 0;
      for (const it of items) {
        const have = words(textOf(it)).join(" ");
        const shared = w.filter((x) => have.split(" ").includes(x) || (x.length >= 4 && have.includes(x))).length;
        const score = shared / w.length;
        if (shared && (score >= 0.5 || shared >= 2) && score > bestScore) { best = it; bestScore = score; }
      }
      return best;
    },
    familyOf(name) {
      const n = String(name || "").toLowerCase();
      const hints = [["zimage", /z[-_ ]?image|zit\b/], ["flux2", /flux[-_.]?2|klein/], ["ernie", /ernie/], ["qwen21", /qwen/],
                     ["sdxl", /sdxl|xl[-_ ]|pony|illustrious|noob|juggernautxl/], ["flux", /flux/], ["sd15", /sd[-_]?1\.?5|v1-5|realistic|dreamshaper/]];
      const hit = hints.find(([, rx]) => rx.test(n));
      return hit ? hit[0] : null;
    },
    // what a model can do in a chain
    caps(m) {
      if (!m) return { make: false, redraw: false, edit: false };
      const sd = ["sd15", "sdxl", "anima"].includes(m.family) && m.engine !== "mlx";
      return {
        make: !m.inpaint,
        redraw: !m.inpaint && (sd || (m.engine === "mlx" && REDRAW_FAST.includes(m.family))),
        edit: EDIT_IDS.includes(m.id) || (m.engine === "mlx" && m.family === "flux2" && !!m.klein)  // (your own Klein files too)
          || (m.engine === "mlx" && m.family === "moss"),  // (✏️ MOSS-Image Base, Kromoss, your own MOSS files: its edit LoRA)
      };
    },
    // why a model can't do a step (null when it can)
    // a template's model: the first choice installed, or (when it isn't) downloadable, so the better model is offered;
    // then the next choices installed; then anything installed
    // 👥 Face swap, a face for each person: the faces in the picture are A, B, C… from the left; persons(n) is how
    // many photos each one has (A1 A2 = two photos of the person whose face is A)
    LETTERS: "ABCDEF",
    persons(n) {
      const p = Array.isArray(n.persons) && n.persons.length ? n.persons : [1, 1];
      return p.slice(0, 6).map((c) => Math.max(1, Math.min(5, Number(c) || 1)));
    },
    // the people list for the face swap job, from the pictures cabled in (a person with no photo cabled is left out)
    people(n, ins) {
      return Logic.persons(n).map((cnt, pi) => {
        const photos = Array.from({ length: cnt }, (_, j) => ins[`p${pi}_${j}`] && ins[`p${pi}_${j}`].path).filter(Boolean);
        return photos.length ? { which: `left:${pi}`, face: photos[0], more: photos.slice(1) } : null;
      }).filter(Boolean);
    },
    OFFER: { zimage: "zimage_turbo_mlx_q4" },  // the family's model a template offers to download
    pickModel(prefer, have, can) {
      const hit = (list, f) => list.find((x) => x.family === f || x.id === f);
      const first = (prefer || [])[0];
      if (first) {
        // (offered: a model by its id, or the family's recommended one; never a whole family's pick or a giant download)
        const want = Logic.OFFER[first] || first;
        const m = hit(have, first) || (can || []).find((x) => x.id === want && Number(x.download_gb) <= 12);
        if (m) return m;
      }
      return (prefer || []).map((f) => hit(have, f)).find(Boolean) || have[0] || null;
    },
    cantWhy(m, type) {
      if (!m) return "Pick a model";
      if (type === "handfix") return Logic.faceFast(m) || (m.engine === "mlx" && ["flux2", "flux3"].includes(m.family)) ? null : `${m.label} can't fix hands here: use FLUX.2 Klein, FLUX 3 Klein, Z-Image, ERNIE or FLUX.1.`;
      if (type === "facedetail") return Logic.canFaces(m) ? null : `${m.label} can't redraw faces here: Face detail uses Z-Image, ERNIE, FLUX.1 or an SD 1.5 / SDXL model.`;
      if (type === "hires") type = "redraw";  // a hires fix is a light redraw at a bigger size
      if (type === "style") type = "edit";  // 🎨 a style transfer is an edit with a second picture
      const c = Logic.caps(m);
      if (type === "make" && !c.make) return `${m.label} only fills in painted areas: use it in Image to image → Inpaint.`;
      if (type === "redraw" && !c.redraw) {
        if (c.edit) return `${m.label} changes pictures by being told what to change: use it in an Edit with words step.`;
        return `${m.label} only makes new pictures (it can't start from one): use it in a Make step.`;
      }
      if (type === "edit" && !c.edit) {
        if (c.redraw) return `${m.label} can't follow edit instructions: use it in a Redraw step.`;
        return `${m.label} only makes new pictures: use it in a Make step.`;
      }
      return null;
    },
    // can a cable go from node a's Out to node b's In?
    canLink(nodes, links, from, to, port = "in") {
      const a = nodes.find((n) => n.id === from), b = nodes.find((n) => n.id === to);
      if (!a || !b || from === to) return "A step can't feed itself.";
      const p = Logic.ports(b).find((x) => x.key === port);
      if (!p && port !== "in") return `${Logic.type(b.type).label}'s ${port === "guide" ? "🦴 guide" : "🖼 reference"} is off: switch it on in the step first.`;
      if (!p) return `${Logic.type(b.type).label} has no In: it ${b.type === "prompts" ? "is where words come from" : "is where pictures come from"}.`;
      const out = Logic.type(a.type).out;
      if (p.kind === "text" && out !== "text")
        return `${Logic.type(b.type).label}'s In takes words, not a picture: cable a 📋 Prompt list or 📝 Describe into it (to start from a picture, use 🔄 Redraw).`;
      if (p.kind === "picture" && a.type === "prompts") return "A Prompt list gives words, not a picture: cable it into a ✨ Make step.";
      if (links.some((l) => l.to === to && (l.port || "in") === port))
        return `That ${p.label === "picture" ? "step already has a picture" : p.label + " already has a cable"} coming in: take that cable out first (click it).`;
      // no loops: b mustn't already lead to a
      const seen = new Set([to]), stack = [to];
      while (stack.length) {
        const x = stack.pop();
        if (x === from) return "That would make a loop.";
        for (const l of links) if (l.from === x && !seen.has(l.to)) { seen.add(l.to); stack.push(l.to); }
      }
      return null;
    },
    // the steps in the order they can run (each after the one feeding it)
    order(nodes, links) {  // a step runs once every step feeding any of its inputs has
      const done = new Set(), out = [];
      let moved = true;
      while (moved) {
        moved = false;
        for (const n of nodes) {
          if (done.has(n.id)) continue;
          if (links.every((l) => l.to !== n.id || done.has(l.from))) { done.add(n.id); out.push(n); moved = true; }
        }
      }
      return out;
    },
    // what each step needs before ▶ Run (null when ready); models: what this Mac has, m: the step's model
    need(n, links, m, opts = {}) {
      // first: a guide / reference on a model that can't use one (else it would ask for a cable that can't help)
      if (n.guideOn && m && !Logic.isSD(m) && ["make", "redraw", "hires"].includes(n.type))
        return "A guide (ControlNet) works with SD 1.5 and SDXL models: pick one, or switch the guide off";
      if (n.refOn && m && !Logic.isSD(m) && ["make", "redraw", "hires"].includes(n.type) && !(m.family === "flux" && n.type === "make"))
        return "A reference picture works with SD 1.5 / SDXL (IP-Adapter) and with FLUX.1 in a Make step (🧲 FLUX Redux): pick one, or switch the reference off";
      for (const p of Logic.ports(n))
        if (!p.optional && !links.some((l) => l.to === n.id && (l.port || "in") === p.key))
          return p.key === "in" ? "Cable a picture into its In (drag from a step's Out)" : `Cable a picture into its ${p.label} (or ${/^(same face|picture) |^[A-F]\d$/.test(p.label) ? "take it off with －" : "switch the " + p.label + " off"})`;
      if (n.bypass) return null;
      if (n.type === "pic") return n.path ? null : "Choose a picture";
      if (n.type === "prompts") return (n.prompt || "").split("\n").some((x) => x.trim()) ? null : "Write one prompt per line";
      if (n.type === "qr") return (n.prompt || "").trim() ? (String(n.prompt).length > 1200 ? "Too long for one QR code: keep it under about 1200 letters (a short web address scans best)" : null) : "Write the web address or words the QR code opens";
      if (n.type === "select") return (n.words || "").trim() || (n.paint && n.paint.data) || n.facePart ? null : "Say what to select (e.g. the shirt), pick a 🙂 face part, or 🖌 paint it";
      if (n.type === "peel") {  // 🧅 what to lift: named here, or a 🎯 Select coming in
        if ((n.describe || "").trim()) return null;
        const l = links.find((x) => x.to === n.id && (x.port || "in") === "in");
        return l && (opts.nodes || []).some((x) => x.id === l.from && x.type === "select") ? null : "Say what to peel off (e.g. the person), or cable a 🎯 Select into it";
      }
      if (n.type === "relight") return (n.prompt || "").trim() || opts.relightPrompt ? null : "Describe the light (e.g. sunset from the left)";
      if (n.type === "expand") return null;
      if (n.type === "facedetail" && m && !Logic.canFaces(m)) return "Face detail redraws faces with Z-Image, ERNIE, FLUX.1 or an SD 1.5 / SDXL model: pick one";
      return null;
    },
    // 💡 Redraw (image to image) follows a description of the result, not an instruction, and a new style needs a
    // bigger change: "turn this cat into a Victorian oil painting" at 55% mostly gives back the same photo
    redrawTip(n) {
      if (n.type !== "redraw") return "";
      const p = (n.prompt || "").trim().toLowerCase();
      if (/^(please\s+)?(turn|make|change|convert|transform|give|add|remove|put|replace)\b/.test(p) || /\b(this|the) (picture|photo|image)\b/.test(p))
        return "Redraw follows a description of the result (\u201ca colourful Victorian oil painting of a tabby cat\u201d), not an instruction. For \u201cturn this into\u2026\u201d use ✏️ Edit with words.";
      if (/\b(painting|oil|watercolou?r|anime|cartoon|sketch|drawing|illustration|pixel|style)\b/.test(p) && Number(n.strength) < 0.7)
        return "A new style needs more change: try 70–85%.";
      if (Number(n.strength) >= 0.75)
        return "Above about 70% the pose and layout can change too. To keep them, try 65–70%, or use ✏️ Edit with words (it keeps the pose).";
      return "";
    },
    colorHex(id) { return (COLORS.find((c) => c.id === id) || COLORS[0]).hex; },
    // the steps after `id` (everything its Out reaches, through any cables), for 🎨 "this step and the ones after it"
    upstream(id, links) {  // the step and every step it needs (all that comes into it, through any cables)
      const seen = new Set([id]), todo = [id];
      while (todo.length) {
        const at = todo.pop();
        for (const l of links) if (l.to === at && !seen.has(l.from)) { seen.add(l.from); todo.push(l.from); }
      }
      return seen;
    },
    group(id, links) {  // ⏻ the whole workflow a step is part of (every step joined to it by cables, either way)
      const seen = new Set([id]), todo = [id];
      while (todo.length) {
        const at = todo.pop();
        for (const l of links) {
          const o = l.from === at ? l.to : l.to === at ? l.from : null;
          if (o != null && !seen.has(o)) { seen.add(o); todo.push(o); }
        }
      }
      return seen;
    },
    qrModules(text, level = "H") {  // ▦ the QR code's squares (true = dark), from vendor/qrcode.js; UTF-8
      const make = (typeof qrcode !== "undefined" && qrcode) || (typeof globalThis !== "undefined" && globalThis.qrcode);
      if (!make || !String(text || "").trim()) return null;
      make.stringToBytes = make.stringToBytesFuncs["UTF-8"];
      const q = make(0, ["L", "M", "Q", "H"].includes(level) ? level : "H");
      q.addData(String(text));
      q.make();
      const n = q.getModuleCount(), rows = [];
      for (let r = 0; r < n; r++) { const row = []; for (let c = 0; c < n; c++) row.push(q.isDark(r, c)); rows.push(row); }
      return rows;
    },
    qrLayout(count, side = 768, quiet = 4) {  // module size (whole pixels, 16 px is what QR Code Monster was made with) and where it starts
      const cell = Math.max(1, Math.floor(side / (count + quiet * 2)));
      return { cell, at: Math.floor((side - cell * count) / 2) };
    },
    groups(nodes, links) {  // ▶ each separate workflow on the canvas (steps joined by cables), in canvas order
      const out = [], seen = new Set();
      for (const n of nodes) {
        if (seen.has(n.id)) continue;
        const g = Logic.group(n.id, links);
        g.forEach((id) => seen.add(id));
        out.push(g);
      }
      return out;
    },
    downstream(id, links) {
      const seen = new Set([id]), todo = [id];
      while (todo.length) {
        const at = todo.pop();
        for (const l of links) if (l.from === at && !seen.has(l.to)) { seen.add(l.to); todo.push(l.to); }
      }
      return seen;
    },
    // ⇆ Before / after for the whole chain: the picture it started from (the first 🖼 Picture up the In cables, or the
    // first step's own result when it made one from words) and this step's result
    chainStart(id, nodes, links) {
      const byId = new Map(nodes.map((n) => [n.id, n]));
      let n = byId.get(id), last = n, guard = 0;
      while (n && guard++ < 200) {
        if (n.type === "pic") return n.path || "";
        last = n;
        const l = links.find((x) => x.to === n.id && (x.port || "in") === "in");
        n = l ? byId.get(l.from) : null;
      }
      return (last && last.id !== id && last.result) || "";
    },
    // 🦴 a picture the app made as a map (Tool → Depth map / Edge map: "…_depth.png", "…_canny.png") cabled into a guide of
    // the same kind is used as it is, not turned into a map again (a depth map of a depth map loses its detail)
    isMapFor(path, type) {
      const kind = String(type || "").replace(/^union:/, "").toLowerCase();
      const m = /_(depth|canny)\.(png|jpe?g|webp)$/i.exec(String(path || ""));
      return !!m && (kind.includes(m[1].toLowerCase()) || (m[1].toLowerCase() === "canny" && /lineart|edge/.test(kind)));
    },
    wire(x1, y1, x2, y2) {
      const dx = Math.max(40, Math.abs(x2 - x1) / 2);
      return `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`;
    },
  };
  if (typeof window !== "undefined") window.FlowLogic = Logic;
  if (typeof globalThis !== "undefined") globalThis.FlowLogic = Logic;

  const NODE_W = 240, PORT_Y = 22;
  // ↔ a step can be made wider by dragging its right edge (n.w, saved with the chain); never narrower than NODE_W
  const NODE_W_MAX = 1600;  // (wide enough for a big words box and pictures side by side)
  // (💎 Detail Extractor with its settings open: the picture beside the sliders, so the step is wider by itself)
  const SIDE_W = 640;
  const sideBySide = (n) => !!(n && n.type === "tool" && n.tool === "extract" && n.showOpts && !n.min);
  const nodeW = (n) => Math.round(Math.max(NODE_W, Math.min(NODE_W_MAX, +(n && n.w) || (sideBySide(n) ? SIDE_W : NODE_W))));
  const KEY = "protoart.flow";
  const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || null; } catch { return null; } };

  // a Library picture dragged in (its id and path), or null
  const libDropped = (e) => {
    try { const d = JSON.parse(e.dataTransfer.getData("text/x-protoart-image") || "null"); return d && d.path ? d : null; } catch { return null; }
  };

  const Mixin = {
    mounted() {
      this._flowKeys = [(e) => this.flowSpace(e, true), (e) => this.flowSpace(e, false), () => { this.flowUi.hand = false; }];
      window.addEventListener("keydown", this._flowKeys[0]);
      window.addEventListener("keyup", this._flowKeys[1]);
      window.addEventListener("blur", this._flowKeys[2]);
      // a step that grows taller (a picture chosen, ▾ more options, its result shown) or wider pushes the steps it
      // now reaches down, so it never covers them; moving steps by hand doesn't change sizes, so it isn't fought
      if (typeof ResizeObserver !== "undefined") {
        const seen = new WeakSet();
        this._flowSizes = new Map();  // node id -> [width, height] last seen
        this._flowRO = new ResizeObserver((entries) => {
          const grew = [];
          for (const en of entries) {
            const id = en.target.dataset.flowNode, el = en.target;
            const was = this._flowSizes.get(id), now = [el.offsetWidth, el.offsetHeight];
            this._flowSizes.set(id, now);
            // (a step seen for the first time counts too: a picture loading into it can make it tall before it's seen)
            if (!was || now[1] > was[1] + 1 || now[0] > was[0] + 1) grew.push(id);
          }
          if (grew.length) this.flowKeepApart(grew);
        });
        this._flowWatchNodes = () => {
          for (const el of document.querySelectorAll("[data-flow-node]")) if (!seen.has(el)) { seen.add(el); this._flowRO.observe(el); }
        };
        this._flowWatchNodes();
      }
    },
    updated() { if (this._flowWatchNodes) this._flowWatchNodes(); },
    data() {
      const saved = load();
      return {
        flowLooks: (() => { try { const v = JSON.parse(localStorage.getItem("protoart.flowLooks") || "null"); return Array.isArray(v) ? v : []; } catch { return []; } })(),
        flowUi: { illPrev: {}, looks: false, lookCat: "", lookNew: "", lookName: "", lookPrompt: "", allSteps: false, add: false, more: false, ctx: null, hand: false, panning: false, saving: false, saveName: "", importName: "", cmp: null, issues: false, msgFull: false, tplQ: "", depthPick: null, depthMaps: [], depthSave: null, depthLib: false, depthFolder: "", depthDel: "", dEdit: null, editSave: null, editSaveName: "", editDel: null, editDelAsk: "", box: null, paint: null, tplModel: "klein", queueFold: false, qOpen: {}, mineCtx: null, mineFolder: "", folders: null, folderRename: null, mineRename: null, mineDrag: "", mineDragFolder: "", mineOver: null, mergeAsk: null, cmpPanning: false, toolsMenu: false, picked: [], selBox: null, boxMode: false },
        flowFaces: {},  // node id -> {path, boxes (0..1, left to right)}: Face swap's 🔍 Which face is which?  // ctx: the right-click menu {x, y, node | link}  // (the toolbar's ＋ Add a step and ⋯ menus)
        FLOW_TYPES: TYPES, FLOW_COLORS: COLORS, FLOW_TOOLS: TOOLS, FLOW_TOOL_GROUPS: TOOL_GROUPS, FLOW_QUICK: QUICK, FLOW_SIMPLE_STEPS: SIMPLE_STEPS, FLOW_SIMPLE_QUICK: SIMPLE_QUICK, FLOW_GROUPS: GROUPS, FLOW_TEMPLATES: TEMPLATES, FLOW_TPL_CATS: TPL_CATS, FLOW_TPL_MODELS: TPL_MODELS, FLOW_TPL_GROUPS: TPL_GROUPS, FLOW_PORT_GAP: PORT_GAP, FLOW_STYLE_AMOUNTS: STYLE_AMOUNTS,
        flowThumbs: {},
        flowSamplerCache: {},  // 🎛 "family|engine" → the samplers list_samplers gave  // 🖼 path → its Library thumbnail (null: asked, none yet)
        flow: { nodes: ((saved && saved.nodes) || []).map((n) => ({ ...Mixin.nodeDefaults(), ...n })), links: (saved && saved.links) || [], next: (saved && saved.next) || 1,
                sel: null, running: false, stopped: false, at: null, wire: null, msg: "", caps: false,
                zoom: (saved && saved.zoom) || 1, menu: null, offer: "", offerName: "", offerSource: "", reuse: !(saved && saved.reuse === false), 
                vars: Math.max(1, Math.min(20, +(saved && saved.vars) || 1)), varHow: (saved && saved.varHow) === "random" ? "random" : "next",  // 🎲 × variations
                menuQ: "", tpl: false, tplAdd: (() => { try { const v = JSON.parse(localStorage.getItem("protoart.flowTplAdd")); return v == null ? true : !!v; } catch (e) { return true; } })(),
                tplJoin: (() => { try { return JSON.parse(localStorage.getItem("protoart.flowTplJoin")) === true; } catch (e) { return false; } })(), tplCat: "faces", run: "", mine: [], name: "",
                // 🧭 Simple view (the default): the steps people use most in ＋ Add a step, and each step's extras (LoRAs, guide,
                // reference) behind ▾ more options until one is used. Off: everything, as before
                full: !!(saved && saved.full),
                pending: [] },  // ＋ chains queued while one runs: {nodes, links, next, label}, run in turn when it finishes
      };
    },
    computed: {
      flowWires() {
        const byId = new Map(this.flow.nodes.map((n) => [n.id, n]));
        return this.flow.links.map((l) => {
          const a = byId.get(l.from), b = byId.get(l.to);
          if (!a || !b) return null;
          const y2 = b.y + PORT_Y + Logic.portIndex(b, l.port) * PORT_GAP;
          return { ...l, key: l.from + ">" + l.to + ":" + (l.port || "in"), d: Logic.wire(a.x + nodeW(a), a.y + PORT_Y, b.x, y2),
                   live: this.flow.at === b.id, kind: Logic.type(a.type).out, color: Logic.colorHex(a.color) };
        }).filter(Boolean);
      },
      flowSize() {
        let w = 1200, h = 640;
        for (const n of this.flow.nodes) { w = Math.max(w, n.x + nodeW(n) + 200); h = Math.max(h, n.y + 420); }
        return { w, h };
      },
      flowCapRows() {  // the table: what each installed model can do in a chain; your own files (checkpoints and
        // DiffusionBee models, often dozens) as one row per kind, their names under it, so the list stays short
        const rows = [], own = new Map();
        for (const m of this.sortModels(this.models.filter((m) => this.isInstalled(m)))) {
          const r = { id: m.id, label: m.label, inpaint: !!m.inpaint, ...Logic.caps(m) };
          if (!/^(file|tdict):/.test(String(m.id))) { rows.push(r); continue; }
          const fam = { sd15: "SD 1.5", sdxl: "SDXL" }[m.family] || m.family || "";
          const key = [fam, r.inpaint, r.make, r.redraw, r.edit].join("|");
          if (!own.has(key)) own.set(key, { ...r, id: "own:" + key, fam, names: [] });
          own.get(key).names.push(String(m.label).replace(/\s*\((SD 1\.5|SDXL)[^)]*\)$|\s*\(DiffusionBee[^)]*\)$/, ""));
        }
        for (const g of own.values())
          rows.push({ ...g, label: `Your ${g.fam} ${g.inpaint ? "inpainting " : ""}model${g.names.length > 1 ? "s" : ""} · ${g.names.length}`, own: g.names.join(", ") });
        return rows;
      },
    },
    methods: {
      flowType(id) { return Logic.type(id); },
      // ⚡ an Edit / Style step's speed: Fast / Balanced (the model's own steps) / Best, or a number of steps.
      // MiniMax-H3 goes by its own ⚡ speeds (2 / 4 / 6 steps), which need a 16 GB+ Mac for an edit
      flowEditSteps(n, m) {
        if (!m) return {};
        if (m.id === "h3_image") {
          const sp = this.h3SpeedEdit && this.h3SpeedEdit() ? { fast: "fast", balanced: "balanced" }[n.speed] || "" : "";
          return n.speed ? { h3_speed: sp } : {};
        }
        if (Number(n.steps) > 0) return { steps: Math.max(1, Math.min(150, Math.round(Number(n.steps)))) };
        const base = Number(m.defaults && m.defaults.steps) || 4;
        if (n.speed === "fast") return { steps: Math.max(2, Math.round(base * 0.75)) };
        if (n.speed === "best") return { steps: Math.round(base * 1.5) };
        return {};
      },
      flowEditStepsShown(n, m) {  // what the step's number box shows: its own number, else the tier's, else the model's own
        if (Number(n.steps) > 0) return Number(n.steps);
        const s = this.flowEditSteps({ speed: n.speed }, m).steps;
        return s || Number(m && m.defaults && m.defaults.steps) || 4;
      },
      flowAllFolded() { return this.flow.nodes.length > 0 && this.flow.nodes.every((n) => n.min); },
      flowFoldAll() { const fold = !this.flowAllFolded(); for (const n of this.flow.nodes) n.min = fold; this.flowSave(); },
      flowModels(type, keep) {  // only the models that can do this kind of step (and `keep`, the step's own, even before it's downloaded)
        // (Jan 2027: Chain offered Krea 2 Turbo 4-bit, 16 GB+, on an 8 GB Mac, and a template picked it; it started,
        //  read 16 GB from the external drive and stopped at macOS's GPU time limit. Like the other tabs, Chain now
        //  leaves out every model this Mac hasn't the memory for, not only Klein 9B.)
        const ok = (m) => (this.isInstalled(m) || (keep && m.id === keep && this.flowCanDownload(m))) && !Logic.cantWhy(m, type)
          && !this.ramBlocked(m);
        return this.sortModels(this.models.filter(ok));
      },
      flowCanDownload(m) {  // a model this Mac can download and run
        return !!m && !this.isInstalled(m) && Number(m.download_gb) > 0 && !this.ramBlocked(m) && !m.hidden;
      },
      flowModelLabel(m) { return m.label + (this.isInstalled(m) ? "" : " · ⤓ downloads before the chain runs"); },
      // a template's step: its best model even when it isn't on this Mac yet (▶ Run chain asks to download it first), else
      // the best one installed
      flowPreferred(type, prefer) {
        const have = this.flowModels(type);
        // 🧩 a template made for Klein 9B: your own Klein 9B file when the built-in 9B isn't on this Mac (not a download)
        if ((prefer || [])[0] === "flux2_klein9b_mlx_q4" && !have.some((m) => m.id === "flux2_klein9b_mlx_q4")) {
          const own = have.find((m) => this.flowOwnKlein9(m.id));
          if (own) return own;
        }
        const can = this.sortModels(this.models.filter((m) => this.flowCanDownload(m) && !Logic.cantWhy(m, type)));
        return Logic.pickModel(prefer, have, can);
      },
      // ✏️ Edit with words can use Image to image's two-picture recipes (🧑 Head swap with the BFS LoRA, 🕺 Character into
      // pose, 🔁 Replace subject…): their tested wording, and their LoRA when they have one (Klein only)
      flowRecipes() {
        return (typeof EDIT_RECIPES !== "undefined" ? EDIT_RECIPES : []).filter((r) => ((!r.slots && !r.group) || r.chain) && r.prompt);
      },
      flowRecipe(n) { return n.recipe ? this.flowRecipes().find((r) => r.id === n.recipe) || null : null; },
      flowRecipeFile(n) {
        const r = this.flowRecipe(n);
        if (!r || !r.files) return null;
        const files = this.recipeFiles ? this.recipeFiles(r) : r.files;  // 🔀 the version picked in Image to image
        if (files.h3) return files.h3;  // 🕺 🔄 a MiniMax-H3 recipe (Pose transfer, Character swap)
        if (this.flowKrea && this.flowKrea(n)) return files.krea2 || null;  // 🎨 Krea 2: its own version, if the recipe has one
        if (files.qwen21 && /^qwen21_/.test(n.model || "")) return files.qwen21;  // 🌀 its Qwen-Image 2.1 version (🧑 Head swap)
        if (!files["4b"] && !files["9b"]) return files.qwen21 || null;  // 🧍 made only for Qwen-Image 2.1 (Body swap)
        const nine = n.model === "flux2_klein9b_mlx_q4" || (this.flowOwnKlein9(n.model));  // (your own Klein 9B file counts)
        return (nine && files["9b"]) || files["4b"] || files["9b"];  // (9B-only recipes: 9B)
      },
      flowOwnKlein9(id) {  // 🧩 your own FLUX.2 Klein 9B file (a fine-tune or merge)
        return !!(id && this.editModelsOwnKlein && this.kleinSize && this.editModelsOwnKlein().some((m) => m.id === id) && this.kleinSize(id) === "9b");
      },
      flowRecipeOn(n) { return !n.recipeLoraOff; },  // 🎚 the recipe's own LoRA: on unless you untick it in the step
      flowRecipeModel(n, m) {  // the model a recipe's LoRA needs (9B-only, Qwen-only), else the step's
        const r = this.flowRecipe(n), f = this.flowRecipeFile(n), files = r && r.files ? (this.recipeFiles ? this.recipeFiles(r) : r.files) : {};
        if (!f || !this.flowRecipeOn(n)) return m;
        // (a 9B-only LoRA on your own Klein 9B file stays on it: 🧬 Smart character swap ran on the built-in 9B instead)
        const want = f === files["9b"] && !files["4b"] && !this.flowOwnKlein9(m.id) ? "flux2_klein9b_mlx_q4" : f === files.qwen21 && !/^qwen21_/.test(m.id) ? "qwen21_turbo_mlx_q4" : null;
        return (want && this.models.find((x) => x.id === want)) || m;
      },
      flowKrea(n) { return !!n && ["edit", "style"].includes(n.type) && Logic.KREA2.ids.includes(n.model); },
      flowKreaKind(n) { return n.krea2Kind === "identity" || (!n.krea2Kind && /head|person|face|identity|scene/.test(n.recipe || "")) ? "identity" : "general"; },
      flowKreaFile(n) { return Logic.KREA2.files[this.flowKreaKind(n)]; },
      flowKreaLora(n) {  // ✏️ the Krea 2 edit LoRA this step needs, if it's in your LoRA list
        const want = this.flowKreaFile(n).replace(/\.safetensors$/, "").toLowerCase();
        return (this.loras || []).find((l) => String(l.name || "").toLowerCase() === want) || null;
      },
      async flowKreaDownload(n) {
        if (n.dl) return;
        n.dl = true;
        n.status = "⤓ Downloading the Krea 2 edit LoRA (~460 MB)…";
        try {
          await call("lora_hf_download", { repo: Logic.KREA2.repo, file: this.flowKreaFile(n) });
          await this.refreshLoras();
          n.status = this.flowKreaLora(n) ? "" : "Downloaded, but it isn't in the LoRA list yet: press ↻ Refresh in Models";
        } catch (e) {
          n.status = e.cancelled ? "" : "⚠ Couldn't download it: " + (e.message || e);
        } finally {
          n.dl = false;
        }
      },
      flowRecipeLora(n) {
        const f = this.flowRecipeFile(n), want = f && f.name.toLowerCase();
        return want ? (this.loras || []).find((l) => String(l.name || "").toLowerCase() === want) || null : null;
      },
      // ✏️ the extra pictures named in the words: with a recipe about a person, Pictures 3–4 are more photos of the
      // same person (kept up to date as pictures are added or taken off); with your own words, a hint asks for them
      flowExtraLine(n) {
        const k = Number(n.pics) || 0;
        if (k < 2) return "";
        const nums = Array.from({ length: k - 1 }, (_, i) => i + 3);
        const names = nums.length === 1 ? `Picture ${nums[0]} is another photo` : `Pictures ${nums.join(" and ")} are more photos`;
        return `${names} of the person in Picture 2: use ${nums.length === 1 ? "it" : "them"} too for the exact face, hair and features.`;
      },
      flowSyncExtraLine(n) {
        if (!n.recipe) return;
        const lines = (n.prompt || "").split("\n").filter((l) => !/^Pictures? \d.* (is another photo|are more photos) of the person in Picture 2/.test(l));
        const add = this.flowExtraLine(n);
        n.prompt = [...lines, ...(add ? [add] : [])].join("\n").trim();
      },
      flowUnnamedPics(n) {  // your own words that don't mention the extra pictures yet
        if (n.recipe || !(Number(n.pics) > 0)) return [];
        const t = (n.prompt || "").toLowerCase();
        return Array.from({ length: Number(n.pics) }, (_, i) => i + 2).filter((k) => !t.includes("picture " + k));
      },
      flowPickRecipe(n, id) {
        if (id === "tf_illusion") return this.flowMakeIllusion(n);  // 🌀 its own scene box, Draw with and How visible
        const old = this.flowRecipe(n);
        n.recipe = id;
        const r = this.flowRecipe(n);
        if (r && (!(n.prompt || "").trim() || (old && n.prompt === old.prompt))) n.prompt = r.prompt;  // its tested wording
        if (!r && old && n.prompt === old.prompt) n.prompt = "";
        if (r && !(Number(n.pics) > 0)) this.flowPics(n, 1);  // a two-picture recipe: Picture 2 to cable in
        this.flowSyncExtraLine(n);
        if (r && r.h3 && n.model !== "h3_image") {  // a MiniMax-H3 recipe: its LoRA is for MiniMax-H3-Image
          const h = this.flowModels("edit", "h3_image").find((m) => m.id === "h3_image");
          if (h) n.model = h.id;
        } else if (r && r.files && !r.h3 && !String(n.model).startsWith("flux2_klein")
                   && !(r.files.qwen21 && /^qwen21_/.test(n.model || ""))) {  // its LoRA is for FLUX.2 Klein (or Qwen-Image 2.1, when it has that version)
          const k = this.flowModels("edit").find((m) => m.id === "flux2_klein_mlx_q4") || this.flowModels("edit").find((m) => m.id === "flux2_klein9b_mlx_q4");
          if (k) n.model = k.id;
        }
        this.flowSave();
      },
      // ⬇ before a chain starts: every model and recipe LoRA it will download, in one question (not one per step)
      flowDownloads() {
        const live = this.flow.nodes.filter((n) => !n.bypass);
        const models = new Map();
        for (const n of live) {
          const m = n.model && this.models.find((x) => x.id === n.model);
          if (m && !this.isInstalled(m)) models.set(m.id, m);
        }
        const loras = live.filter((n) => n.type === "edit" && !n.recipeLoraOff && this.flowRecipeFile(n) && !this.flowRecipeLora(n));
        const seen = new Set();
        const extra = loras.filter((n) => !seen.has(n.recipe) && seen.add(n.recipe)).map((n) => {
          const f = this.flowRecipeFile(n), r = this.flowRecipe(n);
          return { id: "lora:" + r.id, label: `${r.label}: its LoRA (${f.hf ? "Hugging Face" : "Civitai"})`, download_gb: (f.mb || 150) / 1000, license: r.licence, node: n };
        });
        const krea = this.flowKrea ? live.filter((n) => this.flowKrea(n) && !this.flowKreaLora(n)) : [];  // ✏️ Krea 2's edit LoRAs
        const kseen = new Set();
        for (const n of krea.filter((x) => !kseen.has(this.flowKreaKind(x)) && kseen.add(this.flowKreaKind(x))))
          extra.push({ id: "lora:krea2_" + this.flowKreaKind(n), label: `Krea 2 edit LoRA (${this.flowKreaKind(n) === "identity" ? "keep the person" : "follow the words"}; Hugging Face)`,
                       download_gb: 0.46, license: "Personal / non-commercial use (V2) and the Krea 2 Community License", node: n });
        return { list: [...models.values(), ...extra], loras, krea };
      },
      async flowDownloadsFirst() {
        const { list, loras, krea } = this.flowDownloads();
        if (!list.length) return true;
        if (loadJSON("protoart.askDownloads", true) !== false) {
          if (!this.dl.path && this.loadDownloadsDir) await this.loadDownloadsDir();
          const ok = await new Promise((resolve) => {
            this.dlAsk = { list, gb: list.reduce((t, m) => t + Number(m.download_gb || 0), 0), resolve, mute: false };
          });
          if (!ok) { this.flow.msg = "Not started: nothing was downloaded."; return false; }
        }
        for (const n of krea || []) {
          if (!this.flowKreaLora(n)) await this.flowKreaDownload(n);
          if (!this.flowKreaLora(n)) { this.flow.sel = n.id; this.flow.msg = `⚠ Krea 2's edit LoRA couldn't be downloaded (${n.status || "see the step"})`; return false; }
        }
        for (const n of loras) {  // (models download when their step runs; recipe LoRAs now)
          if (!this.flowRecipeLora(n)) await this.flowRecipeDownload(n);
          if (!this.flowRecipeLora(n)) { this.flow.sel = n.id; this.flow.msg = `⚠ ${this.flowRecipe(n).label}: its LoRA couldn't be downloaded (${n.status || "see the step"})`; return false; }
        }
        return true;
      },
      async flowRecipeDownload(n) {
        const f = this.flowRecipeFile(n), r = this.flowRecipe(n);
        if (!f || n.dl) return;
        n.dl = true;
        n.status = `⤓ Downloading ${r.by || r.label}…`;
        try {
          if (f.hf) await call("lora_hf_download", f.hf);
          else {
            const found = await callWithin(90000, "civitai_inspect", { url: f.url });
            await call("civitai_download", { url: f.url, dest: (found.destinations[0] || {}).path || "", name: found.name });
          }
          await this.refreshLoras();
          n.status = this.flowRecipeLora(n) ? "" : "Downloaded, but it isn't in the LoRA list yet: press ↻ Refresh in Models";
        } catch (e) {
          n.status = e.cancelled ? "" : "⚠ Couldn't download it: " + (e.message || e);
        } finally {
          n.dl = false;
        }
      },
      flowToolHint(id) { return (TOOLS.find((t) => t.id === id) || {}).hint || ""; },
      flowTitle(n) {  // a Tool step is called by its tool (🙂 Restore faces, not 🧰 Tool)
        if (n.type === "faceswap" && n.faceback) return "🙂 Original face back" + (n.name ? " · " + n.name : "");
        if (n.type === "hand") return "✋ Touch up in " + (this.editorName ? this.editorName() : "PhotoCraft") + (n.name ? " · " + n.name : "");
        if (n.type !== "tool") return Logic.type(n.type).icon + " " + Logic.type(n.type).label + (n.name ? " · " + n.name : "");
        const t = TOOLS.find((x) => x.id === n.tool);
        return t ? t.icon + " " + t.label : "🧰 Tool";
      },
      // 🌀 Hidden picture in Chain, as in Image to image: an Edit with words step with the Optical Illusion recipe, its
      // scene box, Draw with (FLUX.2 Klein 9B / Qwen-Image 2.1) and How visible (the LoRA's strength)
      flowIsIllusion(n) { return !!n && n.type === "edit" && n.recipe === "tf_illusion"; },
      flowMakeIllusion(n) {
        n.recipe = "tf_illusion"; n.faceRefs = false; n.pics = 0;
        this.flowIll(n);
        if (!(+n.w > 0)) n.w = 400;  // (wider: its shape pickers, preview and sliders, as on Image to image's card)
        if (n.scene == null) n.scene = "";
        if (!(Number(n.recipeWeight) > 0)) n.recipeWeight = 1.25;
        const k9 = this.flowModels("edit").find((m) => m.id === "flux2_klein9b_mlx_q4")
          || this.models.find((m) => m.id === "flux2_klein9b_mlx_q4" && this.flowCanDownload(m));
        if (!/^qwen21_/.test(n.model || "") && k9) n.model = k9.id;
        this.flowIllusionWords(n);
        this.flowSave();
        return n;
      },
      flowIllusionQwen(n) { return /^qwen21_/.test((n && n.model) || ""); },
      // 1 Pick a shape, as on Image to image's card: 🔤 Word, ⭐ Shape (drawn by the step itself: nothing needs to come in),
      // or 🖼 the picture coming in (with ⬛ Threshold / Solid / Light parts, or ◐ black and white first)
      flowIll(n) {
        if (!n.ill || typeof n.ill !== "object") n.ill = { how: "pic", word: "", font: (this.shapeFonts ? this.shapeFonts()[0].name : ""), stack: false,
          ready: (this.shapeList ? this.shapeList()[0].id : ""), size: 100, rot: 0, flipH: false, flipV: false, invert: false, thrOn: false, thr: 128, samples: [], fuzz: 40, pick: "", solid: false, lightIsShape: false };
        return n.ill;
      },
      flowIllInfo(n, m) {  // 🌀 its settings, kept in the picture's info (the Library shows them, as for Image to image)
        const s = this.flowIll(n), font = s.font || "";
        const shape = s.how === "word" ? `the word “${s.word}” (${font}${s.stack ? ", stacked" : ""})`
          : s.how === "ready" ? (((this.shapeList ? this.shapeList() : []).find((x) => x.id === s.ready) || {}).tip || s.ready) + (s.rot ? ` · turned ${s.rot}°` : "") + (s.flipH || s.flipV ? " · flipped" : "")
          : s.thrOn ? `the picture coming in as a black shape · Threshold ${s.thr || 128}${(s.samples || []).length ? " · " + s.samples.length + " colours picked" : ""}${s.solid ? " · solid silhouette" : ""}${s.lightIsShape ? " · light parts are the shape" : ""}`
          : `the picture coming in${n.illusionBw !== false ? " · ◐ made black and white first (if it wasn't)" : " · sent as it is"}`;
        return this.illusionInfo({ shape, scene: n.scene, model: /^qwen21_/.test((m && m.id) || n.model || "") ? "Qwen-Image 2.1" : "FLUX.2 Klein 9B",
                                   strength: n.recipeWeight, invert: s.invert, size: s.how !== "pic" ? s.size : 0, extra: { "Made in": "🔗 Chain" } });
      },
      flowIllHow(n) { return (n && n.ill && n.ill.how) || "pic"; },
      flowIllDrawn(n) { return this.flowIsIllusion(n) && ["word", "ready"].includes(this.flowIllHow(n)); },
      flowIllSet(n, key, v) {
        this.flowIll(n)[key] = v;
        if (key === "how" && v !== "pic") {  // 🔤 ⭐ drawn by the step itself: an empty 🖼 Picture step cabled in isn't needed
          const l = this.flow.links.find((x) => x.to === n.id && (x.port || "in") === "in");
          const a = l && this.flow.nodes.find((x) => x.id === l.from);
          if (a && a.type === "pic" && !a.path && !this.flow.links.some((x) => x.from === a.id && x.to !== n.id)) {
            this.flow.links = this.flow.links.filter((x) => x.from !== a.id && x.to !== a.id);
            this.flow.nodes = this.flow.nodes.filter((x) => x !== a);
          }
        }
        this.flowSave();
      },
      flowIllTurn(n, deg) { const s = this.flowIll(n); s.rot = (((+s.rot || 0) + deg) % 360 + 360) % 360; this.flowSave(); },
      async flowIllPick(n, e) {  // 🎯 a click on the preview while picking: that colour of the picture coming in, ＋ or −
        const s = this.flowIll(n), src = this.flowInPicture(n);
        if (!s.pick || !src || !this.shapeSampleAt) return;
        if (await this.shapeSampleAt(s, src, e, s.pick === "add")) this.flowSave();
      },
      flowIllPrevUrl(n) {  // the shape as it'll go in (a small preview, drawn again when a setting or the picture coming in changes)
        if (!this.flowIsIllusion(n)) return "";
        const s = this.flowIll(n), src = s.how === "pic" ? this.flowInPicture(n) : "";
        const key = JSON.stringify([{ ...s, pick: "" }, src]);
        this._illKeys = this._illKeys || {};
        if (this._illKeys[n.id] !== key) {
          this._illKeys[n.id] = key;
          // one drawing at a time: while one is being drawn, only the newest settings wait for the next (a slider
          // dragged fast used to queue a drawing for every step of it, and the preview lagged far behind)
          this._illBusy = this._illBusy || {};
          const raf = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (f) => setTimeout(f, 0);
          const draw = () => {
            this._illBusy[n.id] = true;
            const want = this._illKeys[n.id];
            Promise.resolve(this.flowIllDraw(n, 360)).then((url) => {
              if (this._illKeys[n.id] === want) this.flowUi.illPrev = { ...(this.flowUi.illPrev || {}), [n.id]: url || "" };
            }).catch(() => {}).finally(() => {
              this._illBusy[n.id] = false;
              if (this._illKeys[n.id] !== want) raf(draw);
            });
          };
          if (!this._illBusy[n.id]) raf(draw);
        }
        return (this.flowUi.illPrev || {})[n.id] || "";
      },
      async flowIllDraw(n, small) {  // -> a data URL: the word / shape (or the picture coming in at its Threshold)
        if (typeof document === "undefined" || !this.shapeDraw) return "";
        const s = this.flowIll(n);
        let cv = document.createElement("canvas");
        if (s.how === "pic") {
          const src = this.flowInPicture(n);
          if (!src) return "";
          if (s.thrOn) { if (!(await this.shapeThresholdDraw(cv, src, s))) return ""; }
          else return this.fileUrl ? this.fileUrl(src) : "";
          if (s.invert) { const g = cv.getContext("2d"); g.globalCompositeOperation = "difference"; g.fillStyle = "#fff"; g.fillRect(0, 0, cv.width, cv.height); }
          return cv.toDataURL("image/png");
        }
        const [W, H] = this.shapeSize(s);
        if (!(await this.shapeDraw(cv, W, H, s))) return "";
        if (small) {
          const k = small / Math.max(W, H), out = document.createElement("canvas");
          out.width = Math.round(W * k); out.height = Math.round(H * k);
          out.getContext("2d").drawImage(cv, 0, 0, out.width, out.height);
          cv = out;
        } else if (String(n.model || "").startsWith("flux2_klein")) cv = this.shapeSoften(cv, s.invert);  // (as Image to image gives Klein)
        return cv.toDataURL("image/png");
      },
      async flowIllInput(n, path) {  // -> the picture the step hides: drawn, or the one coming in (at its Threshold)
        if (!this.flowIsIllusion(n)) return path;
        const s = this.flowIll(n);
        if (s.how !== "pic") {
          const url = await this.flowIllDraw(n, 0);
          if (!url) throw new Error(s.how === "word" ? "🌀 Type the word to hide (1 Pick a shape)" : "🌀 Pick a shape to hide");
          return (await call("save_drawing", { data: url, name: "hidden_shape" })).path;
        }
        if (!path) return path;
        if (s.thrOn) {
          const r = await call("make_shape", { path, dark: false, invert: !!s.lightIsShape !== !!s.invert, threshold: +s.thr || 128, solid: !!s.solid,
                                               samples: (s.samples || []).map((c) => ({ rgb: c.c, add: !!c.add })), fuzz: +s.fuzz || 40 });
          path = (r && r.path) || path;
        }
        return path;
      },
      flowIllusionWords(n) {  // the recipe's own wording (Klein's or Qwen's) with your scene in it
        const r = this.flowRecipe(n) || (typeof EDIT_RECIPES !== "undefined" ? EDIT_RECIPES.find((x) => x.id === "tf_illusion") : null);
        if (!r) return;
        if (!String(n.scene || "").trim() && String(n.prompt || "").trim() && n.prompt !== r.prompt && n.prompt !== r.prompt_qwen
            && !/while preserving the outlines and shapes of the original image/i.test(n.prompt)) return;  // (your own words: kept)
        const scene = String(n.scene || "").trim() || "a misty pine forest at dawn with sunbeams";
        n.prompt = String((this.flowIllusionQwen(n) && r.prompt_qwen) || r.prompt).replace("[SCENE]", scene);
      },
      flowIllusionScene(n, v, typing) { n.scene = v; this.flowIllusionWords(n); if (!typing) this.flowSave(); },  // (live while typing: a re-draw of the step no longer puts the old scene back)
      flowIllusionFromWords(n) {  // you changed the words box yourself: the scene box shows what's in it (or is cleared)
        const m = String(n.prompt || "").match(/^\s*(?:turn the image into|transform the entire image into)\s+(.+?)\s+while preserving the outlines and shapes of the original image\.?\s*$/i);
        n.scene = m ? m[1] : "";
      },
      flowIllusionDraw(n, which) {
        const want = which === "qwen" ? this.flowModels("edit").find((m) => /^qwen21_/.test(m.id)) || this.models.find((m) => m.id === "qwen21_turbo_mlx_q4")
                                      : this.flowModels("edit").find((m) => m.id === "flux2_klein9b_mlx_q4") || this.models.find((m) => m.id === "flux2_klein9b_mlx_q4");
        if (!want) { this.flow.msg = which === "qwen" ? "🌀 Qwen-Image 2.1 isn't on this Mac yet: get it in 📦 Models." : "🌀 FLUX.2 Klein 9B isn't on this Mac yet: get it in 📦 Models."; return; }
        n.model = want.id;
        this.flowIllusionWords(n);
        this.flowSave();
      },
      flowIllusionVisible(n, v) { n.recipeWeight = Math.max(0.3, Math.min(2.5, Math.round(Number(v) * 20) / 20)); this.flowSave(); },
      flowIllusionLabel(n) {
        const w = Number(n.recipeWeight) || 1.25;
        return w.toFixed(2) + " · " + (w < 1.1 ? "subtle" : w < 1.4 ? "balanced" : w < 1.8 ? "bold" : "stamped on");
      },
      flowIllusionShapeFirst(n) {  // ◼ a Black shape step put in before it (a photo turned into a clean black shape on white)
        if (this.flow.running) return;
        const l = this.flow.links.find((x) => x.to === n.id && (x.port || "in") === "in");
        const el = typeof document !== "undefined" && document.querySelector(`[data-flow-node="${n.id}"]`);
        const below = n.y + Math.max(340, (el && el.offsetHeight) || 0) + 140;  // (under this step, where you can see it: it went off the left edge)
        const t = this.flowAdd("tool", { x: Math.max(30, n.x), y: below }, false);
        t.tool = "shape";
        if (l) { this.flow.links = this.flow.links.filter((x) => x !== l); this.flow.links.push({ from: l.from, to: t.id }); }
        this.flow.links.push({ from: t.id, to: n.id });
        this.flow.msg = "◼ A Black shape step now turns the picture into a black shape on white before it's hidden (its ⚙ settings: Threshold).";
        this.flowSave();
        if (this.$nextTick) this.$nextTick(() => { if (this.flowUnstack) this.flowUnstack([t.id]); if (this.flowFocus) this.flowFocus(t.id); });
      },
      flowAddIllusion() {  // ＋ 🌀 Hidden picture on the bar: after the picked step (or a new 🖼 Picture step), cabled
        if (this.flow.running) return;
        const sel = this.flow.nodes.find((x) => x.id === this.flow.sel && Logic.type(x.type).out === "picture");
        if (sel) return this.flowAddNext(sel, { type: "edit", illusion: true });
        const p = this.flowAdd("pic", { x: 30, y: this.flow.nodes.length ? this.flowCanvasBottom() + 40 : 40 }, false);
        const m = this.flowAddNext(p, { type: "edit", illusion: true });
        this.flow.msg = "🌀 Hidden picture: choose the picture to hide in the 🖼 step (a shape, logo, QR code or photo), say what scene to hide it in, then ▶▶ or ▶ Run chain.";
        if (this.$nextTick) this.$nextTick(() => this.flowPickPicture && this.flowPickPicture(p));
        return m;
      },
      flowAddHeadSwap() {  // ＋ 🧑 Head swap on the bar: an Edit with words step with the Head swap recipe and a Picture 2
        const n = this.flowAdd("edit");
        const klein = this.flowModels("edit").find((m) => String(m.id).startsWith("flux2_klein"));
        if (klein) n.model = klein.id;
        this.flowPickRecipe(n, "head_swap");
        this.flowSave();
        return n;
      },
      // 🧭 a step's extras (LoRAs, 🦴 guide, 🖼 reference) show in Full view, when opened with ▾ more options, or once used
      flowAdv(n) {
        return !!(this.flow.full || n.adv || (n.loras || []).length || n.guideOn || n.refOn || n.vae);
      },
      flowVaes(n) {  // 🎨 VAEs for a step's SD 1.5 / SDXL model (none for other kinds)
        const m = this.models.find((x) => x.id === n.model);
        return m && ["sd15", "sdxl"].includes(m.family) && m.engine !== "mlx" ? (this.vaes || []).filter((v) => v.family === m.family) : null;
      },
      flowSetFull(on) { this.flow.full = !!on; this.flowUi.allSteps = false; this.flowSave(); },
      // ＋ what usually comes next, for a step nothing is cabled out of yet (not words or a selection's own kind)
      flowNext(n) {
        if (this.flow.running || this.flow.links.some((l) => l.from === n.id)) return [];
        if (n.type === "pic" && !n.path) return [];
        if (n.type === "tool" && ["camera", "depthmask"].includes(n.tool)) return [];
        const list = NEXT[n.type] || NEXT._;
        return list.filter(([type, tool]) => !(n.type === "tool" && tool && n.tool === tool)).map(([type, tool]) => {
          const q = tool && QUICK.find((x) => x.tool === tool), t = Logic.type(type);
          return { type, tool, label: q ? `${q.icon} ${q.label}` : `${t.icon} ${t.label}`, tip: q ? q.tip : t.tip };
        }).concat(["pic", "qr", "tool"].includes(n.type) ? [{ type: "edit", illusion: true, label: "🌀 Hidden picture", tip: "Hide this picture (a shape, a logo, a QR code, a photo) inside a scene you name, as in Image to image → 🌀 Hidden picture: FLUX.2 Klein 9B or Qwen-Image 2.1" }] : [],
                  (this.flowFaceBackItem && this.flowFaceBackItem(n)) || [], (this.flowHandItem && this.flowHandItem(n)) || []);
      },
      // 🖌 ＋ Finish by hand: after a step that changed a picture, a stop where it opens in PhotoCraft with the original
      flowHandItem(n) {
        if (!n || n.type === "hand" || Logic.type(n.type).out !== "picture") return null;
        if (n.result && n.type !== "pic") return null;  // (made already: its own ✋ Touch up button does it directly, no extra step)
        if (n.type !== "pic" && !this.flowStartPic(n)) return null;
        const ed = this.editorName ? this.editorName() : "PhotoCraft";
        return { type: "hand", label: "✋ Touch up in " + ed,
                 tip: "The chain pauses and opens this picture in " + ed + " with the original photo beside it: fix it by hand, save (⌘S) and the chain carries on with your picture" };
      },
      // 🙂 the 🖼 Picture step a step's picture started from (following its In cables back), or null
      flowStartPic(n) {
        const byId = new Map(this.flow.nodes.map((x) => [x.id, x]));
        let cur = n;
        for (let k = 0; cur && k < 60; k++) {
          if (cur.type === "pic") return cur;
          const l = this.flow.links.find((x) => x.to === cur.id && (x.port || "in") === "in");
          cur = l ? byId.get(l.from) : null;
        }
        return null;
      },
      // 🙂 ＋ Original face back: after a step that changed a picture that started as a photo of people (an edit, a
      // redraw, an upscale…), the photo's own faces put back on the result
      flowFaceBackItem(n) {
        if (!n || n.type === "pic" || n.type === "faceswap" || Logic.type(n.type).out !== "picture") return null;
        if (n.type === "tool" && ["camera", "depthmask", "depth", "canny", "pose", "normal", "silhouette"].includes(n.tool)) return null;
        const pic = this.flowStartPic(n);
        if (!pic) return null;
        return { type: "faceswap", faceback: true, label: "🙂 Original face back",
                 tip: "Put the face from the photo you started with back on this picture, by itself: lined up, colour-matched and blended in (no AI, no cables)" };
      },
      // 🖱 right-click a step → ＋ Then…: what to do with its picture next (added after it and cabled, even when it
      // already leads somewhere: a second branch)
      flowCtxThen(n) {
        if (!n || this.flow.running || Logic.type(n.type).out !== "picture" || (n.type === "pic" && !n.path)) return [];
        const list = [["expand", null, "↔ Expand canvas", "More picture around it, filled in to match (outpaint)"],
                      ["edit"], ["redraw"], ["tool", "enhance"], ["tool", "faces"], ["faceswap"], ["tool", "cutout"]];
        return [].concat((this.flowHandItem && this.flowHandItem(n)) || [], (this.flowFaceBackItem && this.flowFaceBackItem(n)) || [], list.map(([type, tool, label, tip]) => {
          const q = tool && (QUICK.find((x) => x.tool === tool) || TOOLS.find((x) => x.id === tool)), t = Logic.type(type);
          return { type, tool, label: label || (q ? `${q.icon} ${q.label}` : `${t.icon} ${t.label}`), tip: tip || (q ? q.tip || q.hint : t.tip) };
        }));
      },
      flowAddNext(n, it) {
        if (this.flow.running) return;
        const below = this.flow.nodes.filter((x) => Math.abs(x.x - (n.x + nodeW(n) + 110)) < 40 && Math.abs(x.y - n.y) < 200).length;
        const m = this.flowAdd(it.type, { x: n.x + nodeW(n) + 110, y: n.y + below * 330 }, false);
        if (it.tool) m.tool = it.tool;
        this.flow.links.push({ from: n.id, to: m.id });
        if (it.illusion) this.flowMakeIllusion(m);  // 🌀
        if (it.faceback) {  // 🙂 a Face swap step set up as Original face back: Photo blend, Face from the starting picture
          Object.assign(m, { faceback: true, swapModel: "blend", which: "all", facebackAmount: 1, thenHand: false });  // (the original: found by itself, no cable)
        }
        this.flowSave();
        return m;
      },
      // 🧭 the empty canvas's “Start from…”: a picture of yours, or words
      flowStartWith(kind) {
        if (this.flow.running) return;
        const n = this.flowAdd(kind === "words" ? "make" : "pic", { x: 30, y: 40 }, false);
        if (kind === "picture") this.$nextTick(() => this.flowPickPicture && this.flowPickPicture(n));
        else this.flow.msg = "✨ Write what to make in the step (or in Create), then ＋ what comes next, or ▶ Run chain.";
        return n;
      },
      // a 🧰 Tool step's list: a tool, or (Faces) the step turned into a 🔁 Face swap step, its cables kept
      flowToolPick(n, v) {
        if (v === "__swap" || v === "__blend") {
          Object.assign(n, { type: "faceswap", swapModel: v === "__blend" ? "blend" : "", which: "all", showOpts: false });
          this.flow.msg = "🔁 Now a Face swap step: cable the photo with the face into its Face (or pick it in Face from).";
        } else n.tool = v;
        this.flowSave();
      },
      flowToolInfo(id) { return TOOLS.find((t) => t.id === id) || { id, icon: "🧰", label: id, hint: "" }; },
      // the step a new "after the last picture" step goes after: the selected step (if it makes a picture), else the
      // end of the chain (a step making a picture whose Out goes nowhere; the latest one added)
      flowLastPicStep() {
        const sel = this.flow.nodes.find((x) => x.id === this.flow.sel);
        if (sel && Logic.type(sel.type).out === "picture" && sel.type !== "hand") return sel;
        const ends = this.flow.nodes.filter((x) => Logic.type(x.type).out === "picture" && x.type !== "pic" && !this.flow.links.some((l) => l.from === x.id));
        return ends[ends.length - 1] || this.flow.nodes.filter((x) => x.type === "pic").pop() || null;
      },
      // ✋ ＋ Touch up in PhotoCraft (Tools ▾, right-click, Next): a step after the last picture of the chain, with the
      // original photo found by itself; its ▶ (or ▶ Run chain) opens both in PhotoCraft and takes back what you save
      flowAddTouchUp(from) {
        this.flowUi.toolsMenu = false;
        const n = from || this.flowLastPicStep();
        if (!n) { this.flow.msg = "✋ Touch up: add a 🖼 Picture (or a step that makes one) first."; return null; }
        const pic = this.flowStartPic(n);
        const m = this.flowAddNext(n, { type: "hand" });
        m.handOriginal = !!pic;
        this.flow.sel = m.id;
        const ed = this.editorName ? this.editorName() : "PhotoCraft";
        this.flow.msg = `✋ Added after “${this.flowTitle(n)}”${pic ? ", with your original photo attached" : ""}. Press its ▶ (or ▶ Run chain): ${ed} opens${pic ? " with the picture and the original side by side" : ""}; save (⌘S) there and the picture comes back into the chain.`;
        this.flowSave();
        return m;
      },
      // ✋ Tools ▾ → Touch up: the chain's last picture (or the selected step's) and the original straight into
      // PhotoCraft; what's saved there becomes that step's picture. No picture made yet: a ✋ step to do it on the run
      flowTouchUpLast() {
        this.flowUi.toolsMenu = false;
        const n = this.flowLastPicStep();
        if (n && n.result && n.type !== "pic") {
          this.flowEditOut(n, true);
          const ed = this.editorName ? this.editorName() : "PhotoCraft";
          this.flow.msg = `✋ “${this.flowTitle(n)}” and your original are open in ${ed}: fix it, save (⌘S), and it comes back as that step's picture.`;
          return n;
        }
        return this.flowAddTouchUp(n);
      },
      flowAddTool(tool) {  // ＋ 🙂 Face fix / ＋ ⬆ Upscale on the bar, and ＋ 🧰 Tools ▾
        this.flowUi.toolsMenu = false;
        const n = this.flowAdd("tool");
        n.tool = tool;
        this.flowSave();
        return n;
      },
      // 🖼 a step's picture on the canvas: its 384-px Library thumbnail when there is one (a full-size 1536 px picture
      // per step made the canvas slow to open on 8 GB Macs), else the file; click still opens it full size
      flowPic(path) {
        if (!path) return "";
        const t = this.flowThumbs[path];
        if (t === undefined) this.flowThumbAsk(path);
        return this.fileUrl(t || path);
      },
      // 🔍 a step's picture shown bigger than the small library preview (384 px) would fill (a wide or stretched step,
      // zoomed in, a Retina screen): the full-size file, so it isn't drawn blurry from the preview
      // 🙂 Select → a part of every face (Face / Eyes / Mouth / Nose exactly, from the face points; Head + hair an oval):
      // the selection as a picture-sized mask, as a painted one
      async flowFaceFind(path, part) {  // (the faces' boxes, and their exact parts unless Head + hair)
        const r = await call("faceswap_faces", { path, init_image: path });
        const boxes = ((r && r.faces) || []).map((f) => f.box);
        if (!boxes.length || part === "head") return { boxes, parts: [] };
        const o = await call("face_outlines", { path, boxes }).catch(() => null);
        return { boxes, parts: (o && o.faces) || [] };
      },
      async flowFaceMask(path, part) {
        const { boxes, parts } = await this.flowFaceFind(path, part);
        if (!boxes.length) throw new Error("🎯 No face was found in the picture: paint it with 🖌 instead");
        const [W, H] = await this.flowDims(path);
        const cv = document.createElement("canvas");
        cv.width = W; cv.height = H;
        const ctx = cv.getContext("2d");
        ctx.fillStyle = "rgba(255, 64, 129, 1)";
        const fill = (pts) => { ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y))); ctx.closePath(); ctx.fill(); };
        const was = [this.selFaces, this.selFacePart];
        try {
          this.selFaces = { for: path, boxes, parts };
          this.selFacePart = part;
          const els = this.selFaceEllipses(W, H);
          els.forEach((e, i) => {
            const polys = this.selFacePolys(i, W, H);
            if (polys) polys.forEach(fill);
            else fill(Array.from({ length: 48 }, (_, k) => ({ x: e.cx + e.rx * Math.cos(k / 48 * Math.PI * 2), y: e.cy + e.ry * Math.sin(k / 48 * Math.PI * 2) })));
          });
        } finally { [this.selFaces, this.selFacePart] = was; }
        return cv.toDataURL("image/png");
      },
      // 📚 the templates shown, under headings for a big kind (no search): [{ h, items }]; one group without a heading else
      flowTplGrouped() {
        const shown = this.flowTplShown();
        const cat = { expand: "bigger", layers: "mockup" }[this.flow.tplCat] || this.flow.tplCat;
        const groups = !(this.flowUi.tplQ || "").trim() && TPL_GROUPS[cat];
        if (!groups) return [{ h: "", items: shown }];
        const placed = new Set(), out = [];
        for (const [h, ids] of groups) {
          const items = ids.map((id) => shown.find((t) => t.id === id)).filter(Boolean);
          items.forEach((t) => placed.add(t.id));
          if (items.length) out.push({ h, items });
        }
        const rest = shown.filter((t) => !placed.has(t.id));
        if (rest.length) out.push({ h: "More", items: rest });
        return out;
      },
      flowTplCount(id) { return id === "mine" ? (this.flow.mine || []).length : id === "bymodel" ? 0 : TEMPLATES.filter((x) => (x.cat || "make") === id).length; },
      flowPicSharp(n, path) {
        if (!path) return "";
        const shown = this.flowNodeW(n) * (Number(this.flow.zoom) || 1) * (window.devicePixelRatio || 1);
        return shown > 300 ? this.fileUrl(path) : this.flowPic(path);
      },
      flowThumbAsk(path) {  // (no state change while drawing: asked once, answered together a moment later)
        this._thumbAsked = this._thumbAsked || new Set();
        if (this._thumbAsked.has(path)) return;
        this._thumbAsked.add(path);
        (this._thumbWant = this._thumbWant || new Set()).add(path);
        clearTimeout(this._thumbTimer);
        this._thumbTimer = setTimeout(async () => {
          const want = [...this._thumbWant];
          this._thumbWant.clear();
          try {
            const got = await call("thumbs_for_paths", { paths: want });
            for (const p of want) this.flowThumbs[p] = (got && got[p]) || null;
          } catch { /* (the full-size file stays) */ }
        }, 50);
      },
      // 🎛 the samplers a step's model offers (list_samplers, kept per model type): a Make, Redraw or Edit step can
      // use another sampler, as Create can. Empty: the model's own.
      flowSamplers(n) {
        const guess = (id) => {  // (an edit model not in the list yet: its type from its id)
          const f = /^flux2_/.test(id) ? "flux2" : /^qwen21_/.test(id) ? "qwen21" : /^zimage/.test(id) ? "zimage" : "";
          return f ? { id, family: f, engine: "mlx" } : null;
        };
        const m = (this.models || []).find((x) => x.id === n.model) || (["edit", "style"].includes(n.type) ? guess(n.model || "") : this.currentModel);
        if (!m || m.id === "h3_image") return [];
        const key = `${m.family || ""}|${m.engine || ""}`;
        const got = this.flowSamplerCache[key];
        if (got === undefined && !(this._samplerAsk = this._samplerAsk || new Set()).has(key)) {
          this._samplerAsk.add(key);
          call("list_samplers", { family: m.family || "", engine: m.engine || "" })
            .then((list) => { this.flowSamplerCache[key] = Array.isArray(list) ? list : []; })
            .catch(() => { this.flowSamplerCache[key] = []; });
        }
        return got || [];
      },
      flowSave() {
        const nodes = this.flow.nodes.map(({ rec, status, enhancing, _enhTo, ...n }) => n);
        try { localStorage.setItem(KEY, JSON.stringify({ nodes, links: this.flow.links, next: this.flow.next, zoom: this.flow.zoom, reuse: this.flow.reuse, full: this.flow.full, vars: this.flow.vars, varHow: this.flow.varHow })); } catch { /* full */ }
      },
      // 📁 My looks: your own menu of saved prompts, in categories you make (Fashion › Streetwear, Art › Realism…).
      // Picking one puts its words in the step you've selected (an ✏️ Edit, ✨ Make, 🔄 Redraw…), or adds an ✏️ Edit with
      // words step after the last one. Kept on this Mac (flow.looks: [{name, items: [{name, prompt}]}]).
      flowLooksSave() { try { localStorage.setItem("protoart.flowLooks", JSON.stringify(this.flowLooks)); } catch { /* (full or off) */ } },
      flowLookCatAdd() {
        const name = (this.flowUi.lookNew || "").trim();
        if (!name) return;
        if (!this.flowLooks.some((c) => c.name.toLowerCase() === name.toLowerCase())) this.flowLooks.push({ name, items: [] });
        this.flowUi.lookCat = name;
        this.flowUi.lookNew = "";
        this.flowLooksSave();
      },
      flowLookCatRename(c) {
        const name = (window.prompt ? window.prompt("New name for this category", c.name) : c.name) || "";
        if (name.trim()) { c.name = name.trim(); this.flowUi.lookCat = c.name; this.flowLooksSave(); }
      },
      flowLookCatRemove(c) {
        if (c.items.length && window.confirm && !window.confirm(`Delete “${c.name}” and its ${c.items.length} look${c.items.length === 1 ? "" : "s"}?`)) return;
        this.flowLooks = this.flowLooks.filter((x) => x !== c);
        this.flowUi.lookCat = (this.flowLooks[0] || {}).name || "";
        this.flowLooksSave();
      },
      flowLookAdd(c) {  // ＋ a look: its name and words (the selected step's words, if you leave the words empty)
        const ui = this.flowUi, sel = this.flow.nodes.find((x) => x.id === this.flow.sel);
        const prompt = (ui.lookPrompt || "").trim() || ((sel && sel.prompt) || "").trim();
        const name = (ui.lookName || "").trim() || prompt.split(/[,.\n]/)[0].slice(0, 32);
        if (!prompt) { this.flow.msg = "📁 Write the look's words (or select a step with words in it) first."; return; }
        c.items.push({ name, prompt });
        ui.lookName = ""; ui.lookPrompt = "";
        this.flowLooksSave();
        this.flow.msg = `📁 “${name}” saved in ${c.name}.`;
      },
      flowLookRemove(c, it) { c.items = c.items.filter((x) => x !== it); this.flowLooksSave(); },
      flowLookUse(it) {
        const sel = this.flow.nodes.find((x) => x.id === this.flow.sel);
        const takes = (n) => n && ["make", "redraw", "edit", "style", "hires", "relight"].includes(n.type);
        let n = takes(sel) ? sel : null;
        if (!n) n = this.flowAdd("edit");  // (after the last step, cabled to it)
        n.prompt = it.prompt;
        this.flow.sel = n.id;
        this.flowUi.looks = false;
        this.flowSave();
        this.flow.msg = `📁 “${it.name}” is now the words of the ${this.flowTitle(n)} step.`;
      },
      flowAdd(type, at, autoLink = true) {
        if (type === "hand" && !at && autoLink) return this.flowAddTouchUp();  // ✋ after the last picture, the original attached
        const id = "n" + this.flow.next++;
        const last = this.flow.nodes[this.flow.nodes.length - 1];
        const pos = at || (last ? { x: last.x + nodeW(last) + 110, y: last.y } : { x: 30, y: 30 });
        if (pos.x > 1500) { pos.x = 30; pos.y += 320; }
        const n = { id, type, x: pos.x, y: pos.y, ...Mixin.nodeDefaults() };
        if (type === "facedetail") n.strength = 0.4;
        if (type === "handfix") n.strength = 0.5;  // (a bad hand needs drawing again, not a touch-up: the hand-fix guides use 0.5)
        if (["make", "redraw", "edit", "style", "hires", "facedetail", "handfix"].includes(type)) n.model = (this.flowModels(type)[0] || {}).id || "";
        this.flow.nodes.push(n);
        if (autoLink && last && Logic.type(type).in === true && !Logic.canLink(this.flow.nodes, this.flow.links, last.id, id))
          this.flow.links.push({ from: last.id, to: id });  // a new step is cabled after the last one
        this.flow.sel = id;
        this.flowSave();
        return n;
      },
      flowRemove(n) {
        this.flow.nodes = this.flow.nodes.filter((x) => x.id !== n.id);
        this.flow.links = this.flow.links.filter((l) => l.from !== n.id && l.to !== n.id);
        this.flowSave();
      },
      flowClear() {
        if (this.flow.running) return;
        Object.assign(this.flow, { nodes: [], links: [], msg: "" });
        this.flowSave();
      },
      async flowClearAsk() {  // 🗑 on the toolbar: one click from ▶ Run chain, so it asks first
        if (this.flow.running || !this.flow.nodes.length) return;
        if (!(await this.confirmAsk("Clear the canvas?", "Every step comes off the canvas. Chains you saved stay in 📚 Templates → ⭐ My chains, and your pictures stay in the Library.", "Clear"))) return;
        this.flowClear();
      },
      flowExample() { this.flowTemplate("example"); },
      // 📚 a ready-made chain (TEMPLATES): its steps with the best-fitting models of yours, laid out and cabled
      // add = true: put it under what's on the canvas instead of replacing it (to cable two templates together)
      flowTemplate(id, add = this.flow.tplAdd) {
        const t = TEMPLATES.find((x) => x.id === id);
        if (!t || this.flow.running) return;
        const keep = add && this.flow.nodes.length > 0;
        // 🔗 ＋ added to the canvas: its first 🖼 Picture can be the last picture of the chain already there (the step
        // whose Out goes nowhere, furthest right)
        const ends = keep ? this.flow.nodes.filter((x) => !x.off && Logic.type(x.type).out === "picture" && !this.flow.links.some((l) => l.from === x.id)) : [];
        const tail = this.flow.tplJoin === true ? ends.sort((a, b) => b.x - a.x || b.y - a.y)[0] : null;
        const top = keep ? this.flowCanvasBottom() + 40 : 0;
        if (keep) Object.assign(this.flow, { msg: "", tpl: false });
        else Object.assign(this.flow, { nodes: [], links: [], msg: "", tpl: false });
        const made = t.steps.map((st, i) => {
          const [col, row] = st.at || [i, 0];
          const n = this.flowAdd(st.type, { x: 30 + col * (NODE_W + 110), y: top + 40 + row * 330 }, false);
          const { prefer, at, ...set } = st;
          Object.assign(n, set);
          if (n.recipe && !(n.prompt || "").trim()) n.prompt = (this.flowRecipe(n) || {}).prompt || "";  // its tested wording
          if (n.recipe && Number(n.pics) >= 2) this.flowSyncExtraLine(n);  // (and the line naming the extra photos)
          if (prefer && ["make", "redraw", "edit", "style", "hires", "facedetail", "handfix"].includes(st.type)) {
            const m = this.flowPreferred(st.type, prefer);
            n.model = m ? m.id : "";
          }
          return n;
        });
        const firstPic = tail ? t.steps.findIndex((st) => st.type === "pic") : -1;
        for (const [a, b, port] of t.links) {
          const from = a === firstPic ? tail.id : made[a].id;
          this.flow.links.push({ from, to: made[b].id, ...(port ? { port } : {}) });
        }
        if (firstPic >= 0) this.flow.nodes = this.flow.nodes.filter((x) => x.id !== made[firstPic].id);
        this.flowSave();
        if (this.$nextTick) this.$nextTick(() => this.flowUnstack(made.map((n) => n.id)));  // (a tall step no longer hides the one under it)
        const needPic = made.some((n, i) => n.type === "pic" && i !== firstPic);
        if (keep && firstPic >= 0) { this.flow.msg = `📚 ${t.label} added: it starts from the last picture of your chain (${this.flowTitle(tail)}).` + (needPic ? " Choose the other pictures in its 🖼 steps." : ""); return; }
        if (keep) { this.flow.msg = `📚 ${t.label} added under your chain: cable a step's Out into one of its steps to join them (or take out the steps you don't need).`; return; }
        this.flow.msg = `📚 ${t.label}: ${t.tip}. ` + (needPic ? "Choose your picture in the 🖼 step, " : "Write what to make in Make (or leave it empty to use Create's prompt), ") + "then ▶ Run chain.";
      },
      flowSelect(id, ev) {
        if (ev && (ev.shiftKey || ev.metaKey || ev.ctrlKey)) return;  // (⇧/⌘-click: flowDragNode added or took it out)
        this.flow.sel = id;
        if (!this.flowUi.picked.includes(id)) this.flowUi.picked = [];  // (a step outside the group: just that one)
      },
      flowPicked(id) { return this.flowUi.picked.includes(id); },
      flowColor(n, id, after = false) {  // 🎨 a step's colour (and, with `after`, every step its Out leads to)
        const ids = after ? Logic.downstream(n.id, this.flow.links) : new Set([n.id]);
        for (const x of this.flow.nodes) if (ids.has(x.id)) x.color = id;
        this.flowSave();
      },
      flowColorHex(n) { return Logic.colorHex(n.color); },
      flowCompare(n, whole = false) {  // ⇆ Before / after: what came into the step (or the chain's start) and its result
        const before = whole ? Logic.chainStart(n.id, this.flow.nodes, this.flow.links) : n.before;
        if (!before || !n.result || before === n.result)
          return (this.flow.msg = "⇆ Nothing to compare yet: run the chain first (this step's picture and what came into it are compared)");
        this.flowUi.cmp = { a: before, b: n.result, x: 50, z: 1, tx: 0, ty: 0, title: (whole ? "The whole chain up to " : "") + this.flowTitle(n) };
      },
      flowCompareChain() {  // ⇆ the toolbar's: the selected step, else the last one with a picture
        const sel = this.flow.nodes.find((x) => x.id === this.flow.sel && x.result && x.type !== "pic");
        const last = [...this.flow.nodes].reverse().find((x) => x.result && x.type !== "pic");
        const n = sel || last;
        if (!n) return (this.flow.msg = "⇆ Run the chain first: then Before / after shows where it started and where it ended");
        this.flowCompare(n, true);
      },
      // ⇆ Before / after: drag to move the divider; the mouse wheel (or a trackpad pinch) zooms in around the pointer, and
      // zoomed in, dragging the picture moves it (the divider by its handle, or the slider). Double-click: back to fit.
      flowCmpDrag(e) {
        const c = this.flowUi.cmp, box = e.currentTarget.getBoundingClientRect();
        const lineX = box.left + (c.x / 100) * box.width;
        const pan = (c.z || 1) > 1.001 && Math.abs(e.clientX - lineX) > 18 && e.button !== 2;
        let last = { x: e.clientX, y: e.clientY };
        const set = (ev) => {
          if (pan) {
            this.flowCmpPan(c, box, c.tx + ev.clientX - last.x, c.ty + ev.clientY - last.y);
            last = { x: ev.clientX, y: ev.clientY };
          } else {
            c.x = Math.max(0, Math.min(100, ((ev.clientX - box.left) / box.width) * 100));
          }
        };
        if (!pan) set(e);
        this.flowUi.cmpPanning = pan;
        const move = (ev) => set(ev), up = () => {
          this.flowUi.cmpPanning = false;
          window.removeEventListener("pointermove", move);
          window.removeEventListener("pointerup", up);
        };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      flowCmpPan(c, box, tx, ty) {  // keep the zoomed picture covering the frame
        const z = c.z || 1;
        c.tx = Math.min(0, Math.max(box.width * (1 - z), tx));
        c.ty = Math.min(0, Math.max(box.height * (1 - z), ty));
      },
      flowCmpWheel(e) {
        const c = this.flowUi.cmp;
        if (!c) return;
        const box = e.currentTarget.getBoundingClientRect();
        const old = c.z || 1, z = Math.max(1, Math.min(16, old * Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0018))));
        const px = e.clientX - box.left, py = e.clientY - box.top;  // the point under the pointer stays put
        c.z = z;
        this.flowCmpPan(c, box, px - (px - (c.tx || 0)) * (z / old), py - (py - (c.ty || 0)) * (z / old));
      },
      flowCmpZoom(f) {  // the − / + buttons: around the middle
        const c = this.flowUi.cmp, el = document.querySelector(".flow-cmp-box");
        if (!c || !el) return;
        const r = el.getBoundingClientRect();
        this.flowCmpWheel({ currentTarget: el, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, deltaY: -Math.log(f) / 0.0018, ctrlKey: false });
      },
      flowCmpFit() { const c = this.flowUi.cmp; if (c) Object.assign(c, { z: 1, tx: 0, ty: 0 }); },
      flowCmpXform() { const c = this.flowUi.cmp || {}; return { transform: `translate(${c.tx || 0}px, ${c.ty || 0}px) scale(${c.z || 1})` }; },
      // ⓘ things worth knowing that don't stop the run: a LoRA made for another kind of model, a model this Mac's memory
      // can't hold, a guide or reference a newer model ignores, a recipe's LoRA still to download, a step left unconnected
      flowNotes(n) {
        if (n.bypass) return [];
        const out = [], m = this.models.find((x) => x.id === n.model);
        if (m && this.ramBlocked && this.ramBlocked(m))
          out.push(`${m.label} needs ${this.needRamText ? this.needRamText(m) : (m.min_ram_gb || "more") + " GB RAM"} and this Mac has ${this.sys?.ram_gb || "less"} GB: it will most likely stop while loading. Pick another model for this step (Settings → Load anyway to try it regardless)`);
        if (m && (n.loras || []).length) {
          for (const l of n.loras) {
            const row = (this.loras || []).find((x) => x.name === l.name);
            if (!row) out.push(`LoRA “${l.name}” isn't on this Mac any more`);
            else if (row.family && row.family !== "unknown" && m.family && row.family !== m.family)
              out.push(`LoRA “${l.name}” was made for ${this.familyName ? this.familyName(row.family) : row.family}, not ${m.label}: it may not work, or be refused`);
          }
        }
        if (m && (n.guideOn || (n.refOn && !(m.family === "flux" && n.type === "make"))) && !Logic.isSD(m)) out.push(`The ${n.guideOn ? "guide (ControlNet)" : "reference (IP-Adapter)"} works only with SD 1.5 / SDXL: ${m.label} leaves it out`);
        if (n.type === "edit" && n.recipe) {
          const r = this.flowRecipe(n);
          if (r && r.files && !this.flowRecipeLora(n)) out.push(`${r.label}'s LoRA isn't downloaded yet: press ⤓ Download in the step (or it's fetched when the chain runs)`);
        }
        const hasIn = this.flow.links.some((l) => l.to === n.id), hasOut = this.flow.links.some((l) => l.from === n.id);
        if (!hasIn && !hasOut && this.flow.nodes.length > 1 && n.type !== "prompts") out.push("Not cabled to any other step: it runs on its own");
        return out;
      },
      flowIssues() {  // every ⚠ (stops the run) and ⓘ (worth knowing), for the bar over the canvas
        const list = [];
        for (const n of this.flow.nodes) {
          const p = this.flowProblem(n);
          if (p) list.push({ id: n.id, level: "bad", text: p, title: this.flowTitle(n) });
          for (const t of this.flowNotes(n)) list.push({ id: n.id, level: "note", text: t, title: this.flowTitle(n) });
        }
        return list;
      },
      // 👉 the one thing to do next: the first ⚠ in run order, with a button that does it (choose the picture, open the
      // Models tab, or go to the step and its box), else ✓ ready
      flowTodo() {
        if (!this.flow.nodes.length) return null;
        const bad = this.flowIssues().filter((x) => x.level === "bad");
        if (!bad.length) return { ready: true };
        const order = Logic.order(this.flow.nodes, this.flow.links).map((n) => n.id);
        bad.sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id));
        const it = bad[0], n = this.flow.nodes.find((x) => x.id === it.id);
        return { ...it, num: order.indexOf(it.id) + 1, more: new Set(bad.map((x) => x.id)).size - 1, fix: this.flowFixKind(n, it.text) };
      },
      flowFixKind(n, text) {  // what the 👉 button does for this ⚠, and its label
        if (!n) return null;
        if (n.type === "pic" && /^Choose a picture/.test(text)) return { act: "pick", label: "🖼 Choose a picture…" };
        if (/Models tab|download|Models →/i.test(text)) return { act: "models", label: "📦 Open Models" };
        if (/^(Write|Say|Describe)/.test(text)) return { act: "type", label: "✏️ Write it" };
        return { act: "go", label: "Show me" };
      },
      flowFix(it) {
        const n = it && this.flow.nodes.find((x) => x.id === it.id);
        if (!n) return;
        const f = this.flowFixKind(n, it.text) || { act: "go" };
        if (f.act === "pick") return this.flowPickPicture(n);
        if (f.act === "models") { this.tab = "models"; return; }
        this.flowFocus(n.id);
        if (f.act === "type") this.$nextTick(() => {
          const el = document.querySelector(`[data-flow-node="${n.id}"] textarea`);
          if (el) setTimeout(() => el.focus({ preventScroll: true }), 350);
        });
      },
      // ✨ Enhance a step's words with the prompt enhancer (as in Create), written for the step's own model: an instruction
      // for Edit with words, tags for SD 1.5 / SDXL, sentences for the others. Empty words: Create's prompt is the start.
      // Pressed again on its own answer: another take on your words
      // 📐 a Make step's own size: a shape and how big (n.size = {shape: "2:3", side: 1024}); none = Create's size
      FLOW_MAKE_SIDES() { return [["S", 768], ["M", 1024], ["L", 1280], ["XL", 1536]]; },
      flowMakeSize(n) {
        const z = n && n.size;
        if (!z || !z.shape) return null;
        if (z.shape === "custom") {  // ✏️ typed in: any size, rounded to 16 (what the models take), 256…4096
          const r16 = (v) => Math.max(256, Math.min(4096, Math.round((Number(v) || 1024) / 16) * 16));
          return { w: r16(z.w), h: r16(z.h), custom: true };
        }
        const sh = (this.sizeShapes || []).find((x) => x.label === z.shape);
        if (!sh || !this.sizeForShape) return null;
        const m = this.models && this.models.find((x) => x.id === n.model);
        // (SD 1.5 was trained at 512: its S / M / L / XL are 512 / 640 / 768 / 896)
        const sd15 = m && m.family === "sd15", side = (Number(z.side) || 1024) * (sd15 ? 0.625 : 1) + (sd15 && Number(z.side) === 1536 ? -64 : 0);
        return this.sizeForShape(sh.r, side, true);
      },
      flowMakeSizeSet(n, shape, side) {
        if (!shape) n.size = null;
        else if (shape === "custom") {  // starts from the size it was making (its shape's, or Create's)
          const was = this.flowMakeSize(n) || { w: (this.form && this.form.width) || 1024, h: (this.form && this.form.height) || 1024 };
          n.size = { shape: "custom", w: was.w, h: was.h };
        }
        else n.size = { shape, side: Number(side) || (n.size && n.size.side) || 1024 };
        this.flowSave();
      },
      flowMakeSizeCustom(n, k, v) {  // ✏️ the width or height typed in
        if (!n.size || n.size.shape !== "custom") return;
        n.size = { ...n.size, [k]: Math.max(256, Math.min(4096, Math.round((Number(v) || 0) / 16) * 16 || 1024)) };
        this.flowSave();
      },
      flowMakeSizeTurn(n) {  // ⇄ portrait ↔ landscape
        const z = n.size;
        if (!z || !z.shape) return;
        if (z.shape === "custom") { n.size = { ...z, w: z.h, h: z.w }; this.flowSave(); return; }
        const [a, b] = z.shape.split(":");
        const t = b + ":" + a;
        if ((this.sizeShapes || []).some((x) => x.label === t)) this.flowMakeSizeSet(n, t, z.side);
      },
      async flowEnhance(n) {
        const m = this.models.find((x) => x.id === n.model);
        const mine = (n.prompt || "").trim() || (this.form.prompt || "").trim();
        if (!mine || n.enhancing) return;
        const again = n.promptUndo != null && n._enhTo === n.prompt;
        n.enhancing = true;
        try {
          const res = await this.runJob("enhance_prompt", { prompt: again ? n.promptUndo : mine, width: this.form.width, height: this.form.height,
            model: n.model || this.form.model, family: n.type === "edit" ? "edit" : (m && m.family) || this.family, writer: this.enhanceWriter });
          if (res && res.prompt) {
            if (!again) n.promptUndo = n.prompt || "";
            n.prompt = res.prompt;
            n._enhTo = res.prompt;
            this.flowSave();
            this.flow.msg = `✨ ${this.flowTitle(n)}: ${n.type === "edit" ? "instruction made clearer" : again ? "another take on your words" : "words enhanced"} (↩ undo puts yours back)`;
          }
        } finally { n.enhancing = false; }
      },
      flowTplShown() {  // 📚 the templates of the kind picked, or with 🔍 words: every template whose name or tip has them all
        const q = (this.flowUi.tplQ || "").toLowerCase().split(/\s+/).filter(Boolean);
        if (!q.length && this.flow.tplCat === "bymodel") return TEMPLATES.filter((x) => Logic.tplModels(x).includes(this.flowUi.tplModel || "klein"));
        const cat = { expand: "bigger", layers: "mockup" }[this.flow.tplCat] || this.flow.tplCat;  // (the old kinds, merged)
        if (!q.length) return TEMPLATES.filter((x) => (x.cat || "make") === cat);
        return TEMPLATES.filter((x) => { const hay = (x.label + " " + x.tip).toLowerCase(); return q.every((w) => hay.includes(w)); });
      },
      flowTplModelHave(mid) {  // 🧠 is a model of that kind on this Mac (for the By model buttons)
        const t = TPL_MODELS.find((x) => x.id === mid);
        if (!t || !t.test) return true;
        return (this.models || []).some((m) => (t.test.test(m.id) || t.test.test(m.family || "")) && (!this.isInstalled || this.isInstalled(m)));
      },
      // 📌 Saved depth maps: kept like presets (backend depth_library: ≤ 768 px greyscale PNGs named "…_depth.png", so a
      // guide takes them as maps already made)
      async flowDepthLoad() {
        const r = await call("depth_saved_list").catch((e) => { this.flow.msg = "📌 " + e.message; return null; });
        this.flowUi.depthMaps = (r && r.maps) || [];
        this.flowUi.depthFolder = (r && r.folder) || "";
      },
      async flowDepthLibOpen(n) {  // 📌 the library panel: for a Picture step (click one to use it), or to manage it
        this.flowUi.depthPick = n ? n.id : null;
        this.flowUi.depthDel = "";
        await this.flowDepthLoad();
        this.flowUi.depthLib = true;
      },
      flowDepthPickOpen(n) { return this.flowDepthLibOpen(n); },
      flowDepthUse(n, d) {
        if (!n) return;
        n.path = d.path;
        if (!n.name) n.name = d.name;
        Object.assign(this.flowUi, { depthPick: null, depthLib: false });
        this.flowSave();
        this.flow.msg = `📌 ${d.name}: cable it into a step's 🦴 guide (Make with a depth ControlNet), or into ✏️ Edit with words (“Image 1 is a depth map…”)`;
      },
      // 🎚 Adjust a depth map, live as the sliders move (on the app's side, at ≤ 768 px): Far cut-off (farther turns
      // black), Near white (levels), Depth contrast (a curve), Smooth (blur), Invert; 💾 saves it into the library as the
      // working map (the sliders start again from it; a Picture step or the depth step it came from uses it)
      flowDepthEdit(path, name, n = null) {
        if (!path) return;
        this.flowUi.dEdit = { src: path, name: name || "depth map", far: 0, near: 1, gamma: 1, blur: 0, invert: false,
                              saveAs: (name || "depth map") + " adjusted", node: n ? n.id : (this.flowUi.depthPick || null) };
        this.flowUi.depthLib = true;
        this._dImg = null;
        const img = new Image();
        img.onload = () => { this._dImg = img; this.$nextTick(() => this.flowDepthDraw()); };
        img.src = this.fileUrl(path);
      },
      flowDepthEditReset() { Object.assign(this.flowUi.dEdit, { far: 0, near: 1, gamma: 1, blur: 0, invert: false }); this.flowDepthDraw(); },
      flowDepthDraw() {
        const e = this.flowUi.dEdit, img = this._dImg, cv = this.$refs.depthEdit;
        if (!e || !img || !cv) return;
        const k = Math.min(1, 768 / Math.max(img.naturalWidth, img.naturalHeight));
        cv.width = Math.max(1, Math.round(img.naturalWidth * k)); cv.height = Math.max(1, Math.round(img.naturalHeight * k));
        const ctx = cv.getContext("2d", { willReadFrequently: true });
        ctx.filter = e.blur ? `blur(${e.blur}px)` : "none";
        ctx.drawImage(img, 0, 0, cv.width, cv.height);
        ctx.filter = "none";
        const id = ctx.getImageData(0, 0, cv.width, cv.height), d = id.data;
        const lut = new Uint8ClampedArray(256), far = +e.far, near = Math.max(far + 0.01, +e.near), g = 1 / Math.max(0.05, +e.gamma);
        for (let i = 0; i < 256; i++) {
          const v = i / 255;
          let o = v <= far ? 0 : Math.min(1, (v - far) / (near - far));
          o = Math.pow(o, g);
          lut[i] = Math.round((e.invert ? 1 - o : o) * 255);
        }
        for (let i = 0; i < d.length; i += 4) {
          const v = lut[Math.round(d[i] * 0.299 + d[i + 1] * 0.587 + d[i + 2] * 0.114)];
          d[i] = d[i + 1] = d[i + 2] = v;
        }
        ctx.putImageData(id, 0, 0);
      },
      async flowDepthEditSave() {
        const e = this.flowUi.dEdit, cv = this.$refs.depthEdit;
        if (!e || !cv || !e.saveAs.trim()) return;
        const r = await call("depth_save", { data: cv.toDataURL("image/png"), name: e.saveAs.trim() }).catch((err) => { this.flow.msg = "📌 " + err.message; return null; });
        if (!r) return;
        const n = e.node && this.flow.nodes.find((x) => x.id === e.node);
        if (n && n.type === "pic") n.path = r.path;
        else if (n && n.type === "tool") n.override = r.path;  // the depth step hands this one on (↺ use the made one)
        this.flowSave();
        await this.flowDepthLoad();
        this.flow.msg = `📌 Saved “${r.name}” as the working map` + (n ? ` (used by ${this.flowTitle(n)})` : "") + ": adjust it further, or close";
        this.flowDepthEdit(r.path, r.name, n);  // the sliders start again from the saved one
      },
      async flowDepthImport(e) {  // ＋ Import depth maps… (several at once): kept as small greyscale copies, named after their files
        const files = [...((e.target && e.target.files) || [])];
        e.target.value = "";
        let ok = 0;
        for (const file of files) {
          const p = window.bee.pathForFile(file);
          const name = String(file.name || "depth map").replace(/\.[^.]+$/, "").replace(/[_-]depth$/i, "");
          const r = await call("depth_save", { path: p, name }).catch((err) => { this.flow.msg = `📌 ${file.name}: ${err.message}`; return null; });
          if (r) ok++;
        }
        await this.flowDepthLoad();
        if (ok) this.flow.msg = `📌 ${ok} depth map${ok === 1 ? "" : "s"} added to the library`;
      },
      async flowDepthSave(n) {
        const s = this.flowUi.depthSave;
        if (!s || !s.name.trim() || !n.result) return;
        const r = await call("depth_save", { path: n.result, name: s.name.trim() }).catch((e) => { this.flow.msg = "📌 " + e.message; return null; });
        if (!r) return;
        this.flowUi.depthSave = null;
        this.flow.msg = `📌 Saved “${r.name}” (${r.width} × ${r.height}): a 🖼 Picture step → 📌 Saved depth map… brings it back`;
      },
      async flowDepthDelete(d) {  // ✕ then “Delete?”: the library's copy is deleted (your own file, if imported, stays)
        if (this.flowUi.depthDel !== d.path) { this.flowUi.depthDel = d.path; return; }
        this.flowUi.depthDel = "";
        await call("depth_saved_delete", { name: d.name }).catch(() => null);
        this.flowUi.depthMaps = this.flowUi.depthMaps.filter((x) => x.path !== d.path);
      },
      // 💾 Edit presets in a ✏️ Edit with words step (the same list as Image to image's)
      flowEditPresetApply(n, name) {
        const p = this.editPresetGet && this.editPresetGet(name);
        if (!p) return;
        const s = p.settings || {};
        if (s.edit_model && this.flowModels("edit", s.edit_model).some((m) => m.id === s.edit_model)) n.model = s.edit_model;
        n.recipe = s.recipe || "";
        if (typeof s.prompt === "string") n.prompt = s.prompt;
        n.loras = JSON.parse(JSON.stringify(s.loras || []));
        if (s.face_refs != null) n.faceRefs = !!s.face_refs;
        this.flowSave();
        const miss = this.editPresetMissing ? this.editPresetMissing(s) : [];
        this.flow.msg = miss.length ? `💾 “${name}” put in ${this.flowTitle(n)}, but these LoRAs aren't on this Mac: ${miss.join(", ")}` : `💾 “${name}” put in ${this.flowTitle(n)}`;
      },
      async flowEditPresetDelete(name) {  // 🗑 from a Chain step (the same list as Image to image's)
        if (!name || !this.editPresetDelete) return;
        await this.editPresetDelete(name);
        this.flowUi.editDelAsk = "";
        if (!(this.editPresets || []).length) this.flowUi.editDel = null;
        this.flow.msg = `🗑 Edit preset “${name}” deleted.`;
      },
      async flowEditPresetSave(n) {
        const name = (this.flowUi.editSaveName || "").trim();
        if (!name) return;
        const settings = { edit_model: n.model || "", recipe: n.recipe || "", prompt: n.prompt || "", loras: n.loras || [], face_refs: n.faceRefs !== false };
        const r = await call("edit_presets_save", { name, settings }).catch((e) => { this.flow.msg = "💾 " + e.message; return null; });
        if (!r) return;
        this.editPresets = r;
        this.flowUi.editSave = null;
        this.flow.msg = `💾 Saved edit preset “${name}” (in Image to image too)`;
      },
      // ✏️ a step's picture edited in PhotoCraft (alone, or with the chain's original): when the edit is saved there it
      // comes back as this step's picture, and the steps after it use it (↺ use the made one goes back)
      flowEditOut(n, withOriginal = false) {
        if (!n || !n.result) return;
        const rec = n.rec && n.rec.id != null ? n.rec : { path: n.result };
        this._flowEditing = { ...(this._flowEditing || {}), [n.id]: { id: rec.id, path: n.result } };
        if (!withOriginal) return this.editIn(rec);
        const start = (this.flowOriginalOf ? this.flowOriginalOf(n) : Logic.chainStart(n.id, this.flow.nodes, this.flow.links)) || n.before || "";
        return this.editWithOriginal(rec, start);
      },
      // ✋ the original to open beside a step's picture: the picture cabled into its "original" input (a ✋ Touch up
      // step), else the photo the chain started from. given: the cabled picture's path when the chain is running
      flowFaceFromLabel(n) {  // ✋ what opens beside it, in words
        const l = this.flow.links.find((x) => x.to === n.id && x.port === "original");
        const from = l && this.flow.nodes.find((x) => x.id === l.from);
        return from ? "“" + this.flowTitle(from) + "” (cabled into original)" : "your original photo (or cable any picture into original)";
      },
      flowOriginalOf(n, given) {
        if (given) return given;
        const l = this.flow.links.find((x) => x.to === n.id && x.port === "original");
        const from = l && this.flow.nodes.find((x) => x.id === l.from);
        if (from) return from.type === "pic" ? from.path || "" : from.override || from.result || "";
        return Logic.chainStart(n.id, this.flow.nodes, this.flow.links);
      },
      flowAdoptEdits(recs) {
        const h = this._flowHand;  // 🖌 a Finish by hand step waiting for its picture
        if (h) {
          const r = (recs || []).filter((x) => x && x.path && x.settings && x.settings.edited_from === h.path).pop();
          if (r) {
            this._flowHand = null;
            const n = this.flow.nodes.find((x) => x.id === h.id);
            if (n) n.status = "🖌 your picture from " + (this.editorName ? this.editorName() : "PhotoCraft");
            h.resolve(r);
          }
        }
        const watching = this._flowEditing || {};
        for (const n of this.flow.nodes) {
          const w = watching[n.id];
          if (!w) continue;
          const r = (recs || []).filter((x) => x && x.path && ((w.id != null && x.parent_id === w.id) || (x.settings && x.settings.edited_from === w.path))).pop();
          if (!r) continue;
          Object.assign(n, { override: r.path, result: r.path, rec: r, status: "✏️ your edited picture" });
          this.flow.msg = `✏️ Your edit is now ${this.flowTitle(n)}'s picture: ▶ Run chain carries it on (↺ use the made one goes back)`;
        }
        this.flowSave();
      },
      // 🩹 Tools → Restore faces → Repair with photos of the person: the Tools picture into Chain's face-repair template
      flowFaceRepairFrom(path) {
        if (this.flow.running) return (this.flow.msg = "A chain is running: wait for it (or ■ Stop it) first.");
        this.tab = "flow";
        this.flowTemplate("facerepair", false);
        const first = this.flow.nodes.find((n) => n.type === "pic");
        if (first && path) first.path = path;
        this.flowSave();
        this.flow.msg = "🩹 Your damaged photo is in step 1: choose one or two clear photos of the same person in the next 🖼 steps, then ▶ Run chain.";
      },
      flowFocus(id) {  // select a step and bring it into view
        this.flow.sel = id;
        this.$nextTick(() => {
          const el = document.querySelector(`[data-flow-node="${id}"]`);
          if (el) el.scrollIntoView({ block: "center", inline: "center", behavior: "smooth" });
        });
      },
      flowBlocked() {  // what stops ▶ Run chain right now ("" when it can run)
        if (!this.flow.nodes.length) return "Add a step first";
        const bad = this.flow.nodes.map((n) => [n, this.flowProblem(n)]).find(([, p]) => p);
        if (bad && this.flowReadyGroups && this.flowReadyGroups().length) return "";  // (another workflow on the canvas can run: it runs alone)
        return bad ? `${this.flowType(bad[0].type).label}: ${bad[1]}` : "";
      },
      // ▶ the workflows on the canvas that can run now: turned on, with at least one step that isn't bypassed, and no ⚠
      flowReadyGroups() {
        return Logic.groups(this.flow.nodes, this.flow.links).filter((g) => {
          const ns = this.flow.nodes.filter((n) => g.has(n.id) && !n.off);
          return ns.some((n) => !n.bypass) && !ns.some((n) => this.flowProblem(n));
        });
      },
      flowGroupCount() { return Logic.groups(this.flow.nodes, this.flow.links).length; },
      flowGroupHead(n) {  // the first step of its workflow (where ▶ Run this workflow sits), when there are several
        if (this.flowGroupCount() < 2) return false;
        const g = Logic.group(n.id, this.flow.links);
        const first = Logic.order(this.flow.nodes, this.flow.links).find((x) => g.has(x.id));
        return !!first && first.id === n.id;
      },
      flowRunGroup(n) {  // ▶ just this workflow (the others on the canvas wait)
        if (this.flow.running || !n) return;
        if (n.off) return (this.flow.msg = "⏻ This workflow is turned off: turn it on first (right-click → ⏻).");
        return this.flowRun({ only: Logic.group(n.id, this.flow.links) });
      },
      flowRedrawTip(n) { return Logic.redrawTip(n); },
      flowLive(n) {  // 🔴 the live preview of the job this step is running (Chain's own job), in the step itself
        const lp = this.livePreview, j = this.runningJob;
        if (!lp || !this.flow.running || this.flow.at !== n.id || !j || j.id !== lp.job || !(this.opts && this.opts.previews)) return "";
        return this.jobIsChain && this.jobIsChain(j) ? lp.src : "";  // (not a Create job running before the chain's)
      },
      flowRefStep(n) {  // 🖼 a reference picture: IP-Adapter (SD 1.5 / SDXL) or 🧲 FLUX Redux (FLUX.1, Make)
        const m = this.models.find((x) => x.id === n.model);
        return !m || Logic.isSD(m) || (m.family === "flux" && n.type === "make");
      },
      flowSDStep(n) {  // 🦴 guide / 🖼 reference (ControlNet, IP-Adapter) work with SD 1.5 / SDXL models only
        const m = this.models.find((x) => x.id === n.model);
        return !m || Logic.isSD(m);
      },
      flowProblem(n) {
        if (n.off) return null;  // ⏻ a workflow turned off doesn't run, so nothing in it holds the others up
        if (n.bypass) return null;  // ⏸ nor does a bypassed step (cabled or not: it's passed over)
        const m = this.models.find((x) => x.id === n.model);
        const early = Logic.need(n, this.flow.links, m, { relightPrompt: (this.post?.relight?.prompt || "").trim(), nodes: this.flow.nodes });
        if (early || n.bypass || !["make", "redraw", "edit", "style", "hires", "facedetail", "handfix"].includes(n.type)) return early;
        if (!n.model) return this.flowModels(n.type).length ? "Pick a model" : (["edit", "style"].includes(n.type)
          ? "No Edit with words model yet: download FLUX.2 Klein, FLUX 3 Klein or MiniMax-H3 (Models tab)"
          : n.type === "facedetail" ? "Face detail needs an SD 1.5 or SDXL model (Models tab)" : "No model for this step yet (Models tab)");
        if (!m || (!this.isInstalled(m) && !this.flowCanDownload(m))) return "That model isn't on this Mac any more: pick another";
        const why = Logic.cantWhy(m, n.type);
        if (why) return why;
        const words = this.flow.links.some((l) => l.to === n.id && (l.port || "in") === "in" && Logic.type((this.flow.nodes.find((x) => x.id === l.from) || {}).type).out === "text");
        if (n.type === "make" && !words && !(n.prompt || "").trim() && !(this.form.prompt || "").trim()) return "Write what to make (or write a prompt in Create)";
        if (n.type === "edit" && n.recipe && this.flowRecipe(n) && this.flowRecipe(n).files) {
          if (this.flowRecipe(n).h3) { if (n.model !== "h3_image") return `${this.flowRecipe(n).label} uses a LoRA made for MiniMax-H3-Image: pick it`; }
          else if (this.flowRecipe(n).files.qwen21 && /^qwen21_/.test(n.model || "")) { /* 🌀 its Qwen-Image 2.1 version */ }
          else if (!String(n.model).startsWith("flux2_klein") && !(this.isKleinEdit && this.isKleinEdit(n.model)))  // (🧩 🔤 your own Klein file or reader too)
            return `${this.flowRecipe(n).label} uses a LoRA made for FLUX.2 Klein${this.flowRecipe(n).files.qwen21 ? " or Qwen-Image 2.1" : ""}: pick one`;
        }
        if (n.type === "edit" && !(n.prompt || "").trim() && !n.recipe) return "Say what to change";
        if (n.guideOn && !this.flowGuideType(n, m)) return "No ControlNet of this kind for this model yet: download one in Models → ControlNet";
        return null;
      },
      // 🦴 the guide's ControlNet kinds for the step's model (SD 1.5 or SDXL), and the one picked
      flowGuideTypes(n) {
        const m = this.models.find((x) => x.id === n.model);
        const fam = m && m.family === "sdxl" ? "sdxl" : "sd15";
        return (this.controlTypes || []).filter((t) => (t.family || "sd15") === fam);
      },
      flowGuideType(n) {
        const list = this.flowGuideTypes(n), g = n.guideType || "openpose";
        const t = list.find((x) => x.id === g) || list.find((x) => x.map === g || x.makes_map === g || x.id === "union:" + g);
        return t ? t.id : "";
      },
      // 🎚 the step's own LoRAs: the ones of the step's model type
      flowLoraOptions(n) {
        const m = this.models.find((x) => x.id === n.model);
        const have = new Set((n.loras || []).map((l) => l.name));
        return (this.loras || []).filter((l) => m && l.family === m.family && !have.has(l.name));
      },
      flowPicRole(n, port) { return ((n.picRoles || {})[port]) || "free"; },  // 🧩 what Picture 2/3/4 brings in an Edit step
      flowPicWeight(n, port) { const w = Number((n.picWeights || {})[port]); return Number.isFinite(w) ? w : 1; },  // 💪
      flowSetPic(n, port, key, v) {
        n[key] = { ...(n[key] || {}), [port]: key === "picWeights" ? Math.max(0, Math.min(2, Math.round(Number(v) * 20) / 20)) : v };
        this.flowSave();
      },
      flowPicPorts(n) {  // the extra-picture ports of an Edit step that have a picture wired in
        return ["p2", "p3", "p4"].slice(0, Math.max(0, n.pics || 0)).filter((k) => this.flow.links.some((l) => l.to === n.id && l.port === k));
      },
      flowLoraShown(n) {  // ★ the step's LoRA menu: favourites first (shared with Create's), then the rest, filtered by the words typed
        const q = (this.flowLoraQ || "").trim().toLowerCase();
        return this.favFirst(this.flowLoraOptions(n).filter((l) => !q || l.name.toLowerCase().includes(q)));
      },
      flowLoraPickOpen(n) {
        this.flowLoraQ = "";
        this.flowLoraPick = this.flowLoraPick === n.id ? null : n.id;
        if (this.flowLoraPick) this.$nextTick(() => { const i = document.querySelector(".fn-lora-menu .fn-lora-q"); if (i) i.focus(); });
      },
      flowLoraPickAdd(n, name) { this.flowLoraAdd(n, name); this.flowLoraPick = null; },
      flowLoraAdd(n, name) {
        if (!name) return;
        const l = (this.loras || []).find((x) => x.name === name);
        const own = this.loraDefaultWeight(name);  // ★ the weight you saved for it (here or in Create) comes first
        n.loras = [...(n.loras || []), { name, weight: own ?? ((l && (l.strength || l.weight)) || 0.8) }];
        this.flowSave();
      },
      flowLoraRemove(n, i) { n.loras = (n.loras || []).filter((_, k) => k !== i); this.flowSave(); },
      flowLoraMove(n, i, d) {  // ▲ ▼ a step's LoRAs in your own order
        const a = [...(n.loras || [])], j = i + d;
        if (j < 0 || j >= a.length) return;
        [a[i], a[j]] = [a[j], a[i]];
        n.loras = a;
        this.flowSave();
      },
      flowPorts(n) { return Logic.ports(n); },
      // 🧩 Stack layers: how many layer inputs, and each layer's see-through / move / size
      flowLayerCount(n) { return Logic.layerCount(n); },
      flowMoodCount(n) { return Logic.moodCount(n); },
      flowSetMood(n, d) {
        const before = Logic.moodCount(n), now = Math.max(2, Math.min(6, before + d));
        n.moodCount = now;
        if (now < before) this.flow.links = this.flow.links.filter((l) => !(l.to === n.id && l.port === "m" + before));
        this.flowSave();
      },
      flowSetLayers(n, d) {
        const before = Logic.layerCount(n), now = Math.max(1, Math.min(6, before + d));
        n.layerCount = now;
        if (now < before) this.flow.links = this.flow.links.filter((l) => !(l.to === n.id && l.port === "l" + before));
        this.flowSave();
      },
      flowLayerOpt(n, i, k, dflt) { const o = (n.layerOpts || {})["l" + i] || {}; return o[k] ?? dflt; },
      flowSetLayerOpt(n, i, k, v) { n.layerOpts = { ...(n.layerOpts || {}), ["l" + i]: { ...((n.layerOpts || {})["l" + i] || {}), [k]: v } }; },
      flowResetLayer(n, i) { const o = { ...(n.layerOpts || {}) }; delete o["l" + i]; n.layerOpts = o; this.flowSave(); },
      flowPics(n, d) {  // ✏️ ＋ / − an extra picture on Edit with words (its cable goes with it)
        const before = Number(n.pics) || 0, now = Math.max(0, Math.min(3, before + d));
        if (now < before) this.flow.links = this.flow.links.filter((l) => !(l.to === n.id && l.port === "p" + (before + 1)));
        n.pics = now;
        if (this.flowSyncExtraLine) this.flowSyncExtraLine(n);  // (the recipe's words name the extra pictures)
        this.flowSave();
      },
      // ⚙ a Tool step's own settings (Restore faces, Enhance, Tiled upscale): unset ones come from Tools
      flowToolBase(tool) {
        if (tool === "faces") return this.faceArgs();
        if (tool === "enhance") return this.post.enh;
        if (tool === "tiled") return this.tup;
        if (tool === "detail") return { how: "ztile", size: 1, amount: "medium" };
        const D = (this.post && this.post.depth) || {};
        if (tool === "depth") return { depth_model: D.model || "small", style: "gray", threshold: D.threshold || 0, near: D.near ?? 1 };
        const C = (this.post && this.post.cut) || {};
        if (tool === "cutout") return { threshold: C.threshold ?? 0.5, grow: C.grow || 0 };
        if (tool === "canny") return { low: 100, high: 200 };
        if (tool === "shape") return { threshold: 128, solid: false, light: false };
        if (tool === "straighten") return { mode: "vh", amount: 100, crop: true };
        if (tool === "surface") return { fit: "fill", shading: 0.6 };
        if (tool === "mockup3d") return { garment: "tee", color: "#f2f0eb", fabric: "cotton", wash: "none", light: "studio", side: "front", view: "front", scale: 0.8, shape: "square" };
        if (tool === "angle") return { az: 45, el: 0, zoom: 5 };
        const P = this.post || {};
        if (tool === "adjust") return { adjust: "look:" + (((window.ProtoAdjust && window.ProtoAdjust.LOOKS) || [])[0] || { id: "punchy" }).id };
        if (tool === "extract") return { deAmount: 0.5, deContrast: 0, deSaturation: 0, deRadius: 1 };
        if (tool === "colorize") return { ...(P.colorize || {}) };
        if (tool === "gradmap") return { ...(P.gradmap || {}) };
        if (tool === "detail_lora") return { ...(P.det || {}) };
        if (tool === "harmonize") return { ...(P.harmonize || {}) };
        if (tool === "fx") return { ...(P.fx || {}), effect: P.fx && P.fx.effect !== "sparkler" ? P.fx.effect : "engrave" };
        if (tool === "paper") return { ...(P.paper || {}) };
        return { ...(DEPTH_FX_BASE[tool] || {}), ...((this.post && this.post.dfx && this.post.dfx[tool]) || {}) };
      },
      flowOpt(n, k) { return (n.opts && n.opts[k] !== undefined) ? n.opts[k] : this.flowToolBase(n.tool)[k]; },
      flowSetOpt(n, k, v) {
        n.opts = { ...(n.opts || {}), [k]: v };
        this.flowSave();
      },
      flowSetOptLive(n, k, v) {  // (a slider moving: saved when it's let go)
        n.opts = { ...(n.opts || {}), [k]: v };
        if (n.tool === "extract") this.flowExtractDraw(n);
      },
      flowSideBySide(n) { return sideBySide(n); },
      // 💎 the picture coming into a step (what it will work on), or ""
      flowInPath(n) {
        const l = this.flow.links.find((x) => x.to === n.id && (x.port || "in") === "in");
        const a = l && this.flow.nodes.find((x) => x.id === l.from);
        if (!a) return "";
        return a.type === "pic" ? a.path || "" : a.override || a.result || "";
      },
      flowExtractSet(n) {
        const o = { ...this.flowToolBase("extract"), ...(n.opts || {}) };
        return { extractOn: true, deAmount: +o.deAmount, deContrast: +o.deContrast, deSaturation: +o.deSaturation, deRadius: +o.deRadius };
      },
      // 💎 the live preview beside the Detail Extractor's sliders: Adjust's own filter on the picture coming in, drawn
      // again as each slider moves (the same filter the step runs, at preview size). el: its canvas (null: gone)
      async flowExtractCanvas(n, el) {
        const live = (this._flowAdj ||= {});
        for (const [id, x] of Object.entries(live))  // (previews whose step or settings were closed: their graphics freed)
          if (!document.body.contains(x.el) && x.el !== el) { try { x.eng.destroy(); } catch {} delete live[id]; }
        const cur = live[n.id];
        if (!el) return;
        const path = this.flowInPath(n);
        if (cur && cur.el === el && cur.path === path) return;
        if (cur) { try { cur.eng.destroy(); } catch {} delete live[n.id]; }
        if (!path) { n.livePrev = "none"; return; }
        try {
          const A = window.ProtoAdjust, eng = new A.AdjustEngine(el);
          const entry = { el, eng, path, ready: false };
          live[n.id] = entry;
          await eng.setImage(await createImageBitmap(new Blob([await this.readImageBytes(path)])), 720);
          entry.ready = true;
          n.livePrev = "ok";
          this.flowExtractDraw(n);
        } catch (e) {
          n.livePrev = "⚠ " + (e && e.message || e);
        }
      },
      flowExtractDraw(n, view) {  // (one draw per frame, however fast the slider moves)
        const e = (this._flowAdj || {})[n.id];
        if (!e || !e.ready) return;
        e.view = view || e.view || "after";
        if (e.raf) return;
        e.raf = requestAnimationFrame(() => {
          e.raf = 0;
          try { e.eng.render(window.ProtoAdjust.withDefaults(this.flowExtractSet(n)), e.view); } catch (err) { n.livePrev = "⚠ " + (err && err.message || err); }
        });
      },
      flowResetOpts(n) { n.opts = {}; this.flowSave(); },
      flowPersonsOf(n) { return Logic.persons(n); },
      // 🔁 Face swap → Face from: which 🖼 Picture step's face goes in (the character's, by default in the templates)
      flowPicSteps() { return this.flow.nodes.filter((x) => x.type === "pic"); },
      // 🧲 SnapBack's original by itself: what went into the step in front of it (that step's ⇆ Before), going back past
      // other SnapBacks and bypassed steps; "" when the step in front is a 🖼 Picture (nothing was changed)
      flowBeforeOf(n) {
        let id = n.id;
        for (let guard = 0; guard < 50; guard++) {
          const l = this.flow.links.find((x) => x.to === id && (x.port || "in") === "in");
          const up = l && this.flow.nodes.find((x) => x.id === l.from);
          if (!up || up.type === "pic") return "";
          if (up.type !== "snapback" && !up.bypass && up.before) return up.before;
          id = up.id;
        }
        return "";
      },
      flowFaceFrom(n) { const l = this.flow.links.find((x) => x.to === n.id && x.port === "face"); return l ? l.from : ""; },
      flowSetFaceFrom(n, id) {
        this.flow.links = this.flow.links.filter((x) => !(x.to === n.id && x.port === "face"));
        if (id) this.flow.links.push({ from: Number(id) || id, to: n.id, port: "face" });
        this.flowSave();
      },
      // photos dropped on a Face swap step (several at once): each becomes a 🖼 Picture step cabled in. pi = a person
      // (Replace several people: their A1, A2…; undefined: the next person without photos), -1 = Replace one person
      // (Face, then its extra photos)
      flowDropPhotos(e, n, pi) {
        const files = [...(e.dataTransfer?.files || [])].filter((f) => /^image\//.test(f.type));
        if (!files.length) return;
        const used = (key) => this.flow.links.some((l) => l.to === n.id && l.port === key);
        const keys = [];
        if (pi === -1) {
          if (!used("face")) keys.push("face");
          while (keys.length < files.length && (Number(n.facePics) || 0) < 4) {
            const free = Array.from({ length: Number(n.facePics) || 0 }, (_, i) => "f" + (i + 2)).filter((k) => !used(k) && !keys.includes(k));
            if (free.length) { keys.push(free[0]); continue; }
            n.facePics = (Number(n.facePics) || 0) + 1;
          }
        } else {
          const p = Logic.persons(n).slice();
          if (pi === undefined) {
            pi = p.findIndex((c, i) => !used(`p${i}_0`));
            if (pi < 0) { if (p.length >= 6) return; p.push(1); pi = p.length - 1; }
          }
          let j = 0;
          for (const _f of files) {
            while (j < 5 && (j < p[pi] ? used(`p${pi}_${j}`) : false)) j++;
            if (j >= 5) break;
            if (j >= p[pi]) p[pi] = j + 1;
            keys.push(`p${pi}_${j}`);
            j++;
          }
          n.persons = p;
        }
        keys.forEach((key, i) => {
          const pic = this.flowAdd("pic", { x: Math.max(0, n.x - 300), y: n.y + 60 + (this.flow.nodes.length % 6) * 40 + i * 30 }, false);
          pic.path = window.bee.pathForFile(files[i]);
          this.flow.links.push({ from: pic.id, to: n.id, port: key });
        });
        this.flowSave();
      },
      flowPersons(n, d, pi) {  // 👥 ＋ / － a person (pi undefined) or a photo of person pi (their cables go too)
        const p = Logic.persons(n).slice();
        if (pi === undefined) {
          if (d > 0 && p.length < 6) p.push(1);
          if (d < 0 && p.length > 1) {
            const gone = p.length - 1;
            this.flow.links = this.flow.links.filter((l) => !(l.to === n.id && String(l.port || "").startsWith(`p${gone}_`)));
            p.pop();
          }
        } else {
          const now = Math.max(1, Math.min(5, p[pi] + d));
          if (now < p[pi]) this.flow.links = this.flow.links.filter((l) => !(l.to === n.id && l.port === `p${pi}_${p[pi] - 1}`));
          p[pi] = now;
        }
        n.persons = p;
        this.flowSave();
      },
      flowPicTags(n) {  // what a 🖼 Picture step is cabled into, by that input's name (A1, face, picture 2…), for its title
        return this.flow.links.filter((l) => l.from === n.id).map((l) => {
          const to = this.flow.nodes.find((x) => x.id === l.to);
          const port = to && Logic.ports(to).find((q) => q.key === (l.port || "in"));
          return port && port.label !== "picture" && port.label !== "words" ? port.label : "";  // (a plain In isn't named)
        }).filter(Boolean);
      },
      flowFacePics(n, d) {  // 🔁 ＋ / − another photo of the same person on a Face swap step (its cable goes with it)
        const before = Number(n.facePics) || 0, now = Math.max(0, Math.min(4, before + d));
        if (now < before) this.flow.links = this.flow.links.filter((l) => !(l.to === n.id && l.port === "f" + (before + 1)));
        n.facePics = now;
        this.flowSave();
      },
      flowTogglePort(n, key) {  // 🦴 guide / 🖼 reference on or off (off: its cable goes too)
        const k = key === "guide" ? "guideOn" : "refOn";
        n[k] = !n[k];
        if (!n[k]) this.flow.links = this.flow.links.filter((l) => !(l.to === n.id && l.port === key));
        if (n[k] && key === "guide") this.flowNeedsControls();
        this.flowSave();
      },
      flowNeedsControls() {  // the ControlNet kinds load the first time a step's guide is switched on
        if (!(this.controlTypes || []).length) call("control_types").then((t) => { if (Array.isArray(t) && t.length) this.controlTypes = t; }).catch(() => {});
      },
      // ---- the canvas: drag a step by its title, drag a cable from Out to In, click a cable to take it out
      flowPoint(ev) {
        const c = this.$refs.flowCanvas;
        const r = c.getBoundingClientRect();
        const z = this.flow.zoom || 1;
        return { x: (ev.clientX - r.left + c.scrollLeft) / z, y: (ev.clientY - r.top + c.scrollTop) / z };
      },
      // ✥ drag a step by its title; with several picked (a box dragged round them, or ⇧/⌘-click), they all move
      // together. ⇧/⌘-click a title: that step in or out of the group
      flowDragNode(ev, n) {
        const ui = this.flowUi;
        if (ev.shiftKey || ev.metaKey || ev.ctrlKey) {
          const had = ui.picked.length ? ui.picked : (this.flow.sel && this.flow.sel !== n.id ? [this.flow.sel] : []);
          ui.picked = had.includes(n.id) ? had.filter((x) => x !== n.id) : had.concat(n.id);
          this.flow.sel = ui.picked.includes(n.id) ? n.id : ui.picked[ui.picked.length - 1] || null;
          return;
        }
        if (!ui.picked.includes(n.id)) ui.picked = [];
        this.flow.sel = n.id;
        const group = ui.picked.length > 1 ? this.flow.nodes.filter((x) => ui.picked.includes(x.id)) : [n];
        const p0 = this.flowPoint(ev), start = group.map((x) => [x, x.x, x.y]);
        // (the group never goes past the top or left edge: it stops as one, keeping its shape)
        const minX = Math.min(...start.map((s) => s[1])), minY = Math.min(...start.map((s) => s[2]));
        const move = (e) => {
          const p = this.flowPoint(e), dx = Math.max(-minX, p.x - p0.x), dy = Math.max(-minY, p.y - p0.y);
          for (const [x, x0, y0] of start) { x.x = Math.round(x0 + dx); x.y = Math.round(y0 + dy); }
        };
        const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); this.flowSave(); };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      flowNodeW(n) { return nodeW(n); },
      // steps placed in a column (a template, a recipe): each one moved down below the one over it, by their real
      // heights (an Edit with words step is taller than the 330 px a row was given, and covered the step under it)
      flowUnstack(ids) {
        const set = new Set(ids), gap = 30;
        const mine = this.flow.nodes.filter((n) => set.has(n.id));
        const h = (n) => { const el = document.querySelector(`[data-flow-node="${n.id}"]`); return el ? el.offsetHeight : 0; };
        let moved = false;
        for (const n of mine) {
          const over = mine.filter((m) => m !== n && m.y < n.y && m.x < n.x + nodeW(n) && n.x < m.x + nodeW(m));
          for (const m of over.sort((a, b) => a.y - b.y)) {
            const bottom = m.y + h(m) + gap;
            if (h(m) && n.y < bottom) { n.y = bottom; moved = true; }
          }
        }
        if (moved) this.flowSave();
      },
      flowKeepApart(ids) {  // the steps under (or beside) these, which they now cover, moved down below them
        const gap = 30, size = (n) => { const el = document.querySelector(`[data-flow-node="${n.id}"]`); return el ? [el.offsetWidth, el.offsetHeight] : [nodeW(n), 0]; };
        const todo = this.flow.nodes.filter((n) => ids.map(String).includes(String(n.id)));
        let moved = false, guard = 0;
        while (todo.length && guard++ < 200) {
          const a = todo.shift(), [aw, ah] = size(a);
          if (!ah) continue;
          for (const b of this.flow.nodes) {
            if (b === a || b.y < a.y) continue;  // (only the ones that start under its top)
            const [bw] = size(b);
            if (b.x < a.x + aw && a.x < b.x + bw && b.y < a.y + ah + 4) { b.y = a.y + ah + gap; moved = true; todo.push(b); }
          }
        }
        if (moved) this.flowSave();
      },
      flowSetNodeW(n, w, right) {  // ↔ a step's width; the steps to its right move with its edge (nothing covered)
        const old = nodeW(n);
        n.w = w <= NODE_W + 4 ? 0 : Math.min(NODE_W_MAX, Math.round(w));
        const d = nodeW(n) - old;
        if (d) for (const m of right || this.flow.nodes.filter((x) => x !== n && x.x >= n.x + old - 2)) m.x = Math.max(0, m.x + d);
      },
      // ↔ ↕ drag a step's edges or corners: wider (its settings, pictures and words spread out) and taller (its
      // words box and pictures get the room). dir: "e" right, "w" left, "s" bottom, "se" / "sw" corners; the left and
      // right edges also change the height when dragged up or down. Never smaller
      // than what's in it: the height is a minimum, so nothing is cut off
      flowResizeNode(ev, n, dir = "e") {
        this.flow.sel = n.id;
        const p0 = this.flowPoint(ev), w0 = nodeW(n), x0 = n.x;
        const el = document.querySelector(`[data-flow-node="${n.id}"]`);
        const h0 = el ? el.offsetHeight : (+n.h || 0);
        const right = this.flow.nodes.filter((x) => x !== n && x.x >= n.x + w0 - 2);  // (decided once, at the start)
        const move = (e) => {
          const p = this.flowPoint(e), dx = p.x - p0.x, dy = p.y - p0.y;
          if (dir.includes("e")) this.flowSetNodeW(n, w0 + dx, right);
          if (dir.includes("w")) {  // (the left edge: the step grows to the left, its right edge stays)
            const w = Math.max(NODE_W, Math.min(NODE_W_MAX, w0 - dx));
            n.w = w <= NODE_W + 4 ? 0 : Math.round(w);
            n.x = Math.max(0, Math.round(x0 + w0 - nodeW(n)));
          }
          // (a side edge is free too: drag it up or down as well and the step gets taller or shorter with it;
          // a small wobble while dragging sideways doesn't count)
          const tall = dir.includes("s") || (free = free || Math.abs(dy) > 12);
          if (tall) n.h = Math.round(h0 + dy) <= (this._flowNatural || {})[n.id] + 4 ? 0 : Math.min(2400, Math.round(h0 + dy));
        };
        let free = false;
        if (el) {  // its own height with nothing set: dragging back to it means "fit what's in it"
          const was = el.style.minHeight; el.style.minHeight = "0px";
          this._flowNatural = { ...(this._flowNatural || {}), [n.id]: el.offsetHeight };
          el.style.minHeight = was;
        }
        const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); this.flowSave(); };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      flowResetSize(n, dir = "se") {  // double-click an edge: back to the normal width / height
        if (dir.includes("e") || dir.includes("w")) { const r = n.x + nodeW(n); this.flowSetNodeW(n, 0); if (dir.includes("w")) n.x = Math.max(0, r - nodeW(n)); }
        if (dir.includes("s")) n.h = 0;
        this.flowSave();
      },
      flowWireStart(ev, n) {
        const x1 = n.x + nodeW(n), y1 = n.y + PORT_Y;
        const move = (e) => { const p = this.flowPoint(e); this.flow.wire = { d: Logic.wire(x1, y1, p.x, p.y) }; };
        const up = (e) => {
          window.removeEventListener("pointermove", move);
          window.removeEventListener("pointerup", up);
          this.flow.wire = null;
          const hit = document.elementFromPoint(e.clientX, e.clientY);
          const port = hit?.closest("[data-flow-in]");
          if (port) return this.flowLink(n.id, port.dataset.flowIn, port.dataset.flowPort || "in");
          const node = hit?.closest(".flow-node");
          if (node) {  // dropped on a step: its first free input that takes what comes out of this one
            const b = this.flow.nodes.find((x) => x.id === node.dataset.flowNode);
            const free = b && Logic.ports(b).find((p) => !Logic.canLink(this.flow.nodes, this.flow.links, n.id, b.id, p.key));
            return this.flowLink(n.id, node.dataset.flowNode, free ? free.key : "in");
          }
          if (hit && hit.closest(".flow-canvas") && !hit.closest(".flow-node")) {  // dropped on the canvas: pick the next step
            const p = this.flowPoint(e);
            this.flowMenu(p, n.id);
          }
        };
        move(ev);
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      // ---- ComfyUI-style canvas: wheel zooms, dragging the background pans, double-click adds a step
      flowWheel(e) {
        const c = this.$refs.flowCanvas;
        if (!c) return;
        const r = c.getBoundingClientRect(), z0 = this.flow.zoom || 1;
        const z = Math.min(1.6, Math.max(0.35, +(z0 * (e.deltaY < 0 ? 1.1 : 1 / 1.1)).toFixed(3)));
        if (z === z0) return;
        const px = e.clientX - r.left, py = e.clientY - r.top;
        const cx = (c.scrollLeft + px) / z0, cy = (c.scrollTop + py) / z0;  // the point under the mouse stays put
        this.flow.zoom = z;
        this.$nextTick(() => { c.scrollLeft = cx * z - px; c.scrollTop = cy * z - py; });
        this.flowSave();
      },
      flowZoomTo(z) { this.flow.zoom = z; this.flowSave(); },
      flowHandDown(e) {  // ✋ Space held (or the middle button): drag anywhere, even over a step, to move around
        if (!(this.flowUi.hand || e.button === 1)) return;
        e.preventDefault();
        e.stopPropagation();
        this.flowPan(e);
      },
      flowSpace(e, down) {  // hold Space for the ✋ hand (not while typing)
        if (this.tab !== "flow" || e.code !== "Space") return;
        if (down && e.target.closest && e.target.closest("input, textarea, select, [contenteditable]")) return;
        if (down) e.preventDefault();
        this.flowUi.hand = down;
      },
      // ⬚ as in ComfyUI: ⌘ (or Ctrl) + drag on the empty canvas draws a box and picks every step it touches (⇧ + drag
      // adds to the ones picked already; or turn ⬚ Select on and just drag). Then drag any of them by its title and
      // they all move. A plain drag still moves around the canvas; a click unpicks
      flowPanStart(e) {
        if (e.button !== 0 || e.target.closest(".flow-node, .flow-menu, .flow-wire")) return;
        this.flow.menu = null;
        const ui = this.flowUi;
        if (!(e.shiftKey || e.metaKey || e.ctrlKey || ui.boxMode)) {
          this.flow.sel = null;
          ui.picked = [];
          return this.flowPan(e);
        }
        const keep = e.shiftKey ? ui.picked.slice() : [];
        const p0 = this.flowPoint(e);
        let moved = false;
        const move = (ev) => {
          const p = this.flowPoint(ev);
          if (!moved && Math.abs(p.x - p0.x) + Math.abs(p.y - p0.y) < 4) return;
          moved = true;
          const box = { x: Math.min(p0.x, p.x), y: Math.min(p0.y, p.y), w: Math.abs(p.x - p0.x), h: Math.abs(p.y - p0.y) };
          ui.selBox = box;
          const inside = this.flow.nodes.filter((n) => {
            const el = document.querySelector(`[data-flow-node="${n.id}"]`), h = el ? el.offsetHeight : 120;
            return n.x < box.x + box.w && box.x < n.x + nodeW(n) && n.y < box.y + box.h && box.y < n.y + h;
          }).map((n) => n.id);
          ui.picked = keep.concat(inside.filter((id) => !keep.includes(id)));
          this.flow.sel = ui.picked[ui.picked.length - 1] || null;
        };
        const up = () => {
          window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
          ui.selBox = null;
          if (!moved && !keep.length) { ui.picked = []; this.flow.sel = null; }  // (a click: nothing picked)
        };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      flowPickAll() { this.flowUi.picked = this.flow.nodes.map((n) => n.id); },
      flowPan(e) {
        const c = this.$refs.flowCanvas, x0 = e.clientX, y0 = e.clientY, sl = c.scrollLeft, st = c.scrollTop;
        const move = (ev) => { c.scrollLeft = sl - (ev.clientX - x0); c.scrollTop = st - (ev.clientY - y0); };
        this.flowUi.panning = true;
        const up = () => { this.flowUi.panning = false; window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      },
      flowDbl(e) {
        if (e.target.closest(".flow-node, .flow-menu")) return;
        this.flowMenu(this.flowPoint(e), null);
      },
      flowMenu(p, from) {
        this.flow.menuQ = "";
        this.flow.menu = { x: p.x, y: p.y, from };
        this.$nextTick(() => this.$refs.flowMenuQ && this.$refs.flowMenuQ.focus());
      },
      flowMenuItems() {  // what the add menu offers: steps, and each tool by name (after a step: only steps with an In)
        const from = this.flow.menu && this.flow.menu.from;
        const items = [];
        for (const t of TYPES) {
          if (from && !t.in) continue;
          if (from) {
            const a = this.flow.nodes.find((x) => x.id === from), out = a && Logic.type(a.type).out;
            if ((t.in === "text") !== (out === "text")) continue;
          }
          if (t.id === "tool") for (const x of TOOLS) items.push({ key: "tool:" + x.id, type: "tool", tool: x.id, label: `${x.icon} ${x.label}`, sub: "Tool", tip: x.hint || "" });
          else items.push({ key: t.id, type: t.id, label: `${t.icon} ${t.label}`, sub: t.tip, tip: t.tip });
        }
        const q = (this.flow.menuQ || "").trim().toLowerCase();
        return q ? items.filter((i) => (i.label + " " + i.sub).toLowerCase().includes(q)) : items;
      },
      flowMenuPick(it) {
        const m = this.flow.menu;
        if (!m || !it) return;
        const n = this.flowAdd(it.type, { x: Math.max(0, m.x - 10), y: Math.max(0, m.y - 20) }, false);
        if (it.tool) n.tool = it.tool;
        if (m.from) this.flowLink(m.from, n.id);
        this.flow.menu = null;
        this.flowSave();
      },
      flowKey(e) {  // Delete removes the picked step; ⌘↵ runs; Esc closes the menu
        if (e.target.closest("input, textarea, select")) return;
        if (e.key === "Escape") { this.flow.menu = null; this.flowUi.picked = []; }
        else if ((e.key === "a" || e.key === "A") && (e.metaKey || e.ctrlKey)) { e.preventDefault(); this.flowPickAll(); }
        else if ((e.key === "Delete" || e.key === "Backspace") && this.flowUi.picked.length > 1 && !this.flow.running) {
          e.preventDefault();  // (the picked group, all at once)
          for (const n of this.flow.nodes.filter((x) => this.flowUi.picked.includes(x.id))) this.flowRemove(n);
          this.flowUi.picked = [];
          this.flow.sel = null;
        } else if ((e.key === "Delete" || e.key === "Backspace") && this.flow.sel && !this.flow.running) {
          const n = this.flow.nodes.find((x) => x.id === this.flow.sel);
          if (n) { e.preventDefault(); this.flowRemove(n); }
        } else if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); this.flowRun(); }
      },
      // 🖱 right-click: a step's menu (bypass, make again, duplicate, take its cables out, remove…), a cable's (take it
      // out), the canvas's (add a step there)
      flowCtx(e, n) {
        if (this.flow.running && !n) return;
        const p = this.flowPoint(e);
        this.flow.menu = null;
        this.flowUi.ctx = { x: p.x, y: p.y, node: n ? n.id : null };
      },
      flowCtxCanvas(e) {
        if (e.target.closest(".flow-node, .flow-menu, .flow-ctx")) return;
        this.flowUi.ctx = null;
        this.flowMenu(this.flowPoint(e), null);
      },
      flowCtxNode() { const c = this.flowUi.ctx; return c && this.flow.nodes.find((x) => x.id === c.node); },
      flowCtxDo(what) {
        const n = this.flowCtxNode();
        this.flowUi.ctx = null;
        if (!n) return;
        if (what === "bypass") this.flowBypass(n);
        else if (what === "redo") this.flowRedo(n);
        else if (what === "runOne") this.flowRunStep(n);
        else if (what === "groupOff") this.flowGroupOff(n);
        else if (what === "runGroup") this.flowRunGroup(n);
        else if (what === "remove") this.flowRemove(n);
        else if (what === "unlink") { this.flow.links = this.flow.links.filter((l) => l.from !== n.id && l.to !== n.id); this.flowSave(); }
        else if (what === "duplicate") this.flowDuplicate(n);
        else if (what === "compare") this.flowCompare(n);
        else if (what === "compareAll") this.flowCompare(n, true);
        else if (what === "pick") this.flowPickPicture(n);
        else if (what === "library") this.flowLibPick(n);
        else if (what === "faces") this.flowFindFaces(n);
        else if (what === "open" && n.rec) this.detail = n.rec;
        else if (what === "i2i" && n.rec) this.useAsStart(n.rec);
        else if (what === "text") this.flowTextEdit(n);
      },
      // 🔤 Change the text in a step's picture: picture models can't spell, so it goes to Image to image → 🔤 Text &
      // balloons (Find the text → Clear it → Type, in a real font), the writing found straight away
      async flowTextEdit(n) {
        const path = n.type === "pic" ? n.path : (n.rec && n.rec.path) || n.result || "";
        if (!path) return (n.status = "Run the chain first: then 🔤 Change the text in its picture");
        Object.assign(this.form, { init_image: path, use_init_size: true });
        this.detail = null;
        await this.openI2I();
        this.pickI2iMode("text");
        await this.$nextTick();
        this.i2iTxFind();
      },
      flowDuplicate(n) {  // ⧉ a copy of the step (its settings, not its picture or cables) just below it
        const { id, x, y, result, rec, status, lastSig, ...rest } = n;
        const copy = this.flowAdd(n.type, { x: x + 30, y: y + 40 }, false);
        Object.assign(copy, JSON.parse(JSON.stringify(rest)));
        this.flow.sel = copy.id;
        this.flowSave();
      },
      // 🔍 Face swap → Which face is which?: the faces in the picture coming in, numbered from the left (as Which face
      // counts them); click one to pick it
      flowInPicture(n) {
        const l = this.flow.links.find((x) => x.to === n.id && (x.port || "in") === "in");
        const a = l && this.flow.nodes.find((x) => x.id === l.from);
        if (!a) return "";
        return a.type === "pic" ? a.path || "" : (a.rec && a.rec.path) || (typeof a.result === "string" ? a.result : "") || "";
      },
      async flowFindFaces(n) {
        const path = this.flowInPicture(n);
        if (!path) {
          n.status = "Cable a 🖼 Picture into its In first (or run the chain once), then 🔍 Which face is which?";
          return;
        }
        n.status = "🔍 Finding the faces…";
        try {
          const r = await this.runJob("faceswap_faces", { path });
          const faces = ((r && r.faces) || []).map((f) => f.box).sort((p, q) => (p[0] + p[2]) - (q[0] + q[2]));
          this.flowFaces = { ...this.flowFaces, [n.id]: { path, boxes: faces } };
          n.status = faces.length ? "" : "No faces found in the picture coming in.";
        } catch (e) { n.status = "Couldn't find the faces: " + (e.message || e); }
      },
      flowPickFace(n, i) {
        if (n.which === "each") return;  // (in Replace several people each face already has its letter)  // (each face already has its letter and its photos)
        n.which = "left:" + i;
        this.flowSave();
      },
      flowBypass(n) {  // ⏸ bypass: the picture goes straight through this step (ComfyUI's bypass)
        n.bypass = !n.bypass;
        this.flowSave();
      },
      // ▶ Run this step only: its picture made again (after a settings change: a new edge map, other words), the steps
      // before it re-used when nothing in them changed, the steps after it left as they are
      flowRunStep(n, redo = true) {
        if (this.flow.running) return;
        if (redo) { n.result = ""; n.lastSig = ""; n.override = ""; }
        if (n.off) return (this.flow.msg = "⏻ This workflow is turned off: turn it on first (right-click → ⏻).");
        return this.flowRun({ resume: true, until: n.id });
      },
      // ⏻ a whole workflow off / on: every step cabled to this one (a chain on the left runs without the one on the right)
      flowGroupOff(n, off = !n.off) {
        const ids = Logic.group(n.id, this.flow.links);
        for (const x of this.flow.nodes) if (ids.has(x.id)) x.off = off;
        this.flow.msg = off ? `⏻ ${ids.size} step${ids.size === 1 ? "" : "s"} turned off: ▶ Run chain runs the other workflows only.` : "⏻ Turned on again.";
        this.flowSave();
      },
      // ⏻ the workflows of the picked steps (⬚ Select, or ⇧-click titles) off / on in one click
      // ▦ QR code step: drawn here, sharp squares (no smoothing), on mid-grey (#808080, QR Code Monster v2's tip) or white
      flowQrCanvas(n, side = 768) {
        const rows = Logic.qrModules(n.prompt, n.qrLevel || "H");
        if (!rows || typeof document === "undefined") return null;
        const c = document.createElement("canvas"); c.width = c.height = side;
        const x = c.getContext("2d"), { cell, at } = Logic.qrLayout(rows.length, side);
        x.imageSmoothingEnabled = false;
        x.fillStyle = n.qrGray === false ? "#ffffff" : "#808080"; x.fillRect(0, 0, side, side);
        x.fillStyle = "#ffffff";  // (the quiet zone and light squares white, so a scanner finds the code)
        x.fillRect(at - cell * 2, at - cell * 2, cell * (rows.length + 4), cell * (rows.length + 4));
        x.fillStyle = "#000000";
        rows.forEach((row, r) => row.forEach((d, col) => { if (d) x.fillRect(at + col * cell, at + r * cell, cell, cell); }));
        return c;
      },
      flowQrPreview(n) {
        const key = [n.prompt, n.qrLevel || "H", n.qrGray !== false].join("|");
        this._qrPrev = this._qrPrev || new Map();
        if (!this._qrPrev.has(key)) {
          let url = "";
          try { const c = this.flowQrCanvas(n, 192); url = c ? c.toDataURL("image/png") : ""; } catch (e) { url = ""; }
          if (this._qrPrev.size > 40) this._qrPrev.clear();
          this._qrPrev.set(key, url);
        }
        return this._qrPrev.get(key);
      },
      flowQrOwn(n) {  // 🖼 a QR code you already have: the step becomes a 🖼 Picture step (its cables stay) and asks for it
        if (!n || this.flow.running) return;
        n.type = "pic"; n.path = ""; n.result = ""; n.lastSig = "";
        this.flowSave();
        if (this.flowPickPicture) this.flowPickPicture(n);
      },
      async flowQrSave(n) {
        const c = this.flowQrCanvas(n, 768);
        if (!c) throw new Error("▦ QR code: write the web address or words it should open");
        const rec = await call("adjust_save", { data_b64: c.toDataURL("image/png").split(",")[1], editor: "QR code",
                                                adjust: { text: String(n.prompt || "").slice(0, 300), level: n.qrLevel || "H", gray: n.qrGray !== false } });
        return rec.path;
      },
      flowCanvasBottom() {  // how far down the steps on the canvas really reach (a Make or Edit step is far taller than 380 px)
        const tall = (n) => {
          const el = typeof document !== "undefined" && document.querySelector(`[data-flow-node="${n.id}"]`);
          const h = (el && el.offsetHeight) || (this._flowSizes && (this._flowSizes.get(n.id) || [])[1]) || (n.h > 0 ? n.h : 0);
          return n.y + Math.max(340, h || 0);
        };
        return this.flow.nodes.length ? Math.max(...this.flow.nodes.map(tall)) : 0;
      },
      flowTplPref(key, v) { try { localStorage.setItem("protoart." + key, JSON.stringify(v)); } catch (e) { /* (only remembered) */ } },
      flowPickedGroups() {
        const ids = this.flowUi.picked.length ? this.flowUi.picked : (this.flow.sel != null ? [this.flow.sel] : []);
        const all = new Set();
        for (const id of ids) Logic.group(id, this.flow.links).forEach((x) => all.add(x));
        return all;
      },
      flowPickedOff(off) {
        const all = this.flowPickedGroups();
        if (!all.size) return;
        if (off == null) off = !this.flow.nodes.filter((n) => all.has(n.id)).every((n) => n.off);
        for (const n of this.flow.nodes) if (all.has(n.id)) n.off = off;
        const k = Logic.groups(this.flow.nodes.filter((n) => all.has(n.id)), this.flow.links).length;
        this.flow.msg = off ? `⏻ ${k} workflow${k === 1 ? "" : "s"} turned off (${all.size} steps): ▶ Run chain runs the others.` : `⏻ ${k} workflow${k === 1 ? "" : "s"} turned on again.`;
        this.flowSave();
      },
      flowStopAll() {  // ■ Stop everything: the step running now and every chain waiting in the queue
        const k = (this.flow.pending || []).length;
        this.flow.pending.splice(0);
        this.flowStop();
        this.flow.msg = k ? `■ Stopped, and ${k} queued chain${k === 1 ? "" : "s"} taken out of the queue.` : "■ Stopped.";
      },
      flowLastSeed() {  // 🎲 the seed of the last picture the chain made (to keep a result's look while changing words)
        const n = [...this.flow.nodes].reverse().find((x) => x.rec && x.rec.seed != null);
        return n ? n.rec.seed : null;
      },
      flowRedo(n) {  // ↻ make this step (and the ones after it) again on the next run
        n.result = ""; n.lastSig = ""; n.override = "";
        this.flowSave();
      },
      // ---- save / open a chain as a .json file (to keep, or to share)
      flowExport() {
        const nodes = this.flow.nodes.map(({ rec, status, result, lastSig, path, ...n }) => n);
        const blob = new Blob([JSON.stringify({ kind: "protoart_chain", version: 1, nodes, links: this.flow.links }, null, 1)], { type: "application/json" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "chain.protoart-chain.json";
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 4000);
      },
      // ⭐ My chains: saved on this Mac (~/.protoartstudio/chains), listed in 📚 Templates → ⭐ My chains
      flowChainData() {
        return { kind: "protoart_chain", version: 1, nodes: this.flow.nodes.map(({ rec, status, result, lastSig, path, before, resultMask, resultText, ...n }) => n), links: this.flow.links };
      },
      async flowMineLoad() {
        let list;
        try { list = (await call("chain_list", {})).chains || []; } catch { list = []; }
        this.flow.mine = this.flowMineSorted(list);
      },
      // ⭐ My chains in your order (drag a card onto another to move it): kept on this Mac as a list of names; a chain
      // that isn't in it yet (just saved, or opened from a workflow) comes first, newest first as the list gives them
      flowMineSorted(list) {
        const order = loadJSON("protoart.mineOrder", []) || [];
        const at = new Map(order.map((n, i) => [n, i]));
        const fresh = list.filter((c) => !at.has(c.name)), known = list.filter((c) => at.has(c.name));
        known.sort((a, b) => at.get(a.name) - at.get(b.name));
        return [...fresh, ...known];
      },
      flowMineKeepOrder() { saveJSON("protoart.mineOrder", this.flow.mine.map((c) => c.name)); },
      // 📁 Folders in My chains (like Procreate's stacks): drop a chain onto the middle of another to put both in a new
      // folder, onto a folder to add it; open a folder to see them, ⤴ or drag one onto “My chains” to take it out,
      // 📤 Unstack to empty it. Kept on this Mac: [{id, name, items: [chain names]}]
      flowFolders() { return this.flowUi.folders || (this.flowUi.folders = loadJSON("protoart.mineFolders", []) || []); },
      flowFoldersSave(list) {
        const have = new Set(this.flow.mine.map((c) => c.name));
        list = list.map((f) => ({ ...f, items: f.items.filter((n) => have.has(n) || !this.flow.mine.length) })).filter((f) => f.items.length >= 2);
        this.flowUi.folders = list;
        saveJSON("protoart.mineFolders", list);
        if (this.flowUi.mineFolder && !list.some((f) => f.id === this.flowUi.mineFolder)) this.flowUi.mineFolder = "";
      },
      flowFolderOf(name) { return this.flowFolders().find((f) => f.items.includes(name)) || null; },
      flowMineView() {  // what the grid shows: inside a folder, its chains; else folders (where their first chain is) and loose chains
        const fid = this.flowUi.mineFolder;
        const byName = new Map(this.flow.mine.map((c) => [c.name, c]));
        if (fid) {
          const f = this.flowFolders().find((x) => x.id === fid);
          return f ? f.items.map((n) => byName.get(n)).filter(Boolean).map((c) => ({ kind: "chain", key: c.name, c })) : [];
        }
        const out = [], shown = new Set();
        for (const c of this.flow.mine) {
          const f = this.flowFolderOf(c.name);
          if (!f) out.push({ kind: "chain", key: c.name, c });
          else if (!shown.has(f.id)) {
            shown.add(f.id);
            out.push({ kind: "folder", key: "📁" + f.id, f, chains: f.items.map((n) => byName.get(n)).filter(Boolean) });
          }
        }
        return out;
      },
      flowFolderMake(a, b) {  // 📁 a chain dropped on another: both in a new folder (where the one dropped on was)
        const list = this.flowFolders().map((f) => ({ ...f, items: f.items.filter((n) => n !== a && n !== b) }));
        const id = "f" + Date.now().toString(36);
        list.push({ id, name: "Folder " + (list.length + 1), items: [b, a] });
        this.flowFoldersSave(list);
        this.flow.msg = `📁 “${a}” and “${b}” are in a new folder: click it to open it, right-click to rename it or unstack it.`;
        return id;
      },
      flowFolderAdd(fid, name) {  // 📁 a chain dropped on a folder
        const list = this.flowFolders().map((f) => ({ ...f, items: f.items.filter((n) => n !== name) }));
        const f = list.find((x) => x.id === fid);
        if (!f) return;
        f.items.push(name);
        this.flowFoldersSave(list);
        this.flow.msg = `📁 “${name}” moved into ${f.name}.`;
      },
      flowFolderTakeOut(name) {  // ⤴ back to My chains (a folder left with one chain empties itself)
        this.flowFoldersSave(this.flowFolders().map((f) => ({ ...f, items: f.items.filter((n) => n !== name) })));
        this.flow.msg = `⤴ “${name}” is back in My chains.`;
      },
      flowFolderUnstack(fid) {  // 📤 every chain back in My chains, the folder gone
        this.flowUi.mineCtx = null;
        const f = this.flowFolders().find((x) => x.id === fid);
        this.flowFoldersSave(this.flowFolders().filter((x) => x.id !== fid));
        if (f) this.flow.msg = `📤 ${f.name} unstacked: its ${f.items.length} chains are back in My chains.`;
      },
      flowFolderRename(fid, name) {
        name = String(name || "").trim().slice(0, 60);
        if (!name) return;
        this.flowFoldersSave(this.flowFolders().map((f) => f.id === fid ? { ...f, name } : f));
      },
      flowFolderRenameAsk(f) {
        this.flowUi.mineCtx = null;
        this.flowUi.folderRename = { id: f.id, value: f.name };
      },
      flowMineCenter(e) {  // the middle third of a card: drop here = put together in a folder (the edges move it)
        const box = e.currentTarget.getBoundingClientRect();
        const x = (e.clientX - box.left) / Math.max(1, box.width);
        return x > 0.34 && x < 0.66;
      },
      // 📁 “Are you sure?” before a drop makes or fills a folder (a drop a little off the edge used to merge two chains
      // when you only meant to move one). Moving is never asked.
      flowMergeAskOn() { return loadJSON("protoart.mineAskMerge", true) !== false; },
      flowMergeAskToggle() { saveJSON("protoart.mineAskMerge", !this.flowMergeAskOn()); this.flowUi.mineCtx = null; },
      flowMergeAsk(ask) {
        if (!this.flowMergeAskOn()) return this.flowMergeDo(ask);
        this.flowUi.mergeAsk = { ...ask, name: ask.fid ? "" : "Folder " + (this.flowFolders().length + 1), never: false };
      },
      flowMergeDo(ask) {
        ask = ask || this.flowUi.mergeAsk;
        this.flowUi.mergeAsk = null;
        if (!ask) return;
        if (ask.never) saveJSON("protoart.mineAskMerge", false);
        if (ask.fid) return this.flowFolderAdd(ask.fid, ask.from);
        const id = this.flowFolderMake(ask.from, ask.to);
        if (ask.name && ask.name.trim()) this.flowFolderRename(id, ask.name);
      },
      flowMergeJustMove() {  // ↔ “No, just move it here”
        const a = this.flowUi.mergeAsk;
        this.flowUi.mergeAsk = null;
        if (!a || a.fid) return;
        if (this.flowFolderOf(a.from)) this.flowFolderTakeOut(a.from);
        this.flowMineMove(a.from, a.to, false);
        this.flow.msg = `↔ “${a.from}” moved next to “${a.to}”.`;
      },
      flowMineDragStart(e, c) {
        if (this.flowUi.mineRename) return e.preventDefault();
        this.flowUi.mineDrag = c.name;
        e.dataTransfer.effectAllowed = "move";
        try { e.dataTransfer.setData("text/plain", c.name); } catch {}
      },
      flowMineDragOver(e, c) {
        if (!this.flowUi.mineDrag || this.flowUi.mineDrag === c.name) return;
        e.preventDefault();
        e.dataTransfer.dropEffect = "move";
        const box = e.currentTarget.getBoundingClientRect();
        const stack = !this.flowUi.mineFolder && !this.flowUi.mineDragFolder && this.flowMineCenter(e);  // (📁 only on the main page, not for a folder)
        this.flowUi.mineOver = { name: c.name, after: e.clientX > box.left + box.width / 2, stack };
      },
      flowMineDrop(e, c) {
        const from = this.flowUi.mineDrag, over = this.flowUi.mineOver, dragFolder = this.flowUi.mineDragFolder;
        this.flowMineDragEnd();
        if (!from || from === c.name) return;
        e.preventDefault();
        if (over && over.name === c.name && over.stack) return this.flowMergeAsk({ from, to: c.name });
        const fid = this.flowUi.mineFolder;
        if (fid) {  // inside a folder: change the order of its chains
          const list = this.flowFolders().map((f) => ({ ...f, items: f.items.slice() }));
          const f = list.find((x) => x.id === fid);
          if (!f || !f.items.includes(from)) return;
          f.items.splice(f.items.indexOf(from), 1);
          let j = f.items.indexOf(c.name);
          if (j < 0) return;
          if (over && over.after) j += 1;
          f.items.splice(j, 0, from);
          return this.flowFoldersSave(list);
        }
        if (dragFolder) {  // 📁 a whole folder moved: its chains go together, where it was dropped
          const f = this.flowFolders().find((x) => x.id === dragFolder);
          if (!f || f.items.includes(c.name)) return;
          const after = !!(over && over.name === c.name && over.after);
          const items = after ? f.items.slice().reverse() : f.items;
          for (const n of items) this.flowMineMove(n, c.name, after);
          this.flow.msg = `📁 ${f.name} moved.`;
          return;
        }
        if (this.flowFolderOf(from)) this.flowFolderTakeOut(from);
        this.flowMineMove(from, c.name, !!(over && over.name === c.name && over.after));
      },
      flowFolderDragOver(e, f) {
        if (!this.flowUi.mineDrag || this.flowUi.mineDragFolder || f.items.includes(this.flowUi.mineDrag)) return;
        e.preventDefault();
        this.flowUi.mineOver = { name: "📁" + f.id, stack: true };
      },
      flowFolderDrop(e, f) {
        const from = this.flowUi.mineDrag;
        this.flowMineDragEnd();
        if (!from) return;
        e.preventDefault();
        this.flowMergeAsk({ from, fid: f.id, folder: f.name });
      },
      flowFolderDragStart(e, f) {  // a whole folder dragged: moves where it sits, all its chains together
        this.flowUi.mineDrag = f.items[0];
        this.flowUi.mineDragFolder = f.id;
        e.dataTransfer.effectAllowed = "move";
        try { e.dataTransfer.setData("text/plain", f.name); } catch {}
      },
      flowMineHomeOver(e) {  // “⭐ My chains” in a folder's top line: drop a chain there to take it out
        if (!this.flowUi.mineDrag) return;
        e.preventDefault();
        this.flowUi.mineOver = { name: "🏠", stack: false };
      },
      flowMineHomeDrop(e) {
        const from = this.flowUi.mineDrag;
        this.flowMineDragEnd();
        if (!from) return;
        e.preventDefault();
        this.flowFolderTakeOut(from);
      },
      flowMineDragEnd() { this.flowUi.mineDrag = ""; this.flowUi.mineDragFolder = ""; this.flowUi.mineOver = null; },
      flowMineMove(name, target, after = false) {  // (also what the drop does, so it can be tested)
        const list = this.flow.mine.slice();
        const i = list.findIndex((c) => c.name === name);
        if (i < 0) return;
        const [c] = list.splice(i, 1);
        let j = list.findIndex((x) => x.name === target);
        if (j < 0) return;
        if (after) j += 1;
        list.splice(j, 0, c);
        this.flow.mine = list;
        this.flowMineKeepOrder();
      },
      flowSaveMineAsk(name) {
        this.flowUi.saveName = (typeof name === "string" && name) || this.flow.name || "";
        this.flowUi.saving = true;
        this.$nextTick(() => { const i = document.querySelector(".flow-save-name"); if (i) i.focus(); });
      },
      async flowSaveMine(name, source = "", quiet = false) {
        name = String(name || "").trim();
        if (!name || !this.flow.nodes.length) return;
        try {
          if (!source && this.flow.offerSource && name === this.flowUi.saveName) source = this.flow.offerSource;
          const r = await call("chain_save", { name, chain: this.flowChainData(), source });
          this.flow.offer = this.flow.offer === "save" ? "" : this.flow.offer;
          this.flow.offerSource = "";
          this.flow.name = r.name;
          this.flowUi.saving = false;
          await this.flowMineLoad();
          if (!quiet) this.flow.msg = `⭐ Saved as “${r.name}”: it's in 📚 Templates → ⭐ My chains.`;
          return r.name;
        } catch (e) { this.flow.msg = "⚠ " + e.message; }
      },
      async flowOpenMine(c) {
        if (this.flow.running) return;
        // ＋ Keep the steps already on the canvas: stack it under them (and, with 🔗, cabled from their last picture),
        // the same as a ready-made template, so "real → cartoon" then "copy a pose" runs as one chain
        if (this.flow.tplAdd && this.flow.nodes.length) return this.flowMineAdd(c, this.flow.tplJoin === true);
        try {
          const j = await call("chain_get", { name: c.name });
          if (this.flowImportText(JSON.stringify(j))) {
            this.flow.name = c.name;
            this.flow.tpl = false;
            this.flow.msg = `⭐ ${c.name} opened.` + (this.flow.nodes.some((n) => n.type === "pic") ? " Choose your picture in the 🖼 step, then ▶ Run chain." : " ▶ Run chain when ready.");
          }
        } catch (e) { this.flow.msg = "⚠ " + e.message; }
      },
      // ⭐ My chains, right-click: open, add under the canvas, rename, duplicate, save as a file, remove
      flowMineCtx(e, c) {
        const box = e.currentTarget.closest(".flow-templates").getBoundingClientRect();
        this.flowUi.mineCtx = { c, x: e.clientX - box.left, y: e.clientY - box.top };
      },
      flowMineRenameStart(c) { this.flowUi.mineCtx = null; this.flowUi.mineRename = { name: c.name, value: c.name }; },
      async flowMineRename() {
        const r = this.flowUi.mineRename;
        if (!r || !r.value.trim()) return;
        try {
          const got = await call("chain_rename", { name: r.name, new: r.value.trim() });
          if (this.flow.name === r.name) this.flow.name = got.name;
          const c = this.flow.mine.find((x) => x.name === r.name);  // (it keeps its place in your order)
          if (c) { c.name = got.name; this.flowMineKeepOrder(); }
          this.flowFoldersSave(this.flowFolders().map((f) => ({ ...f, items: f.items.map((n) => n === r.name ? got.name : n) })));  // 📁
          this.flowUi.mineRename = null;
          await this.flowMineLoad();
        } catch (e) { this.flow.msg = "⚠ " + e.message; }
      },
      async flowMineDuplicate(c) {
        this.flowUi.mineCtx = null;
        try { const got = await call("chain_duplicate", { name: c.name }); this.flow.msg = `⧉ Copied as “${got.name}”.`; } catch (e) { this.flow.msg = "⚠ " + e.message; }
        await this.flowMineLoad();
      },
      async flowMineExport(c) {
        this.flowUi.mineCtx = null;
        try {
          const j = await call("chain_get", { name: c.name });
          const blob = new Blob([JSON.stringify(j, null, 1)], { type: "application/json" });
          const a = document.createElement("a");
          a.href = URL.createObjectURL(blob);
          a.download = c.name.replace(/[^\w\- ]+/g, "_") + ".chain.json";
          a.click();
          setTimeout(() => URL.revokeObjectURL(a.href), 2000);
        } catch (e) { this.flow.msg = "⚠ " + e.message; }
      },
      // ＋ under what's on the canvas, new step ids. join: its first 🖼 Picture (the one cabled into a step's main In) is
      // replaced by a cable from the canvas chain's last picture (the step whose Out goes nowhere, furthest right), so
      // two saved chains stack into one; without it, the two run side by side as workflows of their own
      async flowMineAdd(c, join = false) {
        this.flowUi.mineCtx = null;
        if (this.flow.running) return;
        try {
          const j = await call("chain_get", { name: c.name });
          const ends = join ? this.flow.nodes.filter((x) => !x.off && x.type !== "pic" && Logic.type(x.type).out === "picture" && !this.flow.links.some((l) => l.from === x.id)) : [];
          const tail = ends.sort((a, b) => b.x - a.x || b.y - a.y)[0] || null;
          const top = this.flow.nodes.length ? this.flowCanvasBottom() + 40 : 0;
          const ids = {};
          const nodes = (j.nodes || []).filter((n) => n && TYPES.some((t) => t.id === n.type)).map((n) => {
            ids[n.id] = "n" + this.flow.next++;
            return { ...Mixin.nodeDefaults(), ...n, id: ids[n.id], x: +n.x || 0, y: (+n.y || 0) + top, result: "", lastSig: "", status: "" };
          });
          const links = [];
          for (const l of j.links || []) if (ids[l.from] && ids[l.to]) links.push({ ...l, from: ids[l.from], to: ids[l.to] });
          const main = (n) => links.some((l) => l.from === n.id && (!l.port || l.port === "in"));
          const pics = nodes.filter((n) => n.type === "pic" && links.some((l) => l.from === n.id));
          const first = tail ? (pics.find(main) || pics[0] || null) : null;
          this.flow.nodes.push(...nodes.filter((n) => n !== first));
          for (const l of links) this.flow.links.push(first && l.from === first.id ? { ...l, from: tail.id } : l);
          this.flow.tpl = false;
          const needPic = nodes.some((n) => n.type === "pic" && n !== first);
          this.flow.msg = first
            ? `⭐ ${c.name} added: it starts from the last picture of your chain (${this.flowTitle(tail)}).` + (needPic ? " Choose the other pictures in its 🖼 steps." : "") + " ▶ Run chain runs both."
            : `⭐ ${c.name} added under the canvas: its own workflow (cable a step's Out into one of its steps to join them).`;
          this.flowSave();
        } catch (e) { this.flow.msg = "⚠ " + e.message; }
      },
      async flowDeleteMine(c) {
        if (!(await this.confirmAsk(`Remove “${c.name}” from My chains?`, "Only the saved chain goes; your pictures and models stay.", "Remove"))) return;
        try { await call("chain_delete", { name: c.name }); } catch (e) { this.flow.msg = "⚠ " + e.message; }
        await this.flowMineLoad();
        this.flowFoldersSave(this.flowFolders());  // 📁 (a folder left with one chain empties itself)
      },
      flowImportText(text) {
        let j;
        try { j = JSON.parse(text); } catch { j = null; }
        if (j && typeof j === "object" && j.kind !== "protoart_chain" && Object.keys(j).length) return this.flowImportComfy({ text });  // a ComfyUI workflow?
        if (!j || j.kind !== "protoart_chain" || !Array.isArray(j.nodes) || !Array.isArray(j.links)) {
          this.flow.msg = "⚠ That isn't a chain file (save one with ⤓ Save) or a ComfyUI workflow."; return false;
        }
        const nodes = j.nodes.filter((n) => n && typeof n.id === "string" && TYPES.some((t) => t.id === n.type))
          .map((n) => ({ ...Mixin.nodeDefaults(), ...n, x: +n.x || 0, y: +n.y || 0, result: "", lastSig: "" }));
        const ids = new Set(nodes.map((n) => n.id));
        const links = [];
        for (const l of j.links) if (ids.has(l.from) && ids.has(l.to) && !Logic.canLink(nodes, links, l.from, l.to, l.port || "in"))
          links.push(l.port && l.port !== "in" ? { from: l.from, to: l.to, port: l.port } : { from: l.from, to: l.to });
        const next = 1 + Math.max(0, ...nodes.map((n) => parseInt(String(n.id).replace(/\D/g, ""), 10) || 0));
        Object.assign(this.flow, { nodes, links, next, msg: "Chain opened: models that aren't on this Mac show a ⚠ on their step." });
        const ui = this.flowUi || {};
        if (ui.importName) {  // a chain file dropped or opened: kept only if you say so (⭐ Save as a preset…)
          this.flow.offerName = String(j.name || ui.importName).replace(/\.json$/i, "").replace(/[_]+/g, " ").trim();
          this.flow.offer = "save";
          ui.importName = "";
        }
        this.flowSave();
        return true;
      },
      // ComfyUI workflow → steps (backend/comfy_chain.py reads it; nothing is run): samplers → Make / Redraw, loaded
      // pictures → Picture, upscale / face / background nodes → Tool. Each step gets the closest model of yours that can
      // do it (same name first); what has no counterpart here is listed.
      async flowImportComfy(src) {
        let r;
        try {
          r = await call("comfy_chain", src);
        } catch (e) {
          this.flow.msg = "⚠ " + e.message;
          return false;
        }
        if (r && r.video) return this.flowImportVideo(r.video);
        Object.assign(this.flow, { nodes: [], links: [] });
        const notes = [], byStep = {}, depth = {};
        const pick = (type, name) => {
          const list = this.flowModels(type);
          if (name) {
            const short = String(name).split(/[\\/]/).pop();  // (Windows workflows keep their folder: "Flux 2 Klein\\x.safetensors")
            const want = short.toLowerCase().replace(/\.(safetensors|ckpt|gguf|sft)$/, "");
            const m = list.find((x) => (x.label || "").toLowerCase().includes(want) || String(x.path || x.id).toLowerCase().includes(want));
            if (m) return m.id;
            const fam = Logic.familyOf(want);  // (a Klein file is never matched to an SD 1.5 one by shared words like “real”)
            const near = Logic.closest(want, fam ? list.filter((x) => x.family === fam) : list, (x) => (x.label || "") + " " + String(x.path || x.own_file || ""));
            const size = /klein/.test(want) && (/9b/.test(want) ? "9b" : /4b/.test(want) ? "4b" : "");
            const same = near || (size && list.find((x) => x.family === "flux2" && new RegExp(size, "i").test(x.label + " " + x.id)))
              || (fam && list.find((x) => x.family === fam));
            notes.push(`model “${short}” isn't on this Mac${same ? `: using your ${same.label}${near ? " (the closest name)" : " (the same kind)"}` : ""}`);
            if (same) return same.id;
          }
          return (list[0] || {}).id || "";
        };
        const pickLora = (l, fam) => {  // a workflow's LoRA -> yours: the same name (without its folder), else the closest name of the step's model type
          const short = String(l.name).split(/[\\/]/).pop().replace(/\.safetensors$/i, "");
          const mine = (this.loras || []).filter((y) => !fam || !y.family || y.family === fam);
          const x = (this.loras || []).find((y) => y.name.toLowerCase() === short.toLowerCase()) || Logic.closest(short, mine, (y) => y.name);
          if (x && x.name.toLowerCase() !== short.toLowerCase()) notes.push(`LoRA “${short}”: using your ${x.name} (the closest name)`);
          return x ? { name: x.name, weight: l.weight ?? 1 } : null;
        };
        for (const st of r.steps) {
          // (FLUX.2 Klein image to image: a 🔄 Redraw step since the fast engine's Klein starts from a picture)
          const d = st.from ? (depth[st.from] || 0) + 1 : 0;
          depth[st.id] = d;
          const rowOf = Object.values(byStep).filter((x) => depth[x.sid] === d).length;
          const n = this.flowAdd(st.type, { x: 30 + d * (NODE_W + 110), y: 40 + rowOf * 330 }, false);
          n.sid = st.id;
          byStep[st.id] = Object.assign(n, { sid: st.id });
          if (st.type === "tool") n.tool = st.tool;
          if (st.type === "tool" && st.tool === "canny" && st.low != null) n.opts = { low: st.low, high: st.high };
          if (st.type === "tool" && st.tool === "seedvr2" && st.short_side) n.opts = { short_side: st.short_side, max_side: st.max_side };
          if (st.type === "tool" && st.tool === "enhance" && st.scale) n.opts = { upscale_factor: st.scale };  // (⬆ for a 4× decoder: 4×)
          if (st.type === "edit") {  // FLUX.2 Klein with reference pictures (a depth / edge map, a person…)
            n.model = pick("edit", st.model_name);
            n.prompt = st.prompt || "";
          }
          const famOf = (id) => ((this.flowModels(n.type).find((m) => m.id === id)) || {}).family;
          if (st.type === "pic" && st.picture && !/^clipspace\//.test(st.picture)) notes.push(`choose the picture “${st.picture}” in its 🖼 step`);
          if (st.type === "select") n.words = st.words || "";
          if (st.type === "expand") {  // ↔ a workflow's outpainting: its padding, side by side, and its words
            n.prompt = st.prompt || "";
            const p = Logic.exactPads({ pads: st.pads });
            if (p) {
              n.pads = p;
              const lr = p.left || p.right, tb = p.top || p.bottom;
              n.sides = lr && tb ? "all" : tb ? "tall" : "wide";
              const most = Math.max(...Object.values(p));
              n.amount = [128, 256, 384].reduce((x, y) => Math.abs(y - most) < Math.abs(x - most) ? y : x);
            }
          }
          if (st.type === "edit" && st.area) notes.push("drag ▭ Mark an area on the 🖼 step to say where the change goes");
          if (st.type === "make" || st.type === "redraw" || st.type === "hires") {
            n.model = pick(st.type, st.model_name);
            n.prompt = st.prompt || "";
            if (st.type !== "make" && st.strength != null) n.strength = Math.min(0.9, Math.max(0.1, st.strength));
            if (st.type === "hires" && st.scale) n.scale = st.scale;
            if (st.ref && byStep[st.ref]) {  // 🖼 its IP-Adapter picture: the step's reference
              Object.assign(n, { refOn: true, refScale: st.ref_scale || 0.6 });
              this.flow.links.push({ from: byStep[st.ref].id, to: n.id, port: "ref" });
              notes.push("its IP-Adapter picture became the step's 🖼 reference");
            }
            if (st.guide && byStep[st.guide]) {  // 🦴 its ControlNet: the step's guide, cabled from the picture it follows
              Object.assign(n, { guideOn: true, guideType: st.guide_type || "depth", guideScale: st.guide_scale || 0.8 });
              this.flow.links.push({ from: byStep[st.guide].id, to: n.id, port: "guide" });
              notes.push(`its ControlNet${st.controlnet ? ` “${st.controlnet}”` : ""} became the step's 🦴 guide (${st.guide_type || "depth"}; the app picks its own ControlNet)`);
            }
          }
          if (["make", "redraw", "hires", "edit"].includes(st.type)) {
            if (st.loras && st.loras.length) {  // the step's own LoRAs (switched-off ones aren't listed): yours with the same name
              const got = st.loras.map((l) => ({ l, x: pickLora(l, famOf(n.model)) }));
              n.loras = got.map((g) => g.x).filter(Boolean);
              const missing = got.filter((g) => !g.x).map((g) => String(g.l.name).split(/[\\/]/).pop());
              if (missing.length) notes.push(`LoRA${missing.length > 1 ? "s" : ""} ${missing.join(", ")} not on this Mac (drop ${missing.length > 1 ? "them" : "it"} on the window to add, then to the step)`);
            }
          }
          if (st.from && byStep[st.from]) this.flow.links.push({ from: byStep[st.from].id, to: n.id });
          (st.refs || []).forEach((r, i) => { if (byStep[r]) this.flow.links.push({ from: byStep[r].id, to: n.id, port: ["p2", "p3", "p4"][i] }); });
          if (st.type === "faceswap" && st.face && byStep[st.face]) this.flow.links.push({ from: byStep[st.face].id, to: n.id, port: "face" });  // (ReActor's source image)
        }
        for (const n of this.flow.nodes) delete n.sid;
        const first = r.steps.find((x) => x.type === "make");
        if (first) {  // the first picture's size, seed, steps, guidance and negative go into Create (the Make step uses them)
          const f = this.form;
          if (first.width && first.height) { f.width = Math.round(first.width / 16) * 16; f.height = Math.round(first.height / 16) * 16; }
          if (first.seed != null) f.seed = first.seed;
          if (first.negative_prompt) f.negative_prompt = first.negative_prompt;
          if (!f.prompt && first.prompt) f.prompt = first.prompt;
        }
        if (r.skipped.length) notes.push(`not in the app, left out: ${r.skipped.join(", ")}`);
        this.flowSave();
        if (this.$nextTick) this.$nextTick(() => this.flowUnstack(Object.values(byStep).map((n) => n.id)));
        const ui = this.flowUi || {};
        const wfName = (ui.importName || String(src.path || "").split("/").pop() || "Workflow")
          .replace(/\.(json|zip|png|webp)$/i, "").replace(/[_]+/g, " ").trim();
        ui.importName = "";
        // (not kept by itself any more: ⭐ Save as a preset… beside this message keeps it in ⭐ My chains)
        if (r.steps.length) { this.flow.offer = "save"; this.flow.offerName = wfName; this.flow.offerSource = "ComfyUI workflow"; }
        this.flow.msg = `ComfyUI workflow opened: ${r.steps.length} step${r.steps.length === 1 ? "" : "s"}.` +
          (notes.length ? " " + [...new Set(notes)].join(" · ") + "." : "") +
          (r.notes.length ? " " + r.notes.join(" · ") + "." : "");
        return true;
      },
      // 🎬 a MiniMax-H3 video workflow: its prompt, length and LoRAs go into 🎬 Video (the start picture is chosen there)
      flowImportVideo(v) {
        const vid = this.vid;
        if (!vid) { this.flow.msg = "⚠ That's a video workflow: open it from 🎬 Video."; return false; }
        if (v.prompt) vid.prompt = v.prompt;
        if (v.seconds) vid.seconds = Math.max(2, Math.min(10, Math.round(v.seconds)));
        const notes = [], have = (this.loras || []).filter((l) => l.family === "h3");
        for (const l of v.loras || []) {
          if (/turbo|8step|lightning|pdmd/i.test(l.name)) continue;  // (the app has its own speed-up)
          const x = have.find((y) => y.name.toLowerCase() === String(l.name).toLowerCase());
          if (x && !vid.loras.some((y) => y.name === x.name)) vid.loras.push({ name: x.name, weight: l.weight ?? 1 });
          else if (!x) notes.push(`LoRA “${l.name}” isn't on this Mac`);
        }
        if (this.vidSave) this.vidSave();
        if (this.openVideo) this.openVideo(); else this.tab = "video";
        this.status = "🎬 Video workflow opened in Video: " + (v.first ? `choose your start picture (it used “${v.first}”), ` : "") +
          "check the words, then 🎬 Make" + (notes.length ? " · " + notes.join(" · ") : "");
        this.flow.msg = "🎬 That was a video workflow (MiniMax-H3): its words and LoRAs are in the 🎬 Video tab.";
        return true;
      },
      flowImportFile(e) {
        const file = e.target.files && e.target.files[0];
        e.target.value = "";
        if (!file) return;
        this.flowUi.importName = file.name;
        if (!/\.json$/i.test(file.name)) return this.flowImportComfy({ path: window.bee.pathForFile(file) });  // a picture with its workflow
        const r = new FileReader();
        r.onload = () => this.flowImportText(String(r.result || ""));
        r.readAsText(file);
      },
      // 🔗 a Library picture into Chain: the first empty 🖼 Picture step takes it, or a new Picture step is added
      sendToChain(r, at) {
        const path = r && r.path;
        if (!path) return;
        this.tab = "flow";
        const empty = this.flow.nodes.find((n) => n.type === "pic" && !n.path);
        if (empty) {
          empty.path = path;
          this.flow.msg = "🖼 The picture is in the Picture step.";
        } else {
          const n = this.flowAdd("pic", at, false);
          n.path = path;
          this.flow.msg = this.flow.nodes.length > 1 ? "🖼 Added as a new Picture step: cable its Out into the step that should use it."
            : "🖼 Your picture is in: now add the steps that follow it (📚 Templates or ＋ Add a step).";
        }
        this.flowSave();
        if (this.flowOfferChainOf) this.flowOfferChainOf(path, this.flow.nodes.find((x) => x.type === "pic" && x.path === path));
      },
      // ▭ Mark an area on a 🖼 Picture step: drag a box roughly around a face or a subject. Face swap then changes only the
      // face in it; Edit with words / Redraw / Style only that area (when no 🎯 Select comes before them)
      flowBoxOpen(n) { this.flowUi.box = { id: n.id, path: n.path, b: n.box ? { ...n.box } : null, drag: null }; },
      flowBoxDown(e) {
        const ui = this.flowUi.box, r = e.currentTarget.getBoundingClientRect();
        if (!ui) return;
        const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
        ui.drag = { x, y };
        ui.b = { x0: x, y0: y, x1: x, y1: y };
      },
      flowBoxMove(e) {
        const ui = this.flowUi.box;
        if (!ui || !ui.drag) return;
        const r = e.currentTarget.getBoundingClientRect(), c = (v) => Math.max(0, Math.min(1, v));
        ui.b = { ...ui.b, x1: c((e.clientX - r.left) / r.width), y1: c((e.clientY - r.top) / r.height) };
      },
      flowBoxUp() { const ui = this.flowUi.box; if (ui) ui.drag = null; },
      flowBoxStyle(b) {
        if (!b) return {};
        const p = (v) => (v * 100).toFixed(2) + "%";
        return { left: p(Math.min(b.x0, b.x1)), top: p(Math.min(b.y0, b.y1)), width: p(Math.abs(b.x1 - b.x0)), height: p(Math.abs(b.y1 - b.y0)) };
      },
      flowBoxSave(clear = false) {
        const ui = this.flowUi.box, n = ui && this.flow.nodes.find((x) => x.id === ui.id);
        if (n) {
          const b = ui.b, ok = b && Math.abs(b.x1 - b.x0) > 0.02 && Math.abs(b.y1 - b.y0) > 0.02;
          n.box = !clear && ok ? { x0: Math.min(b.x0, b.x1), y0: Math.min(b.y0, b.y1), x1: Math.max(b.x0, b.x1), y1: Math.max(b.y0, b.y1) } : null;
          this.flow.msg = n.box ? "▭ Area marked: Face swap changes only the face in it, Edit with words / Redraw only that area." : "▭ No area: the whole picture again.";
          this.flowSave();
        }
        this.flowUi.box = null;
      },
      // 🖌 Select by hand (Image to image's selection tools: brush, lasso, box, wand, 👤 subject, 🔍 words…) on a 🖼 Picture
      // step's picture or the picture coming into a 🎯 Select: kept on the step (n.paint), so the next step (✏️ Edit with
      // words, 🔄 Redraw, 🩹 remove…) changes only that part. A painted Select needs no words and runs no model.
      flowPaintOpen(n) {
        const path = n.type === "pic" ? n.path : this.flowInPath(n);
        if (!path) { n.status = "🖌 First a picture: choose one on the 🖼 Picture step before this (or run the chain once)"; return; }
        this._maskStash = this._maskStash || {};
        if (this.mask.data && (this.mask.tab || "i2i") !== "flow") this._maskStash[this.mask.tab || "i2i"] = { data: this.mask.data, for: this.mask.for };
        const kept = n.paint && n.paint.data ? n.paint.data : null;
        Object.assign(this.mask, { data: kept, for: path, tab: "flow" });
        if (!this.mask.tool || ["text", "faces", "subject"].includes(this.mask.tool)) this.mask.tool = "brush";
        this.mask.erase = this.mask.tool === "erase";
        if (n.type === "select" && (n.words || "").trim()) this.selWords = n.words.trim();
        this.mask.subtract = false;
        this.flowUi.paint = { id: n.id, path, kind: n.type };
      },
      flowPaintLoaded(e) {  // the picture's size, then the painting layer over it
        const ui = this.flowUi.paint, im = e && e.target;
        if (ui && im) Object.assign(ui, { w: im.naturalWidth, h: im.naturalHeight });
        this.initMaskCanvas();
      },
      flowPaintImgStyle() {  // the picture as big as fits the window (a small one is shown bigger, to paint on)
        const ui = this.flowUi.paint;
        if (!ui || !ui.w || !ui.h) return {};
        const vw = typeof window !== "undefined" ? window.innerWidth : 1440, vh = typeof window !== "undefined" ? window.innerHeight : 900;
        const k = Math.min(Math.min(860, vw * 0.86) / ui.w, (vh * 0.56) / ui.h, 8);
        return { width: Math.round(ui.w * k) + "px", height: Math.round(ui.h * k) + "px", maxWidth: "none", maxHeight: "none" };
      },
      flowPaintSave(clear = false) {
        const ui = this.flowUi.paint, n = ui && this.flow.nodes.find((x) => x.id === ui.id);
        if (n) {
          const data = !clear && this.mask.tab === "flow" && this.mask.for === ui.path ? this.mask.data : null;
          if (ui.healed && n.type === "pic") n.path = ui.path;  // 🩹 spot-healed: the healed picture is the step's picture now
          n.paint = data ? { data, for: ui.path, at: Date.now() } : null;
          n.status = "";
          this.flow.msg = (ui.healed && n.type === "pic" ? "🩹 Healed picture kept. " : "") + (data ? "🖌 Selection kept: the next step (✏️ Edit with words, 🔄 Redraw…) changes only that part." : "🖌 No selection on this step.");
          this.flowSave();
        }
        this.flowUi.paint = null;
        this.mask.data = null;
        this.sel = null;
      },
      flowLibPick(n) {  // 📚 a Picture step's picture from the Library
        this.openLibPicker("A picture for this Chain step", (r) => { n.path = r.path; this.flowSave(); });
      },
      libDragStart(e, r) {  // a Library picture dragged onto the Chain tab (or its canvas)
        try { e.dataTransfer.setData("text/x-protoart-image", JSON.stringify({ id: r.id, path: r.path })); } catch { /* old drag */ }
      },
      libDropped(e) { return libDropped(e); },
      flowDrop(e) {
        const lib = libDropped(e);
        if (lib) {  // from the Library: onto a Picture step, or a new one where it was dropped
          const el = e.target && e.target.closest && e.target.closest("[data-flow-node]");
          const onto = el && this.flow.nodes.find((x) => String(x.id) === el.dataset.flowNode);
          if (onto && onto.type === "pic") { onto.path = lib.path; this.flowSave(); return; }
          const n = this.flowAdd("pic", this.flowPoint(e), false);
          n.path = lib.path;
          this.flowSave();
          if (this.flowOfferChainOf) this.flowOfferChainOf(lib.path, n);
          return;
        }
        const files = [...(e.dataTransfer?.files || [])].filter((f) => /^image\//.test(f.type));
        const el0 = e.target && e.target.closest && e.target.closest("[data-flow-node]");
        const onto0 = el0 && this.flow.nodes.find((x) => String(x.id) === el0.dataset.flowNode);
        if (files.length && onto0 && onto0.type === "faceswap")  // photos dropped on a Face swap step: its face photos
          return this.flowDropPhotos(e, onto0, onto0.which === "each" ? undefined : -1);
        if (files.length > 1) {  // several pictures at once: a 🖼 Picture step for each, in a column
          const at = this.flowPoint(e);
          files.forEach((f, i) => { const n = this.flowAdd("pic", { x: at.x, y: at.y + i * 330 }, false); n.path = window.bee.pathForFile(f); });
          this.flowSave();
          return;
        }
        const file = [...(e.dataTransfer?.files || [])][0];
        if (!file) return;
        if (/\.(json|zip)$/i.test(file.name)) this.flowUi.importName = file.name;
        if (/\.json$/i.test(file.name)) { const r = new FileReader(); r.onload = () => this.flowImportText(String(r.result || "")); r.readAsText(file); return; }
        if (/\.zip$/i.test(file.name)) return this.flowImportComfy({ path: window.bee.pathForFile(file) });  // a Civitai workflow .zip
        if (/^image\//.test(file.type)) {  // a picture: its ComfyUI workflow if it has one, else a Picture step there
          const path = window.bee.pathForFile(file), at = this.flowPoint(e);
          const el = e.target && e.target.closest && e.target.closest("[data-flow-node]");
          const onto = el && this.flow.nodes.find((x) => String(x.id) === el.dataset.flowNode);
          if (onto && onto.type === "pic") {  // dropped on a 🖼 Picture step: that step's picture, as Choose a picture… does
            onto.path = path;
            this.flow.msg = "";
            this.flowSave();
            return;
          }
          const asPicture = () => { const n = this.flowAdd("pic", at, false); n.path = path; this.flowSave(); };
          call("comfy_chain", { path, probe: true })
            .then((r) => {
              if (r && r.chain && this.flow.nodes.length) {  // (steps on the canvas: never replaced by a drop)
                asPicture();
                this.flow.msg = "ⓘ That picture was made by a chain and has it inside: drop it on an empty canvas to open the chain.";
                return;
              }
              if (r && r.chain) {  // 🔗 a picture a chain made: the chain that made it (its picture steps are empty again)
                if (this.flowImportText(JSON.stringify(r.chain)))
                  this.flow.msg = "🔗 This picture's chain opened: choose the picture in its 🖼 step, then ▶ Run chain. (To use the picture itself instead, drop it on a 🖼 Picture step.)";
                return;
              }
              return r && r.found === false ? asPicture() : this.flowImportComfy({ path });
            }).catch(asPicture);
        }
      },
      // 🔗 a picture a chain made keeps that chain inside it: dragged in from the Library, it can open it again
      async flowOfferChainOf(path, added) {
        let r = null;
        try { r = await call("comfy_chain", { path, probe: true }); } catch { return; }
        if (!r || !r.chain) return;
        const others = this.flow.nodes.filter((x) => x !== added).length;
        const yes = await this.confirmAsk("This picture was made by a chain",
          "Open the chain that made it, with its steps and settings? " + (others ? "It replaces the steps on the canvas (save them first with ⭐ if you want to keep them). " : "") +
          "Or keep it as a picture to start from.", "🔗 Open its chain");
        if (!yes) return;
        if (this.flowImportText(JSON.stringify(r.chain)))
          this.flow.msg = "🔗 The chain that made this picture is open: choose the picture in its 🖼 step (or drop one on it), change what you like, then ▶ Run chain.";
      },
      flowSig(n, inSig, line) {  // what a step's picture depends on: unchanged → its last picture is re-used
        const t = n.tool;
        const tools = n.type !== "tool" ? null : t === "enhance" ? this.post.enh : t === "faces" ? this.faceArgs() : t === "tiled" ? this.tup
          : t === "film" ? this.post.film : t === "cutout" ? this.post.cut : null;
        const f = this.form;
        const usesCreate = ["make", "redraw", "hires", "facedetail"].includes(n.type) && !(n.prompt || "").trim();
        return JSON.stringify([n.type, n.model, n.prompt, ["redraw", "hires", "facedetail"].includes(n.type) ? n.strength : 0, n.type === "hires" ? n.scale : 0,
          n.tool, n.opts || {}, n.path, !!n.bypass, inSig || "", usesCreate ? f.prompt : "", n.type === "make" ? [...((this.flowMakeSize && this.flowMakeSize(n)) ? [this.flowMakeSize(n).w, this.flowMakeSize(n).h] : [f.width, f.height]), f.seed, f.negative_prompt, f.loras] : "", n.vae || "",
          ["edit", "expand", "style"].includes(n.type) ? f.seed : "", n.type === "style" ? n.styleAmount || "balanced" : "", n.type === "edit" ? [n.recipe || "", n.faceRefs !== false, Number(n.picLikeness) || 1, n.recipe === "tf_illusion" ? [Number(n.recipeWeight) || 1.25, n.illusionBw !== false, n.ill || ""] : ""] : "", n.type === "faceswap" ? [f.swap, n.which, n.facePics, n.persons, n.swapModel || "", n.faceback ? [Number(n.facebackAmount ?? 1), !!n.thenHand] : ""] : "", tools, n.loras || [], n.guideOn ? [n.guideType, n.guideScale, n.guideStart || 0, n.guideEnd ?? 1] : "", n.refOn ? n.refScale : "", n.sampler || "",
          n.words || "", n.type === "expand" ? [n.sides, n.amount, Logic.exactPads(n)] : "", ["edit", "style"].includes(n.type) ? [n.speed || "", Number(n.steps) || 0] : "", n.type === "relight" ? this.post.relight : "", n.type === "prompts" ? line : "",
          n.type === "facedetail" ? f.face_detailer : "", n.type === "pic" ? n.box || "" : "", n.type === "qr" ? [n.qrLevel || "H", n.qrGray !== false] : "", n.type === "select" && Number(n.which) ? [n.which, n.of] : "", n.type === "select" && n.keep ? "keep" : "", n.type === "select" && n.facePart && !(n.paint && n.paint.data) ? "face:" + n.facePart : "", ["pic", "select"].includes(n.type) && n.paint ? n.paint.at || 1 : "",
          n.type === "peel" ? [n.describe || "", n.peelOut || "layer", n.peelFill !== false, n.peelFinder || "quick"] : "", n.type === "stack" ? [Logic.layerCount(n), n.layerOpts || {}, !!n.psd] : "",
          n.type === "wrap" ? Logic.wrapPlace(n) : ""]);
      },
      flowLink(from, to, port = "in") {
        const why = Logic.canLink(this.flow.nodes, this.flow.links, from, to, port);
        if (why) { this.flow.msg = "⚠ " + why; return false; }
        this.flow.links.push(port === "in" ? { from, to } : { from, to, port });
        this.flow.msg = "";
        this.flowSave();
        return true;
      },
      flowUnlink(l) {
        if (this.flow.running) return;
        this.flow.links = this.flow.links.filter((x) => !(x.from === l.from && x.to === l.to && (x.port || "in") === (l.port || "in")));
        this.flowSave();
      },
      flowPickPicture(n) {
        this._flowPicFor = n;
        this.$refs.flowPic && this.$refs.flowPic.click();
      },
      flowPicPicked(e) {
        const file = e.target.files && e.target.files[0];
        e.target.value = "";
        if (!file || !this._flowPicFor) return;
        this._flowPicFor.path = window.bee.pathForFile(file);
        this.flowSave();
      },
      flowOpen(n) { if (n.rec) this.detail = n.rec; },
      // ---- ▶ Run: each step in turn, each with the picture from the step feeding it; every result goes to the Library
      // ▶ Run chain. opts.skip: steps with a problem are passed over (⏸ as if bypassed), opts.resume: ▶ Continue: the
      // steps that already finished are re-used, so it carries on from the one that stopped
      async flowRun(opts = {}) {
        if (this.flow.running) return;
        this.flow.offer = "";
        // ▶ one step only (its own picture made again, what comes before it re-used when unchanged): just it and the
        // steps it needs; ⏻ a workflow turned off doesn't run at all
        const need = opts.until ? Logic.upstream(opts.until, this.flow.links) : null;
        let only = opts.only || null, leftOut = [];
        if (!need && !only && !opts.skip && this.flowReadyGroups) {  // ▶ Run chain: a workflow with a ⚠ waits while the ready ones run
          const groups = Logic.groups(this.flow.nodes, this.flow.links), ready = this.flowReadyGroups();
          if (ready.length && ready.length < groups.length) {
            only = new Set(ready.flatMap((g) => [...g]));
            leftOut = this.flow.nodes.filter((n) => !only.has(n.id) && !n.off && !n.bypass && this.flowProblem(n));
          }
        }
        const counts = (n) => !n.off && (!need || need.has(n.id)) && (!only || only.has(n.id));
        const problems = this.flow.nodes.filter(counts).map((n) => [n, this.flowProblem(n)]).filter(([, p]) => p);
        if (!this.flow.nodes.length) return (this.flow.msg = "Add a step first (＋ Make, or ＋ Picture to start from one of yours), or start from a 📚 template.");
        const fixed = problems.find(([n]) => Logic.type(n.type).in !== true);  // a starting step can't be passed over
        const bad = opts.skip ? fixed : problems[0];
        if (bad) {
          this.flow.sel = bad[0].id;
          this.flow.offer = bad === fixed ? "" : "skip";
          return (this.flow.msg = `⚠ ${this.flowTitle(bad[0])}: ${bad[1]}`);
        }
        const skip = new Set(opts.skip ? problems.map(([n]) => n.id) : []);
        const reuse = this.flow.reuse || !!opts.resume;
        if (!(await this.flowDownloadsFirst())) return;
        const steps = Logic.order(this.flow.nodes, this.flow.links).filter(counts);
        if (!steps.length) return (this.flow.msg = "⏻ Every workflow on the canvas is turned off: right-click a step → ⏻ Turn this workflow on.");
        const list = steps.find((n) => n.type === "prompts" && !n.bypass);
        // 📋 a prompt list runs the whole chain once per line (a batch)
        const lines = list ? (list.prompt || "").split("\n").map((x) => x.trim()).filter(Boolean) : [null];
        // 🎲 × variations (as DiffusionBee's number of images): the whole chain again with another seed each time:
        // seed, seed + 1, seed + 2… ("next", from the seed set or a random start) or a new random seed each time
        const vars = opts.until ? 1 : Math.max(1, Math.min(20, Math.round(+this.flow.vars || 1)));
        const seedWas = this.form.seed;
        const base = +seedWas >= 0 ? +seedWas : Math.floor(Math.random() * 2 ** 31);
        const seeds = Array.from({ length: vars }, (_, i) => vars === 1 ? seedWas
          : this.flow.varHow === "random" ? Math.floor(Math.random() * 2 ** 31) : (base + i) % 2 ** 31);
        const runs = lines.flatMap((line) => seeds.map((seed) => ({ line, seed })));
        const sameRun = new Map();  // (a tool step with the same inputs in another variation: its result again)
        Object.assign(this.flow, { running: true, stopped: false, msg: "", run: "" });
        steps.forEach((n) => { n.status = ""; if (!reuse) { n.result = ""; n.lastSig = ""; } });
        let reused = 0, made = 0;
        try {
          for (let ri = 0; ri < runs.length && !this.flow.stopped; ri++) {
            const li = lines.indexOf(runs[ri].line);
            if (vars > 1) this.form.seed = runs[ri].seed;
            this.flow.run = runs.length > 1 ? `${ri + 1} of ${runs.length}` + (vars > 1 ? ` · seed ${runs[ri].seed}` : "") : "";
            const results = new Map(), sigs = new Map(), dead = new Set();
            let k = 0;
            for (const n of steps) {
              if (this.flow.stopped) break;
              k++;
              this.flow.at = n.id;
              n.status = "working…";
              this.status = `🔗 Chain${this.flow.run ? " " + this.flow.run : ""} · step ${k} of ${steps.length}: ${this.flowTitle(n)}`;
              const into = this.flow.links.filter((l) => l.to === n.id);
              const from = (key) => { const l = into.find((x) => (x.port || "in") === key); return l ? results.get(l.from) : null; };
              const src = from("in"), ins = { guide: from("guide"), ref: from("ref"), p2: from("p2"), p3: from("p3"), p4: from("p4"), face: from("face"), style: from("style"), design: from("design"), original: from("original"),
                                              l1: from("l1"), l2: from("l2"), l3: from("l3"), l4: from("l4"), l5: from("l5"), l6: from("l6") };
              const inSig = into.map((l) => (l.port || "in") + "=" + sigs.get(l.from)).join("|");
              const sig = this.flowSig(n, inSig, lines[li]);
              sigs.set(n.id, sig);
              const inLink = into.some((l) => (l.port || "in") === "in");
              if (Logic.type(n.type).in === true && (n.bypass ? !src : (inLink && !src && into.some((l) => (l.port || "in") === "in" && dead.has(l.from))))) {
                dead.add(n.id);  // ⏸ bypassed with nothing coming in (or after one): passed over, nothing handed on
                n.status = n.bypass ? "⏸ bypassed" : "⏸ passed over: the step before it is bypassed with no picture"; continue;
              }
              if ((n.bypass || skip.has(n.id)) && Logic.type(n.type).in === true) {  // ⏸ bypassed: the picture goes straight through
                results.set(n.id, src); n.status = n.bypass ? "⏸ bypassed" : "⏭ skipped this run (" + this.flowProblem(n) + ")"; continue;
              }
              if (vars > 1 && n.type === "tool" && sameRun.has(sig)) {  // 🎲 (the same in every variation)
                results.set(n.id, sameRun.get(sig)); n.status = "♻ same as the variation before"; continue;
              }
              if (reuse && !["pic", "prompts"].includes(n.type) && n.result && n.lastSig === sig) {  // ♻ nothing changed
                results.set(n.id, { path: n.result, mask: n.resultMask || null, keep: !!(n.resultMask && n.type === "select" && n.keep), text: n.resultText || "" });
                n.status = "♻ unchanged, re-used"; reused++; continue;
              }
              let out;
              if (n.type === "pic") out = { path: n.path, box: n.box || null, mask: (n.paint && n.paint.data) || null };
              else if (n.type === "qr") { out = { path: await this.flowQrSave(n) }; n.result = out.path; n.status = "▦ made"; }
              else if (n.override) { out = { path: n.override }; n.status = n.type === "tool" && n.tool === "depth" ? "📌 your adjusted map" : "✏️ your edited picture"; }
              else if (n.type === "prompts") out = { text: lines[li] };
              else {
                let rec = await this.flowStep(n, src, ins);
                if (Array.isArray(rec)) rec = rec[rec.length - 1] || null;
                if (!rec || !(rec.path || rec.text)) { n.status = this.flow.stopped ? "stopped" : "didn't finish"; this.flow.stopped = true; break; }
                out = { path: rec.path || (src && src.path) || "", mask: rec.mask || null, keep: !!(rec.mask && rec.keep), text: rec.text || "",
                        // ▭ an area marked on the picture (0–1 of its size) goes on through steps that keep the framing
                        box: !["make", "expand"].includes(n.type) && src && src.box ? src.box : null };
                n.rec = rec.id != null ? rec : null;
                made++;
              }
              results.set(n.id, out);
              if (vars > 1 && n.type === "tool") sameRun.set(sig, out);
              if (n.type !== "pic") {
                n.result = n.type === "prompts" ? "" : out.path || "";
                n.before = (src && src.path) || "";  // ⇆ what came in, for Before / after
                n.resultMask = out.mask || null;
                n.resultText = out.text || "";
                n.lastSig = sig;
              }
              this.flowSave();
              n.status = n.type === "describe" ? "" : n.type === "select" || n.tool === "depthmask" ? (out.mask ? "🎯 selected" : "") : "";
              if (opts.until && n.id === opts.until) break;  // (▶ this step only: done)
            }
          }
          if (this.flow.stopped && made + reused > 0) this.flow.offer = "resume";
          if (!this.flow.stopped && made) {  // 🔗 like ComfyUI: the chain goes inside the pictures it made (drop one on the canvas to open it)
            const made_paths = this.flow.nodes.filter((n) => n.type !== "pic" && n.result && n.status !== "♻ unchanged, re-used").map((n) => n.result);
            try {
              if (made_paths.length) Promise.resolve(call("chain_embed", { paths: [...new Set(made_paths)], chain: this.flowChainData() })).catch(() => {});
            } catch { /* (a picture without its chain is still the picture) */ }
          }
          if (!this.flow.stopped)
            this.status = `🔗 Chain done${lines.length > 1 ? `: ${lines.length} prompts` : ""}${vars > 1 ? ` × ${vars} variations` : ""}` + (reused ? ` (${reused} unchanged step${reused === 1 ? "" : "s"} re-used)` : "") + " · every picture is in the Library";
          if (!this.flow.stopped && leftOut.length)  // (the workflows with a ⚠ waited)
            this.flow.msg = `✓ Ran the ready workflows. Not run (needs fixing first): ` +
              leftOut.slice(0, 3).map((n) => `${this.flowTitle(n)}: ${this.flowProblem(n)}`).join(" · ") + (leftOut.length > 3 ? ` · and ${leftOut.length - 3} more` : "");
        } catch (e) {
          this.error = e.message;
          const n = this.flow.nodes.find((x) => x.id === this.flow.at);
          if (n) n.status = "⚠ " + e.message;
          this.flow.offer = "resume";
          this.flow.stopped = true;  // (the queue waits: ▶ Run next)
        } finally {
          if (vars > 1) this.form.seed = seedWas;  // (the seed box shows what it showed before)
          Object.assign(this.flow, { running: false, at: null, run: "" });
          if (this.flowQueueNext && (this.flow.pending || []).length) this.flowQueueNext();
        }
      },
      // ＋ Add to queue (while a chain runs, like Create's Generate → Add to queue): the canvas as it is now (steps, words,
      // settings, pictures) waits its turn and runs when the chain running now finishes. ■ Stop (or a step that fails)
      // holds the queue: ▶ Run next starts it again
      flowQueueAdd() {
        if (!this.flow.nodes.length) return;
        const snap = JSON.parse(JSON.stringify({ nodes: this.flow.nodes.map(({ rec, status, enhancing, ...n }) => n), links: this.flow.links }));
        const first = Logic.order(snap.nodes, snap.links).find((n) => n.type !== "pic") || snap.nodes[0];
        const words = ((snap.nodes.find((n) => (n.prompt || "").trim()) || {}).prompt || "").trim().slice(0, 50);
        const label = `${snap.nodes.length} step${snap.nodes.length === 1 ? "" : "s"} · ${words ? "“" + words + (words.length >= 50 ? "…" : "") + "”" : this.flowTitle(first)}`;
        this.flow.pending.push({ ...snap, next: this.flow.next, label, id: Date.now() + Math.random() });
        this.flow.msg = `＋ Queued (${this.flow.pending.length} waiting): it runs when this chain finishes. Change the canvas and press ＋ again to queue another version.`;
      },
      flowQueueRemove(i) { this.flow.pending.splice(i, 1); },
      flowQueueMove(i, d) {  // ↑ a queued chain one place earlier (or later)
        const j = i + d, p = this.flow.pending;
        if (j < 0 || j >= p.length) return;
        p.splice(j, 0, p.splice(i, 1)[0]);
      },
      // 🧠 the model a step uses, by its short name ("FLUX.2 Klein 9B"), or "" (a picture, most tools)
      flowStepModel(n) {
        if (!n) return "";
        const short = (label) => String(label || "").split(" · ")[0].trim();
        if (n.type === "faceswap") {
          if (n.faceback || n.swapModel === "blend") return "Photo blend";
          const list = this.swapModels || [];
          const sm = list.find((m) => m.id === (n.swapModel || (this.form && this.form.swap && this.form.swap.model))) || list[0];  // (the first: the default)
          return sm ? short(sm.label).replace(/^[^\w(]+/, "") : "";
        }
        if (n.type === "hand") return this.editorName ? this.editorName() : "PhotoCraft";
        if (!n.model) return "";
        const m = (this.models || []).find((x) => x.id === n.model);
        return m ? short(m.label) : n.model;
      },
      // ⏳ a queued chain's steps, in the order they run, for its ▸ row: what each does, its model, its words
      flowQueueSteps(q) {
        if (!q || !q.nodes) return [];
        return Logic.order(q.nodes, q.links || []).map((n) => {
          const words = String(n.prompt || n.words || n.describe || "").trim();
          return { id: n.id, title: this.flowTitle(n), model: this.flowStepModel(n), off: !!(n.off || n.bypass),
                   words: words.length > 160 ? words.slice(0, 160) + "…" : words,
                   loras: (n.loras || []).map((l) => l.name.replace(/\.safetensors$/i, "") + (Number(l.weight) && Number(l.weight) !== 1 ? " " + Number(l.weight) : "")),
                   pic: n.type === "pic" && n.path ? String(n.path).split("/").pop() : "",
                   recipe: n.recipe || "" };
        });
      },
      flowQueueModels(q) {  // its models, each once, in the order the steps use them
        const seen = [];
        for (const s of this.flowQueueSteps(q)) if (s.model && !s.off && !seen.includes(s.model)) seen.push(s.model);
        return seen;
      },
      flowQueueNext(force = false) {  // the next queued chain onto the canvas, and run it (not after ■ Stop, unless asked)
        if (!this.flow.pending.length || this.flow.running || (this.flow.stopped && !force)) {
          if (this.flow.pending.length && this.flow.stopped && !force)
            this.flow.msg = `${this.flow.pending.length} queued chain${this.flow.pending.length === 1 ? "" : "s"} waiting: ▶ Run next starts ${this.flow.pending.length === 1 ? "it" : "them"}.`;
          return;
        }
        const q = this.flow.pending.shift();
        Object.assign(this.flow, { nodes: q.nodes.map((n) => ({ ...Mixin.nodeDefaults(), ...n })), links: q.links,
                                   next: Math.max(this.flow.next, q.next || 1), sel: null, stopped: false });
        this.flowSave();
        this.$nextTick(() => setTimeout(() => this.flowRun(), 300));
      },
      // one step: src = what comes into its In ({path, mask, text}), ins = its guide / reference pictures
      async flowStep(n, src, ins = {}) {
        // 🔗 Chain's own job (🛡 a Select set to Keep it: the area is kept and everything else changes)
        const run = (cmd, args, ...rest) => this.runJob(cmd, { ...args, from_chain: true, ...(args && args.mask && src && src.keep ? { mask_keep: true } : {}) }, ...rest);
        const path = src && src.path, said = (src && src.text) || "";
        // 🎯 a Select's mask; else ▭ the area marked on the 🖼 Picture step: only that part changes
        const mask = (src && src.mask) || (src && src.box && ["edit", "redraw", "style", "wrap"].includes(n.type) ? Logic.boxMask(src.box) : null);
        let m = this.models.find((x) => x.id === n.model);
        let words = (n.prompt || "").trim() || said;
        const d = (m && m.defaults) || {};
        const extras = (args) => {  // 🎚 the step's LoRAs, 🦴 its guide, 🖼 its reference, its VAE
          // (SD 1.5 / SDXL: the step's own VAE, else the one its model remembers from Create; never Create's model's)
          args.vae = m && ["sd15", "sdxl"].includes(m.family) && m.engine !== "mlx" ? (n.vae || (this.vaeFor ? this.vaeFor(m) : "")) : "";
          if ((n.loras || []).length) args.loras = n.loras.map((l) => ({ name: l.name, weight: Number(l.weight) || 1 }));
          if (n.guideOn && ins.guide && ins.guide.path) {
            const gtype = this.flowGuideType(n);
            args.control = { type: gtype, scale: Number(n.guideScale) || 0.8, start: Math.max(0, Math.min(0.9, Number(n.guideStart) || 0)),
                             end: Math.max(0.1, Math.min(1, n.guideEnd == null ? 1 : Number(n.guideEnd))), already_map: Logic.isMapFor(ins.guide.path, gtype) };
            args.control_image = ins.guide.path;
          }
          if (n.refOn && ins.ref && ins.ref.path) {
            if (m && m.family === "flux") args.redux = { images: [ins.ref.path], strength: Number(n.refScale) || 0.7 };  // 🧲 FLUX.1 Redux
            else args.ip_adapter = { image: ins.ref.path, scale: Number(n.refScale) || 0.6, kind: "style" };
          }
          return args;
        };
        const fromPicture = (over) => {
          const args = this.createArgs({ model: m.id, init_image: path, i2i_mode: "change", i2i_use_init: true, use_init_size: true,
                                         strength: Number(n.strength) || 0.35, steps: d.steps || this.form.steps, cfg: d.cfg ?? this.form.cfg,
                                         sampler: n.sampler || "", num_images: 1, fast: false, enhance_prompt: false, var_strength: 0,
                                         prompt: words || this.form.prompt, loras: [], ...over });
          delete args.regions; delete args.pose_image; delete args.control; delete args.control_image;
          args.redraw_graft = over.redraw_graft || "all"; args.redraw_cast_fix = !!over.redraw_cast_fix;  // 🌗 🎨 (Redraw steps set them)
          if (mask) args.mask = mask;  // 🎯 after Select: only the selected part is redrawn
          return extras(args);
        };
        if (n.type === "make") {
          // Create's LoRAs only go with a model of the same type (a Z-Image LoRA can't go on ERNIE)
          const args = this.createArgs({ model: m.id, prompt: words || this.form.prompt, steps: d.steps || this.form.steps,
                                         cfg: d.cfg ?? this.form.cfg, sampler: n.sampler || "", num_images: 1, init_image: "",
                                         loras: m.family === this.family ? this.form.loras : [] });
          const own = this.flowMakeSize(n);  // 📐 the step's own size (else Create's)
          if (own) { args.width = own.w; args.height = own.h; args.use_init_size = false; delete args.size_preset; }
          if (n.guideOn) { delete args.pose_image; args.use_init_size = false; }
          return run("generate", extras(args));
        }
        if (n.type === "paint") return this.paintHeadless(path, n.look || "oil", n.paintOpts || {});  // 🖌 in the window itself, no job
        if (n.type === "snapback") {  // 🧲 every unchanged pixel back from the picture before the edit (no model)
          const orig = (ins.original && ins.original.path) || this.flowBeforeOf(n);
          if (!orig) throw new Error("🧲 SnapBack: put it right after a step that changes the picture (or cable the picture from before the edit into its Original)");
          const rec = await run("snapback", { path, original: orig, whole_detail: n.wholeDetail !== false });
          const sb = rec && rec.settings && rec.settings.snapback;
          n.snapMap = (sb && sb.map) || "";
          n.snapInfo = !sb ? "" : sb.how === "kept" ? `🧲 ${Math.round(sb.kept)}% of the picture put back exactly from the original: only the lit part is the model's`
            : sb.how === "same" ? "🧲 Nothing had really changed: the original is back"
            : sb.how === "detail" ? `🧲 The whole picture changed: its new colours stay, with the original's detail back on ${Math.round(sb.kept)}% of it`
            : "🧲 The whole picture changed, so it's left as the model made it";
          return rec;
        }
        if (n.type === "redraw") return run("generate", fromPicture({ redraw_graft: n.graft || "all", redraw_cast_fix: !!n.castFix }));
        if (n.type === "hires") {  // enlarged, then a light redraw at the new size
          const dims = await this.flowDims(path);
          const size = Logic.hiresSize(dims[0], dims[1], n.scale, m.family === "sd15" ? 1536 : 2048);
          return run("generate", fromPicture({ use_init_size: false, width: size.w, height: size.h }));
        }
        if (n.type === "handfix") {  // 🖐 each hand (🦶 foot) cut out with room around it, drawn again, put back
          const part = ["feet", "limbs"].includes(n.part) ? n.part : "hands";
          const box = src && src.box ? [[src.box.x0, src.box.y0, src.box.x1, src.box.y1]] : null;
          if (part === "limbs" && !box) throw new Error("🦵 Fix arms & legs: press ▭ Mark a face or area… on the 🖼 step before it and box the fused arms or legs");
          return run("face_redraw", { path, model: m.id, target: part, strength: Number(n.strength) || 0.5, prompt: (n.prompt || "").trim(),
                                      hand_shape: part === "hands" && n.handShape === true, seed: this.form.seed, ...(part === "limbs" ? { boxes: box } : {}) });
        }
        if (n.type === "facedetail" && Logic.faceFast(m))  // 🎭 a newer model: each face cut out, redrawn lightly, put back
          return run("face_redraw", { path, model: m.id, strength: Number(n.strength) || 0.3, prompt: (n.prompt || "").trim(), seed: this.form.seed });
        if (n.type === "facedetail") {  // 🎭 the picture kept (a touch of change), each face redrawn bigger
          const fd = { ...(this.form.face_detailer || {}), on: true, strength: Number(n.strength) || 0.4, prompt: (n.prompt || "").trim() };
          return run("generate", fromPicture({ strength: 0.05, face_detailer: fd, prompt: this.form.prompt || words || "a photo" }));
        }
        if (n.type === "edit") {
          const ports = ["p2", "p3", "p4"].filter((k) => ins[k] && ins[k].path);
          const refs = ports.map((k) => ins[k].path);
          // 🧩 💪 what each picture brings and its Likeness (as in Image to image → More pictures)
          const roleSay = this.refRoleText ? ports.map((k, i) => this.refRoleText(this.flowPicRole(n, k), i + 2)).filter(Boolean).join(" ") : "";
          if (roleSay) words = [words || (this.flowRecipe(n) ? this.flowRecipe(n).prompt : ""), roleSay].filter(Boolean).join(" ");
          const pick = !this.flowPicRole ? {} : { ref_roles: ports.map((k) => this.flowPicRole(n, k)), cast_fix: !!n.castFix,
                         ...(this.likenessFamily && this.likenessFamily(m.id) ? { ref_weights: ports.map((k) => this.flowPicWeight(n, k)) } : {}),
                         ...(this.picLikenessOn && this.picLikenessOn(m.id) && Math.abs((Number(n.picLikeness) || 1) - 1) > 1e-3 ? { picture_likeness: Number(n.picLikeness) } : {}),
                         ...(this.areaFamily && this.areaFamily(m.id) ? { ref_areas: ports.map((k) => (n.picAreas || {})[k] || "any") } : {}) };
          const r = this.flowRecipe(n), on = !n.recipeLoraOff, lora = r && r.files && on ? this.flowRecipeLora(n) : null;
          if (r && r.files && on && (!this.flowRecipeFile || this.flowRecipeFile(n)) && !lora) throw new Error(`✏️ ${r.label} needs its LoRA, and it couldn't be downloaded: press ⤓ Download in the step (or untick 🎚 its LoRA)`);
          if (this.flowRecipeModel) m = this.flowRecipeModel(n, m);  // (a 9B-only or Qwen-only LoRA runs on its own model)
          if (r && r.prompt_krea2 && this.flowKrea && this.flowKrea(n) && lora && (!words || words === r.prompt)) words = r.prompt_krea2;
          const loras = [...(lora ? [{ name: lora.name, weight: (r.id === "tf_illusion" && Number(n.recipeWeight)) || (r.files && r.files.qwen21 && /^qwen21_/.test(m.id) && r.files.qwen21.weight) || r.weight || 1.0 }] : []), ...(n.loras || []).map((l) => ({ name: l.name, weight: Number(l.weight) || 1 }))];
          const lead = r && r.lead && words && !words.startsWith(r.prompt) ? r.prompt + ", " + words : "";  // 🌊 its trigger word first
          const ip = r && r.id === "tf_illusion" ? await this.flowIllInput(n, path) : path;  // 🌀 the word / shape, or the picture at its Threshold
          return run("edit_words", { edit_model: m.id, ...(n.sampler ? { sampler: n.sampler } : {}), ...(m.id === "h3_image" ? this.h3EditArgs() : {}), ...(this.flowEditSteps ? this.flowEditSteps(n, m) : {}), ...(this.mossTurboArgs ? this.mossTurboArgs(m.id) : {}), init_image: ip,
                                     ...(this.flowKrea && this.flowKrea(n) ? { krea2_kind: this.flowKreaKind(n), krea2_speed: n.krea2Speed === "fast" ? "fast" : "best" } : {}),
                                     prompt: lead || words || (r ? r.prompt : ""), seed: this.form.seed, ...(mask ? { mask } : {}), refs,
                                     ...(loras.length ? { loras } : {}), ...(r ? { recipe: r.id } : {}), ...(r && r.id === "tf_illusion" ? { illusion_bw: n.illusionBw !== false && this.flowIllHow(n) === "pic" && !(n.ill && n.ill.thrOn) } : {}), ...(r && r.id === "tf_illusion" && this.illusionInfo ? { recipe_opts: this.flowIllInfo(n, m) } : {}),
                                     ...(r && r.h3 ? { pose_first: !!r.pose_first, recipe_sampler: r.sampler || "" } : {}),
                                     face_refs: n.faceRefs !== false && refs.length > 0, pixel_keep: this.form.pixel_keep !== false, ...pick,
                                     ...(r && r.set && r.set.keep_faces && !mask ? { keep_faces: true } : {}),  // 🙂 a recipe that needs the person kept (📺 Retro TV-movie still): each face redone close up
                                     ...(n.graft && n.graft !== "all" ? { graft: n.graft } : {}) });
        }
        if (n.type === "style")  // 🎨 the picture coming in redrawn in the style of the one in Style (an edit with a second picture)
          return run("edit_words", { edit_model: m.id, ...(n.sampler ? { sampler: n.sampler } : {}), ...(m.id === "h3_image" ? this.h3EditArgs() : {}), ...(this.flowEditSteps ? this.flowEditSteps(n, m) : {}), ...(this.mossTurboArgs ? this.mossTurboArgs(m.id) : {}), init_image: path,
                                     ...(this.flowKrea && this.flowKrea(n) ? { krea2_kind: this.flowKreaKind(n), krea2_speed: n.krea2Speed === "fast" ? "fast" : "best" } : {}),
                                     prompt: Logic.stylePrompt(n.styleAmount, n.prompt), seed: this.form.seed, ...(mask ? { mask } : {}),
                                     refs: [ins.style && ins.style.path].filter(Boolean) });
        if (n.type === "wrap") {  // 🌀 the design printed on the picture and bent with its shape (Mockup's wrap; no AI)
          const design = ins.design && ins.design.path;
          if (!design && !place.color) throw new Error("🌀 Cable the logo, number or pattern into Wrap onto shape's Design (or turn on 🎨 Colour)");
          const how = Logic.wrapMap(n), place = Logic.wrapPlace(n);
          if (how === "depth") {
            const r = await run("mockup_depth", { path });
            if (!r || !r.depth) throw new Error("🌀 Couldn't read the picture's depth: try Light & shade");
            place.depth = r.depth;
          }
          return call("mockup_save", { product: path, design: design || "", place, area: mask || null });
        }
        if (n.type === "hand") return this.flowHandWait(n, path, ins.original && ins.original.path);
        if (n.type === "faceswap") {  // 🔁 Image to image → Face swap's settings (no model, no prompt)
          const sw = this.form.swap || {};
          if (n.faceback) {  // 🙂 the starting picture's own faces back, each on the face in the same place (no AI, no download)
            // (the original: whatever is cabled into it, else the picture the chain started from, found by itself)
            const orig = (ins.face && ins.face.path) || Logic.chainStart(n.id, this.flow.nodes, this.flow.links);
            if (!orig) throw new Error("🙂 Original face back: the chain doesn't start from a 🖼 Picture, so there's no original face to put back");
            const r = await run("faceswap", { init_image: path, face: orig, which: src && src.box ? Logic.boxWhich(src.box) : "all", swapper: "blend",
                                              by_place: true, amount: Math.max(0.2, Math.min(1, Number(n.facebackAmount ?? 1))), restore: false, consent: true,
                                              occlusion: sw.occlusion === false ? false : true });
            if (!n.thenHand || !r || !r.path) return r;
            return this.flowHandWait(n, r.path, orig);  // ✋ then: touch it up in PhotoCraft (the result and the original open there)
          }
          if (!loadJSON("protoart.swapConsent", false)) {
            const yes = await this.confirmAsk("Face swap: before you start",
              "The first swap downloads the face-swap model (about 0.5 GB). Only swap faces of people who have given you permission, never public figures, and never to deceive or harm anyone. Every result is checked: explicit results aren't saved.\n\nBy pressing I agree, you confirm you'll use it this way. You won't be asked again.", "I agree");
            if (!yes) throw new Error("🔁 Face swap not started");
            saveJSON("protoart.swapConsent", true);
          }
          const more = [2, 3, 4, 5].map((i) => ins["f" + i] && ins["f" + i].path).filter(Boolean);  // more photos of the same person
          const people = n.which === "each" ? Logic.people(n, ins) : null;  // 👥 A1 A2 → face A, B1 → face B…
          if (people && !people.length) throw new Error("👥 Cable a photo into A1 (the 1st face from the left), B1…");
          return run("faceswap", { init_image: path, face: people ? people[0].face : ins.face && ins.face.path, more_faces: more,
                                   ...(people ? { people } : {}), which: people ? "all" : src && src.box ? Logic.boxWhich(src.box) : n.which || "all", boost: sw.boost || 1, swapper: n.swapModel || sw.model || "hyperswap",
                                   restore: sw.restore !== false, consent: true, occlusion: sw.occlusion === false ? false : sw.occlusion === "many" ? "many" : true, region: !!sw.region,
                                   strength: sw.strength ?? 0.5, expression: sw.expression || 0 });
        }
        if (n.type === "expand") {  // ↔ outpainting with FLUX.2 Klein's outpaint LoRA (Image to image → Expand)
          const a = Number(n.amount) || 256;
          const exact = Logic.exactPads(n);  // (a ComfyUI workflow's own padding, side by side)
          const pads = exact || (n.sides === "tall" ? { top: a, bottom: a } : n.sides === "all" ? { left: a, right: a, top: a, bottom: a } : { left: a, right: a });
          return run("edit_words", { init_image: path, prompt: words || "", seed: this.form.seed, outpaint: { left: 0, right: 0, top: 0, bottom: 0, ...pads } });
        }
        if (n.type === "peel" && n.peelOut === "all") {  // 🧅 All into layers: every part named (or selected) peeled in turn,
          // a layered .psd and each layer in the Library, as Image to image's Peel layers; the filled-in background goes on
          const got = await run("chain_peel_layers", { init_image: path, describe: (n.describe || "").trim(),
                                                       mask: (!(n.describe || "").trim() && src && src.mask) || null,
                                                       fill: n.peelFill === false ? "none" : "lama", finder: n.peelFinder === "smart" ? "smart" : "quick" });
          if (!got || !got.rest) return null;
          n.peelPsd = got.psd || "";
          return got.rest;
        }
        if (n.type === "peel") {  // 🧅 the part lifted off as a layer, or the rest with it filled in (both saved; one goes on)
          const key = JSON.stringify([path, (n.describe || "").trim(), src && src.mask ? String(src.mask).slice(0, 200) : "", n.peelFill !== false, n.peelFinder || "quick"]);
          this._flowPeels = this._flowPeels || new Map();
          let got = this._flowPeels.get(key);
          if (!got) {
            got = await run("chain_peel", { init_image: path, describe: (n.describe || "").trim(), mask: (!(n.describe || "").trim() && src && src.mask) || null,
                                            fill: n.peelFill === false ? "none" : "lama", finder: n.peelFinder === "smart" ? "smart" : "quick" });
            if (!got || !got.layer) return null;
            this._flowPeels.set(key, got);
            if (this._flowPeels.size > 12) this._flowPeels.delete(this._flowPeels.keys().next().value);
          }
          return n.peelOut === "rest" ? got.rest : got.layer;
        }
        if (n.type === "moodboard") {  // 🧩 In and the other pictures on one board (no AI)
          const paths = [path];
          for (let i = 2; i <= Logic.moodCount(n); i++) if (ins["m" + i] && ins["m" + i].path) paths.push(ins["m" + i].path);
          if (paths.length < 2) throw new Error("🧩 Cable at least one more picture into Moodboard");
          return call("moodboard_make", { paths, options: { layout: n.moodLayout || "masonry", ratio: n.moodRatio || "landscape", palette: n.moodPalette !== false, title: n.moodTitle || "" } });
        }
        if (n.type === "stack") {  // 🧩 the layers back over the bottom picture, each with its outline, moved / sized / faded
          const layers = [];
          for (let i = 1; i <= Logic.layerCount(n); i++) {
            const inp = ins["l" + i];
            if (!inp || !inp.path) continue;
            const l = this.flow.links.find((x) => x.to === n.id && x.port === "l" + i);
            const peel = l ? Logic.peelOf(this.flow.nodes, this.flow.links, l.from) : null;
            const o = (n.layerOpts || {})["l" + i] || {};
            layers.push({ path: inp.path, matte: peel && peel.result ? peel.result : null, name: peel ? (peel.describe || "").trim() || "Layer " + i : "Layer " + i,
                          opacity: o.opacity ?? 1, dx: o.dx || 0, dy: o.dy || 0, scale: o.scale || 1 });
          }
          if (!layers.length) throw new Error("🧩 Cable at least one layer into Stack layers (from a 🧅 Peel layer, or a step after one)");
          return run("chain_stack", { init_image: path, layers, psd: !!n.psd });
        }
        if (n.type === "select") {  // 🎯 a selection on the picture, carried to the next step
          if (n.paint && n.paint.data) return { path, mask: n.paint.data, keep: !!n.keep };  // 🖌 painted or picked by hand: no model
          if (n.facePart) return { path, mask: await this.flowFaceMask(path, n.facePart), keep: !!n.keep };  // 🙂 a part of every face
          const dims = await this.flowDims(path);
          const r = await call("find_words", { path, words: n.words, width: dims[0], height: dims[1],
                                               ...(Number(n.which) && Number(n.of) ? { which: Number(n.which), of: Number(n.of) } : {}) });
          if (!r || !r.found) throw new Error(`🎯 Couldn't find “${n.words}” in the picture: try other words`);
          return { path, mask: r.mask, keep: !!n.keep };
        }
        if (n.type === "describe") {  // 📝 the picture in words, for the next step's prompt
          const r = await run("interrogate", { path, mode: "describe", detail: "detailed" });
          if (r && r.prompt) n.status = "";
          return r && r.prompt ? { path, text: r.prompt } : null;
        }
        if (n.type === "relight") {  // 💡 Tools → Relight's settings, with this step's light
          const o = this.post.relight, rm = this.relightModel();
          if (!rm) throw new Error("💡 Relight runs on a Stable Diffusion 1.5 model and none is on this Mac yet (Models tab)");
          return run("relight", { path, prompt: (n.prompt || "").trim() || o.prompt, subject: o.subject, direction: o.direction,
                                          model: rm.id, size: this.relightSize(), hires: o.hires, speed: o.speed === "h3" ? "standard" : (o.speed || "standard"),
                                          background: o.background || "keep", reference: null, ...this.relightFinish(o),
                                          finder: this.post.cut.finder, describe: this.post.cut.describe });
        }
        const cur = { path };
        const own = n.opts || {};  // ⚙ the step's own settings, over Tools'
        if (n.tool === "enhance") { const { seed, ...options } = { ...this.post.enh, ...own }; return run("postprocess", { ...cur, action: "enhance", seed, options }); }
        if (n.tool === "faces") return run("postprocess", { ...cur, action: "faces", ...this.faceArgs(), ...own });
        if (n.tool === "tiled") return run(...this.tiledJobArgs(cur, own));
        if (n.tool === "detail") {  // 🔍 Add detail (Image to image's): Z-Image Tile first, falls back to the Z-Image redraw
          const D = globalThis.DetailLogic;
          const d = { how: "ztile", size: 1, amount: "medium", prompt: D ? D.PROMPT : "", ...own };
          return run(...D.fastJob(d, path, this.form.seed));
        }
        if (n.tool === "film") return run("film", { ...cur, ...this.post.film });
        if (n.tool === "seedvr2") {  // 🌱 Enhance's SeedVR2 upscaler on its own (a workflow's target size when it had one)
          const { short_side, max_side, factor } = own;
          return run("postprocess", { ...cur, action: "enhance", options: { instant: true, upscaler: "seedvr2", upscale_factor: factor || 2,
                                                                             ...(short_side ? { short_side, max_side } : {}) } });
        }
        if (n.tool === "depth") return run("postprocess", { ...cur, action: "depth", ...this.flowToolBase("depth"), ...own });
        if (["lens_blur", "fog", "normal", "stereo"].includes(n.tool))  // 🌊 depth effects
          return run("postprocess", { ...cur, action: n.tool, ...this.flowToolBase(n.tool), ...own });
        if (n.tool === "depthmask") {  // 🎯 near / far: a selection for the next step
          const r = await run("depth_mask", { path, ...this.flowToolBase("depthmask"), ...own });
          if (!r || !r.found) throw new Error("🎯 Nothing that near (or far) was found: change Threshold in the step's ⚙ settings");
          return { path, mask: r.mask };
        }
        if (n.tool === "camera") return run("depth_video", { path, ...this.flowToolBase("camera"), ...own });
        if (n.tool === "straighten") {  // 📐 Tools → Perspective's ⚡ Auto, by itself
          const PL = typeof window !== "undefined" && window.PerspectiveLogic;
          if (!PL) throw new Error("📐 Perspective isn't available here");
          const o = { ...this.flowToolBase("straighten"), ...own }, [W, H] = await this.flowDims(path);
          const r = await call("perspective_auto", { path });
          const g = PL.defaults(W, H), got = [];
          if (r && r.v && o.mode !== "h") { g.v = r.v; got.push("v"); }
          if (r && r.h && o.mode !== "v") { g.h = r.h; got.push("h"); }
          if (!got.length) throw new Error("📐 No long straight edges found in the picture to straighten by (Tools → 📐 Perspective lets you place the guides yourself)");
          const mode = got.length === 2 ? "vh" : got[0], sol = PL.solveUpTo(mode, g, Math.max(0.05, Math.min(1, (Number(o.amount) || 100) / 100)), W, H, o.crop !== false);
          if (!sol) throw new Error("📐 Those edges can't be straightened (they meet too close to the picture): try Verticals or Horizontals only in ⚙ settings");
          const s2 = sol.s;
          return call("perspective_save", { path, src: s2.src, dst: s2.dst, crop: o.crop !== false, box: o.crop !== false ? { x: s2.box.x, y: s2.box.y, w: s2.box.w, h: s2.box.h } : null, mode, intensity: sol.used });
        }
        if (n.tool === "surface") {  // 🧷 the design on the selected billboard / sign, in perspective
          const design = ins.design && ins.design.path;
          if (!design) throw new Error("🧷 Cable your design (the poster, ad or logo) into Place on a surface's Design");
          if (!(src && src.mask)) throw new Error("🧷 Cable a 🎯 Select (e.g. “the billboard”) into Place on a surface's In, so it knows where the design goes");
          const o = { ...this.flowToolBase("surface"), ...own };
          return call("place_surface", { path, design, mask: src.mask, fit: o.fit, shading: Number(o.shading) });
        }
        if (n.tool === "mockup3d") {  // 🧥 printed on a 3D garment (no AI), saved to the Library
          if (!this.gm3Render) throw new Error("🧥 3D Mockup isn't available here");
          const rec = await this.gm3Render(path, { ...this.flowToolBase("mockup3d"), ...own });
          if (!rec || !rec.path) throw new Error("🧥 The 3D Mockup couldn't be saved");
          return rec;
        }
        if (n.tool === "angle") {  // 📷 the same subject from another angle (Image to image's Camera angle, one view)
          const o = { ...this.flowToolBase("angle"), ...own }, az = Number(o.az) || 0, el = Number(o.el) || 0, zoom = Number(o.zoom) || 5;
          const k = this.flowModels("edit").find((x) => x.id === "flux2_klein9b_mlx_q4") || this.flowModels("edit").find((x) => String(x.id).startsWith("flux2_klein"));
          if (!k) throw new Error("📷 New camera angle draws with FLUX.2 Klein: get it in 📦 Models");
          const label = typeof camWords === "function" ? camWords(az, el, zoom).label : "";
          const prompt = typeof camPrompt === "function" ? camPrompt(az, el, zoom, said, "single") : `Show the same subject from the ${label}.`;
          return run("edit_words", { edit_model: k.id, init_image: path, prompt, seed: this.form.seed,
                                     camera: { az: Math.round(az), el: Math.round(el), zoom, layout: "single", view: label } });
        }
        if (n.tool === "canny") return run("postprocess", { ...cur, action: "canny", low: 100, high: 200, ...own });
        if (n.tool === "pose") return run("postprocess", { ...cur, action: "pose", ...own });
        if (n.tool === "shape") {  // ⬛ a black shape on white (no model: quick)
          const o = { ...this.flowToolBase("shape"), ...own };
          const r = await call("make_shape", { path, dark: false, invert: !!o.light, threshold: o.threshold, solid: !!o.solid });
          if (!r || !r.path) throw new Error("⬛ No shape found in that picture: change Threshold in the step's ⚙ settings");
          return { path: r.path };
        }
        if (n.tool === "cutout") {
          const o = this.post.cut;
          return run("cutout", { ...cur, mode: "save", finder: o.finder || "birefnet", describe: o.describe, threshold: own.threshold ?? o.threshold, softness: o.softness,
                                         grow: own.grow ?? o.grow, clean: o.clean, fix_edges: o.fix_edges, crop: o.crop,
                                         background: o.bg === "transparent" ? "transparent" : o.bg === "white" ? "#ffffff" : o.bg === "black" ? "#000000" : o.color });
        }
        if (n.tool === "adjust") return this.flowAdjust(path, { ...this.flowToolBase("adjust"), ...own }.adjust);
        if (n.tool === "extract")  // 💎 Adjust's Detail Extractor filter, nothing else (the same settings the live preview draws)
          return this.flowAdjustSet(path, this.flowExtractSet(n));
        if (n.tool === "gradmap") {  // 🌈 a 🎯 Select's part (or a ▭ area), or the whole picture
          const o = { ...this.flowToolBase("gradmap"), ...own };
          const area = mask || (src && src.box ? Logic.boxMask(src.box) : null);
          return run("gradient_map", { ...cur, ...(area ? { mask: area } : {}), ...this.gmapArgs(o) });
        }
        if (n.tool === "colorize") {
          const c = { ...this.flowToolBase("colorize"), ...own };
          return run("postprocess", { ...cur, action: "colorize", colorize_model: c.model, size: c.size, amount: c.amount ?? 1 });
        }
        if (n.tool === "detail_lora") {  // 🔎 a light image-to-image pass (it answers with a list of pictures)
          const r = await run("generate", this.detailArgs({ ...this.flowToolBase("detail_lora"), ...own }, path));
          return Array.isArray(r) ? r[r.length - 1] || null : r;
        }
        if (n.tool === "harmonize") {
          const o = { ...this.flowToolBase("harmonize"), ...own };
          return run("harmonize", { ...cur, direction: o.direction, strength: (+o.strength || 0) / 100, light: (+o.light || 0) / 100,
                                    reference: null, finder: this.post.cut.finder, describe: this.post.cut.describe });
        }
        if (n.tool === "fx") {
          const o = { ...this.flowToolBase("fx"), ...own };
          if (this.fxPaintKind(o)) throw new Error("🧪 That effect needs painting on the picture, so it stays in Tools: pick Engrave, or Glass with a shape, in the step's ⚙ settings");
          return run("fx", { ...cur, ...this.fxArgs(o) });
        }
        if (n.tool === "paper") return run("papercut", { ...cur, ...this.flowToolBase("paper"), ...own, threshold: this.post.cut.threshold, grow: this.post.cut.grow });
        throw new Error("Unknown tool step");
      },
      flowAdjustChoices() {  // 🎚 Adjust's Looks, then your own Adjust presets: [[value, label]]
        const looks = ((window.ProtoAdjust && window.ProtoAdjust.LOOKS) || []).map((l) => ["look:" + l.id, "Look · " + l.label]);
        return looks.concat((this.adjPresets || []).map((p) => ["preset:" + p.name, "⭐ " + p.name]));
      },
      async flowAdjust(path, pick) {  // 🎚 a Look or an Adjust preset, worked out here on the graphics chip as Adjust does
        const A = window.ProtoAdjust;
        const look = String(pick || "").startsWith("look:") && A && A.LOOKS.find((l) => "look:" + l.id === pick);
        const pre = String(pick || "").startsWith("preset:") && (this.adjPresets || []).find((p) => "preset:" + p.name === pick);
        const set = look ? look.set : pre ? pre.set : null;
        if (!A || !set) throw new Error("🎚 That Adjust look or preset isn't there any more: pick one in the step's ⚙ settings");
        return this.flowAdjustSet(path, set);
      },
      async flowAdjustSet(path, set) {  // Adjust's settings (as a Look or preset holds them) on a picture, saved as a copy
        const A = window.ProtoAdjust;
        const eng = new A.AdjustEngine(document.createElement("canvas"));
        try {
          await eng.setImage(await createImageBitmap(new Blob([await this.readImageBytes(path)])), 256);
          return await this.adjSaveVersion(eng, A.withDefaults(JSON.parse(JSON.stringify(set))), { id: null, path });
        } finally {
          eng.destroy();
        }
      },
      flowDims(path) {  // a picture's size, read by the page
        return new Promise((ok) => { const im = new Image(); im.onload = () => ok([im.naturalWidth, im.naturalHeight]); im.onerror = () => ok([1024, 1024]); im.src = this.fileUrl(path); });
      },
      // 🖌 Finish by hand: the picture (and the original) opened in PhotoCraft; the chain waits for the picture to be
      // saved there (flowAdoptEdits), or for ⏭ Carry on as it is / ■ Stop
      flowHandWait(n, path, original) {
        if (!path) throw new Error("✋ Touch up: cable a picture into its In");
        const start = this.flowOriginalOf(n, original);
        return new Promise((done) => {
          const resolve = (v) => { n.handWaiting = false; done(v); };
          const both = !!start && start !== path && (n.handOriginal !== false || this.flow.links.some((x) => x.to === n.id && x.port === "original"));
          this._flowHand = { id: n.id, path, resolve, start, both };
          n.handWaiting = true;
          const ed = this.editorName ? this.editorName() : "PhotoCraft";
          n.status = `✋ Your turn in ${ed}: fix the picture, then save it (⌘S)`;
          this.flow.msg = `✋ Your turn: the picture${both ? " and the original are" : " is"} open in ${ed}. Copy what you want from the original, then save the picture (⌘S): the chain carries on by itself. (⏭ Skip on the step to carry on without a change.)`;
          const opened = both ? this.editWithOriginal({ path }, start) : this.editIn({ path });
          Promise.resolve(opened).then(() => {
            if (this.error && this._flowHand && this._flowHand.id === n.id) n.status = "⚠ " + this.error;
          });
        });
      },
      flowHandDone(n, how) {  // ⏭ carry on with the picture as it is (how "skip"), or ↗ open it again
        const h = this._flowHand;
        if (!h || h.id !== n.id) return;
        if (how === "open") {
          const start = h.start;
          return h.both ? this.editWithOriginal({ path: h.path }, start) : this.editIn({ path: h.path });
        }
        this._flowHand = null;
        n.status = "⏭ skipped: carried on without a change";
        h.resolve({ path: h.path });
      },
      flowStop() {  // ■ Stop: the chain's own job (running, or waiting its turn behind another tab's): Create's, Image to image's and Tools' jobs carry on
        if (this._flowHand) { const h = this._flowHand; this._flowHand = null; h.resolve(null); }
        this.flow.stopped = true;
        for (const j of (this.queue || []).filter((x) => this.jobIsChain(x))) this.cancelJob(j.id);
      },
    },
  };
  // a new step's settings (and what an older saved chain's steps get when they lack one)
  Mixin.nodeDefaults = () => ({ color: "", before: "", adv: false, swapModel: "", vae: "", model: "", prompt: "", recipe: "", faceRefs: true, which: "all", facePics: 0, persons: [1, 1], opts: {}, showOpts: false, styleAmount: "balanced", dl: false, strength: 0.35, tool: "enhance", path: "", scale: 1.5, loras: [], words: "",
                                guideOn: false, guideType: "openpose", guideScale: 0.8, refOn: false, refScale: 0.6, sides: "wide", amount: 256,
                                describe: "", peelOut: "all", peelFinder: "quick", peelFill: true, layerCount: 2, layerOpts: {}, psd: false, handOriginal: true, handWaiting: false, thenHand: false });
  if (typeof window !== "undefined") window.FlowMixin = Mixin;
  if (typeof globalThis !== "undefined") globalThis.FlowMixin = Mixin;
})();
