# Third-party notices

Protoart Studio is licensed under the Apache License 2.0 (see `LICENSE`).
Copyright 2026 Protoart Studio contributors.

## Code included in this repository

| File(s) | Origin | Licence |
| --- | --- | --- |
| `backend/postprocess/enhancer.py`, parts of `backend/postprocess/finegrain.py` | [Finegrain Image Enhancer](https://github.com/peanutcocktail/Finegrain-Image-Enhancer), © 2024 Lagon Technologies | MIT, see `backend/postprocess/LICENSE-finegrain-enhancer.txt` |
| `backend/postprocess/restoreformer_arch.py` | [GFPGAN](https://github.com/TencentARC/GFPGAN) `gfpgan/archs/restoreformer_arch.py`, © 2021 THL A29 Limited (Tencent); RestoreFormer by Wang et al., CVPR 2022 | Apache-2.0, see `backend/postprocess/LICENSE-gfpgan-restoreformer.txt` |
| `backend/postprocess/codeformer_arch.py` | [CodeFormer](https://github.com/sczhou/CodeFormer) `basicsr/archs/vqgan_arch.py` + `codeformer_arch.py` @ b33cc7d, © 2022 S-Lab; CodeFormer by Zhou et al., NeurIPS 2022 | **S-Lab License 1.0 (non-commercial use only)**, see `backend/postprocess/LICENSE-codeformer.txt` |
| `backend/postprocess/esrgan_model.py` | Written for Protoart Studio. The network layout follows the published ESRGAN generator ([xinntao/ESRGAN](https://github.com/xinntao/ESRGAN), Apache-2.0) so existing checkpoints load. | Apache-2.0 (this project) |
| 📷 Camera angle in `app/renderer/app.js` (`CAM_VIEWS`, `CAM_ELEV`, `CAM_DIST`) | Written for Protoart Studio. The 8 directions × heights × distances naming follows the multi-angle convention of [ComfyUI-qwenmultiangle](https://github.com/jtydhr88/ComfyUI-qwenmultiangle) (MIT) and fal's multiple-angles LoRAs; no code from them is included, and no LoRA is used (FLUX.2 Klein is asked in plain words). | Apache-2.0 (this project) |
| 📚 Ideas, `app/renderer/tag_dictionary.js` | A selection of Danbooru tag names (safe-for-work only), as grouped and tested in Corneo's visual tag guides (rentry.org/corneo_*, e.g. corneo_footwear). Only the tag words are used; none of the guides' pictures or text. | Tag names: facts / Danbooru conventions; thanks to Corneo for the guides |
| `backend/vendor/h3_character_sheet/` (📋 H3 sheet designer) | [H3 Character Sheet Designer](https://github.com/ukr8b3g-cmyk/H3-Character-Sheet-Designer) @ e6db999 (v1.5.4), © 2026 ukr8b3g-cmyk: its Python prompt builder only, unchanged; its pictures and artwork (outside its MIT grant) and its PyTorch ComfyUI nodes are not included | MIT, see `backend/vendor/h3_character_sheet/LICENSE.txt` and `NOTICE.md` |
| `app/renderer/vendor/qrcode.js` (⛓ Chain's ▦ QR code step) | [QR Code Generator for JavaScript](https://github.com/kazuhikoarase/qrcode-generator) 2.0.4 (npm `qrcode-generator@2.0.4`), © 2009 Kazuhiko Arase, copied unchanged ("QR Code" is a registered trademark of DENSO WAVE INCORPORATED) | MIT |
| `app/renderer/vendor/three.min.js` (🧥 3D Mockup) | [three.js](https://github.com/mrdoob/three.js) r170 (npm `three@0.170.0`), © 2010-2024 three.js authors, bundled unchanged with esbuild; includes `RoomEnvironment` from three.js's examples (based on Google's model-viewer) | MIT (three.js); RoomEnvironment: Apache-2.0 (© Google LLC) |
| `app/renderer/assets/garments/tee.js` (🧥 3D Mockup's t-shirt) | "T Shirt" by funlab117 (https://sketchfab.com/funlab117), https://sketchfab.com/3d-models/t-shirt-c1a3e5eb9b5445f4b7d4be82f1127eba. Changed: only the garment kept, turned to face the camera, scaled, simplified, new texture coordinates for prints, shadow baked in the folds (`packaging/garments/import_garments.py`) | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| `app/renderer/assets/garments/hoodie.js` (🧥 3D Mockup's hoodie) | "Hoodie" by Virtual Pandora (https://sketchfab.com/virtualpandora), https://sketchfab.com/3d-models/hoodie-97611a53e3b846f69e0655b210f72b2f. Changed: only the garment kept, turned to face the camera, scaled, simplified, new texture coordinates for prints, shadow baked in the folds (`packaging/garments/import_garments.py`) | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| `app/renderer/assets/garments/pants.js` (🧥 3D Mockup's pants) | "Sweatpants" by andrei.ilie (https://sketchfab.com/andrei.ilie), https://sketchfab.com/3d-models/sweatpants-7d9d047ebe724ec1ad99f317bbed04d4. Changed: only the garment kept, turned to face the camera, scaled, simplified, new texture coordinates for prints, shadow baked in the folds (`packaging/garments/import_garments.py`) | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| `app/renderer/assets/garments/shorts.js` (🧥 3D Mockup's shorts) | "Male Tshirt and Shorts - Plain Texture" by kanesk06 (https://sketchfab.com/kanesk06), https://sketchfab.com/3d-models/male-tshirt-and-shorts-plain-texture-06b9009696a64e1f87b5400ddbab1cdd. Changed: only the garment kept, turned to face the camera, scaled, simplified, new texture coordinates for prints, shadow baked in the folds (`packaging/garments/import_garments.py`) | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| `app/renderer/assets/garments/tote.js` (🧥 3D Mockup's tote bag) | "Songket Denim Tote Bag" by eeelabvisual (https://sketchfab.com/eeelabvisual), https://sketchfab.com/3d-models/songket-denim-tote-bag-26778a5111bc479a961cb0f1c1860e62. Changed: only the garment kept, turned to face the camera, scaled, simplified, new texture coordinates for prints, shadow baked in the folds (`packaging/garments/import_garments.py`) | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| `app/renderer/assets/garments/cap.js` (🧥 3D Mockup's cap) | "Baseball Cap" by jomalon (https://sketchfab.com/estebancandiani), https://sketchfab.com/3d-models/baseball-cap-75d11d363e1c4884a714a776049ea4a0. Changed: only the garment kept, turned to face the camera, scaled, simplified, new texture coordinates for prints, shadow baked in the folds (`packaging/garments/import_garments.py`) | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| `app/renderer/assets/garments/tracksuit.js` (🧥 3D Mockup's tracksuit) | "Juicy Couture Tracksuit" by Gangster Kitty (https://sketchfab.com/Stacy-Cola-P51), https://sketchfab.com/3d-models/juicy-couture-tracksuit-7bc3d2cbc71c432f9a1a0c932af7d79c. Changed: scaled, new texture coordinates for prints, smooth normals, shadow baked in the folds (`packaging/garments/import_garments.py`); shown in the app as "Tracksuit" (no endorsement by any brand) | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| `app/renderer/assets/garments/shoe.js` (🧥 3D Mockup's sneakers) | "Retopo scan shoe" by sainportman (https://sketchfab.com/sainportman), https://sketchfab.com/3d-models/retopo-scan-shoe-5bc6d3158eed4908ae930a815004704d. Changed: turned side-on, scaled, new texture coordinates for prints, shadow baked in (`packaging/garments/import_garments.py`) | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| `backend/postprocess/swinir_arch.py` (🧹 Photo repair's 🧱 Fix JPEG and SwinIR denoise; ✨ Enhance's SwinIR upscalers) | [SwinIR](https://github.com/JingyunLiang/SwinIR) `models/network_swinir.py`, © 2021 Jingyun Liang (Swin Transformer parts by Ze Liu); timm's DropPath / to_2tuple replaced by small stand-ins, test block removed; checked to give the same output as the original. Models: the authors' release v0.0, downloaded on first use | Apache-2.0, see `backend/postprocess/LICENSE-swinir.txt` |
| `backend/restore_net.py` (🧹 Photo repair) | The network layouts of [NAFNet](https://github.com/megvii-research/NAFNet) (`NAFNet_arch.py`, © 2022 megvii-model) and [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) (`RetinexFormer_arch.py`, © 2023 Yuanhao Cai), written out for inference (no einops); checked to give the same output as the originals. Checkpoints are the authors' own, downloaded on first use (NAFNet: the authors' Hugging Face Space `chuxiaojie/NAFNet`; Retinexformer: `CaiYuanhao/Retinexformer` LOL_v2_real, which states no separate licence for the files) | MIT (both) |
| `backend/tdict_reader.py` | Written for Protoart Studio to read DiffusionBee's `.tdict` file format (interoperability). No DiffusionBee code is included; DiffusionBee itself is AGPL-3.0. | Apache-2.0 (this project) |
| `backend/klein_te.py` (GGUF reading) | Written for Protoart Studio. The GGUF file layout and the block formats it reads (Q4_0 … Q6_K) follow [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `ggml-common.h` / `ggml-quants.c`, © The ggml authors; no llama.cpp code is included. | MIT (llama.cpp) |
| `backend/photomaker_v2.py` (ID encoder) | PhotoMaker V2's `model_v2.py` and `resampler.py` ([TencentARC/PhotoMaker](https://github.com/TencentARC/PhotoMaker) @ 060b4fc), rewritten without einops; the resampler is from IP-Adapter (tencent-ailab, Apache-2.0). © 2024 THL A29 Limited, a Tencent company. Weights: TencentARC/PhotoMaker-V2 (Apache-2.0), downloaded on first use. Face identity: InsightFace antelopev2 (non-commercial research only). | Apache-2.0 |

| `app/renderer/poser3d/` | 🎭 3D pose stage: [3D Poser for ComfyUI](https://github.com/theCosmicCrafter/ComfyUI-Poser3D) at commit `dc09895` (© 2026 theCosmicCrafter and contributors; derived from WizarDiego's NodeRig, Apache-2.0), its Three.js editor copied by `packaging/vendor_poser3d.py` with Protoart's changes listed in `poser3d/PROTOART-CHANGES.txt` (its LICENSE and NOTICE inside). Bodies: the four adult MakeHuman Community mannequins (CC0 1.0; sources and hashes in `poser3d/assets/BODIES-README.md`); the child mannequin is left out. three.js r128 and its loaders, fflate: MIT | Apache-2.0 (editor); CC0 1.0 (bodies); MIT (three.js, fflate) |
| `backend/vendor/fastforks/` | fastforks 0.5.0 ([kleinicke/fastforks](https://github.com/kleinicke/fastforks), © Florian Nick): a subset copied into `backend/vendor/fastforks` by `packaging/vendor_fastforks.py` (the core, kernel sources, and the BiRefNet, Depth Anything V2 and Real-ESRGAN families; their upstream licences inside each folder). Used by ⚡ Fast vision. The rest of the fastforks wheel (model code under the SAM, DINOv3, Sapiens2 and other licences) is not included. Its kernel binaries download on first use by SHA-256 from Hugging Face (fastforks/kernel-libs), like model weights | Apache-2.0 (core, kernels); MIT (BiRefNet); Apache-2.0 (Depth Anything V2); BSD-3-Clause (Real-ESRGAN) |

## Software the app is built with (bundled in the macOS app)

These are not stored in this repository. The packaged app includes them, and each one ships its own licence file
(inside `Protoart Studio.app/Contents/Resources/python/lib/python3.12/site-packages/*.dist-info/` and
`Contents/Resources/LICENSES.chromium.html`).

| Component | Licence |
| --- | --- |
| Electron (with Chromium and Node.js) | MIT (Chromium: BSD-3-Clause and others, listed in `LICENSES.chromium.html`) |
| Vue | MIT |
| Python (python-build-standalone) | PSF License |
| PyTorch, torchvision | BSD-3-Clause |
| diffusers, transformers, accelerate, peft, huggingface_hub, safetensors | Apache-2.0 |
| refiners | MIT |
| facexlib | MIT |
| onnxruntime | MIT |
| opencv-python | Apache-2.0 (OpenCV), MIT (packaging) |
| NumPy, SciPy | BSD-3-Clause |
| Pillow | MIT-CMU (HPND) |
| sentencepiece, torchsde | Apache-2.0 |
| protobuf | BSD-3-Clause |
| gguf, sdnq | see each package's licence file |
| mflux (fast engine for ERNIE, FLUX, Z-Image, Qwen-Image and Krea 2; installed on first use, not bundled) | MIT |
| MLX (Apple, used by mflux) | MIT |
| mlx-vlm (picture reader, installed on first use, not bundled) | MIT |

## Models

The app does not include any model weights. Models are downloaded from Hugging Face (or chosen from your own files)
when you first use them, and each comes with its own licence that you accept by using it. Examples:

| Model | Licence |
| --- | --- |
| Stable Diffusion 1.5 | CreativeML OpenRAIL-M |
| Stable Diffusion XL | CreativeML OpenRAIL++-M |
| ERNIE-Image | Apache-2.0 |
| FLUX.1 [schnell] (Black Forest Labs; MLX conversions by mflux-community) | Apache-2.0 |
| Shisei pose library (pose pictures and data, downloaded on first use; the pose list in `backend/data/shisei_poses.json` is a trimmed copy of its catalog), https://github.com/wquguru/shisei | CC0 1.0 (images and data); its pose list follows ai-pose-gallery by ギア (@giaaibusi), credited, not licensed |
| Z-Engineer V4 and V6 (BennyDaBall, fine-tunes of Z-Image-Turbo's Qwen3 4B text encoder), optional, downloaded and converted on the user's Mac on request, not bundled | Apache-2.0 |
| mlx-lm (installed into the picture reader's environment when Z-Engineer is set up) | MIT |
| BFS Best Face Swap (Alissonerdx) FLUX.2 Klein head-swap LoRAs, downloaded by the user on request from Hugging Face, not bundled | MIT (its author asks not to use it with public figures or people who haven't agreed) |
| Civitai LoRAs for ✨ Edit with words recipes (“Mid Transformation [2 image input] [Klein 4b]”, “Replace Subject [Klein 4B & 9B]”, “Copy Pose [Qwen & Klein]”), downloaded by the user on request, not bundled | each author's Civitai terms (Mid Transformation: any use; Replace Subject and Copy Pose: non-commercial) |
| FLUX.2 [klein] 9B (Black Forest Labs; 4-bit MLX conversion by mflux-community), optional, 16 GB+ | FLUX Non-Commercial |
| 🎨 Styles: style templates from ComfyUI-ZImagePowerNodes v1.0 (https://github.com/martin-rizzo/ComfyUI-ZImagePowerNodes), copied into `app/renderer/zimage_styles.js` | MIT, Copyright (c) 2026 Martin Rizzo |
| 🎬 Video → LTX (installed on first use into its own Python, not shipped in the app): dgrauet/ltx-2-mlx (https://github.com/dgrauet/ltx-2-mlx), pinned commit 8c3558b; with mlx-arsenal (Apache-2.0). Models: Lightricks LTX-2.3 / LTX-2.5 (LTX-2 Community License; free under US$10M annual revenue) and Google Gemma 3 12B text reader (Gemma Terms of Use) | MIT, Copyright (c) 2025 dgrauet |
| 🎬 Video → Wan (installed on first use into its own Python, not shipped in the app): Blaizzy/mlx-video (https://github.com/Blaizzy/mlx-video), pinned commit 87db56a. Model: Wan-AI Wan2.2-TI2V-5B (Apache-2.0), MLX 8-bit conversion by Anes1032 | MIT, Copyright (c) 2025 Prince Canuma |
| 🎨 Styles → 📚 Library: style templates from the SDXL Prompt Styler packs in wolfden/ComfyUi_PromptStylers (https://github.com/wolfden/ComfyUi_PromptStylers), adapted into `app/renderer/style_library.js` by `packaging/tools/build_style_library.py` (artists left out, brand names replaced, cleaned up for newer models); the full licence text is at the top of that file | MIT, Copyright (c) 2023 twri |
| Flow-DPO LoRA for Z-Image Turbo (F16/z-image-turbo-flow-dpo, `zit_fdpo_v1`), downloaded by the user on request, not bundled | Apache-2.0 |
| Ideogram 4 (Ideogram; official FP8 files, quantized to 4-bit on the user's Mac), optional, downloaded on first use after accepting its licence on Hugging Face; not redistributed | Ideogram 4 Non-Commercial License |
| FLUX 3 Image Klein (Black Forest Labs; 4-bit MLX conversion by mflux-community), optional, downloaded on first use | FLUX Kommunity License v1.0 (non-commercial; commercial output for users under US$5M yearly revenue). Text encoder Qwen3-VL-4B: Apache-2.0 |
| Z-Image Turbo (Tongyi-MAI; 4-bit MLX conversion by mflux-community), optional, 16 GB+ | Apache-2.0 |
| Qwen-Image 2.1 and 2.1 Turbo (Qwen; 4-bit MLX conversions by mflux-community), optional, 24 GB+ | Qwen research licence (non-commercial) |
| Krea 2 Turbo (Krea; 4-bit MLX conversion by mflux-community), optional, 32 GB+ | Krea 2 Community |
| FIBO 2.0 Dev and Edit Turbo (Bria; official files, shrunk to 4-bit by the fast engine while loading), optional, 24 GB+, gated | CC BY-NC 4.0 (non-commercial; commercial use needs Bria's agreement) |
| Qwen3.5 4B (Alibaba Qwen; 4-bit MLX conversion [mlx-community/Qwen3.5-4B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit), downloaded on first use, not bundled) | Apache-2.0 |
| sd-vae-ft-mse-original (Stability AI) and sdxl-vae-fp16-fix (madebyollin), recommended VAEs, downloaded on request | MIT |
| FLUX.1 [dev] (Black Forest Labs, official gated files, offered for Macs with 32 GB+) | FLUX.1 [dev] Non-Commercial License |
| FLUX.2 [klein] 4B ([black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B); 4-bit MLX conversion [ar9av/FLUX.2-klein-4B-mflux-4bit](https://huggingface.co/ar9av/FLUX.2-klein-4B-mflux-4bit), downloaded on first use, not bundled) | Apache-2.0 (the original model). The conversion's model card carries a FLUX.1-dev non-commercial tag; check it before commercial use |
| FLUX.2 [klein] 4B outpaint LoRA ([fal/flux-2-klein-4B-outpaint-lora](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora), pinned revision b11770a, 76 MB, downloaded on first use of ↔ Expand with FLUX.2, not bundled) | Apache-2.0 |
| Juggernaut Reborn (enhancer) | CreativeML OpenRAIL-M |
| 4x-UltraSharp (enhancer upscaler) | CC BY-NC-SA 4.0 (non-commercial) |
| Florence-2 (image to prompt) | MIT |
| RTMPose-m hand keypoints ([tasmulaev/rtmpose-m-distill](https://huggingface.co/tasmulaev/rtmpose-m-distill), ONNX, a fine-tune of OpenMMLab's RTMPose-m Hand5; ~55 MB, downloaded on first use of 🖐 Fix hands → Follow a correct hand shape, not bundled). Preprocessing and decoding follow [rtmlib](https://github.com/Tau-J/rtmlib) (Apache-2.0) | Apache-2.0 |
| Z-Image-Turbo Fun ControlNet Union 2.1 lite (alibaba-pai, `Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2601-8steps.safetensors`, ~1.9 GB, downloaded on first use of 🖐 Fix hands with Z-Image and a hand shape, not bundled) | Apache-2.0 |
| WD v3 tagger (Danbooru tags) | Apache-2.0 |
| Depth Anything V2 Small | Apache-2.0 |
| Falconsai nsfw_image_detection (content filter picture checker, optional) | Apache-2.0 |
| Depth Anything V2 Base / Large | CC BY-NC 4.0 (non-commercial) |
| IP-Adapter (h94/IP-Adapter) | Apache-2.0 |
| RestoreFormer weights (via GFPGAN releases) | see the GFPGAN repository |
| CodeFormer weights (CodeFormer v0.1.0 release) | S-Lab License 1.0 (**non-commercial**) |
| LaMa inpainting ([Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX), `lama_fp32.onnx`; original [advimman/lama](https://github.com/advimman/lama), Samsung AI Center), used by 🩹 Remove | Apache-2.0 |
| MI-GAN inpainting ([andraniksargsyan/migan](https://huggingface.co/andraniksargsyan/migan), `migan.onnx`, pinned revision; original [Picsart-AI-Research/MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN), © 2024 Picsart AI Research), used by 🩹 Remove → Fast fill, downloaded on first use | MIT |
| BiRefNet lite ([onnx-community/BiRefNet_lite-ONNX](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX), `onnx/model.onnx`, pinned revision; original [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet)), used by ✂ Cut out, 👤 Subject and 📄 Paper cut-out | MIT |
| Real-ESRGAN ([xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)): ⏩ Instant upscalers; our own re-implementation of its RRDBNet and SRVGGNetCompact; the weights (RealESRGAN_x4plus, RealESRGAN_x2plus, realesr-general-x4v3, RealESRGAN_x4plus_anime_6B, realesr-animevideov3) are downloaded from its GitHub releases on first use | BSD-3-Clause |
| 4x-AnimeSharp by Kim2091 ([Kim2091/AnimeSharp](https://huggingface.co/Kim2091/AnimeSharp), `4x-AnimeSharp.safetensors`): ⏩ Instant upscaler, downloaded from the author's repository on first use, not shipped | CC BY-NC-SA 4.0 (non-commercial use only) |
| 4xNomos8kSC by Philip Hofmann ([Phhofm/models](https://github.com/Phhofm/models/releases/tag/4xNomos8kSC), `4xNomos8kSC.pth`): ⏩ Instant upscaler, downloaded from the author's GitHub release on first use, not shipped | CC BY 4.0 |
| 4x-UltraSharpV2 and 4x-UltraSharpV2 Lite by Kim2091 ([Kim2091/UltraSharpV2](https://huggingface.co/Kim2091/UltraSharpV2), `.safetensors`): ⏩ Instant upscalers, downloaded from the author's repository on first use, not shipped | CC BY-NC-SA 4.0 (non-commercial use only) |
| 4xNomosWebPhoto RealPLKSR by Philip Hofmann ([Phhofm/models](https://github.com/Phhofm/models/releases/tag/4xNomosWebPhoto_RealPLKSR)): ⏩ Instant upscaler, downloaded from the author's GitHub release on first use, not shipped | CC BY 4.0 |
| Protoart Speech, Protoart Kaboom, Protoart Chatter (`app/renderer/assets/fonts/protoart`): original fonts made for this project by `packaging/fonts/build_comic_fonts.py` | SIL Open Font License 1.1 (`assets/fonts/protoart/OFL-protoart.txt`) |
| Comic lettering font pack, bundled in `app/renderer/assets/fonts` (licence texts in `assets/fonts/licences`): Comic Neue (© The Comic Neue Project Authors), Shantell Sans (© The Shantell Sans Project Authors), Patrick Hand (© Patrick Wagesreiter), Architects Daughter (© Kimberly Geswein), Bangers (© The Bangers Project Authors), Bowlby One SC (© Vernon Adams), Titan One (© Rodrigo Fuenzalida), Boogaloo (© John Vargas Beltrán), Bubblegum Sans (© Angel Koziupa) | SIL Open Font License 1.1 |
| Luckiest Guy (© Astigmatic), Chewy and Permanent Marker (© Font Diner / Sideshow), bundled in `app/renderer/assets/fonts` | Apache-2.0 |
| IC-Light background-conditioned weights (`lllyasviel/ic-light`, `iclight_sd15_fbc.safetensors`): Relight's reference-picture mode, downloaded on first use, not shipped | Apache-2.0 |
| spandrel ([chaiNNer-org/spandrel](https://github.com/chaiNNer-org/spandrel), © 2024 The ChaiNNer Organization): the DAT, RealPLKSR and DySample network code and checkpoint-reading logic in `backend/postprocess/sr_arch.py` (adapted: inference only, no einops / timm) | MIT |
| DAT, Dual Aggregation Transformer ([zhengchen1999/DAT](https://github.com/zhengchen1999/DAT), © Zheng Chen et al.), via spandrel, in `sr_arch.py` | Apache-2.0 |
| PLKSR / RealPLKSR ([dslisleedh/PLKSR](https://github.com/dslisleedh/PLKSR), © 2024 Dongheon Lee) and DySample ([tiny-smart/dysample](https://github.com/tiny-smart/dysample)), via spandrel, in `sr_arch.py` | MIT |
| IC-Light ([lllyasviel/IC-Light](https://github.com/lllyasviel/IC-Light)): 💡 Relight is our own implementation of the method in its demo; its weights (`iclight_sd15_fc.safetensors` from [lllyasviel/ic-light](https://huggingface.co/lllyasviel/ic-light)) are downloaded on first use, not shipped (the project states no separate licence for them) | Apache-2.0 (code) |
| Tencent Hunyuan 3D 2.0 (Make 3D: currently not offered in the app; the code stays for later) ([Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) code at a pinned commit, `tencent/Hunyuan3D-2mini` weights): 🧊 Make 3D, downloaded on first use after you accept its licence, not shipped. Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of “Tencent Hunyuan” are owned by Tencent or its affiliate. Protoart Studio is not affiliated with, sponsored or endorsed by Tencent. The licence doesn't apply in the EU, the UK and South Korea. Its libraries einops (MIT), trimesh (MIT), scikit-image (BSD-3-Clause), pymeshlab (GPL-3.0, run as a separate download) are installed with it. The approach follows [Modly](https://github.com/lightningpixel/modly) (MIT) | Tencent Hunyuan 3D 2.0 Community License |
| rembg models (U²-Net, U²-Net human seg, IS-Net general use; isnet-anime by SkyTNT), downloaded from [danielgatis/rembg](https://github.com/danielgatis/rembg) releases on first use, used by ✂ Cut out's other finders; rembg itself is MIT (only its model files are used) | Apache-2.0 |
| MOSS-Image ([OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image)); MLX weights [VisualInference/MOSS-Image-SFT-MLX-compact](https://huggingface.co/VisualInference/MOSS-Image-SFT-MLX-compact) (pinned revision; includes the Qwen3.5-9B text encoder and the FLUX.2 small VAE decoder) | Apache-2.0 |
| MOSS-Image Turbo adapters ([VisualInference/MOSS-Image-SFT-Turbo-MLX](https://huggingface.co/VisualInference/MOSS-Image-SFT-Turbo-MLX), destripe LoRA from [nynxz/MOSS-Image](https://huggingface.co/nynxz/MOSS-Image)), pinned revisions | Apache-2.0 |
| moss-image-mlx ([felix-ab/moss-image-mlx](https://github.com/felix-ab/moss-image-mlx), installed at a pinned commit into its own environment on first use) | Apache-2.0 |
| MiniMax-H3-Image ([MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)); INT8 ConvRot files (and, on 64 GB+ Macs when 🧱🧱 Full BF16 is ticked, the pruned BF16 DiT and BF16 prompt reader, fetched on the Mac, never re-hosted) [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) (pinned revision), turned into a 4-bit copy on the user's Mac; downloaded only after the user accepts its licence, never redistributed by this project | MiniMax-H3-Image Community License (not in the US, EU, UK or Republic of Korea; outputs may not improve other AI models) |
| h3-image-mlx ([Anionex/h3-image-mlx](https://github.com/Anionex/h3-image-mlx) @ e8b83f2, vendored unmodified in `backend/vendor/h3_image_mlx` with its LICENSE and NOTICE; its Metal kernels from ddalcu/mlx-serve) | Apache-2.0 (kernels MIT) |
| ControlNet 1.1 (lllyasviel: canny, depth, lineart, scribble, soft edge, openpose, tile) | CreativeML OpenRAIL-M |
| QR Code Monster v2 ControlNet (monster-labs/control_v1p_sd15_qrcode_monster, `v2/`): the QR code / pattern guide, downloaded on first use, not shipped | OpenRAIL++ |
| LCM-LoRA SD 1.5 / SDXL (latent-consistency, ⚡ fast mode) | CreativeML OpenRAIL++-M |
| RT-DETR (PekingU/rtdetr_r50vd_coco_o365, person detector for pose) | Apache-2.0 |
| ViTPose (usyd-community/vitpose-base-simple, pose) | Apache-2.0 |
| Krea-2 Pose Control-LoRA (© 2026 Adhit; [adhit-420/Krea-2-PoseControl-LoRA-checkpoints](https://huggingface.co/adhit-420/Krea-2-PoseControl-LoRA-checkpoints), `release/krea2-pose-control-mix025.safetensors`, SHA-256 pinned): downloaded on first use by 🦴 Follow a pose with Krea 2, not redistributed. `backend/krea2_pose.py` ports its PoseBridge skeleton renderer from [s-adhit/krea2-pose-control-LoRA](https://github.com/s-adhit/krea2-pose-control-LoRA) (MIT) | MIT |
| SAM 3.1 (Meta; [unsloth/sam3.1](https://huggingface.co/unsloth/sam3.1), the transformers Sam3Model format, pinned revision `cd35389`): no SAM code shipped (it runs with transformers' own Sam3Model, Apache-2.0); its weights and LICENSE are downloaded on first use by 🎭 Person swap, not redistributed | SAM License (Meta): royalty-free, commercial use allowed; no military, weapons, nuclear or espionage use; its terms come with the download |
| Enhancer extras (philz1337x/loras, philz1337x/embeddings, Civitai-originated detail LoRAs / negative embeddings) | as published by their authors; see each file's source page |
| ERNIE-Image community builds (OzzyGT SDNQ 4/8-bit, unsloth GGUF, mflux-community MLX) | Apache-2.0 (derived from baidu/ERNIE-Image); see each repository |
| Qwen2.5 0.5B / 1.5B Instruct (prompt enhancer) | Apache-2.0 |
| Anima / Anima Turbo ([circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima), [circlestone-labs/Anima-Base-v1.0-Diffusers](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers); built on NVIDIA Cosmos-Predict2 2B, Qwen3 0.6B, Qwen-Image VAE; downloaded on first use, not bundled) | CircleStone Labs Non-Commercial License + NVIDIA Open Model License (**model: non-commercial**; generated pictures may be used commercially) |
| Xinsir ControlNet Union ProMax SDXL ([xinsir/controlnet-union-sdxl-1.0](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0), downloaded on first use) | Apache-2.0 |
| NexFace ([ExoFi-Labs/Nexface](https://github.com/ExoFi-Labs/Nexface)): the idea of 🔁 Face swap on videos and many files at once; it has no licence, so none of its code is used (the app's own code, models as listed here) | no code used |
| RefControl depth LoRA for FLUX.2 Klein 4B ([thedeoxen/refcontrol-FLUX.2-klein-4B-reference-depth-lora](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-4B-reference-depth-lora); downloaded on first use of 🌊 Character into a depth map) | Apache-2.0 |
| Depth Anything 3 Small / Base / Mono-Large ([ByteDance-Seed/depth-anything-3](https://github.com/ByteDance-Seed/depth-anything-3); ONNX exports from [SpatialHub/depth-anything-3-onnx](https://huggingface.co/SpatialHub/depth-anything-3-onnx), downloaded on first use) | Apache-2.0 |
| Marigold Depth v1.1 ([prs-eth/marigold-depth-v1-1](https://huggingface.co/prs-eth/marigold-depth-v1-1), downloaded on first use) | CreativeML Open RAIL++-M |
| AlphaFace ([andrewyu90/Alphaface_Official](https://github.com/andrewyu90/Alphaface_Official); file alphaface_256.onnx from [facefusion/models-3.9.0](https://huggingface.co/facefusion/models-3.9.0), downloaded on first use of 🔁 Face swap → AlphaFace) | code MIT; weights **non-commercial** as FaceFusion lists them |
| GhostFace v1 / v2 / v3 ([ai-forever/ghost](https://github.com/ai-forever/ghost); ghost_N_256.onnx from facefusion/models-3.0.0, with FaceFusion's crossface_ghost.onnx converter from facefusion/models-3.4.0; downloaded on first use) | Apache-2.0 |
| XSeg 1 / 2 / 3 occlusion finders (DeepFaceLab; xseg_1/2.onnx from facefusion/models-3.1.0, xseg_3.onnx from facefusion/models-3.2.0; downloaded on first use, not bundled) | GPL-3.0 (model files only; no DeepFaceLab code is used) |
| GPEN-BFR 512 / 1024 ([yangxy/GPEN](https://github.com/yangxy/GPEN); gpen_bfr_512/1024.onnx from facefusion/models-3.0.0, downloaded on first use of Restore faces → GPEN) | **non-commercial** as FaceFusion lists them |
| DDColor / DDColor artistic ([piddnad/DDColor](https://github.com/piddnad/DDColor); ddcolor.onnx / ddcolor_artistic.onnx from facefusion/models-3.0.0, downloaded on first use of 🎨 Colourise) | Apache-2.0 |
| inswapper_128 (fp16) and ArcFace w600k_r50 (InsightFace; files from [facefusion/models-3.0.0](https://huggingface.co/facefusion/models-3.0.0), downloaded on first use of 🔁 Face swap) | InsightFace models: **non-commercial research use only** |
| Unlimited-SVG ([baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG), weights [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)): ✒️ Vectorize → 🧠 AI redraw; downloaded on first set-up and turned into an 8-bit Mac copy on this Mac | MIT |
| mlx-vlm 0.8.3 ([Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm), © 2025 Prince Canuma): installed into its own environment for Unlimited-SVG | MIT |
| TaoMate-H3 3-step adapter ([TaoLiveAIGC/TaoMate-H3](https://huggingface.co/TaoLiveAIGC/TaoMate-H3)), rank-19 ComfyUI copy by Kijai ([Kijai/MiniMax-H3_comfy](https://huggingface.co/Kijai/MiniMax-H3_comfy) @ 098f8c4): 🎬 Video → 🚀 3 steps; downloaded on first use, checked by SHA-256, not redistributed | MiniMax H3 Community License (a MiniMax H3 Model Derivative) |
| Phosphene ([mrbizarro/phosphene](https://github.com/mrbizarro/phosphene), © 2026 Mr. Bizarro): the 3-step schedule (points 0, 16, 33, 49 of 50), the loudness levelling targets (`h3_loudness.py`) and the prompt guards (`h3_guards.py`) follow its work; our own code | MIT |
| Kandinsky ImageSR 2.0 ([kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)); 4-bit MLX build [vanch007/Kandinsky-ImageSR-2.0-mlx-4bit](https://huggingface.co/vanch007/Kandinsky-ImageSR-2.0-mlx-4bit), downloaded on first use; its VAE is FLUX.1-schnell's (Apache-2.0) | MIT |
| mlx-kandinsky-imagesr-2 ([vanch007/mlx-kandinsky-imagesr-2](https://github.com/vanch007/mlx-kandinsky-imagesr-2) @ 6ff513b, © 2026 Vanch Ye): installed into its own environment for Kandinsky ImageSR | MIT |
| VisionPsy2 ([tether-ai-research/qvac-visionpsy2](https://github.com/tether-ai-research/qvac-visionpsy2), Tether Data, S.A. de C.V.): no code shipped; the weights qvac/VisionPsy2-850M and qvac/VisionPsy2-490M are downloaded from Hugging Face when picked as the picture reader, not redistributed; fine-tuned from Qwen/Qwen3.5-0.8B (Apache 2.0) | Apache 2.0 (its README: "for research and educational purposes") |
| BiRefNet-V2 ([ZhengPeng7/BiRefNet-V2](https://github.com/ZhengPeng7/BiRefNet-V2), © 2025 Peng Zheng): no code shipped; its official ONNX exports (ZhengPeng7/BiRefNet-V2-DIS5K, -V2_lite-DIS5K, -V2-HRSOD, -V2-COD on Hugging Face) are downloaded on first use for ✂ Cut out, not redistributed | code MIT; weights MIT and Meta DINOv3 License |
| ComfyUI-MiniMaxH3Mod ([Luisacaotica/ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod), © 2026 Luisa): `backend/h3_refmod.py` is written from its RefMod format and strength mixing (core.py `H3RefMod.ref_block`, `_blur_latent`; nodes.py `_ref_blocks`), no code copied as-is; RefMod files are added by the user, none shipped or downloaded | MIT |
| Steppe ([TensorForger/ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe), © 2026 TensorForger): `backend/vendor/steppe_h3` @ 42e290d (unchanged), runs 🌾 Steppe-H3-Video; weights [TensorForger/Steppe-H3-Video](https://huggingface.co/TensorForger/Steppe-H3-Video), downloaded on first use, not redistributed | code MIT; weights MiniMax H3 Community License |
| Kromoss ([lodestones/Kromoss](https://huggingface.co/lodestones/Kromoss)): the picture model and its 8-step LoRA, downloaded on first use | Apache-2.0 |
| SeedVR2 7B, 8-bit MLX build ([AbstractFramework/seedvr2-7b-8bit](https://huggingface.co/AbstractFramework/seedvr2-7b-8bit)), downloaded on first use | Apache-2.0 |
| Models and LoRAs you download from Civitai or add yourself | whatever their authors chose: check the model's page |

Always check the model's own page for the current terms before using results commercially.

| Create → 🎞 Film → 📷 Z-Photo and 💥 Z-Comics styles (`app/renderer/app.js`, FILM_LOOKS) | The style texts of “Amazing Z-Photo” v4.0 and “Amazing Z-Comics” (`src/z-comics.txt`) by Martin Rizzo, https://github.com/martin-rizzo/AmazingZImageWorkflow (commit c1c271df5898df313731b936e9bc861e88d11d5c); brand names replaced | Unlicense (public domain) |

### Downloaded on first use, not part of the app (🎬 Video → Decoder)

| Component | Licence | How it's used |
|---|---|---|
| Sol-H3-VAE weights ([Efficient-Large-Model/Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE), NVIDIA) | MiniMax H3 Community License (distilled from the MiniMax-H3 VAE); NVIDIA's code Apache-2.0 | ⚡ Faster decoder: weights fetched on the Mac, pinned to the commit of the first download, never re-hosted |
| MiniMax-H3 CrispVAE weights ([indhic-ai/MiniMax-H3-CrispVAE](https://huggingface.co/indhic-ai/MiniMax-H3-CrispVAE)) | MiniMax H3 Community License (a Model Derivative of MiniMax H3) | ✨ Crisp decoder: as above |
| CrispVAE decoder code ([dheeai/ComfyUI-H3-CrispVAE](https://github.com/dheeai/ComfyUI-H3-CrispVAE) @ c965088, `crispvae.py`) | GPL-3.0 | Not included in the app or its source: downloaded unchanged on the Mac with its LICENSE, checked by SHA-256, and run as a separate program by `backend/h3_fast_vae_run.py` |

### Protoart Studio PC (Windows) only

| Component | Licence | How it's used |
|---|---|---|
| Python 3.12.7 for Windows ([astral-sh/python-build-standalone](https://github.com/astral-sh/python-build-standalone) 20241016, x86_64-pc-windows-msvc) | PSF License (Python); BSD-3-Clause (the build) | Bundled in the PC zip, SHA-256-checked at build time |
| Electron for Windows (win32-x64) | MIT | Bundled in the PC zip, SHA-256-checked at build time |
| PyTorch and torchvision, CUDA 12.8 builds ([pytorch.org](https://pytorch.org)) | BSD-3-Clause (with the NVIDIA CUDA runtime libraries under NVIDIA's own licence) | Not bundled: installed on the PC the first time the app opens, from PyTorch's own index |
| colorama, tzdata | BSD-3-Clause; Apache-2.0 | Bundled in the PC zip (Windows needs them) |
| diffusers 0.43.0, transformers 5.27.1, huggingface_hub 2.7.0, kernels, hf-xet, tomlkit ([Hugging Face](https://github.com/huggingface)) | Apache-2.0 (tomlkit MIT) | Bundled in the PC zip: newer than the Mac's pins, for the PC's diffusers pipelines (FLUX 3, MiniMax-H3, Krea 2, Qwen-Image 2.1, LTX-2.3…) |
| AI Toolkit ([ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) @ 6eb28f0, © Ostris, LLC) and its requirements | MIT (its requirements: their own licences) | PC only: LoRA training for the newer models. Not bundled: downloaded on the PC the first time you train, into its own folder and Python environment |
| MOSS-Image's pipeline (`pipeline_moss_image.py` in [OpenMOSS-Team/MOSS-Image-SFT / -Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)) | Apache-2.0 | PC only: loaded from the model's own repository with its weights (diffusers `custom_pipeline`) |
| FIBO-vlm ([briaai/FIBO-vlm](https://huggingface.co/briaai/FIBO-vlm)) | the model's own licence (as on the Mac) | PC: run with transformers; prompt layout as mflux's FiboVLM (MIT) |
| AlphaAnything ([WLuLi/AlphaAnything](https://github.com/WLuLi/AlphaAnything)) | Apache-2.0 | `backend/alpha_torch.py` (PC) is written from its PyTorch modules, as `alpha_mlx.py` (Mac) is |
| Model weights on the PC (FLUX.1 / FLUX.2 / FLUX 3, Z-Image, ERNIE, Qwen-Image 2.1, Krea 2, FIBO 2.0, Ideogram 4, MiniMax-H3, LTX-2.3, Wan 2.2) | each model's own licence (as listed in the app) | Not bundled: downloaded from the makers' Hugging Face pages on the PC when first used |
