"""Image generation engine built on Hugging Face diffusers.

One pipeline is kept loaded at a time. Switching models unloads the previous one
to free unified memory. LoRAs are loaded as named adapters so a stack of them can
be mixed with individual weights and swapped without reloading the base model.
"""
import gc
import math
import json
import platform
import os
import sys
import random
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import nsfw as nsfw_words
import jobclock
import kept
import paths
import licences
import kv_cache
import samplers
import thumbs
import loras as lora_scan
import model_hub

# ---------------------------------------------------------------- model catalogue
MODELS = {
    "sd15": {
        "label": "Stable Diffusion 1.5", "family": "sd15",
        "repo": "stable-diffusion-v1-5/stable-diffusion-v1-5", "variant": "fp16",
        "download_gb": 4.3, "min_ram_gb": 8,
        "defaults": {"width": 512, "height": 512, "steps": 25, "cfg": 7.0},
    },
    "sdxl_int8": {
        "label": "SDXL Base 1.0 · 8-bit", "family": "sdxl",
        "repo": "stabilityai/stable-diffusion-xl-base-1.0", "variant": "fp16",
        # First load downloads the fp16 release (~7 GB), converts the UNet to 8-bit (SDNQ)
        # and saves that copy (~4.4 GB) under ~/.beestudio/quantized; later loads use the copy.
        "quantize_unet": "int8", "local_name": "sdxl_base_1.0_int8",
        "download_gb": 7.0, "disk_gb": 4.4, "min_ram_gb": 8,
        "defaults": {"width": 1024, "height": 1024, "steps": 30, "cfg": 6.0},
    },
    # The original full-precision SDXL (the same download the 8-bit build is made from). Needed to train
    # SDXL LoRAs; also usable for pictures (Low-memory mode is switched on automatically under 16 GB).
    "sdxl_base_fp16": {
        "label": "SDXL Base 1.0 · full precision", "family": "sdxl",
        "repo": "stabilityai/stable-diffusion-xl-base-1.0", "variant": "fp16",
        "download_gb": 7.0, "min_ram_gb": 16, "low_memory_min_ram_gb": 8,
        "defaults": {"width": 1024, "height": 1024, "steps": 30, "cfg": 6.0},
    },
    # ERNIE-Image builds (all quantized). Sizes exclude the optional prompt enhancer ("pe"),
    # which is only downloaded the first time you switch it on.
    "ernie_turbo_q6": {
        "label": "ERNIE-Image Turbo · 6-bit", "family": "ernie", "quant": "Q6_K",
        # transformer: Unsloth GGUF Q6_K; text encoder / VAE / tokenizer: 4-bit SDNQ build
        "repo": "OzzyGT/ERNIE_Image_Turbo_sdnq_dynamic_int4",
        "gguf_repo": "unsloth/ERNIE-Image-Turbo-GGUF", "gguf_file": "ernie-image-turbo-Q6_K.gguf",
        "config_repo": "baidu/ERNIE-Image-Turbo",
        "download_gb": 9.8, "pe_gb": 3.3, "min_ram_gb": 16,
        "defaults": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    },
    # Same model on the fast engine (MLX, like Draw Things): native 4-bit Apple GPU kernels.
    "ernie_turbo_mlx_q4": {
        "label": "ERNIE-Image Turbo · 4-bit · ⚡ fast engine", "family": "ernie", "quant": "Q4 MLX",
        "engine": "mlx", "mlx_repo": "mflux-community/ernie-image-turbo-mflux-q4", "mlx_base": "ernie-image-turbo",
        "download_gb": 6.6, "engine_gb": 1.5, "min_ram_gb": 8,
        "defaults": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    },
    # MiniMax-H3-Image (MiniMax, 33B; MiniMax-H3-Image Community License: not in the US, EU, UK or Korea): creates and
    # edits (up to 16 reference pictures) in 6 steps. A 4-bit copy made on this Mac streams from the drive, so it runs
    # on 8 GB Macs (~4 min at 1024). See h3_engine.py.
    "h3_image": {
        "label": "MiniMax-H3-Image · 4-bit · ✨ creates & edits", "family": "h3", "quant": "4-bit (made on this Mac)",
        "engine": "h3", "h3": True, "license": "MiniMax-H3-Image Community License",
        "download_gb": 49.3, "disk_gb": 27.0, "min_ram_gb": 8,
        "defaults": {"width": 1024, "height": 1024, "steps": 6, "cfg": 1.0},
    },
    # MOSS-Image (OpenMOSS, Apache-2.0): a 5B model made for lettering and layouts (signs, posters, covers),
    # on the Apple GPU with moss-image-mlx in its own Python. See moss_engine.py.
    "moss_turbo_mlx": {
        "label": "MOSS-Image · Turbo · ⚡ lettering & posters", "family": "moss", "quant": "8-bit MLX",
        "engine": "mlx", "moss": True, "moss_turbo": True,
        "mlx_repo": "VisualInference/MOSS-Image-SFT-MLX-compact", "mlx_revision": "310ab44798e3711eb134c1b7d30a73083c91af58",
        "mlx_patterns": ["*.json", "*.jinja", "LICENSE", "NOTICE", "scheduler/*", "text_encoder/*", "tokenizer/*",
                         "transformer/*", "vae/*"],
        "download_gb": 12.7, "engine_gb": 1.0, "min_ram_gb": 8, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 15, "cfg": 3.0},
    },
    "moss_mlx": {
        "label": "MOSS-Image · best quality (⚡ 4 steps with its mini turbo, or 50)", "family": "moss", "quant": "8-bit MLX",
        "engine": "mlx", "moss": True,
        "mlx_repo": "VisualInference/MOSS-Image-SFT-MLX-compact", "mlx_revision": "310ab44798e3711eb134c1b7d30a73083c91af58",
        "mlx_patterns": ["*.json", "*.jinja", "LICENSE", "NOTICE", "scheduler/*", "text_encoder/*", "tokenizer/*",
                         "transformer/*", "vae/*"],
        "download_gb": 12.1, "engine_gb": 1.0, "min_ram_gb": 8, "license": "Apache-2.0",
        "full_of": "moss_turbo_mlx", "defaults": {"width": 1024, "height": 1024, "steps": 50, "cfg": 3.0},
    },
    "moss_base_mlx": {  # 🧬 for LoRAs trained on MOSS-Image Base (Civitai's trainer): its own picture model, the reader
        # and decoder of the copy above; converted once into the app's format (moss_ckpt, folder of parts)
        "label": "MOSS-Image · Base (for LoRAs trained on Base, e.g. Civitai's trainer)", "family": "moss", "quant": "8-bit MLX",
        "engine": "mlx", "moss": True, "moss_base": True, "moss_base_repo": "OpenMOSS-Team/MOSS-Image-Base",
        "mlx_repo": "VisualInference/MOSS-Image-SFT-MLX-compact", "mlx_revision": "310ab44798e3711eb134c1b7d30a73083c91af58",
        "mlx_patterns": ["*.json", "*.jinja", "LICENSE", "NOTICE", "scheduler/*", "text_encoder/*", "tokenizer/*",
                         "transformer/*", "vae/*"],
        "download_gb": 22.5, "engine_gb": 1.0, "min_ram_gb": 8, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 25, "cfg": 2.5, "sampler": "er_sde"},
    },
    "kromoss_mlx": {  # 🧪 Kromoss (lodestones, Apache-2.0): a full fine-tune of MOSS-Image Base at 1024 px on 704k pictures;
        # its picture model is one file (ComfyUI's layout), converted once like your own MOSS files (moss_ckpt); the reader and
        # decoder are MOSS-Image's. 50 steps, guidance 3 as its maker says; ⚡ Kromoss Turbo (its 8-step LoRA, guidance 1) in Create
        "label": "Kromoss · MOSS-Image fine-tune by lodestones (50 steps, or ⚡ 8 with its turbo LoRA)", "family": "moss", "quant": "8-bit MLX",
        "engine": "mlx", "moss": True, "moss_file_hf": ["lodestones/Kromoss", "diffusion_models/kromoss_bf16_OPD-priming.safetensors"],
        "mlx_repo": "VisualInference/MOSS-Image-SFT-MLX-compact", "mlx_revision": "310ab44798e3711eb134c1b7d30a73083c91af58",
        "mlx_patterns": ["*.json", "*.jinja", "LICENSE", "NOTICE", "scheduler/*", "text_encoder/*", "tokenizer/*",
                         "transformer/*", "vae/*"],
        "download_gb": 22.5, "engine_gb": 1.0, "min_ram_gb": 8, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 50, "cfg": 3.0, "sampler": "flow_euler"},
    },
    "ernie_turbo_int4": {
        "label": "ERNIE-Image Turbo · 4-bit (smallest)", "family": "ernie", "quant": "int4",
        "repo": "OzzyGT/ERNIE_Image_Turbo_sdnq_dynamic_int4",
        "download_gb": 7.6, "pe_gb": 3.3, "min_ram_gb": 16,
        "defaults": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    },
    "ernie_turbo_int8": {
        "label": "ERNIE-Image Turbo · 8-bit", "family": "ernie", "quant": "int8",
        "repo": "OzzyGT/ERNIE_Image_Turbo_sdnq_dynamic_int8",
        "download_gb": 12.6, "pe_gb": 4.6, "min_ram_gb": 24,
        "defaults": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    },
    # FLUX.1 [schnell] by Black Forest Labs (Apache-2.0), 4 steps, on the fast engine (MLX).
    # Community MLX conversions made with the same mflux version the fast engine uses.
    "flux_schnell_mlx_q3": {
        "label": "FLUX.1 Schnell · 3-bit · ⚡ fast engine (for 8 GB Macs)", "family": "flux", "quant": "Q3 MLX",
        "engine": "mlx", "mlx_repo": "mflux-community/flux-1-schnell-mflux-q3", "mlx_base": "schnell",
        "download_gb": 7.5, "engine_gb": 1.5, "min_ram_gb": 8, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg": 0.0},
    },
    "flux_schnell_mlx_q4": {
        "label": "FLUX.1 Schnell · 4-bit · ⚡ fast engine", "family": "flux", "quant": "Q4 MLX",
        "engine": "mlx", "mlx_repo": "mflux-community/flux-1-schnell-mflux-q4", "mlx_base": "schnell",
        "download_gb": 9.6, "engine_gb": 1.5, "min_ram_gb": 16, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg": 0.0},
    },
    "flux_schnell_mlx_q8": {
        "label": "FLUX.1 Schnell · 8-bit · ⚡ fast engine (best quality)", "family": "flux", "quant": "Q8 MLX",
        "engine": "mlx", "mlx_repo": "mflux-community/flux-1-schnell-mflux-q8", "mlx_base": "schnell",
        "download_gb": 18.0, "engine_gb": 1.5, "min_ram_gb": 32, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg": 0.0},
    },
    # FLUX.1 [dev] by Black Forest Labs: higher quality than Schnell (25 steps), for Macs with lots of memory. The
    # official files (gated: accept the licence on Hugging Face and save a token in Settings → Models) are shrunk to
    # 8-bit by the fast engine as they load. FLUX.1 [dev] Non-Commercial License: pictures for personal use only.
    "flux_dev_mlx_q8": {
        "label": "FLUX.1 Dev · 8-bit · ⚡ fast engine (32 GB Macs, non-commercial licence)", "family": "flux",
        "quant": "Q8 MLX", "engine": "mlx", "mlx_repo": "black-forest-labs/FLUX.1-dev", "mlx_base": "dev",
        "mlx_quantize": 8, "mlx_patterns": ["model_index.json", "transformer/*", "text_encoder/*", "text_encoder_2/*",
                                             "tokenizer/*", "tokenizer_2/*", "vae/*", "scheduler/*"],
        "download_gb": 33.5, "engine_gb": 1.5, "min_ram_gb": 32, "license": "FLUX.1 [dev] Non-Commercial",
        "gated": True,
        "defaults": {"width": 1024, "height": 1024, "steps": 25, "cfg": 3.5},
    },
    # 🖌 FLUX.1 Fill [dev] (Black Forest Labs' FLUX.1 Tools, Nov 2024): fills a painted area or a widened canvas so it
    # matches what's around it. The full 12B FLUX.1: its official files (gated, ~33.5 GB) are shrunk once on this Mac
    # (flux_fill_copy.py: 3-bit on 8-12 GB Macs, 4-bit up to 28 GB, 8-bit above) into a copy beside the downloads.
    # Used by Image to image → ✨ Edit with words (a painted area) and ↔ Expand, not by Create. FLUX.1 [dev]
    # Non-Commercial licence. Guidance 30 is BFL's own setting for it.
    "flux_fill_mlx": {
        "label": "FLUX.1 Fill · ⚡ fast engine (painted areas & Expand, non-commercial)", "family": "flux",
        "quant": "Q3/Q4/Q8 MLX (made on this Mac)", "engine": "mlx", "mlx_repo": "black-forest-labs/FLUX.1-Fill-dev",
        "mlx_base": "dev", "flux_fill": True, "download_gb": 33.5, "engine_gb": 1.5, "min_ram_gb": 8,
        "license": "FLUX.1 [dev] Non-Commercial", "gated": True,
        "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg": 30.0},
    },
    # FLUX.2 [klein] 4B by Black Forest Labs (Apache-2.0, January 2026): a newer, smaller FLUX that follows
    # prompts and writes text better than FLUX.1 Schnell, in 4 steps. Its text encoder is Qwen3 (sentences in
    # many languages). A community 4-bit MLX conversion (~4.6 GB), pinned to one revision so the files can't
    # change under us; the fast engine drops the text encoder while it draws, so it fits an 8 GB Mac.
    "flux2_klein_mlx_q4": {
        "label": "FLUX.2 Klein 4B · 4-bit · ⚡ fast engine (newest, for 8 GB Macs)", "family": "flux2",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "ar9av/FLUX.2-klein-4B-mflux-4bit",
        "mlx_revision": "86214a1c1caaea43b7c25b452b74ec08cd33d3e7", "mlx_base": "flux2-klein-4b",
        "download_gb": 4.6, "engine_gb": 1.5, "min_ram_gb": 8, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg": 1.0},
    },
    # 🧱 Full ("Base") models for Macs with more memory: the models before they were distilled into their Turbo / 4-step
    # versions. Real guidance (two passes a step) and 25-50 steps: finer detail, more variety, a negative prompt that
    # works, and the best fit for LoRAs trained on Base; several times slower. All are mflux-community's ready-made 4-bit
    # fast-engine copies (mflux 0.24 runs each by its base name), so nothing is converted on the Mac.
    "flux2_klein_base4b_mlx_q4": {
        "label": "FLUX.2 Klein 4B Base · 4-bit · ⚡ fast engine (full model, slower; 16 GB+)", "family": "flux2",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/flux-2-klein-base-4b-mflux-q4",
        "mlx_revision": "f69aa0b43285d0db24695ba68faabbdb1a0ad016", "mlx_base": "flux2-klein-base-4b", "klein_size": "4b",
        "full_of": "flux2_klein_mlx_q4", "download_gb": 4.6, "engine_gb": 1.5, "min_ram_gb": 16, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 28, "cfg": 4.0},
    },
    # (9B Base at 4-bit peaked at ~22 GB at 512 px with plain mflux: 32 GB Macs)
    "flux2_klein_base9b_mlx_q4": {
        "label": "FLUX.2 Klein 9B Base · 4-bit · ⚡ fast engine (full model, slowest; 32 GB+; non-commercial)", "family": "flux2",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/flux-2-klein-base-9b-mflux-q4",
        "mlx_base": "flux2-klein-base-9b", "klein_size": "9b", "full_of": "flux2_klein9b_mlx_q4",
        "download_gb": 9.5, "engine_gb": 1.5, "min_ram_gb": 32, "license": "FLUX Non-Commercial",
        "defaults": {"width": 1024, "height": 1024, "steps": 28, "cfg": 4.0},
    },
    "zimage_base_mlx_q4": {
        "label": "Z-Image Base · 4-bit · ⚡ fast engine (full model, slower; 16 GB+)", "family": "zimage",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/z-image-base-mflux-q4", "mlx_base": "z-image",
        "full_of": "zimage_turbo_mlx_q4", "download_gb": 6.0, "engine_gb": 1.5, "min_ram_gb": 16, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 28, "cfg": 4.0},
    },
    "ernie_base_mlx_q4": {
        "label": "ERNIE-Image Base · 4-bit · ⚡ fast engine (full model, slower; 16 GB+)", "family": "ernie",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/ernie-image-base-mflux-q4", "mlx_base": "ernie-image",
        "full_of": "ernie_turbo_mlx_q4", "download_gb": 6.2, "engine_gb": 1.5, "min_ram_gb": 16, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 50, "cfg": 4.0},
    },
    "flux3_klein_base_mlx_q4": {
        "label": "FLUX 3 Image Klein Base · 4-bit · ⚡ fast engine (full model, slower; 16 GB+)", "family": "flux3",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/flux-3-image-klein-base-mflux-q4",
        "mlx_base": "flux3-image-klein-base", "full_of": "flux3_klein_mlx_q4", "download_gb": 5.3, "engine_gb": 1.5,
        "min_ram_gb": 16, "license": "FLUX Kommunity (non-commercial; commercial pictures under US$5M revenue)",
        "defaults": {"width": 1024, "height": 1024, "steps": 50, "cfg": 4.0},
    },
    "flux_dev_mlx_q4": {
        "label": "FLUX.1 Dev · 4-bit · ⚡ fast engine (full model of Schnell; 16 GB+, non-commercial)", "family": "flux",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/flux-1-dev-mflux-q4", "mlx_base": "dev",
        "full_of": "flux_schnell_mlx_q4", "download_gb": 9.6, "engine_gb": 1.5, "min_ram_gb": 16,
        "license": "FLUX.1 [dev] Non-Commercial", "defaults": {"width": 1024, "height": 1024, "steps": 25, "cfg": 3.5},
    },
    # Krea 2 Raw: Krea 2 before its Turbo distillation (12B). 15.8 GB at 4-bit, with guidance: 48 GB Macs.
    "krea2_raw_mlx_q4": {
        "label": "Krea 2 Raw · 4-bit · ⚡ fast engine (full model, slowest; 48 GB+)", "family": "krea2",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/krea-2-raw-mflux-q4", "mlx_base": "krea-2-raw",
        "full_of": "krea2_turbo_mlx_q4", "download_gb": 15.8, "engine_gb": 1.5, "min_ram_gb": 48, "license": "Krea 2 Community",
        "defaults": {"width": 1024, "height": 1024, "steps": 30, "cfg": 4.0},
    },
    # FLUX 3 Image Klein (Black Forest Labs, 5.6B + Qwen3-VL-4B text encoder, FLUX.2 VAE): makes pictures and edits
    # them with up to 10 reference pictures; reads layout boxes in the prompt and spells text well. Distilled: 16
    # steps, no guidance. mflux-community's 4-bit MLX conversion (5.3 GB, text encoder and tokenizer included, not
    # gated), pinned to one revision; the fast engine drops the text encoder while it draws, so it fits 8 GB Macs.
    # FLUX Kommunity License v1.0: non-commercial use, plus selling pictures for people and businesses under
    # US$5M a year in revenue.
    "flux3_klein_mlx_q4": {
        "label": "FLUX 3 Image Klein · 4-bit · ⚡ fast engine (newest, makes and edits)", "family": "flux3",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/flux-3-image-klein-mflux-q4",
        "mlx_revision": "79c0034de040c460e9685bf0127f40af042a2abe", "mlx_base": "flux3-image-klein",
        "download_gb": 5.3, "engine_gb": 1.5, "min_ram_gb": 8, "license": "FLUX Kommunity (non-commercial; "
        "commercial pictures under US$5M revenue)",
        "defaults": {"width": 1024, "height": 1024, "steps": 16, "cfg": 1.0},
    },
    # FLUX.2 [klein] 9B: the bigger Klein (sharper detail, better text), community 4-bit MLX conversion. 16 GB+ keep it
    # all loaded; on 8 GB Macs its Qwen3-8B text reader is loaded on its own to read a new prompt (mlx_worker's 🪶
    # split, like Krea 2's), so ~5 GB is in memory while it draws. Its licence is FLUX Non-Commercial (the 4B: Apache-2.0).
    "flux2_klein9b_mlx_q4": {
        "label": "FLUX.2 Klein 9B · 4-bit · ⚡ fast engine (sharper; non-commercial)", "family": "flux2",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/flux2-klein-9b-mflux-q4",
        "mlx_revision": "fcbc7528d6b4193cca919390a2a8b5b59e601f65", "mlx_base": "flux2-klein-9b",
        "download_gb": 9.5, "engine_gb": 1.5, "min_ram_gb": 16, "low_memory_min_ram_gb": 8, "license": "FLUX Non-Commercial",
        "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg": 1.0},
    },
    # Z-Image Turbo ("ZIT", Tongyi-MAI / Alibaba, 6B, Apache-2.0): photoreal pictures and text in 9 steps. On 8 GB Macs
    # its text encoder is dropped while the picture is made (encoded prompts are kept), like FLUX.2 Klein's.
    "zimage_turbo_mlx_q4": {
        "label": "Z-Image Turbo · 4-bit · ⚡ fast engine", "family": "zimage",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/z-image-turbo-mflux-q4",
        "mlx_revision": "f427e257d8e6ffa03edd4d9ac554a05809da456c", "mlx_base": "z-image-turbo",
        "download_gb": 5.9, "engine_gb": 1.5, "min_ram_gb": 8, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 9, "cfg": 1.0},
    },
    # ✨ Z-Image Turbo 8-bit: the same model with about half the rounding of the 4-bit copy, so hair strands, knit and
    # skin texture stay closer to the full original (and LoRAs trained on it). ~11 GB (6.5 GB picture model); 16 GB+,
    # or "Load anyway" on 8 GB Macs (the text reader is set aside while drawing, but it's tight and slower).
    "zimage_turbo_mlx_q8": {
        "label": "Z-Image Turbo · 8-bit · ⚡ fast engine (sharper detail; 16 GB+)", "family": "zimage",
        "quant": "Q8 MLX", "engine": "mlx", "mlx_repo": "mflux-community/z-image-turbo-mflux-q8",
        "mlx_revision": "4ccff28917346aa9daae49cd3c477cf5260a242c", "mlx_base": "z-image-turbo",
        "sharper_of": "zimage_turbo_mlx_q4",
        "download_gb": 11.0, "engine_gb": 1.5, "min_ram_gb": 16, "license": "Apache-2.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 9, "cfg": 1.0},
    },
    # Qwen-Image 2.1 (Alibaba Qwen, 7B; Qwen research licence: non-commercial) and its 8-step Turbo. 24 GB+ keeps it all
    # loaded (~10 GB at 4-bit); on 8-16 GB Macs (low_ram) the fast engine reads each new prompt with its Qwen3-VL-8B text
    # reader (~5 GB) on its own, then loads the ~4.8 GB picture model (mlx_worker._qwen21_*: the same pictures).
    # Editing too: there the reader reads the prompt together with the pictures first (mlx_worker._qwen21_edit_*).
    "qwen21_turbo_mlx_q4": {
        "label": "Qwen-Image 2.1 Turbo · 4-bit · ⚡ fast engine (non-commercial)", "family": "qwen21",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/qwen-image-2-1-turbo-mflux-q4",
        "mlx_revision": "84970354375db04f65d3cd23ee7890ca11956e37", "mlx_base": "qwen-image-2.1-turbo",
        # ✏️ the same weights edit pictures too (mflux's QwenImage21Edit: up to 10 pictures, 8 steps, no guidance)
        "mlx_edit_class": "mflux.models.qwen21.variants.edit.qwen_image_21_edit:QwenImage21Edit",
        "mflux_min": [0, 24], "download_gb": 10.0, "engine_gb": 1.5, "min_ram_gb": 24, "low_memory_min_ram_gb": 8,
        "license": "Qwen Research (non-commercial)",
        "defaults": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    },
    "qwen21_mlx_q4": {
        "label": "Qwen-Image 2.1 · 4-bit · ⚡ fast engine (40 steps, non-commercial)", "family": "qwen21",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/qwen-image-2-1-mflux-q4",
        "mlx_revision": "b6c0fc76350650482d13aea89b316c28cd487f7f", "mlx_base": "qwen-image-2.1",
        "download_gb": 10.6, "engine_gb": 1.5, "min_ram_gb": 24, "low_memory_min_ram_gb": 8,
        "license": "Qwen Research (non-commercial)",
        "defaults": {"width": 1024, "height": 1024, "steps": 40, "cfg": 1.0},
    },
    # Krea 2 Turbo (Krea, Qwen-Image VAE; Krea 2 Community licence): 8 steps, ~16 GB at 4-bit with its full-precision
    # 8 GB text reader. 32 GB Macs keep it all loaded; on 16-24 GB Macs (low_ram) the fast engine reads each new prompt
    # with the text reader on its own, then loads the ~6.5 GB picture model (mlx_worker: peak ~9 GB, same pictures).
    # FIBO 2.0 by Bria (8.1B, structured JSON captions or a short sentence; Qwen3-VL 4B text encoder, FLUX.2 VAE).
    # CC BY-NC 4.0: non-commercial use only, commercial use needs Bria's own agreement. The ready-made 4-bit copies from
    # mflux-community (7.2 GB: transformer 4.3, text encoder 2.3, VAE 0.2) instead of Bria's 25.5 GB originals shrunk
    # while loading (that peaked at ~18 GB). Tested on an 8 GB M1 (1.6.43): Edit Turbo makes pictures from words too,
    # 1024 x 1024 in 4 steps ~4 min, 8 steps ~8 min, 1216 x 1216 8 steps ~11.5 min (peak 7.7-8.3 GB), read from a copy
    # on the Mac's own drive (from the external drive every first try hit the GPU timeout). Dev (30-50 steps with
    # guidance, twice the work a step) would take hours there: 16 GB Macs and up.
    "fibo2_turbo_mlx_q4": {
        "label": "FIBO 2.0 Edit Turbo · 4-bit · ⚡ fast engine (non-commercial)", "family": "fibo2",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/fibo-2-0-edit-turbo-mflux-q4",
        "mlx_revision": "b7c949d7e2a9e3e6b86859a3a97a40f7318293c4", "mlx_base": "fibo2-edit-turbo",
        "mlx_class": "mflux.models.fibo2.variants.txt2img.fibo2:Fibo2", "mflux_min": [0, 24],
        "mlx_edit_class": "mflux.models.fibo2.variants.edit.fibo2_edit:Fibo2Edit",  # ✏️ Edit with words (1-5 pictures, a mask)
        "download_gb": 7.2, "engine_gb": 1.5, "min_ram_gb": 8, "license": "CC BY-NC 4.0 (Bria)",
        "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg": 1.0},
    },
    "fibo2_dev_mlx_q4": {
        "label": "FIBO 2.0 Dev · 4-bit · ⚡ fast engine (16 GB Macs, non-commercial, slow)", "family": "fibo2",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/fibo-2-0-dev-mflux-q4", "mlx_base": "fibo2",
        "mlx_class": "mflux.models.fibo2.variants.txt2img.fibo2:Fibo2", "mflux_min": [0, 24],
        "mlx_edit_class": "mflux.models.fibo2.variants.edit.fibo2_edit:Fibo2Edit",  # ✏️ Edit with words (1-5 pictures, a mask)
        "download_gb": 7.2, "engine_gb": 1.5, "min_ram_gb": 16, "license": "CC BY-NC 4.0 (Bria)",
        "defaults": {"width": 1024, "height": 1024, "steps": 30, "cfg": 5.0},
    },
    "krea2_turbo_mlx_q4": {
        "label": "Krea 2 Turbo · 4-bit · ⚡ fast engine (16 GB+)", "family": "krea2",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "mflux-community/krea-2-turbo-mflux-q4",
        "mlx_revision": "fa0ba74dc2e50c4288a81216e05487c343196bf7", "mlx_base": "krea-2",
        "download_gb": 15.8, "engine_gb": 1.5, "min_ram_gb": 32, "low_memory_min_ram_gb": 16, "license": "Krea 2 Community",
        "defaults": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    },
    # 🪶 Krea 2 Turbo for 8 GB Macs (experimental): made once on this Mac from Krea's own files (krea/Krea-2-Turbo,
    # ~36 GB, gated: accept the licence on Hugging Face), kept in a folder you choose (an external drive is fine):
    # the picture model shrunk unevenly to ~4.75 GB (2-bit bulk, 3-bit attention query/key, 4-bit ends: krea2_mixed.py)
    # and the text reader to 8-bit (~4.3 GB), loaded in turn like Krea 2's 16 GB split. Softer than the 4-bit copy.
    "krea2_turbo_mlx_mixed": {
        "label": "Krea 2 Turbo · mixed 2/4-bit · ⚡ fast engine (8 GB Macs, experimental)", "family": "krea2",
        "quant": "mixed 2/3/4-bit MLX", "engine": "mlx", "mlx_repo": "", "mlx_base": "krea-2", "krea2_mixed": True,
        "download_gb": 36.0, "engine_gb": 1.5, "min_ram_gb": 8, "license": "Krea 2 Community", "gated": True,
        "defaults": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    },
    # Ideogram 4 (Ideogram, 9.3B single-stream DiT, Qwen3-VL-8B text encoder): posters, logos and lettering; reads
    # structured JSON captions best. Gated (accept the licence on Hugging Face and save a token in Settings → Models);
    # Ideogram 4 Non-Commercial licence. The official FP8 files are shrunk to 4-bit by the fast engine as they load;
    # with its 8B text encoder that needs a 24 GB Mac or more. 20 steps (Ideogram's default sampler; 12 = turbo, 48 = best).
    "ideogram4_mlx_q4": {
        "label": "Ideogram 4 · 4-bit · ⚡ fast engine (24 GB Macs, non-commercial)", "family": "ideogram4",
        "quant": "Q4 MLX", "engine": "mlx", "mlx_repo": "ideogram-ai/ideogram-4-fp8", "mlx_base": "ideogram-4-fp8",
        "mlx_class": "mflux.models.ideogram4.variants.txt2img.ideogram4:Ideogram4", "mlx_quantize": 4, "mflux_min": [0, 24],
        "download_gb": 18, "engine_gb": 1.5, "min_ram_gb": 24, "license": "Ideogram 4 Non-Commercial", "gated": True,
        "mlx_save_copy": True, "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg": 7.0},
    },
    # The same files shrunk further, to 3-bit (~8 GB in memory with its text encoder): an experiment for 16 GB Macs
    # (8 GB ones can try it with Settings → Load anyway; expect it to be slow). A little less detail than 4-bit.
    # Shrunk once and kept in fast-copies (mlx_save_copy), so later loads skip the 18 GB files.
    "ideogram4_mlx_q3": {
        "label": "Ideogram 4 · 3-bit · ⚡ fast engine (16 GB Macs, experimental, non-commercial)", "family": "ideogram4",
        "quant": "Q3 MLX", "engine": "mlx", "mlx_repo": "ideogram-ai/ideogram-4-fp8", "mlx_base": "ideogram-4-fp8",
        "mlx_class": "mflux.models.ideogram4.variants.txt2img.ideogram4:Ideogram4", "mlx_quantize": 3, "mflux_min": [0, 24],
        "download_gb": 18, "engine_gb": 1.5, "min_ram_gb": 16, "license": "Ideogram 4 Non-Commercial", "gated": True,
        "mlx_save_copy": True, "defaults": {"width": 1024, "height": 1024, "steps": 12, "cfg": 7.0},
    },
    # Anima (CircleStone Labs, 2B, anime / illustration; tags or sentences). Official diffusers files; the Turbo
    # build uses the official distilled transformer. CircleStone Labs Non-Commercial License (pictures may be sold).
    "anima_turbo": {
        "label": "Anima Turbo · anime (non-commercial licence)", "family": "anima", "anima_turbo": True,
        "download_gb": 5.9, "min_ram_gb": 8, "license": "CircleStone Labs Non-Commercial",
        "defaults": {"width": 768, "height": 1024, "steps": 10, "cfg": 1.0},
    },
    "anima_base": {
        "label": "Anima · anime, 30 steps (non-commercial licence)", "family": "anima",
        "download_gb": 5.6, "min_ram_gb": 12, "license": "CircleStone Labs Non-Commercial",
        "defaults": {"width": 768, "height": 1024, "steps": 30, "cfg": 4.5},
    },
    "dreamlite2_mobile": {  # ByteDance's 0.39B phone model: words → picture, and instruction edits (Image to image)
        "label": "DreamLite2 Mobile · tiny & quick, 4 steps (non-commercial licence)", "family": "dreamlite2",
        "dreamlite2": "mobile", "repo": "ByteDance/DreamLite2",
        "download_gb": 2.6, "min_ram_gb": 8, "license": "CC BY-NC 4.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg": 1.0},
    },
    "dreamlite2_base": {
        "label": "DreamLite2 Base · tiny, 20 steps (non-commercial licence)", "family": "dreamlite2",
        "dreamlite2": "base", "repo": "ByteDance/DreamLite2",
        "download_gb": 3.3, "min_ram_gb": 8, "license": "CC BY-NC 4.0",
        "defaults": {"width": 1024, "height": 1024, "steps": 20, "cfg": 7.5},
    },
    "ernie_int4": {
        "label": "ERNIE-Image · 4-bit (50 steps, best quality)", "family": "ernie", "quant": "int4",
        "repo": "OzzyGT/ERNIE_Image_sdnq_dynamic_int4",
        "download_gb": 7.6, "pe_gb": 3.3, "min_ram_gb": 16,
        "defaults": {"width": 1024, "height": 1024, "steps": 50, "cfg": 4.0},
    },
}
# 📜 the licences of the models above that don't name one in their entry (shown as a badge in 📦 Models: licences.py)
for _k, _lic in {"sd15": "CreativeML OpenRAIL-M", "sdxl_int8": "CreativeML Open RAIL++-M",
                 "sdxl_base_fp16": "CreativeML Open RAIL++-M"}.items():
    MODELS[_k].setdefault("license", _lic)
for _k, _v in MODELS.items():
    if _v.get("family") == "ernie":  # ERNIE-Image and its Turbo (Baidu): Apache-2.0
        _v.setdefault("license", "Apache-2.0")

# "Fast mode": official LCM speed LoRAs (4-8 steps instead of 25-30)
FAST_LORAS = {
    "sd15": ("latent-consistency/lcm-lora-sdv1-5", "pytorch_lora_weights.safetensors", 0.14),
    "sdxl": ("latent-consistency/lcm-lora-sdxl", "pytorch_lora_weights.safetensors", 0.4),
}
FAST_ADAPTER = "fast_lcm"

ERNIE_SIZES = [(1024, 1024), (848, 1264), (1264, 848), (768, 1376), (896, 1200), (1376, 768), (1200, 896)]
PE_EXTRA_RAM_GB = 6  # the ERNIE prompt enhancer is an extra language model
LOW_MEMORY_SAVES_GB = {"sd15": 2, "sdxl": 6}  # rough RAM saved by int8 low-memory mode


# ⏩ Instant upscalers other than the built-in 4x-UltraSharp (postprocess/realesrgan.py MODELS)
_EXTRA_UPSCALERS = ("realesrgan_x4plus", "realesrgan_x2plus", "realesr_general_x4v3", "realesrgan_anime6b",
                    "realesr_animevideov3", "animesharp", "nomos8ksc", "ultrasharpv2", "ultrasharpv2_lite",
                    "nomos_webphoto", "swinir_real_m", "swinir_real_l", "winky2_detailed", "winky2_fast")



def missing_lora_text(name, names):
    """The message for a LoRA that isn't in the LoRA folders any more, naming the closest one there is (renamed?)."""
    import difflib
    import re as _re
    words = lambda t: set(w for w in _re.split(r"[-_ .]+", t.lower()) if w)
    # a file renamed by adding a word ("amanda-zit-…" → "amanda-zit-further-…") keeps every old word: that one first
    kept = sorted((n for n in names if words(name) <= words(n)), key=len)
    near = kept[:1] or difflib.get_close_matches(name, names, n=1, cutoff=0.6)
    return (f"LoRA '{name}' isn't in your LoRA folders any more (renamed, moved or deleted since it was picked). "
            + (f"Did you mean '{near[0]}'? " if near else "")
            + "Take it off the LoRA list and add it again from + LoRA….")


def renamed_lora(name, available, family=None):
    """A LoRA picked under a name that's gone: the file it was most likely renamed to, when that's clear (a name that
    keeps every word of the old one, e.g. "humid-p-moss-…" → "humid-p-further-moss-…", the shortest such of its type,
    and only one of them), else None."""
    import re as _re
    words = lambda t: set(w for w in _re.split(r"[-_ .]+", str(t).lower()) if w)  # noqa: E731
    old = words(name)
    if not old:
        return None
    cands = [n for n, l in available.items() if old <= words(n) and (family is None or l.get("family") == family)]
    if not cands:
        return None
    best = min(len(words(n)) for n in cands)
    top = [n for n in cands if len(words(n)) == best]
    return top[0] if len(top) == 1 else None


def person_column(face_xs, which, of):
    """👥 The strip of the picture (x0, x1 as 0..1) that belongs to the which-th of `of` people from the left: the
    borders sit half way between neighbouring faces when that many faces are found, else the picture is split evenly."""
    which = max(1, min(int(which), int(of)))
    xs = sorted(float(x) for x in face_xs)
    if len(xs) != of:  # more or fewer faces than people (one in the background, one turned away): split evenly
        xs = []
    if len(xs) == of and of > 1:
        cuts = [0.0] + [(xs[k] + xs[k + 1]) / 2 for k in range(of - 1)] + [1.0]
    else:
        cuts = [k / of for k in range(of + 1)]
    pad = 0.04  # a little room over each border (an arm, hair)
    return max(0.0, cuts[which - 1] - pad), min(1.0, cuts[which] + pad)

class Cancelled(Exception):
    pass


class Skipped(Exception):
    """The current image was skipped; the job carries on with its next image."""


def split_alpha(image):
    """A see-through picture (a ✂ cut-out) -> (the picture on black, as the app shows it, its transparency); any other
    picture -> (RGB, None). Upscalers draw the RGB only: without this the colour hidden under the see-through part
    (often the old background) came back, and the result lost its transparency."""
    from PIL import Image
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        if alpha.getextrema()[0] < 255:
            flat = Image.new("RGB", rgba.size, (0, 0, 0))
            flat.paste(rgba, mask=alpha)
            return flat, alpha
    return image.convert("RGB"), None


def put_alpha(out, alpha):
    """The transparency of split_alpha back on the bigger picture."""
    if alpha is None:
        return out
    from PIL import Image
    out = out.convert("RGBA")
    out.putalpha(alpha.resize(out.size, Image.LANCZOS))
    return out


def plain_tile(tile, limit=2.0):
    """True for a tile with almost no detail (sky, a plain wall, a blurred background): its average edge strength
    (Laplacian, on a 128 px grey copy) is under `limit` out of 255. Tiled upscale leaves those as they are."""
    import numpy as np
    g = np.asarray(tile.convert("L").resize((128, 128)), dtype=np.float32)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    return float(lap.mean()) < limit


def look_info(args):
    """What was put on top of the prompt (🎨 style preset, 🎞 film look) and the quality extras switched on, so a
    picture's info says which were used."""
    out = {}
    for key in ("style", "film_look", "h3_preset"):  # 🧠 MiniMax-H3-Image's layout preset (Manga draft page…) too
        if key == "h3_preset" and args.get("model") and not str(args.get("model")).startswith("h3"):
            continue  # (a preset left set from MiniMax-H3 does nothing on other models: don't say it was used)
        v = args.get(key)
        if isinstance(v, str) and v.strip() and v.strip() != "any":
            out[key] = v.strip()[:80]
    return out


def recipe_opts(args):
    """What was picked in a recipe's own card (🔤 Fill a shape, 🔁 Seamless pattern, 🎭 a look's boxes), for the
    picture info: a few short label -> value pairs."""
    ro = args.get("recipe_opts")
    if not isinstance(ro, dict):
        return None
    out = {str(k)[:30]: str(v)[:120] for k, v in list(ro.items())[:12] if v not in (None, "", False)}
    return out or None


# ✨ FreeU's settings (Si et al. 2023; the values its authors give for each model)
FREEU = {"sd15": {"s1": 0.9, "s2": 0.2, "b1": 1.5, "b2": 1.6}, "sdxl": {"s1": 0.6, "s2": 0.4, "b1": 1.1, "b2": 1.2}}


def fast_ip_checked():
    """🖼 The image prompt runs on the fast engine once Check fast image prompt.command has matched it on this Mac."""
    if os.environ.get("PROTOART_FAST_IP") == "1":
        return True
    try:
        return bool(json.loads((paths.HOME / "fast_ip_ok.json").read_text()).get("ok"))
    except (OSError, ValueError, AttributeError):
        return False


def ip_scale(family, scale, take=None):
    """🖼 Image prompt strength, for all of the picture or (SDXL, as InstantStyle does) only its style (the up block that
    carries style) or only its layout (the down block that carries composition)."""
    if family == "sdxl" and take == "style":
        return {"up": {"block_0": [0.0, scale, 0.0]}}
    if family == "sdxl" and take == "layout":
        return {"down": {"block_2": [0.0, scale]}}
    return scale


HAND_STEPS_KLEIN = 6  # 🖐 Fix hands on FLUX.2 Klein: steps for each hand's crop (its default is 4)
# 🖐 🦶 🦵 the parts Fix hands / Fix feet / Fix limbs redraw: target -> (the word for one, the job's name)
BODY_PARTS = {"hands": ("hand", "🖐 Fix hands"), "feet": ("foot", "🦶 Fix feet"), "limbs": ("limbs", "🦵 Fix limbs")}
HAND_WORK_SMALL = 576  # 🖐 the square each hand is redrawn in on 8-12 GB Macs (Klein / FLUX 3; was 768)

# 🧑 the recipes that change one person: a painted or boxed person is cropped to closely (see edit_words)
PERSON_RECIPES = ("head_swap", "character_swap", "replace_subject", "swap_anything", "into_pose", "smart_swap", "replace_character", "body_swap")
# 🕶 added to the person swaps' words (glasses, a birthmark, a beard came from the wrong person or got lost)
SWAP_FACE_ITEMS = ("Everything on the face and skin comes only from the new person in the second picture, in the same "
                   "place, size and pattern: patches of lighter or darker skin, birthmarks, moles, freckles, scars, "
                   "tattoos, makeup, piercings, facial hair, and the area around the eyes exactly as it is there. "
                   "Don't even out or smooth the skin. Remove anything the original person has that the new person "
                   "doesn't.")  # (no word "glasses" here: alone it made models add glasses; see person_swap.marks_words)


def change_matte(before, after, area):
    """🧑 The part of `area` (the soft painted or boxed area, L) that the model really changed, as a new soft mask
    (L), or None when too little changed to tell. The changed pixels (colour difference, smoothed) make the big
    connected shape of the new person; its holes are filled (a shirt the same colour as the wall behind), and its
    edge is soft only where the difference fades (hair over the background), not a wide blur all round."""
    import cv2
    from PIL import Image
    import numpy as np
    a = np.asarray(before.convert("RGB"), dtype=np.float32)
    b = np.asarray(after.convert("RGB").resize(before.size), dtype=np.float32)
    zone = np.asarray(area.convert("L").resize(before.size), dtype=np.float32) / 255.0
    inside = zone > 0.02
    if inside.sum() < 256:
        return None
    d = np.abs(a - b).max(axis=2)
    side = min(before.size)
    d = cv2.GaussianBlur(d, (0, 0), max(1.0, side / 700))
    soft = np.clip((d - 10.0) / 22.0, 0, 1) * inside  # 10 → 32 of 255: from “the same” to “changed”
    core = (soft > 0.5).astype(np.uint8)
    k = max(3, int(side / 150)) | 1
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core, 8)
    if n <= 1:
        return None
    big = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.nonzero(big >= max(64, big.max() * 0.08))[0]  # the new person (and big pieces of them), not specks
    core = np.isin(labels, keep).astype(np.uint8)
    if core.sum() < inside.sum() * 0.04:  # (hardly anything changed: the old way)
        return None
    filled = core.copy()  # holes filled: everything the outline of the new person encloses
    cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
    edge = max(1.2, side / 600)  # (about a photo's own edge softness)
    body = cv2.GaussianBlur(cv2.erode(filled, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), edge)
    near = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 2 + 1, k * 2 + 1))).astype(np.float32)
    alpha = np.maximum(body, soft * near)  # solid inside, the difference's own fade at the edge (hair strands)
    alpha = np.minimum(alpha, zone)  # never outside what you painted or boxed
    return Image.fromarray((alpha * 255).astype(np.uint8))


def painted_unchanged(before, after, mask, tol=4.0):
    """⚠ True when the painted area of `after` is all but the same as `before` (mean change under `tol` of 255)."""
    import numpy as np
    try:
        m = np.asarray(mask.convert("L").resize(before.size)) > 127
        if m.sum() < 64:
            return False
        a = np.asarray(before.convert("RGB"), dtype=np.int16)
        b = np.asarray(after.convert("RGB").resize(before.size), dtype=np.int16)
        return float(np.abs(a - b)[m].mean()) < tol
    except Exception:  # noqa: BLE001 (only a warning)
        return False


def painted_side(mask):
    """👉 "on the left" / "on the right" / "in the middle": where the painted part is, when much of the picture around
    it isn't painted (someone else may be there); "" when the paint covers most of it."""
    import numpy as np
    a = np.asarray(mask.convert("L")) > 127
    if not a.any():
        return ""
    bare = a.mean(axis=0) < 0.3  # the strips (columns) hardly painted: where someone else can stand
    if bare.mean() < 0.15:
        return ""
    xs = np.nonzero(a)[1]
    cx = float(xs.mean()) / a.shape[1]
    return "on the left" if cx < 0.45 else "on the right" if cx > 0.55 else "in the middle"


def crop_around(bbox, size, context=0.6, min_side=384, most=0.45):
    """✂ Crop and stitch: the part of the picture to edit around a painted area (bbox), with `context` of its size
    added on each side (so the model sees what's around it), at least `min_side` px, kept inside the picture.
    None when the area is big (the crop would cover over `most` of the picture): then the whole picture is edited."""
    if not bbox:
        return None
    W, H = size
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    w = min(W, max(min_side, int(bw * (1 + 2 * context))))
    h = min(H, max(min_side, int(bh * (1 + 2 * context))))
    if w * h > most * W * H:
        return None
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left = max(0, min(W - w, cx - w // 2))
    top = max(0, min(H - h, cy - h // 2))
    return (left, top, left + w, top + h)


class _SameSize(Exception):
    """(🔍 Add detail at the same size: no enlarging step)"""


def _is_box(mask):
    """A painted area that's a filled rectangle (the ▭ Box tool), not a brushed shape."""
    bb = mask.getbbox()
    if not bb:
        return False
    import numpy as np
    a = np.asarray(mask.convert("L").crop(bb)) > 127
    return a.size > 0 and float(a.mean()) > 0.97


def _looks_grey(image, tol=6):
    """A picture with no colour in it (a depth map, an edge map, a black-and-white photo)."""
    import numpy as np
    a = np.asarray(image.convert("RGB").resize((64, 64)), np.int16)
    return int(np.abs(a[..., 0] - a[..., 1]).max()) <= tol and int(np.abs(a[..., 1] - a[..., 2]).max()) <= tol


class UserError(Exception):
    """An error with a message meant for the person using the app."""


STEP_REUSE = 0.25  # ♻️ the fast engine's step reuse (mlx_worker.reuse_steps): on unless you switch Fast mode off


def step_reuse(args, steps=None):
    """How much of a fast-engine (FLUX-type) run reuses the model's last answer: 0 when you switched ⚡ Fast mode off
    (step_reuse: false) or the run is too short for it (under 10 steps)."""
    if (args or {}).get("step_reuse", True) is False or (steps is not None and int(steps) < 10):
        return 0.0
    return STEP_REUSE


def total_ram_gb():
    import platform_info  # (Windows has no sysconf: asked there through the system's own call)
    return platform_info.ram_gb()


_FLAKY = ("consistency check failed", "incompleteread", "connection broken", "connection reset", "read timed out",
          "remote end closed", "chunkedencodingerror", "connectionerror", "temporarily unavailable")


def _retry_download(job, repos, status=lambda m: None, tries=3):
    """Run one download, trying again after a network hiccup. A file that arrived cut short ("Consistency check
    failed: file should be of size …") leaves a partial copy that would be resumed wrongly, so this model's partial
    files (*.incomplete, only in its own folder of the download cache) are removed before the next try."""
    for attempt in range(1, tries + 1):
        try:
            return job()
        except Exception as e:
            msg = str(e).lower()
            if attempt == tries or not any(k in msg for k in _FLAKY):
                raise
            for repo in repos:
                folder = _hub_dir() / ("models--" + repo.replace("/", "--")) / "blobs"
                for part in folder.glob("*.incomplete") if folder.is_dir() else []:
                    try:
                        part.unlink()
                    except OSError:
                        pass
            status(f"The download was interrupted; trying again ({attempt + 1} of {tries})…")
            time.sleep(3)


def _moss_small(ram):
    """True when this Mac runs MOSS-Image's 8 GB version (its own smaller copy; see moss_small.py)."""
    import moss_engine
    return bool(ram) and ram < moss_engine.SMALL_RAM_GB


def _h3_sizes():
    import h3_engine
    return h3_engine.SIZES


def _h3_accepted():
    import h3_engine
    return h3_engine.licence_accepted()


def moss_turbo_name(spec):
    """🧩 your own MOSS-Image file already a few-step (turbo) model, by its name ("…moss_turbo_v1…")."""
    import moss_ckpt
    return bool(moss_ckpt.turbo_name(str(spec.get("moss_file") or "")))


def _moss_sizes():
    import moss_engine
    return moss_engine.SIZES


def _readable(name):
    """A file name as people write it: DiffusionBee keeps web-style escapes from downloads ("Kim%20Jung" -> "Kim Jung")."""
    from urllib.parse import unquote
    try:
        return re.sub(r"\s+", " ", unquote(str(name))).strip() or str(name)
    except Exception:
        return str(name)


def free_disk_gb(path):
    p = Path(path)
    while not p.exists():
        p = p.parent
    return round(shutil.disk_usage(p).free / 2**30, 1)



def enhance_tiled(size, factor=2, tile_tokens=None):
    """Will ✨ Enhance redraw this picture in more than one tile? (finegrain.choose_tile's budget: the picture after the
    ×factor pre-upscale, in latent pixels of 8, against the Mac's tokens per tile; 9216 = a 768 px tile on 8 GB.)"""
    w, h = size
    f = float(factor or 2)
    return (w * f / 8) * (h * f / 8) > float(tile_tokens or 9216)


def is_black_and_white(image, share=0.85):
    """Already a black-and-white shape (a stencil, a logo, a QR code, a drawn word)? Most pixels near black or white."""
    import numpy as np
    small = image.convert("L").resize((128, 128))
    a = np.asarray(small, np.float32)
    return float(((a < 50) | (a > 205)).mean()) >= share


def illusion_stencil(image, detail=0.5):
    """🌀 A picture as a bold black-and-white stencil for Hidden picture, at its own size and composition: grey,
    softened (detail 0 = big simple blobs, 1 = finer), split in two by Otsu (global: bold masses, not local texture),
    specks cleaned up.
    Dark parts stay black; if almost everything came out black, it's flipped so the shape is black on white."""
    import cv2
    import numpy as np
    from PIL import Image
    g = np.asarray(image.convert("L"))
    h, w = g.shape
    detail = max(0.0, min(1.0, float(detail)))
    sigma = max(1.0, max(w, h) / (120 + 280 * detail))
    g = cv2.GaussianBlur(g, (0, 0), sigma)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(3, int(round(max(w, h) / 220)) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kern)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kern)
    if (bw < 128).mean() > 0.7:  # (nearly all black: the light parts are the shape)
        bw = 255 - bw
    return Image.fromarray(bw).convert("RGB")


def _gguf_unpack_others(model, dtype):
    """diffusers' GGUF loader only unpacks quantized weights inside Linear layers (GGUFLinear); a quantized weight
    anywhere else (ERNIE's x_embedder patch Conv2d in the Q6_K file) stayed packed bytes and the first step failed
    with "Input type (MPSBFloat16Type) and weight type (MPSByteType) should be the same". Those are unpacked to
    `dtype` once, at load (they're small). Returns how many were unpacked."""
    import torch
    try:
        from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor
    except Exception:
        return 0
    done = 0
    for mod in model.modules():
        if type(mod).__name__ == "GGUFLinear":
            continue
        for name, prm in list(mod.named_parameters(recurse=False)):
            if type(prm).__name__ != "GGUFParameter" and prm.dtype != torch.uint8:
                continue
            if not hasattr(prm, "quant_type"):
                continue
            try:
                w = dequantize_gguf_tensor(prm).to(dtype)
            except Exception as e:  # (a type it can't unpack: left as it was)
                print(f"[engine] GGUF: couldn't unpack {type(mod).__name__}.{name}: {e}", flush=True)
                continue
            setattr(mod, name, torch.nn.Parameter(w, requires_grad=False))
            done += 1
    if done:
        print(f"[engine] GGUF: unpacked {done} quantized weight(s) outside Linear layers", flush=True)
    return done


def _slug(text, n=40):
    s = re.sub(r"[^A-Za-z0-9]+", "_", text or "").strip("_")
    return (s[:n] or "image")


def _adapter_id(name):
    return "l_" + re.sub(r"\W", "_", name)


def _use_v_prediction(pipe, file, emit=lambda m: None):
    """A v-prediction checkpoint (NoobAI-XL V-Pred and others mark it with a "v_pred" key, often with "ztsnr"): its
    scheduler predicts v, with zero terminal SNR and trailing timesteps. The offline recipe says epsilon, which made
    these models come out grey and washed out. Every sampler is built from this config, so they all follow it."""
    try:
        import loras as lora_scan
        header = lora_scan.read_safetensors_header(file)
    except Exception:  # noqa: BLE001
        return False
    if "v_pred" not in header:
        return False
    # (v-pred SDXL models are trained with zero terminal SNR, which needs the trailing timesteps)
    extra = {"prediction_type": "v_prediction", "rescale_betas_zero_snr": True, "timestep_spacing": "trailing"}
    pipe.scheduler = pipe.scheduler.__class__.from_config(pipe.scheduler.config, **extra)
    pipe._protoart_vpred = True
    emit({"type": "status", "msg": "This is a v-prediction model: using its v-prediction scheduler"})
    return True


def _custom_models():
    """User checkpoints dropped into ~/.beestudio/models/<file>.safetensors."""
    out = {}
    for p in sorted(paths.MODELS_DIR.glob("*.safetensors")):
        try:
            header = lora_scan.read_safetensors_header(p)
            keys = "\n".join(k for k in header if k != "__metadata__")
            family = "sdxl" if "conditioner.embedders.1" in keys else "sd15"
            meta = header.get("__metadata__") or {}
            import moss_ckpt
            if moss_ckpt.is_moss_keys(k for k in header if k != "__metadata__"):  # 🧩 a MOSS-Image checkpoint
                out["file:" + p.name] = model_hub.local_to_spec({"family": "moss", "path": str(p), "kind": "file",
                                                                 "label": p.stem.replace("_", " ")})
                continue
        except Exception:
            continue
        base = MODELS["sdxl_int8" if family == "sdxl" else "sd15"]
        inpaint = model_hub.is_inpaint_header(header)
        out["file:" + p.name] = {
            "label": f"{p.stem} ({'SDXL' if family == 'sdxl' else 'SD 1.5'} {'inpainting' if inpaint else 'checkpoint'})",
            **({"inpaint": True} if inpaint else {}),
            "family": family, "file": str(p), "download_gb": 0, "quant": None,
            # full-precision checkpoints: SDXL needs Low-memory mode under 16 GB
            "min_ram_gb": 16 if family == "sdxl" else 8, "low_memory_min_ram_gb": 8 if family == "sdxl" else None,
            "defaults": dict(base["defaults"]),
            **({"flavor": lora_scan.flavor_from_meta(meta, p.stem)} if family == "sdxl" else {}),
        }
    # DiffusionBee models (.tdict), read in place
    try:
        import diffusionbee
        for i in diffusionbee.checkpoints():
            inpaint = "inpaint" in i["name"].lower()
            out["tdict:" + Path(i["file"]).name] = {
                "label": f"{_readable(i['name'])} (DiffusionBee{' inpainting' if inpaint else ''})", "family": "sd15", "tdict": i["file"],
                **({"inpaint": True} if inpaint else {}),
                "download_gb": 0, "quant": None, "min_ram_gb": 8, "source": "diffusionbee",
                "defaults": dict(MODELS["sd15"]["defaults"]),
            }
    except Exception as e:
        print("[engine] DiffusionBee scan failed:", e, flush=True)
    return out


# Names of anime-style SD 1.5 models (most descend from the NovelAI model and were made with CLIP skip 2)
_ANIME_HINTS = ("anime", "anything", "counterfeit", "meina", "meinamix", "abyss", "orangemix", "aom", "waifu",
                "novelai", "nai", "pastel", "cetus", "hassaku", "darksushi", "dark sushi", "ghostmix", "mistoon",
                "toon", "manga", "kawaii", "revanimated", "rev animated", "aniverse", "2.5d", "2d", "hentai",
                "niji", "nijijourney", "kotos", "breakdomain", "grapefruit", "andite", "7th", "bluepencil",
                "cuteyukimix", "yuki", "kenshi")


# Quality tags each SDXL flavour was trained with (the community-standard ones).
QUALITY_TAGS = {
    "pony": {"prompt": "score_9, score_8_up, score_7_up", "negative": "score_6, score_5, score_4"},
    "illustrious": {"prompt": "masterpiece, best quality, amazing quality, very aesthetic, absurdres",
                    "negative": "worst quality, low quality, bad quality, lowres"},
    "noobai": {"prompt": "masterpiece, best quality, newest, absurdres, highres",
               "negative": "worst quality, old, early, low quality, lowres"},
}


def model_flavor(spec, model_id=""):
    """Pony / Illustrious / NoobAI for SDXL models (from the name, or the checkpoint's own metadata)."""
    if spec.get("family") != "sdxl" or spec.get("engine"):
        return None
    if spec.get("flavor"):
        return spec["flavor"]
    return lora_scan.detect_flavor(model_id, spec.get("label"), spec.get("file"), spec.get("local_dir"),
                                   spec.get("repo"))


def add_quality_tags(text, tags):
    """Put the quality tags in front of a prompt, unless it already starts with (some of) them."""
    text = (text or "").strip()
    first = tags.split(",")[0].strip().lower()
    if not tags or first in text.lower():
        return text
    return f"{tags}, {text}" if text else tags


def recommended_clip_skip(spec, model_id=""):
    """CLIP skip this model is meant to be used with, in the numbering other apps use (1 = off).
    SDXL: 2 is the normal way SDXL reads prompts (what diffusers does by default).
    SD 1.5: 2 for anime-style models (NovelAI lineage), 1 for photo/general models."""
    fam = spec.get("family")
    if fam == "sdxl":
        return 2
    if fam != "sd15" or spec.get("engine"):
        return None
    meta_cs = spec.get("meta_clip_skip")
    if meta_cs:
        return meta_cs
    text = " ".join(str(x) for x in (model_id, spec.get("label"), spec.get("file"), spec.get("tdict"),
                                     spec.get("local_dir"), spec.get("repo")) if x).lower()
    text = re.sub(r"[_\-.]+", " ", text)
    words = set(text.split())
    for h in _ANIME_HINTS:
        if (" " in h and h in text) or h in words or (len(h) > 4 and h in text.replace(" ", "")):
            return 2
    return 1


_PATH_KEYS = ("init_image", "control_image", "edited_from", "image", "path", "file")


def _shareable(value, key=""):
    """Copy of image settings without local file paths: absolute paths become file names, and
    model ids such as 'local:/Users/…/x.safetensors' keep only the file name."""
    if isinstance(value, dict):
        return {k: _shareable(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_shareable(v, key) for v in value]
    if isinstance(value, str):
        for prefix in ("local:", "file:", "tdict:", "hf:"):
            if value.startswith(prefix) and ("/" in value[len(prefix):] and value[len(prefix):].startswith(("/", "~"))):
                return prefix + os.path.basename(value[len(prefix):].rstrip("/"))
        if value.startswith(("/", "~/")) or (key in _PATH_KEYS and os.sep in value):
            return os.path.basename(value.rstrip("/"))
    return value


def _hires_plan(width, height, opts, steps, family):
    """Hi-res fix's bigger size, strength and steps: {"size": [w, h], "strength", "steps", "scale"} or {"skipped": why}."""
    scale = max(1.1, min(2.5, float(opts.get("scale", 1.5))))
    cap = _hires_cap(family)
    w, h = width * scale, height * scale
    if max(w, h) > cap:
        f = cap / max(w, h)
        w, h = w * f, h * f
    w, h = int(w) // 8 * 8, int(h) // 8 * 8
    if w <= width:
        return {"skipped": f"already at the largest size for this Mac ({cap}px)"}
    return {"scale": round(scale, 2), "strength": max(0.1, min(0.9, float(opts.get("strength", 0.45)))),
            "steps": max(4, int(opts.get("steps") or max(8, steps // 2))), "size": [w, h]}


def _hires_cap(family):
    """Largest side Hi-res fix goes to on this Mac."""
    ram = total_ram_gb() or 8
    if family == "sd15":
        return 1024 if ram < 24 else 1536
    return 1536 if ram < 24 else 2048


def _hf_file_cached(repo, filename):
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo, filename, local_files_only=True)
        return True
    except Exception:
        return False


def _out_of_memory(e):
    """True for the graphics chip / PyTorch / MLX running out of memory (Metal "Insufficient Memory", MPS OOM)."""
    t = f"{type(e).__name__}: {e}".lower()
    return any(k in t for k in ("insufficient memory", "outofmemory", "out of memory", "mps backend out of memory",
                                "failed to allocate", "kiogpucommandbuffercallbackerroroutofmemory"))


def _max_side(family):
    """Largest side used when an image-to-image result takes the picture's own size. A big photo at full
    size (e.g. 1536 px with SD 1.5) needs far more memory than a small Mac has (one run asked for 20 GB)."""
    ram = total_ram_gb() or 8
    if family == "sd15":
        return 768 if ram < 16 else 1024
    return 1024 if ram < 24 else 1536


def edit_work_side(w, h, ram, detail=None):
    """🔍 The size Edit with words works at (the square root of its pixels; small pictures are worked on up to 2× bigger).
    "standard": 768 on Macs under 12 GB, else 1024 (fastest: a tall 828 × 1792 phone picture is edited at 512 × 1120
    and enlarged, so what the model changes comes out soft). "sharp" (the default): at least 1024, and the picture's own
    size up to 1280 (2048 on Macs with 24 GB or more). "full": the picture's own size, up to 1536 (2048 with 24 GB+).
    Never less than "standard"."""
    small = 0 < ram < 12
    standard = 768 if small else 1024
    own = (max(1, w) * max(1, h)) ** 0.5
    detail = detail if detail in ("standard", "sharp", "full") else "sharp"
    if detail == "standard":
        return standard
    cap = (1280 if small else 2048) if detail == "sharp" else (1536 if 0 < ram < 24 else 2048)
    return int(max(standard, 1024, min(own, cap)))


def init_size(w, h, family, max_side=None, scale=1.0):
    """The picture's own size for image to image: capped for this Mac (and by max_side), then Full · ¾ · ½ (scale)."""
    cap = _max_side(family)
    if max_side:  # a job that asks for a smaller size (👤 Keep the face / InstantStyle on 8 GB Macs)
        cap = min(cap, max(384, int(max_side)))
    k = min(1.0, cap / max(w, h)) * max(0.25, min(1.0, scale))
    return int(w * k), int(h * k)


def _slice_self_attention(unet, slice_size=2):
    """Attention slicing for the self-attention layers only (the image prompt adapter's cross-attention layers stay
    as they are). Same pictures, much less memory for the big attention tables."""
    if unet is None:
        return
    from diffusers.models.attention_processor import SlicedAttnProcessor
    procs = unet.attn_processors
    if not any(".attn1." in k and type(p).__name__ in ("AttnProcessor2_0", "AttnProcessor") for k, p in procs.items()):
        return
    unet.set_attn_processor({k: (SlicedAttnProcessor(slice_size) if ".attn1." in k and
                                 type(p).__name__ in ("AttnProcessor2_0", "AttnProcessor") else p)
                             for k, p in procs.items()})


def _set_seamless(pipe, on):
    """Make every convolution in the UNet and VAE wrap around the edges (A1111's "Tiling"), or back to normal."""
    import torch
    mode = "circular" if on else "zeros"
    for part in (getattr(pipe, "unet", None), getattr(pipe, "vae", None)):
        if part is None:
            continue
        for m in part.modules():
            if isinstance(m, torch.nn.Conv2d) and m.padding_mode != mode:
                m.padding_mode = mode
                m._reversed_padding_repeated_twice = torch.nn.modules.utils._reverse_repeat_tuple(m.padding, 2)


def _slerp(t, a, b):
    """Spherical blend of two noise tensors (keeps the noise's strength, unlike a straight mix)."""
    import torch
    af, bf = a.flatten().double(), b.flatten().double()
    dot = torch.clamp((af / af.norm()) @ (bf / bf.norm()), -1.0, 1.0)
    if abs(float(dot)) > 0.9995:
        return ((1 - t) * a.double() + t * b.double()).to(a.dtype)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    out = (torch.sin((1 - t) * omega) / so) * a.double() + (torch.sin(t * omega) / so) * b.double()
    return out.to(a.dtype)


def variation_noise(seed, var_seed, strength, shape, dtype):
    """Starting noise for "Small change" (a variation seed): the seed's own noise, nudged towards another seed's.
    Strength 0 is exactly the normal picture; 0.05–0.2 changes small details; 1 is the other seed's picture."""
    import torch
    # made exactly the way diffusers makes it (CPU generator, the model's dtype), so strength 0 is the same picture
    base = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(int(seed)), dtype=dtype)
    if strength <= 0:
        return base
    other = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(int(var_seed)), dtype=dtype)
    return _slerp(float(strength), base, other).to(dtype)


def _looks_blank(image):
    """True for a (nearly) single-colour image."""
    try:
        import numpy as np
        a = np.asarray(image.convert("L").resize((64, 64)), dtype=np.float32)
        return float(a.std()) < 1.5
    except Exception:
        return False


class _TextModelAlias:
    """Stands in for `text_encoder.text_model`. Newer transformers (5.x) flattened CLIPTextModel, so the
    final layer norm sits on the model itself, but diffusers' CLIP-skip code still looks for
    `text_encoder.text_model.final_layer_norm`. Not an nn.Module, so it isn't saved or moved twice."""

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)


def _clip_skip_compat(pipe):
    for name in ("text_encoder", "text_encoder_2"):
        te = getattr(pipe, name, None)
        if te is None or "text_model" in te.__dict__ or hasattr(type(te), "text_model"):
            continue
        if "text_model" in getattr(te, "_modules", {}):
            continue  # older transformers: the real submodule is there
        if hasattr(te, "final_layer_norm"):
            object.__setattr__(te, "text_model", _TextModelAlias(te))


def _repair_meta_tensors(pipe):
    """Single-file loading builds layers as empty 'meta' tensors and fills them from the file. Anything the
    file doesn't contain stays empty and makes .to(device) fail with "Cannot copy out of meta tensor".
    Rebuild known computed buffers (e.g. CLIP's position ids); report anything else clearly."""
    import torch
    broken = []
    for cname, comp in getattr(pipe, "components", {}).items():
        if not isinstance(comp, torch.nn.Module):
            continue
        for mname, mod in comp.named_modules():
            for bname, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and buf.is_meta:
                    if bname == "position_ids":
                        n = buf.shape[-1]
                        mod.register_buffer(bname, torch.arange(n).expand(1, -1), persistent=False)
                    else:
                        broken.append(f"{cname}.{mname}.{bname}")
            for pname, par in list(mod.named_parameters(recurse=False)):
                if par.is_meta:
                    broken.append(f"{cname}.{mname}.{pname}")
    if broken:
        print("[engine] weights missing from the model file:", broken[:40], flush=True)
        raise UserError(f"This model file is missing {len(broken)} weight(s) (e.g. {broken[0]}), so it can't be "
                        "loaded. It may be incomplete or a different model type.")


def _hub_dir():
    """The downloaded-models folder (or the nearest folder that exists, for measuring free space)."""
    p = paths.hub_cache()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


class _quantized_unet_ok:
    """While the image prompt adapter is added to an 8-bit (quantized) UNet: diffusers then calls
    unet.to(dtype=..., device=...), which quantized models refuse ("Casting a quantized model to a new dtype
    is unsupported"). Inside this block that call only moves the model to its device, and afterwards the
    adapter's own (unquantized) layers are given the model's working precision."""

    def __init__(self, unet):
        self.unet = unet
        self.quantized = bool(getattr(unet, "is_quantized", False) or getattr(unet, "hf_quantizer", None)
                              or getattr(getattr(unet, "config", None), "quantization_config", None))

    def __enter__(self):
        if self.quantized:
            import torch
            unet = self.unet

            def to(*a, **kw):
                kw.pop("dtype", None)
                a = tuple(x for x in a if not isinstance(x, torch.dtype))
                return torch.nn.Module.to(unet, *a, **kw)
            self.dtype = next((p.dtype for p in unet.parameters() if p.is_floating_point()), torch.float16)
            unet.to = to  # this object only, removed again on exit
        return self

    def __exit__(self, *exc):
        if self.quantized:
            unet = self.unet
            try:
                del unet.to
            except AttributeError:
                pass
            if exc[0] is None:
                dev = next(unet.parameters()).device
                for mod in [getattr(unet, "encoder_hid_proj", None)] + list(unet.attn_processors.values()):
                    if hasattr(mod, "to") and hasattr(mod, "parameters"):
                        mod.to(device=dev, dtype=self.dtype)
        return False


def _free_ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        return -1.0


def _swap_used_gb():
    try:
        import psutil
        return psutil.swap_memory().used / 1e9
    except Exception:
        return -1.0


def _pipe_dtype(pipe):
    for name in ("unet", "transformer"):
        m = getattr(pipe, name, None)
        if m is not None:
            try:
                return next(p.dtype for p in m.parameters() if p.is_floating_point())
            except StopIteration:
                pass
    return None


def _keep_dtype(pipe):
    """from_pipe() in recent diffusers converts the whole pipeline to float32 unless told otherwise, and the parts are
    shared with the loaded model: one ControlNet / inpaint / image-to-image job silently doubled the model's memory
    (fp16 -> fp32), which on 8 GB Macs meant swapping and 20-60 s a step. Keep the precision the model has."""
    dt = _pipe_dtype(pipe)
    # torch_dtype works in older and newer diffusers alike (newer ones also accept dtype)
    return {"torch_dtype": dt} if dt is not None else {}


def _from_pipe(cls, pipe, **kw):
    """cls.from_pipe(pipe) keeping each part's precision. from_pipe always casts the new pipeline to one dtype, and a
    quantized part (the 8-bit SDXL, SDNQ models) refuses any cast ("Casting a quantized model to a new dtype is
    unsupported"): while it runs, those parts only move device, and their precision stays as it was loaded."""
    import torch
    patched = []
    for m in (getattr(pipe, "components", {}) or {}).values():
        if getattr(m, "is_quantized", False) and isinstance(m, torch.nn.Module):
            orig = m.to

            def to(*a, _orig=orig, _m=m, **k):
                a = tuple(x for x in a if x is not None and not isinstance(x, torch.dtype))
                k.pop("dtype", None)
                return _orig(*a, **k) if (a or k) else _m

            m.to = to
            patched.append(m)
    try:
        return cls.from_pipe(pipe, **kw, **_keep_dtype(pipe))
    finally:
        for m in patched:
            try:
                del m.to
            except AttributeError:
                pass


def _from_tdict(cls, path, **kw):
    """Build a pipeline (or model) from a DiffusionBee .tdict via diffusers' single-file loader.
    The loader normally reads .safetensors/.ckpt; we hand it the tdict's weights instead."""
    import tdict_reader
    import diffusers.loaders.single_file as sf
    # Read the weights straight into the pipeline's precision (fp16 on Apple GPUs): a model stored in fp32
    # would otherwise sit in memory twice at full size while loading, which on an 8 GB Mac pushes it into
    # swap and makes every step many times slower.
    dtype = kw.get("torch_dtype")
    td = tdict_reader.TDict(path)
    state = {}
    for k in td.checkpoint_keys():
        t = td.tensor(k)
        state[k] = t.to(dtype) if dtype is not None and t.is_floating_point() else t
    original = sf.load_single_file_checkpoint
    sf.load_single_file_checkpoint = lambda *a, **k: state
    try:
        return cls.from_single_file(path, **kw)
    finally:
        sf.load_single_file_checkpoint = original
        state.clear()  # hand the CPU copy back right away
        del state, td
        gc.collect()


FAMILY_NAMES = {"ernie": "ERNIE", "flux": "FLUX", "flux2": "FLUX.2", "flux3": "FLUX 3", "zimage": "Z-Image", "qwen21": "Qwen-Image 2.1",
                "krea2": "Krea 2", "fibo2": "FIBO 2", "ideogram4": "Ideogram 4", "anima": "Anima", "sd15": "SD 1.5", "sdxl": "SDXL", "moss": "MOSS-Image",
                "dreamlite2": "DreamLite2", "h3": "MiniMax-H3-Image", "fast": "fast-engine model"}


def lora_shape(path):
    """ERNIE / Z-Image as the LoRA file's layer names say (None when they don't say, or it can't be read)."""
    try:
        return lora_scan.structure_family("\n".join(lora_scan.read_safetensors_header(path)))
    except Exception:  # noqa: BLE001
        return None


FAST_I2I_FAMILIES = ("zimage", "ernie", "flux", "qwen21", "krea2")  # fast-engine kinds that start from a picture
# 🗺 regions drawn by parts (regions_by_parts): those, plus FLUX.2 Klein (it edits each area instead). As app.js's list.
REGIONS_BY_PARTS = ("flux", "ernie", "flux2") + tuple(f for f in FAST_I2I_FAMILIES if f not in ("flux", "ernie"))


# 🎛 Edit with words on the fast engine (FLUX.2 Klein, Qwen-Image 2.1 edit…): Draw Things' flow samplers, as in Create
# (mflux_samplers.py; the worker uses them only for the models that can, MFLUX_SAMPLER_FAMILIES)
EDIT_FLOW_SAMPLERS = frozenset(samplers.FLOW_DT)


def klein_lora_size(path):
    """"4b" / "9b": the FLUX.2 Klein size a LoRA was made for (its training notes, or its name), or None."""
    import json as _json
    import struct
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = _json.loads(f.read(n)) if n < 100_000_000 else {}
    except (OSError, ValueError, struct.error):
        head = {}
    meta = head.get("__metadata__") or {}
    text = " ".join(str(meta.get(k) or "") for k in ("ss_base_model_version", "modelspec.architecture")).lower()
    m = re.search(r"klein[^a-z0-9]?(4|9)b", text) or re.search(r"klein[^a-z0-9]?(4|9)b", Path(str(path)).name.lower())
    if m:
        return f"{m.group(1)}b"
    # no notes and nothing in its name: its layers tell. Klein 4B's picture model is 3072 wide, 9B's 4096 (a 4B
    # LoRA on 9B stopped the job with "[matmul] … (1,7614,4096) … (3072,32)")
    dims = set()
    for k, v in head.items():
        if k != "__metadata__" and isinstance(v, dict) and len(v.get("shape") or []) == 2 and \
                re.search(r"(lora_(a|b|down|up)|lokr_w)", k.lower()):
            dims.update(int(d) for d in v["shape"])
    return "9b" if 4096 in dims else "4b" if 3072 in dims else None


def klein_size_fit(loras, base):
    """🎚 FLUX.2 Klein: keep the LoRAs that fit this size (4B / 9B); a 9B one can't load onto 4B (or the other way) and
    used to stop the whole job. Returns (the ones kept, the names of the ones left out)."""
    want = "9b" if "9b" in str(base) else "4b"
    kept, skipped = [], []
    for item in loras or []:
        size = klein_lora_size(item[0])
        if size and size != want:
            skipped.append(Path(str(item[0])).stem)
        else:
            kept.append(item)
    return kept, skipped


def all_models():
    import pc_models
    import platform_info
    m = dict(pc_models.for_edition(MODELS, platform_info.IS_PC))  # 🖥 PC: no Mac-only models, its own NVIDIA ones
    m.update(_custom_models())
    for lm in list(model_hub.LOCAL_MODELS) + model_hub.scan_model_dirs():  # your own files/folders (offline)
        if lm.get("path") and not os.path.exists(lm["path"]):
            continue  # moved to the Trash, renamed or on a drive that isn't plugged in: not listed until it's back
        try:
            m.setdefault(lm["id"], model_hub.local_to_spec(lm))
        except Exception as e:
            print("[engine] bad local model entry:", lm.get("path"), e, flush=True)
    m.update(model_hub.fast_file_models(paths.HOME / "fast_models.json"))  # your own list of fast-engine models
    for um in model_hub.USER_MODELS:  # base models added from Hugging Face (Settings -> Models)
        try:
            m[um["id"]] = model_hub.to_spec(um)
        except Exception as e:
            print("[engine] bad added model entry:", um, e, flush=True)
    # 💾 Keep a copy on this Mac: a drive's file with a copy in Protoart's models folder uses the copy (loads in
    # seconds, not a minute). Its old id still works (settings, queued jobs, saved chains) but isn't listed twice.
    import local_copy
    for lm in list(model_hub.LOCAL_MODELS) + model_hub.scan_model_dirs():
        cid = lm.get("path") and local_copy.copy_id(lm["path"])
        if cid and cid in m and lm["id"] in m:
            m[cid] = dict(m[cid], kept_from=lm["path"])
            m[lm["id"]] = dict(m[cid], kept_as=cid)
    for mid, fam in model_hub.MODEL_FAMILY.items():  # Settings → Fix a type: you picked SD 1.5 / SDXL for a file
        spec = m.get(mid)
        if spec and fam in ("sd15", "sdxl") and spec.get("family") != fam and (spec.get("file") or spec.get("tdict")):
            m[mid] = dict(spec, family=fam, detected_family=spec.get("family"), family_set=True,
                          defaults=dict(model_hub.DEFAULTS[fam]),
                          min_ram_gb=16 if fam == "sdxl" else 8, low_memory_min_ram_gb=8 if fam == "sdxl" else None)
        elif spec and spec.get("family") == fam:
            m[mid] = dict(spec, family_set=True)
    for mid, fl in model_hub.MODEL_FLAVOR.items():  # … and Pony / Illustrious / NoobAI for an SDXL file
        if mid in m and m[mid].get("family") == "sdxl" and fl in lora_scan.FLAVORS:
            m[mid] = dict(m[mid], flavor=fl, flavor_set=True)
    _tell_apart(m)
    return m


def _tell_apart(m):
    """Two of your model files with the same name (e.g. photon_v1 in two folders) would look identical in the
    lists: add the folder each is in, and say when they're the same size (most likely the same file twice)."""
    from collections import defaultdict
    by_label = defaultdict(list)
    for k, v in m.items():
        if v.get("file") and ":" in k and not v.get("kept_as"):
            by_label[v["label"]].append(k)
    for label, keys in by_label.items():
        if len(keys) < 2:
            continue
        sizes = {}
        for k in keys:
            try:
                sizes[k] = os.path.getsize(m[k]["file"])
            except OSError:
                sizes[k] = None
        for k in keys:
            folder = os.path.basename(os.path.dirname(m[k]["file"])) or "/"
            same = sum(1 for o in keys if o != k and sizes[o] and sizes[o] == sizes[k]) > 0
            m[k] = dict(m[k], label=f"{label} · in “{folder}”" + (" · a copy" if same else ""),
                        duplicate_of=[o for o in keys if o != k])


class _PoseDone(Exception):
    """Inside the fast engine's loop: this image is already made (by the 🦴 pose pass)."""


class Engine:
    def wait_if_paused(self):
        """Pause: hold here (between steps) until Resume, Stop or Skip. Memory stays as it is, so it carries on
        exactly where it was."""
        if not self.pause_event.is_set():
            return
        print("[engine] paused", flush=True)
        while self.pause_event.is_set() and not self.cancel_event.is_set() and not self.skip_event.is_set():
            time.sleep(0.2)
        print("[engine] resumed", flush=True)

    def __init__(self, library, emit):
        self.library = library
        self._emit = emit  # sends an event to the UI
        self.cancel_event = threading.Event()
        self.skip_event = threading.Event()  # "skip this image": stop the current image, keep the job going
        self.pause_event = threading.Event()  # set = paused: the running image waits at its next step
        self.current_job = None  # id of the queue job being run (tags progress/image events)
        self.pipe = None
        self.loaded_key = None  # (model_id, use_pe)
        self.family = None
        self.base_scheduler_config = None
        self.adapters = {}  # adapter_id -> lora file
        self.fused_key = None    # LoRA mix currently baked into the weights
        self.fuse_ok = False     # plain fp16 SD/SDXL weights can have LoRAs fused
        self.embeddings = set()  # textual-inversion tokens loaded into the current model
        self.face_restorer = None  # RestoreFormer, small: kept loaded once used
        self.colorizer = None  # 🎨 (model key, DDColor's ONNX session), kept once used
        self.enhancer = None       # Finegrain enhancer, large: shares the "big model" slot
        self.interrogator = None   # Florence-2 / WD tagger for image -> prompt
        self.output_format = ("png", 92)  # (format, JPEG quality); set from Settings for each job
        self.prompt_enhancer = None
        self.i2i_pipe = None        # image-to-image pipeline sharing the loaded model's weights
        self.embed_cache = {}       # ERNIE lean mode: (repo, text) -> text embedding
        self._torch = None
        self.mlx = None             # fast ERNIE engine (separate process), started on demand
        self.moss = None            # MOSS-Image's engine (its own process), started on demand
        self.sdxl_mlx = None        # SDXL / Pony on the Apple GPU (MLX worker, sdxl_mlx.py), started on demand
        self._sdxl_mlx_failed = set()  # models (with their LoRAs) it failed on this session: PyTorch for those
        self.controlnets = {}       # ControlNet models by type (share the loaded SD 1.5 model)
        self.cn_pipes = {}          # (type, img2img) -> pipeline sharing the loaded model's weights
        self.depth_estimator = None
        self.inp_pipe = None        # inpainting pipeline sharing the loaded model's weights
        self.ip_key = None          # (model, kind) of the loaded image prompt adapter, or None
        self.face_finder = None     # RetinaFace for the face detailer
        self.face_swapper = None    # 🔁 Face swap (inswapper_128 + ArcFace, ONNX Runtime on the CPU)
        self.pose_detector = None   # person + body keypoints for the OpenPose ControlNet
        self.previews = True        # live previews while generating (Settings)
        self.nsfw_checker = None    # content filter's picture checker (small, CPU), loaded on demand
        self.check_pictures = False  # Settings → Content filter: check each new picture (set per job)

    def emit(self, msg):
        if self.current_job is not None:
            msg = dict(msg, job=self.current_job)
            jobclock.note(msg)  # ⏱ where this job's time goes
        self._emit(msg)

    # ------------------------------------------------------------ info
    def torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
        return self._torch

    def device(self):
        t = self.torch()
        import platform_info  # PC: the NVIDIA card (CUDA); Mac: the Apple GPU (MPS)
        return platform_info.torch_device(t)

    _torch_warm = None  # 🔥 the background import of PyTorch: None (not started), "busy", "ok" or an error message

    def _warm_torch(self):
        try:
            t = self.torch()
            import diffusers
            info = {"device": self.device(), "torch": t.__version__, "diffusers": diffusers.__version__,
                    "ernie_supported": hasattr(diffusers, "ErnieImagePipeline")}
            try:  # (remembered: the next start shows the versions at once)
                (paths.HOME / "torch_info.json").write_text(json.dumps(info))
            except OSError:
                pass
            Engine._torch_warm = "ok"
        except Exception as e:  # torch missing or broken install
            Engine._torch_warm = str(e) or e.__class__.__name__

    def system_info(self):
        """The Mac's facts for the window. ⚡ Answers at once: importing PyTorch from cold took 15–46 s on an 8 GB Mac
        and the first screen waited for it just to show version numbers. Now that import starts in the background
        (the first picture is quicker for it too) and the versions come from last time until it's done."""
        import platform_info
        info = {"ram_gb": total_ram_gb(), "free_disk_gb": free_disk_gb(paths.HOME),
                "edition": platform_info.EDITION, "app_name": platform_info.NAME, "gpu": platform_info.gpu_info(),
                "data_dir": str(paths.HOME), "loras_dir": str(paths.LORAS_DIR),
                "models_dir": str(paths.MODELS_DIR), "fast_ip": fast_ip_checked()}  # (🖼 on the fast engine)
        if Engine._torch_warm == "ok" or "diffusers" in sys.modules and "torch" in sys.modules:
            try:
                t = self.torch()
                import diffusers
                info.update(device=self.device(), torch=t.__version__, diffusers=diffusers.__version__,
                            ernie_supported=hasattr(diffusers, "ErnieImagePipeline"))
            except Exception as e:  # torch missing or broken install
                info.update(device="unavailable", error=str(e))
            return info
        if Engine._torch_warm not in (None, "busy"):  # (the background import failed: say so, as before)
            info.update(device="unavailable", error=Engine._torch_warm)
            return info
        if Engine._torch_warm is None:
            Engine._torch_warm = "busy"
            threading.Thread(target=self._warm_torch, daemon=True, name="torch-warm").start()
        try:
            info.update(json.loads((paths.HOME / "torch_info.json").read_text()))
        except (OSError, ValueError):
            info.update(device="mps" if platform.machine() == "arm64" and sys.platform == "darwin" else "cpu",
                        torch="…", diffusers="…", ernie_supported=True)
        info["warming"] = True
        return info

    def list_models(self):
        ram = total_ram_gb()
        fixes = {f: self.vae_fix_info(f) for f in ("qwen21", "krea2", "zimage", "flux")}  # 🧽 / 🔬 decoders
        try:  # 🧬 MOSS-Image Base: only its own ~10 GB when MOSS-Image's reader and decoder are here already
            import moss_engine
            moss_here = bool(moss_engine.weights_dir() or moss_engine.small_ready() or moss_engine.small_ready_made())
        except Exception:  # noqa: BLE001
            moss_here = False
        return [
            {"id": k, "label": v["label"], "family": v["family"], "defaults": v["defaults"],
             "quant": "8 GB version (4/8-bit)" if v.get("moss") and _moss_small(ram) else v.get("quant"),
             "download_gb": 10.4 if v.get("moss_base") and moss_here else v["download_gb"], "pe_gb": v.get("pe_gb"),
             "min_ram_gb": v["min_ram_gb"], "low_memory_min_ram_gb": v.get("low_memory_min_ram_gb"),
             "edit_min_ram_gb": v.get("edit_min_ram_gb"), "krea2_mixed": bool(v.get("krea2_mixed")),
             "krea2_detail_fix": bool(v.get("krea2_mixed")) and self._krea2_has_fix(),
             "vae_fix": fixes.get(v["family"]) if v.get("engine") == "mlx" and not v.get("flux_fill") else None,
             "cached": self.spec_cached(v), "disk_gb": v.get("disk_gb"),
             "has_original": bool(v.get("local_name") and self.local_copy(v) and v.get("repo")
                                  and self._is_cached(v["repo"])),
             "enough_ram": ram == 0 or ram >= min(v["min_ram_gb"], v.get("low_memory_min_ram_gb") or 999),
             "auto_low_memory": bool(ram and v.get("low_memory_min_ram_gb") and ram < v["min_ram_gb"]),
             "sizes": ERNIE_SIZES if v["family"] == "ernie" else _moss_sizes() if v["family"] == "moss"
             else _h3_sizes() if v["family"] == "h3" else None,
             "licence_needed": bool(v.get("h3")) and not _h3_accepted(),
             "use": licences.for_spec(v, k),  # 📜 ✅ OK to sell / 📜 conditions / 🚫 personal only / ❔ unknown
             "source": v.get("source"),
             "engine": v.get("engine", "torch"), "fast_mode": v["family"] in FAST_LORAS and not v.get("engine"),
             "clip_skip": recommended_clip_skip(v, k), "flavor": model_flavor(v, k),
             "path": (str(v.get("file") or v.get("tdict") or v.get("local_dir") or "") or None) if ":" in k else None,
             # your own file that isn't where it was (moved, renamed, or its drive isn't connected): right-click → Reconnect
             "missing": bool(":" in k and (v.get("file") or v.get("tdict") or v.get("local_dir"))
                             and not os.path.exists(str(v.get("file") or v.get("tdict") or v.get("local_dir")))),
             "family_set": bool(v.get("family_set")), "detected_family": v.get("detected_family"),
             "single_file": bool(v.get("file") or v.get("tdict")) and ":" in k, "inpaint": bool(v.get("inpaint") or v.get("flux_fill")), "flux_fill": bool(v.get("flux_fill")),
             "nsfw_auto": nsfw_words.name_flag(v["label"], k, os.path.basename(
                 str(v.get("file") or v.get("tdict") or v.get("local_dir") or ""))),
             "kept_from": v.get("kept_from"),
             # 🧩 🔤 your own Klein file or text reader: it edits pictures like the ready-made Klein (Chain's ✏️ step too)
             "klein": v.get("klein_size") or ({"flux2-klein-4b": "4b", "flux2-klein-9b": "9b"}.get(v.get("mlx_base") or "")),
             "own_file": str(v.get("klein_file") or v.get("qwen21_file") or v.get("klein_te") or "") or None,
             # 🧩 your own MOSS-Image file: "base" (no turbo of its own: MOSS-Image Base's 8-step turbo LoRA fits it) or "turbo"
             "own_moss": ("turbo" if moss_turbo_name(v) else "base") if v.get("moss_file") else None,
             "full_of": v.get("full_of"),  # 🧱 a full (Base) model: the Turbo / 4-step model it is the full version of
             "can_keep": bool(":" in k and k.startswith("local:") and str(v.get("file") or "").lower().endswith(".safetensors")
                              and str(os.path.realpath(str(v.get("file")))).startswith("/Volumes/"))}
            for k, v in all_models().items() if not v.get("kept_as")
        ]

    @staticmethod
    def spec_repos(spec):
        """The Hugging Face repos a model's files come from (for ✔ Check files)."""
        repos = [spec.get("mlx_repo"), spec.get("repo"), spec.get("gguf_repo")]
        if spec.get("family") == "anima":
            import anima
            repos += [anima.DIFFUSERS_REPO, anima.WEIGHTS_REPO]
        return [r for r in dict.fromkeys(repos) if r]

    def check_model(self, model_id, force=False, quiet=False):
        """✔ Check files: every downloaded file of the model against the fingerprint Hugging Face published (verify.py).
        Files already checked are skipped unless force. Returns verify.check_repos's answer with the model's label."""
        import verify
        spec = all_models().get(model_id)
        if not spec:
            raise UserError(f"Unknown model: {model_id}")
        repos = self.spec_repos(spec)
        label = spec["label"]

        def prog(done, total):
            if total:
                self.emit({"type": "progress", "image": 1, "images": 1, "step": int(done / 1e6), "steps": max(1, int(total / 1e6))})
                self.emit({"type": "status", "msg": f"Checking {label}'s files: {done / 1e9:.1f} of {total / 1e9:.1f} GB"})

        try:
            res = verify.check_repos(repos, cancelled=self.cancel_event.is_set, on_progress=prog, force=force)
        except InterruptedError:
            raise Cancelled()
        res.update(model=model_id, label=label)
        if not quiet:
            if res["bad"]:
                self.emit({"type": "status", "msg": f"⚠ {label}: {len(res['bad'])} damaged file(s). Press ⟲ Download again in 📦 Models."})
            elif res["none"]:
                self.emit({"type": "status", "msg": f"{label}: no downloaded files that can be checked (your own file, or not downloaded)"})
            else:
                self.emit({"type": "status", "msg": f"✔ {label}: every file matches what was published"})
        return res

    def redownload_model(self, model_id, blobs):
        """⟲ Download again: the damaged files (from ✔ Check files) are put aside and fetched again; once the new ones
        pass the check, the damaged copies are removed."""
        import verify
        spec = all_models().get(model_id)
        if not spec:
            raise UserError(f"Unknown model: {model_id}")
        cache = os.path.realpath(str(paths.hub_cache()))
        dirs = [os.path.realpath(str(verify.repo_dir(r))) for r in self.spec_repos(spec)]
        mine = [b for b in (blobs or []) if any(os.path.realpath(str(b)).startswith(d + os.sep) for d in dirs)
                and os.path.realpath(str(b)).startswith(cache + os.sep)]
        if not mine:
            raise UserError("Nothing to download again: press ✔ Check files first.")
        verify.mark_damaged(mine)
        return self.download_model(model_id, again=True)

    def download_model(self, model_id, again=False, remake=False):
        """Fetch a model's files so it's ready offline later, without loading it (Models tab -> Download).
        Works for any catalogue model, even ones too big for this Mac to run. Afterwards each file is checked against
        the fingerprint Hugging Face published (✔ verify.py); again=True: fetch what's missing even if the model looks
        downloaded (⟲ Download again, after damaged files were put aside)."""
        import threading as _th
        import net
        models = all_models()
        if model_id not in models:
            raise UserError(f"Unknown model: {model_id}")
        spec = models[model_id]
        if spec.get("flux_fill") and not spec.get("pc"):  # 🖌 FLUX.1 Fill: BFL's originals, then the shrunk copy made on this Mac
            if self.spec_cached(spec):
                return {"model": model_id, "already": True}
            self._flux_fill_prepare(spec)
            self.emit({"type": "status", "msg": f"{spec['label']} is ready: pick it as the Edit model in Image to "
                                                "image (paint an area), or for ↔ Expand"})
            return {"model": model_id, "downloaded": True}
        if spec.get("krea2_mixed"):  # 🪶 Krea 2's small copy: Krea's originals, then the copy made on this Mac
            if self.spec_cached(spec) and not remake:
                return {"model": model_id, "already": True}
            self._krea2_mixed_prepare(spec, remake=remake)
            self.emit({"type": "status", "msg": f"{spec['label']} is ready: it's in Create's model list"})
            return {"model": model_id, "downloaded": True}
        if not again and self.spec_cached(spec):
            self.emit({"type": "status", "msg": f"{spec['label']} is already on this Mac"})
            return {"model": model_id, "already": True}
        if net.strict:
            raise UserError("Strict offline mode is on (Settings → Privacy): turn it off to download models.")
        if spec.get("h3"):  # MiniMax-H3-Image: its own download (resumable) and the 4-bit copy
            self._h3_prepare(spec)
            self.emit({"type": "status", "msg": f"{spec['label']} is ready: it works offline from now on"})
            return {"model": model_id, "downloaded": True}
        size = float(spec.get("download_gb") or 0)
        free = free_disk_gb(_hub_dir())
        if free < size + 3:
            raise UserError(f"{spec['label']} is a ~{size:.0f} GB download but only {free} GB is free.")
        from huggingface_hub import hf_hub_download, snapshot_download
        jobs = []
        if spec.get("family") == "dreamlite2":
            import dreamlite
            jobs.append(lambda: dreamlite.download(spec["dreamlite2"]))
        elif spec.get("family") == "anima":
            import anima
            turbo = bool(spec.get("anima_turbo"))
            jobs.append(lambda: snapshot_download(anima.DIFFUSERS_REPO, ignore_patterns=["transformer/*"] if turbo else None))
            if turbo:
                jobs.append(lambda: hf_hub_download(anima.WEIGHTS_REPO, anima.TURBO_FILE))
        elif spec.get("engine") == "mlx":
            jobs.append(lambda: snapshot_download(spec["mlx_repo"], revision=spec.get("mlx_revision"),
                                                      allow_patterns=spec.get("mlx_patterns")))
            if spec.get("moss_turbo"):  # MOSS-Image Turbo's two small adapters
                import moss_engine
                jobs.append(lambda: moss_engine.turbo_files(download=True))
            if spec.get("moss_base"):  # 🧬 MOSS-Image Base's own picture model (~10 GB, Apache-2.0)
                jobs.append(lambda: snapshot_download(spec["moss_base_repo"], allow_patterns=["transformer/*", "LICENSE*", "README.md"]))
            if spec.get("moss_file_hf"):  # 🧪 Kromoss's picture model: one file (~10 GB)
                jobs.append(lambda: hf_hub_download(*spec["moss_file_hf"]))
        elif spec.get("gguf_file"):
            jobs.append(lambda: hf_hub_download(spec["gguf_repo"], spec["gguf_file"]))
            jobs.append(lambda: snapshot_download(spec["repo"], ignore_patterns=["transformer/*", "pe/*", "pe_tokenizer/*"]))
        elif spec.get("variant"):
            import diffusers
            skip = {"safety_checker": None, "feature_extractor": None} if spec["family"] == "sd15" else {}
            jobs.append(lambda: diffusers.DiffusionPipeline.download(spec["repo"], variant=spec["variant"],
                                                                     use_safetensors=True, **skip))
        elif spec.get("hub_file"):
            jobs.append(lambda: hf_hub_download(spec["repo"], spec["hub_file"]))
        elif spec.get("repo"):
            jobs.append(lambda: snapshot_download(spec["repo"], ignore_patterns=["pe/*", "pe_tokenizer/*"]))
        else:
            return {"model": model_id, "already": True}
        cache = paths.hub_cache()

        def cache_bytes():
            total = 0
            for root, _dirs, files in os.walk(cache):
                for f in files:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
            return total

        start_bytes = cache_bytes()
        err = []
        done = _th.Event()

        repos = [r for r in (spec.get("mlx_repo"), spec.get("repo"), spec.get("gguf_repo")) if r]

        def run():
            try:
                for j in jobs:
                    _retry_download(j, repos, lambda m: self.emit({"type": "status", "msg": m}))
            except Exception as e:  # reported below
                err.append(e)
            finally:
                done.set()

        net.set_online(True)
        try:
            self.emit({"type": "status", "msg": f"Downloading {spec['label']} (~{size:.1f} GB)…"})
            _th.Thread(target=run, daemon=True).start()
            total_mb = max(1, int(size * 1000))
            last_mb, last_change = -1, time.time()
            while not done.wait(1.5):
                if self.cancel_event.is_set():
                    # the download thread stops when the engine restarts; files already fetched are kept
                    raise Cancelled()
                got_mb = max(0, int((cache_bytes() - start_bytes) / 1e6))
                if got_mb != last_mb:
                    last_mb, last_change = got_mb, time.time()
                elif time.time() - last_change > 300:  # nothing arrived for 5 minutes: don't sit there forever
                    raise UserError(f"The download of {spec['label']} stalled (nothing arrived for 5 minutes). "
                                    "Check the internet connection, then press Download again: it carries on "
                                    "from where it stopped. If it stalls again, use Tools → Force stop & restart first.")
                self.emit({"type": "progress", "image": 1, "images": 1, "step": min(got_mb, total_mb - 1), "steps": total_mb})
                self.emit({"type": "status", "msg": f"Downloading {spec['label']}: {got_mb / 1000:.1f} of ~{size:.1f} GB"})
        finally:
            net.set_online(False)
        if err:
            problem = net.hf_auth_problem(err[0], spec.get("label"))
            raise UserError(problem or f"Couldn't download {spec['label']}: {err[0]}")
        out = {"model": model_id, "downloaded": True}
        try:  # ✔ every file against its published fingerprint (a dropped connection or bad disk shows up here)
            chk = self.check_model(model_id, quiet=True)
            out["check"] = {"checked": chk["checked"] + chk["skipped"], "bad": chk["bad"]}
            if chk["bad"]:
                self.emit({"type": "status", "msg": f"⚠ {spec['label']} downloaded, but {len(chk['bad'])} file(s) came out "
                                                    "damaged: press ⟲ Download again in 📦 Models"})
                return out
            if again:
                import verify
                verify.drop_damaged(self.spec_repos(spec))
        except Cancelled:
            raise
        except Exception as e:  # the check itself failing never stops a finished download
            print("[engine] download check skipped:", e, flush=True)
        self.emit({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": 1})
        self.emit({"type": "status", "msg": f"{spec['label']} downloaded and checked: ready to use offline"})
        return out

    def unload(self, keep_mlx=False, keep_sdxl=False):
        if not keep_mlx and self.mlx is not None:
            self.mlx.stop()  # the fast engine holds its own copy of a model in memory
        if not keep_sdxl and self.sdxl_mlx is not None:
            self.sdxl_mlx.stop()
        if self.moss is not None:
            self.moss.stop()
        self.pipe = None
        self.i2i_pipe = None
        self.inp_pipe = None
        self.ip_key = None
        self.loaded_key = None
        self.adapters = {}
        self.fused_key = None
        self.embeddings = set()
        self.controlnets = {}
        self.cn_pipes = {}
        gc.collect()
        try:
            t = self.torch()
            if hasattr(t, "mps") and t.backends.mps.is_available():
                t.mps.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _is_cached(repo, with_pe=False, ignore_extra=(), revision=None):
        """True if the model files are already downloaded (no network access)."""
        try:
            from huggingface_hub import snapshot_download
            ignore = list(ignore_extra) + ([] if with_pe else ["pe/*", "pe_tokenizer/*"])
            snapshot_download(repo, local_files_only=True, ignore_patterns=ignore or None, revision=revision)
            return True
        except Exception:
            return False

    @staticmethod
    def local_copy(spec):
        name = spec.get("local_name")
        if not name:
            return None
        d = paths.QUANT_DIR / name
        return d if (d / "model_index.json").exists() else None

    def spec_cached(self, spec, with_pe=False):
        if spec.get("family") == "dreamlite2":
            import dreamlite
            return dreamlite.is_cached(spec["dreamlite2"])
        if spec.get("family") == "anima":
            import anima
            return anima.is_cached(bool(spec.get("anima_turbo")))
        if spec.get("klein_file"):  # 🧩 your Klein checkpoint: its 4-bit copy is made on first use
            return os.path.exists(spec["klein_file"])
        if spec.get("qwen21_file"):  # 🧩 your Qwen-Image 2.1 model: the same
            return os.path.exists(spec["qwen21_file"])
        if spec.get("klein_te"):  # 🔤 your Klein text reader: its copy is made on first use
            return os.path.exists(spec["klein_te"])
        if spec.get("krea2_mixed"):  # 🪶 Krea 2's small copy, made by Download (in the folder chosen for it)
            import krea2_mixed
            return krea2_mixed.is_copy(self.krea2_mixed_dirs()[1])
        if spec.get("flux_fill") and not spec.get("pc"):  # 🖌 FLUX.1 Fill's shrunk copy, made by Download
            import flux_fill_copy
            return flux_fill_copy.is_copy(self.flux_fill_dir())
        if self.local_copy(spec):
            return True
        if spec.get("file") or spec.get("tdict") or spec.get("local_dir"):
            return True
        if spec.get("h3"):
            import h3_engine
            return h3_engine.ready()
        if spec.get("moss"):
            import moss_engine
            here = bool(moss_engine.weights_dir() or moss_engine.small_ready() or moss_engine.small_ready_made())
            if here and spec.get("moss_base"):
                return self._moss_base_dir() is not None
            if here and spec.get("moss_file_hf"):
                return self._moss_hf_file(spec, download=False) is not None
            return here and (not spec.get("moss_turbo") or bool(moss_engine.turbo_files()))
        if spec.get("engine") == "mlx":
            if spec.get("mlx_patterns"):
                try:
                    from huggingface_hub import snapshot_download
                    snapshot_download(spec["mlx_repo"], local_files_only=True, allow_patterns=spec["mlx_patterns"])
                    return True
                except Exception:
                    return False
            return self._is_cached(spec["mlx_repo"], revision=spec.get("mlx_revision"))
        if spec.get("hub_file"):
            from huggingface_hub import try_to_load_from_cache
            return isinstance(try_to_load_from_cache(spec["repo"], spec["hub_file"]), str)
        if spec.get("variant"):
            # SD/SDXL repos contain many alternative files; only the chosen variant needs to be present.
            try:
                import diffusers
                skip = {"safety_checker": None, "feature_extractor": None} if spec["family"] == "sd15" else {}
                diffusers.DiffusionPipeline.download(spec["repo"], variant=spec["variant"], use_safetensors=True,
                                                     local_files_only=True, **skip)
                return True
            except Exception:
                return False
        if spec.get("gguf_file"):
            from huggingface_hub import try_to_load_from_cache
            if not isinstance(try_to_load_from_cache(spec["gguf_repo"], spec["gguf_file"]), str):
                return False
            return self._is_cached(spec["repo"], with_pe, ignore_extra=["transformer/*"])
        return self._is_cached(spec["repo"], with_pe) if spec.get("repo") else True

    @staticmethod
    def is_lean(spec):
        """Lean mode (Macs under 20 GB): ERNIE's text encoder is loaded only while encoding the prompt,
        then freed before the image model runs, similar to how Draw Things keeps memory low."""
        ram = total_ram_gb()
        return spec["family"] == "ernie" and 0 < ram < 20

    def _file_unet_8bit(self, spec, dtype, rcp):
        """The 8-bit UNet of a checkpoint file (Pony, Illustrious, your own SDXL files) for Low-memory mode.
        Loading a file straight into 8-bit leaves some weights empty (the "meta tensor" error), so the UNet is
        loaded normally, converted, and the 8-bit copy is saved: the next loads are quick and light."""
        import diffusers
        import sdnq
        src = Path(spec["file"])
        st = src.stat()
        dest = paths.QUANT_DIR / f"unet8_{_slug(src.stem)}_{st.st_size}_{int(st.st_mtime)}"
        if (dest / "quantization_config.json").exists():
            try:
                return sdnq.load_sdnq_model(str(dest), model_cls=diffusers.UNet2DConditionModel, dtype=dtype)
            except Exception as e:  # damaged copy: make it again
                print("[engine] saved 8-bit copy unreadable, converting again:", e, flush=True)
                shutil.rmtree(dest, ignore_errors=True)
        self.emit({"type": "status", "msg": f"Converting {spec['label']} to 8-bit (first time only, a few minutes)…"})
        unet = diffusers.UNet2DConditionModel.from_single_file(
            str(src), torch_dtype=dtype, config=rcp, subfolder="unet", local_files_only=True)
        unet = sdnq.sdnq_post_load_quant(unet, weights_dtype="int8", torch_dtype=dtype)
        gc.collect()
        if free_disk_gb(paths.QUANT_DIR.parent) > 6:
            try:
                self.emit({"type": "status", "msg": "Saving the 8-bit copy (~2.6 GB) so it loads quickly next time…"})
                dest.parent.mkdir(parents=True, exist_ok=True)
                sdnq.save_sdnq_model(unet, str(dest))
            except Exception as e:  # still usable now; converted again next time
                shutil.rmtree(dest, ignore_errors=True)
                print("[engine] couldn't save the 8-bit copy:", e, flush=True)
        return unet

    def load(self, model_id, use_pe=False, force=False, low_memory=False):
        models = all_models()
        if model_id not in models:
            raise UserError(f"Unknown model: {model_id}")
        spec = models[model_id]
        if spec.get("engine", "torch") == "torch":  # 🐌 this job's picture is made on the standard engine (PyTorch)
            self.emit({"type": "job_engine", "engine": "torch"})
        own = spec.get("file") or spec.get("tdict") or spec.get("local_dir")
        if own and not os.path.exists(str(own)):
            raise UserError(f"“{spec['label']}” isn't where it was ({own}): it was moved or renamed, or its drive isn't "
                            "connected. Right-click it in the model list → Reconnect… to point the app at the file.")
        if spec.get("local_dir"):  # a diffusers folder on this Mac: load it like a repo, never online
            spec = dict(spec, repo=spec["local_dir"])
        family = spec["family"]
        use_pe = bool(use_pe) and family == "ernie"
        # Low-memory (8-bit) only for SDXL: SD 1.5 already fits in 8 GB, and 8-bit loading of single-file
        # SD 1.5 models was a source of loading errors. ERNIE builds are already quantized.
        low_memory = bool(low_memory) and family == "sdxl"
        ram0 = total_ram_gb()
        if family == "sdxl" and spec.get("low_memory_min_ram_gb") and 0 < ram0 < spec["min_ram_gb"]:
            # SDXL on a Mac with less memory than it needs (8 GB): always the 8-bit UNet. Half the memory, practically
            # the same pictures, and no swapping to disk (full precision took minutes per step there)
            low_memory = True
        if spec.get("quantize_unet"):
            low_memory = False  # already 8-bit
        lean = self.is_lean(spec)
        use_pe = False  # the prompt enhancer now runs as its own step (see enhance_prompt)
        key = (model_id, use_pe, low_memory, lean)
        if self.loaded_key == key and self.pipe is not None:
            return

        need_ram = spec["min_ram_gb"] + (PE_EXTRA_RAM_GB if use_pe else 0)
        if low_memory:
            need_ram = spec.get("low_memory_min_ram_gb") or max(4, need_ram - LOW_MEMORY_SAVES_GB.get(family, 0))
        ram = total_ram_gb()
        if lean:
            need_ram = max(8, need_ram - 6)  # text encoder isn't resident during generation
        if ram and ram < need_ram * 0.5 and not force:
            raise UserError(f"{spec['label']} needs about {need_ram} GB of memory and this Mac has {ram} GB. "
                            "Turn on 'Load anyway' in Settings to try.")
        if ram and ram < need_ram + 2:
            # Advisory only: macOS can page memory to disk, so it usually still works, just slower.
            self.emit({"type": "status", "msg": f"Heads up: {ram} GB is tight for {spec['label']}; it may be slow."})

        repo = spec.get("repo")
        if repo and not self.spec_cached(spec, with_pe=use_pe):
            size = spec["download_gb"] + ((spec.get("pe_gb") or 0) if use_pe else 0)
            free = free_disk_gb(_hub_dir())
            if free < size + 5:
                raise UserError(
                    f"{spec['label']} needs a ~{size:.0f} GB download but only {free} GB is free. "
                    "Free up disk space first (keep 5 GB spare).")
            self.emit({"type": "status", "msg": f"Downloading {spec['label']} (first time only, ~{size:.0f} GB)…"})
        else:
            self.emit({"type": "status", "msg": f"Loading {spec['label']}…"})

        load_started = time.time()
        self.unload()
        self.enhancer = None  # free the Finegrain enhancer's memory too
        if 0 < ram < 16:
            self.drop_helpers()  # smaller Macs: only the image model stays in memory
        t = self.torch()
        import diffusers
        device = self.device()

        if family == "dreamlite2":
            import dreamlite
            variant = spec["dreamlite2"]
            if not dreamlite.is_cached(variant):
                free = free_disk_gb(_hub_dir())
                if free < spec["download_gb"] + 3:
                    raise UserError(f"{spec['label']} needs a ~{spec['download_gb']:.0f} GB download but only {free} GB is free.")
                self.emit({"type": "status", "msg": f"Downloading {spec['label']} (first time only, ~{spec['download_gb']:.1f} GB)…"})
            dtype = t.bfloat16 if device in ("mps", "cuda") else t.float32
            self.pipe = dreamlite.load_pipeline(variant, dtype, device)
            self.family = "dreamlite2"
            self.loaded_key = key
            print(f"[timing] loaded {model_id} in {time.time() - load_started:.1f}s", flush=True)
            jobclock.loading(time.time() - load_started, model_id)
            self.emit({"type": "status", "msg": f"{spec['label']} loaded"})
            return

        if family == "anima":
            import anima
            turbo = bool(spec.get("anima_turbo"))
            if not anima.is_cached(turbo):
                free = free_disk_gb(_hub_dir())
                if free < spec["download_gb"] + 5:
                    raise UserError(f"{spec['label']} needs a ~{spec['download_gb']:.0f} GB download but only {free} GB is free.")
                self.emit({"type": "status", "msg": f"Downloading {spec['label']} (first time only, ~{spec['download_gb']:.0f} GB)…"})
            dtype = t.bfloat16 if device in ("mps", "cuda") else t.float32
            self.pipe = anima.load_pipeline(turbo, dtype, device, emit=self.emit)
            if 0 < ram < 16:
                anima.lean_memory(self.pipe, device)  # only the working part in GPU memory
            self.family = "anima"
            self.loaded_key = key
            print(f"[timing] loaded {model_id} in {time.time() - load_started:.1f}s", flush=True)
            jobclock.loading(time.time() - load_started, model_id)
            self.emit({"type": "status", "msg": f"{spec['label']} loaded"})
            return
        if spec.get("hub_file"):  # single checkpoint file from Hugging Face: download, then load like a local file
            from huggingface_hub import hf_hub_download
            spec = dict(spec, file=hf_hub_download(spec["repo"], spec["hub_file"]))
        if family == "other":
            # A newer model type added from Hugging Face: let diffusers pick the right pipeline.
            dtype = t.bfloat16 if device in ("mps", "cuda") else t.float32
            kw = {"torch_dtype": dtype}
            if spec.get("variant"):
                kw["variant"] = spec["variant"]
            if spec.get("local_dir"):
                kw["local_files_only"] = True
            try:
                pipe = diffusers.AutoPipelineForText2Image.from_pretrained(repo, **kw)
            except Exception as auto_err:
                try:
                    pipe = diffusers.DiffusionPipeline.from_pretrained(repo, **kw)
                except Exception:
                    raise UserError(f"This diffusers version can't load {spec['label']} ({spec.get('class_name')}): "
                                    f"{auto_err}. Re-running setup.sh updates diffusers; very new models can need a "
                                    "newer version than is released.")
        elif family == "ernie":
            if not hasattr(diffusers, "ErnieImagePipeline"):
                raise UserError("This diffusers version has no ERNIE support. Re-run setup.sh to update it.")
            if spec.get("quant"):
                try:
                    import sdnq  # noqa: F401  registers the SDNQ format with diffusers/transformers
                except ImportError:
                    raise UserError("Quantized ERNIE models need the 'sdnq' package. Re-run setup.sh.")
            # Passing pe=None also stops diffusers from downloading the prompt enhancer.
            extra = {} if use_pe else {"pe": None, "pe_tokenizer": None}
            if lean:
                extra["text_encoder"] = None  # loaded on demand in _ernie_embeddings
            if spec.get("gguf_file"):
                from huggingface_hub import hf_hub_download
                self.emit({"type": "status", "msg": f"Loading 6-bit transformer ({spec['gguf_file']})…"})
                gguf_path = hf_hub_download(spec["gguf_repo"], spec["gguf_file"])
                extra["transformer"] = diffusers.ErnieImageTransformer2DModel.from_single_file(
                    gguf_path, config=spec["config_repo"], subfolder="transformer",
                    quantization_config=diffusers.GGUFQuantizationConfig(compute_dtype=t.bfloat16),
                    torch_dtype=t.bfloat16)
                _gguf_unpack_others(extra["transformer"], t.bfloat16)
            if spec.get("local_dir"):
                extra["local_files_only"] = True
            pipe = diffusers.ErnieImagePipeline.from_pretrained(repo, torch_dtype=t.bfloat16, **extra)
        else:
            dtype = t.float16 if device in ("mps", "cuda") else t.float32
            cls = diffusers.StableDiffusionXLPipeline if family == "sdxl" else diffusers.StableDiffusionPipeline
            if spec.get("inpaint"):
                # an inpainting checkpoint: 9-channel UNet, loaded as an inpainting pipeline with a matching recipe
                cls = diffusers.StableDiffusionXLInpaintPipeline if family == "sdxl" else diffusers.StableDiffusionInpaintPipeline
            kw = {"torch_dtype": dtype}
            if low_memory:
                # Quantize the UNet to 8-bit while loading: roughly halves its memory use.
                # Disk usage is unchanged (the normal fp16 files are what's downloaded).
                from diffusers import PipelineQuantizationConfig, SDNQConfig
                kw["quantization_config"] = PipelineQuantizationConfig(
                    quant_mapping={"unet": SDNQConfig(weights_dtype="int8")})
            if spec.get("tdict"):
                self.emit({"type": "status", "msg": f"Loading {spec['label']} from DiffusionBee…"})
                import local_configs
                rcp = (local_configs.ensure_inpaint if spec.get("inpaint") else local_configs.ensure)(family)  # offline recipe
                tkw = {"torch_dtype": dtype, "safety_checker": None, "requires_safety_checker": False,
                       "config": rcp, "local_files_only": True}
                if low_memory:
                    from diffusers import SDNQConfig
                    import tdict_reader
                    tkw["unet"] = diffusers.UNet2DConditionModel.from_single_file(
                        tdict_reader.TDict(spec["tdict"]).checkpoint_state_dict(), torch_dtype=dtype,
                        config=rcp, subfolder="unet", local_files_only=True,
                        quantization_config=SDNQConfig(weights_dtype="int8"))
                pipe = _from_tdict(cls, spec["tdict"], **tkw)
            elif spec.get("file"):
                if not os.path.isfile(spec["file"]):
                    raise UserError(f"The model file isn't there any more: {spec['file']}. It may have been moved, renamed "
                                    "or deleted (or it's on a drive that isn't connected). Models tab → ↻ Refresh updates "
                                    "the list.")
                import local_configs
                # your own checkpoint: load fully offline (an inpainting one with its own 9-channel recipe)
                rcp = (local_configs.ensure_inpaint if spec.get("inpaint") else local_configs.ensure)(family)
                fkw = {"config": rcp, "local_files_only": True}
                if family == "sd15":
                    fkw.update(safety_checker=None, requires_safety_checker=False)
                if low_memory:
                    unet = self._file_unet_8bit(spec, dtype, rcp)
                    pipe = cls.from_single_file(spec["file"], torch_dtype=dtype, unet=unet, **fkw)
                else:
                    pipe = cls.from_single_file(spec["file"], torch_dtype=dtype, **fkw)
                _use_v_prediction(pipe, spec["file"], self.emit)
            elif spec.get("sdnq") and spec.get("local_dir"):  # a smaller copy made in Tools → Quantize
                import sdnq
                unet = sdnq.load_sdnq_model(str(Path(spec["local_dir"]) / "unet"), model_cls=diffusers.UNet2DConditionModel,
                                            dtype=dtype)
                pipe = cls.from_pretrained(spec["local_dir"], unet=unet, torch_dtype=dtype, local_files_only=True,
                                           **({"safety_checker": None, "requires_safety_checker": False} if family == "sd15" else {}))
            elif self.local_copy(spec):
                import sdnq  # noqa: F401  needed to read the saved 8-bit weights
                pipe = cls.from_pretrained(str(self.local_copy(spec)), torch_dtype=dtype)
            elif repo and kept.kept_path(repo) and not spec.get("quantize_unet"):
                # ⚡ kept on this Mac (Settings → Models kept on this Mac): read from the Mac's own drive, not the drive
                kw.update(use_safetensors=True, local_files_only=True)
                if spec.get("variant"):
                    kw["variant"] = spec["variant"]
                if family == "sd15":
                    kw.update(safety_checker=None, requires_safety_checker=False)
                self.emit({"type": "status", "msg": f"Loading {spec['label']} (kept on this Mac)…"})
                pipe = cls.from_pretrained(str(kept.kept_path(repo)), **kw)
            else:
                kw["use_safetensors"] = True
                if spec.get("local_dir"):
                    kw["local_files_only"] = True
                if spec.get("variant"):
                    kw["variant"] = spec["variant"]
                if family == "sd15":
                    kw.update(safety_checker=None, requires_safety_checker=False)
                if spec.get("quantize_unet"):
                    from diffusers import PipelineQuantizationConfig, SDNQConfig
                    self.emit({"type": "status", "msg": f"Converting {spec['label']} to 8-bit (first time only)…"})
                    kw["quantization_config"] = PipelineQuantizationConfig(
                        quant_mapping={"unet": SDNQConfig(weights_dtype=spec["quantize_unet"])})
                pipe = cls.from_pretrained(repo, **kw)
                if spec.get("local_name"):
                    dest = paths.QUANT_DIR / spec["local_name"]
                    try:
                        self.emit({"type": "status", "msg": f"Saving the 8-bit copy ({spec.get('disk_gb', '?')} GB)…"})
                        pipe.save_pretrained(str(dest))
                    except Exception as err:  # keep going; we'll just convert again next time
                        shutil.rmtree(dest, ignore_errors=True)
                        print("[engine] couldn't save quantized copy:", err, flush=True)
                    else:
                        if spec.get("quantize_unet") and 0 < ram < 24:
                            # The conversion leaves the full-size original's memory behind for a while; on smaller
                            # Macs that made the first pictures crawl (the Mac swapped to disk). Start again from
                            # the compact copy just saved: exactly what every later load uses.
                            del pipe
                            gc.collect()
                            try:
                                if t.backends.mps.is_available():
                                    t.mps.empty_cache()
                            except Exception:
                                pass
                            import sdnq  # noqa: F401  needed to read the saved 8-bit weights
                            self.emit({"type": "status", "msg": f"Loading the 8-bit copy of {spec['label']}…"})
                            pipe = cls.from_pretrained(str(dest), torch_dtype=dtype)

        _repair_meta_tensors(pipe)  # a weight missing from a checkpoint file would otherwise crash .to(device)
        pipe = pipe.to(device)
        self.fuse_ok = family in ("sd15", "sdxl") and not low_memory and not spec.get("quantize_unet") and not spec.get("sdnq") \
            and not self.local_copy(spec)
        self._tuning = None  # memory/speed switches are set per job (see _tune_for_size)
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass

        self.pipe = pipe
        self.family = family
        self.loaded_key = key
        self.base_scheduler_config = dict(pipe.scheduler.config)
        jobclock.loading(time.time() - load_started, model_id)
        print(f"[timing] loaded {model_id} in {time.time() - load_started:.1f}s "
              f"(lean={lean}, low_memory={low_memory}, ram={ram} GB, free {_free_ram_gb():.1f} GB, "
              f"swap {_swap_used_gb():.1f} GB)", flush=True)
        self.emit({"type": "status", "msg": f"{spec['label']} ready"})

    # ------------------------------------------------------------ training
    def train_lora(self, args):
        import trainer
        if self.mlx is not None:
            self.mlx.stop()
        self.unload()  # start from a clean model (no fused LoRAs left in its weights) and free memory
        self.drop_helpers()
        self._room_to_train()
        try:
            return trainer.train(self, args, self.emit, self.cancel_event, paths.LORAS_DIR)
        except trainer._Cancelled:
            raise Cancelled()
        except trainer.TrainError as e:
            raise UserError(str(e))
        finally:
            self.unload()  # training modifies the loaded model; always start fresh afterwards

    def _room_to_train(self, need_gb=1.5):
        """Training holds a model and its working memory for many minutes. On a Mac under 16 GB with too little
        memory free it would push macOS into heavy swapping, which can freeze the whole Mac: say so instead."""
        if not (0 < total_ram_gb() < 16):
            return
        gc.collect()
        free, swap = _free_ram_gb(), _swap_used_gb()
        if 0 <= free < need_gb and swap > 2:
            raise UserError(f"Only {free:.1f} GB of memory is free and {swap:.1f} GB is already on the disk, so "
                            "starting training now could make the whole Mac freeze. Quit the apps you aren't "
                            "using (web browsers, Discord, Claude, other image apps), then press Train again.")

    def train_embedding(self, args):
        """Train an embedding (textual inversion) on SD 1.5: Train tab → Embedding."""
        import embeddings
        import ti_trainer
        import trainer
        if self.mlx is not None:
            self.mlx.stop()
        self.unload()
        self.drop_helpers()
        self._room_to_train()
        try:
            return ti_trainer.train(self, args, self.emit, self.cancel_event, embeddings.own_dir())
        except trainer._Cancelled:
            raise Cancelled()
        except (ti_trainer.TIError, trainer.TrainError) as e:
            raise UserError(str(e))
        finally:
            self.unload()

    def train_autocaption(self, args):
        """Write .txt captions for training images that don't have one (or all, if overwrite)."""
        import trainer
        items = trainer.scan_dataset(args.get("folder"))
        todo = [it for it in items if args.get("overwrite") or not it["has_caption"]]
        mode = "tags" if args.get("mode") == "tags" else "describe"
        if 0 < total_ram_gb() < 16:
            self.unload()
        done = 0
        for i, it in enumerate(todo):
            if self.cancel_event.is_set():
                raise Cancelled()
            self.emit({"type": "status", "msg": f"Captioning {i + 1}/{len(todo)}: {it['name']}…"})
            self.emit({"type": "progress", "image": 1, "images": 1, "step": i + 1, "steps": len(todo)})
            res = self.interrogate({"path": it["path"], "mode": mode, "detail": "detailed", "_keep": True})
            it["caption"] = res.get("prompt", "")
            trainer.save_captions([it])
            done += 1
        return {"captioned": done, "items": trainer.scan_dataset(args.get("folder"), include_skipped=True)}

    # ------------------------------------------------------------ ControlNet
    def _get_depth_estimator(self, size="small"):
        """Depth Anything V2 (small / base / large); one size kept in memory at a time."""
        import controlnet as cnet
        size = cnet.depth_size(size)
        held = self.depth_estimator
        if not (isinstance(held, tuple) and held[0] == size):
            self.depth_estimator = None
            self.release_memory()
            repo, gb, _ = cnet.DEPTH_MODELS[size]
            if size in ("large", "da3_large", "marigold", "marigold_fine") and 0 < total_ram_gb() < 16 and self.pipe is not None:
                self.unload()  # 8 GB Macs: make room for the large depth model
            cached = self._is_cached(repo) if not size.startswith("da3_") else True  # (DA3's own files: one of several in its repo)
            self.emit({"type": "status", "msg": f"Loading {cnet.DEPTH_LABELS.get(size, size)}"
                                               + ("" if cached else f" (first time ~{gb:g} GB)") + "…"})
            self.depth_estimator = (size, cnet.load_depth_estimator(self.device(), size))
        return self.depth_estimator[1]

    def control_map(self, kind, image, width, height, already_map=False, depth_model="small"):
        import controlnet as cnet
        mk = cnet.guess_map(kind[len("user:"):]) if str(kind).startswith("user:") else cnet.map_kind(kind)  # your own: map from its name
        depth = self._get_depth_estimator(depth_model) if (mk == "depth" and not already_map) else None
        posed = self._get_pose_detector() if (mk == "openpose" and not already_map) else None
        try:
            return cnet.make_map(kind, image, width, height, depth_estimator=depth, already_map=already_map,
                                 pose_detector=posed)
        except ValueError as e:
            msg = str(e)
            raise UserError(msg[:1].upper() + msg[1:] + ".")

    def _controlnet_pipe(self, control, control_src, img2img, width, height):
        import controlnet as cnet
        import diffusers
        kind = control["type"]
        cmap = control.get("_map") or self.control_map(kind, control_src, width, height, bool(control.get("already_map")),
                                                       control.get("depth_model") or "small")
        if 0 < total_ram_gb() < 16 and (self.depth_estimator is not None or self.pose_detector is not None):
            # 8 GB Macs: the map is made; the depth / pose model would only crowd the image model while it draws
            self.depth_estimator = None
            self.pose_detector = None
            self.release_memory()
        union = cnet.is_union(kind)
        ck = "union" if union else kind  # one Union model serves every Union map type
        if ck not in self.controlnets:
            if 0 < total_ram_gb() < 16:
                self.controlnets = {}  # 8 GB Macs: keep only one ControlNet loaded
                self.cn_pipes = {}
                self.release_memory()
            dtype = self.pipe.unet.dtype
            self.controlnets[ck] = cnet.load(kind, self.pipe.unet, dtype, emit=self.emit).to(self.device())
            self.release_memory()  # hand back what loading it used, before the first step
        key = (ck, img2img)
        if key not in self.cn_pipes:
            if union:
                cls = (diffusers.StableDiffusionXLControlNetUnionImg2ImgPipeline if img2img
                       else diffusers.StableDiffusionXLControlNetUnionPipeline)
            elif self.family == "sdxl":
                cls = diffusers.StableDiffusionXLControlNetImg2ImgPipeline if img2img else diffusers.StableDiffusionXLControlNetPipeline
            else:
                cls = diffusers.StableDiffusionControlNetImg2ImgPipeline if img2img else diffusers.StableDiffusionControlNetPipeline
            self.cn_pipes[key] = _from_pipe(cls, self.pipe, controlnet=self.controlnets[ck])
        return self.cn_pipes[key], cmap

    def control_preview(self, args):
        """Make just the control map (shown in the Image to image tab before generating)."""
        import base64
        import io
        from PIL import Image
        try:
            import pictures
            img = Image.open(pictures.prepare(args["path"])).convert("RGB")
        except Exception:
            raise UserError("Couldn't open that image.")
        w, h = img.size
        scale = 512 / max(w, h)
        w, h = max(64, int(w * scale) // 8 * 8), max(64, int(h * scale) // 8 * 8)
        m = self.control_map(args.get("type", "canny"), img, w, h, bool(args.get("already_map")),
                             args.get("depth_model") or "small")
        buf = io.BytesIO()
        m.save(buf, "JPEG", quality=85)
        return {"src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")}

    def _emit_preview(self, latents, image_no):
        """Send a small live preview of the image being made (see preview.py)."""
        if latents is None:
            return
        import preview
        if self.family not in preview.FACTORS:
            return  # no quick preview for this model type
        try:
            lat = latents[0].detach().float().cpu().numpy()
            self.emit({"type": "preview", "image": image_no, "src": preview.latent_to_data_url(lat, self.family)})
        except Exception as e:
            print("[engine] preview failed:", e, flush=True)
            self.previews = False  # don't keep failing every step

    def _relight_lcm_file(self, emit):
        """⚡ Relight Turbo: the SD 1.5 LCM LoRA (Create's fast mode), without its first-layer weights (IC-Light makes
        that layer wider). Made once next to the other weights; downloads the LoRA (~135 MB) the first time."""
        import net
        from postprocess import relight as rl
        out = paths.HOME / "weights" / "lcm-lora-sdv1-5-for-iclight.safetensors"
        if out.is_file():
            return str(out)
        repo, fname, _gb = FAST_LORAS["sd15"]
        from huggingface_hub import try_to_load_from_cache
        src = try_to_load_from_cache(repo, fname)
        if not isinstance(src, str):
            if net.strict:
                raise UserError("Turbo needs a one-time ~135 MB download, and Strict offline mode is on.")
            net.set_online(True)
            try:
                with net.hf_progress(repo, "Turbo (LCM LoRA)", 135, emit):
                    src = self._fast_lora_file("sd15")
            finally:
                net.set_online(False)
        from safetensors.torch import load_file, save_file
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.name + ".part")
        save_file(rl.lcm_for_iclight(load_file(src)), str(part))
        os.replace(part, out)
        return str(out)

    def _fast_lora_file(self, family):
        repo, fname, gb = FAST_LORAS[family]
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        cached = try_to_load_from_cache(repo, fname)
        if isinstance(cached, str):
            return cached
        if free_disk_gb(_hub_dir()) < gb + 1:
            raise UserError("Fast mode needs a small download but the disk is almost full.")
        self.emit({"type": "status", "msg": f"Downloading the fast-mode LoRA (first time only, ~{int(gb * 1000)} MB)…"})
        return hf_hub_download(repo, fname)

    @staticmethod
    def _region_place(box):
        """Where an area is, in words: "on the left", "at the top right", "in the middle"."""
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        h = "left" if cx < 0.36 else "right" if cx > 0.64 else ""
        v = "top" if cy < 0.36 else "bottom" if cy > 0.64 else ""
        if v and h:
            return f"at the {v} {h}"
        if v:
            return f"at the {v}"
        return f"on the {h}" if h else "in the middle"

    def regions_by_parts(self, args, force=False):
        """🗺 Regional prompts on the fast engine (FLUX.1, ERNIE, Klein, Z-Image, Qwen-Image 2.1, Krea 2: REGIONS_BY_PARTS),
        which can't split one picture's prompt by area:
        1. the whole picture is drawn from the main prompt plus each area's prompt with its place in words
           ("on the left, a woman in a red coat…"), which these models follow well;
        2. each area is then redrawn on its own from its own prompt (image to image on that part, a little bigger
           than the area) and blended back in with soft edges."""
        import regions
        import tempfile
        from PIL import Image, ImageDraw, ImageFilter
        rg = args["regions"]
        family = all_models()[args["model"]]["family"]
        rl_all = rg.get("loras") if isinstance(rg.get("loras"), list) else []  # 🎚 each area's own LoRAs
        pairs = [(x.strip(), rl_all[i] if i < len(rl_all) and isinstance(rl_all[i], list) else [])
                 for i, x in enumerate(rg.get("prompts") or []) if isinstance(x, str) and x.strip()]
        rps = [p_ for p_, _ in pairs]
        area_loras = [[l for l in ls if isinstance(l, dict) and l.get("name") and l.get("on", True) is not False] for _, ls in pairs]
        boxes = regions.area_boxes(rg.get("layout"), rg.get("ratios"), len(rps), rg.get("boxes"))  # 📦 drawn boxes too
        main = (args.get("prompt") or "").strip().rstrip(".")
        places = [self._region_place(b) for b in boxes]
        composed = ". ".join([main] if main else []) + ("." if main else "")
        composed = (composed + " " + " ".join(f"{pl[0].upper() + pl[1:]}, {rp.rstrip('.')}." for pl, rp in zip(places, rps))).strip()
        seed = args.get("seed")
        seed = int(seed) if seed not in (None, "", -1) else random.randint(0, 2**31 - 1)
        refine = max(0.0, min(0.8, float(rg.get("refine", 0.5))))
        if refine <= 0 and any(area_loras):
            refine = 0.5  # an area's own LoRA only works in its redraw: never skip it
        started = time.time()
        n_steps = 1 + (len(rps) if refine > 0 else 0)
        self.emit({"type": "status", "msg": f"Regions (fast engine): 1 of {n_steps} · the whole picture, each area in its place…"})
        base = dict(args, prompt=composed, regions=None, num_images=1, seed=seed, enhance_prompt=False, _raw=True)
        first = self.generate(base, force=force)
        if not first:
            raise Cancelled()
        img = first[0]["image"].convert("RGB")
        W, H = img.size
        tmpdir = Path(tempfile.mkdtemp(prefix="regions_", dir=str(paths.HOME / "tmp") if (paths.HOME / "tmp").is_dir() else None))
        if refine > 0:
            for k, (box, rp) in enumerate(zip(boxes, rps)):
                if self.cancel_event.is_set():
                    raise Cancelled()
                self.emit({"type": "status", "msg": f"Regions (fast engine): {k + 2} of {n_steps} · redrawing area {k + 1} ({places[k]})…"})
                x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
                mx, my = max(16, (x1 - x0) // 8), max(16, (y1 - y0) // 8)   # a margin, so the edges blend
                cx0, cy0, cx1, cy1 = max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)
                cw, ch = cx1 - cx0, cy1 - cy0
                crop = img.crop((cx0, cy0, cx1, cy1))
                f = max(1.0, 512 / min(cw, ch))
                f = min(f, 1280 / max(cw, ch))
                tw, th = max(256, int(cw * f) // 16 * 16), max(256, int(ch * f) // 16 * 16)
                src = tmpdir / f"area{k}.png"
                crop.resize((tw, th), Image.LANCZOS).save(src)
                if family == "flux2":
                    # FLUX.2 Klein can't start from a picture the usual way: it edits it with words instead
                    back = self._klein_edit(crop.resize((tw, th), Image.LANCZOS),
                                            f"Make this show {rp.rstrip('.')}, filling the frame the same way, with the same "
                                            f"lighting, colours and style as the picture, and natural edges.",
                                            seed + k + 1, steps=args.get("steps"))
                else:
                    own = area_loras[k] if k < len(area_loras) else []
                    if own:  # 🎚 the whole picture's LoRAs, then this area's own (a person's likeness, say)
                        self.emit({"type": "status", "msg": f"Regions: area {k + 1} with its own LoRA "
                                                            + ", ".join(Path(l['name']).stem for l in own) + "…"})
                    part = self.generate(dict(args, prompt=f"{rp.rstrip('.')}, {main}" if main else rp, regions=None, num_images=1,
                                              init_image=str(src), strength=max(refine, 0.5) if own else refine, width=tw, height=th,
                                              seed=seed + k + 1, enhance_prompt=False, _raw=True,
                                              loras=list(args.get("loras") or []) + [{"name": l["name"], "weight": float(l.get("weight", 1.0))} for l in own]),
                                         force=force)
                    if not part:
                        raise Cancelled()
                    back = part[0]["image"]
                back = back.convert("RGB").resize((cw, ch), Image.LANCZOS)
                # soft-edged mask: full inside the area, fading out across the margin
                mask = Image.new("L", (cw, ch), 0)
                ImageDraw.Draw(mask).rectangle((x0 - cx0 if cx0 else 0, y0 - cy0 if cy0 else 0,
                                                cw - (cx1 - x1 if cx1 < W else 0), ch - (cy1 - y1 if cy1 < H else 0)), fill=255)
                mask = mask.filter(ImageFilter.GaussianBlur(max(4, min(mx, my) / 2)))
                if family == "flux2" and refine < 0.8:  # Klein's edit is all-or-nothing: the slider sets how much shows
                    mask = mask.point(lambda v: int(v * min(1.0, refine / 0.6)))
                img.paste(back, (cx0, cy0), mask)
        for f_ in tmpdir.glob("*"):
            try:
                f_.unlink()
            except OSError:
                pass
        try:
            tmpdir.rmdir()
        except OSError:
            pass
        spec = all_models()[args["model"]]
        s0 = first[0]["settings"]
        settings = dict(s0, prompt=composed, seed=seed, width=img.width, height=img.height,
                        seconds=round(time.time() - started, 1),
                        regions={"layout": rg.get("layout"), "ratios": rg.get("ratios"), "prompts": rps, "refine": refine,
                                 "method": "by parts (fast engine)", **({"loras": area_loras} if any(area_loras) else {})})
        if main and main != composed:
            settings["original_prompt"] = args.get("prompt")
        path = self._save(img, settings)
        settings.update(look_info(args))  # 🎨 style preset / 🎞 film look / ✨ extras, for the picture info
        record = self.library.add_image(path, settings, kind="generated")
        record["thumb"] = str(thumbs.make(record["id"], path, img) or "") or None
        record = self._people_check(self._content_check(record, img), img)
        self.emit({"type": "image", "record": record})
        return [record]

    def _generate_dreamlite2(self, args, model_id, spec, prompts, negatives, originals, width, height, steps, cfg,
                             seeds, init_image, force=False):
        """DreamLite2: words → picture; with a start picture, the words are an edit instruction for it
        ("make it night", "turn the cat into a fox"), plus any 🖼 extra pictures in order (compose)."""
        import dreamlite
        if args.get("loras"):
            self.emit({"type": "status", "msg": "LoRAs aren't used with DreamLite2: making the picture without them."})
        self.load(model_id, force=force)
        pipe = self.pipe
        t = self.torch()
        from PIL import Image
        mobile = spec["dreamlite2"] == "mobile"
        width, height = dreamlite.size_for(width, height)
        refs = []
        for r in (args.get("reference_images") or [])[:3]:  # (compose: the start picture first, then these)
            try:
                refs.append(Image.open(r).convert("RGB"))
            except Exception:
                pass
        results = []
        n = len(prompts)
        for i in range(n):
            self.wait_if_paused()
            if self.cancel_event.is_set():
                raise Cancelled()
            started = time.time()

            def on_step(step, _i=i):
                self.wait_if_paused()
                if self.cancel_event.is_set():
                    raise Cancelled()
                if self.skip_event.is_set():
                    raise Skipped()
                self.emit({"type": "progress", "image": _i + 1, "images": n, "step": min(step + 1, steps), "steps": steps})

            watch = dreamlite.StepWatch(pipe.transformer, on_step)
            kw = dict(prompt=prompts[i], num_inference_steps=steps, generator=t.Generator("cpu").manual_seed(seeds[i]))
            if init_image is not None:
                kw.update(image=init_image.convert("RGB"), reference_images=refs or None)
                if not mobile:
                    kw.update(text_guidance_scale=float(cfg) if cfg and cfg > 1 else 4.0, negative_prompt=negatives[i] or "")
            else:
                kw.update(width=width, height=height)
                if not mobile:
                    kw.update(guidance_scale=float(cfg))
            self.emit({"type": "status", "msg": f"{'Editing' if init_image is not None else 'Generating'} image {i + 1} of {n} (DreamLite2)…"})
            self.skip_event.clear()
            try:
                out = pipe(**kw)
            except Skipped:
                continue
            finally:
                watch.remove()
            image = out[0] if isinstance(out, (list, tuple)) else out.images[0]
            secs = time.time() - started
            print(f"[timing] dreamlite2 image {i + 1}/{n}: {secs:.1f}s for {steps} steps at {image.width}x{image.height}", flush=True)
            face_info = None
            if args.get("restore_faces"):
                image, face_info = self._restore_faces(image, args)
            settings = {"model": model_id, "prompt": prompts[i], "width": image.width, "height": image.height,
                        "steps": steps, "cfg": 1.0 if mobile else cfg, "sampler": "flow_euler", "seed": seeds[i],
                        "seconds": round(secs, 1), "loras": [], "licence": dreamlite.LICENCE}
            if not mobile and negatives[i]:
                settings["negative_prompt"] = negatives[i]
            if originals[i] != prompts[i]:
                settings["original_prompt"] = originals[i]
            if init_image is not None:
                settings.update(init_image=str(args["init_image"]), edit=True)
            if face_info:
                settings["face_restore"] = face_info
            path = self._save(image, settings)
            settings.update(look_info(args))
            record = self.library.add_image(path, settings, kind="img2img" if init_image is not None else "generated")
            record["thumb"] = str(thumbs.make(record["id"], path, image) or "") or None
            record = self._people_check(self._content_check(record, image), image)
            results.append(record)
            self.emit({"type": "image", "record": record})
        self.release_memory()
        return results

    def _generate_anima(self, args, model_id, spec, prompts, negatives, originals, width, height, steps, cfg, seeds,
                        init_image, strength, force=False):
        """Anima (diffusers modular pipeline): text to image, or image to image with a start picture."""
        import anima
        if args.get("loras"):
            self.emit({"type": "status", "msg": "LoRAs aren't used with Anima yet: making the picture without them."})
        self.load(model_id, force=force)
        pipe = self.pipe
        anima.set_guidance(pipe, cfg)
        # Anima drifts into suggestive pictures easily. Unless the prompt already has one of its rating tags, it
        # gets "safe" (and the rest go in the negative prompt), so pictures stay all-ages by default.
        prompts = [anima.with_rating(p) for p in prompts]
        negatives = [anima.safe_negative(p, n) for p, n in zip(prompts, negatives)]
        t = self.torch()
        results = []
        n = len(prompts)
        for i in range(n):
            self.wait_if_paused()
            if self.cancel_event.is_set():
                raise Cancelled()
            started = time.time()
            last_preview = [0.0]

            def on_step(step, _i=i):
                self.wait_if_paused()
                if self.cancel_event.is_set():
                    raise Cancelled()
                if self.skip_event.is_set():
                    raise Skipped()
                self.emit({"type": "progress", "image": _i + 1, "images": n, "step": min(step + 1, steps), "steps": steps})
                if step == 0 or (step + 1) % 5 == 0:
                    print(f"[timing] anima step {step + 1}/{steps}: {time.time() - started:.1f}s elapsed", flush=True)

            watch = anima.StepWatch(pipe.transformer, on_step)
            kw = dict(prompt=prompts[i], negative_prompt=negatives[i] or "", height=height, width=width,
                      num_inference_steps=steps, generator=t.Generator("cpu").manual_seed(seeds[i]), output_type="pil")
            if init_image is not None:
                kw.update(image=init_image.resize((width, height)), strength=strength)
            self.emit({"type": "status", "msg": f"Generating image {i + 1} of {n} (Anima)…"})
            self.skip_event.clear()
            try:
                out = pipe(**kw)
            except Skipped:
                continue
            finally:
                watch.remove()
            image = out.images[0] if hasattr(out, "images") else out.get("images")[0]
            secs = time.time() - started
            print(f"[timing] anima image {i + 1}/{n}: {secs:.1f}s for {steps} steps at {width}x{height}", flush=True)
            face_info = None
            if args.get("restore_faces"):
                image, face_info = self._restore_faces(image, args)
            settings = {"model": model_id, "prompt": prompts[i], "negative_prompt": negatives[i], "width": image.width,
                        "height": image.height, "steps": steps, "cfg": cfg, "sampler": "flow_euler", "seed": seeds[i],
                        "seconds": round(secs, 1), "loras": [], "licence": anima.LICENCE}
            if originals[i] != prompts[i]:
                settings["original_prompt"] = originals[i]
            if init_image is not None:
                settings.update(init_image=str(args["init_image"]), strength=strength)
            if face_info:
                settings["face_restore"] = face_info
            path = self._save(image, settings)
            settings.update(look_info(args))  # 🎨 style preset / 🎞 film look / ✨ extras, for the picture info
            record = self.library.add_image(path, settings, kind="img2img" if init_image is not None else "generated")
            record["thumb"] = str(thumbs.make(record["id"], path, image) or "") or None
            record = self._people_check(self._content_check(record, image), image)
            results.append(record)
            self.emit({"type": "image", "record": record})
        self.release_memory()
        return results

    def _redraw_finish(self, image, args, mask=None):
        """🎨 🌗 After an image-to-image redraw or an inpaint (any model: Z-Image, ERNIE, SDXL…): the colour drift taken
        off where nothing was meant to change (`redraw_cast_fix`), and inside what changed the original's broad light
        kept (`redraw_graft`: "light" / "texture"). Nothing is done unless asked."""
        graft = args.get("redraw_graft") if args.get("redraw_graft") in ("light", "texture") else None
        if not (graft or args.get("redraw_cast_fix")) or not args.get("init_image") or image.mode == "RGBA":
            return image
        try:
            import color_match
            import pictures
            from PIL import Image, ImageOps
            orig = ImageOps.exif_transpose(Image.open(pictures.prepare(args["init_image"]))).convert("RGB")
            if orig.size != image.size:
                orig = orig.resize(image.size, Image.LANCZOS)
            if args.get("redraw_cast_fix"):
                image, moved = color_match.fix_cast(image, orig)
                print(f"[engine] redraw colour drift taken off: {moved}", flush=True)
            if graft:
                area = (mask.convert("L").resize(image.size) if mask is not None
                        else change_matte(orig, image, Image.new("L", image.size, 255)))
                if area is not None:
                    image = color_match.graft(image, orig, area, graft)
        except Exception as e:  # noqa: BLE001
            print("[engine] redraw colour / light skipped:", e, flush=True)
        return image

    def _generate_mlx(self, args, model_id, spec, prompt, negative, width, height, steps, cfg, n, seed,
                      original_prompt, force=False):
        """ERNIE and FLUX on the fast engine (MLX worker process)."""
        import mlx_engine
        mlx_init, mlx_strength = None, None
        fam = spec.get("family") or ""
        fast_ids = {x["id"] for x in samplers.list_for(fam, "mlx")} if fam else set()
        fast_sampler = args.get("sampler") if args.get("sampler") in fast_ids else "flow_euler"
        if args.get("init_image"):
            # (FLUX.2 Klein too: the fast engine's Klein starts from a picture since mflux 0.24, as in ComfyUI's
            # Klein image-to-image workflows: a KSampler on the encoded picture with a low denoise)
            import pictures
            from PIL import Image as _Im
            src = _Im.open(pictures.prepare(args["init_image"])).convert("RGB").resize((width, height), _Im.LANCZOS)
            tmp = paths.HOME / "tmp"
            tmp.mkdir(parents=True, exist_ok=True)
            mlx_init = str(tmp / f"mlx_init_{int(time.time() * 1000)}.png")
            src.save(mlx_init)
            # mflux's image strength is how much of the picture to keep: the opposite of "change strength"
            mlx_strength = max(0.05, min(0.95, 1.0 - float(args.get("strength", 0.6))))
        paint = None  # 🖌 inpaint on the fast engine (mlx_inpaint): the mask at the drawing size, and the picture to put back
        if args.get("_mlx_mask") is not None and mlx_init:
            pm = args["_mlx_mask"].convert("L").resize((width, height), _Im.LANCZOS) if hasattr(args["_mlx_mask"], "convert") else None
            if pm is not None:
                paint_path = str(paths.HOME / "tmp" / f"mlx_mask_{int(time.time() * 1000)}.png")
                pm.save(paint_path)
                paint = {"path": paint_path, "mask": pm, "picture": src}
                mlx_strength = max(0.0, min(0.95, 1.0 - float(args.get("strength", 1.0))))  # (100%: the painted area from scratch)
        from PIL import Image
        transparent = None
        if args.get("transparent") and spec["family"] == "flux2" and not args.get("init_image") and not args.get("pose_image"):
            # 🫥 Transparent background: FLUX.2 Klein 9B with AlphaAnything's text-to-RGBA LoRA and its alpha branch
            # beside the picture decoder (alpha_mlx.py); its LoRA is made for 9B, so 9B draws it
            import alpha_mlx
            if model_id != self.ALPHA_MODEL:
                model_id, spec = self.ALPHA_MODEL, all_models()[self.ALPHA_MODEL]
                self.emit({"type": "status", "msg": "🫥 See-through pictures are drawn by FLUX.2 Klein 9B (AlphaAnything)"})
            files, _cfg, scale = self._alpha_files(alpha_mlx.T2RGBA)
            transparent = {"rgba": {"alpha": files[alpha_mlx.ALPHA_FILE], "config": files[alpha_mlx.CONFIG_FILE]},
                           "lora": (files[alpha_mlx.LORA_FILE], scale)}
            add = "isolated on a transparent background"
            fix = lambda t: t if add in str(t).lower() else str(t).rstrip(" .") + f", {add}."
            prompt = [fix(x) for x in prompt] if isinstance(prompt, list) else fix(prompt)
        fam = spec["family"]
        fam_name = FAMILY_NAMES.get(fam, fam)
        redux = self._redux_args(args, fam, mlx_init)
        pose = args.get("pose_image") if fam in ("flux2", "ernie", "krea2") and not args.get("init_image") else None
        k2pose = None  # 🦴 Krea 2: its own pose Control-LoRA (krea2_pose.py) instead of a FLUX.2 Klein pose pass
        if pose and fam in ("flux2", "krea2"):  # the new picture takes the pose picture's shape (Klein would crop it otherwise)
            width, height = self._pose_size(pose, width, height)
        if pose and fam == "krea2":
            k2pose = self._krea2_pose_prepare(args, width, height)
        need = spec.get("min_ram_gb") or 8
        if spec.get("low_memory_min_ram_gb"):  # 🪶 it loads in parts on smaller Macs (Qwen-Image 2.1, Krea 2, Klein 9B)
            need = min(need, spec["low_memory_min_ram_gb"])
        ram0 = total_ram_gb()
        if ram0 and ram0 < need * 0.5 and not force:
            raise UserError(f"{spec['label']} needs about {need} GB of memory and this Mac has {ram0} GB. "
                            "Turn on 'Load anyway' in Settings to try.")
        if ram0 and ram0 < need:
            self.emit({"type": "status", "msg": f"Heads up: {ram0} GB is tight for {spec['label']}; it may be slow."})
        try:
            pose_files = []
            if pose and not k2pose:  # 🦴 Follow a pose: FLUX.2 Klein draws the prompt in the pose of the picture (no ControlNet needed)
                pose_files = self._klein_pose_pass(spec if fam == "flux2" else all_models()["flux2_klein_mlx_q4"],
                                                   args, prompt, width, height, n, seed,
                                                   args.get("loras") if fam == "flux2" else [], fam == "ernie")
            ram = (self._mlx_load(spec, args.get("loras") or [], extra_loras=[transparent["lora"]] if transparent else None,
                                  variant=k2pose["variant"] if k2pose else "redux" if redux else None)
                   if fam != "flux2" or not pose else total_ram_gb())
            self.loaded_key = None
            self.family = fam
            out_dir = paths.HOME / "tmp"
            out_dir.mkdir(parents=True, exist_ok=True)
            # 📐 Bigger than this Mac draws without running out of memory: draw at half the size, then 🌾 Steppe
            # makes it twice as big in seconds (FLUX.2 Klein / FLUX 3, which have the decoder Steppe works with).
            draw_w, draw_h = width, height
            enlarge_how = None  # 📐 drawn smaller: "steppe" (2× in the decoder's space) or "esrgan" (Real-ESRGAN)
            if (not mlx_init and not pose and not k2pose and args.get("fit_memory", True) is not False
                    and not args.get("_raw") and not transparent):
                import memory
                fit = memory.fits_px(model_id, "generate")
                if fam in ("flux2", "flux3"):
                    if width * height > fit and self._steppe_available():
                        draw_w, draw_h = max(256, round(width / 32) * 16), max(256, round(height / 32) * 16)
                        enlarge_how = "steppe"
                        self.emit({"type": "drawn_size", "width": draw_w, "height": draw_h})
                        self.emit({"type": "status", "msg": f"📐 Drawing at {draw_w}×{draw_h} (what fits in this Mac's "
                                                            f"memory), then 🌾 Steppe makes it {width}×{height}"})
                else:
                    # 📐 Z-Image, ERNIE, FLUX.1 and the rest on a Mac under 24 GB: a picture bigger than fits sent macOS
                    # into swap for every step (Z-Image at 1536×1536 on 8 GB: ~2 min a step, ~30 GB written to disk,
                    # the disk's free space falling to almost nothing). Drawn at the size that fits, then enlarged.
                    fs = memory.fit_size(width, height, fit)
                    if fs:
                        draw_w, draw_h = fs
                        enlarge_how = "esrgan"
                        self.emit({"type": "drawn_size", "width": draw_w, "height": draw_h})
                        self.emit({"type": "status", "msg": f"📐 Drawing at {draw_w}×{draw_h} (what fits in this Mac's "
                                                            f"memory), then enlarging it to {width}×{height}"})
            results = []
            for i in range(n):
                if self.cancel_event.is_set():
                    raise Cancelled()
                img_seed = (seed + i) % 2**32
                # per-image prompts (wildcards) arrive as lists
                p_i = prompt[i] if isinstance(prompt, list) else prompt
                n_i = negative[i] if isinstance(negative, list) else negative
                o_i = original_prompt[i] if isinstance(original_prompt, list) else original_prompt
                out = out_dir / f"mlx_{os.getpid()}_{i}.png"
                self.emit({"type": "status", "msg": f"Generating image {i + 1} of {n} (fast engine)…"})
                started = time.time()

                def on_event(ev, _i=i):
                    if ev.get("type") == "progress":
                        self.emit({"type": "progress", "image": _i + 1, "images": n,
                                   "step": ev["step"], "steps": ev["steps"]})
                    elif ev.get("type") == "preview":
                        self.emit({"type": "preview", "image": _i + 1, "src": ev["src"]})
                    elif ev.get("type") == "status":
                        self.emit(ev)

                self.skip_event.clear()
                if pose and not k2pose and i >= len(pose_files):
                    continue  # that image's pose pass was skipped
                try:
                    if pose and fam == "flux2":  # Klein's pose picture is the result
                        out = Path(pose_files[i])
                        raise _PoseDone()
                    req = {"cmd": "generate", "prompt": p_i, "negative_prompt": n_i,
                           "width": draw_w, "height": draw_h, "steps": steps, "cfg": cfg, "seed": img_seed,
                           "out": str(out), "preview": self.previews, "step_reuse": step_reuse(args, steps)}
                    if fast_sampler != "flow_euler":  # 🎛 Draw Things' flow samplers (mflux_samplers.py)
                        req["sampler"] = fast_sampler
                    if mlx_init:  # start from a picture (model chain, image to image): FLUX.1 and ERNIE
                        req.update(init_image=mlx_init, image_strength=mlx_strength)
                    if paint:  # 🖌 only the painted area is drawn; the rest is your picture at every step
                        req.update(inpaint_mask=paint["path"], inpaint_blur=1.0)
                    if transparent:  # 🫥 the alpha branch makes it an RGBA picture
                        req["rgba"] = transparent["rgba"]
                    if redux:  # 🧲 FLUX.1 Redux: the reference pictures' look goes in beside the words
                        req.update(redux_images=redux["images"], redux_strengths=redux["strengths"])
                    if k2pose:  # 🦴 Krea 2's pose control: the skeleton picture joins every step
                        req["control_image"] = k2pose["image"]
                    elif pose:  # ERNIE redraws Klein's posed picture: the pose stays, ERNIE's look takes over
                        change = max(0.2, min(0.9, float(args.get("pose_ernie_change") or 0.55)))
                        req.update(init_image=pose_files[i], image_strength=1.0 - change)
                    self.mlx.request(req, on_event=on_event,
                                     skip_event=self.skip_event)
                except _PoseDone:
                    pass
                except mlx_engine.CancelledError:
                    if self.skip_event.is_set() and not self.cancel_event.is_set():
                        self.skip_event.clear()
                        self.emit({"type": "status", "msg": f"Skipped image {i + 1} of {n}"})
                        self.emit({"type": "skipped", "image": i + 1, "images": n})
                        continue
                    raise
                image = Image.open(out)
                image = image.convert("RGBA") if transparent and image.mode == "RGBA" else image.convert("RGB")
                image.load()
                if paint and image.size == paint["mask"].size:  # 🖌 outside the painted area: your picture's own pixels
                    image = Image.composite(image, paint["picture"].convert("RGB"), paint["mask"])
                try:
                    out.unlink()
                except OSError:
                    pass
                if enlarge_how == "esrgan" and image.size == (draw_w, draw_h):
                    image = self._h3_enlarge(image, (width, height))  # (Real-ESRGAN, tiled; else plain resizing)
                elif (draw_w, draw_h) != (width, height) and image.size == (draw_w, draw_h):
                    try:  # 🌾 to the size you asked for
                        image = self.steppe_upscale({"scale": 2, "seed": img_seed, "_return_image": True}, image=image,
                                                    on_event=on_event)
                        if image.size != (width, height):
                            image = image.resize((width, height), Image.LANCZOS)
                    except (Cancelled, mlx_engine.CancelledError):
                        raise
                    except Exception as e:  # noqa: BLE001  (Steppe failed: the smaller picture, made bigger plainly)
                        print("[steppe] fit upscale failed:", e, flush=True)
                        image = image.resize((width, height), Image.LANCZOS)
                secs = time.time() - started
                print(f"[timing] fast engine image {i + 1}/{n}: {secs:.1f}s for {steps} steps at {draw_w}x{draw_h} "
                      f"({secs / max(1, steps):.2f}s/step)", flush=True)
                face_info = None
                if args.get("restore_faces") and image.mode != "RGBA":
                    image, face_info = self._restore_faces(image, args)
                settings = {
                    "model": model_id, "prompt": p_i, "negative_prompt": n_i,
                    "width": image.width, "height": image.height, "steps": steps, "cfg": cfg,
                    "sampler": fast_sampler, "seed": img_seed, "engine": "mlx",
                    "loras": [{"name": l["name"], "weight": float(l.get("weight", 1.0))} for l in args.get("loras") or []],
                    "seconds": round(secs, 1),
                }
                if step_reuse(args, steps) and spec["family"] in ("flux2", "flux3", "qwen21", "fibo2"):
                    settings["step_reuse"] = step_reuse(args, steps)  # ♻️ (the same seed without it differs a little)
                if k2pose:  # 🦴 Krea 2's pose control
                    settings["pose_control"] = {"model": "krea2-pose-control-mix025", **(getattr(self, "_krea2_pose_last", None) or {})}
                if (draw_w, draw_h) != (width, height):
                    settings["drawn_at"] = [draw_w, draw_h]  # 📐 then 🌾 Steppe 2× (or Real-ESRGAN)
                    settings["enlarged_with"] = enlarge_how
                if o_i and o_i != p_i:
                    settings.update(original_prompt=o_i)
                    if args.get("enhance_prompt"):
                        settings["enhance_prompt"] = True
                if pose:
                    settings["pose"] = {"picture": os.path.basename(str(pose)), "by": "FLUX.2 Klein",
                                        **({"ernie_change": float(args.get("pose_ernie_change") or 0.55)} if fam == "ernie" else {})}
                if face_info:
                    settings["face_restore"] = face_info
                if mlx_init and not pose:  # Image to image → Change it on the fast engine
                    settings.update(init_image=str(args["init_image"]), strength=float(args.get("strength", 0.6)))
                if paint:
                    settings["inpaint"] = {"engine": "mlx", "how": "painted area kept at every step (any model)"}
                if redux:
                    settings["redux"] = {"pictures": redux["names"], "strength": round(redux["strengths"][0], 2),
                                         "by": "FLUX.1 Redux", "licence": "FLUX.1 [dev] Non-Commercial"}
                if mlx_init and not pose:  # 🎨 🌗 (Image to image on the fast engine)
                    image = self._redraw_finish(image, args)
                if args.get("_raw"):  # a step of a bigger job (regions on the fast engine): not saved on its own
                    results.append({"image": image, "seed": img_seed, "seconds": round(secs, 1), "settings": settings})
                    continue
                path = self._save(image, settings)
                settings.update(look_info(args))  # 🎨 style preset / 🎞 film look / ✨ extras, for the picture info
                record = self.library.add_image(path, settings, kind="img2img" if mlx_init and not pose else "generated")
                record["thumb"] = str(thumbs.make(record["id"], path, image) or "") or None
                record = self._people_check(self._content_check(record, image), image)
                results.append(record)
                self.emit({"type": "image", "record": record})
            for f in pose_files:  # Klein's posed pictures (ERNIE's starting points)
                try:
                    os.unlink(f)
                except OSError:
                    pass
            return results
        except mlx_engine.CancelledError:
            raise Cancelled()
        except mlx_engine.EngineError as e:
            raise UserError(str(e))

    @staticmethod
    def _pose_size(pose, width, height):
        """Create's size, reshaped to the pose picture's shape (same area, steps of 16)."""
        try:
            import pictures
            from PIL import Image as _Im
            with _Im.open(pictures.prepare(pose)) as im:
                pw, ph = im.size
        except Exception:
            return width, height
        area, r = width * height, pw / max(1, ph)
        w = int(round((area * r) ** 0.5 / 16)) * 16
        h = int(round((area / r) ** 0.5 / 16)) * 16
        return max(256, min(2048, w)), max(256, min(2048, h))

    def _krea2_pose_prepare(self, args, width, height):
        """🦴 Follow a pose with Krea 2: its pose Control-LoRA (MIT, krea2_pose.py), downloaded once; the pose picture's
        people found by the pose finder and drawn as the skeleton it was trained on, at the size drawn.
        -> {"variant": the worker's load variant, "image": the skeleton picture's file}"""
        import net
        import krea2_pose
        import pictures
        import platform_info
        from PIL import Image as _Im, ImageOps
        if args.get("pose_kind") == "depth":
            raise UserError("🌊 Following a depth map isn't in Krea 2 yet: pick 🦴 Pose, or use FLUX.2 Klein for depth.")
        if platform_info.IS_PC:
            raise UserError("🦴 Krea 2's pose control is on the Mac edition for now. On this PC use FLUX.2 Klein for 🦴 Follow a pose.")
        ram = total_ram_gb()
        if 0 < ram < krea2_pose.MIN_RAM_GB:
            raise UserError(f"🦴 Krea 2's pose control needs the whole Krea 2 with its text reader: {krea2_pose.MIN_RAM_GB} GB "
                            f"or more (this Mac has {ram} GB). Pick FLUX.2 Klein for 🦴 Follow a pose; it works on every Mac.")
        try:
            src = ImageOps.exif_transpose(_Im.open(pictures.prepare(args["pose_image"]))).convert("RGB")
        except Exception:
            raise UserError("Couldn't open the pose picture.")
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        people = []
        import poser3d_save
        staged = poser3d_save.read_points(pictures.prepare(args["pose_image"]))
        if staged and staged[0]:  # 🎭 from the 3D pose stage: its exact points, not found again
            people, size0 = staged
            ras = krea2_pose.raster(people, size0, (width, height))
        elif not krea2_pose.looks_like_a_skeleton(src):
            self.emit({"type": "status", "msg": "🦴 Finding the pose in the picture…"})
            people = self._get_pose_detector().keypoints(src)
            if not people:
                raise UserError("🦴 No person found in the pose picture. Try a clearer photo, or a mannequin from the 🧍 Pose library.")
            ras = krea2_pose.raster(people, src.size, (width, height))
        else:  # a skeleton map already: drawn as it is, at the size drawn
            ras = src.resize((width, height), _Im.BILINEAR)
        out = tmp / f"krea2_pose_{os.getpid()}.png"
        ras.save(out)
        try:
            ckpt = krea2_pose.checkpoint(self.emit, allow_download=net.is_online() and not net.strict)
        except Exception as e:  # noqa: BLE001
            if not net.is_online():
                raise UserError("offline: Krea 2's pose control isn't on this Mac yet") from e
            raise UserError(f"Couldn't get Krea 2's pose control ({e}).") from e
        strength = max(0.3, min(2.0, float(args.get("pose_strength") or krea2_pose.STRENGTH)))
        self._krea2_pose_last = {"people": len(people), "strength": strength}
        return {"variant": f"control:{ckpt}|{strength:g}", "image": str(out)}

    DEPTH_PROMPT = ("Make a new picture of: {p}. Image 1 is a depth map (near is white, far is black): the new picture has "
                    "exactly its layout, the same shapes, pose, framing and camera angle, each thing at the same distance. "
                    "Draw a complete, fully detailed, colourful picture of the description with its own materials, faces, "
                    "setting and lighting; do not show a grey depth map, a silhouette or a plain background.")
    POSE_PROMPT = ("Make a new picture of: {p}. The subject is in exactly the same pose as the figure in image 1: the "
                   "same body position, arms, legs, hands, head turn, framing and camera angle. Draw a complete, fully "
                   "detailed picture of the description, with its own clothes, face, setting and lighting; do not show "
                   "a mannequin, a plain grey background, a line drawing or a skeleton.")

    def _klein_pose_pass(self, kspec, args, prompt, width, height, n, seed, loras, for_ernie):
        """🦴 Follow a pose on the fast engine: FLUX.2 Klein draws each prompt in the pose of the pose picture (it reads
        the picture as image 1, like ✨ Edit with words). -> temporary picture files, one per image."""
        import mlx_engine
        import pictures
        from PIL import Image as _Im, ImageOps
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            src = ImageOps.exif_transpose(_Im.open(pictures.prepare(args["pose_image"]))).convert("RGB")
        except Exception:
            raise UserError("Couldn't open the pose picture.")
        src.thumbnail((1024, 1024))
        depth = args.get("pose_kind") == "depth"  # 🌊 follow the picture's depth (pose and layout)
        if depth and not _looks_grey(src):  # a photo: its depth map first
            import numpy as np
            d = (self._depth_of(src, args.get("depth_model")) * 255).round().astype(np.uint8)
            src = _Im.fromarray(d).convert("RGB")
        ref = tmp / f"pose_ref_{os.getpid()}.png"
        src.save(ref)
        if for_ernie:
            self.emit({"type": "status", "msg": ("🌊 Depth: FLUX.2 Klein lays the picture out on the depth map" if depth else
                                                 "🦴 Pose: FLUX.2 Klein draws the pose") + " first, then ERNIE redraws it…"})
        self._mlx_load(kspec, [l for l in (loras or []) if isinstance(l, dict) and l.get("name")], variant="edit")
        ksteps = int(kspec["defaults"]["steps"])
        files = []
        try:
            for i in range(n):
                if self.cancel_event.is_set():
                    raise Cancelled()
                p_i = prompt[i] if isinstance(prompt, list) else prompt
                out = tmp / f"pose_out_{os.getpid()}_{i}.png"
                self.emit({"type": "status", "msg": f"🦴 Drawing image {i + 1} of {n} in the pose (FLUX.2 Klein)…"})

                def on_event(ev, _i=i):
                    if ev.get("type") == "progress":
                        self.emit({"type": "progress", "image": _i + 1, "images": n, "step": ev["step"], "steps": ev["steps"]})
                    elif ev.get("type") == "preview":
                        self.emit({"type": "preview", "image": _i + 1, "src": ev["src"]})

                self.skip_event.clear()
                try:
                    self.mlx.request({"cmd": "generate", "prompt": (self.DEPTH_PROMPT if depth else self.POSE_PROMPT).format(p=(p_i or "a person").strip()),
                                      "negative_prompt": None, "width": width, "height": height, "steps": ksteps,
                                      "cfg": 1.0, "seed": (seed + i) % 2**32, "out": str(out), "preview": self.previews,
                                      "image_paths": [str(ref)]}, on_event=on_event, skip_event=self.skip_event)
                except mlx_engine.CancelledError:
                    if self.skip_event.is_set() and not self.cancel_event.is_set():
                        self.skip_event.clear()
                        break
                    raise
                files.append(str(out))
        finally:
            try:
                ref.unlink()
            except OSError:
                pass
        return files

    # ------------------------------------------------------------------------------------- MiniMax-H3-Image
    def _h3_python(self):
        """The fast engine's Python (it has MLX); installed the first time like the fast engine."""
        import mlx_engine
        if not mlx_engine.supported():
            raise UserError("MiniMax-H3-Image needs a Mac with Apple Silicon (M1 or newer).")
        if not mlx_engine.installed():
            try:
                mlx_engine.MlxEngine(self.emit, self.cancel_event).install()
            except mlx_engine.EngineError as e:
                raise UserError(str(e))
        return mlx_engine.PY

    def labs_platos(self, args):
        """🧪 Settings → Labs → Plato's Key test (labs_platos.py): a small prompt reader standing in for H3's 32B one."""
        import h3_engine
        import labs_platos
        import net
        py = self._h3_python()
        self.unload()
        net.set_online(True)  # the small reader's one-time download
        try:
            res = labs_platos.run(py, self.emit, self.cancel_event)
        except h3_engine.Cancelled:
            raise Cancelled()
        except (h3_engine.H3Error, RuntimeError, ValueError) as e:
            raise UserError(str(e))
        finally:
            net.set_online(False)
        from PIL import Image as _Im
        dst = paths.IMAGES_DIR / f"platos_key_test_{time.strftime('%Y%m%d_%H%M%S')}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(res["sheet"], dst)
        with _Im.open(dst) as im:
            w, h = im.size
        rec = self.library.add_image(str(dst), {"model": "labs:platos_key", "width": w, "height": h, "prompt": "Plato's Key test: 32B reader | 4B + Plato's Key | 4B + linear map",
                                                     "labs": res["report"]}, kind="labs")
        return rec

    def make_video(self, args):
        """🎬 Video tab: one MiniMax-H3 clip with sound (h3_video_engine.py), saved in the Library as a video record
        (its poster is the picture; settings.video / settings.audio are the clip and its sound)."""
        import h3_engine
        import h3_video_engine as hve
        import net
        import video_more
        prompt = (args.get("prompt") or "").strip()
        if not prompt:
            raise UserError("🎬 Video: describe the clip first (what happens, what it sounds like).")
        if (args.get("model") or "h3") in video_more.MODELS:  # 🎬 LTX or Wan (Macs with more memory)
            return self._make_video_more(args, prompt)
        width, height = int(args.get("width") or 480), int(args.get("height") or 480)
        seconds = float(args.get("seconds") or 5)
        seed = int(args["seed"]) if args.get("seed") not in (None, "", -1) else random.randint(0, 2**31 - 1)
        fast = args.get("quality") == "fast"  # ⚡ Fast draft (H3-Tiny) or 🎯 Best motion (the original model)
        quick3 = args.get("quality") == "fast3"  # ⚡ 3 steps: the original model with the 3-step adapter
        enlarge = bool(args.get("enlarge"))  # 🔍 every frame 2× after (Real-ESRGAN x2plus)
        steppe = enlarge and args.get("enlarge_how") == "steppe" and not args.get("continue")  # 🌾 or the latents, by Steppe-H3-Video
        refs = [r for r in (args.get("refs") or []) if r][:1]  # ⭐ Reference
        try:  # 🧬 RefMods: people / things as ready-made reference latents (<Subject 1>… in the words)
            import h3_refmod
            refmods = h3_refmod.check(args.get("refmods"))
        except ValueError as e:
            raise UserError(f"🎬 Video: {e}")
        if refmods and fast:
            raise UserError("🎬 Video: 🧬 RefMods need the full video model (🎯 Best motion or ⚡ 3 steps), not ⚡ Fast draft.")
        first = args.get("first") or None  # 🖼 Start from this picture
        last = args.get("last") or None  # 🏁 End on this picture
        cont = args.get("continue") or None  # ➕ continue this clip (its settings: latents, base video, audio, size)
        if cont:
            import mlx_engine as _me0
            if not isinstance(cont, dict) or not (cont.get("latents") or (_me0.PC and cont.get("video"))):
                raise UserError("🎬 Video: that clip can't be continued (it was made before ➕ Continue existed).")
            if cont.get("enlarge_how") == "steppe":
                raise UserError("🎬 Video: a clip enlarged with 🌾 Steppe can't be continued (it has no copy at its made "
                                "size): make it again with Real-ESRGAN enlarging, or without enlarging, to continue it.")
            width, height = int(cont.get("width") or width), int(cont.get("height") or height)
            cont = {"latents": cont.get("latents"), "video": cont.get("base_video") or cont.get("video"),
                    "audio": cont.get("audio"), "parts": int(cont.get("parts") or 1)}
        self._video_check = False
        vloras, speed_lora, lora_info = self._video_loras(args, fast=fast, quick3=quick3,
                                                          pictures=bool(refs or refmods or first or last or (args.get("continue") or {}).get("refs")
                                                                        or (args.get("continue") or {}).get("refmods")
                                                                        or (args.get("continue") or {}).get("first")))
        if not hve.licence_accepted():
            raise UserError(f"🎬 Video: accept the {hve.LICENCE_NAME} first (the card at the top of the Video tab).")
        if not h3_engine.ready():
            raise UserError("🎬 Video reads prompts with MiniMax-H3-Image's prompt reader: set up MiniMax-H3-Image first "
                            "(Create → choose MiniMax-H3-Image and make one picture), then come back.")
        py = self._h3_python()
        stage_names = {"text": "reading the prompt", "refs": "looking at your picture", "dit": "drawing the frames and the sound",
                       "vae": "turning it into video and sound", "enlarge": "enlarging every frame 2×"}
        t0 = time.time()

        last_logged = {"k": None}

        def on_event(ev):
            k = (ev.get("type"), ev.get("stage"), ev.get("step") if ev.get("type") != "download" else None)
            if ev.get("type") != "download" and k != last_logged["k"]:  # (the backend log shows where a clip is, too)
                last_logged["k"] = k
                print(f"[video] {ev.get('type')} {ev.get('stage') or ''} {ev.get('step') or ''}/{ev.get('steps') or ''} "
                      f"{time.strftime('%H:%M:%S')}", flush=True)
            if ev.get("type") == "download":
                tot = max(1, ev["total"])
                self.emit({"type": "progress", "image": 1, "images": 1, "step": int(ev["done"] / 1e6), "steps": int(tot / 1e6)})
                self.emit({"type": "status", "msg": f"🎬 Downloading the video model (one time): {ev['done'] / 1e9:.1f} of "
                                                    f"{tot / 1e9:.1f} GB"})
            elif ev.get("type") == "verify":
                self.emit({"type": "status", "msg": "🎬 Checking the full BF16 video model's download (a few minutes, once)…"})
            elif ev.get("type") == "convert":
                self.emit({"type": "progress", "image": 1, "images": 1, "step": int(ev["done"] / 2**20),
                           "steps": max(1, int(ev["total"] / 2**20))})
                self.emit({"type": "status", "msg": f"🎬 Making the video model's quicker 4-bit copy (one time, about half "
                                                    f"an hour): {ev['done'] / 2**30:.1f} of {ev['total'] / 2**30:.1f} GB"})
            elif ev.get("type") == "stage":
                self.emit({"type": "status", "msg": f"🎬 Video: {stage_names.get(ev['stage'], ev['stage'])}…"})
            elif ev.get("type") == "progress" and ev.get("stage") == "dit":
                self.emit({"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"]})
                left = ev.get("seconds", 0) * (ev["steps"] - ev["step"]) / 60
                self.emit({"type": "status", "msg": f"🎬 Video: step {ev['step']} of {ev['steps']} drawn"
                                                    + (f", about {round(left)} min to go" if left else "")})
            elif ev.get("type") == "progress" and ev.get("stage") == "vae":
                self.emit({"type": "status", "msg": f"🎬 Video: turning it into video ({ev['step']} of {ev['steps']})…"})
            elif ev.get("type") == "progress" and ev.get("stage") == "steppe":
                self.emit({"type": "status", "msg": f"🌾 Video: Steppe doubling the size ({ev['step']} of {ev['steps']})…"})
            elif ev.get("type") == "stage" and ev.get("stage") == "steppe_get":
                self.emit({"type": "status", "msg": "🌾 Getting Steppe-H3-Video (about 0.5 GB, first time only)…"})
            elif ev.get("type") == "progress" and ev.get("stage") == "enlarge":
                self.emit({"type": "status", "msg": f"🎬 Video: enlarging frame {ev['step']} of {ev['steps']}…"})

        self.unload()
        self.enhancer = None
        self.drop_helpers()
        try:
            import mlx_engine as _me
            if _me.PC:  # 🖥 Protoart Studio PC: MiniMax-H3 through diffusers' own pipeline on the NVIDIA card (pc_h3.py)
                import pc_h3
                decoder, precision = None, "bf16"
                net.set_online(True)
                try:
                    res = pc_h3.clip(prompt, width, height, seconds, seed, on_event, self.cancel_event, refs=refs,
                                     first=first, last=last, loras=vloras, fast=fast or quick3, refmods=refmods,
                                     cont=cont)
                finally:
                    net.set_online(False)
                if enlarge:  # 🔍 every frame 2× with Real-ESRGAN (h3_video_upscale.py, on the graphics card)
                    on_event({"type": "stage", "stage": "enlarge"})
                    work_dir = Path(res["dir"])
                    if not cont:
                        shutil.copyfile(work_dir / "video.mp4", work_dir / "video_base.mp4")
                        res["base"] = str(work_dir / "video_base.mp4")
                    hve._enlarge(sys.executable, work_dir, on_event, self.cancel_event)
            else:
                if fast:
                    import h3_tiny
                    if not (h3_tiny.ready() and hve.vae_ready()):
                        if net.strict:
                            raise UserError("🎬 ⚡ Fast draft isn't on this Mac yet: turn off Strict offline (Settings → "
                                            "Privacy) for the one-time download (about 18 GB, plus the decoders).")
                        net.set_online(True)
                        try:
                            hve.download(on_event, self.cancel_event, only_decoders=True)
                            h3_tiny.download(on_event, self.cancel_event)
                        finally:
                            net.set_online(False)
                    if not h3_tiny.four_path().exists():
                        self.emit({"type": "status", "msg": "🎬 Making ⚡ Fast draft's quicker 4-bit copy (one time)…"})
                        h3_tiny.make_four(py, on_event, self.cancel_event)
                elif not hve.ready():
                    if net.strict:
                        raise UserError("🎬 The video model isn't on this Mac yet: turn off Strict offline (Settings → "
                                        "Privacy) for the one-time download (about 29 GB).")
                    net.set_online(True)
                    try:
                        hve.download(on_event, self.cancel_event)
                    finally:
                        net.set_online(False)
                precision = hve.precision_for(str(args.get("h3_precision") or "4bit"), total_ram_gb())  # 🧱 / 🧱🧱
                if not fast and precision != str(args.get("h3_precision") or "4bit"):
                    self.emit({"type": "status", "msg": f"🎬 This Mac doesn't have the memory for that copy of the video "
                                                        f"model, so the {precision} one draws."})
                if not fast and precision == "bf16" and not hve.bf16_ready():
                    if net.strict:
                        raise UserError("🎬 🧱🧱 Full BF16 isn't on this Mac yet: turn off Strict offline (Settings → Privacy) "
                                        "for the one-time download (about 40 GB), or pick another quality.")
                    self.emit({"type": "status", "msg": "🎬 Downloading the full BF16 video model (one time, about 40 GB)…"})
                    net.set_online(True)
                    try:
                        hve.download_bf16(on_event, self.cancel_event)
                    finally:
                        net.set_online(False)
                dec_kind = str(args.get("h3_decoder") or "")  # ⚡ Sol-H3-VAE / ✨ CrispVAE for the last stage (16 GB+)
                decoder = None
                if dec_kind:
                    import h3_fast_vae
                    if dec_kind not in h3_fast_vae.DECODERS:
                        dec_kind = ""
                    elif total_ram_gb() < h3_fast_vae.MIN_RAM:
                        self.emit({"type": "status", "msg": f"🎬 The other video decoders need {h3_fast_vae.MIN_RAM} GB or "
                                                            "more: the usual decoder is used."})
                        dec_kind = ""
                if dec_kind:
                    if not h3_fast_vae.ready(dec_kind):
                        if net.strict:
                            raise UserError(f"🎬 {h3_fast_vae.DECODERS[dec_kind]['label']} isn't on this Mac yet: turn off "
                                            "Strict offline (Settings → Privacy) for the one-time download, or pick the usual decoder.")
                        self.emit({"type": "status", "msg": f"🎬 Downloading {h3_fast_vae.DECODERS[dec_kind]['label']} "
                                                            f"(one time, about {h3_fast_vae.DECODERS[dec_kind]['gb']} GB)…"})
                        net.set_online(True)
                        try:
                            h3_fast_vae.download(dec_kind, on_event, self.cancel_event)
                        except h3_fast_vae.DecoderError as e:
                            raise UserError(str(e))
                        except h3_engine.Cancelled:
                            raise
                        except Exception as e:  # noqa: BLE001
                            raise UserError(f"Couldn't download the video decoder ({str(e)[:200]}). Check the internet "
                                            "connection and try again: it carries on where it stopped.")
                        finally:
                            net.set_online(False)
                    decoder = h3_fast_vae.request(dec_kind)
                if not fast and precision == "4bit" and not hve.four_ready():
                    hve.make_four(py, on_event, self.cancel_event)
                if quick3 and not hve.fast3_ready():
                    if net.strict:
                        raise UserError("🎬 ⚡ 3 steps isn't on this Mac yet: turn off Strict offline (Settings → Privacy) "
                                        "for the one-time download (182 MB).")
                    self.emit({"type": "status", "msg": "🎬 Downloading the 3-step adapter (one time, 182 MB)…"})
                    net.set_online(True)
                    try:
                        hve.download_fast3(on_event, self.cancel_event)
                    finally:
                        net.set_online(False)
                res = hve.clip(py, prompt, width, height, seconds, seed, on_event, self.cancel_event,
                               refs=refs, first=first, fast=fast, enlarge="steppe" if steppe else enlarge, last=last, quick3=quick3, cont=cont,
                               loras=vloras, speed_lora=speed_lora, refmods=refmods,
                               precision="4bit" if fast else precision, decoder=decoder)
        except h3_engine.Cancelled:
            raise Cancelled()
        except (h3_engine.H3Error, hve.VideoError) as e:
            raise UserError(str(e))
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "TinyError":
                raise UserError(str(e))
            raise
        if self._video_check:  # an adult LoRA with a picture of someone: an explicit clip is deleted, not saved
            try:
                self._check_clip(res["video"])
            except Exception:
                shutil.rmtree(res["dir"], ignore_errors=True)
                raise
        day = paths.IMAGES_DIR / datetime.now().strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stem = f"{datetime.now().strftime('%H%M%S')}_{_slug(prompt)}_{seed}_video"
        dst = {k: day / f"{stem}{ext}" for k, ext in (("video", ".mp4"), ("audio", ".wav"), ("poster", ".png"))}
        for k, p in dst.items():
            shutil.move(res[k], p)
        keep = {}  # ➕ what a later part needs: the motion at the end (latents) and, when enlarged, the clip at its made size
        if os.path.exists(res.get("latents") or ""):
            keep["latents"] = day / f"{stem}.motion.npz"
            shutil.move(res["latents"], keep["latents"])
        if enlarge and os.path.exists(res.get("base") or ""):
            keep["base_video"] = day / f"{stem}.made.mp4"
            shutil.move(res["base"], keep["base_video"])
        shutil.rmtree(res["dir"], ignore_errors=True)
        secs = time.time() - t0
        print(f"[timing] 🎬 Video: {secs:.0f}s for {seconds:g} s at {width}x{height}, stages {res['timings']}", flush=True)
        out_w, out_h = (width * 2, height * 2) if enlarge else (width, height)
        settings = {"model": "h3_tiny_video" if fast else "h3_video", "prompt": prompt, "negative_prompt": "",
                    "width": out_w, "height": out_h, "made_width": width, "made_height": height,
                    "quality": "fast" if fast else "fast3" if quick3 else "best", "enlarge": enlarge, "refs": refs,
                    **({"enlarge_how": "steppe"} if steppe else {}),
                    "first": first, "last": last, "guards": res.get("guards") or [],
                    **({"refmods": refmods} if refmods else {}),
                    **({"decoder": decoder["kind"]} if decoder else {}),
                    **({"precision": precision} if not fast and precision != "4bit" else {}),
                    "steps": 6 if fast else hve.FAST3["steps"] if quick3 else hve.STEPS, "cfg": 1.0, "sampler": "flow", "seed": seed, "seconds": round(secs, 1),
                    "video": str(dst["video"]), "audio": str(dst["audio"]),
                    "clip_seconds": round(res["timings"]["frames"] / 24, 1) if cont and res["timings"].get("frames") else seconds,
                    "part_seconds": seconds, "parts": (cont["parts"] + 1) if cont else 1, "fps": 24,
                    **{k: str(v) for k, v in keep.items()},
                    "frames": res["timings"].get("frames"), "stages": res["timings"],
                    **({"loras": lora_info} if lora_info else {}),
                    **({"pc_continue": True} if _me.PC else {}),
                    "licence": "Powered by MiniMax H3 (MiniMax H3 Community License)"}
        return self.library.add_image(str(dst["poster"]), settings, kind="video")

    def _make_video_more(self, args, prompt):
        """🎬 One LTX or Wan clip (video_more.py), saved in the Library like a MiniMax H3 clip."""
        import net
        import video_more as vm
        mid = args["model"]
        m = vm.MODELS[mid]
        ram = vm.ram_gb()
        import platform_info
        if platform_info.IS_PC:  # 🖥 LTX-2.3 / LTX-2.5 / Wan 2.2 on the NVIDIA card (pc_video.py): 32 / 64 GB or more
            import pc_video
            if mid not in pc_video.PC_MODELS:
                raise UserError(f"🎬 {m['label']} isn't on Protoart Studio PC: pick LTX-2.3, LTX-2.5 or Wan 2.2.")
            m = dict(m, min_ram_gb=pc_video.PC_MODELS[mid].get("min_ram_gb", 32))
        if ram < m["min_ram_gb"]:
            raise UserError(f"🎬 {m['label']} needs a Mac with {m['min_ram_gb']} GB of memory or more; this one has "
                            f"{ram:.0f} GB. MiniMax H3 runs on this Mac.")
        if not vm.licence_accepted(mid):
            raise UserError(f"🎬 Accept the {vm.LTX_LICENCE['name']} first (the card above the Video form).")
        if args.get("refs") or args.get("refmods") or args.get("continue"):
            raise UserError(f"🎬 {m['label']} doesn't take ⭐ Reference pictures, 🧬 RefMods or ➕ Continue (those are "
                            f"MiniMax H3's): take them off, or switch to MiniMax H3.")
        if vm.needs_ffmpeg(mid) and not vm.ffmpeg():
            raise UserError("🎬 LTX writes its clip with ffmpeg, which isn't on this Mac. Install it with Homebrew "
                            "(brew install ffmpeg), or pick your ffmpeg file in the Video tab, then try again.")
        width, height = vm.fit_size(mid, int(args.get("width") or m["sizes"][0][0]), int(args.get("height") or m["sizes"][0][1]))
        seconds = float(args.get("seconds") or 5)
        seed = int(args["seed"]) if args.get("seed") not in (None, "", -1) else random.randint(0, 2**31 - 1)
        quality = "best" if args.get("quality") == "best" else "fast"
        first, last = args.get("first") or None, args.get("last") or None
        t0 = time.time()

        def on_event(ev):
            if ev.get("type") == "download":
                tot = max(1, ev["total"])
                self.emit({"type": "progress", "image": 1, "images": 1, "step": int(ev["done"] / 1e6), "steps": int(tot / 1e6)})
                self.emit({"type": "status", "msg": f"🎬 Downloading {m['label'].split(' · ')[0]} (one time): "
                                                    f"{ev['done'] / 1e9:.1f} of {tot / 1e9:.1f} GB"})
            elif ev.get("type") == "stage" and ev.get("stage") == "install":
                self.emit({"type": "status", "msg": f"🎬 Installing the {vm.ENGINES[ev['engine']]['name']} video engine "
                                                    "(one time, a few minutes)…"})
            elif ev.get("type") == "phase":
                self.emit({"type": "status", "msg": f"🎬 {m['label'].split(' · ')[0]}: {ev['label']}…"})
            elif ev.get("type") == "step":
                self.emit({"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"]})
                self.emit({"type": "status", "msg": f"🎬 {m['label'].split(' · ')[0]}: step {ev['step']} of {ev['steps']}"})

        self.unload()
        self.enhancer = None
        self.drop_helpers()
        work = paths.HOME / "tmp" / f"video_more_{int(t0)}"
        try:
            if not vm.ready(mid):
                if net.strict:
                    raise UserError(f"🎬 {m['label']} isn't on this Mac yet: turn off Strict offline (Settings → Privacy) "
                                    f"for the one-time setup (about {m['download_gb']} GB).")
                net.set_online(True)
                try:
                    vm.install(m["engine"], on_event, self.cancel_event)
                    vm.download(mid, on_event, self.cancel_event)
                finally:
                    net.set_online(False)
            if platform_info.IS_PC:
                import pc_video
                net.set_online(True)
                try:
                    res = pc_video.clip(mid, prompt, width, height, seconds, seed, work, on_event, self.cancel_event,
                                        quality, first, last)
                finally:
                    net.set_online(False)
            else:
                res = vm.clip(mid, prompt, width, height, seconds, seed, work, on_event, self.cancel_event, quality, first, last)
        except vm.Cancelled:
            shutil.rmtree(work, ignore_errors=True)
            raise Cancelled()
        except vm.VideoError as e:
            shutil.rmtree(work, ignore_errors=True)
            raise UserError(f"🎬 {e}")
        day = paths.IMAGES_DIR / datetime.now().strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stem = f"{datetime.now().strftime('%H%M%S')}_{_slug(prompt)}_{seed}_video"
        dst_video, dst_poster, dst_audio = day / f"{stem}.mp4", day / f"{stem}.png", day / f"{stem}.wav"
        shutil.move(res["video"], dst_video)
        vm.poster(dst_video, dst_poster)
        if res.get("audio_wav") and os.path.exists(res["audio_wav"]):  # (🖥 the PC's clip comes with its sound as a .wav)
            shutil.move(res["audio_wav"], dst_audio)
            audio = str(dst_audio)
        else:
            audio = vm.split_audio(dst_video, dst_audio) if m["audio"] else None
        shutil.rmtree(work, ignore_errors=True)
        secs = time.time() - t0
        print(f"[timing] 🎬 {mid}: {secs:.0f}s for {seconds:g} s at {res['width']}x{res['height']}", flush=True)
        lic = m["licence"]
        settings = {"model": mid, "video_model": m["label"], "prompt": prompt, "negative_prompt": "",
                    "width": res["width"], "height": res["height"], "made_width": res["width"], "made_height": res["height"],
                    "quality": quality, "first": first, "last": last, "seed": seed, "seconds": round(secs, 1),
                    "video": str(dst_video), **({"audio": audio} if audio else {}),
                    "clip_seconds": round(res["frames"] / vm.FPS, 1), "part_seconds": seconds, "parts": 1, "fps": vm.FPS,
                    "frames": res["frames"], "cfg": 1.0, "sampler": "flow",
                    "licence": f"{m['label'].split(' · ')[0]} ({lic['name']}); run with {vm.ENGINES[m['engine']]['code']}"}
        return self.library.add_image(str(dst_poster), settings, kind="video")

    def _depth_of(self, image, model=None):
        """🌊 The picture's depth (Depth Anything V2; near = 1) as float32 H × W, 0..1."""
        import numpy as np
        import controlnet as cnet
        if cnet.depth_size(model or "small") == "small":  # ⚡ Fast vision (fastforks): the same Depth Anything V2 Small
            import fastvision
            if fastvision.usable(fastvision.DEPTH_ID):
                self.emit({"type": "status", "msg": "🌊 Reading the picture's depth (⚡ fast vision)…"})
                d = fastvision.depth(image)
                if d is not None:
                    return d
        est = self._get_depth_estimator(cnet.depth_size(model or "small"))
        self.emit({"type": "status", "msg": "🌊 Reading the picture's depth…"})
        d = est(image.convert("RGB"))["depth"].convert("L").resize(image.size)
        return np.asarray(d, np.float32) / 255.0

    def mockup_depth(self, args):
        """🌀 Mockup's Wrap by depth: the product picture's depth (near = white) saved once as a small grey PNG beside
        the app's working files; the same picture asks again -> the same file. -> {depth: path}"""
        import hashlib
        from PIL import Image
        src, image = self._source_picture({"image_id": args.get("image_id"), "path": args.get("path")})
        p = str(src.get("path") or args.get("path") or "")
        try:
            stamp = os.path.getmtime(p)
        except OSError:
            stamp = 0
        key = hashlib.sha1(f"{p}|{stamp}|{args.get('depth_model') or 'small'}".encode()).hexdigest()[:16]
        out = paths.HOME / "tmp" / f"wrap_depth_{key}.png"
        if out.exists():
            return {"depth": str(out)}
        out.parent.mkdir(parents=True, exist_ok=True)
        d = self._depth_of(image.convert("RGB"), args.get("depth_model"))
        Image.fromarray((d * 255).clip(0, 255).astype("uint8")).save(out)
        return {"depth": str(out)}

    def depth_mask(self, args):
        """🎯 Near / far (Chain): the near part (the subject) or the far part (the background) of the picture, picked by
        its depth, as a mask for the next step. -> {path, mask (PNG data URL, white = picked), found, threshold}."""
        import base64
        import io
        from PIL import Image
        from postprocess import depth_fx as dfx
        src, image = self._source_picture({"image_id": args.get("image_id"), "path": args.get("path")})
        image = image.convert("RGB")
        d = self._depth_of(image, args.get("depth_model"))
        thr = args.get("threshold")
        thr = dfx.auto_threshold(d) if thr in (None, "", "auto") else float(thr)
        keep = "far" if args.get("keep") == "far" else "near"
        m = dfx.mask(d, keep, thr, float(args.get("softness", 0.05)))
        buf = io.BytesIO()
        Image.fromarray(m).save(buf, "PNG")
        return {"path": src["path"], "mask": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                "found": bool((m > 127).any()), "threshold": round(thr, 3), "keep": keep}

    def depth_3d(self, args):
        """🧊 The picture in 3D from its depth (postprocess/depth3d.py). Without `save`: the grid for the app's viewer
        {w, h, z (float32, base64), rgb (uint8, base64)}; with save "glb" / "ply": that 3D file in the images folder's
        3D folder -> {file}. The depth is kept for the same picture and depth model, so saving after looking is quick."""
        import base64
        import numpy as np
        from postprocess import depth3d
        src, image = self._source_picture({"image_id": args.get("image_id"), "path": args.get("path")})
        image = image.convert("RGB")
        src = src.get("path") if isinstance(src, dict) else src
        key = (str(src), args.get("depth_model") or "small", image.size)
        cached = getattr(self, "_depth3d", None)
        if cached and cached[0] == key:
            d = cached[1]
        else:
            d = self._depth_of(image, args.get("depth_model"))
            self._depth3d = (key, d)
        gw, gh, z, rgb = depth3d.grid(image, d, args.get("detail") or "balanced")
        save = args.get("save")
        if save in ("glb", "ply"):
            out = paths.IMAGES_DIR / "3D"
            out.mkdir(parents=True, exist_ok=True)
            stem = (Path(str(src)).stem if src else "picture")[:60] or "picture"
            path = out / f"{stem}_depth3d.{save}"
            n = 2
            while path.exists():
                path = out / f"{stem}_depth3d~{n}.{save}"
                n += 1
            push = max(0.05, min(1.5, float(args.get("push") or 0.35)))
            if save == "glb":
                depth3d.write_glb(path, z, rgb, push, float(args.get("tear", 0.06) or 0))
            else:
                depth3d.write_ply(path, z, rgb, push)
            return {"file": str(path)}
        return {"w": gw, "h": gh, "z": base64.b64encode(np.ascontiguousarray(z, np.float32).tobytes()).decode(),
                "rgb": base64.b64encode(np.ascontiguousarray(rgb, np.uint8).tobytes()).decode()}

    def depth_video(self, args):
        """🎬 3D camera move: a few seconds of slow push-in / pull-back / orbit / rise from one picture and its depth
        (nearer things move more), saved to the Library as a video (no sound)."""
        import cv2
        import numpy as np
        from postprocess import depth_fx as dfx
        src, image = self._source_picture({"image_id": args.get("image_id"), "path": args.get("path")})
        image = image.convert("RGB")
        if max(image.size) > 1920:
            k = 1920 / max(image.size)
            image = image.resize((int(image.width * k) // 2 * 2, int(image.height * k) // 2 * 2))
        elif image.width % 2 or image.height % 2:
            image = image.crop((0, 0, image.width // 2 * 2, image.height // 2 * 2))
        motion = args.get("motion") if args.get("motion") in dfx.MOTIONS else "push"
        seconds = max(1.0, min(15.0, float(args.get("seconds") or 4)))
        amount = max(0.0, min(1.0, float(args.get("amount", 0.5))))
        d = self._depth_of(image, args.get("depth_model"))
        started = time.time()
        day = paths.IMAGES_DIR / datetime.now().strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stem = f"{datetime.now().strftime('%H%M%S')}_camera_{motion}_video"
        dst, poster = day / f"{stem}.mp4", day / f"{stem}.png"
        import faceswap_video as fv
        vw = fv.open_writer(dst, 24, image.size)
        n = int(round(seconds * 24))
        try:
            for i, fr in enumerate(dfx.camera_frames(np.asarray(image), d, motion, seconds, amount)):
                if self.cancel_event.is_set():
                    raise Cancelled()
                vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
                if i % 12 == 0:
                    self.emit({"type": "progress", "image": 1, "images": 1, "step": i, "steps": n})
                    self.emit({"type": "status", "msg": f"🎬 3D camera move: frame {i + 1} of {n}…"})
        except BaseException:
            vw.release()
            dst.unlink(missing_ok=True)
            raise
        vw.release()
        image.save(poster)
        settings = {"prompt": f"3D camera move ({motion})", "model": "depth_anything_v2", "negative_prompt": "", "seed": 0,
                    "width": image.width, "height": image.height, "video": str(dst), "fps": 24, "frames": n,
                    "clip_seconds": round(seconds, 1), "seconds": round(time.time() - started, 1),
                    "camera_move": {"motion": motion, "amount": amount, "from": os.path.basename(str(src.get("path") or args.get("path") or ""))}}
        rec = self.library.add_image(str(poster), settings, kind="video",
                                     parent_id=int(args["image_id"]) if args.get("image_id") is not None else None)
        self.emit({"type": "image", "record": rec})
        return rec

    VIDEO_UPSCALE_MAX_FRAMES = {"seedvr2": 720, "seedvr2_7b": 720}  # (SeedVR2: minutes a frame on small Macs)

    def video_upscale(self, args):
        """🔍 A video made bigger: every frame through 🌱 SeedVR2 (3B, or 7B on 32 GB+ Macs; real detail made up, one
        seed for all frames so still parts stay put; minutes a frame on an 8 GB Mac) or a Real-ESRGAN upscaler (fast,
        sharpens what's there), the sound kept, saved to the Library as a new video."""
        import cv2
        import shutil
        import tempfile
        import faceswap_video as fv
        import mlx_engine
        import net
        from PIL import Image
        src = str(args.get("video") or "")
        if not src or not os.path.exists(src):
            raise UserError("Pick the video to make bigger first.")
        how = str(args.get("upscaler") or "seedvr2")
        factor = float(args.get("factor") or 2)
        info = fv.probe(src)
        n_frames = info["frames"] or int(info["seconds"] * info["fps"])
        seed_kind = how in ("seedvr2", "seedvr2_7b")
        if seed_kind and n_frames > self.VIDEO_UPSCALE_MAX_FRAMES[how]:
            raise UserError(f"That clip has {n_frames} frames: SeedVR2 takes up to {self.VIDEO_UPSCALE_MAX_FRAMES[how]} at a "
                            "time (about 30 seconds at 24 fps). Trim it first, or use a Real-ESRGAN upscaler.")
        if how == "seedvr2_7b" and 0 < total_ram_gb() < 32:
            raise UserError("SeedVR2 7B needs a Mac with 32 GB or more: pick SeedVR2 3B.")
        tmp = Path(tempfile.mkdtemp(prefix="vidup_", dir=str(paths.HOME / "tmp") if (paths.HOME / "tmp").is_dir() else None))
        started = time.time()
        try:
            frames_dir, out_dir = tmp / "in", tmp / "out"
            frames_dir.mkdir()
            cap = cv2.VideoCapture(src)
            k = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if bgr.shape[1] % 2 or bgr.shape[0] % 2:
                    bgr = bgr[: bgr.shape[0] // 2 * 2, : bgr.shape[1] // 2 * 2]
                cv2.imwrite(str(frames_dir / f"{k:05d}.png"), bgr)
                k += 1
            cap.release()
            if not k:
                raise UserError(f"Couldn't read any frames from {os.path.basename(src)}.")
            self.unload()
            self.loaded_key = None
            if self.mlx is None:
                self.mlx = mlx_engine.MlxEngine(self.emit, self.cancel_event, self.pause_event)
            self.mlx.install()
            if seed_kind:
                self.emit({"type": "status", "msg": f"🌱 SeedVR2: {k} frames to do…"})
                try:
                    self.mlx.request({"cmd": "seedvr2_frames", "frames_dir": str(frames_dir), "out_dir": str(out_dir),
                                      "factor": factor, "size": "7b" if how == "seedvr2_7b" else "3b",
                                      "seed": int(args.get("seed") or 42), "allow_download": net.is_online()},
                                     on_event=lambda ev: ev.get("type") in ("status", "progress") and self.emit(
                                         ev if ev.get("type") == "status" else {"type": "progress", "image": 1, "images": 1,
                                                                                "step": ev["step"], "steps": ev["steps"]}),
                                     finish=("done",))
                except mlx_engine.CancelledError:
                    raise Cancelled()
                except mlx_engine.EngineError as e:
                    raise UserError(f"SeedVR2 didn't finish: {e}")
                finally:
                    self.mlx.stop()
            else:  # a Real-ESRGAN upscaler, frame by frame (h3_video_upscale.py, in the fast engine's Python)
                import h3_video_engine as hve
                (tmp / "video.mp4").unlink(missing_ok=True)
                shutil.copyfile(src, tmp / "video.mp4")
                hve.UPSCALER_RUN(mlx_engine.PY, tmp, factor, how, lambda ev: self.emit(
                    {"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"]}), self.cancel_event)
                big = next(iter(tmp.glob(f"video_{factor:g}x*.mp4")), None)
                if big is None:
                    raise UserError("The upscaler didn't write the bigger video.")
                cap = cv2.VideoCapture(str(big))
                out_dir.mkdir()
                j = 0
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    cv2.imwrite(str(out_dir / f"{j:05d}.png"), bgr)
                    j += 1
                cap.release()
            outs = sorted(out_dir.glob("*.png"))
            if not outs:
                raise UserError("No frames came back.")
            first = cv2.imread(str(outs[0]))
            size = (first.shape[1] // 2 * 2, first.shape[0] // 2 * 2)
            day = paths.IMAGES_DIR / datetime.now().strftime("%Y-%m-%d")
            day.mkdir(parents=True, exist_ok=True)
            stem = f"{datetime.now().strftime('%H%M%S')}_{Path(src).stem[:40]}_{factor:g}x_video"
            dst, poster, wav = day / f"{stem}.mp4", day / f"{stem}.png", day / f"{stem}.wav"
            vw = fv.open_writer(dst, info["fps"], size)
            try:
                for f in outs:
                    bgr = cv2.imread(str(f))
                    if (bgr.shape[1], bgr.shape[0]) != size:
                        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_LANCZOS4)
                    vw.write(bgr)
            finally:
                vw.release()
            Image.open(outs[0]).convert("RGB").save(poster)
            has_sound = fv.extract_audio(src, wav)
            label = {"seedvr2": "SeedVR2 3B", "seedvr2_7b": "SeedVR2 7B"}.get(how, how)
            settings = {"prompt": f"🔍 {os.path.basename(src)} {factor:g}× bigger ({label})", "model": label, "negative_prompt": "",
                        "seed": int(args.get("seed") or 42) if seed_kind else 0, "width": size[0], "height": size[1],
                        "video": str(dst), "fps": info["fps"], "frames": len(outs), "clip_seconds": round(len(outs) / info["fps"], 1),
                        "seconds": round(time.time() - started, 1), **({"audio": str(wav)} if has_sound else {}),
                        "video_upscale": {"from": src, "factor": factor, "upscaler": how}}
            rec = self.library.add_image(str(poster), settings, kind="video")
            self.emit({"type": "image", "record": rec})
            print(f"[timing] 🔍 video {factor:g}x with {label}: {len(outs)} frames in {time.time() - started:.0f}s", flush=True)
            return rec
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _check_clip(self, video, every_s=1.0):
        """🎬 A clip made with an adult LoRA from a picture of someone: a frame every second is checked as a swapped
        picture is (_swap_safeguard); an explicit one stops it (UserError: the clip isn't saved)."""
        import cv2
        from PIL import Image
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        step, i = max(1, int(round(fps * every_s))), 0
        self.emit({"type": "status", "msg": "🎬 Video: checking the clip (an adult LoRA with your picture)…"})
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if i % step == 0:
                    self._swap_safeguard(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), "Video")
                i += 1
        finally:
            cap.release()

    def _video_loras(self, args, fast=False, quick3=False, pictures=False):
        """🎚 Video's own LoRAs (args["loras"]: [{name, weight}], type MiniMax-H3). -> (extra [(file, strength)],
        speed-up LoRA file or None, [{name, weight, speed}] for the clip's settings). An adult LoRA with a picture
        (pictures=True) sets self._video_check: the finished clip is checked, and an explicit one isn't saved."""
        import video_loras as vl
        asked = [r for r in (args.get("loras") or []) if r and r.get("name")]
        if not asked:
            return [], None, []
        if fast:
            raise UserError("🎬 ⚡ Fast draft can't use LoRAs (it's a different, smaller model): pick 🎯 Best motion, "
                            "or take the LoRAs off.")
        rows = {r["name"]: r for r in lora_scan.all_loras(paths.LORAS_DIR)}
        marks = nsfw_words.load_marks()["loras"]
        extra, speed, info = [], None, []
        for r in asked:
            row = rows.get(r["name"])
            if row is None or row["family"] != "h3" or not row["file"].endswith(".safetensors"):
                raise UserError(f"🎬 LoRA '{r['name']}' wasn't made for MiniMax-H3 (if it was, set its type to MiniMax-H3 "
                                f"in Models → Fix a type).")
            if pictures and vl.is_adult(row, marks):
                self._video_check = True  # with a picture: the finished clip is checked like a face swap (below)
            try:
                file, layers = vl.ready(row["file"], paths.HOME / "cache" / "loras-h3")
            except Exception as e:  # noqa: BLE001
                raise UserError(f"🎬 Couldn't read the LoRA '{r['name']}': {e}")
            if not layers:
                raise UserError(f"🎬 '{r['name']}' has no layers the video model can use (it may be written for another "
                                f"program's names).")
            weight = max(-10.0, min(10.0, float(r.get("weight", 1.0))))
            if vl.is_speed(r["name"]) and r.get("speed", True):
                if speed is not None:
                    raise UserError("🎬 Only one speed-up (turbo) LoRA at a time: take one off.")
                if quick3:
                    raise UserError("🎬 ⚡ 3 steps has its own speed-up: pick 🎯 Best motion to use your turbo LoRA "
                                    "instead.")
                speed = file
                info.append({"name": r["name"], "weight": 1.0, "speed": True})
                continue
            if len(extra) >= vl.MAX_EXTRA:
                raise UserError(f"🎬 Up to {vl.MAX_EXTRA} LoRAs at a time (plus a speed-up one).")
            extra.append([file, weight])
            info.append({"name": r["name"], "weight": weight})
        return extra, speed, info

    def _h3_prepare(self, spec):
        """Download (resumable) and make the 4-bit copy, once. Asks for nothing: the licence must be accepted first."""
        import h3_engine
        import net
        if h3_engine.ready():
            return
        if not h3_engine.licence_accepted():
            raise UserError(f"MiniMax-H3-Image: accept its licence first (the card in Create, under the model). It may "
                            f"not be used in {h3_engine.EXCLUDED}.")
        py = self._h3_python()

        def on_event(ev):
            if ev.get("type") == "download":
                tot = max(1, ev["total"])
                self.emit({"type": "progress", "image": 1, "images": 1, "step": int(ev["done"] / 1e6),
                           "steps": int(tot / 1e6)})
                self.emit({"type": "status", "msg": f"Downloading MiniMax-H3-Image (one time): {ev['done'] / 1e9:.1f} of "
                                                    f"{tot / 1e9:.1f} GB"})
            elif ev.get("type") == "convert":
                part = ev["part"] - 1 + ev["done"] / max(1, ev["total"])
                self.emit({"type": "progress", "image": 1, "images": 1, "step": int(part * 500), "steps": 1000})
                self.emit({"type": "status", "msg": f"Making MiniMax-H3-Image's 4-bit copy (one time, about half an "
                                                    f"hour): part {ev['part']} of 2, {ev['done'] / 2**30:.1f} of "
                                                    f"{ev['total'] / 2**30:.1f} GB"})

        try:
            if not net.is_online() and h3_engine.status()["download_gb"] > 0:
                if net.strict:
                    raise UserError("MiniMax-H3-Image isn't on this Mac yet: turn off Strict offline (Settings → Privacy) "
                                    "for the one-time download.")
            net.set_online(True)
            try:
                h3_engine.download(on_event, self.cancel_event)
            finally:
                net.set_online(False)
            h3_engine.make_four(py, on_event, self.cancel_event)
        except h3_engine.Cancelled:
            raise Cancelled()
        except h3_engine.H3Error as e:
            raise UserError(str(e))

    def _h3_get_bf16(self):
        """🧱🧱 Full BF16: MiniMax-H3-Image's original BF16 DiT and prompt reader (about 92 GB), downloaded once
        (resumable, pinned, checked by size). The 4-bit copy and the 8-bit files are kept."""
        import h3_engine
        import net
        if h3_engine.bf16_downloaded():
            return

        def on_event(ev):
            if ev.get("type") == "download":
                tot = max(1, ev["total"])
                self.emit({"type": "progress", "image": 1, "images": 1, "step": int(ev["done"] / 1e6), "steps": int(tot / 1e6)})
                self.emit({"type": "status", "msg": f"Downloading MiniMax-H3-Image's full BF16 files (one time): "
                                                    f"{ev['done'] / 1e9:.1f} of {tot / 1e9:.1f} GB"})

        if not net.is_online() and net.strict:
            raise UserError("🧱🧱 Full BF16 isn't on this Mac yet: turn off Strict offline (Settings → Privacy) for the "
                            "one-time download (about 92 GB), or switch Full BF16 off.")
        net.set_online(True)
        try:
            h3_engine.download(on_event, self.cancel_event, precision="bf16")
        except h3_engine.Cancelled:
            raise Cancelled()
        except h3_engine.H3Error as e:
            raise UserError(str(e))
        finally:
            net.set_online(False)

    def _family_loras(self, args, family, type_name):
        """[(file, strength)] for the LoRAs in args, all checked to be of this model family (.safetensors)."""
        out = []
        if args.get("loras"):
            available = {l["name"]: l for l in lora_scan.all_loras(paths.LORAS_DIR)}
            for r in args["loras"]:
                info = available.get(r.get("name"))
                if info is None:  # (renamed since it was picked: the file it became, when that's clear)
                    new = renamed_lora(r.get("name"), available, family)
                    if new is None:
                        raise UserError(missing_lora_text(str(r.get("name")), list(available)))
                    self.emit({"type": "status", "msg": f"LoRA '{r.get('name')}' is now called '{new}': using that"})
                    info = available[new]
                if info["family"] != family or not info["file"].endswith(".safetensors"):
                    raise UserError(f"LoRA '{r.get('name')}' wasn't made for this model (if it was, set its type to "
                                    f"{type_name} in Models → Fix a type).")
                out.append([info["file"], float(r.get("weight", 1.0))])
        return out

    def _h3_edit_loras(self, args):
        """[(file, strength)] of the MiniMax-H3 LoRAs in args["loras"] (an H3 edit's): LoRAs of another type (chosen
        for a Klein edit before) are skipped, not an error."""
        out = []
        if args.get("loras"):
            available = {l["name"]: l for l in lora_scan.all_loras(paths.LORAS_DIR)}
            for r in args["loras"]:
                info = available.get((r or {}).get("name"))
                if info and info["family"] == "h3" and info["file"].endswith(".safetensors"):
                    f = info["file"]
                    try:  # layers named another way (ComfyUI's lora_down / lora_up, "transformer.") read through a renamed copy
                        import video_loras
                        f, layers = video_loras.ready(f, paths.HOME / "cache" / "loras-h3")
                        if not layers:
                            raise UserError(f"LoRA '{r.get('name')}' has no layers MiniMax-H3 can use.")
                    except UserError:
                        raise
                    except Exception as e:  # noqa: BLE001  (unreadable header: use the file as it is)
                        print(f"[h3] LoRA {info['file']}: kept as it is ({e})", flush=True)
                    out.append([f, float(r.get("weight", 1.0))])
        return out

    @staticmethod
    def _h3_steps(args, width=None, height=None):
        """⚡ MiniMax-H3-Image's speed: "fast" 2 steps, "balanced" 4 (both with the few-step LoRA), else the usual 6.
        The LoRA is made for big pictures (2048-4096 px): drawn smaller it comes out speckled, so there it's always 6."""
        if width and height and width * height < 2048 * 2048 * 0.8:
            return 6
        # balanced: 4 (the LoRA's own page suggests 3-4 steps when 2 drift; 3 still speckled flat areas)
        return {"fast": 2, "balanced": 4}.get(str((args or {}).get("h3_speed") or ""), 6)

    @staticmethod
    def _is_fast_lora(name):
        """The ⚡ few-step LoRA itself (pDMD), however it got into your LoRA list: the app adds it only for Draft / Balanced."""
        return "pdmd" in os.path.basename(str(name or "")).lower()

    def _h3_fast_lora(self):
        """The few-step LoRA's file, downloaded once (~2 GB) when it isn't here yet."""
        import h3_engine
        import net
        have = h3_engine.fast_lora()
        if have:
            return have
        if net.strict:
            raise UserError("⚡ Fast needs a one-time download (~2 GB), and Strict offline mode is on. Turn it off in "
                            "Settings → Privacy, or pick ★ Best quality.")
        self.emit({"type": "status", "msg": f"MiniMax-H3-Image ⚡: downloading the few-step LoRA (~{h3_engine.FAST_GB:.0f} GB, first time only)…"})
        net.set_online(True)
        try:
            return h3_engine.fast_lora(download=True)
        except Exception as e:
            raise UserError(f"Couldn't download the ⚡ Fast LoRA ({e}). Check the internet connection, or pick ★ Best quality.")
        finally:
            net.set_online(False)

    @staticmethod
    def _h3_ref_sides(refs, width, height, first=None, extra=512):
        """The short side each reference picture goes in at. Drawing at 8 MP or more (16 MP is what MiniMax-H3 is made
        for), MiniMax's own speed-up: the person (Picture 1) at about 2 MP and each outfit, product or background
        picture at about 1 MP; the result stays at the full size and it draws about twice as fast. Smaller pictures:
        Picture 1 at the size drawn and the extras at `extra`."""
        import h3_engine
        if width * height >= 8e6:
            return [h3_engine.mp_side(r, 2.0 if i == 0 else 1.0) for i, r in enumerate(refs)]
        return [first or min(width, height)] + [extra] * (len(refs) - 1)

    def _h3_picture(self, prompt, out, width, height, seed, refs=(), image=1, images=1, extra_steps=0, ref_sides=None,
                    loras=None, steps=6, sampler="euler"):
        """One MiniMax-H3-Image picture into out, with one progress bar for its stages. -> timings"""
        import h3_engine
        py = self._h3_python()
        # the bar counts only the 6 drawing steps: reading the prompt and pictures takes seconds to minutes and
        # finishing the picture under a minute, so counting them as steps made the time left read ~3 min at first
        # (a quick stage measured as one step) and then jump to the real ~20 min (1.6.27)
        # the few-step LoRA is never one of yours: in your LoRA list as well it ran twice (double strength: a coarse
        # dotted texture) on ⚡ Draft and spoiled ★ Best's 6 steps (1.6.31)
        mine = [l for l in (loras or []) if not self._is_fast_lora(l[0] if isinstance(l, (list, tuple)) else l)]
        if len(mine) < len(loras or []):
            self.emit({"type": "status", "msg": "MiniMax-H3-Image: the ⚡ few-step LoRA in your LoRA list is left out "
                       "(the ⚡ Speed setting adds it by itself for Draft and Balanced)"})
        loras = mine
        if steps < 6:  # ⚡ Draft / Balanced: the few-step LoRA joins your LoRAs at full strength (its page: keep it at 1.0)
            loras = list(loras) + [(self._h3_fast_lora(), 1.0)]
        total = steps + extra_steps
        names = {"text": "reading the prompt", "refs": "reading the pictures", "dit": "drawing",
                 "vae": "finishing the picture"}

        def on_event(ev):
            if ev.get("type") == "stage":
                self.emit({"type": "status", "msg": f"MiniMax-H3-Image ({image} of {images}): {names[ev['stage']]}…"})
            elif ev.get("type") == "progress" and ev.get("stage") == "dit":
                self.emit({"type": "progress", "image": image, "images": images,
                           "step": min(steps, ev["step"]), "steps": total})
            elif ev.get("type") == "preview":
                self.emit({"type": "preview", "image": image, "src": ev["src"]})
            elif ev.get("type") == "status":
                self.emit(ev)

        ram = total_ram_gb()
        full = bool(getattr(self, "h3_full", False)) and ram >= 32
        if getattr(self, "h3_bf16", False) and ram >= h3_engine.BF16_MIN_RAM:  # 🧱🧱 the original BF16 weights
            self._h3_get_bf16()
            full = "bf16"
        try:
            return h3_engine.picture(py, prompt, out, width, height, seed, refs, on_event, self.cancel_event, ref_sides,
                                     loras=loras, steps=steps, preview=getattr(self, "previews", False), sampler=sampler,
                                     full=full)
        except h3_engine.Cancelled:
            raise Cancelled()
        except h3_engine.H3Error as e:
            raise UserError(str(e))

    def _generate_h3(self, args, model_id, spec, prompt, width, height, n, seed, original_prompt, force=False):
        """MiniMax-H3-Image (Create; with a start picture it edits it: "Edit <Picture 1>. …")."""
        import h3_engine
        import pictures
        from PIL import Image
        h3_loras = self._family_loras(args, "h3", "MiniMax-H3")  # your MiniMax-H3 LoRAs, beside its weights
        if not h3_engine.licence_accepted():
            raise UserError("MiniMax-H3-Image: accept its licence first (the card under the model in Create).")
        width, height = max(256, int(width) // 32 * 32), max(256, int(height) // 32 * 32)
        self.unload()  # only one big model at a time (it needs under 2 GB itself, but the others are big)
        self.enhancer = None
        self.drop_helpers()
        import mlx_engine as _me
        if not _me.PC:  # (🖥 the PC fetches MiniMax's own files as it loads them: pc_h3.py)
            self._h3_prepare(spec)
        refs = []
        if args.get("init_image"):
            refs.append(pictures.prepare(args["init_image"]))
        refs += [pictures.prepare(r) for r in (args.get("refs") or []) if isinstance(r, str) and r][:15]
        out_dir = paths.HOME / "tmp"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.loaded_key = None
        self.family = "h3"
        results = []
        for i in range(n):
            if self.cancel_event.is_set():
                raise Cancelled()
            img_seed = (seed + i) % 2**31
            p_i = prompt[i] if isinstance(prompt, list) else prompt
            o_i = original_prompt[i] if isinstance(original_prompt, list) else original_prompt
            p_run = h3_engine.edit_prompt(p_i, len(refs)) if refs else p_i
            out = out_dir / f"h3_{os.getpid()}_{i}.png"
            started = time.time()
            draw_w, draw_h = width, height
            upscaled = False
            if args.get("h3_upscale", True) is not False and width * height > self.H3_UPSCALE_ABOVE:
                # ⬆ Big sizes (3552 × 4736 took over an hour on an 8 GB Mac): drawn at about 2 MP in exactly the same
                # shape (4 MP with 🧠 Best quality), then enlarged with Real-ESRGAN (a minute or two) to the size asked
                draw_w, draw_h = self.h3_draw_size(width, height, 2048 * 2048 if args.get("h3_best") else self.H3_DRAW_PX)
                upscaled = True
                if i == 0:
                    self.emit({"type": "status", "msg": f"MiniMax-H3-Image: drawing at {draw_w}×{draw_h}, then enlarging it "
                                                        f"to {width}×{height} (much quicker than drawing it that big)"})
            elif args.get("h3_best") and width * height < 2048 * 2048 * 0.9:
                # 🧠 Best quality: drawn at about 4 megapixels (what the model is made for; MiniMax's own pipeline never
                # draws smaller) in the same shape, then shrunk to the size asked for
                k = (2048 * 2048 / (width * height)) ** 0.5
                draw_w, draw_h = min(4096, int(width * k) // 32 * 32), min(4096, int(height * k) // 32 * 32)
            h3_steps = self._h3_steps(args, draw_w, draw_h)
            if h3_steps == 6 and self._h3_steps(args) < 6 and i == 0:
                self.emit({"type": "status", "msg": "MiniMax-H3-Image: ⚡ Draft / Balanced need pictures of about 2048 px "
                           "(they speckle smaller): drawing with ★ Best's 6 steps"})
            if _me.PC:  # 🖥 diffusers' MiniMax-H3-Image pipeline on the NVIDIA card
                import net
                import pc_h3
                net.set_online(True)
                try:
                    timings = pc_h3.picture(p_run, out, draw_w, draw_h, img_seed, refs, h3_loras, on_event=self.emit)
                finally:
                    net.set_online(False)
            else:
                timings = self._h3_picture(p_run, out, draw_w, draw_h, img_seed, refs, i + 1, n,
                                           ref_sides=self._h3_ref_sides(refs, draw_w, draw_h) if refs else None,
                                           loras=h3_loras, steps=h3_steps, sampler=args.get("h3_sampler") or "euler")
            image = Image.open(out).convert("RGB")
            if upscaled and image.width * 1.15 < width:
                image = self._h3_enlarge(image, (width, height))
            if image.size != (width, height):
                image = image.resize((width, height), Image.LANCZOS)
            try:
                out.unlink()
            except OSError:
                pass
            secs = time.time() - started
            print(f"[timing] MiniMax-H3-Image {i + 1}/{n}: {secs:.1f}s at {width}x{height}, {len(refs)} pictures, "
                  f"stages {timings}", flush=True)
            settings = {"model": model_id, "prompt": p_run, "negative_prompt": "", "width": image.width,
                        "height": image.height, "steps": h3_steps, "cfg": 1.0, "sampler": "flow", "seed": img_seed,
                        "engine": "h3", "seconds": round(secs, 1), "h3_speed": {2: "draft", 4: "balanced"}.get(h3_steps, "best"),
                        "loras": [{"name": l["name"], "weight": float(l.get("weight", 1.0))}
                                  for l in args.get("loras") or [] if isinstance(l, dict) and l.get("name")
                                  and not self._is_fast_lora(l["name"])]}
            if (draw_w, draw_h) != (width, height):
                settings["drawn_at"] = f"{draw_w}x{draw_h}"
            if upscaled:
                settings["enlarged_with"] = "Real-ESRGAN general x4v3"
            if refs and args.get("init_image"):
                settings.update(init_image=str(args["init_image"]))
            if o_i and o_i != p_run:
                settings["original_prompt"] = o_i
            if args.get("restore_faces"):
                image, face_info = self._restore_faces(image, args)
                if face_info:
                    settings["face_restore"] = face_info
            path = self._save(image, settings)
            settings.update(look_info(args))  # 🎨 style preset / 🎞 film look / ✨ extras, for the picture info
            record = self.library.add_image(path, settings, kind="img2img" if refs else "generated")
            record["thumb"] = str(thumbs.make(record["id"], path, image) or "") or None
            record = self._people_check(self._content_check(record, image), image)
            results.append(record)
            self.emit({"type": "image", "record": record})
        return results

    H3_UPSCALE_ABOVE = 2560 * 2560  # ⬆ above about 6.5 MP MiniMax-H3 draws smaller and enlarges (a 16 MP picture took over an hour)
    H3_DRAW_PX = 2_100_000  # about 2 MP: the size of a 1248 × 1664 portrait

    @staticmethod
    def h3_draw_size(width, height, px):
        """⬆ The size to draw at for (width, height): about px pixels, the same shape, multiples of 32."""
        k = min(1.0, (px / float(width * height)) ** 0.5)
        return max(256, int(width * k) // 32 * 32), max(256, int(height * k) // 32 * 32)

    def _h3_enlarge(self, image, size):
        """⬆ A MiniMax-H3 picture drawn at about 2 MP, enlarged to the size asked with Real-ESRGAN general x4v3 (5 MB,
        downloaded once; tiled, so an 8 GB Mac copes), else plain resizing."""
        from PIL import Image
        try:
            import torch as t
            import postprocess.realesrgan as rs
            dev = t.device(self.device())
            if dev.type == "mps":
                t.mps.empty_cache()
            self.emit({"type": "status", "msg": f"Enlarging to {size[0]}×{size[1]}…"})
            out = rs.upscale("realesr_general_x4v3", image, size[0] / image.width, dev,
                             t.float16 if dev.type in ("mps", "cuda") else t.float32, self.emit, tile=192)
            if dev.type == "mps":
                t.mps.empty_cache()
            return out.resize(size, Image.LANCZOS) if out.size != tuple(size) else out
        except Exception as e:  # noqa: BLE001
            print("[h3] enlarging skipped:", e, flush=True)
            return image.resize(size, Image.LANCZOS)

    def h3_licence(self, args):
        """MiniMax-H3-Image's licence card: its state, or accept / withdraw it."""
        import h3_engine
        if "accept" in args:
            h3_engine.accept_licence(bool(args["accept"]))
        return {**h3_engine.status(), "licence": h3_engine.LICENCE_NAME, "url": h3_engine.LICENCE_URL,
                "excluded": h3_engine.EXCLUDED}

    def _moss_light(self):
        """⚡ MOSS-Image's light prompt reader (moss_light.py): Qwen3.5-2B (Apache-2.0) and the Plato's Key that maps its
        reading to the 9B's (nynxz/PlatoKeys). Downloaded once. -> {"qwen": folder, "key": file}"""
        import moss_light
        from huggingface_hub import hf_hub_download, snapshot_download, try_to_load_from_cache
        if not isinstance(try_to_load_from_cache(moss_light.KEY_REPO, moss_light.KEY_FILE), str):
            self.emit({"type": "status", "msg": "⚡ Light prompt reader: downloading Qwen3.5-2B and its key (first time only, ~4.6 GB)…"})
        key = hf_hub_download(moss_light.KEY_REPO, moss_light.KEY_FILE)
        qwen = snapshot_download(moss_light.REPO_2B, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt",
                                                                     "tokenizer*", "vocab*", "merges*"])
        return {"qwen": qwen, "key": key}

    def _moss_base_dir(self):
        """MOSS-Image Base's transformer/ folder in the download cache, or None."""
        try:
            from huggingface_hub import snapshot_download
            d = Path(snapshot_download(all_models()["moss_base_mlx"]["moss_base_repo"], local_files_only=True,
                                       allow_patterns=["transformer/*"])) / "transformer"
            return str(d) if any(d.glob("*.safetensors")) else None
        except Exception:  # noqa: BLE001
            return None

    def _moss_hf_file(self, spec, download=False):
        """🧪 A MOSS-Image fine-tune's single file on Hugging Face (Kromoss): its path here, downloaded first if asked."""
        from huggingface_hub import hf_hub_download
        repo, name = spec["moss_file_hf"]
        try:
            return hf_hub_download(repo, name, local_files_only=True)
        except Exception:
            if not download:
                return None
        self.emit({"type": "status", "msg": f"Downloading {spec['label'].split(' · ')[0]}'s picture model (~10 GB, first time only)…"})
        out = []
        self._download_once(spec["label"].split(" · ")[0], lambda: out.append(hf_hub_download(repo, name)))
        return out[0] if out else self._moss_hf_file(spec)

    def _moss_converted(self, file, base, name=None):
        """🧩 A single-file MOSS-Image checkpoint in the app's format, made once next to the other MOSS-Image copies
        (stored exactly like `base`, the MOSS-Image copy this Mac uses: moss_worker.convert)."""
        import hashlib
        import moss_engine
        st = os.stat(file)
        size = sum(f.stat().st_size for f in Path(file).glob("*.safetensors")) if Path(file).is_dir() else st.st_size
        base_cfg = json.loads((Path(base) / "transformer" / "config.json").read_text())
        q = (base_cfg.get("moss_image_mlx") or {}).get("quantization") or {}
        key = hashlib.sha1(json.dumps([os.path.realpath(file), size, int(st.st_mtime), q], sort_keys=True).encode()).hexdigest()[:12]
        out = moss_engine._HOME / "quantized" / f"moss-ckpt-{(name or Path(file).stem)[:40]}-{key}"
        if (out / ".protoart-done").exists() and (out / "transformer" / "config.json").exists():
            return str(out)
        shown = "MOSS-Image Base" if name == "moss-image-base" else Path(file).name
        need = size / 1e9 * (0.8 if q.get("bits") == 4 else 1.15) + 1
        free = free_disk_gb(str(out.parent.parent))
        if free < need + 2:
            raise UserError(f"Converting {shown} needs about {need:.0f} GB free; only {free} GB is free.")
        out.parent.mkdir(parents=True, exist_ok=True)
        self.emit({"type": "status", "msg": f"Converting {shown} to MOSS-Image's format (one time, a few minutes)…"})

        def on_convert(ev):
            if ev.get("type") == "progress":  # parts of the file, not drawing steps (the app says so)
                self.emit({"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"],
                           "phase": "convert", "label": f"Converting {shown} (one time)"})
            elif ev.get("type") == "status":
                self.emit(ev)

        self.moss.request({"cmd": "convert", "file": str(file), "base": str(base), "out": str(out)}, on_event=on_convert)
        self.emit({"type": "status", "msg": f"{shown} is ready"})
        return str(out)

    def _moss_edit(self, args, model_id, spec):
        """✏️ Edit with words on MOSS-Image: the picture (and up to three more from More pictures) are references for
        chinoll's edit LoRA (moss_edit.py); its settings: 30 steps, CFG 5, the picture read at the size drawn. The
        best-quality MOSS-Image is used (the turbo's few-step student isn't what the LoRA was trained with)."""
        import moss_engine
        import net
        import pictures
        from PIL import Image, ImageOps
        prompt = (args.get("prompt") or "").strip()
        if not prompt:
            raise UserError("Describe the change in the prompt, e.g. “make the jacket red” or “dress the person in "
                            "image 1 in the outfit from image 2”.")
        if args.get("mask"):
            self.emit({"type": "status", "msg": "MOSS-Image edits the whole picture: the painted area is left out"})
        src, image = self._source_picture(args)
        image = ImageOps.exif_transpose(image).convert("RGB")
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        if args.get("moss_describe", True):  # 🔎 MOSS's prompt reader never sees the picture: say who's in it
            prompt = self._moss_describe(image, prompt, tmp)
        ref_paths = []
        for i, r in enumerate([None] + [r for r in (args.get("refs") or []) if isinstance(r, str) and r][:3]):
            try:
                im = image if r is None else ImageOps.exif_transpose(Image.open(pictures.prepare(r))).convert("RGB")
            except Exception:
                raise UserError(f"Couldn't read the extra picture: {os.path.basename(r)}")
            p = tmp / f"moss_ref_{os.getpid()}_{i}.png"
            im.save(p)
            ref_paths.append(str(p))
        weights = moss_engine.weights_dir() or moss_engine.small_ready_made() or (
            str(moss_engine.small_dir()) if moss_engine.small_ready() else None)
        files = moss_engine.edit_files(weights)
        if files is None:
            if not net.is_online():
                raise UserError("offline: MOSS-Image's edit LoRA isn't on this Mac yet")
            self.emit({"type": "status", "msg": f"Downloading MOSS-Image's edit LoRA (first time only, "
                                                f"~{moss_engine.EDIT_LORA['mb']} MB)…"})
            files = moss_engine.edit_files(weights, download=True)
        lora, vae_dir = files
        ram = total_ram_gb()
        side = 640 if 0 < ram < 12 else 1024  # (about 1 MP; 8 GB Macs smaller: your picture is read at this size too)
        scale = side / max(1.0, (image.width * image.height) ** 0.5)
        width = max(256, int(image.width * scale) // 16 * 16)
        height = max(256, int(image.height * scale) // 16 * 16)
        seed = int(args.get("seed") if args.get("seed") not in (None, "", -1) else random.randint(0, 2**31 - 1)) % 2**31
        base = {k: v for k, v in all_models().items() if v.get("moss") and not v.get("moss_turbo") and not v.get("moss_file")
                and not v.get("moss_base") and not v.get("moss_file_hf")}
        full_id = next(iter(base), model_id)
        # (Jan 2027, Chain: an edit on MOSS-Image · Turbo came out as an unrelated new picture: its built-in turbo
        #  schedule doesn't use the edit LoRA's picture conditioning. Edits on Turbo run on the full MOSS-Image with a
        #  few-step turbo LoRA instead, which follows the picture.)
        turbo_spec = bool(spec.get("moss_turbo"))
        if model_id != full_id and spec.get("moss") and not turbo_spec:  # 🧩 MOSS-Image Base, Kromoss or your own MOSS-Image file, picked
            full_id = model_id
        available = {l["name"]: l for l in lora_scan.all_loras(paths.LORAS_DIR)}
        mine = [r for r in args.get("loras") or [] if isinstance(r, dict) and (available.get(r.get("name")) or {}).get("family") == "moss"]
        steps, cfg = moss_engine.EDIT_STEPS, moss_engine.EDIT_CFG
        extra = {}
        t = args.get("moss_turbo") if isinstance(args.get("moss_turbo"), dict) else None
        if turbo_spec and not t:  # (MOSS-Image · Turbo picked: a few-step LoRA of full MOSS-Image on this Mac, mini first)
            few = sorted((l for l in available.values() if l.get("family") == "moss" and l.get("few_steps")
                          and "base" not in l["name"].lower()),
                         key=lambda l: (0 if "moss_image_sft_4step" in l["name"].lower() else 1, l["name"]))
            if few:
                t = {"name": few[0]["name"], "steps": few[0]["few_steps"], "cfg": 1.0,
                     "sampler": "flow_euler" if "dmd" in few[0]["name"].lower() else "er_sde"}
                self.emit({"type": "status", "msg": f"MOSS-Image · Turbo edits with the full model and {few[0]['name']} "
                                                    f"({few[0]['few_steps']} steps), so it follows your picture"})
            else:
                self.emit({"type": "status", "msg": "MOSS-Image · Turbo edits with the full model (30 steps), so it follows your "
                                                    "picture: add MOSS-Image's 4-step LoRA for a faster edit"})
        if t and t.get("name") in available:  # ⚡ its turbo LoRA (MOSS-Image's 4-step mini, Base's 8-step DMD): few steps, CFG 1
            if not any(r.get("name") == t["name"] for r in mine):
                mine.append({"name": t["name"], "weight": float(t.get("weight") or 1.0)})
            steps = max(1, min(16, int(t.get("steps") or 8)))
            cfg = float(t.get("cfg") or 1.0)
            if t.get("sampler"):
                extra["sampler"] = str(t["sampler"])
        a = {**args, **extra, "loras": mine, "moss_refs": ref_paths, "moss_edit_lora": lora, "moss_vae": vae_dir, "init_image": None,
             "edit_parent": src.get("id") if isinstance(src, dict) else None}
        try:
            out = self._generate_moss(a, full_id, all_models()[full_id], prompt, "", width, height, steps, cfg, 1, seed, prompt)
        finally:
            for p in ref_paths:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        if not out:
            raise Cancelled()
        return out[0]  # (Edit with words gives back one picture's record)

    def _moss_describe(self, image, prompt, tmp):
        """🔎 Edit with words on MOSS-Image: its prompt reader only gets the words, so an instruction like "keep the
        character" meant nothing and it drew whoever it draws most (Jan 2027: Broly came out as a woman). The picture is
        described (the detailed picture reader; Quick describe if it doesn't fit) and the description added after your instruction, shown in the status
        line and saved with the picture's prompt. Once per picture (kept for later steps and retries)."""
        import hashlib
        key = hashlib.sha1(image.tobytes()[::97]).hexdigest() + str(image.size)
        cache = self.__dict__.setdefault("_moss_desc", {})
        desc = cache.get(key)
        if desc is None:
            self.emit({"type": "status", "msg": "🔎 Describing your picture for MOSS-Image (its prompt reader can't see it)…"})
            p = tmp / f"moss_describe_{os.getpid()}.png"
            try:
                image.save(p)
                desc = (self.interrogate({"path": str(p), "mode": "describe", "detail": "short"}) or {}).get("prompt") or ""  # (Quick describe misread outfits and colours: MOSS drew them)
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001 (the edit still runs on your words alone)
                print(f"[engine] MOSS edit: picture description skipped: {e}", flush=True)
                desc = ""
            finally:
                try:
                    os.unlink(p)
                except OSError:
                    pass
            desc = re.sub(r"\s+", " ", desc).strip()
            desc = re.sub(r"^(the image (shows|is|depicts)|this image (shows|is|depicts)|in this image,?)\s*", "", desc, flags=re.I)
            cache.clear()
            cache[key] = desc
        if not desc:
            return prompt
        self.emit({"type": "status", "msg": f"🔎 Added to the prompt: In the picture: {desc[:160]}{'…' if len(desc) > 160 else ''}"})
        return f"{prompt.rstrip()}\n\nIn the picture: {desc[0].upper() + desc[1:]}"

    def _generate_moss(self, args, model_id, spec, prompt, negative, width, height, steps, cfg, n, seed,
                       original_prompt, force=False):
        """MOSS-Image (its own worker process; see moss_engine.py). Text to image, and ✏️ edits (args["moss_refs"])."""
        import moss_engine
        import net
        from PIL import Image
        mi = args.get("_moss_init") if isinstance(args.get("_moss_init"), dict) and not args.get("moss_refs") else None
        if args.get("init_image") and not args.get("moss_refs") and mi is None:
            raise UserError("MOSS-Image couldn't read the start picture.")
        user_loras = self._family_loras(args, "moss", "MOSS")  # LoRA or LoKr files (moss_lora.py), attached at load
        moss_er = args.get("sampler") not in (None, "", "flow_euler", "default") and args.get("sampler") in samplers.table_for("moss") \
            and not spec.get("moss_turbo") and not args.get("moss_refs")
        if args.get("moss_edit_lora"):  # ✏️ the edit LoRA goes on first
            user_loras = [[args["moss_edit_lora"], 1.0]] + list(user_loras)
        need = spec.get("min_ram_gb") or 16
        ram = total_ram_gb()
        if ram and ram < 8 and not force:
            raise UserError(f"{spec['label']} needs about {need} GB of memory and this Mac has {ram} GB.")
        if ram and ram < need:
            self.emit({"type": "status", "msg": f"Heads up: {ram:.0f} GB is tight for MOSS-Image: expect it to be slow, "
                                                "and close other apps."})
        # only one big model in memory at a time
        self.unload()
        self.enhancer = None
        self.drop_helpers()
        if self.moss is None:
            self.moss = moss_engine.MossEngine(self.emit, self.cancel_event, self.pause_event)
        small = bool(ram) and ram < moss_engine.SMALL_RAM_GB
        try:
            ready = moss_engine.small_ready_made() if small else None
            if small and not ready and not moss_engine.small_ready() and moss_engine.SMALL_REPO \
                    and not moss_engine.weights_dir() and net.is_online():
                # 8 GB Macs: the ready-made small copy from Protoart Studio's Hugging Face page (no 12 GB original)
                try:
                    self.emit({"type": "status", "msg": f"Downloading MOSS-Image's 8 GB version (first time only, "
                                                        f"~{moss_engine.SMALL_DOWNLOAD_GB:.0f} GB)…"})
                    ready = moss_engine.small_ready_made(download=True)
                except Exception as e:
                    print(f"[moss] ready-made 8 GB version not downloaded ({e}); making one here instead", flush=True)
                    ready = None
            if ready:  # on an external drive: copied to this Mac's drive once (a slow drive times out the GPU)
                ready = moss_engine.ready_made_local(ready, lambda m: self.emit({"type": "status", "msg": m}),
                                                     free_disk_gb(str(moss_engine._HOME)))
            weights = ready or moss_engine.weights_dir() or (str(moss_engine.small_dir()) if small and moss_engine.small_ready() else None)
            adapters = moss_engine.turbo_files() if spec.get("moss_turbo") else []
            if not weights or adapters is None or not moss_engine.installed():
                if not net.is_online():  # the backend tries again with the connection open (unless Strict offline)
                    raise UserError("offline: MOSS-Image isn't on this Mac yet")
                need_gb = (spec["download_gb"] if not weights else 0) + (spec.get("engine_gb", 1) if not moss_engine.installed() else 0)
                free = free_disk_gb(_hub_dir())
                if free < need_gb + 3:
                    raise UserError(f"{spec['label']} needs about {need_gb:.0f} GB of downloads but only {free} GB is free.")
            if not weights or adapters is None:
                self.emit({"type": "status", "msg": f"Downloading MOSS-Image (first time only, ~{spec['download_gb']:.0f} GB)…"})
                weights = moss_engine.weights_dir(download=True)
                if spec.get("moss_turbo"):
                    adapters = moss_engine.turbo_files(download=True)
            if not moss_engine.installed():
                self.moss.install()
            if self.cancel_event.is_set():
                raise Cancelled()
            if small and not ready:  # 8 GB Macs: the picture model's small copy (made once from the download; moss_small.py)
                small_dir = moss_engine.small_dir()
                if not moss_engine.small_ready(small_dir):
                    free = free_disk_gb(str(small_dir.parent.parent))
                    if free < moss_engine.SMALL_GB + 2:
                        raise UserError(f"Making MOSS-Image's 8 GB version needs about {moss_engine.SMALL_GB:.0f} GB "
                                        f"free; only {free} GB is free.")
                    small_dir.parent.mkdir(parents=True, exist_ok=True)
                    self.emit({"type": "status", "msg": "Making MOSS-Image's 8 GB version (one time, a few minutes)…"})

                    def on_shrink(ev):
                        if ev.get("type") == "progress":
                            self.emit({"type": "progress", "image": 1, "images": 1, "step": ev["step"],
                                       "steps": ev["steps"]})
                        elif ev.get("type") == "status":
                            self.emit(ev)

                    self.moss.request({"cmd": "shrink", "src": weights, "out": str(small_dir)}, on_event=on_shrink)
                    self.emit({"type": "status", "msg": "MOSS-Image's 8 GB version is ready"})
                if moss_engine.slow_parts(small_dir):  # the download is on an external drive: copy what it reads here
                    need = moss_engine.slow_parts_gb(small_dir)
                    free = free_disk_gb(str(small_dir))
                    if free < need + 2:
                        raise UserError(f"MOSS-Image's files are on an external drive, which is too slow for it to read "
                                        f"while drawing. Copying them to this Mac needs about {need:.0f} GB free; only "
                                        f"{free} GB is free.")
                    moss_engine.localize(small_dir, lambda m: self.emit({"type": "status", "msg": m}))
                weights = str(small_dir)
            if spec.get("moss_file_hf"):  # 🧪 Kromoss: its one file, downloaded once, then converted once
                f = self._moss_hf_file(spec, download=True)
                if f is None:
                    raise UserError(f"{spec['label']}'s picture model couldn't be downloaded: try again (📦 Models).")
                weights = self._moss_converted(f, weights, name=Path(spec["moss_file_hf"][1]).stem)
            elif spec.get("moss_file"):  # 🧩 your MOSS-Image checkpoint, stored like the copy above (once)
                weights = self._moss_converted(spec["moss_file"], weights)
            elif spec.get("moss_base"):  # 🧬 MOSS-Image Base, stored like the copy above (once)
                base_dir = self._moss_base_dir()
                if base_dir is None:
                    self.emit({"type": "status", "msg": "Downloading MOSS-Image Base's picture model (~10 GB, first time only)…"})
                    from huggingface_hub import snapshot_download
                    self._download_once("MOSS-Image Base", lambda: snapshot_download(
                        spec["moss_base_repo"], allow_patterns=["transformer/*", "LICENSE*", "README.md"]))
                    base_dir = self._moss_base_dir()
                if base_dir is None:
                    raise UserError("MOSS-Image Base's picture model couldn't be downloaded: try again (📦 Models).")
                weights = self._moss_converted(base_dir, weights, name="moss-image-base")
            cache = paths.HOME / "moss-prompts"
            cache.mkdir(parents=True, exist_ok=True)
            light = self._moss_light() if args.get("moss_light") else None
            self.moss.request({"cmd": "load", "dir": weights, "turbo": bool(spec.get("moss_turbo")),
                               "adapters": adapters or [], "cache": str(cache), "student_bf16": small, "cpu_encode": small,
                               "loras": user_loras, "light": light},
                              on_event=lambda ev: ev.get("type") == "status" and self.emit(ev))
            self.loaded_key = None
            self.family = "moss"
            out_dir = paths.HOME / "tmp"
            out_dir.mkdir(parents=True, exist_ok=True)
            draw_w, draw_h, steppe_file = width, height, None
            draw = None if args.get("moss_refs") or mi else self.fit_size(model_id, "moss", width, height, args)  # (✏️ edits at their own size)
            init_files = {}
            if mi:  # 🖼 image to image (and 🖌 inpaint): your picture as the start, FLUX.2's encoder reads it
                vae = moss_engine.vae_encoder_dir(weights)
                if vae is None:
                    if not net.is_online():
                        raise UserError("offline: MOSS-Image's picture reader (FLUX.2's encoder) isn't on this Mac yet")
                    self.emit({"type": "status", "msg": "Downloading MOSS-Image's picture reader (first time only, ~170 MB)…"})
                    vae = moss_engine.vae_encoder_dir(weights, download=True)
                width, height = max(256, width // 16 * 16), max(256, height // 16 * 16)
                ip = out_dir / f"moss_init_{os.getpid()}.png"
                mi["image"].convert("RGB").resize((width, height), Image.LANCZOS).save(ip)
                init_files = {"init": str(ip), "strength": float(mi.get("strength") or 0.6), "vae_encoder": vae}
                if mi.get("mask") is not None:
                    mp = out_dir / f"moss_mask_{os.getpid()}.png"
                    mi["mask"].convert("L").resize((width, height), Image.LANCZOS).save(mp)
                    init_files["mask"] = str(mp)
                draw_w, draw_h = width, height
            if draw:
                from huggingface_hub import hf_hub_download
                steppe_file = hf_hub_download(self.STEPPE_REPO, self.STEPPE_FILE)
                draw_w, draw_h = draw
                self.emit({"type": "drawn_size", "width": draw_w, "height": draw_h})
                self.emit({"type": "status", "msg": f"📐 Drawing at {draw_w}×{draw_h}, then 🌾 Steppe makes it "
                                                    f"{width}×{height} (much quicker)"})
            results = []
            for i in range(n):
                if self.cancel_event.is_set():
                    raise Cancelled()
                img_seed = (seed + i) % 2**31
                p_i = prompt[i] if isinstance(prompt, list) else prompt
                n_i = negative[i] if isinstance(negative, list) else negative
                o_i = original_prompt[i] if isinstance(original_prompt, list) else original_prompt
                out = out_dir / f"moss_{os.getpid()}_{i}.png"
                self.emit({"type": "status", "msg": f"Generating image {i + 1} of {n} (MOSS-Image)…"})
                started = time.time()

                def on_event(ev, _i=i):
                    if ev.get("type") == "progress":
                        self.emit({"type": "progress", "image": _i + 1, "images": n, "step": ev["step"], "steps": ev["steps"]})
                    elif ev.get("type") == "preview":
                        self.emit({"type": "preview", "image": _i + 1, "src": ev["src"]})
                    elif ev.get("type") == "status":
                        self.emit(ev)

                self.skip_event.clear()
                try:
                    # MOSS-Image's own guide: this negative prompt when none is given
                    req = {"cmd": "generate", "prompt": p_i,
                           "negative_prompt": n_i or "nsfw, worst quality, bad anatomy, watermark, jpeg artifact", "width": draw_w,
                           "height": draw_h, "steps": steps, "cfg": cfg, "seed": img_seed, "out": str(out),
                           "preview": self.previews,
                           # 🎛 er_sde (Civitai's sampler) instead of Euler; the turbo schedule keeps its own
                           "sampler": args.get("sampler") if moss_er else "flow_euler"}
                    if args.get("cfg_zero") and not spec.get("moss_turbo") and cfg > 1.0:  # 🎯 CFG-Zero*
                        req["cfg_zero"] = True
                    if steppe_file:  # 📐 half the size, then 🌾 Steppe doubles it before the decoder
                        req["steppe"] = {"file": steppe_file, "seed": img_seed}
                    if init_files:
                        req.update(init_files)
                    if args.get("moss_refs"):  # ✏️ the pictures to edit from (moss_edit.py)
                        req.update({"refs": args["moss_refs"], "vae_encoder": args["moss_vae"],
                                    "ref_edge": max(draw_w, draw_h), "ref_size": [draw_w, draw_h],  # (same size as drawn)
                                    "negative_prompt": n_i or ""})
                    self.moss.request(req, on_event=on_event, skip_event=self.skip_event)
                except moss_engine.CancelledError:
                    if self.skip_event.is_set() and not self.cancel_event.is_set():
                        self.skip_event.clear()
                        self.emit({"type": "skipped", "image": i + 1, "images": n})
                        continue
                    raise
                image = Image.open(out).convert("RGB")
                try:
                    out.unlink()
                except OSError:
                    pass
                if image.size != (width, height):
                    image = image.resize((width, height), Image.LANCZOS)
                if mi and mi.get("mask") is not None:  # 🖌 outside the painted part: your picture exactly
                    image = Image.composite(image, mi["image"].convert("RGB").resize((width, height), Image.LANCZOS),
                                            mi["mask"].convert("L").resize((width, height), Image.LANCZOS))
                secs = time.time() - started
                print(f"[timing] MOSS-Image {i + 1}/{n}: {secs:.1f}s at {draw_w}x{draw_h} turbo={bool(spec.get('moss_turbo'))}",
                      flush=True)
                settings = {"model": model_id, "prompt": p_i, "negative_prompt": n_i, "width": image.width,
                            "height": image.height, "steps": 15 if spec.get("moss_turbo") else steps, "cfg": cfg,
                            "sampler": args.get("sampler") if moss_er else "flow_euler" + (" · turbo" if spec.get("moss_turbo") else ""), "seed": img_seed,
                            **({"cfg_zero": True} if args.get("cfg_zero") and not spec.get("moss_turbo") and cfg > 1.0 else {}),
                            "engine": "moss", "seconds": round(secs, 1),
                            "loras": [{"name": l["name"], "weight": float(l.get("weight", 1.0))}
                                      for l in args.get("loras") or [] if isinstance(l, dict) and l.get("name")]}
                if light:
                    settings["moss_light"] = True  # ⚡ read by Qwen3.5-2B through a Plato's Key
                if steppe_file:
                    settings["drawn_at"] = [draw_w, draw_h]  # 📐 then 🌾 Steppe 2×
                if o_i and o_i != p_i:
                    settings["original_prompt"] = o_i
                if args.get("restore_faces"):
                    image, face_info = self._restore_faces(image, args)
                    if face_info:
                        settings["face_restore"] = face_info
                if args.get("moss_refs"):
                    settings.update({"edit": "moss", "pictures": len(args["moss_refs"]), "steps": steps})
                if mi:
                    settings.update({"init_image": str(args.get("init_image") or ""), "strength": init_files["strength"],
                                     **({"inpainted": True} if "mask" in init_files else {})})
                    if spec.get("moss_turbo"):
                        settings.update({"steps": max(int(steps or 0), 24), "sampler": "flow_euler"})
                path = self._save(image, settings)
                settings.update(look_info(args))  # 🎨 style preset / 🎞 film look / ✨ extras, for the picture info
                record = self.library.add_image(path, settings, parent_id=args.get("edit_parent"),
                                                kind="word_edit" if args.get("moss_refs") else "generated")
                record["thumb"] = str(thumbs.make(record["id"], path, image) or "") or None
                record = self._people_check(self._content_check(record, image), image)
                results.append(record)
                self.emit({"type": "image", "record": record})
            return results
        except moss_engine.CancelledError:
            raise Cancelled()
        except moss_engine.EngineError as e:
            raise UserError(str(e))
        finally:
            if 0 < ram < 24 and self.moss is not None:
                self.moss.stop()  # give the memory back to macOS between jobs on smaller Macs

    # 🧲 FLUX.1 Redux (Black Forest Labs, FLUX.1 [dev] Non-Commercial License; gated: accept it on Hugging Face and save
    # a token in Settings → Models): a SigLIP picture reader and a small adapter turn up to 4 reference pictures into
    # extra prompt tokens, so a FLUX.1 picture takes their look, subject and colours (FLUX's answer to IP-Adapter). The
    # fast engine (mflux's Flux1Redux) downloads its ~1 GB the first time. Text to image only (no start picture).
    REDUX_REPO = "black-forest-labs/FLUX.1-Redux-dev"

    def _redux_args(self, args, fam, init):
        r = args.get("redux") if isinstance(args.get("redux"), dict) else None
        pics = [str(x) for x in ((r or {}).get("images") or ([r["image"]] if r and r.get("image") else [])) if x][:4]
        if not pics:
            return None
        if fam != "flux":
            raise UserError("🧲 FLUX Redux works with FLUX.1 models (Schnell, Dev, Krea Dev): pick one, or take the "
                            "reference picture off.")
        if init:
            raise UserError("🧲 FLUX Redux makes new pictures from words and reference pictures: it can't start from a "
                            "picture as well. Take the start picture off (or the Redux picture).")
        import pictures
        from PIL import Image as _Im
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        out = []
        for i, p in enumerate(pics):
            try:
                im = _Im.open(pictures.prepare(p)).convert("RGB")
            except Exception:
                raise UserError("Couldn't open the 🧲 Redux reference picture.")
            f = tmp / f"redux_{int(time.time() * 1000)}_{i}.png"
            im.save(f)
            out.append(str(f))
        s = r.get("strength", r.get("scale", 0.7))
        strengths = r.get("strengths") or [s] * len(out)
        strengths = [max(0.05, min(2.0, float(x))) for x in strengths][:len(out)]
        strengths += [strengths[-1]] * (len(out) - len(strengths))
        return {"images": out, "strengths": strengths, "names": [os.path.basename(x) for x in pics]}

    def _mlx_load(self, spec, lora_reqs, allow_download=True, variant=None, extra_loras=None):
        """Get a fast-engine (MLX) model ready in its worker process. Returns this Mac's RAM in GB.
        The worker keeps the model loaded; asking again for the same model and LoRAs costs nothing."""
        import mlx_engine
        import net
        fam = spec["family"]
        fam_name = FAMILY_NAMES.get(fam, fam)
        if spec.get("klein_file"):  # 🧩 your FLUX.2 Klein checkpoint: its 4-bit copy (made once)
            spec = dict(spec, mlx_repo=str(self._klein_prepare(spec)), mlx_revision=None)
        if spec.get("qwen21_file"):  # 🧩 your Qwen-Image 2.1 model: its 4-bit copy (made once)
            spec = dict(spec, mlx_repo=str(self._qwen21_prepare(spec)), mlx_revision=None)
        if spec.get("klein_te"):  # 🔤 the ready-made Klein with your own text reader (made once)
            spec = dict(spec, mlx_repo=str(self._klein_reader_prepare(spec)), mlx_revision=None)
        if spec.get("krea2_mixed"):  # 🪶 Krea 2's small copy: made by Download in 📦 Models (36 GB, one time)
            import krea2_mixed
            copy = self.krea2_mixed_dirs()[1]
            if not krea2_mixed.is_copy(copy):
                raise UserError(f"{spec['label']} is made once from Krea's own files: press Download on its card in "
                                "📦 Models first (about 36 GB, then about 10 GB for the copy, in the folder you choose)."
                                + (" Its folder isn't there: is its drive connected?" if self.krea2_mixed_dirs()[2] else ""))
            spec = dict(spec, mlx_repo=str(copy), mlx_revision=None)
        if spec.get("flux_fill") and mlx_engine.PC:  # 🖥 PC: FLUX.1 Fill as it is (diffusers' FluxFillPipeline)
            variant = "fill"
        elif spec.get("flux_fill"):  # 🖌 FLUX.1 Fill's shrunk copy: made by Download in 📦 Models (one time)
            import flux_fill_copy
            copy = self.flux_fill_dir()
            if not flux_fill_copy.is_copy(copy):
                raise UserError(f"{spec['label']} is made once from Black Forest Labs' own files: press Download on its "
                                "card in 📦 Models first (about 33.5 GB, then the shrunk copy).")
            spec = dict(spec, mlx_repo=str(copy), mlx_revision=None, mlx_quantize=None, mlx_patterns=None)
            variant = "fill"
        if self.pipe is not None or self.enhancer is not None:
            self.unload(keep_mlx=True)  # only one big model in memory at a time
            self.enhancer = None
        if self.sdxl_mlx is not None:
            self.sdxl_mlx.stop()
        ram = total_ram_gb()
        if variant == "edit" and spec.get("edit_min_ram_gb") and 0 < ram < spec["edit_min_ram_gb"]:
            # Qwen-Image 2.1 makes pictures on 8 GB Macs (its prompt reader runs on its own), but editing reads the
            # pictures with that reader while the picture model works: that needs it all loaded
            raise UserError(f"Editing with {spec['label'].split(' · ')[0]} needs {spec['edit_min_ram_gb']} GB of memory "
                            f"and this Mac has {ram} GB. It still makes new pictures here (Create). For Edit with words, "
                            "pick FLUX.2 Klein 4B or 9B.")
        if 0 < ram < 16:
            self.drop_helpers()
        if self.mlx is None:
            self.mlx = mlx_engine.MlxEngine(self.emit, self.cancel_event, self.pause_event)
        if not self.spec_cached(spec):
            size = spec["download_gb"] + (0 if mlx_engine.installed() else spec.get("engine_gb", 0))
            free = free_disk_gb(_hub_dir())
            if free < size + 3:
                raise UserError(f"{spec['label']} needs about {size:.0f} GB of downloads but only {free} GB "
                                "is free. Free up some space first.")
        # LoRAs (.safetensors) are baked in when the model loads; changing them reloads it.
        loras = []
        available = {l["name"]: l for l in lora_scan.all_loras(paths.LORAS_DIR)}
        for r in lora_reqs:
            info = available.get(r["name"])
            if info is None:  # renamed, moved or deleted since it was picked (a saved prompt, preset or chain)
                raise UserError(missing_lora_text(r["name"], [n for n, l in available.items() if l["family"] in (fam, "unknown")]))
            if info["family"] not in (fam, "unknown") or not info["file"].endswith(".safetensors"):
                raise UserError(f"LoRA '{r['name']}' can't be used with {fam_name}.")
            # FLUX.1 and FLUX.2 LoRAs look alike; a type picked by hand can be wrong: the file itself decides
            other = {"flux2": "flux", "flux": "flux2"}.get(fam)
            if other and info.get("detected_family") == other:
                raise UserError(f"LoRA '{r['name']}' was made for {'FLUX.1' if other == 'flux' else 'FLUX.2'}, so it "
                                f"can't be used with {fam_name}. If its type was set by hand, set it back in Models → "
                                "Fix a type, or pick a matching model.")
            # ERNIE-Image and Z-Image LoRAs look alike too ("diffusion_model.layers.N…"): their layer names decide.
            # (A LoRA in a folder set to the other type crashed the fast engine with "No LoRA layers were applied".)
            shaped = lora_shape(info["file"]) if fam in ("ernie", "zimage") else None
            if shaped and shaped != fam:
                raise UserError(f"LoRA '{r['name']}' was made for {FAMILY_NAMES.get(shaped, shaped)}, so it can't be "
                                f"used with {fam_name}: take it off, or pick a {FAMILY_NAMES.get(shaped, shaped)} model. "
                                "If it's listed under the wrong type (its folder's type, or one set by hand), fix it in "
                                "Models → Fix a type.")
            # a file with the same layers written twice (two naming styles): a copy with each once is used
            import lora_fix
            loras.append([lora_fix.fixed(info["file"], paths.HOME / "cache" / "loras-once"), float(r.get("weight", 1.0))])
        for path, scale in extra_loras or []:  # LoRAs the app itself uses (e.g. the outpaint LoRA for Expand)
            loras.append([str(path), float(scale)])
        if "klein" in str(spec.get("mlx_base") or ""):  # a Klein LoRA made for the other size (9B on 4B): left out, said so
            loras, skipped = klein_size_fit(loras, spec.get("mlx_base"))
            if skipped:
                print(f"[mlx] left out (made for the other Klein size): {', '.join(skipped)}", flush=True)
                self.emit({"type": "status", "msg": f"⚠ {', '.join(skipped)} left out: made for the other size of FLUX.2 Klein "
                                                    f"(this job uses {spec.get('label', 'Klein')}). Pick that size to use it."})
        if not mlx_engine.installed():
            if not net.is_online():
                raise UserError("offline: the fast engine isn't installed yet")  # retried online by the backend
        self.mlx.install()
        need_v = tuple(spec.get("mflux_min") or (0, 0))
        if self.mlx.mflux_version() < need_v:
            raise UserError(f"{spec['label']} needs the newer fast engine ({need_v[0]}.{need_v[1]}), which updates by "
                            "itself when the Mac is online: connect to the internet, quit and reopen the app, and try again.")
        if self.cancel_event.is_set():
            raise Cancelled()
        # (not for 🖌 FLUX.1 Fill: it reads the picture around the hole through the stock encoder it was trained with)
        vae_fix = self._texture_vae_root(spec, allow_download) if variant != "fill" else None
        load_started = time.time()
        self.mlx.request({"cmd": "load", "repo": spec["mlx_repo"], "base": spec.get("mlx_base"), "vae_fix": vae_fix,
                          "revision": spec.get("mlx_revision"), "variant": variant,
                          "quantize": spec.get("mlx_quantize"), "patterns": spec.get("mlx_patterns"),
                          "cls": spec.get("mlx_edit_class") if variant == "edit" and spec.get("mlx_edit_class") else spec.get("mlx_class"),
                          "save_copy": bool(spec.get("mlx_save_copy")),
                          "auto_copy": self.library.get_setting("auto_keep_copies", True) is not False,
                          "label": spec["label"], "size_gb": spec.get("download_gb"),
                          "loras": loras, "low_ram": 0 < ram < 20,
                          "allow_download": bool(allow_download) and net.is_online()},
                         on_event=lambda ev: ev.get("type") == "status" and self.emit(ev))
        print(f"[timing] fast engine ready in {time.time() - load_started:.1f}s", flush=True)
        return ram

    def _texture_vae_root(self, spec, allow_download=True):
        """🧽 Qwen-Image 2.1 and Krea 2: the texture-fix VAE's folder (qwen21_vae_fix.py; Create's 🧽 switch, on unless
        switched off), downloaded once (1.35 GB / 254 MB). 🔬 Z-Image and FLUX.1: UltraFlux's decoder, only when its
        switch is on (335 MB). None for other models, when it's off, or offline before it's here (then the model's own
        VAE is used and the next online picture gets it)."""
        import qwen21_vae_fix as fix
        fx = fix.FIXES.get(spec.get("family"))
        if fx is None:
            return None
        if fx["setting"] == "ultraflux_vae":
            if getattr(self, "ultraflux_vae", False) is not True:
                return None
        elif getattr(self, "texture_vae", True) is False:
            return None
        try:
            return self._vae_fix_folder(fx, allow_download)
        except UserError:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[texture-fix VAE] {e}: the model's own VAE is used", flush=True)
            return None

    def _vae_fix_folder(self, fx, allow_download=True):
        """The decoder's folder for mflux (qwen21_vae_fix.folder_for), downloaded first if it isn't here. None when it
        isn't here and can't be fetched now (not allowed, strict offline, or a failed download)."""
        import net
        import qwen21_vae_fix as fix
        from huggingface_hub import snapshot_download
        what = "UltraFlux's decoder" if fx is fix.ULTRAFLUX else f"the texture-fix VAE for {fx['name']}"
        pats = fix.files_of(fx)
        try:
            snap = snapshot_download(fx["repo"], revision=fix.REVISION, allow_patterns=pats, local_files_only=True)
            return fix.folder_for(snap, fx.get("sub"))
        except Exception:  # noqa: BLE001
            if not allow_download or getattr(net, "strict", False):
                return None
            if not net.is_online():  # jobs start offline: retried online by the backend (a failed download → None)
                raise UserError(f"offline: {what} isn't on this Mac yet")
            self.emit({"type": "status", "msg": f"Downloading {what} (first time only, ~{fx['mb']} MB)…"})
            try:
                snap = snapshot_download(fx["repo"], revision=fix.REVISION, allow_patterns=pats)
            except Exception as e:  # noqa: BLE001
                print(f"[texture-fix VAE] download failed ({e}): the model's own VAE is used", flush=True)
                return None
            return fix.folder_for(snap, fx.get("sub"))

    @staticmethod
    def vae_fix_info(family):
        """The picture decoder that goes with a family (📦 Models asks about it at the model's Download): what it is
        and whether it's on this Mac. None for families without one."""
        import qwen21_vae_fix as fix
        fx = fix.FIXES.get(family)
        if fx is None:
            return None
        have = False
        try:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(fx["repo"], revision=fix.REVISION, allow_patterns=fix.files_of(fx),
                                     local_files_only=True)
            fix.folder_for(snap, fx.get("sub"))
            have = True
        except Exception:  # noqa: BLE001
            pass
        return {"kind": "ultraflux" if fx is fix.ULTRAFLUX else "texture", "name": fx["name"], "mb": fx["mb"],
                "licence": fx["licence"], "setting": fx["setting"], "have": have}

    def download_vae_fix(self, family):
        """📦 Models: a family's decoder downloaded now (asked at the model's Download), whatever its switch says."""
        import qwen21_vae_fix as fix
        fx = fix.FIXES.get(family)
        if fx is None:
            raise UserError("There's no extra decoder for that kind of model.")
        if self._vae_fix_folder(fx, allow_download=True) is None:
            raise UserError("The decoder couldn't be downloaded just now: it'll be fetched the first time it's used "
                            "with its switch on (under the model in Create).")
        return {"family": family, "downloaded": True}

    def _klein_prepare(self, spec):
        """🧩 Your FLUX.2 Klein checkpoint -> the folder of its 4-bit copy, made once (klein_ckpt.py, in the fast
        engine's Python; ~10-20 minutes for 9B on an 8 GB Mac). Needs the ready-made Klein of the same size (its text
        reader and picture decoder are used): downloaded first when it isn't on this Mac."""
        import klein_ckpt
        src, size = spec["klein_file"], spec.get("klein_size") or "9b"
        hub = _hub_dir()
        if klein_ckpt.ready(src, hub):
            return klein_ckpt.out_dir(src, hub)
        if not os.path.exists(src):
            raise UserError(f"{os.path.basename(src)} isn't there any more (is its drive connected?).")
        ref = self._klein_reference(size, hub, "Your Klein file uses")
        out = klein_ckpt.out_dir(src, hub)
        need = 5.5 if size == "9b" else 2.8
        if free_disk_gb(out.parent if out.parent.exists() else paths.HOME) < need + 2:
            out = Path(hub) / "protoart-mlx" / out.name  # not enough room on this Mac's drive: beside the downloads
        out.parent.mkdir(parents=True, exist_ok=True)
        if free_disk_gb(out.parent) < need + 1:
            raise UserError(f"Making the 4-bit copy of your Klein file needs about {need:.0f} GB free.")
        name = os.path.basename(src)
        result = self._fast_convert("klein_ckpt.py", [src, str(ref), str(out)], f"🧩 Making a 4-bit copy of {name}",
                                    f"{name} couldn't be made into a fast-engine copy")
        print(f"[timing] 🧩 Klein checkpoint copy: {result}", flush=True)
        return out

    def _qwen21_prepare(self, spec):
        """🧩 Your Qwen-Image 2.1 model -> the folder of its 4-bit copy, made once (qwen21_ckpt.py, in the fast engine's
        Python, layer by layer). Needs the ready-made Qwen-Image 2.1 copy (its text reader and picture decoder are
        used): downloaded first when it isn't on this Mac (~10.6 GB, one time)."""
        import qwen21_ckpt
        import net
        src = spec["qwen21_file"]
        hub = _hub_dir()
        if qwen21_ckpt.ready(src, hub):
            return qwen21_ckpt.out_dir(src, hub)
        if not os.path.exists(src):
            raise UserError(f"{os.path.basename(src)} isn't there any more (is its drive connected?).")
        ref = qwen21_ckpt.reference_dir(hub)
        if ref is None:
            repo, rev = qwen21_ckpt.REF_REPO
            if not net.is_online():
                raise UserError("Your Qwen-Image 2.1 file uses the ready-made Qwen-Image 2.1's text reader and decoder: "
                                "connect to the internet once so it can download (~10.6 GB).")
            self.emit({"type": "status", "msg": "Downloading Qwen-Image 2.1 (its parts are used with your file; one time)…"})
            from huggingface_hub import snapshot_download
            snapshot_download(repo, revision=rev)
            ref = qwen21_ckpt.reference_dir(hub)
            if ref is None:
                raise UserError("Qwen-Image 2.1 didn't download completely: try again.")
        out = qwen21_ckpt.out_dir(src, hub)
        need = 6.0
        if free_disk_gb(out.parent if out.parent.exists() else paths.HOME) < need + 2:
            out = Path(hub) / "protoart-mlx" / out.name
        out.parent.mkdir(parents=True, exist_ok=True)
        if free_disk_gb(out.parent) < need + 1:
            raise UserError(f"Making the 4-bit copy of your Qwen-Image 2.1 file needs about {need:.0f} GB free.")
        name = os.path.basename(src)
        result = self._fast_convert("qwen21_ckpt.py", [src, str(ref), str(out)], f"🧩 Making a 4-bit copy of {name}",
                                    f"{name} couldn't be made into a fast-engine copy")
        print(f"[timing] 🧩 Qwen-Image 2.1 file copy: {result}", flush=True)
        return out

    def _klein_reference(self, size, hub, who):
        """The ready-made FLUX.2 Klein of this size (its folder), downloaded first when it isn't on this Mac."""
        import klein_ckpt
        import net
        ref = klein_ckpt.reference_dir(size, hub)
        if ref is not None:
            return ref
        repo, rev = klein_ckpt.REF_REPOS[size]
        if not net.is_online():
            raise UserError(f"{who} the ready-made FLUX.2 Klein {size.upper()}'s parts: connect to the internet once "
                            "so it can download (~9.5 GB).")
        self.emit({"type": "status", "msg": f"Downloading FLUX.2 Klein {size.upper()} (its parts are used with your "
                                            "file; one time)…"})
        from huggingface_hub import snapshot_download
        snapshot_download(repo, revision=rev)
        ref = klein_ckpt.reference_dir(size, hub)
        if ref is None:
            raise UserError(f"FLUX.2 Klein {size.upper()} didn't download completely: try again.")
        return ref

    KREA2_MIXED_REV = "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"  # krea/Krea-2-Turbo, pinned

    def krea2_mixed_dirs(self):
        """🪶 Krea 2's small copy -> (the folder chosen for it, the copy's folder inside it, is the folder's drive
        missing?). Chosen on its card in 📦 Models (setting krea2_mixed_dir); before that, beside the downloads."""
        import krea2_mixed
        return krea2_mixed.dirs(self.library.get_setting("krea2_mixed_dir"), paths.hub_cache())

    def flux_fill_dir(self):
        """🖌 FLUX.1 Fill's shrunk copy (its size for this Mac's memory), beside the downloaded models."""
        import flux_fill_copy
        return flux_fill_copy.copy_dir(paths.hub_cache(), flux_fill_copy.bits_for_ram(total_ram_gb()))

    def _flux_fill_prepare(self, spec):
        """🖌 Download FLUX.1 Fill [dev]'s official files (gated, ~33.5 GB, into the downloads folder), then make the
        shrunk copy in the fast engine's Python (flux_fill_copy.py, on the CPU; slow on an 8 GB Mac). The originals
        are kept (to make it again at another size); they can be deleted from Finder afterwards."""
        import flux_fill_copy
        import net
        copy = self.flux_fill_dir()
        if flux_fill_copy.is_copy(copy):
            return copy
        bits = flux_fill_copy.bits_for_ram(total_ram_gb())
        from huggingface_hub import snapshot_download
        try:
            src = snapshot_download(flux_fill_copy.REPO, allow_patterns=flux_fill_copy.PATTERNS, local_files_only=True)
            if not os.path.isdir(os.path.join(src, "transformer")):
                raise FileNotFoundError("transformer/")
        except Exception:  # noqa: BLE001
            need = spec["download_gb"] + {3: 7, 4: 9, 8: 17}[bits]
            if free_disk_gb(_hub_dir()) < need + 2:
                raise UserError(f"FLUX.1 Fill needs about {need:.0f} GB free in the downloads folder (its original "
                                f"files, then its {bits}-bit copy) and there's {free_disk_gb(_hub_dir())} GB. Free some "
                                "space, or move the downloads folder to a bigger drive in Settings → Models.")
            if not net.is_online():  # (jobs start offline; this wording has the backend retry it online)
                raise UserError("offline: FLUX.1 Fill's original files aren't on this Mac yet")
            self.emit({"type": "status", "msg": "🖌 Downloading FLUX.1 Fill's original files (~33.5 GB, one time)…"})
            try:
                src = snapshot_download(flux_fill_copy.REPO, allow_patterns=flux_fill_copy.PATTERNS)
            except Exception as e:
                text = f"{type(e).__name__}: {e}"
                if any(w in text for w in ("Gated", "401", "403", "gated", "restricted")):
                    raise UserError("FLUX.1 Fill's files are behind a licence: open huggingface.co/black-forest-labs/"
                                    "FLUX.1-Fill-dev, sign in, press Agree, then save a Hugging Face access token in "
                                    "Settings → Models (free) and press Download again.")
                raise
            if self.cancel_event.is_set():
                raise Cancelled()
        result = self._fast_convert("flux_fill_copy.py", [str(src), str(copy), str(bits)],
                                    f"🖌 Making FLUX.1 Fill's {bits}-bit copy", "FLUX.1 Fill's copy couldn't be made")
        print(f"[timing] 🖌 FLUX.1 Fill copy: {result}", flush=True)
        return copy

    def _krea2_has_fix(self):
        """🩹 Does Krea 2's small copy (if made) have the detail fix? (True when there's no copy yet: one made now gets it.)"""
        import krea2_mixed
        try:
            copy = self.krea2_mixed_dirs()[1]
            return not krea2_mixed.is_copy(copy) or krea2_mixed.has_detail_fix(copy)
        except Exception:  # noqa: BLE001
            return True

    def _krea2_mixed_prepare(self, spec, remake=False):
        """🪶 Download Krea 2 Turbo's original files (pinned, ~36 GB; gated) into the chosen folder, then make the small
        copy beside them in the fast engine's Python (krea2_mixed.py; slow on an 8 GB Mac: it reads ~35 GB). The
        originals are kept (to make the copy again); they can be deleted from Finder afterwards."""
        import krea2_mixed
        import net
        base, copy, missing = self.krea2_mixed_dirs()
        if krea2_mixed.is_copy(copy) and not (remake and not krea2_mixed.has_detail_fix(copy)):
            return copy
        # 🩹 remake (a copy made before the detail fix): made again from the originals; the old copy stays usable
        # until the new one replaces it (krea2_mixed.convert writes beside it first)
        if missing:
            raise UserError(f"The folder for Krea 2's small copy ({base}) isn't there: connect its drive, or choose "
                            "another folder on its card in 📦 Models.")
        orig = base / "Krea-2-Turbo (original files)"
        orig.mkdir(parents=True, exist_ok=True)
        have = sum(f.stat().st_size for f in orig.rglob("*") if f.is_file()) / 2**30
        need = max(0.0, 33.5 - have) + 11
        if free_disk_gb(base) < need + 2:
            raise UserError(f"Krea 2's small copy needs about {need:.0f} GB free in {base} (its original files, then "
                            f"the copy) and there's {free_disk_gb(base)} GB. Free some space or choose another folder.")
        if not (orig / ".protoart-complete").exists():
            if not net.is_online():  # (jobs start offline; this wording has the backend retry it online)
                raise UserError("offline: Krea 2's original files aren't on this Mac yet")
            self.emit({"type": "status", "msg": "🪶 Downloading Krea 2 Turbo's original files (~36 GB, one time) to "
                                                f"{base}…"})
            from huggingface_hub import snapshot_download
            try:
                snapshot_download(krea2_mixed.ORIGINAL_REPO, revision=self.KREA2_MIXED_REV,
                                  allow_patterns=krea2_mixed.ORIGINAL_PATTERNS, local_dir=str(orig))
            except Exception as e:
                text = f"{type(e).__name__}: {e}"
                if any(w in text for w in ("Gated", "401", "403", "gated", "restricted")):
                    raise UserError("Krea 2's files are behind a licence: open huggingface.co/krea/Krea-2-Turbo, sign "
                                    "in, press Agree, then save a Hugging Face access token in Settings → Models (free) "
                                    "and press Download again." if not os.environ.get("HF_TOKEN") else
                                    "Krea 2's files are behind a licence: open huggingface.co/krea/Krea-2-Turbo, sign in "
                                    "with the account your saved token belongs to, press Agree, then press Download "
                                    "again.")
                raise
            if self.cancel_event.is_set():
                raise Cancelled()
            (orig / ".protoart-complete").write_text(self.KREA2_MIXED_REV)
        result = self._fast_convert("krea2_mixed.py", [str(orig), str(copy)],
                                    "🩹 Making Krea 2's small copy again, with the detail fix" if remake else
                                    "🪶 Making Krea 2's small copy",
                                    "Krea 2's small copy couldn't be made")
        print(f"[timing] 🪶 Krea 2 small copy: {result}", flush=True)
        return copy

    def _fast_convert(self, script, argv, saying, failed):
        """Run one of the app's converters (`script convert …argv`) in the fast engine's Python, with nothing else
        in memory, showing its progress. -> its "done" message."""
        import mlx_engine
        self.unload()  # the conversion reads big layers: nothing else in memory
        self.loaded_key = None
        if self.mlx is not None:
            self.mlx.stop()
        else:
            self.mlx = mlx_engine.MlxEngine(self.emit, self.cancel_event, self.pause_event)
        self.mlx.install()
        self.emit({"type": "status", "msg": f"{saying} for the fast engine (one time)…"})
        started = time.time()
        tag = "[" + script.rsplit(".", 1)[0] + "]"
        p = subprocess.Popen([str(mlx_engine.PY), str(Path(__file__).resolve().parent / script), "convert", *argv],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             cwd=str(Path(__file__).resolve().parent), env=dict(os.environ, PYTHONUNBUFFERED="1"))
        tail = []

        def read_err():
            for line in p.stderr:
                tail.append(line.rstrip())
                del tail[:-30]
                print(tag, line.rstrip(), flush=True)

        threading.Thread(target=read_err, daemon=True).start()
        result = None
        for line in p.stdout:
            if self.cancel_event.is_set():
                p.kill()
                raise Cancelled()
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") == "progress":
                self.emit({"type": "progress", "image": 1, "images": 1, "step": ev["done"], "steps": ev["total"]})
                self.emit({"type": "status", "msg": f"{saying} (one time): {ev['done']} of {ev['total']} layers"})
            elif ev.get("type") in ("done", "error"):
                result = ev
        p.wait()
        if not result or result.get("type") == "error":
            raise UserError(f"{failed}: " + ((result or {}).get("msg") or "\n".join(tail[-4:]) or "it stopped"))
        result["seconds"] = round(time.time() - started)
        return result

    def _klein_reader_prepare(self, spec):
        """🔤 The ready-made FLUX.2 Klein with your own text reader swapped in -> its folder, made once (klein_te.py,
        in the fast engine's Python). The picture model and decoder are linked, only the reader is written (~2.5 GB
        for 4B, ~4.5 GB for 9B)."""
        import klein_te
        src, size = spec["klein_te"], spec.get("klein_size") or "4b"
        out = klein_te.out_dir(src, size)
        if klein_te.ready(src, size):
            return out
        if not os.path.exists(src):
            raise UserError(f"{os.path.basename(src)} isn't there any more (is its drive connected?).")
        ref = self._klein_reference(size, _hub_dir(), "Your text reader is used with")
        need = 4.5 if size == "9b" else 2.5
        out.parent.mkdir(parents=True, exist_ok=True)
        if free_disk_gb(out.parent) < need + 1:
            raise UserError(f"Making the fast-engine copy of your text reader needs about {need:.1f} GB free on this "
                            "Mac's drive.")
        name = os.path.basename(src)
        result = self._fast_convert("klein_te.py", [src, str(ref), str(out)], f"🔤 Making the fast-engine copy of {name}",
                                    f"{name} couldn't be used as Klein's text reader")
        print(f"[timing] 🔤 Klein reader copy: {result}", flush=True)
        return out

    # ------------------------------------------------------------ keeping a model ready
    def preload(self, args, force=False, low_memory=False):
        """Load a model (and its LoRAs) while nothing else is running, so the next Generate starts at once.
        Never downloads anything: a model that isn't on this Mac yet is skipped."""
        import mlx_engine
        model_id = args.get("model")
        spec = all_models().get(model_id)
        if spec is None:
            return {"skipped": "unknown model"}
        if not self.spec_cached(spec):
            return {"skipped": "not downloaded yet"}
        started = time.time()
        loras = [l for l in (args.get("loras") or []) if isinstance(l, dict) and l.get("name")]
        ram = total_ram_gb()
        if spec.get("klein_file"):
            import klein_ckpt
            if not klein_ckpt.ready(spec["klein_file"], _hub_dir()):
                return {"skipped": "its 4-bit copy is made when you first make a picture with it"}
        if spec.get("qwen21_file"):
            import qwen21_ckpt
            if not qwen21_ckpt.ready(spec["qwen21_file"], _hub_dir()):
                return {"skipped": "its 4-bit copy is made when you first make a picture with it"}
        if spec.get("klein_te"):
            import klein_te
            if not klein_te.ready(spec["klein_te"], spec.get("klein_size") or "4b"):
                return {"skipped": "its copy is made when you first make a picture with it"}
        if spec.get("moss"):  # MOSS-Image loads its parts one at a time for each picture: nothing to keep ready
            return {"skipped": "MOSS-Image loads when you make a picture"}
        if spec.get("h3"):  # MiniMax-H3-Image runs in its own process for each picture: nothing to keep ready
            return {"skipped": "MiniMax-H3-Image loads when you make a picture"}
        try:
            if spec.get("engine") == "mlx":
                if not mlx_engine.installed():
                    return {"skipped": "the fast engine isn't installed yet"}
                if ram and ram < min(spec.get("min_ram_gb") or 8, spec.get("low_memory_min_ram_gb") or 999) * 0.5 and not force:
                    return {"skipped": "needs more memory than this Mac has"}
                try:
                    self._mlx_load(spec, loras, allow_download=False)
                except mlx_engine.CancelledError:
                    raise Cancelled()
                except mlx_engine.EngineError as e:
                    return {"skipped": str(e)}
            elif spec.get("family") in ("sd15", "sdxl") and (fast := self._sdxl_mlx_preload(args, model_id, spec)):
                if fast == "failed":
                    # a getting-ready load that fails (on 8 GB usually a GPU timeout: memory is short right after
                    # another big model) doesn't go on to a slow PyTorch load: that held up the next job for minutes
                    return {"skipped": "the fast engine couldn't load it just now; it loads when you make a picture"}
                # ⚡ SDXL / Pony: the fast engine is what Create will use
            else:
                if self.is_lean(spec):
                    return {"skipped": "loaded with each picture to save memory"}
                self.load(model_id, force=force, low_memory=low_memory)
                if self.cancel_event.is_set():
                    raise Cancelled()
                try:
                    self.apply_loras(loras)  # fusing LoRAs takes a few seconds too
                except UserError:
                    pass  # a LoRA that doesn't fit is reported when you press Generate
        except UserError as e:  # e.g. not enough memory: Generate reports it properly; nothing to do here
            return {"skipped": str(e)}
        secs = round(time.time() - started, 1)
        self.emit({"type": "status", "msg": f"{spec['label']} is ready"})
        self.emit({"type": "model_ready", "model": model_id})
        return {"ready": model_id, "seconds": secs}

    def _sdxl_mlx_preload(self, args, model_id, spec):
        """Preload for SDXL / Pony: load it on the fast engine (not PyTorch, which Create would only unload again).
        False when this model is made with PyTorch (then the normal preload runs); "failed" when the fast load failed."""
        import mlx_engine
        import sdxl_mlx
        if sdxl_mlx.why_not(args, {}) is not None or any(t[0] == model_id for t in self._sdxl_mlx_failed):
            return False
        _vae, vae_file = self._sdxl_vae_file(args, spec)
        msg = sdxl_mlx.load_msg(spec, _slug, total_ram_gb(), vae_file or None) if vae_file is not False else None
        if msg is None:
            return False
        try:
            self._sdxl_mlx_load(spec, model_id, msg)
        except mlx_engine.CancelledError:
            raise Cancelled()
        except mlx_engine.EngineError as e:
            print(f"[sdxl-mlx] preload failed on {model_id}: {e}", flush=True)
            self._sdxl_mlx_failed.add((model_id, (), vae_file or None, ()))
            self.sdxl_mlx.stop()
            return "failed"
        return True

    # ------------------------------------------------------------ content filter
    def _get_nsfw_checker(self):
        import nsfw
        if self.nsfw_checker is None:
            if not nsfw.checker_installed():
                self.emit({"type": "status", "msg": f"Downloading the picture checker (first time only, "
                                                    f"~{int(nsfw.CHECKER_GB * 1000)} MB)…"})
            self.nsfw_checker = nsfw.Checker()
        return self.nsfw_checker

    def _content_check(self, record, image):
        """Score a new picture with the content filter's checker, when that's switched on and installed.
        Never downloads, and never stops a job: a failed check just leaves the picture unchecked."""
        if not self.check_pictures or record is None:
            return record
        try:
            import nsfw
            if self.nsfw_checker is None and not nsfw.checker_installed():
                return record
            score = self._get_nsfw_checker().score(image)
            self.library.set_nsfw_score(record["id"], score)
            fresh = self.library.get_image(record["id"])
            if fresh:
                fresh["thumb"] = record.get("thumb")
                return fresh
        except Exception as e:
            print("[engine] picture check failed:", e, flush=True)
        return record

    def _area_boxes(self, image, areas):
        """📍 For each extra picture's area ("any", "face", "body", "top", "bottom", "left", "right"), a box in 0..1 of
        your picture -> [None (your picture itself), box or None, …]. The face is found with the face finder; the body is
        the part under it (from the chin down, about four faces wide). Nothing found: that picture acts everywhere."""
        halves = {"top": (0, 0, 1, 0.5), "bottom": (0, 0.5, 1, 1), "left": (0, 0, 0.5, 1), "right": (0.5, 0, 1, 1)}
        face = None
        if any(a in ("face", "body") for a in areas):
            try:
                import detailer
                if self.face_finder is None:
                    self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
                boxes = self.face_finder.find(image.convert("RGB")) if self.face_finder is not None else []
                if boxes:
                    x0, y0, x1, y1 = boxes[0]
                    face = (x0 / image.width, y0 / image.height, x1 / image.width, y1 / image.height)
            except Exception as e:  # noqa: BLE001
                print(f"[edit] areas: no face finder ({e})", flush=True)
        out = [None]
        for a in areas:
            if a in halves:
                out.append(halves[a])
            elif a == "face" and face:
                x0, y0, x1, y1 = face
                w, h = x1 - x0, y1 - y0
                out.append((max(0, x0 - 0.35 * w), max(0, y0 - 0.45 * h), min(1, x1 + 0.35 * w), min(1, y1 + 0.2 * h)))
            elif a == "body" and face:
                x0, y0, x1, y1 = face
                w, cx = x1 - x0, (x0 + x1) / 2
                out.append((max(0, cx - 2.2 * w), min(0.95, y1 - 0.05 * (y1 - y0)), min(1, cx + 2.2 * w), 1.0))
            else:
                out.append(None)
        return out if any(b is not None for b in out) else None

    def _face_only_refs(self, ref_imgs, roles):
        """🙂 The pictures set to "Face only" as a close crop of their biggest face (with the hair), so only the face
        is taken from them. A picture with no face found stays whole."""
        import detailer
        try:
            if self.face_finder is None:
                self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
                self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
            ff = self.face_finder
        except Exception as e:  # noqa: BLE001
            print(f"[edit] face-only crops skipped: {e}", flush=True)
            return ref_imgs
        out = list(ref_imgs)
        for i, role in enumerate(roles):
            if role != "face" or i >= len(out):
                continue
            im = out[i].convert("RGB")
            boxes = ff.find(im) if ff is not None else []
            if boxes:
                crop, _region, _mask = detailer.face_crop(im, boxes[0], padding=2.2, work=768)
                out[i] = crop
        return out

    def _add_face_closeups(self, ref_imgs, prompt, max_refs, roles=None):
        """Face swaps keep the likeness much better when the edit model also sees a large, sharp crop of the face
        (a face that's small in its picture loses its detail on the way in). For each extra picture with a face,
        a close-up of its biggest face (with the hair) is added after the others and named in the prompt.
        Uses the face detailer's face finder (RetinaFace, ~100 MB the first time); if it can't load, nothing is added."""
        import detailer
        from PIL import Image
        try:
            if self.face_finder is None:
                self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
                self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
            ff = self.face_finder
        except Exception as e:  # noqa: BLE001
            print(f"[edit] face close-ups skipped: {e}", flush=True)
            return prompt
        if ff is None:
            return prompt
        notes, n0 = [], len(ref_imgs)
        for i in range(n0):
            if len(ref_imgs) >= max_refs:
                break
            if roles and i < len(roles) and roles[i] not in ("free", "person", "character"):
                continue  # (an outfit, a place or a style: its face isn't wanted; "Face only" is already a close-up)
            im = ref_imgs[i].convert("RGB")
            boxes = ff.find(im)
            if not boxes:
                continue
            x1, y1, x2, y2 = boxes[0]
            if (x2 - x1) > 0.55 * im.width and (y2 - y1) > 0.45 * im.height:
                continue  # already a close-up
            crop, _region, _mask = detailer.face_crop(im, boxes[0], padding=2.2, work=768)
            crop.info["protoart_src"] = ref_imgs[i].info.get("protoart_src", i)
            ref_imgs.append(crop)
            notes.append(f"Picture {len(ref_imgs) + 1} is a close-up of the face in Picture {i + 2}")
        if notes:
            print(f"[edit] added {len(notes)} face close-up(s)", flush=True)
            prompt = prompt.rstrip() + " (" + "; ".join(notes) + ": use it for the face's exact features.)"
        return prompt

    def _face_finder_ready(self):
        """The face finder, if its files are on this Mac (it's the one Restore faces uses). Never downloads here."""
        import detailer
        if self.face_finder is None:
            d = paths.WEIGHTS_DIR / "facexlib"
            if not any(d.glob("detection_Resnet50*")):
                return None
            self.face_finder = detailer.FaceFinder(d)
        return self.face_finder

    def _people_check(self, record, image):
        """Count the faces in a new picture (for Hide People), unless its prompt already says it shows a person."""
        if record is None or record.get("people_prompt"):
            return record
        try:
            ff = self._face_finder_ready()
            if ff is None:
                return record
            small = image.copy()
            small.thumbnail((640, 640))
            n = len(ff.find(small, min_score=0.7, min_size=20))
            self.library.set_faces(record["id"], n)
            record = dict(record, faces=n)
        except Exception as e:
            print("[engine] face check failed:", e, flush=True)
        return record

    def lora_likeness(self, args):
        """🎯 How much a character LoRA's samples look like the person in its training pictures: ArcFace (the face
        reader Face swap uses) turns each face into an identity; the samples are compared with the average of the
        training faces. -> {"faces": training faces read, "scores": [{"path", "score" 0-100 or None, "cosine"}]}."""
        import detailer
        import face_id as _fid
        import likeness
        from PIL import Image
        folder, samples = args.get("folder"), [p for p in (args.get("samples") or []) if p]
        if not folder or not samples:
            raise UserError("🎯 Likeness needs the training pictures' folder and at least one sample.")
        if self.face_finder is None:
            self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
            self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
        net = self.face_finder.net

        def ident(path):
            try:
                img = Image.open(path).convert("RGB")
                img.thumbnail((1024, 1024))
                return _fid.identity(net, img, emit=self.emit)[0]
            except ValueError:  # no face in it
                return None
            except OSError:
                return None

        import trainer
        refs = []
        for i, it in enumerate(trainer.scan_dataset(folder)[:24]):
            if self.cancel_event.is_set():
                raise Cancelled()
            self.emit({"type": "status", "msg": f"🎯 Reading the faces in your training pictures ({i + 1})…"})
            e = ident(it["path"])
            if e is not None:
                refs.append(e)
        if len(refs) < 2:
            raise UserError("🎯 Likeness needs faces: fewer than 2 of the training pictures show a clear face "
                            "(it's for LoRAs of a person or a character with a face).")
        scores = []
        for i, path in enumerate(samples):
            self.emit({"type": "status", "msg": f"🎯 Comparing sample {i + 1} of {len(samples)}…"})
            e = ident(path)
            scores.append({"path": path, **likeness.score(refs, e)})
        return {"faces": len(refs), "scores": scores}

    def people_scan(self, args):
        """Look for faces in every Library picture not checked yet (Hide People). Downloads the face finder once."""
        from PIL import Image
        import detailer
        todo = self.library.faces_unchecked()
        if self.face_finder is None:
            self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
            self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
        done, found, missing = 0, 0, 0
        started = time.time()
        for i, (image_id, path) in enumerate(todo):
            if self.cancel_event.is_set():
                break
            if i % 5 == 0:
                self.emit({"type": "progress", "image": 1, "images": 1, "step": i, "steps": len(todo)})
                self.emit({"type": "status", "msg": f"Looking for people {i + 1} of {len(todo)}…"})
            try:
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    im.thumbnail((640, 640))
                    n = len(self.face_finder.find(im, min_score=0.7, min_size=20))
            except (OSError, ValueError):
                missing += 1
                continue
            self.library.set_faces(image_id, n)
            done += 1
            found += 1 if n else 0
        print(f"[timing] looked for faces in {done} pictures in {time.time() - started:.1f}s", flush=True)
        return {"checked": done, "with_people": found, "missing": missing}

    def nsfw_scan(self, args):
        """Check every picture in the Library that hasn't been checked yet (downloads the checker once)."""
        from PIL import Image
        import nsfw
        todo = self.library.unchecked()
        checker = self._get_nsfw_checker()
        done, flagged, missing = 0, 0, 0
        started = time.time()
        for i, (image_id, path) in enumerate(todo):
            if self.cancel_event.is_set():
                break
            if i % 5 == 0:
                self.emit({"type": "progress", "image": 1, "images": 1, "step": i, "steps": len(todo)})
                self.emit({"type": "status", "msg": f"Checking pictures {i + 1} of {len(todo)}…"})
            try:
                with Image.open(path) as im:
                    im.thumbnail((512, 512))
                    score = checker.score(im)
            except (OSError, ValueError):
                missing += 1
                continue
            self.library.set_nsfw_score(image_id, score)
            done += 1
            if score >= nsfw.THRESHOLD:
                flagged += 1
        print(f"[timing] checked {done} pictures in {time.time() - started:.1f}s", flush=True)
        return {"checked": done, "flagged": flagged, "missing": missing, "left": len(todo) - done - missing,
                "counts": self.library.nsfw_counts()}

    def _tune_for_size(self, pipe, width, height):
        """Memory-saving tricks cost speed, so only switch them on when the image is big enough to need
        them on this Mac. (Before, they were always on below 24-64 GB, which slowed small images ~15-25%.)"""
        ram = total_ram_gb() or 64
        mp = width * height / 1e6
        heavy = self.family == "sdxl" or self.family == "ernie"
        # On Apple Silicon below 64 GB, attention slicing *helps* speed: it keeps memory pressure down so
        # macOS doesn't start swapping (turning it off made 512px images on an 8 GB Mac far slower).
        slice_attn = self.family in ("sd15", "sdxl") and (ram < 64)
        # (with an image prompt adapter only the self-attention layers are sliced: the adapter lives in the
        # cross-attention layers. Leaving slicing off with one made 8 GB Macs swap: 90+ s a step)
        tile_vae = (ram < 12 and mp > 0.7) or (ram < 24 and mp > 1.1) or mp > 2.5
        cn = getattr(pipe, "controlnet", None)
        want = (slice_attn, tile_vae, self.ip_key, id(cn) if cn is not None else None)
        if self._tuning == want:
            return
        def call(names):
            for obj in (pipe, getattr(pipe, "vae", None)):
                for n in names:
                    fn = getattr(obj, n, None) if obj is not None else None
                    if fn:
                        try:
                            fn()
                            return
                        except Exception:
                            pass
        if self.family in ("sd15", "sdxl") and not self.ip_key:
            call(["enable_attention_slicing"] if slice_attn else ["disable_attention_slicing"])
        elif self.family in ("sd15", "sdxl") and slice_attn:
            # an image prompt adapter is loaded: pipe-wide slicing would swap out its layers (and the next picture
            # fails), so only the self-attention layers (attn1, where the big tables are) are sliced
            _slice_self_attention(getattr(pipe, "unet", None))
        # The ControlNet has the same big attention tables as the image model (its first blocks work at full size), and
        # pipe-wide slicing never reached it: at 768 px on an 8 GB Mac a ControlNet step needed ~1.7 GB more and the Mac
        # froze swapping (15 minutes for one step). Slice it too.
        if cn is not None and self.family in ("sd15", "sdxl"):
            for net in getattr(cn, "nets", None) or [cn]:
                try:
                    net.set_attention_slice("auto" if slice_attn else None)
                except Exception as e:  # noqa: BLE001
                    try:
                        if slice_attn:
                            _slice_self_attention(net)
                    except Exception:  # noqa: BLE001
                        print("[engine] ControlNet attention slicing skipped:", e, flush=True)
        call(["enable_vae_tiling", "enable_tiling"] if tile_vae else ["disable_vae_tiling", "disable_tiling"])
        call(["enable_vae_slicing", "enable_slicing"])  # only matters for several images at once; no speed cost
        self._tuning = want
        print(f"[engine] attention slicing={'on' if slice_attn else 'off'}, VAE tiling={'on' if tile_vae else 'off'} "
              f"for {width}x{height}", flush=True)

    def free_original(self, model_id):
        """Delete the original (fp16) download of a model that has a saved quantized copy."""
        spec = all_models().get(model_id)
        if not spec or not self.local_copy(spec):
            raise UserError("There's no converted copy of this model yet, so the original is still needed.")
        if self.pipe is not None and self.loaded_key and self.loaded_key[0] == model_id:
            self.unload()
        from huggingface_hub import scan_cache_dir
        cache = scan_cache_dir()
        revs = [r.commit_hash for repo in cache.repos if repo.repo_id == spec["repo"] for r in repo.revisions]
        if not revs:
            return {"freed_gb": 0}
        strategy = cache.delete_revisions(*revs)
        freed = strategy.expected_freed_size
        strategy.execute()
        return {"freed_gb": round(freed / 1e9, 1)}

    def delete_model(self, args):
        """Delete a downloaded model's files from this Mac (Models tab → Delete). Files another downloaded model
        still uses are kept. It downloads again the next time it's used."""
        model_id = args.get("model")
        models = all_models()
        spec = models.get(model_id)
        if spec is None:
            raise UserError(f"Unknown model: {model_id}")
        if ":" in model_id and not model_id.startswith("hf:"):
            raise UserError("This is your own file: move it to the Trash from the Models tab instead.")
        if spec.get("krea2_mixed"):  # 🪶 its files are in the folder chosen for it: removed from Finder, by you
            raise UserError(f"{spec['label']}'s files are in {self.krea2_mixed_dirs()[0]}: delete that folder from "
                            "Finder if you don't want it any more.")
        if spec.get("flux_fill"):  # 🖌 the shrunk copy and BFL's originals: removed from Finder, by you
            raise UserError(f"{spec['label']}'s copy is in {self.flux_fill_dir()} (and BFL's original files in the "
                            "downloads folder): delete them from Finder if you don't want it any more.")
        self.unload()  # never delete what's in memory (also stops the fast engine)
        self.enhancer = None

        def needs(v):
            """Hugging Face repos a model needs on disk."""
            out = {v.get("mlx_repo"), v.get("gguf_repo")}
            if not (v.get("local_name") and self.local_copy(v)):  # a saved 8-bit copy doesn't need its original
                out.add(v.get("repo"))
            return {r for r in out if r and not v.get("local_dir")}

        mine = {r for r in (spec.get("repo"), spec.get("mlx_repo"), spec.get("gguf_repo")) if r and not spec.get("local_dir")}
        kept = []
        for k, v in models.items():
            if k == model_id or ":" in k or not self.spec_cached(v):
                continue
            shared = mine & needs(v)
            if shared:
                mine -= shared
                kept.append(v["label"])
        freed = 0
        if mine:
            from huggingface_hub import scan_cache_dir
            cache = scan_cache_dir()
            revs = [r.commit_hash for repo in cache.repos if repo.repo_id in mine for r in repo.revisions]
            if revs:
                strategy = cache.delete_revisions(*revs)
                freed += strategy.expected_freed_size
                strategy.execute()
        if spec.get("local_name"):
            d = paths.QUANT_DIR / spec["local_name"]
            if d.exists():
                freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                shutil.rmtree(d, ignore_errors=True)
        gb = round(freed / 1e9, 1)
        self.emit({"type": "status", "msg": f"Deleted {spec['label']} · {gb} GB freed"
                                            + (f" (kept files {kept[0]} also uses)" if kept else "")})
        return {"model": model_id, "freed_gb": gb, "kept_for": kept}

    def _warn_if_short_of_memory(self, family):
        """Before an SD 1.5 / SDXL picture on a Mac under 16 GB: if other apps have already taken the memory (little
        free, several GB already moved to disk), say so up front. That, not the model, is what makes a picture take
        30-100 s a step instead of a few (seen on an 8 GB Mac with a browser full of tabs open)."""
        ram = total_ram_gb()
        if family not in ("sd15", "sdxl") or not 0 < ram < 16:
            return
        free, swap = _free_ram_gb(), _swap_used_gb()
        need = 1.0 if family == "sd15" else 2.0
        if 0 <= free < need + 1.0:
            # ⚡ this picture is drawn by PyTorch: the fast engines' models (FLUX.2 Klein 3-4 GB, SDXL, MOSS) and the
            # helper models (prompt writer, tagger, face restorer) aren't used by it, so they step aside first. Seen
            # on an 8 GB Mac: Klein still loaded from an edit + a Tile ControlNet picture = 200 s a step in swap;
            # without them a few seconds a step. (They reload by themselves for their next job.)
            freed = self._step_aside_for_pytorch()
            if freed:
                time.sleep(0.5)
                free, swap = _free_ram_gb(), _swap_used_gb()
                print(f"[memory] {family} picture: stopped {', '.join(freed)}; free {free:.1f} GB", flush=True)
                self.emit({"type": "status", "msg": "Made room in memory for this picture (" + ", ".join(freed) + ")…"})
        if 0 <= free < need and swap > 1.5:
            print(f"[engine] short of memory before starting: free {free:.1f} GB, swap {swap:.1f} GB", flush=True)
            self.emit({"type": "memory_low", "free_gb": round(free, 1), "swap_gb": round(swap, 1), "family": family})

    def _step_aside_for_pytorch(self):
        """Stop what a PyTorch picture doesn't use. -> names of what was stopped."""
        freed = []
        for name, attr in (("the fast engine's model", "mlx"), ("the fast SDXL engine", "sdxl_mlx"), ("MOSS-Image", "moss")):
            w = getattr(self, attr, None)
            p = getattr(w, "proc", None)
            if w is not None and p is not None and p.poll() is None:
                try:
                    w.stop()
                    freed.append(name)
                except Exception as e:  # noqa: BLE001
                    print(f"[memory] couldn't stop {name}:", e, flush=True)
        if any(getattr(self, a, None) is not None for a in ("interrogator", "face_restorer", "prompt_enhancer", "enhancer", "colorizer")):
            freed.append("helper models")
        self.drop_helpers()
        self.release_memory()
        return freed

    def release_memory(self):
        """Run after every job: hand cached GPU memory back to macOS (helps 8 GB Macs a lot)."""
        gc.collect()
        try:
            t = self._torch
            if t is not None and t.backends.mps.is_available():
                t.mps.empty_cache()
        except Exception:
            pass

    def drop_helpers(self):
        """Free optional helper models (tagger, face restorer, prompt enhancer, upscaler, Remove's LaMa, cut-out)."""
        try:  # 🩹 Remove's LaMa (~0.8 GB) and ✂ cut-out's models stay in memory after use otherwise; they reload in ~1 s
            import postprocess.heal as _heal
            import postprocess.cutout as _cut
            _heal._session = None
            _cut._sessions.clear()
        except Exception:  # noqa: BLE001
            pass
        self.interrogator = None
        self.face_restorer = None
        self.prompt_enhancer = None
        self.enhancer = None
        self._sam_masker = None  # (🧍 Person swap's SAM 3.1)
        try:
            import fastvision
            fastvision.free()  # (⚡ fast vision's models)
        except Exception:  # noqa: BLE001
            pass
        self.depth_estimator = None
        self.face_finder = None
        self.face_swapper = None
        self.colorizer = None
        self.pose_detector = None
        self.nsfw_checker = None
        self.release_memory()

    # ------------------------------------------------------------ LoRAs
    def apply_loras(self, requested, extra=None):
        """requested: list of {name, weight}. Loads/unloads adapters as needed.
        extra: internal LoRAs, e.g. the fast-mode LCM LoRA: [(adapter_id, file, weight, label)]."""
        available = {l["name"]: l for l in lora_scan.all_loras(paths.LORAS_DIR)}
        wanted = list(extra or [])
        for r in requested or []:
            info = available.get(r["name"])
            if info is None:
                raise UserError(f"LoRA not found: {r['name']} (looked in {paths.LORAS_DIR})")
            if info["family"] not in (self.family, "unknown"):
                raise UserError(
                    f"LoRA '{r['name']}' is for {info['family'].upper()}, but the loaded model is {self.family.upper()}.")
            wanted.append((_adapter_id(r["name"]), info["file"], float(r.get("weight", 1.0)), r["name"]))

        wanted_ids = {w[0] for w in wanted}
        stale = [a for a in self.adapters if a not in wanted_ids]
        fuse_key = tuple((w[0], round(w[2], 4)) for w in wanted)
        if self.fused_key is not None:
            if fuse_key == self.fused_key:
                return  # same LoRAs and weights: already baked into the model
            try:
                self.pipe.unfuse_lora()
            except Exception as e:
                print("[engine] unfuse failed, reloading model next time:", e, flush=True)
                self.loaded_key = None
            self.fused_key = None
        if not wanted:
            if self.adapters:
                self.pipe.unload_lora_weights()
                self.adapters = {}
            return
        if stale:
            self.pipe.delete_adapters(stale)
            for a in stale:
                self.adapters.pop(a, None)
        for aid, file, _, name in wanted:
            if aid not in self.adapters:
                self.emit({"type": "status", "msg": f"Loading LoRA {name}…"})
                try:
                    if file.endswith(".tdict"):  # DiffusionBee LoRA: convert in memory
                        import tdict_reader
                        self.pipe.load_lora_weights(tdict_reader.TDict(file).lora_state_dict(), adapter_name=aid)
                    else:
                        self.pipe.load_lora_weights(file, adapter_name=aid)
                except Exception as e:
                    raise UserError(f"Couldn't load LoRA '{name}': {e}")
                self.adapters[aid] = file
        self.pipe.set_adapters([w[0] for w in wanted], adapter_weights=[w[2] for w in wanted])
        # Speed: bake the LoRAs into the model weights ("fuse") so each step runs at plain-model speed
        # instead of computing every LoRA on the side. Undone automatically when the mix changes.
        # Not possible on 8-bit/4-bit (quantized) weights; those keep the slower live LoRAs.
        if self.fuse_ok:
            t0 = time.time()
            try:
                self.pipe.fuse_lora(adapter_names=[w[0] for w in wanted], lora_scale=1.0)
                self.fused_key = fuse_key
                print(f"[timing] fused {len(wanted)} LoRA(s) in {time.time() - t0:.1f}s", flush=True)
            except Exception as e:
                print("[engine] couldn't fuse LoRAs (using them live instead):", e, flush=True)
                try:
                    self.pipe.unfuse_lora()
                except Exception:
                    pass

    def apply_embeddings(self, prompt, negative):
        """Embeddings (textual inversions, e.g. EasyNegative): if a prompt mentions one made for this model's
        type (SD 1.5 or SDXL) by name, load it. Returns the prompts with the name spelled exactly as the token."""
        if self.family not in ("sd15", "sdxl") or not hasattr(self.pipe, "load_textual_inversion"):
            return prompt, negative
        try:
            import embeddings as emb_scan
            found = emb_scan.for_family(self.family)
        except Exception:
            return prompt, negative
        for e in found:
            tok = e["name"]
            pat = re.compile(r"(?<![\w-])" + re.escape(tok) + r"(?![\w-])", re.IGNORECASE)
            if not (pat.search(prompt) or pat.search(negative)):
                continue
            prompt, negative = pat.sub(lambda _m: tok, prompt), pat.sub(lambda _m: tok, negative)
            if tok in self.embeddings:
                continue
            self.emit({"type": "status", "msg": f"Loading embedding {tok}…"})
            try:
                vec = emb_scan.load_vectors(e)
                pipe = self.pipe
                if self.family == "sdxl":
                    pipe.load_textual_inversion({"emb_params": vec["clip_l"]}, token=tok,
                                                text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer)
                    pipe.load_textual_inversion({"emb_params": vec["clip_g"]}, token=tok,
                                                text_encoder=pipe.text_encoder_2, tokenizer=pipe.tokenizer_2)
                else:
                    pipe.load_textual_inversion({"emb_params": vec["clip_l"]}, token=tok)
                self.embeddings.add(tok)
            except Exception as err:
                print(f"[engine] couldn't load embedding {tok}: {err}", flush=True)
                self.emit({"type": "status", "msg": f"Couldn't load the embedding {tok} ({type(err).__name__}); "
                                                    "it's used as a plain word"})
        return prompt, negative

    # ------------------------------------------------------------ generation
    def get_prompt_enhancer(self):
        if self.prompt_enhancer is None:
            from postprocess.prompt_enhance import PromptEnhancer, DOWNLOAD_GB
            pe = PromptEnhancer(self.device(), emit=self.emit, ram_gb=total_ram_gb() or 8)
            if not self._is_cached(pe.repo):
                gb = DOWNLOAD_GB[pe.repo]
                free = free_disk_gb(_hub_dir())
                if free < gb + 2:
                    raise UserError(f"The prompt enhancer is a ~{gb} GB download but only {free} GB is free.")
                self.emit({"type": "status", "msg": f"Downloading the prompt enhancer (first time only, ~{gb:g} GB)…"})
            import mlx_engine
            if mlx_engine.supported() and mlx_engine.installed() and not os.environ.get("PROTOART_NO_MLX_WRITER"):
                pe.fast = self._mlx_write  # ⚡ the same model on the Apple GPU (PyTorch if that fails)
            self.prompt_enhancer = pe
        return self.prompt_enhancer

    def _mlx_write(self, messages, max_tokens, temperature, top_p, rep, ngram=0):
        """The prompt writer's small model on the Apple GPU, in the SDXL fast engine's worker (mlx_text.py): a Convert
        took ~2 minutes with PyTorch on 8 GB Macs. Raises when it can't (the caller then uses PyTorch)."""
        import mlx_engine
        import sdxl_mlx
        from huggingface_hub import snapshot_download
        pe = self.prompt_enhancer
        folder = snapshot_download(pe.repo, local_files_only=True)  # (not downloaded yet: PyTorch's path fetches it)
        if self.sdxl_mlx is None:
            self.sdxl_mlx = sdxl_mlx.SdxlMlxEngine(self.emit, self.cancel_event, self.pause_event)

        def on_event(ev):
            if ev.get("type") == "progress":
                self.emit({"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"]})
            elif ev.get("type") == "status":
                self.emit(ev)
        started = time.time()
        try:
            ev = self.sdxl_mlx.request({"cmd": "write", "folder": folder, "messages": messages, "max_tokens": max_tokens,
                                        "temperature": temperature, "top_p": top_p, "rep": rep, "ngram": ngram,
                                        "bits": None, "block_file": str(paths.HOME / "cache" / f"writer_block_{_slug(pe.repo)}.json")},
                                       on_event=on_event, finish=("done",))
        except mlx_engine.CancelledError:
            raise Cancelled()
        print(f"[timing] prompt writer (fast engine): {time.time() - started:.1f}s", flush=True)
        return ev.get("text") or ""

    def kandinsky_upscale(self, image, factor=4.0, creativity=4):
        """🎨 Kandinsky ImageSR 2.0 (4-bit, its own process; kandinsky_sr.py). Everything else is let go first."""
        import kandinsky_sr
        import net
        self.unload()
        self.loaded_key = None
        if self.mlx is not None:
            self.mlx.stop()
        started = time.time()
        try:
            was = net.is_online()
            if not kandinsky_sr.installed() or not kandinsky_sr.downloaded():
                if net.strict:
                    raise UserError("Kandinsky ImageSR isn't on this Mac yet: turn off Strict offline (Settings → "
                                    "Privacy) for the one-time download (~4.6 GB).")
                net.set_online(True)
            try:
                out, info = kandinsky_sr.upscale(image, factor, creativity, self.emit, self.cancel_event,
                                                 allow_download=net.is_online())
            finally:
                net.set_online(was)
        except kandinsky_sr.SrError as e:
            if self.cancel_event.is_set():
                raise Cancelled()
            raise UserError(f"Kandinsky ImageSR didn't finish: {e}")
        print(f"[timing] 🎨 Kandinsky ImageSR: {time.time() - started:.0f}s {info}", flush=True)
        return out

    def _mlx_ready(self):
        """The fast engine (its own process), made if this backend hasn't used it yet, and installed."""
        import mlx_engine
        if self.mlx is None:
            self.mlx = mlx_engine.MlxEngine(self.emit, self.cancel_event, self.pause_event)
        self.mlx.install()
        return self.mlx

    def seedvr2_upscale(self, image, factor=2.0, size="3b"):
        """🌱 SeedVR2 3B (ByteDance, Apache-2.0) in the fast engine: factor× bigger with real detail made up (a few
        minutes on 8 GB). Everything else is let go first; the worker lets SeedVR2 go after."""
        import mlx_engine
        import net
        from PIL import Image
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        tin, tout = tmp / f"seedvr2_in_{os.getpid()}.png", tmp / f"seedvr2_out_{os.getpid()}.png"
        image.convert("RGB").save(tin)
        self.unload()
        self.loaded_key = None
        self._mlx_ready()  # (a fresh backend has no fast engine yet: SeedVR2 as a Chain's first fast job failed)
        started = time.time()
        try:
            self.mlx.request({"cmd": "seedvr2", "image": str(tin), "out": str(tout), "factor": float(factor), "size": size,
                              "allow_download": net.is_online()},
                             on_event=lambda ev: ev.get("type") == "status" and self.emit(ev), finish=("done",))
            out = Image.open(tout).convert("RGB")
            out.load()
        except mlx_engine.CancelledError:
            raise Cancelled()
        except mlx_engine.EngineError as e:
            raise UserError(f"SeedVR2 didn't finish: {e}")
        finally:
            self.mlx.stop()
            for f in (tin, tout):
                try:
                    f.unlink()
                except OSError:
                    pass
        print(f"[timing] SeedVR2 {factor:g}x: {time.time() - started:.1f}s to {out.width}x{out.height}", flush=True)
        return out

    def restore_folder(self, args):
        """📁 Restore a folder (restore_batch.py): each photo under `folder` without a result in `out` yet: the scanner
        edge trimmed, restored with ✨ Edit with words on the model picked (FLUX.2 Klein, FIBO 2.0, MiniMax-H3…),
        optionally made 2× bigger with 🌱 SeedVR2, and saved under `out` with the same subfolders and name. Black-and-
        white photos stay black and white. Stop any time; Run again carries on. -> {"done", "skipped", "failed", "left"}"""
        import restore_batch as rb
        from PIL import Image, ImageOps
        folder, out = Path(str(args.get("folder") or "")), Path(str(args.get("out") or ""))
        if not folder.is_dir():
            raise UserError("📁 Restore a folder: pick the folder with your scans first.")
        if not str(out).strip() or out == folder:
            out = folder.parent / (folder.name + " Restored")
        png = bool(args.get("png"))
        todo = [p for p in rb.photos(folder, out) if not rb.result_path(p, folder, out, png).exists()]
        if not todo:
            return {"done": 0, "skipped": 0, "failed": 0, "left": 0, "out": str(out)}
        attempts = rb.Attempts(out)
        mode = str(args.get("colour") or "keep")  # keep: colour stays colour, b&w stays b&w; colourize: b&w gets colour
        done = skipped = failed = 0
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        for i, src in enumerate(todo):
            if self.cancel_event.is_set():
                raise Cancelled()
            rel = src.relative_to(folder)
            if attempts.count(rel) >= rb.MAX_ATTEMPTS:
                skipped += 1
                continue
            attempts.start(rel)
            self.emit({"type": "status", "msg": f"📁 Restoring {rel} ({i + 1} of {len(todo)})…"})
            try:
                import pictures
                im = ImageOps.exif_transpose(Image.open(pictures.prepare(str(src)))).convert("RGB")
                if args.get("trim", True) is not False:
                    im, _trimmed = rb.trim_scanner_edge(im)
                grey = rb.is_grey(im)
                prompt = rb.PROMPT_COLOURIZE if grey and mode == "colourize" else rb.PROMPT_BW if grey else rb.PROMPT_COLOUR
                work = tmp / f"restore_{os.getpid()}.png"
                im.save(work)
                r = self.edit_words({"path": str(work), "prompt": prompt, "edit_model": args.get("edit_model"),
                                     "keep_faces": True, "seed": args.get("seed"), "_return_image": True,
                                     **({k: args[k] for k in ("h3_side", "h3_speed", "h3_sampler") if args.get(k)})})
                result = r["image"] if isinstance(r, dict) and r.get("image") is not None else im
                if args.get("seedvr2"):
                    result = self.seedvr2_upscale(result, 2.0)
                keep_grey = grey and mode != "colourize"
                rb.save(result, rb.result_path(src, folder, out, png), grey=keep_grey)
                done += 1
            except (Cancelled, KeyboardInterrupt):
                raise
            except Exception as e:  # noqa: BLE001  (the next photo goes on; this one is tried again next Run)
                failed += 1
                print(f"[restore] {rel}: {e}", flush=True)
                if attempts.count(rel) >= rb.MAX_ATTEMPTS:
                    attempts.failed(rel, str(e)[:200])
            self.emit({"type": "progress", "image": i + 1, "images": len(todo), "step": 1, "steps": 1})
        left = sum(1 for p in rb.photos(folder, out) if not rb.result_path(p, folder, out, png).exists())
        return {"done": done, "skipped": skipped, "failed": failed, "left": left, "out": str(out)}

    def fibo_caption(self, args):
        """✍️ FIBO 2.0 caption: plain words -> the JSON caption FIBO was trained on (fibo_caption.py). quick: the app's
        small prompt writer fills in a form (seconds); detailed: Bria's FIBO-vlm in the fast engine (~9 min on 8 GB).
        A prompt that's already a caption comes back as it is. -> {"caption", "by", "ok"}"""
        import json as _json
        import fibo_caption as fc
        import mlx_engine
        import net
        prompt = (args.get("prompt") or "").strip()
        image = None
        if args.get("image"):  # 🔁 Remix: FIBO-vlm reads a picture into a caption (prompt: optional changes)
            import pictures
            image = str(pictures.prepare(args["image"]))
            if fc.is_caption(prompt):
                prompt = ""
        if not prompt and not image:
            raise UserError("Type what the picture shows first.")
        if image is None and fc.is_caption(prompt):
            return {"caption": prompt, "by": "yours", "ok": True}
        started = time.time()
        if (args.get("detailed") or image) and 0 < total_ram_gb() < 16:
            # (FIBO-vlm alone peaks at ~8.5 GB: on an 8 GB Mac everything swaps and the whole Mac crawls)
            raise UserError("✍️ Detailed captions and 🔁 Remix use FIBO-vlm, which needs a Mac with 16 GB or more "
                            "(it takes about 8.5 GB of memory on its own). Use ✍️ Quick caption.")
        if args.get("detailed") or image:
            self.unload()  # FIBO-vlm alone peaks at ~8.5 GB: nothing else in memory
            self.loaded_key = None
            self._mlx_ready()
            try:
                ev = self.mlx.request({"cmd": "fibo_caption", "prompt": prompt, "seed": args.get("seed") or 42,
                                       "image": image, "allow_download": net.is_online()},
                                      on_event=lambda ev: ev.get("type") == "status" and self.emit(ev), finish=("done",))
            except mlx_engine.CancelledError:
                raise Cancelled()
            except mlx_engine.EngineError as e:
                raise UserError(f"FIBO-vlm couldn't write the caption: {e}")
            finally:
                self.mlx.stop()  # (its memory back at once)
            raw = ev.get("caption") or ""
            try:
                cap = _json.dumps(_json.loads(raw), ensure_ascii=False, indent=1)
            except ValueError:
                raise UserError("FIBO-vlm's caption came out cut short: press ✍️ again, or use the quick caption.")
            print(f"[timing] FIBO-vlm caption: {time.time() - started:.1f}s", flush=True)
            return {"caption": cap, "by": "FIBO-vlm", "ok": True}
        pe = self.get_prompt_enhancer()
        if 0 < total_ram_gb() < 12 and self._holds_model():
            self.unload()  # 8 GB Macs: an image model and the writer don't fit together
        self.emit({"type": "status", "msg": "✍️ Writing the FIBO caption…"})
        cap, ok = fc.quick(prompt, lambda m, n: pe.write(m, n, cancel_event=self.cancel_event))
        print(f"[timing] FIBO quick caption: {time.time() - started:.1f}s ok={ok}", flush=True)
        return {"caption": cap, "by": "quick", "ok": ok}

    def _holds_model(self):
        """An image model is in memory: the PyTorch pipeline, or the fast engine / MOSS-Image worker process."""
        busy = lambda e: e is not None and getattr(e, "proc", None) is not None and e.proc.poll() is None
        return self.pipe is not None or busy(self.mlx) or busy(self.moss)

    def enhance_prompt(self, args):
        """Rewrite a short prompt into a detailed one. Returns {"prompt": ...}."""
        prompt = (args.get("prompt") or "").strip()
        if not prompt:
            raise UserError("Type a prompt first.")
        import time as _t
        _t0 = _t.time()
        out = self._enhance_prompt(args, prompt)
        # (Dec 31 2026: "the prompt enhance took that long", and the log didn't say which writer or how long)
        print(f"[timing] ✨ prompt written by {out.get('by')} in {_t.time() - _t0:.1f}s", flush=True)
        return out

    def _enhance_prompt(self, args, prompt):
        family = args.get("family")
        if not family and args.get("model"):
            family = (all_models().get(args["model"]) or {}).get("family")
        family = family or "sdxl"
        ram = total_ram_gb()
        if 0 < ram < 12 and self.family in ("sdxl", "ernie") and self.pipe is not None:
            self.unload()  # 8 GB Macs: a big image model and the enhancer don't fit together
        import random
        from postprocess import prompt_enhance as pe
        style = pe.style_for(family, bool(args.get("contrast")))
        if style == "lettering" and not pe.wants_text(prompt):
            style = "natural"  # MOSS-Image: no invented signs and posters when the prompt asks for no words
        w, h = int(args.get("width") or 1024), int(args.get("height") or 1024)
        angle = random.choice(pe.ANGLES) if style in ("natural", "zimage", "h3", "tags", "lettering", "video") else None  # new ideas each press
        if len(prompt.split()) > 60:
            angle = None  # an already detailed prompt is polished, not given a new idea
        text, by = None, "small"
        import vlm
        shape = "portrait" if h > w * 1.1 else "landscape" if w > h * 1.1 else "square"
        writer = str(args.get("writer") or "auto")  # Settings → ✨ Enhance writes with
        import ollama_writer
        import zengineer
        GENERAL = ("natural", "zimage", "h3", "lettering", "tags", "contrast", "contrast_tags", "video")
        zm = zengineer.MODELS.get(writer)
        if zm and (style in ("natural", "zimage") or (zm.get("general") and style in GENERAL)):
            # Z-Engineer (V4 / V6): a 4B model trained only to write image prompts (paragraphs: not for SD tags);
            # the bigger general writers (Qwen3.5 9B / Qwen3.6 27B) get the built-in writer's brief for this model
            if zengineer.ready(writer):
                try:
                    if 0 < ram < 12 and self._holds_model():
                        self.unload()
                    label = zm["label"] + (" · your style" if zengineer.style_on(writer) else "")  # (✍️ its add-on)
                    self.emit({"type": "status", "msg": f"Enhancing the prompt with {label}…"})
                    cand = pe.clean(zengineer.write(writer, prompt, shape, angle, emit=self.emit,
                                                    cancel_event=self.cancel_event, system=pe.SYSTEM.get(style)),
                                    prompt, style)
                    if cand != prompt and not pe.repetitive(cand, prompt):
                        text, by = cand, label
                except Exception as e:
                    if self.cancel_event.is_set():
                        raise Cancelled()
                    print(f"[enhance] {zm['label']} unavailable:", e, flush=True)
        elif writer.startswith(ollama_writer.PREFIX) and style in GENERAL:
            # a model you run in Ollama on this Mac (ollama_writer.py), with the same brief
            try:
                name = writer[len(ollama_writer.PREFIX):]
                self.emit({"type": "status", "msg": f"Enhancing the prompt with {name} (Ollama)…"})
                extra = f" This time, {angle}." if angle else ""
                cand = pe.clean(ollama_writer.write(writer, pe.SYSTEM[style], f"{prompt}\n(The image is {shape}.{extra})"),
                                prompt, style)
                if cand != prompt and not pe.repetitive(cand, prompt):
                    text, by = cand, f"{name} (Ollama)"
            except Exception as e:
                if self.cancel_event.is_set():
                    raise Cancelled()
                self.emit({"type": "status", "msg": f"Ollama: {e} Using the built-in writer instead."})
        if text is None and writer != "small" and style in ("natural", "zimage", "h3", "lettering", "tags", "contrast", "contrast_tags", "video") \
                and vlm.ready() and not args.get("quick"):
            # the bigger model (Qwen3.5 4B, already on this Mac as the picture reader) is far more inventive
            # than the 0.5B / 1.5B enhancer, which tends to repeat the prompt's own words
            try:
                if (0 < ram < 12 or vlm.needs_room(ram)) and self._holds_model():
                    self.unload()  # incl. the fast engine (Z-Image ~6 GB): next to the 4B writer it swapped for minutes
                self.emit({"type": "status", "msg": f"Enhancing the prompt with {vlm.label()}…"})
                raw = vlm.chat(pe.vlm_question(prompt, style, shape, angle), emit=self.emit,
                               cancel_event=self.cancel_event, max_tokens=260, temperature=0.9)
                raw = re.sub(r"^\s*answer\s*:\s*", "", raw.strip(), flags=re.I).split("\nIdea:")[0]
                cand = pe.clean(raw, prompt, style)
                if cand != prompt and not pe.repetitive(cand, prompt):
                    text, by = cand, vlm.label()
            except Exception as e:
                if self.cancel_event.is_set():
                    raise Cancelled()
                print("[enhance] bigger model unavailable, using the small one:", e, flush=True)
        if text is None:
            text = self.get_prompt_enhancer().enhance(prompt, w, h, cancel_event=self.cancel_event, family=family,
                                                      contrast=bool(args.get("contrast")), angle=angle)
        if self.cancel_event.is_set():
            raise Cancelled()
        return {"prompt": text, "original": prompt, "style": style, "by": by, **({"angle": angle} if angle else {})}

    def plan_regions(self, args):
        """✨ Plan the layout (Create → Regions): one sentence -> areas (layout, ratios, prompts) and the scene prompt.
        The prompt enhancer's small model writes one line per area; if its answer can't be used, the sentence's own
        position words are read (region_plan.from_words)."""
        import region_plan
        sentence = (args.get("prompt") or "").strip()
        if not sentence:
            raise UserError("Describe the picture first, e.g. “a knight on the left fighting a dragon on the right "
                            "under a stormy sky”.")
        if args.get("words_only") or not region_plan.needs_model(sentence):
            try:  # you said where things go: your places are used as they are
                return region_plan.plan(sentence)
            except ValueError as e:
                raise UserError(str(e))
        ram = total_ram_gb()
        import vlm
        if (0 < ram < 12 or (vlm.needs_room(ram) and vlm.ready())) and self.pipe is not None \
                and self.family in ("sdxl", "ernie", "flux", "flux2", "anima"):
            self.unload()  # 8 GB Macs (or 🧠 Inkling): a big image model and a language model don't fit together
        planners = []
        if vlm.ready():  # Qwen3.5 4B (the picture reader, if it's set up): far better plans than the 0.5B enhancer
            def big():
                q = region_plan.SYSTEM + "\n\n" + "\n\n".join(f"Description: {a}\n{b}" for a, b in region_plan.EXAMPLES)
                self.emit({"type": "status", "msg": f"Planning the layout with {vlm.label()}…"})
                return vlm.chat(q + f"\n\nDescription: {sentence}\n", emit=self.emit, cancel_event=self.cancel_event)
            planners.append((vlm.label(), big))
            planners.append((vlm.label(), lambda: vlm.chat(  # once more, if it kept the subjects together
                region_plan.SYSTEM + f"\n\nDescription: {sentence}\nGive every subject its own place line (at least "
                "two place lines).\n", emit=self.emit, cancel_event=self.cancel_event)))
        planners.append(("prompt enhancer", lambda: self.get_prompt_enhancer().plan_layout(sentence, cancel_event=self.cancel_event)))
        last = None
        for name, ask in planners:
            try:
                raw = ask()
            except Exception as err:  # not set up / offline before its first download: try the next one
                if self.cancel_event.is_set():
                    raise Cancelled()
                print(f"[regions] {name} unavailable:", err, flush=True)
                continue
            if self.cancel_event.is_set():
                raise Cancelled()
            print(f"[regions] {name} plan:", raw.replace("\n", " | ")[:400], flush=True)
            try:
                return dict(region_plan.plan(sentence, raw), planner=name)
            except ValueError as e:
                last = e
        raise UserError(str(last) if last else "Couldn't plan the layout: the planner models aren't available.")

    def _ernie_embeddings(self, spec, texts):
        """Lean mode: encode prompts with a temporarily loaded text encoder, then free it."""
        repo = spec["repo"]
        missing = [x for x in texts if (repo, x) not in self.embed_cache]
        if missing:
            import diffusers
            t = self.torch()
            if total_ram_gb() < 12 and self.pipe is not None:
                self.unload()  # 8 GB Macs: don't hold the image model while the text encoder is in memory
            self.emit({"type": "status", "msg": "Encoding prompt…"})
            te = diffusers.ErnieImagePipeline.from_pretrained(
                repo, transformer=None, vae=None, pe=None, pe_tokenizer=None, torch_dtype=t.bfloat16).to(self.device())
            for x in missing:
                self.embed_cache[(repo, x)] = te.encode_prompt(x, te._execution_device)[0].detach()
            del te
            gc.collect()
            if t.backends.mps.is_available():
                t.mps.empty_cache()
            if len(self.embed_cache) > 32:  # keep the cache small
                for k in list(self.embed_cache)[:-32]:
                    del self.embed_cache[k]
        return [self.embed_cache[(repo, x)] for x in texts]

    def _sdxl_embeddings(self, texts, family="sdxl"):
        """Your SDXL embeddings that the prompts name -> ([{"name", "file"}], True if the MLX engine can read them all:
        .safetensors files; .pt ones and DiffusionBee's use PyTorch)."""
        try:
            import embeddings as emb_scan
            rows = emb_scan.for_family(family)
        except Exception:  # noqa: BLE001
            return [], True
        used = [r for r in rows if any(re.search(r"(?<![\w-])" + re.escape(r["name"]) + r"(?![\w-])", t or "", re.IGNORECASE)
                                       for t in texts)]
        ok = all(str(r["file"]).lower().endswith(".safetensors") and r.get("source") != "diffusionbee" for r in used)
        return [{"name": r["name"], "file": str(r["file"])} for r in used], ok

    def _sdxl_vae_file(self, args, spec):
        """(name of the VAE to use or None, its file or None; False when the MLX engine can't read it)."""
        vae_used, _why = self._pick_vae(args.get("vae"), spec, spec["family"])
        if not vae_used:
            return None, None
        import vaes
        v = vaes.find(vae_used)
        if v is None or v["family"] != spec["family"] or not str(v["file"]).endswith(".safetensors"):
            return vae_used, False
        return vae_used, str(v["file"])

    def _sdxl_mlx_load(self, spec, model_id, msg):
        """Get the SDXL fast engine's worker ready with this model (the PyTorch model and other engines let go first)."""
        import sdxl_mlx
        if self.pipe is not None or self.enhancer is not None:
            self.unload(keep_sdxl=True)  # one big model in memory at a time
            self.enhancer = None
        for other in (self.mlx, self.moss):
            if other is not None:
                other.stop()
        if 0 < total_ram_gb() < 16:
            self.drop_helpers()
        if self.sdxl_mlx is None:
            self.sdxl_mlx = sdxl_mlx.SdxlMlxEngine(self.emit, self.cancel_event, self.pause_event)
        self.emit({"type": "status", "msg": f"Loading {spec['label']} on the fast engine (Apple GPU)…"})
        started = time.time()
        self.sdxl_mlx.request({"cmd": "load", **msg}, on_event=lambda ev: ev.get("type") == "status" and self.emit(ev))
        self.loaded_key = None  # (no PyTorch model loaded now)
        self.family = spec["family"]
        print(f"[timing] fast engine loaded {model_id} in {time.time() - started:.1f}s", flush=True)

    def _generate_sdxl_mlx(self, args, model_id, spec, prompts, negatives, originals, prompt_t, width, height, steps,
                           cfg, seeds, init_image, strength, clip_skip, keep=None, embs=(), hires=None, control=None,
                           ip=None, mask=None, outpaint=None, face=None, det=None, var=None):
        """SDXL / Pony / Illustrious and SD 1.5 on the Apple GPU (sdxl_mlx.py). Returns the saved pictures, or None to make them
        with PyTorch instead (files it can't read, a LoRA kind it doesn't know, or any error)."""
        import mlx_engine
        import sdxl_mlx
        from PIL import Image
        ram = total_ram_gb()
        vae_used, vae_file = self._sdxl_vae_file(args, spec)
        if vae_file is False:
            return None
        loras = []
        available = {l["name"]: l for l in lora_scan.all_loras(paths.LORAS_DIR)}
        for r in args.get("loras") or []:
            info = available.get(r.get("name"))
            if info is None:
                raise UserError(f"LoRA not found: {r.get('name')} (looked in {paths.LORAS_DIR})")
            if info["family"] not in (spec["family"], "unknown"):
                raise UserError(f"LoRA '{r['name']}' is for {info['family'].upper()}, but the model is "
                                f"{FAMILY_NAMES.get(spec['family'], spec['family'])}.")
            if not str(info["file"]).endswith(".safetensors"):
                return None
            loras.append([str(info["file"]), float(r.get("weight", 1.0))])
        fast = bool(args.get("fast")) and spec["family"] in FAST_LORAS
        if fast:  # ⚡ Fast mode: the LCM LoRA and its sampler, on the fast engine too
            loras.append([str(self._fast_lora_file(spec["family"])), 1.0])
        msg = sdxl_mlx.load_msg(spec, _slug, ram, vae_file)
        tried = (model_id, tuple(f for f, _w in loras), vae_file, tuple(e["file"] for e in embs))
        if msg is None or tried in self._sdxl_mlx_failed:
            print(f"[sdxl-mlx] PyTorch for {model_id}: " + ("its files aren't a kind it reads" if msg is None
                                                             else "it failed on this model earlier"), flush=True)
            return None
        sampler_id = "lcm" if fast else (args.get("sampler") or sdxl_mlx.DEFAULT_SAMPLER)
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        init_path = None
        if init_image is not None:
            init_path = tmp / f"sdxl_init_{os.getpid()}.png"
            init_image.resize((width, height), Image.LANCZOS).save(init_path)
        map_path, ctl_req = None, None
        if control:
            if tried + (control["file"],) in self._sdxl_mlx_failed:
                return None
            import controlnet as cnet
            if (0 < ram < 16 and not control.get("already_map") and cnet.map_kind(control["type"]) == "depth"
                    and cnet.depth_is_big(control.get("depth_model") or "small")):
                # 8 GB Macs: the Large depth model (1.3 GB) needs the picture model out of memory while it works
                if self.sdxl_mlx is not None:
                    self.sdxl_mlx.stop()
                if self.pipe is not None:
                    self.unload(keep_sdxl=True)
            cmap = self.control_map(control["type"], control["src"], width, height, bool(control.get("already_map")),
                                    control.get("depth_model") or "small")
            if 0 < ram < 16 and (self.depth_estimator is not None or self.pose_detector is not None):
                self.depth_estimator = None  # (8 GB Macs: the map is made; the depth / pose model would crowd the GPU)
                self.pose_detector = None
                self.release_memory()
            map_path = tmp / f"sdxl_map_{os.getpid()}.png"
            cmap.convert("RGB").resize((width, height), Image.LANCZOS).save(map_path)
            ctl_req = {"file": control["file"], "map": str(map_path), "mode": control.get("mode"),
                       "scale": float(control.get("scale") if control.get("scale") is not None else 1.0),
                       "start": float(control.get("start") or 0.0),
                       "end": float(control.get("end") if control.get("end") is not None else 1.0),
                       **({"bits": 8} if spec["family"] == "sdxl" and 0 < ram < 16 else {})}
            tried = tried + (control["file"],)
        mask_path = None
        if mask is not None and init_path:  # 🖌 inpaint / ↔ expand: the painted (or new) part is drawn, the rest kept
            mask_path = tmp / f"sdxl_mask_{os.getpid()}.png"
            mask.convert("L").save(mask_path)
        ip_req = None
        if ip:  # 🖼 the picture's CLIP embeddings are made here (once), its tokens and attention there
            if tried + (ip["file"],) in self._sdxl_mlx_failed:
                return None
            ip_req = {"file": ip["file"], "embeds": str(self._ip_embeds(ip["picture"], ip["plus"])),
                      "scale": float(ip.get("scale", 0.6)), "take": ip.get("take") or "all",
                      **({"bits": 8} if spec["family"] == "sdxl" and 0 < ram < 16 else {})}
            tried = tried + (ip["file"],)
        face_req = None
        if face:  # 👤 FaceID Plus v2: the identity, and the face picture's CLIP features (Plus v2 reads both)
            import numpy as np
            if ip_req:  # (with the face, both go in at plain strengths, as with PyTorch)
                ip_req["take"] = "all"
            clip = np.load(self._ip_embeds(face["crop"], True))
            fe = paths.HOME / "tmp" / "ip_embeds" / f"face_{os.getpid()}.npz"
            emb = np.asarray(face["emb"], np.float32).reshape(1, -1)
            np.savez(fe, cond=emb, uncond=np.zeros_like(emb), clip=clip["cond"], clip_uncond=clip["uncond"])
            face_req = {"file": face["file"], "embeds": str(fe), "scale": float(face["scale"]), "take": "all"}
            tried = tried + (face["file"],)
        results = []
        n = len(seeds)
        try:
            self._sdxl_mlx_load(spec, model_id, msg)
            for i in range(n):
                self.wait_if_paused()
                if self.cancel_event.is_set():
                    raise Cancelled()
                out = tmp / f"sdxl_mlx_{os.getpid()}_{i}.png"
                self.emit({"type": "status", "msg": f"Generating image {i + 1} of {n} (fast engine)…"})
                started = time.time()

                def on_event(ev, _i=i):
                    t = ev.get("type")
                    if t == "progress":
                        self.emit({"type": "progress", "image": _i + 1, "images": n, "step": ev["step"], "steps": ev["steps"]})
                    elif t == "preview":
                        self.emit({"type": "preview", "image": _i + 1, "src": ev["src"]})
                    elif t == "status":
                        self.emit(ev)

                self.skip_event.clear()
                req = {"cmd": "generate", "prompt": prompts[i], "negative_prompt": negatives[i], "width": width,
                       "height": height, "steps": steps, "cfg": cfg, "seed": seeds[i], "sampler": sampler_id,
                       "clip_skip": clip_skip, "loras": loras, "cfg_rescale": float(args.get("cfg_rescale") or 0),
                       "embeddings": list(embs), **({"freeu": FREEU[spec["family"]]} if args.get("freeu") else {}),
                       "preview": self.previews, "out": str(out), "seamless": bool(args.get("seamless"))}
                if init_path:
                    req.update(init_image=str(init_path), strength=strength)
                if ip_req or face_req:
                    req["ips"] = [x for x in (ip_req, face_req) if x]
                if var:  # 🎲 Small change: this seed's noise nudged towards another seed's
                    req.update(var_seed=(var[0] + i) % 2**32, var_strength=var[1])
                if mask_path:
                    req["mask"] = str(mask_path)
                if ctl_req:
                    req["control"] = ctl_req
                elif 0 < ram < 16:
                    req["drop_controlnet"] = True  # (8 GB Macs: a ControlNet from an earlier picture gives its memory back)
                try:
                    self.sdxl_mlx.request(req, on_event=on_event, skip_event=self.skip_event)
                except mlx_engine.CancelledError:
                    if self.skip_event.is_set() and not self.cancel_event.is_set():
                        self.skip_event.clear()
                        self.emit({"type": "status", "msg": f"Skipped image {i + 1} of {n}"})
                        self.emit({"type": "skipped", "image": i + 1, "images": n})
                        continue
                    raise
                image = Image.open(out).convert("RGB")
                image.load()
                if mask is not None and not outpaint:
                    # as with PyTorch: everything outside the mask kept exactly, the painted part's light matched
                    base = init_image if init_image.size == image.size else init_image.resize(image.size, Image.LANCZOS)
                    m = mask if mask.size == image.size else mask.resize(image.size, Image.LANCZOS)
                    try:
                        import color_match
                        image = color_match.match_to_original(image, base, m)
                    except Exception as e:  # noqa: BLE001
                        print("[engine] colour match skipped:", e, flush=True)
                    image = Image.composite(image, base, m.convert("L"))
                hires_info = None
                if hires and not init_path:  # 🔍 Hi-res fix: the picture made bigger, then redrawn at that size
                    plan = _hires_plan(image.width, image.height, hires, steps, spec["family"])
                    hires_info = plan
                    if "skipped" not in plan:
                        hw, hh = plan["size"]
                        self.emit({"type": "status", "msg": f"Hi-res fix: redrawing at {hw}×{hh} (fast engine)…"})
                        image.resize((hw, hh), Image.LANCZOS).save(out)
                        self.sdxl_mlx.request(dict({k: v for k, v in req.items() if k not in ("control", "drop_controlnet")},
                                                   width=hw, height=hh, init_image=str(out), strength=plan["strength"],
                                                   steps=int(math.ceil(plan["steps"] / plan["strength"]))),
                                              on_event=on_event, skip_event=self.skip_event)
                        image = Image.open(out).convert("RGB")
                        image.load()
                det_info = None
                if det:  # 👤 Face detailer: each face redrawn bigger, as a masked redraw on the fast engine too
                    image, det_info = self._face_detail_mlx(image, det, req, prompts[i], steps, cfg, seeds[i], out,
                                                            on_event, spec["family"])
                try:
                    out.unlink()
                except OSError:
                    pass
                secs = time.time() - started
                print(f"[timing] fast engine image {i + 1}/{n}: {secs:.1f}s for {steps} steps at {width}x{height} "
                      f"({secs / max(1, steps):.2f}s/step)", flush=True)
                face_info = None
                if args.get("restore_faces"):
                    image, face_info = self._restore_faces(image, args)
                if keep is not None:
                    keep.append(image)
                settings = {
                    "model": model_id, "prompt": prompts[i], "negative_prompt": negatives[i],
                    "width": image.width, "height": image.height, "steps": steps, "cfg": cfg,
                    "sampler": sampler_id, "seed": seeds[i], "engine": "mlx", "clip_skip": clip_skip,
                    **({"fast": True} if fast else {}),
                    **({"vae": vae_used} if vae_used else {}), **({"vae_auto": True} if not args.get("vae") else {}),
                    "loras": [{"name": l["name"], "weight": float(l.get("weight", 1.0))} for l in args.get("loras") or []],
                    "seconds": round(secs, 1),
                }
                if var:
                    settings.update(var_seed=(var[0] + i) % 2**32, var_strength=var[1])
                if args.get("seamless"):
                    settings["seamless"] = True  # 🧱
                if originals[i] != prompts[i]:
                    settings["original_prompt"] = originals[i]
                if args.get("enhance_prompt"):
                    settings["enhance_prompt"] = True
                if prompt_t != originals[i]:
                    settings["prompt_template"] = prompt_t
                if init_path:
                    settings.update(init_image=str(args["init_image"]), strength=strength)
                if mask is not None:
                    settings["inpaint"] = ({"outpaint": {k: outpaint.get(k, 0) for k in ("left", "right", "top", "bottom")}}
                                           if outpaint else {"only_masked": False, "mask_blur": args.get("mask_blur", 4)})
                if float(args.get("cfg_rescale") or 0) > 0:
                    settings["cfg_rescale"] = float(args["cfg_rescale"])
                if args.get("freeu"):
                    settings["freeu"] = True
                if hires_info:
                    settings["hires"] = hires_info
                if control:
                    settings["control"] = {k: control.get(k) for k in ("type", "scale", "start", "end", "already_map")}
                if ip:
                    settings["ip_adapter"] = {"image": str(ip["image"]), "scale": float(ip.get("scale", 0.6)),
                                              "kind": ip.get("kind", "style"), "take": ip.get("take") or "all"}
                if face:
                    settings["face_id"] = {"image": str(face["image"]), "scale": face["scale"]}
                if det_info:
                    settings["face_detailer"] = det_info
                if face_info:
                    settings["face_restore"] = face_info
                if args.get("grid_cell"):
                    settings["grid_cell"] = args["grid_cell"]
                if init_image is not None and not outpaint:  # 🎨 🌗
                    image = self._redraw_finish(image, args, mask)
                path = self._save(image, settings)
                settings.update(look_info(args))
                kind = ("outpaint" if outpaint else "inpaint") if mask is not None else \
                    ("img2img" if (init_path or control) else "generated")
                record = self.library.add_image(path, settings, kind=kind)
                record["thumb"] = str(thumbs.make(record["id"], path, image) or "") or None
                record = self._people_check(self._content_check(record, image), image)
                results.append(record)
                self.emit({"type": "image", "record": record})
            return results
        except mlx_engine.CancelledError:
            raise Cancelled()
        except mlx_engine.EngineError as e:
            print(f"[sdxl-mlx] failed on {model_id}, using PyTorch instead: {e}", flush=True)
            self._sdxl_mlx_failed.add(tried)
            self.sdxl_mlx.stop()  # give its memory back before PyTorch loads the model
            if results:
                raise UserError(f"The fast engine stopped after {len(results)} picture(s): {e}")
            self.emit({"type": "status", "msg": "The fast engine couldn't make this one; using the standard engine…"})
            return None
        finally:
            for f in (init_path, map_path, mask_path):
                if f:
                    try:
                        f.unlink()
                    except OSError:
                        pass

    @staticmethod
    def _keep_from(keep, recs):
        """🔬 Compare: the pictures the fast engine, MOSS, H3 and Anima saved, into `keep` (those paths return records
        only; with nothing kept every Compare with Z-Image, FLUX… ended in "no images")."""
        if keep is not None:
            from PIL import Image
            for r in recs or []:
                p = r.get("path") if isinstance(r, dict) else None
                if p and os.path.exists(p) and not str(p).lower().endswith((".mp4", ".mov", ".gif")):
                    try:
                        with Image.open(p) as im:
                            keep.append(im.convert("RGB").copy())
                    except OSError:
                        pass
        return recs

    def generate(self, args, force=False, low_memory=False, keep=None):
        """Make images. Modes: text to image (Create), image to image, ControlNet, inpaint (mask), outpaint
        (expand the canvas). Extras: Hi-res fix, face detailer, image prompt (IP-Adapter), wildcards,
        long/weighted prompts, CLIP skip.
        keep: optional list; the PIL images are appended to it (used by the comparison grid)."""
        if isinstance(args.get("loras"), list) and any(isinstance(l, dict) and l.get("on") is False for l in args["loras"]):
            args = {**args, "loras": [l for l in args["loras"] if not (isinstance(l, dict) and l.get("on") is False)]}  # 🎚 off
        from PIL import Image
        import wildcards
        import prompt_edit
        import prompt_weights
        model_id = args["model"]
        models = all_models()
        if model_id not in models:
            raise UserError(f"Unknown model: {model_id}")
        spec = models[model_id]
        d = spec["defaults"]
        family = spec["family"]
        is_sd = family in ("sd15", "sdxl") and spec.get("engine") != "mlx"
        rg0 = args.get("regions") if isinstance(args.get("regions"), dict) else None
        area_loras = rg0 and any(isinstance(x, list) and any(isinstance(l, dict) and l.get("name") and l.get("on") is not False for l in x)
                                 for x in (rg0.get("loras") or []))
        if (rg0 and rg0.get("on", True) and spec.get("engine") == "mlx" and not args.get("_raw")
                and (family in REGIONS_BY_PARTS or (family == "moss" and area_loras))  # (🎚 MOSS: by parts for areas' LoRAs)
                and not args.get("init_image") and len([x for x in rg0.get("prompts") or [] if isinstance(x, str) and x.strip()]) >= 2):
            return self.regions_by_parts(args, force=force)
        layout = None
        if rg0 and rg0.get("on", True) and family in ("flux3", "ideogram4", "moss") and not args.get("_raw"):
            # FLUX 3, Ideogram 4 and MOSS-Image place things themselves from boxes written into the prompt: no extra
            # passes, the areas (or the boxes you drew) just become their layout (after ✨ Enhance, below)
            layout, args = rg0, {**args, "regions": None}
        if spec.get("flux_fill"):  # 🖌 FLUX.1 Fill (picked in Image to image → Inpaint / Expand): its own way
            if not (args.get("mask") or isinstance(args.get("outpaint"), dict)):
                raise UserError(f"{spec['label']} only fills a painted area or an expanded canvas: use it in Image to "
                                "image (paint an area, or ↔ Expand). Pick another model to make whole pictures.")
            rec = self._flux_fill_edit(args, model_id, spec)
            return rec if args.get("_return_image") else [rec]  # (generate hands back a list of records)
        if spec.get("inpaint") and not (args.get("mask") or isinstance(args.get("outpaint"), dict)):
            raise UserError(f"{spec['label']} is an inpainting model: it only fills in painted areas. It's used by "
                            "Image to image → Inpaint and Expand; pick another model to make or change whole pictures.")

        width = int(args.get("width") or d["width"])
        height = int(args.get("height") or d["height"])
        steps = int(args.get("steps") or d["steps"])
        cfg = float(args.get("cfg") if args.get("cfg") not in (None, "") else d["cfg"])
        n = max(1, min(int(args.get("num_images") or 1), 100))  # the Images slider goes to 25; typed amounts up to 100
        seed = args.get("seed")
        try:
            seed = int(seed) if seed not in (None, "") else -1
        except (TypeError, ValueError):
            raise UserError("The seed must be a whole number (or -1 for random).")
        seed = random.randint(0, 2**32 - 1) if seed < 0 else seed % 2**32
        prompt_t = args.get("prompt") or ""
        negative_t = args.get("negative_prompt") or ""
        if not prompt_t.strip():
            raise UserError("Type a prompt first.")

        def open_image(path, what):
            import pictures
            try:
                path = pictures.prepare(path)  # HEIC, TIFF, RAW… are converted by macOS first
                return Image.open(path).convert("RGB")
            except pictures.PictureError as e:
                raise UserError(f"Couldn't open the {what}: {e}")
            except Exception:
                raise UserError(f"Couldn't open the {what}.")

        # image-to-image
        init_image, strength = None, None
        if args.get("init_image"):
            klein_paint = family == "flux2" and spec.get("engine") == "mlx" and bool(args.get("mask"))  # 🖌 Inpaint with Klein (mlx_inpaint)
            if not is_sd and family not in ("anima", "h3") and not klein_paint and not (spec.get("engine") == "mlx" and family not in ("flux2", "flux3", "fibo2")):
                raise UserError("Image-to-image works with SD 1.5, SDXL, Anima and the fast-engine models. "
                                "For FLUX.2 or FLUX 3 Klein use ✨ Edit with words; FIBO 2 only makes new pictures here.")
            init_image = open_image(args["init_image"], "start image for image-to-image")
            strength = max(0.05, min(1.0, float(args.get("strength", 0.6))))

        # outpaint: a bigger canvas with the picture inside; the new area gets filled in
        mask = None
        outpaint = args.get("outpaint") if isinstance(args.get("outpaint"), dict) else None
        if outpaint and init_image is not None:
            import detailer
            pads = {k: max(0, int(outpaint.get(k) or 0)) for k in ("left", "right", "top", "bottom")}
            if not any(pads.values()):
                raise UserError("Choose how far to expand the picture (at least one side).")
            init_image, mask = detailer.outpaint_canvas(init_image, **pads)
            strength = 1.0  # the new area starts from scratch
        elif args.get("mask") and init_image is not None:
            import detailer
            try:
                mask = detailer.decode_mask(args["mask"], init_image.size)
            except Exception:
                raise UserError("Couldn't read the painted mask.")
            if not mask.getbbox():
                raise UserError("Paint over the part you want to change first.")
            mask = detailer.soften(mask, float(args.get("mask_blur", 4)))
        if init_image is not None and (args.get("use_init_size") or outpaint):
            width, height = init_size(init_image.width, init_image.height, family, args.get("max_side"),
                                      float(args.get("size_scale") or 1))

        # ControlNet (Image to image tab): follow a control map made from an image
        control = args.get("control") if isinstance(args.get("control"), dict) and (args.get("control") or {}).get("type") else None
        control_src = None
        cnet_union, cnet_mode = False, None
        if control:
            if mask is not None:
                raise UserError("Inpainting/expanding and ControlNet can't be combined yet: switch one off.")
            import controlnet as cnet
            if not cnet.is_known(control["type"]):
                raise UserError(f"Unknown ControlNet type: {control['type']}")
            cn_fam = cnet.family_of(control["type"])
            if not is_sd or family != cn_fam:
                names = {"sd15": "an SD 1.5", "sdxl": "an SDXL (or Pony, Illustrious, NoobAI)"}
                raise UserError(f"This ControlNet is made for {names.get(cn_fam, 'another type of')} model, so it can't be "
                                f"used with {spec.get('label') or model_id}. Pick {names.get(cn_fam, 'a matching')} model, "
                                "or a ControlNet made for this one.")
            src_path = args.get("control_image") or args.get("init_image")
            if not src_path:
                raise UserError("Add an image for the ControlNet to follow.")
            control_src = open_image(src_path, "ControlNet image")
            cnet_union = cnet.is_union(control["type"])
            cnet_mode = cnet.union_mode(control["type"]) if cnet_union else None
            if args.get("use_init_size") and init_image is None:
                scale = min(1.0, _max_side(family) / max(control_src.size))
                width, height = int(control_src.width * scale), int(control_src.height * scale)

        # CLIP skip (A1111 numbering: 1 = off, 2 = skip the last text-encoder layer, ...). SD 1.5 and SDXL only.
        try:
            clip_skip = int(args.get("clip_skip") or 1)
        except (TypeError, ValueError):
            clip_skip = 1
        clip_skip = max(1, min(12, clip_skip)) if is_sd else 1
        if family == "sdxl":
            clip_skip = max(2, clip_skip)  # SDXL always reads the second-to-last layer: that *is* "CLIP skip 2"
        extra_skip = clip_skip - (2 if family == "sdxl" else 1)  # diffusers' clip_skip
        mult = 8 if family in ("sd15", "sdxl", "sd2") else 16  # the newer models' sizes go in steps of 16
        width, height = max(mult * 8, width - width % mult), max(mult * 8, height - height % mult)

        # extras
        hires = args.get("hires") if isinstance(args.get("hires"), dict) and args["hires"].get("on") else None
        if hires and (not is_sd or init_image is not None or control):
            hires = None  # Hi-res fix is for text to image with SD 1.5 / SDXL
        det = args.get("face_detailer") if isinstance(args.get("face_detailer"), dict) and args["face_detailer"].get("on") else None
        if det and not is_sd:
            det = None
        ip = args.get("ip_adapter") if isinstance(args.get("ip_adapter"), dict) and args["ip_adapter"].get("image") else None
        ip_image = None
        if ip:
            if not is_sd:
                raise UserError("Image prompts (IP-Adapter) work with SD 1.5 and SDXL models.")
            ip_image = open_image(ip["image"], "image prompt picture")
        # 👤 Keep the face (Style transfer, SD 1.5): IP-Adapter FaceID Plus v2 with the person's identity
        fid = args.get("face_id") if isinstance(args.get("face_id"), dict) and args["face_id"].get("image") else None
        face_pack = None
        if fid:
            if family != "sd15" or not is_sd:
                raise UserError("👤 Keep the face works with SD 1.5 models here: pick one (or ✨ Edit model).")
            det = None  # (the face detailer would redraw the face without the identity)
            import detailer
            import face_id as _fid
            if self.face_finder is None:
                self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
                self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
            try:
                emb, face_crop, _box = _fid.identity(self.face_finder.net, open_image(fid["image"], "face picture"),
                                                     emit=self.emit)
            except ValueError as e:
                raise UserError(str(e))
            face_pack = {"emb": emb, "crop": face_crop, "scale": max(0.0, min(1.5, float(fid.get("scale", 0.8))))}
        # 👤 Keep the face on 16 GB+ Macs (SDXL): InstantID redraws the picture lightly with the person's identity
        iid = args.get("instant_id") if isinstance(args.get("instant_id"), dict) and args["instant_id"].get("image") else None
        iid_pack = None
        if iid:
            if family != "sdxl" or not is_sd:
                raise UserError("InstantID works with SDXL models: pick one (or ✨ Edit model).")
            if ip or fid:
                raise UserError("InstantID can't be combined with an image prompt here.")
            det = None
            import detailer
            import instant_id as _iid
            if self.face_finder is None:
                self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
                self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
            person = open_image(iid["image"], "face picture")
            try:
                emb, kps = _iid.face_info(self.face_finder.net, person, emit=self.emit)
            except ValueError as e:
                raise UserError(str(e))
            import numpy as _np
            kps = kps * _np.array([width / person.width, height / person.height], _np.float32)  # into the new picture
            iid_pack = {"emb": emb, "kps": _iid.draw_kps((width, height), kps),
                        "scale": max(0.0, min(1.5, float(iid.get("scale", 0.8)))),
                        "cn_scale": max(0.0, min(1.5, float(iid.get("cn_scale", 0.8)))), "holder": {}}
            control = None  # (IdentityNet is the ControlNet)
            cnet_union, cnet_mode = False, None

        # 👤 PhotoMaker V2 (SDXL): your person from 1–4 photos (photomaker_v2.py)
        pmk = args.get("photomaker") if isinstance(args.get("photomaker"), dict) else None
        pmk_photos = [str(x) for x in (pmk or {}).get("images") or [] if x][:4]
        pm_pack = None
        if pmk_photos:
            if family != "sdxl" or not is_sd:
                raise UserError("👤 PhotoMaker works with SDXL models: pick one at the top.")
            if init_image is not None or mask is not None or control or ip or fid or iid:
                raise UserError("👤 PhotoMaker makes new pictures from words: switch off the start picture, mask, "
                                "ControlNet, Instant look and Keep the face (it's its own way of keeping a face).")
            import detailer
            import instant_id as _iid
            import photomaker_v2 as _pm
            import net as _net
            try:
                _pm.prepare(self.emit, allow_download=_net.is_online())
            except ValueError as e:
                raise UserError("👤 PhotoMaker: " + str(e))
            if self.face_finder is None:
                self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
                self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
            photos, ids = [], []
            for k, ph in enumerate(pmk_photos):
                pic = open_image(ph, f"photo {k + 1} of the person")
                try:
                    emb, _kps = _iid.face_info(self.face_finder.net, pic, emit=self.emit if not k else None)
                except ValueError:
                    raise UserError(f"👤 PhotoMaker: no clear face in photo {k + 1}: use photos where the face is clear "
                                    "and not too small.")
                photos.append(pic)
                ids.append(emb)
            pm_pack = {"photos": photos, "ids": ids, "style": float(20 if pmk.get("style") is None else pmk["style"]), "cache": {}}

        # per-image prompts: wildcards ({a|b}, __file__) pick from each image's seed
        seeds = [(seed + i) % 2**32 for i in range(n)]
        # 🎲 Small change (variation seed, SD 1.5 / SDXL): -1 picks one; strength 0 leaves the picture as it was
        var_strength = max(0.0, min(1.0, float(args.get("var_strength") or 0)))
        var_seed = int(args.get("var_seed") if args.get("var_seed") not in (None, "", -1) else random.randrange(2**32)) % 2**32
        var_on = bool(is_sd and var_strength > 0)
        prompts = [wildcards.for_image(prompt_t, s) for s in seeds]
        negatives = [wildcards.for_image(negative_t, s) for s in seeds]
        # Pony / Illustrious / NoobAI: their quality tags (Create → "add quality tags", on by default)
        flavor = model_flavor(spec, model_id)
        if flavor and args.get("quality_tags", True):
            qt = QUALITY_TAGS[flavor]
            prompts = [add_quality_tags(x, qt["prompt"]) for x in prompts]
            negatives = [add_quality_tags(x, qt["negative"]) for x in negatives]
        originals = list(prompts)
        if args.get("enhance_prompt"):  # before the image model loads, to keep memory low
            done = {}
            for i, p in enumerate(prompts):
                if p not in done:
                    done[p] = self.enhance_prompt({"prompt": p, "width": width, "height": height, "family": family,
                                                   "writer": args.get("enhance_writer") or "auto"})["prompt"]
                    self.emit({"type": "enhanced_prompt", "prompt": done[p], "original": p})
                prompts[i] = done[p]
        if layout:
            import regions as _rg
            prompts = [_rg.layout_prompt(family, p, layout, width, height) for p in prompts]
        if self.cancel_event.is_set():
            raise Cancelled()

        if spec.get("h3"):
            return self._keep_from(keep, self._generate_h3(args, model_id, spec, prompts, width, height, n, seed,
                                                           originals, force=force))
        if spec.get("moss"):
            if init_image is not None:  # 🖼 image to image / 🖌 inpaint on MOSS-Image (moss_worker._INIT)
                args = {**args, "_moss_init": {"image": init_image, "strength": strength, "mask": mask}}
            return self._keep_from(keep, self._generate_moss(args, model_id, spec, prompts, negatives, width, height,
                                                             steps, cfg, n, seed, originals, force=force))
        if spec.get("engine") == "mlx":
            if mask is not None and init_image is not None and not outpaint:
                import mlx_inpaint
                if family not in mlx_inpaint.FAMILIES:
                    raise UserError(f"{spec['label']} can't fill in a painted area yet: pick Z-Image Turbo, an SD 1.5 / SDXL model, "
                                    "or ✨ Edit with words (FLUX.2 Klein) with the area painted.")
                args = {**args, "_mlx_mask": mask, "strength": strength}  # 🖌 the painted area, drawn by a model not made for it
            return self._keep_from(keep, self._generate_mlx(args, model_id, spec, prompts, negatives, width, height,
                                                            steps, cfg, n, seed, originals, force=force))
        if family == "dreamlite2":
            return self._keep_from(keep, self._generate_dreamlite2(args, model_id, spec, prompts, negatives, originals,
                                                                   width, height, steps, cfg, seeds, init_image, force=force))
        if family == "anima":
            return self._keep_from(keep, self._generate_anima(args, model_id, spec, prompts, negatives, originals, width,
                                                              height, steps, cfg, seeds, init_image, strength, force=force))

        import platform_info
        if family in ("sd15", "sdxl") and is_sd and not args.get("_raw") and platform_info.has_mlx():
            # ⚡ SDXL / Pony and SD 1.5 on the Apple GPU (MLX), like DiffusionBee: Create and Change it. Whatever it can't do yet,
            # or any picture where it fails, is made with PyTorch below.
            import sdxl_mlx
            embs, embs_ok = self._sdxl_embeddings(prompts + negatives, family)
            cn_file = None
            if control:
                import controlnet as cnet
                cn_file = cnet.mlx_file(control["type"])
            ip_fast = self._ip_mlx(ip, family) if ip else None
            face_fast = self._faceid_mlx() if face_pack is not None and family == "sd15" else None
            import capabilities  # 📋 one table of what the fast engine can do (Create's 🔥 / 🐌 line reads it too)
            why = sdxl_mlx.why_not(args, capabilities.sd_used({
                "control": control, "control_fast": cn_file, "ip": ip, "ip_fast": ip_fast,
                "instant_id": iid, "face_id": fid, "face_fast": face_fast,
                "mask": mask is not None, "only_masked": args.get("only_masked"), "outpaint": outpaint,
                "inpaint_model": spec.get("inpaint"), "regions": capabilities.region_prompts_on(rg0),
                "prompt_editing": any(prompt_edit.has_edits(p) for p in prompts),
                "layout": layout, "pt_embedding": not embs_ok}))
            if why is None:
                ctl = None
                if control:  # 🕹 the map is made here (depth / pose models run in PyTorch), the ControlNet runs there
                    import controlnet as cnet
                    ctl = {"file": cn_file, "type": control["type"], "src": control_src,
                           "mode": cnet.union_mode(control["type"]) if cnet.is_union(control["type"]) else None}
                    ctl.update({k: control.get(k) for k in ("scale", "start", "end", "already_map", "depth_model")})
                res = self._generate_sdxl_mlx(args, model_id, spec, prompts, negatives, originals, prompt_t, width, height,
                                              steps, cfg, seeds, init_image, strength, clip_skip, keep, embs, hires,
                                              control=ctl, ip=dict(ip_fast, picture=ip_image) if ip_fast else None,
                                              mask=mask, outpaint=outpaint,
                                              face=dict(face_pack, file=face_fast, image=fid["image"]) if face_fast else None,
                                              det=det, var=(var_seed, var_strength) if var_on else None)
                if res is not None:
                    return res
            else:
                print(f"[sdxl-mlx] PyTorch for this picture: {why}", flush=True)
                self.emit({"type": "job_engine", "engine": "torch", "why": why})
        if self.sdxl_mlx is not None:
            self.sdxl_mlx.stop()  # only one copy of a big model in memory
        if control and not control.get("already_map") and 0 < total_ram_gb() < 16:
            import controlnet as cnet
            if cnet.map_kind(control["type"]) == "depth" and cnet.depth_is_big(control.get("depth_model") or "small"):
                # 8 GB Macs: the bigger depth readers need the image model out of memory, so the map is made first
                control = dict(control, _map=self.control_map(control["type"], control_src, width, height, False,
                                                              control.get("depth_model")))

        lean = self.is_lean(spec)
        lean_enc = {}
        if lean:
            texts = sorted(set(prompts) | (set(negatives) if cfg > 1 else set()))
            for text, emb in zip(texts, self._ernie_embeddings(spec, texts)):
                lean_enc[text] = emb

        self.load(model_id, force=force, low_memory=low_memory)
        if is_sd:  # 🧱 Seamless: every edge wraps around, so the picture tiles (textures, patterns, wallpapers)
            _set_seamless(self.pipe, bool(args.get("seamless")))
        if self.cancel_event.is_set():  # stopped while the model was loading
            raise Cancelled()
        vae_used, vae_why = self._pick_vae(args.get("vae"), spec, family) if is_sd else (None, "")
        self._apply_vae(vae_used, family)
        fast = bool(args.get("fast")) and family in FAST_LORAS and mask is None
        extra = [(FAST_ADAPTER, self._fast_lora_file(family), 1.0, "Fast mode (LCM)")] if fast else None
        if pm_pack is not None:  # 👤 PhotoMaker's own LoRA for SDXL's UNet
            import photomaker_v2 as _pm
            extra = (extra or []) + [("photomaker_v2", _pm.lora_file(), 1.0, "PhotoMaker V2")]
        self.apply_loras(args.get("loras") or [], extra=extra)
        if hires is not None:  # 🔍 the refiner LoRAs swap in for the Hi-res fix pass, then these come back
            hires = dict(hires, _main=(args.get("loras") or [], extra))
        if pm_pack is not None:  # its ID encoder: the person's embeddings for each prompt, then it's let go
            import photomaker_v2 as _pm
            self.emit({"type": "status", "msg": "👤 PhotoMaker: reading the person from your photos…"})
            pm_dtype = self.pipe.text_encoder_2.dtype  # (the UNet may be 8-bit; the text side is float16)
            enc, _t = _pm.load_encoder(self.device(), pm_dtype)
            try:
                for k in range(n):
                    if prompts[k] not in pm_pack["cache"]:
                        try:
                            pm_pack["cache"][prompts[k]] = _pm.embeddings(self.pipe, enc, pm_pack["photos"], pm_pack["ids"],
                                                                          prompts[k], negatives[k], cfg > 1, self.device(),
                                                                          pm_dtype)
                        except ValueError as e:
                            raise UserError("👤 PhotoMaker: " + str(e))
            finally:
                del enc
                self.release_memory()
        if is_sd:
            self._set_ip_adapter(ip.get("kind", "style") if ip else None, face=face_pack is not None,
                                 instantid=iid_pack is not None)
        for i in range(n):
            prompts[i], negatives[i] = self.apply_embeddings(prompts[i], negatives[i])
        sampler_req = "lcm" if fast else args.get("sampler")
        scheduler, sampler_id = samplers.build_scheduler(self.family, sampler_req, self.base_scheduler_config)

        pipe = self.pipe
        control_map = None
        if iid_pack is not None:  # 👤 InstantID: IdentityNet on the face points
            pipe = self._instantid_pipe(init_image is not None, iid_pack["holder"])
            control_map = iid_pack["kps"]
            control = {"type": "instantid", "scale": iid_pack["cn_scale"], "start": 0.0, "end": 1.0}
            if init_image is not None:
                init_image = init_image.resize((width, height))
        elif control:
            pipe, control_map = self._controlnet_pipe(control, control_src, init_image is not None, width, height)
            if init_image is not None:
                init_image = init_image.resize((width, height))
        elif mask is not None:
            pipe = self._inpaint_pipe()
            init_image = init_image.resize((width, height), Image.LANCZOS)
            mask = mask.resize((width, height), Image.LANCZOS)
        elif init_image is not None:
            pipe = self._i2i_pipe()
            init_image = init_image.resize((width, height))
        if scheduler is not None:
            pipe.scheduler = scheduler
        self._tune_for_size(pipe, width, height)
        self._warn_if_short_of_memory(family)
        if iid_pack is not None:
            try:
                self.pipe.set_ip_adapter_scale(iid_pack["scale"])
            except Exception as e:
                print("[engine] couldn't set the InstantID strength:", e, flush=True)
        elif face_pack is not None:  # 👤 the style picture's adapter first (if any), then FaceID
            try:
                self.pipe.set_ip_adapter_scale(([float(ip.get("scale", 0.6))] if ip else []) + [face_pack["scale"]])
            except Exception as e:
                print("[engine] couldn't set the FaceID strength:", e, flush=True)
        elif ip:
            try:
                self.pipe.set_ip_adapter_scale(ip_scale(family, float(ip.get("scale", 0.6)), ip.get("take")))
            except Exception as e:
                print("[engine] couldn't set image prompt strength:", e, flush=True)
        if is_sd:  # ✨ FreeU (SD 1.5 / SDXL): a free detail boost inside the model, no extra time
            try:
                if args.get("freeu"):
                    pipe.enable_freeu(**FREEU[family])
                elif hasattr(pipe, "disable_freeu"):
                    pipe.disable_freeu()
            except Exception as e:  # noqa: BLE001
                print("[engine] FreeU skipped:", e, flush=True)

        import prompt_weights
        emb_cache = {}

        def text_args(p, ng):
            """prompt/negative as the pipeline wants them: plain text, or embeddings for long/weighted prompts."""
            if is_sd and prompt_weights.needs_custom(p, ng, self.pipe.tokenizer):
                key = (p, ng, clip_skip)
                if key not in emb_cache:
                    emb_cache.clear()  # keep only one set (they hold memory)
                    emb_cache[key] = prompt_weights.encode(self.pipe, family, p, ng, clip_skip, cfg)
                return dict(emb_cache[key])
            out = {"prompt": p, "negative_prompt": ng}
            if extra_skip > 0:
                _clip_skip_compat(self.pipe)
                out["clip_skip"] = extra_skip  # diffusers counts the layers skipped (A1111's 2 = diffusers' 1)
            return out

        t = self.torch()
        # 🗺 Regional prompts: each area of the picture follows its own prompt (SD 1.5 / SDXL)
        reg_proc = None
        rg = args.get("regions") if isinstance(args.get("regions"), dict) else None
        rg_prompts = [p_.strip() for p_ in (rg or {}).get("prompts") or [] if isinstance(p_, str) and p_.strip()]
        if rg and len(rg_prompts) >= 2:
            if not is_sd:
                raise UserError("Regional prompts work with SD 1.5 and SDXL models.")
            if ip_image is not None:
                raise UserError("Regional prompts and an image prompt (IP-Adapter) can't be combined yet: switch one off.")
            import regions
            boxes = regions.parse_layout(rg.get("layout") or "cols", rg.get("ratios") or "", len(rg_prompts))
            # each area follows its own prompt; the main prompt reaches it through the "keep one scene" blend
            # (adding the whole main prompt to every area drowned the areas' subjects in the scene)
            common = (prompts[0] if rg.get("add_main") else "").strip()
            embeds = []
            for rp in rg_prompts:
                full = f"{common}, {rp}" if common else rp
                with t.no_grad():
                    if family == "sdxl":
                        embeds.append(self.pipe.encode_prompt(full, device=self.device(), num_images_per_prompt=1,
                                                              do_classifier_free_guidance=False)[0])
                    else:
                        embeds.append(self.pipe.encode_prompt(full, self.device(), 1, False)[0])
            reg_masks = regions.masks(boxes, height // 8, width // 8, self.device(), self.pipe.unet.dtype)
            reg_proc = regions.RegionalAttn(embeds, reg_masks, (height // 8, width // 8),
                                            base_weight=float(rg.get("base", 0.2)), cfg=cfg > 1)
            self.emit({"type": "status", "msg": f"Regional prompts: {len(rg_prompts)} areas"})
        results = []
        for i in range(n):
            self.wait_if_paused()
            if self.cancel_event.is_set():  # stop between images, not just between steps
                raise Cancelled()
            if i and (hires or det):
                self._tune_for_size(pipe, width, height)  # the extra passes ran at another size
            img_seed = seeds[i]
            prompt, negative = prompts[i], negatives[i]
            gen = t.Generator("cpu").manual_seed(img_seed)
            last_preview = [0.0]
            phase = {"name": ""}
            first_step, slow_warned = [0.0], [False]

            step_seen = threading.Event()

            def on_step(p, step, timestep, kw, _i=i):
                step_seen.set()
                self.wait_if_paused()
                if self.cancel_event.is_set():
                    raise Cancelled()
                if self.skip_event.is_set():
                    raise Skipped()
                total = getattr(p, "_num_timesteps", None) or steps
                self.emit({"type": "progress", "image": _i + 1, "images": n, "step": step + 1, "steps": total,
                           **({"phase": phase["name"]} if phase["name"] else {})})
                if self.previews and step + 1 < total and time.time() - last_preview[0] > 1.5:
                    self._emit_preview(kw.get("latents"), _i + 1)
                    last_preview[0] = time.time()
                if step == 0 or (step + 1) % 5 == 0 or step + 1 == total:
                    print(f"[timing] {phase['name'] or 'step'} {step + 1}/{total}: {time.time() - started:.1f}s elapsed",
                          flush=True)
                    if step == 0:
                        first_step[0] = time.time()
                    elif not slow_warned[0] and is_sd and step >= 4 and first_step[0]:
                        per = (time.time() - first_step[0]) / step
                        if per > 12:  # SD 1.5 / SDXL normally take 1-6 s a step on Apple Silicon
                            slow_warned[0] = True
                            swap = _swap_used_gb()
                            print(f"[engine] very slow: {per:.0f}s/step, swap in use {swap:.1f} GB, free RAM {_free_ram_gb():.1f} GB",
                                  flush=True)
                            self.emit({"type": "status", "msg":
                                       f"Very slow ({per:.0f} s a step): this Mac is short of memory and is using the disk instead. "
                                       "Close other big apps, use a smaller size or fewer LoRAs/extras, or turn on Low-memory mode "
                                       "in Settings. Tools → Force stop restarts the engine and frees its memory."})
                # [cat:dog:0.5] prompt editing: switch to the next prompt when its share of the steps is reached
                if edits and "prompt_embeds" in kw:
                    f = (step + 1) / max(1, total)
                    while edits and f >= edits[0][0]:
                        _f, emb = edits.pop(0)
                        both = p.do_classifier_free_guidance if hasattr(p, "do_classifier_free_guidance") else cfg > 1
                        pe_t = emb["prompt_embeds"].to(kw["prompt_embeds"].device, kw["prompt_embeds"].dtype)
                        kw["prompt_embeds"] = t.cat([emb["negative_prompt_embeds"].to(pe_t), pe_t]) if both else pe_t
                        if "add_text_embeds" in kw and "pooled_prompt_embeds" in emb:
                            pp = emb["pooled_prompt_embeds"].to(kw["add_text_embeds"])
                            kw["add_text_embeds"] = t.cat([emb["negative_pooled_prompt_embeds"].to(pp), pp]) if both else pp
                        phase["edit"] = phase.get("edit", 0) + 1
                        print(f"[engine] prompt edit {phase['edit']} at step {step + 1}/{total}", flush=True)
                return kw

            edits = []
            sched = prompt_edit.schedule(prompt, steps) if is_sd and prompt_edit.has_edits(prompt) else []
            call = dict(num_inference_steps=steps, guidance_scale=cfg, generator=gen, callback_on_step_end=on_step)
            if len(sched) > 1:
                # each version of the prompt is encoded up front; the pipeline starts with the first
                encs = [prompt_weights.encode(self.pipe, family, txt, negative, clip_skip, cfg) for _f, txt in sched]
                call.update(encs[0])
                edits = [(f, e) for (f, _txt), e in zip(sched[1:], encs[1:])]
                names = list(getattr(pipe, "_callback_tensor_inputs", []))
                want = [k for k in ("latents", "prompt_embeds", "add_text_embeds") if k in names]
                call["callback_on_step_end_tensor_inputs"] = want
                if "prompt_embeds" not in want:
                    edits = []
                    self.emit({"type": "status", "msg": "Prompt editing ([a:b:0.5]) isn't available in this mode: using the first prompt."})
            elif pm_pack is not None:  # 👤 PhotoMaker: the prompt alone first, then the person (its style strength)
                pk = pm_pack["cache"][prompt]
                both = cfg > 1
                call.update(prompt_embeds=pk["text"], pooled_prompt_embeds=pk["pooled"])
                if both:
                    call.update(negative_prompt_embeds=pk["negative"], negative_pooled_prompt_embeds=pk["negative_pooled"])
                start = _pm.merge_step(pm_pack["style"], steps)
                edits = [((start + 1) / max(1, steps), {"prompt_embeds": pk["person"], "negative_prompt_embeds": pk["negative"]})]
                names = list(getattr(pipe, "_callback_tensor_inputs", []))
                call["callback_on_step_end_tensor_inputs"] = [k for k in ("latents", "prompt_embeds", "add_text_embeds") if k in names]
                if start == 0 and "prompt_embeds" in call:  # (no prompt-only steps: the person from the start)
                    call["prompt_embeds"], edits = pk["person"], []
            elif is_sd:
                call.update(text_args(sched[0][1] if sched else prompt, negative))
            if var_on and init_image is None and mask is None:
                # 🎲 Small change: start from this seed's noise nudged towards the variation seed's
                ch = int(pipe.unet.config.in_channels)
                call["latents"] = variation_noise(img_seed, (var_seed + i) % 2**32, var_strength,
                                                  (1, ch, height // 8, width // 8), pipe.unet.dtype).to(self.device())
            if iid_pack is not None:  # 👤 InstantID: the identity to the face adapter, its 16 tokens to IdentityNet
                call.update(self._instantid_embeds(pipe, iid_pack, cfg > 1))
            elif face_pack is not None:  # 👤 FaceID: its identity and face picture (+ the style picture) as embeddings
                call.update(self._face_id_embeds(pipe, face_pack, ip_image, cfg > 1))
            elif ip_image is not None:
                call["ip_adapter_image"] = ip_image
            if control_map is not None:
                call.update(controlnet_conditioning_scale=float(control.get("scale", 1.0)),
                            control_guidance_start=float(control.get("start", 0.0)),
                            control_guidance_end=float(control.get("end", 1.0)))
                if cnet_union:  # Union ProMax: the map goes in as a list with its control mode
                    call.update(control_image=[control_map], control_mode=[cnet_mode])
                    if init_image is not None:
                        call.update(image=init_image, strength=strength)
                    else:
                        call.update(width=width, height=height)
                elif init_image is not None:
                    call.update(image=init_image, control_image=control_map, strength=strength)
                else:
                    call.update(image=control_map, width=width, height=height)
            elif mask is not None:
                call.update(image=init_image, mask_image=mask, strength=strength, width=width, height=height)
                if args.get("only_masked") and not outpaint:
                    call["padding_mask_crop"] = int(args.get("mask_padding", 32))
            elif init_image is not None:
                call.update(image=init_image, strength=strength)
            elif family == "ernie" and lean:
                call.update(prompt=None, prompt_embeds=[lean_enc[prompt]], width=width, height=height, use_pe=False)
                if cfg > 1:
                    call["negative_prompt_embeds"] = [lean_enc[negative]]
            else:
                call.update(width=width, height=height)
                if not is_sd:
                    call.update(prompt=prompt, negative_prompt=negative)
                if family == "ernie":
                    call["use_pe"] = False
            rescale = float(args.get("cfg_rescale") or 0)
            if is_sd and rescale > 0 and cfg > 1:
                # 🎚 CFG rescale (Lin et al. 2023): keeps high guidance from burning colours and contrast
                import inspect
                if "guidance_rescale" in inspect.signature(pipe.__call__).parameters:
                    call["guidance_rescale"] = max(0.0, min(1.0, rescale))
            if family == "other":
                # newer pipelines differ in which options they take: pass only what this one accepts
                import inspect
                params = inspect.signature(pipe.__call__).parameters
                if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
                    call = {k: v for k, v in call.items() if k in params}
                if "callback_on_step_end" not in call and "callback_on_step_end" in params:
                    call["callback_on_step_end"] = on_step
            self.emit({"type": "status", "msg": f"Generating image {i + 1} of {n}…"})
            started = time.time()
            self.skip_event.clear()
            extras_info = {}
            # the prompt's cross-attention keys/values are worked out once per picture, not at every step
            # (DiffusionBee's trick; same picture, a few % faster). Left off with image prompts.
            kv_on = (is_sd and not self.ip_key and getattr(pipe, "unet", None) is not None
                     and not os.environ.get("PROTOART_NO_KV_CACHE") and kv_cache.install(pipe.unet) > 0)
            reg_orig = regions.install(pipe.unet, reg_proc) if reg_proc is not None else None

            def slow_start():  # the first step not done after 90 s: almost always the Mac out of memory (swapping)
                if step_seen.is_set() or self.cancel_event.is_set():
                    return
                sw = _swap_used_gb()
                try:  # where it's stuck, for the Backend log (a first step this slow isn't normal)
                    import faulthandler
                    import sys as _sys
                    print(f"[engine] first step not done after 90 s (swap {sw:.1f} GB); where each thread is:",
                          file=_sys.stderr, flush=True)
                    faulthandler.dump_traceback(file=_sys.stderr, all_threads=True)
                except Exception:  # noqa: BLE001
                    pass
                self.emit({"type": "status", "msg": (
                    f"The first step is very slow: this Mac is short of memory (swap {sw:.1f} GB in use). Quit other "
                    "apps (browsers use a lot) and it speeds up; or Stop and try a smaller size"
                    + (" or Freer (no ControlNet)" if control else "") + ".")})
            watch = threading.Timer(90, slow_start)
            watch.daemon = True
            watch.start()
            try:
                image = pipe(**call).images[0]
                watch.cancel()
                if _looks_blank(image) and control:
                    import controlnet as cnet
                    if cnet.LAST_SOURCE.get(control["type"]) == "diffusionbee":
                        # the DiffusionBee copy of this ControlNet didn't work: switch to the official model
                        print(f"[engine] blank result with DiffusionBee ControlNet {control['type']}; "
                              "switching to the official model", flush=True)
                        cnet.SKIP_DBEE.add(control["type"])
                        self.controlnets.pop(control["type"], None)
                        self.cn_pipes = {k: v for k, v in self.cn_pipes.items() if k[0] != control["type"]}
                        self.emit({"type": "status", "msg": "That ControlNet file didn't work; trying the official one…"})
                        pipe, control_map = self._controlnet_pipe(control, control_src, init_image is not None,
                                                                  width, height)
                        if scheduler is not None:
                            pipe.scheduler = scheduler
                        call["generator"] = t.Generator("cpu").manual_seed(img_seed)
                        if init_image is not None:
                            call["control_image"] = control_map
                        else:
                            call["image"] = control_map
                        image = pipe(**call).images[0]
                if _looks_blank(image):
                    # a flat grey/black result means the maths broke down (usually half-precision overflow)
                    print("[engine] result came out blank; control:", control, "family:", family, flush=True)
                    raise UserError("The result came out as a flat grey image, so it wasn't saved. "
                                    + ("Try a lower ControlNet strength, a different ControlNet type, or no ControlNet. "
                                       if control else "")
                                    + "Details are in Settings → Backend log.")
                if mask is not None and not outpaint and not args.get("only_masked"):
                    # keep everything outside the mask exactly as it was (the model slightly changes it), with the
                    # painted part's light and colour matched to the original around it (no lighter patch)
                    try:
                        import color_match
                        image = color_match.match_to_original(image, init_image, mask)
                    except Exception as e:
                        print("[engine] colour match skipped:", e, flush=True)
                    image = Image.composite(image, init_image, mask)
                if hires:
                    phase["name"] = "Hi-res fix"
                    image, extras_info["hires"] = self._hires_fix(image, hires, text_args(prompt, negative), ip_image,
                                                                  img_seed, scheduler, steps, cfg, on_step)
                    phase["name"] = ""
                if reg_orig is not None:  # the face detailer redraws crops: no regions there
                    regions.remove(pipe.unet, reg_orig)
                    reg_orig = None
                if det:
                    phase["name"] = "Face detailer"
                    image, extras_info["face_detailer"] = self._face_detail(
                        image, det, prompt, negative, text_args, ip_image, img_seed, scheduler, steps, cfg, on_step)
                    phase["name"] = ""
            except Skipped:
                self.skip_event.clear()
                self.emit({"type": "status", "msg": f"Skipped image {i + 1} of {n}"})
                self.emit({"type": "skipped", "image": i + 1, "images": n})
                continue
            finally:
                watch.cancel()
                if reg_orig is not None:
                    regions.remove(pipe.unet, reg_orig)
                if kv_on:
                    kv_cache.clear(pipe.unet)
            print(f"[timing] image {i + 1}/{n}: {time.time() - started:.1f}s for {steps} steps "
                  f"at {width}x{height} ({(time.time() - started) / max(1, steps):.2f}s/step)", flush=True)
            face_info = None
            if args.get("restore_faces"):
                image, face_info = self._restore_faces(image, args)
            if keep is not None:
                keep.append(image)

            settings = {
                "model": model_id, "prompt": prompt, "negative_prompt": negative,
                "width": image.width, "height": image.height, "steps": steps, "cfg": cfg,
                "sampler": sampler_id, "seed": img_seed, **({"fast": True} if fast else {}),
                **({"seamless": True} if args.get("seamless") and is_sd else {}),
                **({"regions": {k: rg.get(k) for k in ("layout", "ratios", "base")} | {"prompts": rg_prompts}}
                   if reg_proc is not None else {}),
                **({"var_seed": (var_seed + i) % 2**32, "var_strength": var_strength}
                   if var_on and init_image is None and mask is None else {}),
                **({"clip_skip": clip_skip} if is_sd else {}),
                **({"vae": vae_used} if is_sd and vae_used else {}),
                **({"vae_auto": True} if is_sd and not args.get("vae") else {}),
                "loras": [{"name": l["name"], "weight": float(l.get("weight", 1.0))} for l in args.get("loras") or []],
                "seconds": round(time.time() - started, 1),
            }
            if originals[i] != prompt:
                settings["original_prompt"] = originals[i]  # before enhancing / the wildcard template
            if args.get("enhance_prompt"):
                settings["enhance_prompt"] = True
            if prompt_t != originals[i]:
                settings["prompt_template"] = prompt_t
            if init_image is not None:
                settings.update(init_image=str(args["init_image"]), strength=strength)
            if mask is not None:
                settings["inpaint"] = ({"outpaint": {k: outpaint.get(k, 0) for k in ("left", "right", "top", "bottom")}}
                                       if outpaint else {"only_masked": bool(args.get("only_masked")),
                                                         "mask_blur": args.get("mask_blur", 4)})
            if control and iid_pack is None:
                settings["control"] = {k: control.get(k) for k in ("type", "scale", "start", "end", "already_map")}
                settings["control_image"] = str(args.get("control_image") or args.get("init_image"))
            if ip:
                settings["ip_adapter"] = {"image": str(ip["image"]), "scale": float(ip.get("scale", 0.6)),
                                          "kind": ip.get("kind", "style"), "take": ip.get("take") or "all"}
            if iid_pack is not None:
                import instant_id as _iid
                settings["instant_id"] = {"image": str(iid["image"]), "scale": iid_pack["scale"], "cn_scale": iid_pack["cn_scale"]}
                settings["licence"] = _iid.LICENCE
            if face_pack is not None:
                import face_id as _fid
                settings["face_id"] = {"image": str(fid["image"]), "scale": face_pack["scale"]}
                settings["licence"] = _fid.LICENCE
            if is_sd and args.get("freeu"):
                settings["freeu"] = True
            if is_sd and float(args.get("cfg_rescale") or 0) > 0:
                settings["cfg_rescale"] = float(args["cfg_rescale"])
            settings.update(extras_info)
            if face_info:
                settings["face_restore"] = face_info
            if args.get("grid_cell"):
                settings["grid_cell"] = args["grid_cell"]
            if init_image is not None and not outpaint:  # 🎨 🌗
                image = self._redraw_finish(image, args, mask)
            path = self._save(image, settings)
            kind = ("outpaint" if outpaint else "inpaint") if mask is not None else \
                ("img2img" if (init_image is not None or control) else "generated")
            settings.update(look_info(args))  # 🎨 style preset / 🎞 film look / ✨ extras, for the picture info
            record = self.library.add_image(path, settings, kind=kind)
            record["thumb"] = str(thumbs.make(record["id"], path, image) or "") or None
            record = self._people_check(self._content_check(record, image), image)
            results.append(record)
            self.emit({"type": "image", "record": record})
        return results

    # ------------------------------------------------------------ pipelines that share the loaded model
    @staticmethod
    def _quiet(pipe):
        try:
            pipe.set_progress_bar_config(disable=True)  # progress goes to the app, not to the log
        except Exception:
            pass

    def _pick_vae(self, choice, spec, family):
        """Create → VAE: a VAE's name, vaes.OWN (the model's own), or empty = Automatic (the right one for this
        model, see vaes.auto_for). Returns (name or None, why)."""
        import vaes
        if choice == vaes.OWN:
            return None, "the model's own"
        if choice:
            return choice, "your pick"
        name, why = vaes.auto_for(spec.get("file"), family)
        if name:
            print(f"[vae] automatic: {name} ({why})", flush=True)
        return name, why

    def _apply_vae(self, name, family):
        """Use a VAE file instead of the model's own (Create → VAE). The model's own is kept and put back when
        you pick "the model's own" again; a new model always starts with its own."""
        if family not in ("sd15", "sdxl") or self.pipe is None or not hasattr(self.pipe, "vae"):
            return
        want = name or None
        st = getattr(self, "_vae_state", None)
        if not st or st[0] != id(self.pipe):  # (an id, not the pipeline itself, so an unloaded model can be freed)
            st = (id(self.pipe), None, self.pipe.vae)
        if st[1] == want:
            self._vae_state = st
            return
        orig = st[2]
        if want is None:
            self.pipe.vae = orig
        else:
            import vaes
            v = vaes.find(want)
            if v is None:
                raise UserError(f"The VAE “{want}” isn't in the VAE folder any more: pick another in Create.")
            if v["family"] != family:
                raise UserError(f"The VAE “{want}” is for {'SDXL' if v['family'] == 'sdxl' else 'SD 1.5'} models, and this "
                                f"is {'an SDXL' if family == 'sdxl' else 'an SD 1.5'} model: pick a matching VAE (or the model's own).")
            self.emit({"type": "status", "msg": f"Loading the VAE {want}…"})
            try:
                vae = vaes.build(v["file"], orig)
            except ValueError as e:
                raise UserError(str(e) + ".")
            self.pipe.vae = vae.to(device=orig.device, dtype=orig.dtype)
        # pipelines made from this one hold the old VAE: make them again when needed
        self.i2i_pipe = None
        self.inp_pipe = None
        self.cn_pipes = {}
        self._vae_state = (id(self.pipe), want, orig)

    def _i2i_pipe(self):
        if self.i2i_pipe is None:
            from diffusers import AutoPipelineForImage2Image
            self.i2i_pipe = _from_pipe(AutoPipelineForImage2Image, self.pipe)  # shares weights
            self._quiet(self.i2i_pipe)
        return self.i2i_pipe

    def _inpaint_pipe(self):
        """Inpainting with the loaded model (works with normal checkpoints, not just inpainting ones)."""
        if self.inp_pipe is None:
            from diffusers import AutoPipelineForInpainting
            if "Inpaint" in type(self.pipe).__name__:
                return self.pipe  # an inpainting model is already an inpainting pipeline
            self.inp_pipe = _from_pipe(AutoPipelineForInpainting, self.pipe)
            self._quiet(self.inp_pipe)
        return self.inp_pipe

    # ------------------------------------------------------------ image prompt (IP-Adapter)
    IP_FILES = {
        # kind: (sd15 weight, sdxl weight). SDXL ones use the same ViT-H image encoder as SD 1.5.
        "style": ("ip-adapter_sd15.safetensors", "ip-adapter_sdxl_vit-h.safetensors"),
        "plus": ("ip-adapter-plus_sd15.safetensors", "ip-adapter-plus_sdxl_vit-h.safetensors"),
        "face": ("ip-adapter-plus-face_sd15.safetensors", "ip-adapter-plus-face_sdxl_vit-h.safetensors"),
    }
    IP_REPO = "h94/IP-Adapter"

    def _ip_mlx(self, ip, family):
        """🖼 The image prompt on the fast engine: its adapter file and the CLIP image encoder already on this Mac, and
        the fast engine's version checked on this Mac (Check fast image prompt.command). -> {file, plus, …} or None."""
        if not fast_ip_checked():
            return None
        kind = ip.get("kind", "style")
        sd15_w, sdxl_w = self.IP_FILES.get(kind, self.IP_FILES["style"])
        name = f"sdxl_models/{sdxl_w}" if family == "sdxl" else f"models/{sd15_w}"
        try:
            from huggingface_hub import try_to_load_from_cache
            f = try_to_load_from_cache(self.IP_REPO, name)
            enc = try_to_load_from_cache(self.IP_REPO, "models/image_encoder/model.safetensors")
        except Exception:  # noqa: BLE001
            return None
        if not (isinstance(f, str) and os.path.exists(f) and isinstance(enc, str) and os.path.exists(enc)):
            return None
        return dict(ip, file=f, plus=kind in ("plus", "face"))

    def _faceid_mlx(self):
        """👤 Keep the face (FaceID Plus v2, SD 1.5) on the fast engine: its weights as .safetensors (made once from h94's
        .bin), the CLIP image encoder here, and the image prompt checked on this Mac. -> the file, or None."""
        import face_id as _fid
        if not fast_ip_checked():
            return None
        try:
            from huggingface_hub import try_to_load_from_cache
            enc = try_to_load_from_cache(self.IP_REPO, "models/image_encoder/model.safetensors")
            if not (isinstance(enc, str) and os.path.exists(enc)):
                return None
            return _fid.mlx_file()
        except Exception as e:  # noqa: BLE001
            print("[engine] FaceID for the fast engine:", e, flush=True)
            return None

    def _ip_embeds(self, picture, plus):
        """🖼 The picture's CLIP ViT-H embeddings, as diffusers' encode_image makes them: image_embeds (basic) or the
        second-to-last hidden states (Plus / Plus Face), and the "no picture" ones for the negative side (zeros; for
        Plus, the encoder's output for an all-zero picture). Saved as .npz for the fast engine; kept for the same
        picture. The encoder (1.2 GB) leaves memory straight after."""
        import hashlib
        import io
        import numpy as np
        buf = io.BytesIO()
        picture.convert("RGB").save(buf, format="PNG")
        h = hashlib.sha1(buf.getvalue() + (b"plus" if plus else b"basic")).hexdigest()[:20]
        out = paths.HOME / "tmp" / "ip_embeds" / f"{h}.npz"
        if out.exists():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        t = self.torch()
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        self.emit({"type": "status", "msg": "Reading the image prompt picture…"})
        dev = self.device()
        dt = t.float16 if dev in ("mps", "cuda") else t.float32
        enc = CLIPVisionModelWithProjection.from_pretrained(self.IP_REPO, subfolder="models/image_encoder", torch_dtype=dt,
                                                            local_files_only=True).to(dev)
        try:
            px = CLIPImageProcessor()(images=picture.convert("RGB"), return_tensors="pt").pixel_values.to(dev, dt)
            with t.no_grad():
                if plus:
                    cond = enc(px, output_hidden_states=True).hidden_states[-2]
                    uncond = enc(t.zeros_like(px), output_hidden_states=True).hidden_states[-2]
                else:
                    cond = enc(px).image_embeds
                    uncond = t.zeros_like(cond)
            np.savez(out, cond=cond.float().cpu().numpy(), uncond=uncond.float().cpu().numpy())
        finally:
            del enc
            self.release_memory()
        return out

    def _set_ip_adapter(self, kind, face=False, instantid=False):
        """Load / switch / remove the image prompt adapter on the loaded SD 1.5 / SDXL model. face: 👤 FaceID Plus v2
        too (SD 1.5), after the style picture's adapter. instantid: 👤 InstantID's face adapter instead (SDXL)."""
        key = (self.loaded_key, kind, bool(face), bool(instantid)) if (kind or face or instantid) else None
        if key == self.ip_key:
            return
        if self.ip_key is not None:
            try:
                self.pipe.unload_ip_adapter()
            except Exception as e:
                print("[engine] couldn't remove the image prompt adapter, reloading the model next time:", e, flush=True)
                self.loaded_key = None
            self.ip_key = None
        # pipelines made from this one copy its parts: rebuild them so they see the change
        self.i2i_pipe = None
        self.inp_pipe = None
        self.cn_pipes = {}
        self._tuning = None
        if not kind and not face and not instantid:
            self.release_memory()
            return
        if instantid:
            import instant_id as _iid
            try:
                from diffusers.models.attention_processor import AttnProcessor2_0
                self.pipe.unet.set_attn_processor(AttnProcessor2_0())
            except Exception as e:  # noqa: BLE001
                print("[engine] couldn't reset attention before InstantID:", e, flush=True)
            self.emit({"type": "status", "msg": "Loading InstantID's face adapter"
                                               + ("" if _iid.is_cached() else f" (first time, with IdentityNet ~{_iid.DOWNLOAD_GB:.1f} GB)") + "…"})
            with _quantized_unet_ok(self.pipe.unet):
                self.pipe.load_ip_adapter(_iid.REPO, subfolder=None, weight_name=_iid.ADAPTER, image_encoder_folder=None)
            self.ip_key = key
            return
        if face:
            self._load_face_id(kind)
            self.ip_key = key
            return
        sd15_w, sdxl_w = self.IP_FILES.get(kind, self.IP_FILES["style"])
        # Attention slicing from an earlier picture must go first: the adapter is built on top of the
        # current attention layers and can't be built on sliced ones ("SlicedAttnProcessor ... slice_size").
        try:
            from diffusers.models.attention_processor import AttnProcessor2_0
            self.pipe.unet.set_attn_processor(AttnProcessor2_0())
        except Exception as e:
            print("[engine] couldn't reset attention before the image prompt adapter:", e, flush=True)
        enc_cached = _hf_file_cached(self.IP_REPO, "models/image_encoder/model.safetensors")
        self.emit({"type": "status", "msg": "Loading the image prompt adapter"
                                           + ("" if enc_cached else " (first time ~2.6 GB)") + "…"})
        with _quantized_unet_ok(self.pipe.unet):
            if self.family == "sdxl":
                self.pipe.load_ip_adapter(self.IP_REPO, subfolder="sdxl_models", weight_name=sdxl_w,
                                          image_encoder_folder="models/image_encoder")
            else:
                self.pipe.load_ip_adapter(self.IP_REPO, subfolder="models", weight_name=sd15_w)
        self.ip_key = key

    def _load_face_id(self, kind):
        """👤 IP-Adapter FaceID Plus v2 (SD 1.5), after the style picture's adapter when there is one. The CLIP image
        encoder (the one the image prompt already uses) is set up here, since the FaceID repo has none."""
        import face_id as _fid
        t = self.torch()
        try:
            from diffusers.models.attention_processor import AttnProcessor2_0
            self.pipe.unet.set_attn_processor(AttnProcessor2_0())
        except Exception as e:  # noqa: BLE001
            print("[engine] couldn't reset attention before FaceID:", e, flush=True)
        enc_cached = _hf_file_cached(self.IP_REPO, "models/image_encoder/model.safetensors")
        self.emit({"type": "status", "msg": "Loading 👤 Keep the face (FaceID)"
                                           + ("" if enc_cached and _fid.is_cached() else " (first time up to ~2.8 GB)") + "…"})
        if getattr(self.pipe, "image_encoder", None) is None:
            from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
            enc = CLIPVisionModelWithProjection.from_pretrained(self.IP_REPO, subfolder="models/image_encoder",
                                                                torch_dtype=self.pipe.unet.dtype).to(self.device())
            self.pipe.register_modules(image_encoder=enc, feature_extractor=CLIPImageProcessor())
        repos, subs, names = [], [], []
        if kind:
            repos.append(self.IP_REPO); subs.append("models"); names.append(self.IP_FILES.get(kind, self.IP_FILES["style"])[0])
        repos.append(_fid.REPO); subs.append(None); names.append(_fid.WEIGHT)
        with _quantized_unet_ok(self.pipe.unet):
            self.pipe.load_ip_adapter(repos, subfolder=subs, weight_name=names, image_encoder_folder=None)
        del t

    def _instantid_pipe(self, img2img, holder):
        """👤 InstantID: SDXL with IdentityNet (kept with the ControlNets; its forward fed the face tokens)."""
        import diffusers
        import instant_id as _iid
        if "instantid" not in self.controlnets:
            if 0 < total_ram_gb() < 16:
                self.controlnets = {}
                self.cn_pipes = {}
                self.release_memory()
            self.controlnets["instantid"] = _iid.load_identitynet(self.pipe.unet.dtype, self.device())
            self.release_memory()
        cn = self.controlnets["instantid"]
        _iid.feed_face_tokens(cn, holder)
        key = ("instantid", img2img)
        if key not in self.cn_pipes:
            cls = diffusers.StableDiffusionXLControlNetImg2ImgPipeline if img2img else diffusers.StableDiffusionXLControlNetPipeline
            self.cn_pipes[key] = _from_pipe(cls, self.pipe, controlnet=cn)
        return self.cn_pipes[key]

    def _instantid_embeds(self, pipe, pack, cfg_on):
        import instant_id as _iid
        t = self.torch()
        dev, dt = self.device(), pipe.unet.dtype
        ids = _iid.id_embeds(t, pack["emb"], cfg_on, dev, dt)  # (2, 1, 1, 512)
        with t.no_grad():
            layer = pipe.unet.encoder_hid_proj.image_projection_layers[0]
            tokens = layer(ids.reshape((ids.shape[0],) + ids.shape[2:]))  # (2, 16, 2048): what IdentityNet looks at
        pack["holder"]["tokens"] = tokens  # (the same dict IdentityNet's wrapped forward reads)
        return {"ip_adapter_image_embeds": [ids]}

    def _face_id_embeds(self, pipe, pack, style_image, cfg_on):
        """The FaceID call: the face picture's CLIP features go on FaceID's projection layer (Plus v2 'shortcut'), the
        identity and (with a style picture) its features go in as ip_adapter_image_embeds, style first."""
        import face_id as _fid
        t = self.torch()
        dev, dt = self.device(), pipe.unet.dtype
        pics = ([style_image] if style_image is not None else []) + [pack["crop"]]
        if "embs" not in pack:  # once per job: the pictures don't change between seeds
            enc = getattr(pipe, "image_encoder", None)
            if enc is not None:
                enc.to(dev)
            with t.no_grad():
                pack["embs"] = pipe.prepare_ip_adapter_image_embeds(
                    ip_adapter_image=pics, ip_adapter_image_embeds=None, device=dev, num_images_per_prompt=1,
                    do_classifier_free_guidance=cfg_on)
            if enc is not None and 0 < total_ram_gb() < 16:
                enc.to("cpu")  # 8 GB Macs: the picture encoder (~1.3 GB) isn't needed while it draws
                self.release_memory()
        embs = pack["embs"]
        layer = pipe.unet.encoder_hid_proj.image_projection_layers[len(pics) - 1]
        layer.clip_embeds = embs[-1].to(dtype=dt)
        layer.shortcut = True  # Plus v2
        self.emit({"type": "status", "msg": "👤 Drawing, keeping the face…"})
        return {"ip_adapter_image_embeds": embs[:-1] + [_fid.id_embeds(t, pack["emb"], cfg_on, dev, dt)]}

    # ------------------------------------------------------------ Hi-res fix
    def _hires_fix(self, image, opts, text_kw, ip_image, img_seed, scheduler, steps, cfg, on_step):
        """Make it bigger, then redraw it at the bigger size (image to image) so the detail is real."""
        from PIL import Image
        plan = _hires_plan(image.width, image.height, opts, steps, self.family)
        if "skipped" in plan:
            return image, plan
        w, h, strength, hsteps, scale = plan["size"][0], plan["size"][1], plan["strength"], plan["steps"], plan["scale"]
        self.emit({"type": "status", "msg": f"Hi-res fix: redrawing at {w}×{h}…"})
        up = image.resize((w, h), Image.LANCZOS)
        # 🔍 Refiner LoRAs: used for this pass only (with the picture's own LoRAs, or instead of them), then put back
        ref = [{"name": l["name"], "weight": float(l.get("weight", 1.0))} for l in (opts.get("loras") or []) if l.get("name")]
        main_l, main_x = opts.get("_main") or ([], None)
        if ref:
            names = {l["name"] for l in ref}
            keep = [l for l in main_l if l.get("name") not in names] if opts.get("keep_main", True) else []
            self.emit({"type": "status", "msg": "Hi-res fix: refiner LoRA " + ", ".join(sorted(names)) + "…"})
            self.apply_loras(keep + ref, extra=main_x)
        try:
            out = self._hires_pass(up, w, h, strength, hsteps, text_kw, ip_image, img_seed, scheduler, cfg, on_step)
        finally:
            if ref:
                self.apply_loras(main_l, extra=main_x)
        info = {"scale": round(scale, 2), "strength": strength, "steps": hsteps, "size": [w, h]}
        if ref:
            info["loras"] = [l["name"] for l in ref]
            info["keep_main"] = bool(opts.get("keep_main", True))
        return out, info

    def _hires_pass(self, up, w, h, strength, hsteps, text_kw, ip_image, img_seed, scheduler, cfg, on_step):
        pipe = self._i2i_pipe()
        if scheduler is not None:
            pipe.scheduler = scheduler
        self._tune_for_size(pipe, w, h)
        t = self.torch()
        call = dict(text_kw, image=up, strength=strength, num_inference_steps=int(math.ceil(hsteps / strength)),
                    guidance_scale=cfg, generator=t.Generator("cpu").manual_seed(img_seed), callback_on_step_end=on_step)
        if ip_image is not None:
            call["ip_adapter_image"] = ip_image
        return pipe(**call).images[0]

    # ------------------------------------------------------------ face detailer
    def _face_points_once(self):
        """🎯 The face points model (33 MB), downloaded once when online, so faces get their exact outline in Keep
        faces and Face detail; a failure only means the ovals are used."""
        if getattr(self, "_fp_tried", False):
            return
        self._fp_tried = True
        try:
            import face_points as fp
            import net
            if fp.library_ok() and not fp.ready():
                fp.ensure(self.emit, allow_download=True)
        except Exception as e:  # noqa: BLE001
            print("[face points] not available:", e, flush=True)

    def _face_detail_mlx(self, image, opts, req, prompt, steps, cfg, img_seed, out, on_event, family):
        """👤 The face detailer on the fast engine: the same faces, crops, masks, strength and steps as with PyTorch
        (_face_detail), each face redrawn as a masked redraw of its crop by the worker, then pasted back."""
        self._face_points_once()
        import detailer
        from PIL import Image
        if self.face_finder is None:
            self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
            self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
        conf = max(0.2, min(0.99, float(opts.get("confidence") or 0.6)))
        min_pct = max(0.0, min(50.0, float(opts.get("min_face_pct") or 0)))
        boxes = [b for b in self.face_finder.find(image, min_score=conf)
                 if max(b[2] - b[0], b[3] - b[1]) >= min(image.size) * min_pct / 100]
        boxes = boxes[: max(1, int(opts.get("max_faces", 4)))]
        if not boxes:
            return image, {"faces": 0}
        face_prompt = (opts.get("prompt") or "").strip()
        per_face = "||" in face_prompt
        if per_face:
            boxes.sort(key=lambda b: (b[0] + b[2]) / 2)
        prompts = [p or prompt for p in detailer.face_prompts(face_prompt, len(boxes))] if face_prompt else [prompt] * len(boxes)
        work = 1024 if family == "sdxl" else 512
        strength = max(0.1, min(0.8, float(opts.get("strength", 0.4))))
        dsteps = max(6, int(opts.get("steps") or max(10, int(steps * 0.6))))
        crop_p, mask_p = out.with_name(out.stem + "_face.png"), out.with_name(out.stem + "_facemask.png")
        try:
            for k, box in enumerate(boxes):
                if self.cancel_event.is_set():
                    raise Cancelled()
                self.emit({"type": "status", "msg": f"Face detailer: face {k + 1} of {len(boxes)} (fast engine)…"})
                crop, region, m = detailer.face_crop(image, box, padding=float(opts.get("padding", 1.8)), work=work,
                                                     grow=float(opts.get("mask_grow", 0.18)),
                                                     blur=float(opts.get("mask_blur", 1.0)), hair=bool(opts.get("hair")))
                crop.save(crop_p)
                m.save(mask_p)
                r = {k2: v for k2, v in req.items() if k2 not in ("control", "drop_controlnet")}
                r.update(prompt=prompts[k], width=work, height=work, init_image=str(crop_p), strength=strength,
                         mask=str(mask_p), steps=int(math.ceil(dsteps / strength)), seed=img_seed + k + 1,
                         out=str(crop_p), preview=False)
                self.sdxl_mlx.request(r, on_event=on_event, skip_event=self.skip_event)
                new = Image.open(crop_p).convert("RGB")
                new.load()
                image = detailer.paste_back(image, new, region, m)
        finally:
            for f in (crop_p, mask_p):
                try:
                    f.unlink()
                except OSError:
                    pass
        return image, {"faces": len(boxes), "strength": strength, "steps": dsteps, "engine": "mlx",
                       **({"prompt": face_prompt} if face_prompt else {}), **({"per_face": True} if per_face else {}),
                       **({"hair": True} if opts.get("hair") else {})}

    def _face_detail(self, image, opts, prompt, negative, text_args, ip_image, img_seed, scheduler, steps, cfg, on_step):
        import detailer
        if self.face_finder is None:
            self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
            self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
        conf = max(0.2, min(0.99, float(opts.get("confidence") or 0.6)))
        min_pct = max(0.0, min(50.0, float(opts.get("min_face_pct") or 0)))  # skip faces smaller than this % of the picture
        boxes = [b for b in self.face_finder.find(image, min_score=conf)
                 if max(b[2] - b[0], b[3] - b[1]) >= min(image.size) * min_pct / 100]
        boxes = boxes[: max(1, int(opts.get("max_faces", 4)))]
        if not boxes:
            return image, {"faces": 0}
        face_prompt = (opts.get("prompt") or "").strip()
        per_face = "||" in face_prompt
        if per_face:  # one prompt per face: faces are counted left to right
            boxes.sort(key=lambda b: (b[0] + b[2]) / 2)
        prompts = [p or prompt for p in detailer.face_prompts(face_prompt, len(boxes))] if face_prompt else [prompt] * len(boxes)
        work = 1024 if self.family == "sdxl" else 512
        strength = max(0.1, min(0.8, float(opts.get("strength", 0.4))))
        dsteps = max(6, int(opts.get("steps") or max(10, int(steps * 0.6))))
        kws = {}
        pipe = self._inpaint_pipe()
        if scheduler is not None:
            pipe.scheduler = scheduler
        self._tune_for_size(pipe, work, work)
        t = self.torch()
        for k, box in enumerate(boxes):
            if self.cancel_event.is_set():
                raise Cancelled()
            self.emit({"type": "status", "msg": f"Face detailer: face {k + 1} of {len(boxes)}…"})
            if prompts[k] not in kws:
                kws[prompts[k]] = text_args(prompts[k], negative)
            kw = kws[prompts[k]]
            crop, region, m = detailer.face_crop(image, box, padding=float(opts.get("padding", 1.8)), work=work,
                                                 grow=float(opts.get("mask_grow", 0.18)),
                                                 blur=float(opts.get("mask_blur", 1.0)), hair=bool(opts.get("hair")))
            call = dict(kw, image=crop, mask_image=m, strength=strength, width=work, height=work,
                        num_inference_steps=int(math.ceil(dsteps / strength)), guidance_scale=cfg,
                        generator=t.Generator("cpu").manual_seed(img_seed + k + 1), callback_on_step_end=on_step)
            if ip_image is not None:
                call["ip_adapter_image"] = ip_image
            new = pipe(**call).images[0]
            image = detailer.paste_back(image, new, region, m)
        return image, {"faces": len(boxes), "strength": strength, "steps": dsteps,
                       **({"prompt": face_prompt} if face_prompt else {}), **({"per_face": True} if per_face else {}),
                       **({"hair": True} if opts.get("hair") else {})}

    # ------------------------------------------------------------ comparison grid
    def compare(self, args, force=False, low_memory=False):
        """The same picture with different settings, side by side (plus each picture on its own)."""
        self._face_points_once()
        import grid
        xa, ya = args.get("x_axis"), args.get("y_axis") or None
        if xa not in grid.AXES or (ya and ya not in grid.AXES):
            raise UserError("Pick what to compare.")
        xs = grid.parse_values(xa, args.get("x_values"))
        ys = grid.parse_values(ya, args.get("y_values")) if ya else [None]
        if not xs or not ys:
            raise UserError("Enter the values to compare, separated by commas (e.g. 4, 6, 8).")
        if len(xs) * len(ys) > grid.MAX_CELLS:
            raise UserError(f"That's {len(xs) * len(ys)} pictures; the most is {grid.MAX_CELLS}. Use fewer values.")
        base = dict(args.get("base") or {})
        base["num_images"] = 1
        seed = base.get("seed")
        if seed in (None, "", -1) or (str(seed).lstrip("-").isdigit() and int(seed) < 0):
            base["seed"] = random.randint(0, 2**32 - 1)  # one seed for every cell, so only the setting changes
        lora_name = args.get("lora")
        y_lora = args.get("y_lora") or lora_name  # (🧪 LoRA test: down can change another LoRA, e.g. your character's)
        images, records = {}, []
        total = len(xs) * len(ys)
        k = 0
        for yi, y in enumerate(ys):
            for xi, x in enumerate(xs):
                if self.cancel_event.is_set():
                    raise Cancelled()
                k += 1
                cell = grid.apply(base, xa, x, lora_name)
                if ya:
                    cell = grid.apply(cell, ya, y, y_lora)
                cell["grid_cell"] = {"x": grid.label(xa, x), **({"y": grid.label(ya, y)} if ya else {})}
                self.emit({"type": "status", "msg": f"Comparison {k} of {total}: {grid.label(xa, x)}"
                                                   + (f", {grid.label(ya, y)}" if ya else "") + "…"})
                kept = []
                try:
                    recs = self.generate(cell, force=force, low_memory=low_memory, keep=kept)
                except UserError as e:
                    print(f"[engine] comparison cell failed ({cell['grid_cell']}): {e}", flush=True)
                    recs = []
                images[(xi, yi)] = kept[0] if kept else None
                records += recs
        title = (base.get("prompt") or "")[:120]
        out = grid.compose(images, xs, ys, xa, ya, title=title)
        settings = {"model": base.get("model"), "prompt": base.get("prompt", ""),
                    "negative_prompt": base.get("negative_prompt", ""), "seed": base["seed"],
                    "steps": base.get("steps"), "cfg": base.get("cfg"), "sampler": base.get("sampler") or "",
                    "loras": base.get("loras") or [], "width": out.width, "height": out.height,
                    "grid": {"x_axis": xa, "x_values": xs, "y_axis": ya, "y_values": ys if ya else None,
                             "images": [r["id"] for r in records]}}
        path = self._save(out, settings, suffix="grid")
        record = self.library.add_image(path, settings, kind="grid")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        record = self._content_check(record, out)
        self.emit({"type": "image", "record": record})
        return {"grid": record, "images": records}

    # ------------------------------------------------------------ pose map (OpenPose)
    def _get_pose_detector(self):
        if self.pose_detector is None:
            import pose
            self.emit({"type": "status", "msg": "Loading the pose finder"
                                               + ("" if self._is_cached(pose.POSE_REPO) else " (first time ~550 MB)") + "…"})
            self.pose_detector = pose.PoseDetector()
        return self.pose_detector

    # ------------------------------------------------------------ post-processing
    def get_face_restorer(self):
        if self.face_restorer is None:
            from postprocess.face_restore import FaceRestorer
            self.face_restorer = FaceRestorer(paths.WEIGHTS_DIR, self.device(), emit=self.emit)
        return self.face_restorer

    def _restore_faces(self, image, args):
        """Restore faces with the chosen model. Returns (image, info for the picture's settings)."""
        from postprocess.face_restore import model_key, model_label
        key = model_key(args.get("face_model"))
        fs = float(args.get("face_strength") if args.get("face_strength") is not None else 0.8)
        fid = float(args.get("face_fidelity") if args.get("face_fidelity") is not None else 0.5)
        self.emit({"type": "status", "msg": f"Restoring faces ({model_label(key)})…"})
        pick = [list(map(float, b))[:4] for b in (args.get("face_pick") or []) if isinstance(b, (list, tuple)) and len(b) >= 4] or None
        before = image
        image, n_faces = self.get_face_restorer().restore(image, fs, model=key, fidelity=fid, pick=pick)
        info = {"model": key, "strength": fs, "faces": n_faces, **({"chosen": True} if pick else {})}
        grain, soft = float(args.get("face_grain") or 0), float(args.get("face_soft") or 0)
        if n_faces and (grain > 0 or soft > 0):  # 🎞 Match the picture: the clean faces softened and grained to fit in
            from postprocess.face_restore import blend_in
            gsize = float(args.get("face_grain_size") or 1.5)
            image = blend_in(before, image, grain=grain, grain_size=gsize, soft=soft, seed=int(args.get("seed") or 0) if str(args.get("seed") or "0").lstrip("-").isdigit() else 0)
            info.update({k: v for k, v in (("grain", grain), ("grain_size", gsize), ("soft", soft)) if v and (k != "grain_size" or grain > 0)})
        if key == "codeformer":
            info["fidelity"] = fid
        return image, info

    def get_enhancer(self, force=False):
        if self.enhancer is None:
            from postprocess import finegrain
            ram = total_ram_gb()
            if ram and ram < finegrain.MIN_RAM_GB and not force:
                raise UserError(f"The enhancer needs about {finegrain.MIN_RAM_GB} GB of memory; this Mac has {ram} GB.")
            if not finegrain.is_cached():
                free = free_disk_gb(_hub_dir())
                if free < finegrain.DOWNLOAD_GB + 5:
                    raise UserError(f"The enhancer needs a ~{finegrain.DOWNLOAD_GB} GB download but only {free} GB is free.")
                self.emit({"type": "status", "msg": f"Downloading enhancer models (first time only, ~{finegrain.DOWNLOAD_GB} GB)…"})
            self.unload()  # free the generation model; only one big model at a time
            if 0 < ram < 16:
                self.drop_helpers()  # 8 GB Macs: nothing else may stay in memory next to the enhancer
            self.emit({"type": "status", "msg": "Loading Finegrain enhancer…"})
            self.enhancer = finegrain.FinegrainEnhancer(self.device())
        return self.enhancer

    def interrogate(self, args):
        """Image -> prompt. args: {path, mode: 'describe'|'quick'|'tags', detail, general_threshold}
        describe: Qwen3.5 4B (a modern vision model, Apple GPU) writes a detailed prompt; quick: Florence-2;
        tags: the WD tagger (Danbooru tags)."""
        from PIL import Image
        import pictures
        p = Path(str(args.get("path") or ""))
        if not p.is_file():
            raise UserError(pictures.gone_message(p))
        try:
            p = Path(pictures.prepare(p))  # HEIC, TIFF, RAW… are converted by macOS first
        except Exception as e:
            raise UserError(str(e) or "Couldn't open that file.")
        try:
            image = Image.open(p)
            image.load()
        except Exception:
            raise UserError("That file isn't an image Protoart Studio can read.")
        mode = args.get("mode") or "describe"
        import vlm
        if mode == "style" and not vlm.supported():  # Florence-2 describes the subject, not the style: no words then
            raise UserError("The style picture reader needs the detailed picture reader, which this Mac can't run.")
        if mode in ("describe", "style") and vlm.supported():
            import net
            # the picture reader runs as its own process: free the image model first on small Macs
            if 0 < total_ram_gb() < 16 or vlm.needs_room():  # (🧠 Inkling: ~10-17 GB of its own)
                self.unload()
                self.prompt_enhancer = None
                self.enhancer = None
                self.interrogator = None
            try:
                text = vlm.describe(p, style="style" if mode == "style" else "short" if args.get("detail") == "short" else "natural", emit=self.emit,
                                    cancel_event=self.cancel_event, allow_download=net.is_online())
            except vlm.Cancelled:
                raise Cancelled()
            except Exception as e:
                # an 8 GB Mac that's short of memory (other apps open): the 4B picture reader doesn't fit. Fall back to
                # the small Florence-2 reader instead of failing with the graphics chip's "Insufficient Memory".
                if not _out_of_memory(e):
                    raise UserError(str(e)) if isinstance(e, vlm.VlmError) else e
                if mode == "style":
                    raise UserError("Not enough free memory to read the style picture; it's used without words.")
                print("[engine] picture reader out of memory, using Quick describe instead:", e, flush=True)
                self.emit({"type": "status", "msg": "Not enough free memory for the detailed picture reader: using Quick describe instead (close other apps for the detailed one)."})
                gc.collect()
                return self.interrogate({**args, "mode": "quick", "_fallback": True})
            if not text:
                raise UserError("The picture reader didn't write anything; try again or use Quick describe.")
            return {"prompt": text, "model": vlm.label()}
        if 0 < total_ram_gb() < 16 and mode != "tags":
            # Florence-2 + an image model + the app don't fit comfortably in 8 GB together.
            self.unload()
            self.prompt_enhancer = None
            self.enhancer = None
        if self.interrogator is None:
            from postprocess.interrogate import Interrogator
            self.interrogator = Interrogator(self.device(), emit=self.emit)
        if args.get("mode") == "tags":
            tags, rating = self.interrogator.tags(
                image, general_threshold=float(args.get("general_threshold", 0.35)),
                include_characters=bool(args.get("include_characters", True)))
            return {"prompt": ", ".join(tags), "tags": tags, "rating": rating}
        out = {"prompt": self.interrogator.describe(image, detail=args.get("detail", "detailed"))}
        if args.get("_fallback"):
            out["model"] = "Florence-2 (Quick: the detailed reader didn't fit in the free memory)"
        return out

    def find_text(self, args):
        """🔤 Text selection tool: the text in the picture (signs, logos, captions, watermarks) as a selection for the
        painting area -> {mask (PNG data URL, width × height), found, count}"""
        import base64
        import io
        from PIL import Image, ImageDraw, ImageFilter
        src, image = self._source_picture({"path": args.get("path"), "image_id": args.get("image_id")})
        image = image.convert("RGB")
        self._florence_ready()
        if 0 < total_ram_gb() < 16:
            self.unload()  # Florence-2 and an image model don't fit together on small Macs
        if self.interrogator is None:
            from postprocess.interrogate import Interrogator
            self.interrogator = Interrogator(self.device(), emit=self.emit)
        quads = self.interrogator.text_regions(image)
        W, H = int(args.get("width") or image.width), int(args.get("height") or image.height)
        sx, sy = W / image.width, H / image.height
        m = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(m)
        for q in quads:
            pts = [(q[i] * sx, q[i + 1] * sy) for i in range(0, 8, 2)]
            d.polygon(pts, fill=255)
        if quads:  # a little past the letters (outlines, shadows, glow)
            grow = max(3, int(min(W, H) * 0.008)) // 2 * 2 + 1
            m = m.filter(ImageFilter.MaxFilter(min(grow, 15)))
        # as a painted selection (pink where the text is, see-through elsewhere), like 👤 Subject's: a plain black and
        # white picture would be stamped as paint everywhere (black too), and Remove then cleared the whole picture
        import numpy as np
        on = np.asarray(m) >= 128
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[on] = (255, 64, 129, 255)
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG")
        return {"mask": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), "found": bool(quads),
                "count": len(quads)}

    def find_words(self, args):
        """🔍 Select by words (painting tools): what the words name ("the red shirt") as a selection for the painting
        area -> {mask, found}. Florence-2's outline of it; when it only gives a box, the outline inside the box is found
        with ⬚ Object's GrabCut."""
        import base64
        import io
        import numpy as np
        from PIL import Image, ImageDraw, ImageFilter
        words = " ".join(str(args.get("words") or "").split())[:120]
        if not words:
            raise UserError("Type what to select, e.g. “the red shirt” or “the dog”.")
        src, image = self._source_picture({"path": args.get("path"), "image_id": args.get("image_id")})
        image = image.convert("RGB")
        self._florence_ready()
        if 0 < total_ram_gb() < 16:
            self.unload()  # Florence-2 and an image model don't fit together on small Macs
        if self.interrogator is None:
            from postprocess.interrogate import Interrogator
            self.interrogator = Interrogator(self.device(), emit=self.emit)
        polys, boxes = self.interrogator.find_words(image, words)
        W, H = int(args.get("width") or image.width), int(args.get("height") or image.height)
        sx, sy = W / image.width, H / image.height
        m = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(m)
        for poly in polys:
            d.polygon([(poly[i] * sx, poly[i + 1] * sy) for i in range(0, len(poly) - 1, 2)], fill=255)
        if not polys and boxes:
            import select_object
            for x0, y0, x1, y1 in boxes:
                url, ok = select_object.select(image, [x0 / image.width, y0 / image.height, (x1 - x0) / image.width,
                                                       (y1 - y0) / image.height], W, H)
                if ok:
                    part = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).split()[-1]
                    m = Image.composite(Image.new("L", (W, H), 255), m, part)
        if polys:  # Florence's outline is a little tight: a touch wider, soft
            m = m.filter(ImageFilter.MaxFilter(3))
        which, of = int(args.get("which") or 0), int(args.get("of") or 0)
        if which and of:  # 👥 only one of several people: "the person", 2nd of 3 from the left
            try:
                import detailer
                import faceswap as fsw
                if self.face_finder is None:
                    self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
                small = image if max(image.size) <= 2048 else image.resize((image.width * 2048 // max(image.size), image.height * 2048 // max(image.size)))
                xs = [((f["box"][0] + f["box"][2]) / 2) / small.width for f in fsw.find_faces(self.face_finder.net, small)]
            except Exception as e:  # noqa: BLE001
                print("[select] faces not found:", e, file=sys.stderr, flush=True)
                xs = []
            x0, x1 = person_column(xs, which, of)
            col = Image.new("L", (W, H), 0)
            ImageDraw.Draw(col).rectangle([int(x0 * W), 0, int(x1 * W), H], fill=255)
            arr = np.minimum(np.asarray(m), np.asarray(col))
            m = Image.fromarray(arr if (arr >= 128).any() else np.asarray(col))  # (nothing found there: the whole column)
        on = np.asarray(m) >= 128
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[on] = (255, 64, 129, 255)
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG")
        return {"mask": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), "found": bool(on.any())}

    @staticmethod
    def _enhance_area(image, mask_data):
        """🖌 Enhance → Only a painted area: (box around the painting with some room, the painting) or None."""
        if not mask_data:
            return None
        import detailer
        try:
            mk = detailer.decode_mask(mask_data, image.size).convert("L").point(lambda v: 255 if v > 127 else 0)
        except Exception:
            raise UserError("Couldn't read the painted area.")
        bb = mk.getbbox()
        if not bb:
            raise UserError("Paint over the part to enhance first (or switch off 🖌 Only a painted area).")
        pad = max(32, int(0.06 * max(image.size)))
        box = (max(0, bb[0] - pad), max(0, bb[1] - pad), min(image.width, bb[2] + pad), min(image.height, bb[3] + pad))
        if (box[2] - box[0]) < 64 or (box[3] - box[1]) < 64:  # the enhancer needs a little room to work
            cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            box = (max(0, cx - 64), max(0, cy - 64), min(image.width, cx + 64), min(image.height, cy + 64))
        return box, mk

    @staticmethod
    def _enhance_protect(before, enhanced, mask_data):
        """🛡 Protect from Enhance: where you painted, the picture as it was (upscaled), blended in softly."""
        from PIL import Image, ImageFilter
        import detailer
        try:
            mk = detailer.decode_mask(mask_data, enhanced.size).convert("L")
        except Exception:
            raise UserError("Couldn't read the protected areas.")
        if not mk.getbbox():
            return enhanced
        soft = mk.filter(ImageFilter.GaussianBlur(max(2.0, min(enhanced.size) / 200)))
        base = before.convert(enhanced.mode).resize(enhanced.size, Image.LANCZOS)
        return Image.composite(base, enhanced, soft)

    @staticmethod
    def _enhance_area_paste(image, work, enhanced, area):
        """The enhanced part back into the whole picture (upscaled the same amount), its edge blended in softly."""
        from PIL import Image, ImageFilter
        box, mk = area
        f = enhanced.width / max(1, work.width)
        big = image.resize((max(1, round(image.width * f)), max(1, round(image.height * f))), Image.LANCZOS)
        bx = tuple(int(round(v * f)) for v in box)
        part = enhanced.resize((bx[2] - bx[0], bx[3] - bx[1]), Image.LANCZOS)
        soft = mk.resize(big.size, Image.BILINEAR).filter(ImageFilter.MaxFilter(5)).filter(
            ImageFilter.GaussianBlur(max(2.0, 6 * f)))
        big.paste(part.convert(big.mode), bx[:2], soft.crop(bx))
        return big

    def postprocess(self, args, force=False):
        """args: {action: 'faces'|'enhance', image_id, ...options}. Saves a new linked library image."""
        from PIL import Image
        if args.get("image_id") is not None:
            src = self.library.get_image(int(args["image_id"]))
            if src is None:
                raise UserError("Image not found in the library.")
        else:
            src = self._external_source(args.get("path"))
        if not Path(src["path"]).exists():
            raise UserError(f"The image file is missing: {src['path']}")
        try:
            image, alpha = split_alpha(Image.open(src["path"]))  # a cut-out stays see-through (it came out on white)
        except Exception:
            raise UserError("That file isn't an image Protoart Studio can read.")
        settings = dict(src["settings"] or {})
        settings.update({k: src[k] for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        settings["loras"] = src["loras"]
        action = args.get("action")
        started = time.time()

        # "both" = enhance & upscale first, then restore faces on the sharper result (one saved image).
        steps = {"faces": ["faces"], "enhance": ["enhance"], "both": ["enhance", "faces"], "depth": ["depth"],
                 "canny": ["canny"], "pose": ["pose"], "colorize": ["colorize"], "lens_blur": ["depthfx"], "fog": ["depthfx"],
                 "normal": ["depthfx"], "stereo": ["depthfx"], "repair": ["repair"]}.get(action)
        if not steps:
            raise UserError(f"Unknown action: {action}")
        out = image
        for step in steps:
            if self.cancel_event.is_set():
                raise Cancelled()
            if step == "depth":
                import controlnet as cnet
                size = cnet.depth_size(args.get("depth_model"))
                style = "color" if args.get("style") == "color" else "gray"
                est = self._get_depth_estimator(size)
                self.emit({"type": "status", "msg": f"Making a depth map ({cnet.DEPTH_LABELS.get(size, size)})…"})
                self.emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
                thr, near = float(args.get("threshold") or 0), float(args.get("near") or 1)
                out = cnet.depth_image(est, out, style, threshold=thr, near=near)
                settings["depth"] = {"model": cnet.DEPTH_LABELS.get(size, cnet.DEPTH_MODELS[size][0]), "size": size, "style": style,
                                     **({"threshold": thr} if thr > 0 else {}), **({"near": near} if near < 1 else {})}
                continue
            if step == "depthfx":  # 🌊 Depth effects: 🔭 lens blur, 🌫 fog, 🧊 normal map, 👓 stereo (postprocess/depth_fx.py)
                import numpy as np
                from postprocess import depth_fx as dfx
                rgb = np.asarray(out.convert("RGB"))
                dmap = self._depth_of(out, args.get("depth_model"))
                label = {"lens_blur": "🔭 Lens blur", "fog": "🌫 Fog", "normal": "🧊 Normal map", "stereo": "👓 Stereo 3D"}[action]
                self.emit({"type": "status", "msg": f"{label}…"})
                if action == "lens_blur":
                    pt = args.get("point")
                    res = dfx.lens_blur(rgb, dmap, float(args.get("strength", 0.5)), args.get("focus") or "near",
                                        point=pt if isinstance(pt, (list, tuple)) and len(pt) == 2 else None,
                                        depth_of_field=float(args.get("dof", 0.08)))
                elif action == "fog":
                    col = args.get("colour")
                    col = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5)) if isinstance(col, str) and len(col) == 7 else (214, 219, 226)
                    res = dfx.fog(rgb, dmap, float(args.get("amount", 0.6)), float(args.get("start", 0.2)), col,
                                  cool=args.get("cool", True) is not False)
                elif action == "normal":
                    res = dfx.normal_map(dmap, float(args.get("strength", 4.0)), directx=bool(args.get("directx")))
                else:
                    res = dfx.stereo(rgb, dmap, float(args.get("strength", 0.5)),
                                     args.get("mode") if args.get("mode") in ("sbs", "magic") else "anaglyph")
                out = Image.fromarray(res)
                settings["depth_fx"] = {"effect": action, **{k: args[k] for k in ("strength", "focus", "point", "dof", "amount",
                                                                                   "start", "colour", "cool", "mode", "directx")
                                                             if args.get(k) is not None}}
                continue
            if step == "repair":  # 🧹 Photo repair: 🔇 denoise / 🫨 fix blur (NAFNet), 🌙 brighten (Retinexformer)
                import numpy as np
                import net
                import restore_net as rn
                from postprocess import realesrgan
                kind = args.get("kind") if args.get("kind") in rn.KINDS else "denoise"
                label = {"denoise": "🔇 Removing noise", "deblur": "🫨 Fixing blur", "lowlight": "🌙 Brightening", "jpeg": "🧱 Fixing JPEG blocks"}[kind]
                swin = rn.swin_id(kind, args)  # 🧱 JPEG fix, or Denoise with SwinIR picked: SwinIR (its own download)
                if swin:
                    try:
                        if not realesrgan.downloaded(swin) and not net.strict:
                            net.set_online(True)
                        model = rn.swin_load(swin, emit=self.emit)
                    except RuntimeError as e:
                        raise UserError(str(e))
                    finally:
                        net.set_online(False)
                elif not rn.is_cached(kind):
                    if net.strict:
                        raise UserError(f"{label} needs a one-time download (~{rn.download_mb(kind)} MB), and Strict offline mode is on. "
                                        "Turn it off in Settings → Privacy.")
                    self.emit({"type": "status", "msg": f"Downloading the repair model (~{rn.download_mb(kind)} MB, first time only)…"})
                    net.set_online(True)
                    try:
                        model = rn.load(kind, download=True)
                    except Exception as e:  # noqa: BLE001
                        raise UserError(f"Couldn't download the repair model: check the internet connection. ({e})")
                    finally:
                        net.set_online(False)
                else:
                    model = rn.load(kind, download=False)
                self.emit({"type": "status", "msg": f"{label}…"})
                prog = lambda d, n: self.emit({"type": "progress", "image": 1, "images": 1, "step": d, "steps": n})  # noqa: E731
                prog(0, 1)
                amount = float(args.get("amount", 1.0))
                try:
                    res = rn.run(kind, np.asarray(out.convert("RGB")), amount, net=model, progress=prog, tile=192 if swin else None)
                    if kind == "lowlight" and args.get("then_denoise"):  # brightening shows the noise in the dark: clean it too
                        self.emit({"type": "status", "msg": "🔇 Removing the noise it showed…"})
                        if not rn.is_cached("denoise") and not net.strict:
                            net.set_online(True)
                        try:
                            res = rn.run("denoise", res, 1.0, net=rn.load("denoise", download=not net.strict), progress=prog)
                        finally:
                            net.set_online(False)
                finally:
                    if 0 < total_ram_gb() < 16:
                        rn.free()  # (8 GB Macs: not kept next to the image model)
                out = Image.fromarray(res)
                settings["repair"] = {"kind": kind, "amount": round(amount, 2),
                                      "model": realesrgan.MODELS[swin]["label"] if swin else (rn.RETINEX if kind == "lowlight" else rn.NAF[kind])["label"],
                                      **({"then_denoise": True} if kind == "lowlight" and args.get("then_denoise") else {}), "licence": rn.LICENCE}
                continue
            if step == "colorize":  # 🎨 Colourise (DDColor): colour for a black-and-white or faded photo
                import colorize as col
                key = col.model_of(args.get("colorize_model"))
                if getattr(self, "colorizer", None) is None or self.colorizer[0] != key:
                    self.colorizer = None
                    try:
                        self.colorizer = (key, col.load(key, emit=self.emit))
                    except Exception as e:  # noqa: BLE001
                        if col.is_cached(key):
                            raise
                        raise UserError(f"Couldn't download {col.MODELS[key]['label']}: check the internet connection. ({e})")
                size, amount = col.size_of(args.get("size") or 256), float(args.get("amount", 1.0))
                self.emit({"type": "status", "msg": f"Colourising ({col.MODELS[key]['label']})…"})
                self.emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
                out = col.colorize(self.colorizer[1], out, size=size, amount=amount)
                settings["colorize"] = {"model": col.MODELS[key]["label"], "size": size, "amount": round(amount, 2),
                                        "licence": col.LICENCE}
                continue
            if step == "pose":  # 🦴 OpenPose skeleton (ComfyUI's OpenPose / DWPose preprocessors): coloured bones on black
                self.emit({"type": "status", "msg": "Finding the pose (OpenPose)…"})
                pw, ph = max(64, out.width // 8 * 8), max(64, out.height // 8 * 8)
                out = self.control_map("openpose", out.convert("RGB"), pw, ph)
                if 0 < total_ram_gb() < 16:
                    self.pose_detector = None  # (8 GB Macs: the pose finder doesn't stay next to the image model)
                    self.release_memory()
                settings["pose"] = {"map": "openpose"}
                continue
            if step == "canny":  # ✏️ Canny edges (ComfyUI's Canny node): white lines on black, at the picture's size
                import controlnet as cnet
                low, high = args.get("low", 100), args.get("high", 200)
                self.emit({"type": "status", "msg": "Finding the edges (Canny)…"})
                out = cnet.canny_image(out, low, high)
                settings["canny"] = {"low": low, "high": high}
                continue
            if step == "enhance" and (args.get("options") or {}).get("instant") \
                    and (args.get("options") or {}).get("upscaler") in ("seedvr2", "seedvr2_7b"):
                o = args.get("options") or {}
                factor = float(o.get("upscale_factor") or 2)
                if o.get("short_side"):  # (ComfyUI's SeedVR2 node: a short side to reach, and a cap on the long side)
                    factor = float(o["short_side"]) / max(1, min(out.size))
                    if o.get("max_side"):
                        factor = min(factor, float(o["max_side"]) / max(1, max(out.size)))
                    factor = max(1.0, min(4.0, factor))
                big = o.get("upscaler") == "seedvr2_7b"  # 🌱 7B: 32 GB+ Macs
                if big and 0 < total_ram_gb() < 32:
                    raise UserError("SeedVR2 7B needs a Mac with 32 GB or more: pick SeedVR2 (3B).")
                out = self.seedvr2_upscale(out, factor, size="7b" if big else "3b")
                settings["enhance"] = {"instant": True, "upscaler": "SeedVR2 7B (8-bit)" if big else "SeedVR2 3B (4-bit)", "upscale_factor": factor}
                continue
            if step == "enhance" and (args.get("options") or {}).get("instant") \
                    and (args.get("options") or {}).get("upscaler") == "kandinsky":
                o = args.get("options") or {}
                out = self.kandinsky_upscale(out, float(o.get("upscale_factor") or 4), o.get("creativity", 4))
                settings["enhance"] = {"instant": True, "upscaler": "Kandinsky ImageSR 2.0 (4-bit)",
                                       "upscale_factor": float(o.get("upscale_factor") or 4),
                                       "creativity": o.get("creativity", 4)}
                continue
            if step == "enhance" and (args.get("options") or {}).get("instant") \
                    and (args.get("options") or {}).get("upscaler") in _EXTRA_UPSCALERS:
                # ⏩ Instant with a Real-ESRGAN model: just the upscaler (no enhancer model to load)
                from postprocess import realesrgan
                t = self.torch()
                o = args.get("options") or {}
                dev = t.device("mps") if t.backends.mps.is_available() else t.device("cpu")
                factor = float(o.get("upscale_factor") or 2)
                self.emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
                try:
                    out = realesrgan.upscale(o["upscaler"], out, factor, dev, t.float16 if dev.type in ("mps", "cuda") else t.float32,
                                             emit=self.emit, tile=192 if 0 < total_ram_gb() < 12 else 256)
                except RuntimeError as e:
                    raise UserError(str(e))
                settings["enhance"] = {"instant": True, "upscaler": realesrgan.MODELS[o["upscaler"]]["label"],
                                       "upscale_factor": factor}
                if dev.type == "mps":
                    t.mps.empty_cache()
                continue
            if step == "enhance":
                enh = self.get_enhancer(force=force)
                opts = dict(args.get("options") or {})
                opts.pop("upscaler", None)  # the enhancer uses its own 4x-UltraSharp
                keep_style = bool(opts.pop("keep_style", False)) and not opts.get("instant")
                style_words = str(opts.pop("style_words", "") or "").strip()[:200]
                # 🐈 Worked on in several tiles, each tile is redrawn with the prompt on its own: the picture's prompt
                # ("a tabby cat …") then puts a cat in every tile (extra cats, faces in the background). Only when the
                # picture is one tile does its prompt go along; otherwise quality words only.
                subject = (src["prompt"] or "") if not enhance_tiled(out.size, opts.get("upscale_factor", 2),
                                                                     getattr(enh, "profile", {}).get("tile_tokens")) else ""
                if not opts.get("prompt"):
                    # Reuse the image's own prompt so the enhancer adds the right kind of detail (one tile).
                    opts["prompt"] = "masterpiece, best quality, highres, " + (subject or "sharp focus, fine detail")
                if keep_style:
                    # 🎨 Keep the picture's style: the enhancer's model is a photo model; without its "render" LoRA,
                    # with lighter changes, "photo" as a negative and the picture's own style words, it adds detail
                    # in the picture's own look (painting, drawing, anime) instead of turning it photographic
                    opts["prompt"] = ", ".join(x for x in ["best quality, highres", style_words, subject.strip()] if x)
                    opts["negative_prompt"] = ("photo, photograph, photorealistic, realistic, realistic skin, 3d render, cgi, "
                                               "worst quality, low quality, normal quality")
                    opts["lora_sdxl_render"] = 0.0
                    opts["lora_more_details"] = min(0.3, float(opts.get("lora_more_details", 0.5) or 0.5))
                    opts["denoise_strength"] = min(0.25, float(opts.get("denoise_strength", 0.35) or 0.35))
                    opts["controlnet_scale"] = max(0.8, float(opts.get("controlnet_scale", 0.6) or 0.6))
                before_enh = out
                seed = int(args.get("seed") if args.get("seed") not in (None, "", -1) else random.randint(0, 2**31 - 1))
                self.emit({"type": "status", "msg": f"Enhancing {out.width}×{out.height} → ×{opts.get('upscale_factor', 2)}…"})
                from postprocess.finegrain import EnhanceCancelled

                def prog(done, total):
                    self.wait_if_paused()  # Pause: hold between tiles
                    self.emit({"type": "progress", "image": 1, "images": 1, "step": done, "steps": total})
                last_pv = [0.0]

                def pv(lat):  # live preview while enhancing (every ~1.5 s), as in Create
                    if not self.previews or time.time() - last_pv[0] < 1.5:
                        return
                    last_pv[0] = time.time()
                    import preview
                    arr = lat[0].detach().float().cpu().numpy() if lat.dim() == 4 else lat.detach().float().cpu().numpy()
                    self.emit({"type": "preview", "image": 1, "src": preview.latent_to_data_url(arr, "sd15")})
                area = self._enhance_area(out, args.get("mask"))  # 🖌 only a painted area: work on that part alone
                work = out.crop(area[0]) if area else out
                try:
                    enh_out, used = enh.enhance(work, seed=seed, cancel_event=self.cancel_event, on_progress=prog,
                                                on_preview=pv, **opts)
                except EnhanceCancelled:
                    raise Cancelled()
                out = self._enhance_area_paste(out, work, enh_out, area) if area else enh_out
                if area:
                    used = dict(used, area=list(area[0]))
                if args.get("protect"):  # 🛡 areas Enhance mustn't change (a face): the picture as it was, upscaled
                    out = self._enhance_protect(before_enh, out, args["protect"])
                    used = dict(used, protected=True)
                if keep_style:
                    try:  # the colours and light come back from the picture; the new detail stays
                        import color_match
                        out = color_match.keep_tones(out, before_enh.resize(out.size, Image.LANCZOS))
                    except Exception as e:
                        print("[engine] keep tones skipped:", e, flush=True)
                settings["enhance"] = dict(used, seed=seed, keep_style=keep_style, **({"style_words": style_words} if style_words else {}))
            else:
                if len(steps) > 1 and 0 < total_ram_gb() < 16:
                    self.enhancer = None  # 8 GB Macs: free the enhancer before the face model
                    self.release_memory()
                restored, info = self._restore_faces(out, {"face_strength": args.get("strength", 0.8),
                                                           "face_model": args.get("face_model"),
                                                           "face_fidelity": args.get("face_fidelity"),
                                                           "face_pick": args.get("face_pick"),
                                                           **{k: args.get(k) for k in ("face_grain", "face_grain_size", "face_soft")}})
                if info["faces"] == 0 and not args.get("face_pick") and max(out.size) < 1600:
                    # 🔍 a small face (a 640 px MOSS edit, a full-body shot) isn't found: look again at twice the size
                    self.emit({"type": "status", "msg": "No face found at this size: looking again at twice the size…"})
                    big = out.resize((out.width * 2, out.height * 2), Image.LANCZOS)
                    r2, i2 = self._restore_faces(big, {"face_strength": args.get("strength", 0.8),
                                                       "face_model": args.get("face_model"),
                                                       "face_fidelity": args.get("face_fidelity"),
                                                       **{k: args.get(k) for k in ("face_grain", "face_grain_size", "face_soft")}})
                    if i2["faces"]:
                        restored, info = r2.resize(out.size, Image.LANCZOS), i2
                if info["faces"] == 0:
                    if len(steps) == 1:
                        raise UserError("The faces you chose weren't found: press 🔍 Find faces again." if args.get("face_pick")
                                        else "No faces were found in this image, even at twice the size: it works on realistic faces "
                                             "a fair size in the picture. Try ⬆ Upscale first, or a closer crop.")
                    self.emit({"type": "status", "msg": "No faces found; saved the enhanced image only"})
                else:
                    out = restored
                settings["face_restore"] = info
        kind = {"faces": "faces", "enhance": "enhanced", "both": "enhanced", "depth": "depth", "canny": "canny", "pose": "pose",
                "colorize": "colorized", "lens_blur": "depthfx", "fog": "depthfx", "stereo": "depthfx", "normal": "normal",
                "repair": "repaired"}[action]
        if action == "stereo" and args.get("mode") in ("sbs", "magic"):
            alpha = None  # (side by side is twice as wide: the cut-out's transparency doesn't fit it)
        if kind not in ("depth", "canny", "normal", "pose"):  # (a depth map or an edge map: no transparency)
            out = put_alpha(out, alpha)

        settings.update(width=out.width, height=out.height, seconds=round(time.time() - started, 1))
        path = self._save(out, settings, suffix=kind)
        record = self.library.add_image(path, settings, parent_id=src["id"], kind=kind)
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        record = self._content_check(record, out)
        self.emit({"type": "image", "record": record})
        return record

    @staticmethod
    def _external_source(path):
        """Treat any image file (e.g. dropped on the Tools tab) like a library record."""
        import pictures
        p = Path(str(path or ""))
        if not p.is_file():
            raise UserError(pictures.gone_message(p))  # e.g. a screenshot thumbnail macOS has since deleted
        try:
            p = Path(pictures.prepare(p))  # HEIC, TIFF, RAW… are converted by macOS first
        except Exception as e:
            raise UserError(str(e) or "Couldn't open that file.")
        settings = {}
        try:
            from PIL import Image
            with Image.open(p) as im:
                raw = (getattr(im, "text", None) or {}).get("beestudio")
                if not raw:  # JPEGs saved by this app keep the settings in the comment field
                    c = im.info.get("comment") or b""
                    c = c.decode("utf-8", "replace") if isinstance(c, bytes) else str(c)
                    if "\nbeestudio:" in c:
                        raw = c.split("\nbeestudio:", 1)[1]
            settings = json.loads(raw) if raw else {}
        except Exception:
            pass
        return {"id": None, "path": str(p), "settings": settings, "loras": settings.get("loras", []),
                "prompt": settings.get("prompt", ""), "negative_prompt": settings.get("negative_prompt", ""),
                "model": settings.get("model", "imported"), "sampler": settings.get("sampler", ""),
                "steps": settings.get("steps"), "cfg": settings.get("cfg"), "seed": settings.get("seed", 0)}

    # ------------------------------------------------------------ 🩹 Remove (spot healing) and ✒️ Vectorize
    def _source_picture(self, args, what="picture"):
        """The picture a tool works on: a Library picture (image_id) or any file (path)."""
        from PIL import Image, ImageOps
        if args.get("image_id") is not None:
            src = self.library.get_image(int(args["image_id"]))
            if src is None:
                raise UserError("Image not found in the library.")
        else:
            src = self._external_source(args.get("path") or args.get("init_image"))
        import pictures
        if not Path(src["path"]).exists():
            raise UserError(pictures.gone_message(src["path"]))
        try:
            image = ImageOps.exif_transpose(Image.open(pictures.prepare(src["path"])))
        except Exception:
            raise UserError(f"That file isn't a {what} Protoart Studio can read.")
        return src, image

    _cut_cache = {}  # picture path + its time -> the matte (the last two pictures), so refining doesn't rerun the model

    def _cut_matte(self, src, image, emit, finder="birefnet"):
        import net
        import postprocess.cutout as cut
        if finder == "alphaanything":  # ✂️ Smart: AlphaAnything on FLUX.2 Klein 9B (16 GB Macs), the thing you describe
            describe = (getattr(self, "_cut_describe", None) or "").strip()
            key = (src["path"], os.path.getmtime(src["path"]) if os.path.exists(src["path"]) else 0, image.size, finder, describe)
            if key not in self._cut_cache:
                if len(self._cut_cache) >= 2:
                    self._cut_cache.pop(next(iter(self._cut_cache)))
                self._cut_cache[key] = self.alpha_anything(image, describe, emit)
            return self._cut_cache[key]
        finder = finder if finder in cut.FINDERS else "birefnet"
        key = (src["path"], os.path.getmtime(src["path"]) if os.path.exists(src["path"]) else 0, image.size, finder)
        if key in self._cut_cache:
            return self._cut_cache[key]
        f = cut.FINDERS[finder]
        if finder == "birefnet":  # ⚡ Fast vision (fastforks): the same BiRefNet, faster on the graphics chip
            import fastvision
            if fastvision.usable(fastvision.MATTE_ID):
                emit({"type": "status", "msg": "Finding the subject (⚡ fast vision)…"})
                m = fastvision.matte(image)
                if m is not None:
                    if len(self._cut_cache) >= 2:
                        self._cut_cache.pop(next(iter(self._cut_cache)))
                    self._cut_cache[key] = m
                    return m
        self._room_for_tool("Cut out")
        if not cut.downloaded(finder):
            if net.strict:
                raise UserError(f"Cut out needs a one-time download of its model ({f['label']}, ~{f['mb']} MB), and "
                                "Strict offline mode is on. Turn it off in Settings → Privacy.")
            emit({"type": "status", "msg": f"Downloading the Cut out model ({f['label']}, ~{f['mb']} MB, first time only)…"})
            net.set_online(True)
            try:
                sess = cut.session(download=True, finder=finder)
            except Exception as e:
                raise UserError(f"Couldn't download the {f['label']} model ({e}). Check the internet connection, "
                                "or use BiRefNet.")
            finally:
                net.set_online(False)
        else:
            sess = cut.session(download=False, finder=finder)
        emit({"type": "status", "msg": "Finding the subject…"})
        m = cut.matte(image, sess, finder)
        if len(self._cut_cache) >= 2:
            self._cut_cache.pop(next(iter(self._cut_cache)))
        self._cut_cache[key] = m
        return m

    def _room_for_tool(self, label):
        """On Macs under 12 GB a tool's own model (Cut out's BiRefNet, ~2-3 GB while it works) on top of a loaded
        picture model (SD 1.5 and SDXL on the fast engine together came to ~8 GB) ran the Mac out of memory and
        macOS closed the engine ("The engine restarted before this finished"). Put the picture models away first:
        they load again for the next picture."""
        ram = total_ram_gb()
        loaded = self.pipe is not None or self.i2i_pipe is not None or self.inp_pipe is not None or \
            any(w is not None and getattr(getattr(w, "proc", None), "poll", lambda: 0)() is None for w in (self.mlx, self.sdxl_mlx, self.moss))
        if 0 < ram < 12 and loaded:
            self.emit({"type": "status", "msg": f"{label}: the picture model is put away first (this Mac has {ram:.0f} GB "
                                                "of memory); it loads again for your next picture."})
            self.unload()
            self.enhancer = None
            self.drop_helpers()

    # ------------------------------------------------------------ ✂️ AlphaAnything (16 GB Macs)
    ALPHA_MODEL = "flux2_klein9b_mlx_q4"
    ALPHA_MIN_RAM = 7.5  # (8 GB Macs too since 1.6.43: Klein 9B runs there from a copy on the Mac's own drive)

    def _alpha_files(self, sub):
        """AlphaAnything's adapter for FLUX.2 Klein 9B (I2RGBA: cut-outs, T2RGBA: see-through pictures from words):
        its LoRA, alpha branch and config (downloaded once, ~0.4 GB each) and the LoRA weight. -> (files, cfg, scale)"""
        import json as _json
        import alpha_mlx
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        names = (alpha_mlx.LORA_FILE, alpha_mlx.ALPHA_FILE, alpha_mlx.CONFIG_FILE)
        files = {n: try_to_load_from_cache(alpha_mlx.REPO, f"{sub}/{n}") for n in names}
        if not all(isinstance(v, str) for v in files.values()):
            self.emit({"type": "status", "msg": "Downloading AlphaAnything (first time only, ~0.4 GB)…"})
            files = self._download_once("AlphaAnything", lambda: {n: hf_hub_download(alpha_mlx.REPO, f"{sub}/{n}") for n in names})
        cfg = _json.loads(Path(files[alpha_mlx.CONFIG_FILE]).read_text())
        try:
            from safetensors import safe_open
            with safe_open(files[alpha_mlx.LORA_FILE], framework="np") as f:
                meta = f.metadata() or {}
        except Exception:  # noqa: BLE001
            meta = {}
        return files, cfg, alpha_mlx.lora_scale(cfg, meta)

    def alpha_anything(self, image, describe, emit=None):
        """✂️ AlphaAnything (Apache-2.0, on FLUX.2 Klein 9B, FLUX Non-Commercial): the thing you describe, cut out with
        its see-through parts (glass, hair, smoke, lace). Klein 9B redraws the picture with only that thing on a
        see-through background, and AlphaAnything's alpha branch grows the matte beside the picture decoder.
        -> the matte (H, W) in 0..1 at the picture's size."""
        import json as _json
        import numpy as np
        import mlx_engine
        import alpha_mlx
        from huggingface_hub import hf_hub_download
        from PIL import Image
        emit = emit or self.emit
        ram = total_ram_gb()
        if 0 < ram < self.ALPHA_MIN_RAM:
            raise UserError(f"✂️ Smart cut-out needs a Mac with 8 GB of memory or more (this one has {ram:.0f} GB): "
                            "it runs the 9-billion-parameter FLUX.2 Klein. Use another finder here.")
        if not describe:
            raise UserError("✂️ Smart cut-out: describe what to cut out (e.g. “the glass vase with the flowers”).")
        spec = all_models().get(self.ALPHA_MODEL)
        if spec is None:
            raise UserError("✂️ Smart cut-out needs FLUX.2 Klein 9B, which isn't in this version.")
        files, cfg, scale = self._alpha_files(alpha_mlx.I2RGBA)
        emit({"type": "status", "msg": "✂️ Loading FLUX.2 Klein 9B with AlphaAnything…"})
        self._mlx_load(spec, [], variant="edit", extra_loras=[(files[alpha_mlx.LORA_FILE], scale)])
        # the picture goes in at about a megapixel (AlphaAnything's training size), in 16s, and comes back the same size
        w0, h0 = image.size
        area = float((cfg.get("model") or {}).get("condition_image_area") or 1024 * 1024)
        f = (area / (w0 * h0)) ** 0.5
        w, h = max(256, int(w0 * f) // 16 * 16), max(256, int(h0 * f) // 16 * 16)
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        src = tmp / f"alpha_src_{os.getpid()}.png"
        out = tmp / f"alpha_out_{os.getpid()}.png"
        image.convert("RGB").resize((w, h), Image.LANCZOS).save(src)
        emit({"type": "status", "msg": f"✂️ Cutting out {describe[:60]}…"})
        try:
            self.mlx.request({"cmd": "generate", "prompt": f"{alpha_mlx.EXTRACTION_PREFIX} {describe}", "negative_prompt": None,
                              "width": w, "height": h, "steps": 4, "cfg": 1.0, "seed": 42, "out": str(out),
                              "preview": False, "image_paths": [str(src)],
                              "rgba": {"alpha": files[alpha_mlx.ALPHA_FILE], "config": files[alpha_mlx.CONFIG_FILE]}},
                             on_event=lambda ev: ev.get("type") in ("progress", "status") and emit(ev))
            res = Image.open(out)
            res.load()
        except mlx_engine.CancelledError:
            raise Cancelled()
        except mlx_engine.EngineError as e:
            raise UserError(str(e))
        finally:
            for p in (src, out):
                try:
                    p.unlink()
                except OSError:
                    pass
        if res.mode != "RGBA":
            raise UserError("✂️ Smart cut-out didn't make a see-through picture (the fast engine may need updating).")
        alpha = res.getchannel("A").resize((w0, h0), Image.LANCZOS)
        return np.asarray(alpha, dtype=np.float32) / 255.0

    def harmonize(self, args, emit=None):
        """🎯 Match colours (Tools): the subject (found by ✂ Cut out's model) takes on the light and colour of the
        background around it, or the background takes on the subject's, or either takes another picture's colours.
        Saved as a new picture."""
        import color_match
        import pictures
        import postprocess.cutout as cut
        from PIL import Image, ImageOps
        emit = emit or self.emit
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        started = time.time()
        emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 2})
        m = self._cut_matte(src, image, emit, str(args.get("finder") or "birefnet"))
        alpha = cut.refine(m, threshold=0.5, softness=0.12, grow=0)
        if not (alpha > 0.5).any():
            raise UserError("No subject was found in this picture: try the other finder (✂ Cut out's Finder setting).")
        ref = None
        if args.get("reference"):
            try:
                ref = ImageOps.exif_transpose(Image.open(pictures.prepare(args["reference"])))
            except Exception:
                raise UserError("Couldn't read the picture to match.")
        direction = "background" if args.get("direction") == "background" else "subject"
        strength = max(0.0, min(1.0, float(args.get("strength") if args.get("strength") is not None else 0.7)))
        light = max(0.0, min(1.0, float(args.get("light") if args.get("light") is not None else 0.5)))
        emit({"type": "status", "msg": "Matching the colours…"})
        out, info = color_match.match_subject(image, alpha, direction, strength, light, ref)
        emit({"type": "progress", "image": 1, "images": 1, "step": 2, "steps": 2})
        settings = dict(src.get("settings") or {})
        settings.update({k: src.get(k) for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        settings["loras"] = src.get("loras") or []
        settings.update(width=out.width, height=out.height, seconds=round(time.time() - started, 1),
                        match_colours={"direction": direction, "strength": strength, "light": light,
                                       "reference": bool(ref is not None), **info})
        path = self._save(out, settings, suffix="matched")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="edited")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        emit({"type": "image", "record": record})
        return record

    def cutout(self, args, emit=None):
        """✂ Cut out (remove the background). args["mode"]:
        "matte": the model's matte as a working PNG (the window refines it live) -> {matte, width, height}
        "mask":  the subject as a selection for the painting area (👤 Subject tool) -> {mask, found}
        "save":  the refined cut-out saved to the Library (see-through PNG, or on a colour) -> the record"""
        import base64
        import numpy as np
        from PIL import Image
        import postprocess.cutout as cut
        emit = emit or self.emit
        src, image = self._source_picture(args)
        own_alpha = None  # 🧩 a sheet that's already see-through: its own edges are the best ones
        if args.get("mode") in ("sheet", "sheet_find") and ("A" in image.getbands() or "transparency" in image.info):
            import numpy as np
            a = np.asarray(image.convert("RGBA").getchannel("A"), np.float32) / 255.0
            if (a < 0.05).mean() > 0.05:
                own_alpha = a
        image = image.convert("RGB")
        mode = args.get("mode") or "save"
        started = time.time()
        if mode == "sheet":  # 🧩 Split a character sheet into one picture per figure
            return self._cut_sheet(src, image, args, emit, started, own_alpha)
        if mode == "sheet_find":  # 🧩 just find the figures (boxes to check and fix before splitting)
            import postprocess.sheet as sheet
            if args.get("find") == "grid":
                boxes = sheet.grid_boxes(image.width, image.height, args.get("rows") or 1, args.get("cols") or 1)
            else:
                emit({"type": "status", "msg": "Finding the figures on the sheet"})
                boxes = sheet.find_figures(own_alpha if own_alpha is not None else self._cut_matte(src, image, emit, str(args.get("finder") or "birefnet")))
            return {"own_alpha": own_alpha is not None, "boxes": [list(map(int, b)) for b in boxes], "width": image.width, "height": image.height}
        emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
        m = self._cut_matte(src, image, emit, str(args.get("finder") or "birefnet"))
        if args.get("inner"):  # 🧩 one figure of a character sheet: its neighbours' bits are left out
            import postprocess.sheet as sheet
            m = sheet.keep_main(m, tuple(int(v) for v in args["inner"]), tuple(bool(v) for v in (args.get("edges") or (True,) * 4)))
        emit({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": 1})
        if mode == "mask":
            png = cut.selection_png(m, args.get("width") or image.width, args.get("height") or image.height)
            return {"mask": "data:image/png;base64," + base64.b64encode(png).decode(), "found": bool((m > 0.5).any())}
        if mode == "matte":
            tmp = paths.HOME / "tmp"
            tmp.mkdir(parents=True, exist_ok=True)
            for old in tmp.glob("cutout_matte_*.png"):
                try:
                    if time.time() - old.stat().st_mtime > 86400:
                        old.unlink()
                except OSError:
                    pass
            p = tmp / f"cutout_matte_{os.getpid()}_{int(time.time() * 1000)}.png"
            Image.fromarray(np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8), "L").save(p)
            return {"matte": str(p), "width": image.width, "height": image.height, "found": bool((m > 0.5).any())}
        if mode == "layers":  # 🗂 Split into layers: the subject (see-through) and the background with it filled in
            return self._cut_layers(src, image, m, args, emit, started)
        opts = {k: args.get(k) for k in ("threshold", "softness", "grow")}
        alpha = cut.refine(m, threshold=float(opts["threshold"] if opts["threshold"] is not None else 0.5),
                           softness=float(opts["softness"] if opts["softness"] is not None else 0.1),
                           grow=int(opts["grow"] or 0))
        if args.get("clean", True) is not False:
            alpha = cut.clean_bits(alpha)
        if args.get("invert"):  # ↔ keep the background, take the subject out
            alpha = 1.0 - alpha
        if args.get("fix"):  # ✍ touch-ups painted on the preview: red = keep, blue = take away
            alpha = cut.apply_fix(alpha, args["fix"])
        if not (alpha > 0.02).any():
            raise UserError("Nothing is left with these settings: lower the threshold, or grow the edge.")
        out = cut.compose(image, alpha, args.get("background"), fix_edges=args.get("fix_edges", True) is not False)
        if args.get("crop"):  # trim the see-through border around the subject
            ys, xs = np.nonzero(alpha > 0.02)
            pad = max(4, round(max(image.size) * 0.01))
            box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(image.width, xs.max() + 1 + pad), min(image.height, ys.max() + 1 + pad))
            out = out.crop(box)
        if args.get("square"):
            import postprocess.sheet as sheet
            out = sheet.on_square(out)
        settings = dict(src.get("settings") or {})
        settings.update({k: src.get(k) for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        settings["loras"] = src.get("loras") or []
        settings.update(width=out.width, height=out.height, seconds=round(time.time() - started, 1),
                        cutout={**opts, "background": args.get("background") or "transparent", "crop": bool(args.get("crop"))})
        if args.get("fix"):
            settings["cutout"]["touched_up"] = True
        path = self._save(out, settings, suffix="cutout")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="cutout")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        rp = args.get("replace")  # 🧩 a touched-up figure takes its old file's place in the sheet's folder (only there)
        if rp:
            import shutil
            target = Path(rp).resolve()
            sheets = (paths.IMAGES_DIR / "Sheets").resolve()
            if sheets in target.parents and target.exists():
                shutil.copy2(path, target.with_suffix(Path(path).suffix))
                if target.suffix != Path(path).suffix:
                    target.unlink(missing_ok=True)
        emit({"type": "image", "record": record})
        return record

    def procreate_layers(self, args, emit=None):
        """A Procreate file's layers, each as its own see-through PNG in the Library (top layer first), plus the
        finished picture. The .procreate file is only read."""
        import procreate
        emit = emit or self.emit
        path = str(args.get("path") or "")
        if not path.lower().endswith(".procreate") or not os.path.isfile(path):
            raise UserError("Pick a .procreate file.")
        emit({"type": "status", "msg": "Reading the Procreate layers…"})
        emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
        try:
            flat, doc = procreate.flattened(path)
            layers, _ = procreate.layers(path, include_hidden=bool(args.get("hidden")))
        except procreate.ProcreateError as e:
            raise UserError(str(e))
        records = []
        total = len(layers) + 1
        names = {}
        for i, (info, img) in enumerate([(None, flat)] + layers):
            if self.cancel_event.is_set():
                raise Cancelled()
            label = "flattened" if info is None else info["name"]
            names[label] = names.get(label, 0) + 1
            if info is not None and names[label] > 1:
                label = f"{label} ({names[label]})"
            settings = {"prompt": f"{doc['name']} · {label}", "width": img.width, "height": img.height, "seed": 0,
                        "procreate": {"file": os.path.basename(path), "layer": label,
                                      **({k: info[k] for k in ("opacity", "hidden", "clipped")} if info else {}),
                                      **({"blend": procreate.BLEND_NAMES.get(info["blend"], str(info["blend"]))} if info else {}),
                                      "position": i}}
            out = self._save(img, settings, suffix="layer" if info else "procreate")
            rec = self.library.add_image(out, settings, kind="layer" if info else "edited")
            rec["thumb"] = str(thumbs.make(rec["id"], out, img) or "") or None
            records.append(rec)
            emit({"type": "image", "record": rec})
            emit({"type": "progress", "image": 1, "images": 1, "step": i + 1, "steps": total})
        return {"records": records, "name": doc["name"], "layers": len(layers)}

    def _cut_sheet(self, src, image, args, emit, started, own_alpha=None):
        """🧩 A character sheet (a grid of poses, expressions, stickers…) -> each figure as its own picture: found on the
        sheet (args find "auto", or "grid" with rows / cols), cut out at full detail one by one (see-through PNGs, or
        just cropped with args cut False), saved to the Library and together in one folder -> {records, folder}"""
        import shutil
        import numpy as np
        import postprocess.cutout as cut
        import postprocess.sheet as sheet
        finder = str(args.get("finder") or "birefnet")
        w, h = image.size
        if args.get("boxes"):  # the boxes as you checked them (🔍 Find the figures, then moved / removed / drawn)
            boxes = [tuple(max(0, min(lim, int(v))) for v, lim in zip(b, (w, h, w, h))) for b in args["boxes"]]
            boxes = sheet.reading_order([b for b in boxes if b[2] - b[0] > 8 and b[3] - b[1] > 8])
        elif args.get("find") == "grid":
            boxes = sheet.grid_boxes(w, h, args.get("rows") or 1, args.get("cols") or 1)
        else:
            emit({"type": "status", "msg": "Finding the figures on the sheet"})
            boxes = sheet.find_figures(own_alpha if own_alpha is not None else self._cut_matte(src, image, emit, finder))
            if not boxes:
                raise UserError("No figures were found on this sheet: try Grid and set the rows and columns.")
        if len(boxes) > 200:
            raise UserError(f"That's {len(boxes)} pieces: use Grid with the sheet's rows and columns instead.")
        stem = Path(src.get("path") or "sheet").stem[:60] or "sheet"
        folder = paths.IMAGES_DIR / "Sheets" / f"{stem} {datetime.now().strftime('%Y-%m-%d %H.%M.%S')}"
        folder.mkdir(parents=True, exist_ok=True)
        cut_out = args.get("cut", True) is not False
        # a see-through sheet keeps its own edges (no finder: the model would redraw the outline and leave a fringe)
        sess = cut.session(finder=finder) if cut_out and own_alpha is None else None
        records, figures = [], []
        for n, box in enumerate(boxes, 1):
            emit({"type": "progress", "image": n, "images": len(boxes), "step": 0, "steps": 1})
            emit({"type": "status", "msg": f"Cutting out figure {n} of {len(boxes)}"})
            # a wide margin, so hands and arms that reach past the figure's cell aren't cut off (keep_main then drops
            # the neighbours that come into it)
            outer = sheet.grow_box(box, w, h, 0.35)
            piece = image.crop(outer)
            if cut_out:
                m = own_alpha[outer[1]:outer[3], outer[0]:outer[2]] if own_alpha is not None else cut.matte(piece, sess, finder)
                # sheets often have a dark halo or a coloured fringe around each figure: shrink the edge a little
                # (args shrink, px) and keep it fairly hard, so stickers come out clean
                if own_alpha is not None:  # its own soft edge as it is, only shrunk if asked
                    alpha = m.astype(np.float32).copy()
                    g = int(args.get("shrink") or 0)
                    if g:
                        alpha = cut._slide(cut._slide(alpha, g, "min", 1), g, "min", 0)
                else:
                    alpha = cut.refine(m, threshold=float(args.get("threshold") if args.get("threshold") is not None else 0.5),
                                       softness=min(0.06, float(args.get("softness") if args.get("softness") is not None else 0.06)),
                                       grow=int(args.get("grow") or 0) - int(args.get("shrink") or 0))
                inner = (box[0] - outer[0], box[1] - outer[1], box[2] - outer[0], box[3] - outer[1])
                alpha = sheet.keep_main(alpha, inner, (outer[0] > 0, outer[1] > 0, outer[2] < w, outer[3] < h))
                alpha = cut.clean_bits(alpha)  # specks of the halo left after shrinking
                tight = sheet.tight_box(alpha, max(4, round(max(piece.size) * 0.02)))
                if tight is None:
                    continue  # an empty cell
                out = cut.compose(piece, alpha, None, fix_edges=own_alpha is None).crop(tight)
            else:
                out = image.crop(box)
            if args.get("square"):
                out = sheet.on_square(out)
            settings = {"width": out.width, "height": out.height, "seconds": round(time.time() - started, 1),
                        "sheet": {"figure": n, "of": len(boxes), "find": "checked" if args.get("boxes") else args.get("find") or "auto",
                                  "own_edges": own_alpha is not None,
                                  "cut": cut_out, "shrink": int(args.get("shrink") or 0)}}
            path = self._save(out, settings, suffix=f"sheet{n:02d}")
            record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="cutout")
            record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
            copy = folder / f"{stem}_{n:02d}{Path(path).suffix}"
            try:
                shutil.copy2(path, copy)
            except OSError as e:
                print("[sheet] copy to folder failed:", e, flush=True)
            emit({"type": "image", "record": record})
            records.append(record)
            # for ✍ touching this one up later: where it is on the sheet
            figures.append({"sheet": str(src.get("path") or ""), "box": list(outer), "file": str(copy),
                            "inner": [box[0] - outer[0], box[1] - outer[1], box[2] - outer[0], box[3] - outer[1]],
                            "edges": [outer[0] > 0, outer[1] > 0, outer[2] < w, outer[3] < h]})
            emit({"type": "progress", "image": n, "images": len(boxes), "step": 1, "steps": 1})
        if not records:
            raise UserError("Every piece came out empty: try another Finder, or switch off Cut out each one.")
        return {"records": records, "figures": figures, "folder": str(folder), "found": len(boxes)}

    def _cut_layers(self, src, image, m, args, emit, started):
        import net
        import numpy as np
        from PIL import Image, ImageFilter
        import postprocess.cutout as cut
        import postprocess.heal as heal
        alpha = cut.refine(m, threshold=float(args.get("threshold") if args.get("threshold") is not None else 0.5),
                           softness=float(args.get("softness") if args.get("softness") is not None else 0.1),
                           grow=int(args.get("grow") or 0))
        alpha = cut.clean_bits(alpha)
        if not (alpha > 0.02).any():
            raise UserError("No subject was found with these settings: lower the threshold.")
        subject = cut.compose(image, alpha, None, fix_edges=True)
        # the background: what was behind the subject filled in (LaMa), a little past its edge
        mask = Image.fromarray(((alpha > 0.05) * 255).astype(np.uint8), "L").filter(
            ImageFilter.MaxFilter(max(3, (round(max(image.size) / 128) // 2) * 2 + 1)))
        emit({"type": "status", "msg": "Filling in the background behind the subject…"})
        if not heal.lama_downloaded() and not net.is_online():
            raise UserError("offline: the Smart fill model isn't on this Mac yet")
        sess = heal.lama_session(download=not heal.lama_downloaded())
        background = heal.heal(image, mask, method="lama", session=sess)
        base = dict(src.get("settings") or {})
        base.update({k: src.get(k) for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        records = []
        for label, img in (("subject", subject), ("background", background)):
            st = dict(base, width=img.width, height=img.height, seconds=round(time.time() - started, 1),
                      layer={"part": label, "of": os.path.basename(src["path"])})
            out = self._save(img, st, suffix=label)
            rec = self.library.add_image(out, st, parent_id=src.get("id"), kind="layer")
            rec["thumb"] = str(thumbs.make(rec["id"], out, img) or "") or None
            records.append(rec)
            emit({"type": "image", "record": rec})
        return {"records": records}

    def papercut(self, args, emit=None):
        """📄 Paper cut-out: the subject as a torn-paper sticker (border, shadow, print look, background)."""
        import postprocess.cutout as cut
        import postprocess.papercut as paper
        emit = emit or self.emit
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        started = time.time()
        emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 2})
        m = self._cut_matte(src, image, emit)
        emit({"type": "status", "msg": "Cutting it out of paper…"})
        emit({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": 2})
        alpha = cut.refine(m, threshold=float(args.get("threshold") or 0.5), softness=0.08, grow=int(args.get("grow") or 0))
        alpha = cut.clean_bits(alpha)
        opts = {"edge": float(args.get("edge") if args.get("edge") is not None else 2.0),
                "edge_colour": args.get("edge_colour") or "white",
                "rough": float(args.get("rough") if args.get("rough") is not None else 0.5),
                "shadow": float(args.get("shadow") if args.get("shadow") is not None else 0.6),
                "print_as": args.get("print_as") or "photo",
                "background": args.get("background") or "transparent"}
        try:
            out = paper.make(image, alpha, **opts, seed=int(args.get("seed") or 7))
        except ValueError as e:
            raise UserError(str(e))
        emit({"type": "progress", "image": 1, "images": 1, "step": 2, "steps": 2})
        settings = dict(src.get("settings") or {})
        settings.update({k: src.get(k) for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        settings["loras"] = src.get("loras") or []
        settings.update(width=out.width, height=out.height, seconds=round(time.time() - started, 1), papercut=opts)
        path = self._save(out, settings, suffix="papercut")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="papercut")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        emit({"type": "image", "record": record})
        return record

    @staticmethod
    def _film_opts(args):
        return {"stock": str(args.get("stock") or "warm_portrait"),
                "strength": max(0.0, min(1.0, float(args.get("strength") if args.get("strength") is not None else 1.0))),
                "grain": max(0.0, min(2.0, float(args.get("grain") if args.get("grain") is not None else 1.0))),
                "halation": max(0.0, min(2.0, float(args.get("halation") if args.get("halation") is not None else 1.0)))}

    def film(self, args, emit=None):
        """🎞 Film look (Tools): the picture's colours, grain and halation as on one of five kinds of film (no model)."""
        import postprocess.film as film
        emit = emit or self.emit
        src, image = self._source_picture(args)
        started = time.time()
        opts = self._film_opts(args)
        emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
        try:
            out = film.apply(image, **opts, seed=int(args.get("seed") or 7))
        except ValueError as e:
            raise UserError(str(e))
        emit({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": 1})
        settings = dict(src.get("settings") or {})
        settings.update({k: src.get(k) for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        settings["loras"] = src.get("loras") or []
        settings.update(width=out.width, height=out.height, seconds=round(time.time() - started, 1),
                        film=dict(opts, look=film.STOCKS[opts["stock"]]["label"]))
        path = self._save(out, settings, suffix="film")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="film")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        emit({"type": "image", "record": record})
        return record

    def gradient_map(self, args, emit=None):
        """🌈 Gradient map: the selected part (or the whole picture) recoloured by its light and shade (no model)."""
        import numpy as np
        from PIL import Image, ImageFilter
        import detailer
        import postprocess.gradient_map as gm
        emit = emit or self.emit
        src, image = self._source_picture(args)
        started = time.time()
        try:
            opts = gm.opts_of(args)
        except ValueError as e:
            raise UserError(str(e))
        def soft_mask(data, what):
            try:
                m = detailer.decode_mask(data, image.size)
            except Exception:
                raise UserError(f"Couldn't read {what}.")
            if not m.getbbox():
                return None
            return np.asarray(m.convert("L").filter(ImageFilter.GaussianBlur(max(1, min(image.size) // 500))), np.float32) / 255
        mask = None
        if args.get("mask"):
            mask = soft_mask(args.get("mask"), "the selected area")
            if mask is None:
                raise UserError("Select or paint the part to recolour first (or clear the painting to recolour the whole picture).")
        # 🎨 colour areas on top (eyes, lips, a logo…): each its own painting, colour, opacity and blending mode
        areas = []
        for i, a in enumerate((args.get("areas") or [])[:12]):
            if not isinstance(a, dict) or not a.get("mask") or a.get("on") is False:
                continue
            am = soft_mask(a.get("mask"), f"colour area {i + 1}")
            if am is None:
                continue
            try:
                areas.append((am, gm.opts_of(a)))
            except ValueError as e:
                raise UserError(f"Colour area {i + 1}: {e}")
        base_on = args.get("base_on") is not False
        if not base_on and not areas:
            raise UserError("Turn on the main recolour, or paint a colour area first.")
        emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
        rgba = image.convert("RGBA")
        res = np.asarray(rgba.convert("RGB"))
        if base_on:
            res = gm.apply(res, mask, **opts)
        for am, ao in areas:
            res = gm.apply(res, am, **ao)
        out = Image.fromarray(res)
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            out.putalpha(rgba.getchannel("A"))
        emit({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": 1})
        settings = dict(src.get("settings") or {})
        settings.update({k: src.get(k) for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        settings["loras"] = src.get("loras") or []
        settings.update(width=out.width, height=out.height, seconds=round(time.time() - started, 1),
                        gradient_map={**{k: v for k, v in opts.items() if k != "stops"}, **({"stops": opts["stops"]} if "stops" in opts else {}),
                                      "selected": mask is not None, "main": base_on,
                                      **({"areas": [{k: v for k, v in ao.items()} for _, ao in areas]} if areas else {})})
        path = self._save(out, settings, suffix="recolour")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="recolour")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        emit({"type": "image", "record": record})
        return record

    @staticmethod
    def _fx_opts(args):
        """✨ Effects lab: the effect and its settings, checked."""
        num = lambda k, d, lo, hi: max(lo, min(hi, float(args.get(k) if args.get(k) is not None else d)))  # noqa: E731
        eff = args.get("effect") if args.get("effect") in ("sparkler", "engrave", "glass") else "engrave"
        if eff == "sparkler":
            return eff, {"colour": str(args.get("colour") or "gold"), "glow": num("glow", 1, 0, 3),
                         "sparks": num("sparks", 1, 0, 3), "night": args.get("night", True) is not False,
                         "light": num("light", 1, 0, 3)}
        if eff == "glass":
            return eff, {"shape": args.get("shape") if args.get("shape") in ("diamond", "circle", "arch", "band", "all", "paint") else "diamond",
                         "cx": num("cx", 0.4, 0, 1), "cy": num("cy", 0.5, 0, 1), "size": num("size", 0.6, 0.1, 1.5),
                         "rib": num("rib", 1, 0.3, 4), "strength": num("strength", 1, 0, 3)}
        return eff, {"style": "dots" if args.get("style") == "dots" else "lines", "spacing": num("spacing", 1, 0.4, 4),
                     "angle": num("angle", 45, -90, 90), "ink": str(args.get("ink") or "black"),
                     "cross": args.get("cross", True) is not False, "contrast": num("contrast", 1, 0.3, 2.5)}

    def _fx_apply(self, image, args):
        import detailer
        import postprocess.fx as fxm
        eff, opts = self._fx_opts(args)
        try:
            if eff == "sparkler":
                if not args.get("mask"):
                    raise ValueError("Paint the path for the sparkler first (🖌 Paint the path)")
                mask = detailer.decode_mask(args.get("mask"), image.size)
                return fxm.sparkler(image.convert("RGB"), mask, **opts), eff, opts
            if eff == "glass" and opts["shape"] == "paint":  # 🖌 where you painted or selected
                if not args.get("mask"):
                    raise ValueError("Paint or select where the glass goes first (🖌 Paint where)")
                return fxm.glass(image, **{k: v for k, v in opts.items() if k != "shape"},
                                 mask=detailer.decode_mask(args.get("mask"), image.size)), eff, opts
            return getattr(fxm, eff)(image, **opts), eff, opts
        except ValueError as e:
            raise UserError(str(e)[:1].upper() + str(e)[1:] + ".")

    FX_NAMES = {"sparkler": "✨ Sparkler trail", "engrave": "✒️ Engraving", "glass": "🪟 Fluted glass"}

    def fx(self, args, emit=None):
        """✨ Effects lab (Tools): sparkler trail, line engraving / halftone, fluted glass (no model)."""
        emit = emit or self.emit
        src, image = self._source_picture(args)
        started = time.time()
        emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
        out, eff, opts = self._fx_apply(image, args)
        emit({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": 1})
        settings = dict(src.get("settings") or {})
        settings.update({k: src.get(k) for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        settings["loras"] = src.get("loras") or []
        settings.update(width=out.width, height=out.height, seconds=round(time.time() - started, 1),
                        fx=dict(opts, effect=eff, name=self.FX_NAMES[eff]))
        path = self._save(out, settings, suffix="fx")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="fx")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        emit({"type": "image", "record": record})
        return record

    def fx_preview(self, args):
        """✨ A small preview of the effect (about 640 px, not saved): -> data URL."""
        import base64
        import io
        from PIL import Image
        _, image = self._source_picture(args)
        k = min(1.0, 640 / max(image.size))
        if k < 1:
            image = image.resize((max(1, int(image.width * k)), max(1, int(image.height * k))), Image.LANCZOS)
        out, _, _ = self._fx_apply(image, args)
        buf = io.BytesIO()
        out.convert("RGB").save(buf, "JPEG", quality=88)
        return {"src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}

    def film_preview(self, args):
        """🎞 A small preview of the film look (about 640 px, not saved): -> data URL."""
        import base64
        import io
        import postprocess.film as film
        from PIL import Image
        _, image = self._source_picture(args)
        image = image.convert("RGB")
        k = min(1.0, 640 / max(image.size))
        if k < 1:
            image = image.resize((max(1, int(image.width * k)), max(1, int(image.height * k))), Image.LANCZOS)
        try:
            out = film.apply(image, **self._film_opts(args), seed=7)
        except ValueError as e:
            raise UserError(str(e))
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=88)
        return {"src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}

    def papercut_preview(self, args):
        """📄 A small, quick preview of the paper cut-out with its settings, from the subject Cut out already found
        (nothing is saved, no model is run). None if the subject hasn't been found yet."""
        import base64
        import io
        import cv2
        import postprocess.cutout as cut
        import postprocess.papercut as paper
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        key = (src["path"], os.path.getmtime(src["path"]) if os.path.exists(src["path"]) else 0, image.size)
        m = self._cut_cache.get(key)
        if m is None:
            return None
        alpha = cut.refine(m, threshold=float(args.get("threshold") or 0.5), softness=0.08, grow=int(args.get("grow") or 0))
        alpha = cut.clean_bits(alpha)
        k = min(1.0, 720 / max(image.size))
        if k < 1:
            size = (max(1, round(image.width * k)), max(1, round(image.height * k)))
            image = image.resize(size)
            alpha = cv2.resize(alpha.astype("float32"), size, interpolation=cv2.INTER_AREA)
        try:
            out = paper.make(image, alpha, edge=float(args.get("edge") if args.get("edge") is not None else 2.0),
                             edge_colour=args.get("edge_colour") or "white",
                             rough=float(args.get("rough") if args.get("rough") is not None else 0.5),
                             shadow=float(args.get("shadow") if args.get("shadow") is not None else 0.6),
                             print_as=args.get("print_as") or "photo", background=args.get("background") or "transparent",
                             seed=int(args.get("seed") or 7))
        except ValueError:
            return None
        buf = io.BytesIO()
        out.save(buf, "PNG")
        return {"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                "width": out.width, "height": out.height}

    def heal(self, args, emit=None):
        """🩹 Remove: fill the painted area from its surroundings (LaMa, or OpenCV's quick fill)."""
        import detailer
        import net
        import postprocess.heal as heal
        emit = emit or self.emit  # Tools' side lane passes its own (so it doesn't take over the running job's progress)
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        try:
            mask = detailer.decode_mask(args.get("mask"), image.size)
        except Exception:
            raise UserError("Couldn't read the painted area.")
        if not mask.getbbox():
            raise UserError("Paint over what you want to remove first.")
        grow = int(args.get("grow") or 0)
        if grow > 0:  # 🪡 Puppet warp's background: cover the subject's edge fully, so no outline is left behind
            from PIL import ImageFilter
            mask = mask.convert("L").point(lambda v: 255 if v > 127 else 0).filter(ImageFilter.MaxFilter(min(61, grow * 2 + 1)))
        method = args.get("method") if args.get("method") in ("quick", "fast") else "lama"
        started = time.time()
        emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
        sess = None
        if method == "fast":  # ⚡ MI-GAN (~30 MB once)
            if not heal.migan_downloaded():
                if net.strict:
                    raise UserError("⚡ Fast fill needs a one-time download of MI-GAN (~30 MB), and Strict offline mode "
                                    "is on. Turn it off in Settings → Privacy, or pick Quick fill.")
                emit({"type": "status", "msg": f"Downloading the fast Remove model (MI-GAN, ~{heal.MIGAN_MB} MB, first time only)…"})
                net.set_online(True)
                try:
                    sess = heal.migan_session(download=True)
                finally:
                    net.set_online(False)
            else:
                sess = heal.migan_session(download=False)
        if method == "lama":
            if not heal.lama_downloaded():
                if net.strict:
                    raise UserError("Remove needs a one-time download of the LaMa model (~208 MB), and Strict offline mode "
                                    "is on. Turn it off in Settings → Privacy, or pick Quick fill.")
                emit({"type": "status", "msg": f"Downloading the Remove model (LaMa, ~{heal.LAMA_MB} MB, first time only)…"})
                net.set_online(True)
                try:
                    sess = heal.lama_session(download=True)
                finally:
                    net.set_online(False)
            else:
                sess = heal.lama_session(download=False)
        emit({"type": "status", "msg": "Removing what you painted…"})
        try:
            out = heal.heal(image, mask, method=method, session=sess)
        except ValueError as e:
            raise UserError(str(e))
        emit({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": 1})
        if args.get("temp"):  # a working picture (Puppet warp's filled background): not saved to the Library
            tmp = paths.HOME / "tmp"
            tmp.mkdir(parents=True, exist_ok=True)
            for old in tmp.glob("puppet_bg_*.png"):  # yesterday's working pictures
                try:
                    if time.time() - old.stat().st_mtime > 86400:
                        old.unlink()
                except OSError:
                    pass
            p = tmp / f"puppet_bg_{os.getpid()}_{int(time.time() * 1000)}.png"
            out.save(p)
            return {"path": str(p), "temp": True, "width": out.width, "height": out.height}
        settings = dict(src.get("settings") or {})
        settings.update({k: src.get(k) for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        settings["loras"] = src.get("loras") or []
        settings.update(width=out.width, height=out.height, seconds=round(time.time() - started, 1),
                        heal={"method": method})
        path = self._save(out, settings, suffix="healed")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="healed")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        emit({"type": "image", "record": record})
        return record

    def relight(self, args, emit=None):
        """💡 Relight with IC-Light: the subject drawn again under the light you describe (on one of your SD 1.5 models)."""
        import net
        import numpy as np
        import postprocess.relight as rl
        emit = emit or self.emit
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        light = " ".join(str(args.get("prompt") or "").split())
        ref_img = None
        if args.get("reference"):  # 🖼 lit like a reference picture (IC-Light's background-conditioned model)
            _, ref_img = self._source_picture({"path": args["reference"]}, "reference picture")
            ref_img = ref_img.convert("RGB")
        if not light and ref_img is None:
            raise UserError("Describe the light first (e.g. “sunset over the sea”, “neon light, city”), or give a reference picture.")
        subject = " ".join(str(args.get("subject") or "").split())
        direction = args.get("direction") if args.get("direction") in rl.DIRECTIONS else "none"
        model_id = args.get("model")
        spec = all_models().get(model_id or "")
        if not spec or spec.get("family") != "sd15" or spec.get("inpaint"):
            raise UserError("Relight runs on a Stable Diffusion 1.5 model: pick one of yours (a realistic one works best), "
                            "or download Stable Diffusion 1.5 in Models.")
        base = int(args.get("size") or 640)
        base = base if base in (512, 640, 768) else 640
        if 0 < total_ram_gb() < 12:  # 640 / 768 (960+ px detail pass) run an 8 GB Mac out of memory: it seems to freeze
            base = 512
        # ⚡ Fast / Standard / ★ Best (Fast: fewer steps and no detail pass, several times quicker)
        steps, hires = rl.speed_plan(args.get("speed"), args.get("hires", True) is not False, args.get("steps"))
        cfg = float(args.get("cfg") or 2.0)
        seed = int(args["seed"]) if str(args.get("seed") or "").lstrip("-").isdigit() and int(args["seed"]) >= 0 \
            else int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
        started = time.time()
        wfile = rl.FILE_BG if ref_img is not None else rl.FILE
        if rl.downloaded(wfile):
            weights = rl.weights_path(download=False, file=wfile)
        else:
            if net.strict:
                raise UserError(f"Relight needs a one-time download of IC-Light (~{rl.MB / 1000:.1f} GB), and Strict "
                                "offline mode is on. Turn it off in Settings → Privacy.")
            if free_disk_gb(_hub_dir()) < rl.MB / 1000 + 3:
                raise UserError(f"Relight needs a one-time ~{rl.MB / 1000:.1f} GB download and the disk is nearly full.")
            emit({"type": "status", "msg": f"Downloading IC-Light{' (reference light)' if ref_img is not None else ''} "
                                           f"(~{rl.MB / 1000:.1f} GB, first time only)…"})
            net.set_online(True)
            try:
                with net.hf_progress(rl.REPO, "IC-Light" + (" (reference light)" if ref_img is not None else ""), rl.MB, emit):
                    weights = rl.weights_path(download=True, file=wfile)
            except Exception as e:
                raise UserError(f"Couldn't download IC-Light ({e}). Check the internet connection and try again.")
            finally:
                net.set_online(False)
        alpha = self._cut_matte(src, image, emit, finder=args.get("finder") or "birefnet")
        fg = rl.foreground(image, alpha)
        key = ("relight", model_id, wfile)
        if self.loaded_key != key or self.pipe is None:
            self.load(model_id)  # a fresh copy of the model (no LoRAs in it); normal pictures load it again afterwards
            emit({"type": "status", "msg": "Adding IC-Light to the model…"})
            try:
                rl.patch_unet(self.pipe.unet, weights)
            except Exception as e:
                self.unload()
                raise UserError(f"IC-Light couldn't be added to {spec['label']} ({e}). Try Stable Diffusion 1.5 or "
                                "another SD 1.5 model.")
            self.loaded_key = key
        t = self.torch()
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
        pipe = self.pipe
        turbo = args.get("speed") == "turbo"
        if turbo:  # ⚡ Turbo: the LCM speed LoRA and sampler, ~6 steps; if it can't be used, this one runs at Fast
            try:
                self.apply_loras([], extra=[(FAST_ADAPTER, self._relight_lcm_file(emit), 1.0, "Turbo (LCM)")])
                pipe.scheduler, _ = samplers.build_scheduler(self.family, "lcm", self.base_scheduler_config)
                cfg = min(cfg, rl.TURBO_CFG)
            except Exception as e:
                print("[relight] Turbo unavailable, using Fast:", repr(e), flush=True)
                emit({"type": "status", "msg": f"Turbo isn't available ({str(e)[:120]}): relighting at Fast instead…"})
                turbo = False
                steps, hires = rl.speed_plan("fast", hires)
        if not turbo:
            self.apply_loras([])  # no speed LoRA left over from a Turbo run
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                self.base_scheduler_config, algorithm_type="sde-dpmsolver++", use_karras_sigmas=True)
        i2i = StableDiffusionImg2ImgPipeline(**pipe.components)
        i2i.set_progress_bar_config(disable=True)
        vae = pipe.vae
        sf = vae.config.scaling_factor

        def enc(arr):
            return vae.encode(rl.to_tensor(arr).to(vae.device, vae.dtype)).latent_dist.mode() * sf

        def dec(lat):
            px = vae.decode(lat.to(vae.dtype) / sf).sample[0].movedim(0, -1)
            return (px.float() * 127.5 + 127.5).clamp(0, 255).byte().cpu().numpy()

        w, h = rl.sizes(image.width, image.height, base)
        lo_steps = steps if direction == "none" and args.get("reference") is None else int(round(steps / 0.9))
        hi_steps = int(round(steps / 0.5))
        done = [0]
        total = (steps if direction == "none" and not args.get("reference") else int(round(lo_steps * 0.9))) + (int(round(hi_steps * 0.5)) if hires else 0)

        def on_step(p, i, ts, kw):
            if self.cancel_event.is_set():
                raise Cancelled()
            done[0] += 1
            emit({"type": "progress", "image": 1, "images": 1, "step": min(done[0], total), "steps": total})
            return kw

        prompt = ", ".join(x for x in (subject, light, rl.ADDED) if x)
        conds = lambda W, H: (t.cat([enc(rl.fit(fg, W, H)), enc(rl.fit(np.asarray(ref_img), W, H))], dim=1)
                              if ref_img is not None else enc(rl.fit(fg, W, H)))
        gen = t.Generator("cpu").manual_seed(seed)
        common = dict(prompt=prompt, negative_prompt=rl.NEGATIVE, guidance_scale=cfg, generator=gen, output_type="latent",
                      callback_on_step_end=on_step)
        emit({"type": "status", "msg": "Relighting…"})
        # the same memory savers as normal pictures (attention slicing, VAE tiling): without them an 8 GB Mac
        # swaps so hard on the 960 px detail pass that Relight looks frozen
        self._tune_for_size(pipe, w, h)
        with t.inference_mode():
            concat = conds(w, h)
            if ref_img is not None:  # IC-Light's background mode: start from the reference, lit around the subject
                lat = i2i(image=enc(rl.fit(np.asarray(ref_img), w, h)), strength=0.9, num_inference_steps=lo_steps,
                          cross_attention_kwargs={"concat_conds": concat}, **common).images
            elif direction == "none":
                lat = pipe(width=w, height=h, num_inference_steps=steps, cross_attention_kwargs={"concat_conds": concat},
                           **common).images
            else:
                lat = i2i(image=enc(rl.gradient(direction, w, h)), strength=0.9, num_inference_steps=lo_steps,
                          cross_attention_kwargs={"concat_conds": concat}, **common).images
            px = dec(lat)
            if hires:  # IC-Light's second pass: 1.5× larger, half the noise, for detail
                emit({"type": "status", "msg": "Relighting: adding detail…"})
                w2, h2 = int(round(w * 1.5 / 64)) * 64, int(round(h * 1.5 / 64)) * 64
                self._tune_for_size(pipe, w2, h2)
                from PIL import Image
                big = np.asarray(Image.fromarray(px).resize((w2, h2), Image.LANCZOS))
                lat = i2i(image=enc(big), strength=0.5, num_inference_steps=hi_steps,
                          cross_attention_kwargs={"concat_conds": conds(w2, h2)}, **common).images
                px = dec(lat)
        from PIL import Image
        out = Image.fromarray(px)
        bg_mode = args.get("background") if args.get("background") in ("keep", "keep_relit", "new") else "keep"
        keep_bg = bg_mode != "new"
        full_size = args.get("full_size", True) is not False
        warmth = max(-1.0, min(1.0, float(args.get("warmth") or 0)))
        colour = args.get("colour") if isinstance(args.get("colour"), str) and len(args["colour"]) == 7 else None
        if full_size or keep_bg or warmth or colour:
            emit({"type": "status", "msg": "Relighting: finishing at full size…" if full_size else "Relighting: finishing…"})
            depth = None
            if bg_mode == "keep_relit":  # which way the scene's surfaces face, so the new light falls on them
                try:
                    emit({"type": "status", "msg": "Relighting: reading the scene's depth for the background light…"})
                    depth = self._get_depth_estimator("small")(image.convert("RGB"))["depth"].convert("L").resize(image.size)
                except Exception as e:
                    print("[relight] no depth for the background light:", e, flush=True)

            def upscale(img, size):  # IC-Light's picture back to the original size: a quick upscaler, else plain resizing
                if size[0] <= img.width * 1.15:
                    return img.resize(size, Image.LANCZOS)
                try:
                    import postprocess.realesrgan as rs
                    dev = t.device(self.device())
                    if dev.type == "mps":
                        t.mps.empty_cache()
                    emit({"type": "status", "msg": "Relighting: sharpening it back to full size…"})
                    return rs.upscale("realesr_general_x4v3", img, size[0] / img.width, dev,
                                      t.float16 if dev.type in ("mps", "cuda") else t.float32, emit, tile=192)
                except Exception as e:
                    print("[relight] upscaler skipped:", e, flush=True)
                    return img.resize(size, Image.LANCZOS)

            src_img = image if full_size else image.resize(rl.crop_size(image.size, out.size), Image.LANCZOS)
            a_full = alpha if full_size else np.asarray(Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).resize(src_img.size), dtype=np.float32) / 255.0
            out = rl.finish(src_img, a_full, out, mode=bg_mode, depth=depth if full_size or depth is None else depth.resize(src_img.size),
                            direction=direction, shadow=args.get("shadow", True) is not False and keep_bg,
                            blend=args.get("blend", True) is not False and keep_bg, warmth=warmth, colour=colour,
                            upscale=upscale if full_size else None)
        settings = dict(src.get("settings") or {})
        settings.update(prompt=prompt, negative_prompt=rl.NEGATIVE, model=model_id, sampler="dpmpp_2m_sde_karras",
                        steps=steps, cfg=cfg, seed=seed, width=out.width, height=out.height,
                        seconds=round(time.time() - started, 1),
                        relight={"light": light, "subject": subject, "direction": direction, "hires": hires,
                                 **({"reference": str(args["reference"])} if ref_img is not None else {}),
                                 "background": {"keep": "kept", "keep_relit": "kept, relit", "new": "new"}[bg_mode],
                                 **({"warmth": warmth} if warmth else {}), **({"colour": colour} if colour else {})})
        settings["loras"] = []
        path = self._save(out, settings, suffix="relit")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="relit")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        emit({"type": "image", "record": record})
        return record

    def make_splat(self, args, emit=None):
        """🧊 Make 3D (16 GB+ Macs): a picture as a 3D Gaussian splat .ply with Speridlabs' Idol, in its own process
        (see idol3d.py). Idol finds and frames the object itself."""
        import idol3d
        import net
        from PIL import Image
        emit = emit or self.emit
        if idol3d.ram_gb() < idol3d.MIN_RAM_GB:
            raise UserError(f"Make 3D needs a Mac with 16 GB of memory or more (this one has {idol3d.ram_gb():.0f} GB).")
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        started = time.time()
        if not idol3d.env_ready():
            if net.strict:
                raise UserError("Make 3D needs a one-time download (its code and the models), and Strict offline mode "
                                "is on. Turn it off in Settings → Privacy.")
            net.set_online(True)
            try:
                idol3d.setup(emit, self.cancel_event)
            except idol3d.IdolError as e:
                raise UserError(str(e))
            finally:
                net.set_online(False)
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        pic = tmp / f"idol_in_{os.getpid()}.png"
        image.save(pic)
        self.unload()  # Idol runs in its own process: give it the memory
        self.drop_helpers()
        day = paths.IMAGES_DIR / "3D"
        day.mkdir(parents=True, exist_ok=True)
        stem = day / f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}_{_slug(Path(src['path']).stem)}"
        seed = int(args["seed"]) if str(args.get("seed") or "").isdigit() else int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
        quality = args.get("quality") if args.get("quality") in idol3d.QUALITY else "standard"
        steps, gaussians = idol3d.settings_for(quality)
        mode = "real" if args.get("mode") == "real" else "synthetic"
        opts = {"steps": steps, "gaussians": gaussians, "seed": seed, "mode": mode}
        try:
            r = idol3d.run(pic, str(stem), opts, emit, self.cancel_event)
        except idol3d.IdolError as e:
            raise UserError(f"Make 3D didn't finish: {e}")
        finally:
            try:
                pic.unlink()
            except OSError:
                pass
        prev = Image.open(r["preview"]).convert("RGB")
        settings = dict(src.get("settings") or {})
        settings.update(seed=seed, width=prev.width, height=prev.height, seconds=round(time.time() - started, 1),
                        splat={"ply": r["ply"], "input": r.get("input"), "gaussians": r.get("gaussians"),
                               "steps": steps, "quality": quality, "mode": mode, "model": idol3d.WEIGHTS})
        settings["loras"] = []
        path = self._save(prev, settings, suffix="3d")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="splat3d")
        record["thumb"] = str(thumbs.make(record["id"], path, prev) or "") or None
        emit({"type": "image", "record": record})
        return dict(record, ply=r["ply"])

    def make3d(self, args, emit=None):
        """🧊 Make 3D: the subject of a picture as a 3D model (Hunyuan3D 2 mini, in its own process; see mesh3d.py).
        With engine "idol": a Gaussian splat instead (make_splat)."""
        if args.get("engine") == "idol":
            return self.make_splat(args, emit)
        import mesh3d
        import net
        import numpy as np
        from PIL import Image
        emit = emit or self.emit
        if not args.get("accepted"):
            raise UserError("Make 3D uses Tencent Hunyuan 3D 2.0: tick that you accept its licence first.")
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        started = time.time()
        if not mesh3d.env_ready():
            if net.strict:
                raise UserError("Make 3D needs a one-time download (its code and libraries), and Strict offline mode is "
                                "on. Turn it off in Settings → Privacy.")
            net.set_online(True)
            try:
                mesh3d.setup(emit, self.cancel_event)
            except mesh3d.Mesh3DError as e:
                raise UserError(str(e))
            finally:
                net.set_online(False)
        alpha = self._cut_matte(src, image, emit, finder=args.get("finder") or "birefnet")
        rgba = image.copy()
        rgba.putalpha(Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)))
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        cut = tmp / f"mesh3d_in_{os.getpid()}.png"
        rgba.save(cut)
        self.unload()  # the 3D model runs in its own process: give it the memory
        self.drop_helpers()
        day = paths.IMAGES_DIR / "3D"
        day.mkdir(parents=True, exist_ok=True)
        stem = day / f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}_{_slug(Path(src['path']).stem)}"
        seed = int(args["seed"]) if str(args.get("seed") or "").isdigit() else int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
        opts = {"steps": max(5, min(50, int(args.get("steps") or 30))),
                "octree": int(args.get("octree") or 380) if int(args.get("octree") or 380) in (256, 380, 512) else 380,
                "guidance": float(args.get("guidance") or 5.5), "faces": int(args.get("faces") or 40000), "seed": seed}
        if not mesh3d.model_downloaded():
            net.set_online(True)
        try:
            r = mesh3d.run(cut, str(stem), opts, emit, self.cancel_event)
        except mesh3d.Mesh3DError as e:
            raise UserError(f"Make 3D didn't finish: {e}")
        finally:
            net.set_online(False)
            try:
                cut.unlink()
            except OSError:
                pass
        prev = Image.open(r["preview"]).convert("RGB")
        settings = dict(src.get("settings") or {})
        settings.update(seed=seed, width=prev.width, height=prev.height, seconds=round(time.time() - started, 1),
                        mesh3d={"glb": r["glb"], "obj": r["obj"], "faces": r.get("faces"), "vertices": r.get("vertices"),
                                "steps": opts["steps"], "octree": opts["octree"], "model": mesh3d.REPO})
        settings["loras"] = []
        path = self._save(prev, settings, suffix="3d")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="mesh3d")
        record["thumb"] = str(thumbs.make(record["id"], path, prev) or "") or None
        emit({"type": "image", "record": record})
        return dict(record, glb=r["glb"], obj=r["obj"])

    EDIT_MODEL = "flux2_klein_mlx_q4"
    # ↔ Expand with FLUX.2 Klein: fal's outpaint LoRA (Apache-2.0, 76 MB). The picture goes in with a pure green
    # border where the new area should be, and this prompt asks the model to fill it.
    OUTPAINT_LORA = {"repo": "fal/flux-2-klein-4B-outpaint-lora", "revision": "b11770ac6a3cf9325dcf81742c12b1c4e257880f",
                     "file": "flux-outpaint-lora.safetensors", "mb": 76, "scale": 1.1,
                     "prompt": "Fill the green spaces according to the image"}

    def _outpaint_lora_file(self):
        """The outpaint LoRA on this Mac, downloaded once (from its publisher on Hugging Face, pinned version)."""
        import net
        from huggingface_hub import hf_hub_download
        L = self.OUTPAINT_LORA
        try:
            return hf_hub_download(L["repo"], L["file"], revision=L["revision"], local_files_only=True)
        except Exception:
            pass
        if net.strict:
            raise UserError(f"Expand with FLUX.2 needs a one-time download of the outpaint LoRA (~{L['mb']} MB), and "
                            "Strict offline mode is on. Turn it off in Settings → Privacy, or expand with the model at "
                            "the top instead.")
        self.emit({"type": "status", "msg": f"Downloading the outpaint LoRA (~{L['mb']} MB, first time only)…"})
        net.set_online(True)
        try:
            return hf_hub_download(L["repo"], L["file"], revision=L["revision"])
        finally:
            net.set_online(False)

    @staticmethod
    def green_canvas(image, left=0, right=0, top=0, bottom=0):
        """The picture on a bigger canvas whose new area is pure green (#00FF00), as the outpaint LoRA expects.
        -> (canvas, box where the original sits)"""
        from PIL import Image
        w, h = image.size
        canvas = Image.new("RGB", (w + left + right, h + top + bottom), (0, 255, 0))
        canvas.paste(image.convert("RGB"), (left, top))
        return canvas, (left, top, left + w, top + h)

    @staticmethod
    def zoom_out_prompt(pads, w, h):
        """🧠 MiniMax-H3-Image's Expand instruction: zoom out from Picture 1 towards the sides being added."""
        sides = [n for n in ("top", "bottom", "left", "right") if pads.get(n)]
        words = {"top": "above", "bottom": "below", "left": "to the left of", "right": "to the right of"}
        where = " and ".join(words[n] for n in sides) or "around"
        tall, wide = (pads.get("top") or pads.get("bottom")), (pads.get("left") or pads.get("right"))
        frame = "a taller" if tall and not wide else "a wider" if wide and not tall else "a bigger"
        return (f"Zoom out from <Picture 1>: show the same scene in {frame} frame, revealing more of the surroundings "
                f"{where} it, painted with real, sharp detail in the same light, colours, perspective and style. "
                "Everything in <Picture 1> stays exactly the same (same people, pose, faces, clothes and lighting), at "
                "the same size, only with more of the scene around it. One seamless photo: no border, no frame, no "
                "blur, no collage.")

    @staticmethod
    def locate_in(drawn, original, box, min_score=0.45):
        """Find your picture inside a zoomed-out result (any position, 0.55-1.3x the size it should be), then scale
        and move the result so your picture lands exactly on box. -> (placed result or None, info). None when it
        isn't found clearly, or when lining it up would leave part of the canvas empty."""
        import cv2
        import numpy as np
        from PIL import Image
        Wc, Hc = drawn.size
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        f = 384 / max(Wc, Hc)
        D = np.asarray(drawn.convert("L").resize((max(8, round(Wc * f)), max(8, round(Hc * f))), Image.BILINEAR),
                       np.float32)
        O = original.convert("L")
        best = (-1.0, 1.0, 0, 0)
        for s in np.linspace(0.55, 1.3, 31):
            tw, th = round(w * f * s), round(h * f * s)
            if tw < 8 or th < 8 or tw > D.shape[1] or th > D.shape[0]:
                continue
            T = np.asarray(O.resize((tw, th), Image.BILINEAR), np.float32)
            res = cv2.matchTemplate(D, T, cv2.TM_CCOEFF_NORMED)
            _, score, _, (bx, by) = cv2.minMaxLoc(res)
            if score > best[0]:
                best = (float(score), float(s), bx / f, by / f)
        score, s, fx, fy = best
        info = {"score": round(score, 3), "scale": round(s, 3), "at": (round(fx), round(fy))}
        if score < min_score:
            return None, info
        r = 1 / s  # enlarge (or shrink) the result so its copy of your picture is your picture's size
        ox, oy = x0 - fx * r, y0 - fy * r  # where the scaled result's top-left goes on the canvas
        bw, bh = Wc * r, Hc * r
        cover = min(-ox, -oy, ox + bw - Wc, oy + bh - Hc)  # >= 0 when the scaled result covers the whole canvas
        if cover < -max(3, 0.01 * max(Wc, Hc)):
            info["gap"] = round(-cover)
            return None, info
        big = np.asarray(drawn.convert("RGB").resize((max(1, round(bw)), max(1, round(bh))), Image.LANCZOS))
        pad = int(max(0, -cover)) + 2
        big = np.pad(big, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        sx, sy = round(-ox) + pad, round(-oy) + pad
        return Image.fromarray(np.ascontiguousarray(big[sy:sy + Hc, sx:sx + Wc])), info

    @staticmethod
    def align_to_original(result, original, box, max_shift=64):
        """FLUX.2 may redraw the scene a few pixels off. Find how far its version of your picture moved (phase
        correlation on a small grey copy), move the whole result back by that much, and say how different the
        picture area still is (0 = identical, 1 = unrelated; above ~0.35 it was redrawn). -> (aligned result, (dx, dy), difference)"""
        from PIL import Image
        import numpy as np
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        f = min(1.0, 256 / max(w, h))
        sw, sh = max(8, int(w * f)), max(8, int(h * f))
        a = np.asarray(original.convert("L").resize((sw, sh), Image.BILINEAR), dtype=np.float32)
        b = np.asarray(result.crop(box).convert("L").resize((sw, sh), Image.BILINEAR), dtype=np.float32)
        a -= a.mean()
        b -= b.mean()
        win = np.outer(np.hanning(sh), np.hanning(sw)).astype(np.float32)
        A, B = np.fft.fft2(a * win), np.fft.fft2(b * win)
        r = A * np.conj(B)
        r /= np.abs(r) + 1e-6
        corr = np.fft.ifft2(r).real
        py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
        if py > sh // 2:
            py -= sh
        if px > sw // 2:
            px -= sw
        dx, dy = int(round(px / f)), int(round(py / f))  # how far to move the result so it lines up
        if abs(dx) > max_shift or abs(dy) > max_shift:
            dx, dy = 0, 0
        if dx or dy:
            arr = np.asarray(result.convert("RGB"))
            pad = ((max(dy, 0), max(-dy, 0)), (max(dx, 0), max(-dx, 0)), (0, 0))
            arr = np.pad(arr, pad, mode="edge")
            H, W = result.height, result.width
            # take the window that puts the shifted content back in place
            oy, ox = (0 if dy >= 0 else -dy), (0 if dx >= 0 else -dx)
            arr = arr[oy:oy + H, ox:ox + W]
            result = Image.fromarray(np.ascontiguousarray(arr))
        # how alike the two versions of your picture are, shapes not just brightness: 1 − correlation
        o = np.asarray(original.convert("L").resize((sw, sh), Image.BILINEAR), dtype=np.float32)
        n = np.asarray(result.crop(box).convert("L").resize((sw, sh), Image.BILINEAR), dtype=np.float32)
        o, n = o - o.mean(), n - n.mean()
        ncc = float((o * n).sum() / (np.sqrt((o * o).sum() * (n * n).sum()) + 1e-6))
        return result, (dx, dy), max(0.0, 1.0 - ncc)

    QWEN_OUTPAINT_PROMPT = ("Outpaint: the picture in the middle continues outwards into the blurred border all around it. "
                            "Replace the blur with sharp, natural detail that continues the scene: the same place, light, "
                            "colours, perspective, style and grain, with nothing cut off at the old edges. Keep the picture "
                            "in the middle exactly as it is.")

    def outpaint_klein(self, args):
        """↔ Expand with FLUX.2 Klein + the outpaint LoRA: works for any picture, whatever model made it."""
        import mlx_engine
        from PIL import Image, ImageDraw, ImageFilter
        fill = all_models().get(args.get("edit_model") or "")
        if fill and fill.get("flux_fill"):  # 🖌 ↔ Expand with FLUX.1 Fill: made for exactly this
            return self._flux_fill_edit(args, args["edit_model"], fill)
        spec = all_models().get(self.EDIT_MODEL)
        nine = args.get("edit_model") == "flux2_klein9b_mlx_q4" and all_models().get("flux2_klein9b_mlx_q4")
        if nine:  # ✨ FLUX.2 Klein 9B: fills the green border by itself (the outpaint LoRA is for 4B; 9B does it well without)
            spec = nine
        if spec is None:
            raise UserError("Expand with FLUX.2 needs the FLUX.2 Klein model, which isn't in this version.")
        o = args.get("outpaint") or {}
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        w, h = image.size
        pads = {k: max(0, int(o.get(k) or 0)) for k in ("left", "right", "top", "bottom")}
        if not any(pads.values()):
            raise UserError("Choose how far to expand on at least one side.")
        if max(pads["left"] + pads["right"], pads["top"] + pads["bottom"]) > 3 * max(w, h):
            raise UserError("That's a very big expansion: expand in smaller steps (up to about half the picture each time works best).")
        canvas, box = self.green_canvas(image, **pads)
        extra = (args.get("prompt") or "").strip()
        prompt = self.OUTPAINT_LORA["prompt"] + (f". {extra}" if extra else "")
        if nine:  # (like MiniMax-H3: Klein 9B kept a green border as a green bar, so it zooms out from the picture itself)
            prompt = self.zoom_out_prompt(pads, w, h).replace("<Picture 1>", "Picture 1") + (f" {extra}" if extra else "")
        ram = total_ram_gb()
        side = 768 if 0 < ram < 12 else 1024
        scale = min(1.0, side / max(1.0, (canvas.width * canvas.height) ** 0.5))
        width = max(256, int(canvas.width * scale) // 16 * 16)
        height = max(256, int(canvas.height * scale) // 16 * 16)
        steps = max(1, min(150, int(args.get("steps") or spec["defaults"]["steps"])))
        seed = int(args.get("seed") if args.get("seed") not in (None, "", -1) else random.randint(0, 2**32 - 1)) % 2**32
        started = time.time()
        if self.cancel_event.is_set():
            raise Cancelled()
        L = self.OUTPAINT_LORA  # (named in the saved settings)
        h3x = args.get("edit_model") == "h3_image"
        fast = all_models().get(args.get("edit_model") or "")
        qedit = fast if fast and o.get("edit") and fast.get("family") == "qwen21" and fast.get("mlx_edit_class") else None
        if qedit:  # ✏️ Qwen-Image 2.1 Edit continues the picture into a soft border (like the Qwen outpainting workflows)
            fast = None
        if nine:  # (9B is the Klein edit below, not a ⚡ redraw around the picture)
            fast = None
        if qedit:
            import detailer
            fill, _m = detailer.outpaint_canvas(image, **pads)
            k = side / max(1.0, (fill.width * fill.height) ** 0.5)
            width, height = max(256, int(fill.width * k) // 16 * 16), max(256, int(fill.height * k) // 16 * 16)
            steps = int(qedit["defaults"]["steps"])
            prompt = self.QWEN_OUTPAINT_PROMPT + (f" Around it: {extra}" if extra else "")
            tmp = paths.HOME / "tmp"
            tmp.mkdir(parents=True, exist_ok=True)
            first, out = tmp / f"qexpand_src_{os.getpid()}.png", tmp / f"qexpand_out_{os.getpid()}.png"
            fill.resize((width, height), Image.LANCZOS).save(first)
            try:
                self._mlx_load(qedit, [], variant="edit")
                self.loaded_key = None
                self.family = qedit["family"]
                self.emit({"type": "status", "msg": "Expanding with Qwen-Image 2.1 Edit (fast engine)…"})
                self.mlx.request({"cmd": "generate", "prompt": prompt, "negative_prompt": None, "width": width,
                                  "height": height, "steps": steps, "cfg": 1.0, "seed": seed, "out": str(out),
                                  "preview": self.previews, "image_paths": [str(first)]},
                                 on_event=lambda ev: (ev.get("type") == "progress" and self.emit(
                                     {"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"]}))
                                 or (ev.get("type") in ("preview", "status") and self.emit(ev)))
                result = Image.open(out).convert("RGB")
            except mlx_engine.CancelledError:
                raise Cancelled()
            except mlx_engine.EngineError as e:
                raise UserError(str(e))
            finally:
                for f in (out, first):
                    try:
                        Path(f).unlink()
                    except OSError:
                        pass
        elif fast and fast.get("engine") == "mlx" and fast.get("family") in FAST_I2I_FAMILIES:
            # ⚡ Z-Image Turbo (and the other fast models that start from a picture): the new area pre-filled with
            # smudged edge colours, the whole canvas redrawn from the prompt, then your picture put back below
            import detailer
            fill, _m = detailer.outpaint_canvas(image, **pads)
            k = side / max(1.0, (fill.width * fill.height) ** 0.5)
            width, height = max(256, int(fill.width * k) // 16 * 16), max(256, int(fill.height * k) // 16 * 16)
            steps = int(fast["defaults"]["steps"])
            prompt = extra or "the same scene continues naturally all around, with the same light, colours and style"
            tmp = paths.HOME / "tmp"
            tmp.mkdir(parents=True, exist_ok=True)
            first, out = tmp / f"fexpand_src_{os.getpid()}.png", tmp / f"fexpand_out_{os.getpid()}.png"
            fill.resize((width, height), Image.LANCZOS).save(first)
            try:
                self._mlx_load(fast, [])
                self.loaded_key = None
                self.family = fast["family"]
                self.emit({"type": "status", "msg": f"Expanding with {fast['label']} (fast engine)…"})
                self.mlx.request({"cmd": "generate", "prompt": prompt, "negative_prompt": None, "width": width,
                                  "height": height, "steps": steps, "cfg": float(fast["defaults"].get("cfg") or 1.0),
                                  "seed": seed, "out": str(out), "preview": self.previews, "init_image": str(first),
                                  "image_strength": 0.3},  # keep 30%: the layout of the smudge, new detail everywhere
                                 on_event=lambda ev: ev.get("type") == "progress" and self.emit(
                                     {"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"]}))
                result = Image.open(out).convert("RGB")
            except mlx_engine.CancelledError:
                raise Cancelled()
            except mlx_engine.EngineError as e:
                raise UserError(str(e))
            finally:
                for f in (out, first):
                    try:
                        Path(f).unlink()
                    except OSError:
                        pass
        elif args.get("edit_model") == "h3_image":  # 🧠 MiniMax-H3-Image zooms out from your picture
            import h3_engine
            h3spec = all_models().get("h3_image")
            if not h3spec or not h3_engine.licence_accepted():
                raise UserError("MiniMax-H3-Image: accept its licence first (the card under the model in Create).")
            self.unload()
            self.enhancer = None
            self.drop_helpers()
            self._h3_prepare(h3spec)
            sizes = {"768": 768, "896": 896, "1024": 1024, "1280": 1280, "1536": 1536, "2048": 2048}
            side = sizes.get(str(args.get("h3_side") or ""), side)
            # The canvas is drawn and your picture read as Picture 1: on 8-12 GB Macs 1280 (1024 x 1568) froze the
            # computer. Keep it to ~1 MP there, Picture 1 read at 768.
            small = 0 < ram < 12
            if small and side > 1024:
                side = 1024
                self.emit({"type": "status", "msg": "MiniMax-H3-Image: expanding at 1024 (larger sizes need more memory "
                                                    "than this Mac has); the picture is enlarged afterwards."})
            k = side / max(1.0, (canvas.width * canvas.height) ** 0.5)
            width, height = max(256, int(canvas.width * k) // 32 * 32), max(256, int(canvas.height * k) // 32 * 32)
            steps = 6
            # H3 keeps whatever it is shown (a green border stayed a green bar, a smudged border stayed blurry), so it
            # isn't shown a border at all: it gets your picture as it is and is asked to zoom out to the new frame.
            # Your picture is then found in its result and the result lined up and scaled so it sits exactly where
            # it should (locate_in), and your original pasted back as usual.
            prompt = self.zoom_out_prompt(pads, w, h) + (f" {extra}" if extra else "")
            tmp = paths.HOME / "tmp"
            tmp.mkdir(parents=True, exist_ok=True)
            first, out = tmp / f"h3expand_src_{os.getpid()}.png", tmp / f"h3expand_out_{os.getpid()}.png"
            image.convert("RGB").save(first)
            try:
                self._h3_picture(prompt, out, width, height, seed, [first],
                                 ref_sides=[min(w, h, 768 if small else 1024)])
                drawn = Image.open(out).convert("RGB").resize(canvas.size, Image.LANCZOS)
                placed = self.locate_in(drawn, image, box)
                print(f"[expand] H3 zoom-out: picture found {placed[1]}", flush=True)
                result = placed[0] if placed[0] is not None else drawn
            finally:
                for f in (out, first):
                    try:
                        Path(f).unlink()
                    except OSError:
                        pass
        else:
            lora = None if nine else self._outpaint_lora_file()
            L = self.OUTPAINT_LORA
            try:
                self._mlx_load(spec, [], variant="edit", extra_loras=None if nine else [(lora, L["scale"])])
                self.loaded_key = None
                self.family = spec["family"]
                tmp = paths.HOME / "tmp"
                tmp.mkdir(parents=True, exist_ok=True)
                first = tmp / f"expand_src_{os.getpid()}.png"
                if nine:  # 🔭 Klein 9B: your picture as it is (no border to keep), the bigger frame drawn around it
                    kk = min(1.0, side / max(1.0, (w * h) ** 0.5))
                    image.resize((max(16, int(w * kk) // 16 * 16), max(16, int(h * kk) // 16 * 16)), Image.LANCZOS).save(first)
                else:
                    # the reference at exactly the output size (multiples of 16, under 1 MP): the model's copy of your
                    # picture then lands on the same pixels (mflux would otherwise centre-crop it on its own)
                    canvas.resize((width, height), Image.LANCZOS).save(first)
                out = tmp / f"expand_out_{os.getpid()}.png"
                self.emit({"type": "status", "msg": "Expanding with FLUX.2 Klein 9B (fast engine)…" if nine
                           else "Expanding with FLUX.2 Klein + outpaint LoRA (fast engine)…"})

                def on_event(ev):
                    if ev.get("type") == "progress":
                        self.emit({"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"]})
                    elif ev.get("type") == "preview":
                        self.emit({"type": "preview", "image": 1, "src": ev["src"]})
                    elif ev.get("type") == "status":
                        self.emit(ev)

                try:
                    self.mlx.request({"cmd": "generate", "prompt": prompt, "negative_prompt": None, "width": width,
                                      "height": height, "steps": steps, "cfg": 1.0, "seed": seed, "out": str(out),
                                      "preview": self.previews, "image_paths": [str(first)]}, on_event=on_event)
                    result = Image.open(out).convert("RGB")
                    if nine:  # your picture found in the zoomed-out drawing and lined up where it belongs
                        placed = self.locate_in(result.resize(canvas.size, Image.LANCZOS), image, box)
                        print(f"[expand] Klein 9B zoom-out: picture found {placed[1]}", flush=True)
                        if placed[0] is not None:
                            result = placed[0]
                finally:
                    for f in (out, first):
                        try:
                            Path(f).unlink()
                        except OSError:
                            pass
            except mlx_engine.CancelledError:
                raise Cancelled()
            except mlx_engine.EngineError as e:
                raise UserError(str(e))
        result = result.resize(canvas.size, Image.LANCZOS)
        result, shift, diff = self.align_to_original(result, image, box)
        print(f"[expand] lined up by {shift}, picture area differs {diff:.3f}", flush=True)
        if diff > 0.35:
            # FLUX.2 redrew your picture rather than keeping it: pasting the original back would leave seams and
            # doubled objects, so its whole picture is kept as it is
            secs = time.time() - started
            settings = {"model": args.get("edit_model") if args.get("edit_model") in all_models() else self.EDIT_MODEL, "prompt": prompt, "negative_prompt": "", "width": result.width,
                        "height": result.height, "steps": steps, "cfg": 1.0, "sampler": "flow_euler", "seed": seed,
                        "engine": "mlx", "loras": [] if h3x or qedit or nine or (fast and fast.get("engine") == "mlx") else [{"name": "flux-2-klein-4B-outpaint-lora", "weight": L["scale"]}],
                        "seconds": round(secs, 1), "inpaint": {"outpaint": pads, "engine": "h3" if h3x else "qwen21_edit" if qedit else "flux2_klein9b" if nine else fast["family"] if fast and fast.get("engine") == "mlx" else "flux2_outpaint_lora",
                                                               "kept_original": False}}
            path = self._save(result, settings, suffix="expanded")
            record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="outpaint")
            record["thumb"] = str(thumbs.make(record["id"], path, result) or "") or None
            record = self._content_check(record, result)
            self.emit({"type": "status", "msg": ("MiniMax-H3-Image" if h3x else "Qwen-Image 2.1" if qedit else "FLUX.2") + " redrew the picture a little, so its whole version was kept "
                                                "(pasting your original back would leave seams). Try another seed, or "
                                                "expand less at a time, to keep the original exactly."})
            self.emit({"type": "image", "record": record})
            return record
        # your picture stays exactly as it was: only the new area comes from the model, blended over a band wide
        # enough to hide the join
        feather = max(6, min(40, min(w, h) // 24))
        keep = Image.new("L", canvas.size, 0)
        x0, y0, x1, y1 = box
        ImageDraw.Draw(keep).rectangle([x0 + (feather if pads["left"] else 0), y0 + (feather if pads["top"] else 0),
                                        x1 - 1 - (feather if pads["right"] else 0), y1 - 1 - (feather if pads["bottom"] else 0)],
                                       fill=255)
        keep = keep.filter(ImageFilter.GaussianBlur(feather / 2))
        orig = canvas.copy()
        result = Image.composite(orig, result, keep)
        secs = time.time() - started
        print(f"[timing] expand ({'Qwen-Image 2.1 Edit' if qedit else 'FLUX.2 outpaint LoRA'}): {secs:.1f}s for {steps} steps at {width}x{height}", flush=True)
        settings = {"model": args.get("edit_model") if args.get("edit_model") in all_models() else self.EDIT_MODEL, "prompt": prompt, "negative_prompt": "", "width": result.width,
                    "height": result.height, "steps": steps, "cfg": 1.0, "sampler": "flow_euler", "seed": seed,
                    "engine": "mlx", "loras": [] if h3x or qedit or nine or (fast and fast.get("engine") == "mlx") else [{"name": "flux-2-klein-4B-outpaint-lora", "weight": L["scale"]}],
                    "seconds": round(secs, 1), "inpaint": {"outpaint": pads, "engine": "h3" if h3x else "qwen21_edit" if qedit else "flux2_klein9b" if nine else fast["family"] if fast and fast.get("engine") == "mlx" else "flux2_outpaint_lora",
                                                           "kept_original": True, "aligned": list(shift)}}
        path = self._save(result, settings, suffix="expanded")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind="outpaint")
        record["thumb"] = str(thumbs.make(record["id"], path, result) or "") or None
        record = self._content_check(record, result)
        self.emit({"type": "image", "record": record})
        return record

    def _klein_edit(self, image, prompt, seed, steps=None):
        """FLUX.2 Klein edits one picture as described (fast engine) -> PIL image the same size. Used by regions."""
        import mlx_engine
        from PIL import Image
        spec = all_models().get(self.EDIT_MODEL)
        if spec is None:
            raise UserError("This needs the FLUX.2 Klein model, which isn't in this version.")
        steps = max(1, min(150, int(steps or spec["defaults"]["steps"])))
        width, height = max(256, image.width // 16 * 16), max(256, image.height // 16 * 16)
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        src = tmp / f"kedit_src_{os.getpid()}.png"
        out = tmp / f"kedit_out_{os.getpid()}.png"
        image.convert("RGB").save(src)
        try:
            self._mlx_load(spec, [], variant="edit")
            self.loaded_key = None
            self.family = spec["family"]

            def on_event(ev):
                if ev.get("type") == "progress":
                    self.emit({"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"]})

            self.mlx.request({"cmd": "generate", "prompt": prompt, "negative_prompt": None, "width": width, "height": height,
                              "steps": steps, "cfg": 1.0, "seed": int(seed) % 2**32, "out": str(out), "preview": False,
                              "image_paths": [str(src)]}, on_event=on_event)
            return Image.open(out).convert("RGB").resize(image.size, Image.LANCZOS)
        except mlx_engine.CancelledError:
            raise Cancelled()
        except mlx_engine.EngineError as e:
            raise UserError(str(e))
        finally:
            for f in (src, out):
                try:
                    f.unlink()
                except OSError:
                    pass

    def _flux_fill_edit(self, args, model_id, spec):
        """🖌 FLUX.1 Fill: the painted area (✨ Edit with words / Inpaint) or the new edges (↔ Expand) filled in so they
        match the rest. A small painted area is worked on cropped with some picture around it (✂ crop and stitch) at
        full size; everything outside the mask is the original's own pixels, exactly."""
        import detailer
        from PIL import Image, ImageFilter
        self.emit({"type": "job_model", "model": model_id})
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        o = args.get("outpaint") if isinstance(args.get("outpaint"), dict) else None
        prompt = (args.get("prompt") or "").strip()
        stitch = None
        asked = ""
        if o:
            pads = {k: max(0, int(o.get(k) or 0)) for k in ("left", "right", "top", "bottom")}
            if not any(pads.values()):
                raise UserError("Choose how far to expand on at least one side.")
            w, h = image.size
            if max(pads["left"] + pads["right"], pads["top"] + pads["bottom"]) > 3 * max(w, h):
                raise UserError("That's a very big expansion: expand in smaller steps (up to about half the picture "
                                "each time works best).")
            work, mask = detailer.outpaint_canvas(image, **pads)
            keep = Image.new("RGB", work.size)
            keep.paste(image, (pads["left"], pads["top"]))  # the original, where it was
            base = work
            prompt = prompt or "the same scene continues naturally all around, with the same light, colours and style"
        else:
            try:
                mask = detailer.decode_mask(args.get("mask"), image.size) if args.get("mask") else None
            except Exception:
                raise UserError("Couldn't read the painted area.")
            if mask is None or not mask.getbbox():
                raise UserError("FLUX.1 Fill fills a painted area: paint over the part to change first (or use ↔ Expand).")
            if not prompt:
                raise UserError("Say what goes in the painted area, e.g. “a red scarf” or “empty sky”.")
            import fill_fix
            said = fill_fix.describe(prompt)  # Fill draws what words describe: "change X to 34" -> "the X 34"
            if said and args.get("fill_rewrite", True):
                asked, prompt = prompt, said
                self.emit({"type": "status", "msg": f"🖌 FLUX.1 Fill draws a description, not an instruction: reading it as “{said}”"})
            mask = fill_fix.grow(mask, max(0, min(96, int(args.get("fill_grow") or 0))))  # 🖌 Grow the painted area
            box = crop_around(mask.getbbox(), image.size) if args.get("crop_stitch", True) else None
            if box:
                stitch = (image, box)
                work, mask = image.crop(box), mask.crop(box)
            else:
                work = image
            keep = base = work
        ram = total_ram_gb()
        side = 768 if 0 < ram < 12 else 1024
        scale = min(1.0 if o else 2.0, side / max(1.0, (work.width * work.height) ** 0.5))
        width = max(256, int(work.width * scale) // 16 * 16)
        height = max(256, int(work.height * scale) // 16 * 16)
        d = spec["defaults"]
        steps = max(4, min(50, int(args.get("fill_steps") or d["steps"])))
        guidance = float(args.get("fill_guidance") or d["cfg"])
        seed = int(args.get("seed") if args.get("seed") not in (None, "", -1) else random.randint(0, 2**32 - 1)) % 2**32
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time() * 1000)
        fin, fmask, out = tmp / f"fill_src_{stamp}.png", tmp / f"fill_mask_{stamp}.png", tmp / f"fill_out_{stamp}.png"
        base.resize((width, height), Image.LANCZOS).save(fin)
        # the model sees a hard-edged mask a little bigger than the painted area (so the seam is inside what it draws)
        hard = mask.point(lambda v: 255 if v > 24 else 0).filter(ImageFilter.MaxFilter(9))
        hard.resize((width, height), Image.NEAREST).save(fmask)
        started = time.time()
        self._mlx_load(spec, args.get("loras") or [], variant="fill")
        self.loaded_key = None
        self.family = "flux"

        def on_event(ev):
            if ev.get("type") == "progress":
                self.emit({"type": "progress", "image": 1, "images": 1, "step": ev["step"], "steps": ev["steps"]})
            elif ev.get("type") == "preview":
                self.emit({"type": "preview", "image": 1, "src": ev["src"]})
            elif ev.get("type") == "status":
                self.emit(ev)

        self.emit({"type": "status", "msg": f"🖌 FLUX.1 Fill: {steps} steps at {width}×{height}…"})
        try:
            self.mlx.request({"cmd": "generate", "prompt": prompt, "negative_prompt": None, "width": width,
                              "height": height, "steps": steps, "cfg": guidance, "seed": seed, "out": str(out),
                              "preview": self.previews, "fill_image": str(fin), "fill_mask": str(fmask)},
                             on_event=on_event)
            drawn = Image.open(out).convert("RGB").resize(work.size, Image.LANCZOS)
        finally:
            for f in (fin, fmask, out):
                try:
                    os.remove(f)
                except OSError:
                    pass
        if o:
            soft = mask.convert("L")
        else:  # the painted area and what the model drew joined to it (a new "3" spilling past the paint is kept whole)
            import fill_fix
            soft = fill_fix.paste_area(keep, drawn, mask.convert("L"))
        result = Image.composite(drawn, keep, soft)
        if stitch is not None:
            whole = stitch[0].copy()
            whole.paste(result, stitch[1][:2])
            result = whole
        secs = time.time() - started
        print(f"[timing] 🖌 FLUX.1 Fill: {secs:.1f}s for {steps} steps at {width}x{height}", flush=True)
        settings = {"model": model_id, "prompt": prompt, "negative_prompt": "", "width": result.width,
                    "height": result.height, "steps": steps, "cfg": guidance, "sampler": "flow_euler", "seed": seed,
                    "engine": "mlx", "loras": [], "seconds": round(secs, 1),
                    "inpaint": {"outpaint": {k: int((o or {}).get(k) or 0) for k in ("left", "right", "top", "bottom")}}
                    if o else {"painted": True, "cropped": stitch is not None, "engine": "flux_fill",
                               **({"grow": int(args.get("fill_grow"))} if args.get("fill_grow") else {})}}
        if asked:
            settings["prompt_asked"] = asked
        if args.get("loras"):
            settings["loras"] = [{"name": l["name"], "weight": float(l.get("weight", 1.0))} for l in args["loras"]
                                 if isinstance(l, dict) and l.get("name")]
        if src.get("path"):
            settings["init_image"] = str(src["path"])
        if args.get("_return_image"):
            return {"image": result, "settings": settings}
        kind = "outpaint" if o else "inpaint"
        path = self._save(result, settings, suffix="expanded" if o else "filled")
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind=kind)
        record["thumb"] = str(thumbs.make(record["id"], path, result) or "") or None
        record = self._content_check(record, result)
        self.emit({"type": "image", "record": record})
        return record

    @staticmethod
    def _edit_fit(im, area):
        """A picture no bigger than `area` pixels (the same shape, sides multiples of 16), for the edit models."""
        from PIL import Image
        k = (area / max(1, im.width * im.height)) ** 0.5
        if k >= 1:
            return im
        return im.resize((max(64, int(im.width * k) // 16 * 16), max(64, int(im.height * k) // 16 * 16)), Image.LANCZOS)

    def _krea2_edit_lora(self, fname):
        """✏️ Krea 2's edit LoRA (conradlocke/krea2-identity-edit, V2: personal / non-commercial use, and the Krea 2
        Community License): the file in your LoRA folders, downloaded by its button in Image to image / Chain."""
        import krea2_edit
        stem = os.path.splitext(fname)[0].lower()
        for l in lora_scan.all_loras(paths.LORAS_DIR):
            if os.path.splitext(os.path.basename(str(l.get("file") or "")))[0].lower() == stem:
                return l["file"]
        raise UserError(f"Krea 2 editing needs its edit LoRA ({fname}, about 460 MB, from {krea2_edit.LORA_REPO}; "
                        "personal / non-commercial use): press “⬇ Get its edit LoRA” under ✏️ Krea 2 edit, then try again.")

    def _krea2_reader_dir(self, spec):
        """Krea's own text reader (it reads pictures too): text_encoder in Krea's download, if it's on this Mac."""
        try:
            base = self.krea2_mixed_dirs()[0] / "Krea-2-Turbo (original files)" / "text_encoder"
            return str(base) if base.is_dir() else None
        except Exception:  # noqa: BLE001
            return None

    def edit_words(self, args):
        """✨ Edit with words (Image to image): FLUX.2 [klein] changes the picture as described. Optional: a painted
        area (only that part changes; the rest stays exactly as it was) and more pictures to take a style, an object
        or an outfit from."""
        if isinstance(args.get("outpaint"), dict):  # ↔ Expand with FLUX.2 (same queue entry as Edit with words)
            return self.outpaint_klein(args)
        import detailer
        import mlx_engine
        from PIL import Image, ImageFilter
        edit_id = args.get("edit_model") or self.EDIT_MODEL
        spec = all_models().get(edit_id)
        h3 = bool(spec and spec.get("h3"))  # MiniMax-H3-Image edits too (the picture and the extras as its references)
        if spec and spec.get("moss"):  # ✏️ MOSS-Image with its edit LoRA (moss_edit.py)
            return self._moss_edit(args, edit_id, spec)
        if spec and spec.get("flux_fill"):  # 🖌 FLUX.1 Fill: only the painted area
            return self._flux_fill_edit(args, edit_id, spec)
        if not h3 and (spec is None or spec.get("engine") != "mlx" or not (spec.get("family") in ("flux2", "flux3", "krea2")
                                                                         or spec.get("mlx_edit_class"))):
            edit_id, spec = self.EDIT_MODEL, all_models().get(self.EDIT_MODEL)  # Klein (FLUX.2, FLUX 3) and FIBO 2.0 edit
        if spec is None:
            raise UserError("Edit with words needs the FLUX.2 Klein model, which isn't in this version.")
        self.emit({"type": "job_model", "model": edit_id})  # ⏱ / 📐 measured per model
        prompt = (args.get("prompt") or "").strip()
        moves = args.get("move_boxes") if isinstance(args.get("move_boxes"), list) and spec.get("family") == "flux3" and not h3 else None
        if moves:  # 📦 FLUX 3: move / remove / add things with boxes (its edit layout, written into the prompt)
            import regions
            prompt = regions.flux3_edit_boxes(prompt, moves)
        if not prompt and not isinstance(args.get("combine"), dict):
            raise UserError("Describe the change in the prompt, e.g. “make the jacket red” or “turn it into a watercolour”.")
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        stencilled = False
        if args.get("recipe") == "tf_illusion" and args.get("illusion_bw", True) is not False and not is_black_and_white(image):
            stencilled = True
            # 🌀 Hidden picture works from a black-and-white shape (the Optical Illusion LoRA was trained on those): a
            # photo or a painting given as it is just came back redrawn. It's turned into a bold black-and-white
            # stencil first (its composition kept), unless “◐ Make it black and white first” is off
            image = illusion_stencil(image, float(args.get("illusion_detail") or 0.5))
            self.emit({"type": "status", "msg": "🌀 Your picture was turned into a black-and-white stencil first (that's what gets hidden)."})
        if args.get("recipe") == "depth_ref" and not _looks_grey(image):  # 🌊 a photo, not a depth map yet: its depth first
            import numpy as np
            d = (self._depth_of(image, args.get("depth_model")) * 255).round().astype(np.uint8)
            image = Image.fromarray(d).convert("RGB")
        mask = None
        if args.get("mask"):
            try:
                mask = detailer.decode_mask(args.get("mask"), image.size)
            except Exception:
                raise UserError("Couldn't read the painted area.")
            if not mask.getbbox():
                mask = None
        ps_orig = None  # 🧍 Person swap: the original (the edit sees the person blacked out, with their skeleton)
        if args.get("recipe") == "person_swap" and not isinstance(args.get("combine"), dict):
            if not [r for r in (args.get("refs") or []) if isinstance(r, str) and r]:
                raise UserError("🧍 Person swap: add the new person as Picture 2 (a photo of them, full body works best).")
            ps_orig = image
            image, mask, prompt = self._person_swap_prepare(image, mask, prompt, args)
        krea = spec.get("family") == "krea2" and not h3  # ✏️ Krea 2 with its edit LoRAs (krea2_edit.py)
        # H3: 16 pictures in all; FLUX 3: 9 more (as its list says); Qwen-Image 2.1: 5 more (3 under 16 GB: each adds to every step); Krea 2: 1 more (each as big as the drawing)
        most = 15 if h3 else 9 if spec.get("family") == "flux3" else (5 if not 0 < total_ram_gb() < 16 else 3) if spec.get("family") == "qwen21" else 1 if krea else 3
        refs = [r for r in (args.get("refs") or []) if isinstance(r, str) and r][:most]
        combine = args.get("combine") if isinstance(args.get("combine"), dict) else None
        ref_imgs = []
        import pictures
        for r in refs:
            try:
                from PIL import ImageOps
                ref_imgs.append(ImageOps.exif_transpose(Image.open(pictures.prepare(r))))
            except Exception:
                raise UserError(f"Couldn't read the extra picture: {os.path.basename(r)}")
        if args.get("recipe") == "tf_style_transfer" and args.get("style_swatch") and ref_imgs:
            import style_swatch  # 🎨 the style picture as cut-up swatches: its look, none of its subject (hair, face…)
            ref_imgs[0] = style_swatch.swatch(ref_imgs[0], seed=args.get("seed") or 0)
        if args.get("recipe") == "tf_copy_expression" and ref_imgs and mask is None and combine is None:
            image_mask, ref0, prompt = self._expression_prepare(image, ref_imgs[0], prompt)
            if image_mask is not None:
                mask = image_mask  # 😀 only the face may change: it's edited close up and stitched back
            ref_imgs[0] = ref0
        if (args.get("recipe") in PERSON_RECIPES + ("into_pose",) and ref_imgs and combine is None
                and "birthmark" not in prompt.lower() and args.get("swap_face_items", False)):
            # 🕶 swaps used to keep the old person's glasses (or drop the new one's), invent glasses, or lose vitiligo
            # and freckles: the picture reader says what the new person really has, and only that is named
            marks = self._read_marks(refs[0]) if args.get("read_marks", False) else None
            if marks:
                import person_swap
                prompt = f"{prompt.rstrip(' .')}. {person_swap.marks_words(marks).strip()}"
            else:
                prompt = f"{prompt.rstrip(' .')}. {SWAP_FACE_ITEMS}"
        roles = [str(r or "free") for r in (args.get("ref_roles") or [])][:len(ref_imgs)]
        roles += ["free"] * (len(ref_imgs) - len(roles))
        if combine is None and "face" in roles:  # 🙂 "Face only": that picture goes in as a close crop of its face
            ref_imgs = self._face_only_refs(ref_imgs, roles)
        import refweights
        likeness = refweights.clean_weights(args.get("ref_weights") or [], len(ref_imgs)) if combine is None else []
        for i, im in enumerate(ref_imgs):
            im.info["protoart_src"] = i
        if args.get("face_refs") and combine is None and ref_imgs and not krea:  # 🔍 a big close-up of each extra picture's face
            prompt = self._add_face_closeups(ref_imgs, prompt, most, roles)
        # 💪 Likeness per picture for the worker: your picture (Picture 1) at 1, each extra picture at its weight, a face
        # close-up at the weight of the picture it came from
        ref_weights = None
        # 💪 your picture's own Likeness (Picture 1): higher holds on to its face and look through every step
        pic_like = refweights.clean_weights([args.get("picture_likeness", 1.0)], 1)[0] if combine is None and not krea else 1.0
        if (likeness and refweights.needed(likeness)) or abs(pic_like - 1.0) > 1e-3:
            ref_weights = [pic_like] + [likeness[min(int(im.info.get("protoart_src", i)), len(likeness) - 1)]
                                        for i, im in enumerate(ref_imgs)]
        # 📍 where each extra picture acts in your picture ("any" = everywhere); the boxes are found on the picture as
        # it goes to the model, just before it does
        areas = [str(a or "any") for a in (args.get("ref_areas") or [])] if combine is None else []
        ref_area_of = ([areas[int(im.info.get("protoart_src", i))] if int(im.info.get("protoart_src", i)) < len(areas) else "any"
                        for i, im in enumerate(ref_imgs)] if any(a != "any" for a in areas) else [])
        ref_area_of = list(ref_area_of)
        if combine is not None:  # 🧩 Combine: the scene is picture 1, the characters / things to add are the others
            image, ref_imgs, mask, prompt = self._combine_prepare(image, refs, ref_imgs, combine, prompt)
        stitch = None
        if mask is not None and combine is None and not h3 and args.get("crop_stitch", True):
            # ✂ Crop and stitch (like ComfyUI's Inpaint Crop & Stitch): a small painted area is edited on its own,
            # cut out with some picture around it, so it's worked on at full size (sharper hands, eyes, lettering),
            # then put back in its place. The rest of the picture is never touched.
            person = args.get("recipe") in PERSON_RECIPES or ps_orig is not None
            if person:
                # 🧑 one person picked by a ▭ box or painting in a group photo: the crop is that person with a little room
                # (even a big box), so the model sees only them and doesn't change someone else's head
                box = crop_around(mask.getbbox(), image.size, context=0.12, min_side=256, most=0.92)
            else:
                box = crop_around(mask.getbbox(), image.size)
            if box:
                stitch = (image, mask, box)
                image, mask = image.crop(box), mask.crop(box)
                if ps_orig is not None:
                    ps_orig = (ps_orig, ps_orig.crop(box))
            if person:  # 👉 someone else still in view (they stood close): say which one changes
                where = painted_side(mask)
                if where:
                    prompt = f"{prompt.rstrip(' .')}. Only the person {where} of Picture 1 changes; anyone else stays exactly as they are."
        ram = total_ram_gb()
        detail = "standard" if krea else args.get("edit_detail")
        nine_small = 0 < ram < 12 and (spec.get("klein_size") == "9b" or "9b" in str(spec.get("mlx_base") or "")) \
            and str(detail or "sharp") == "sharp"
        if nine_small:  # 🔍 a 9B Klein on an 8 GB Mac: ★ Sharp at the picture's own size swapped 85 GB and took 30 minutes
            # (190 s a step, own 9B file + 3 LoRAs, 816 × 1376); it edits at Standard's size (Full size still asks for more)
            detail = "standard"
            self.emit({"type": "status", "msg": "🔍 Klein 9B on this Mac edits at the quicker size (★ Sharp at full size took "
                                                "about 30 minutes here); pick 🔍 Detail → Full size to force it, or use Klein 4B for ★ Sharp"})
        side = edit_work_side(image.width, image.height, ram, detail)  # (✏️ Krea 2: its LoRA makers' sizes)
        k2fast = krea and args.get("krea2_speed") == "fast"
        if k2fast:  # ⚡ Krea 2 Faster: about 30 % fewer pixels (and 6 steps, below): about half the time
            side = 640 if 0 < ram < 12 else 864
        # small pictures are worked on bigger (up to 2×): faces and small details come out much closer to the original
        scale = min(2.0, side / max(1.0, (image.width * image.height) ** 0.5))
        width = max(256, int(image.width * scale) // 16 * 16)
        height = max(256, int(image.height * scale) // 16 * 16)
        steps = max(1, min(150, int(args.get("steps") or spec["defaults"]["steps"])))
        k2 = None
        if krea:  # its LoRA authors' settings (Turbo, 8 steps, guidance 1): identity (a person) or general (instructions)
            import krea2_edit
            kind = "identity" if args.get("krea2_kind") == "identity" else "general"
            k2 = dict(krea2_edit.settings(kind, two=bool(ref_imgs)), kind=kind)
            if k2fast:
                k2["steps"] = 6
            steps = int(k2["steps"])
        keep_faces = bool(args.get("keep_faces")) and not krea
        faces_redone = 0
        panels_cropped = False
        grey_retried = still_grey = False
        seed = int(args.get("seed") if args.get("seed") not in (None, "", -1) else random.randint(0, 2**32 - 1)) % 2**32
        started = time.time()
        if self.cancel_event.is_set():
            raise Cancelled()
        if h3:  # MiniMax-H3-Image: one pass, "Edit <Picture 1>. …" with the extra pictures as <Picture 2>…
            import h3_engine
            if not h3_engine.licence_accepted():
                raise UserError("MiniMax-H3-Image: accept its licence first (the card under the model in Create).")
            self.unload()
            self.enhancer = None
            self.drop_helpers()
            self._h3_prepare(spec)
            # each picture it's given costs as much as the one it draws: on smaller Macs edits work at 768 (~5-6 min)
            # unless Full size is ticked (1024, ~12 min on an 8 GB M1)
            sizes = {"768": 768, "896": 896, "1024": 1024, "1280": 1280, "1536": 1536, "2048": 2048, "4096": 4096}
            side = sizes.get(str(args.get("h3_side") or ""), 1024 if args.get("h3_full") or not 0 < ram < 12 else 768)
            scale = side / max(1.0, (image.width * image.height) ** 0.5)  # (4096: 16 MP, e.g. 3552 × 4736 for 3:4)
            width = max(256, min(h3_engine.MAX_SIDE, int(image.width * scale) // 32 * 32))
            height = max(256, min(h3_engine.MAX_SIDE, int(image.height * scale) // 32 * 32))
            steps = self._h3_steps(args, width, height)  # 6, or ⚡ 2 / 4 with the few-step LoRA at 2048 px and up
            if steps == 6 and self._h3_steps(args) < 6:
                self.emit({"type": "status", "msg": "MiniMax-H3-Image: ⚡ Draft / Balanced need a work size of 2048 "
                           "(they speckle smaller): drawing with ★ Best's 6 steps"})
            tmp = paths.HOME / "tmp"
            tmp.mkdir(parents=True, exist_ok=True)
            ref_files = [tmp / f"h3edit_src_{os.getpid()}.png"]
            image.save(ref_files[0])
            for i, im in enumerate(ref_imgs):
                ref_files.append(tmp / f"h3edit_ref_{os.getpid()}_{i}.png")
                im.convert("RGB").save(ref_files[-1])
            out = tmp / f"h3edit_out_{os.getpid()}.png"
            prompt = h3_engine.edit_prompt(prompt, len(ref_files))
            # 🎚 MiniMax-H3 LoRAs for the edit (a recipe's, e.g. 🕺 Pose transfer; others of another type are left out)
            h3_loras = self._h3_edit_loras(args)
            pose_first = bool(args.get("pose_first")) and len(ref_files) >= 2
            if pose_first:  # 🕺 trained with the pose as <Picture 1> and the person (kept, with its background) as <Picture 2>
                ref_files[0], ref_files[1] = ref_files[1], ref_files[0]
            try:
                # picture 1 goes in at the size drawn; the extras at 512 (a quarter of the work each; enough for a face,
                # an outfit or a style) unless "Extra pictures in detail" is ticked (🕺 the two pictures alike, as its maker's)
                extra = side if pose_first else 768 if args.get("h3_ref_detail") else 512
                self._h3_picture(prompt, out, width, height, seed, ref_files,
                                 ref_sides=self._h3_ref_sides(ref_files, width, height, first=side, extra=extra), steps=steps,
                                 sampler=args.get("recipe_sampler") or args.get("h3_sampler") or "euler", loras=h3_loras)
                result = Image.open(out).convert("RGB")
            finally:
                for f in [out, *ref_files]:
                    try:
                        Path(f).unlink()
                    except OSError:
                        pass
        else:
            try:
                # LoRAs for FLUX.2 (e.g. a model chain step with its own LoRA); Edit with words itself sends none
                self._mlx_load(spec, [l for l in (args.get("loras") or []) if isinstance(l, dict) and l.get("name")], variant="edit",
                               extra_loras=[(self._krea2_edit_lora(k2["lora"]), 1.0)] if k2 else None)
                self.loaded_key = None
                self.family = spec["family"]
                tmp = paths.HOME / "tmp"
                tmp.mkdir(parents=True, exist_ok=True)
                first = tmp / f"edit_src_{os.getpid()}.png"
                # the pictures go in at about the size the edit works at: FLUX 3 reads them at the size they come in, and
                # a 1536 × 2048 picture plus a style picture asked an 8 GB Mac for one 8.4 GB block (more than any Mac
                # allows in one piece, 4 GB) (1.6.31)
                # 📐 bigger than this Mac edits without running out of memory: edit at half the size, then 🌾 Steppe
                ew, eh = width, height
                if mask is None and args.get("fit_memory", True) is not False:
                    import memory
                    hq = str(args.get("edit_detail") or "") in ("sharp", "full")  # 🔍 asked for detail: halved only once this Mac swapped
                    hq = hq and not nine_small
                    if width * height > memory.fits_px(edit_id, "edit_words", defaults="edit_words_hq" if hq else None) \
                            and self._steppe_available():
                        ew, eh = max(256, round(width / 32) * 16), max(256, round(height / 32) * 16)
                        self.emit({"type": "drawn_size", "width": ew, "height": eh})
                        self.emit({"type": "status", "msg": f"📐 Editing at {ew}×{eh} (what fits in this Mac's memory), "
                                                            f"then 🌾 Steppe makes it {width}×{height}"})
                if (ew, eh) == (width, height):  # ⏱ the size drawn, so the speed report learns what swaps on this Mac
                    self.emit({"type": "drawn_size", "width": ew, "height": eh})
                self._edit_fit(image, ew * eh).save(first)
                ref_files = [str(first)]
                ref_area = min(ew * eh, (640 * 640) if 0 < ram < 12 else (1024 * 1024))
                if edit_id == "flux2_klein9b_mlx_q4" and 0 < ram < 12:
                    # ⏱ Klein 9B on an 8 GB Mac does every step over all the pictures' pieces together (~70 s a step at
                    # 768 with your picture alone): each extra picture or face close-up at 640 added about a third.
                    # At 512 they add a fifth, and still show a face, an outfit or a style clearly
                    ref_area = min(ref_area, 512 * 512)
                for i, im in enumerate(ref_imgs):
                    p = tmp / f"edit_ref_{os.getpid()}_{i}.png"
                    self._edit_fit(im.convert("RGB"), ref_area).save(p)
                    ref_files.append(str(p))
                out = tmp / f"edit_out_{os.getpid()}.png"
                self.emit({"type": "status", "msg": f"Editing with {'FLUX 3 Klein' if spec.get('family') == 'flux3' else 'FIBO 2.0' if spec.get('family') == 'fibo2' else 'Krea 2' if krea else 'Qwen-Image 2.1' if spec.get('family') == 'qwen21' else 'FLUX.2 Klein'} (fast engine)…"})
                k2req = {}
                if k2:  # picture 1 (yours) on top of the drawing; a second picture (a person to add) beside it, pulled harder
                    n = len(ref_files)
                    k2req = {"krea2_edit": {"places": [k2["place_a"] if n > 1 and i == 0 else k2["place"] for i in range(n)],
                                            "boosts": [k2["ref_boost_a"] if n > 1 and i == 0 else k2["ref_boost"] for i in range(n)],
                                            "grounding_px": k2["grounding_px"]},
                             "krea2_te": self._krea2_reader_dir(spec)}
                face_files = []
                # one progress bar for the whole job: a retry or a 🙂 Keep faces pass adds its steps to the same bar
                # (each pass used to start the bar and the time left again, which looked like it was stuck)
                phase = {"done": 0, "total": steps}

                def on_event(ev):
                    if ev.get("type") == "_more":
                        phase["total"] += steps * int(ev.get("passes") or 1)
                        return
                    if ev.get("type") == "_next":
                        phase["done"] = min(phase["done"] + steps, phase["total"] - steps)
                        return
                    if ev.get("type") == "progress":
                        self.emit({"type": "progress", "image": 1, "images": 1, "step": min(phase["total"], phase["done"] + ev["step"]),
                                   "steps": phase["total"]})
                    elif ev.get("type") == "preview":
                        self.emit({"type": "preview", "image": 1, "src": ev["src"]})
                    elif ev.get("type") == "status":
                        self.emit(ev)

                # 🧱 a FLUX.2 Klein *Base* (the ready-made one, or your own file): it needs real guidance (ComfyUI's Klein
                # Base edit workflow: guidance 5); the 4-step Kleins (guidance 1 in their defaults) and the other edit
                # models keep 1
                edit_cfg = (float((spec.get("defaults") or {}).get("cfg") or 1.0)
                            if spec.get("family") == "flux2" and not h3 and not krea else 1.0)
                ref_regions = self._area_boxes(image, ref_area_of) if ref_area_of else None
                try:
                    self.mlx.request({"cmd": "generate", "prompt": prompt, "negative_prompt": None, "width": ew,
                                      "height": eh, "steps": steps, "cfg": edit_cfg, "seed": seed, "out": str(out),
                                      **({"ref_regions": ref_regions} if ref_regions else {}),
                                      "preview": self.previews, "image_paths": ref_files,
                                      **({"sampler": args["sampler"]} if args.get("sampler") in EDIT_FLOW_SAMPLERS else {}),
                                      **({"ref_weights": ref_weights} if ref_weights else {}),
                                      "step_reuse": step_reuse(args, steps), **k2req}, on_event=on_event)
                    result = Image.open(out).convert("RGB")
                    cam = args.get("camera") if isinstance(args.get("camera"), dict) else None
                    if cam and (cam.get("layout") or "single") == "single" and not self.cancel_event.is_set():
                        # 📷 Klein sometimes answers a camera move with a split / comic-panel picture: try again once with
                        # another seed and firmer words, and if it's still split, keep the biggest panel
                        import postprocess.compose as comp
                        if comp.panel_seams(result):
                            self.emit({"type": "status", "msg": "It came out split into panels: trying once more as one picture…"})
                            on_event({"type": "_more"}); on_event({"type": "_next"})
                            seed = (seed + 7919) % 2**32
                            self.mlx.request({"cmd": "generate", "prompt": prompt + " The whole frame is one single photograph "
                                              "of one moment: one person shown once, no grid, no split, no second view.",
                                              "negative_prompt": None, "width": ew, "height": eh, "steps": steps,
                                              "cfg": edit_cfg, "seed": seed, "out": str(out), "preview": self.previews,
                                              "image_paths": ref_files, **({"ref_weights": ref_weights} if ref_weights else {}),
                                              "step_reuse": step_reuse(args, steps)}, on_event=on_event)
                            result = Image.open(out).convert("RGB")
                            if comp.panel_seams(result):
                                result = result.crop(comp.largest_panel(result))
                                panels_cropped = True
                    if cam and not self.cancel_event.is_set() and not re.search(
                            r"black[- ]and[- ]white|monochrome|gr[ae]yscale|sepia|b&w", args.get("prompt") or "", re.I):
                        # 📷 Klein sometimes turns a colour picture black and white when it moves the camera: try once more
                        # asking for the colours, and say so if it still came out grey
                        import postprocess.compose as comp
                        if comp.turned_grey(image, result):
                            self.emit({"type": "status", "msg": "It came out black and white: trying once more in colour…"})
                            on_event({"type": "_more"}); on_event({"type": "_next"})
                            seed = (seed + 104729) % 2**32
                            self.mlx.request({"cmd": "generate", "prompt": prompt + " In full colour, with exactly the colours "
                                              "of the original picture; not black and white, not monochrome, not greyscale.",
                                              "negative_prompt": None, "width": ew, "height": eh, "steps": steps,
                                              "cfg": edit_cfg, "seed": seed, "out": str(out), "preview": self.previews,
                                              "image_paths": ref_files, **({"ref_weights": ref_weights} if ref_weights else {}),
                                              "step_reuse": step_reuse(args, steps)}, on_event=on_event)
                            again = Image.open(out).convert("RGB")
                            if comp.colourfulness(again) > comp.colourfulness(result):
                                result, panels_cropped = again, False
                                if (cam.get("layout") or "single") == "single" and comp.panel_seams(result):
                                    result, panels_cropped = result.crop(comp.largest_panel(result)), True
                            grey_retried = True
                            still_grey = comp.turned_grey(image, result)
                    if keep_faces and mask is None and combine is None and not self.cancel_event.is_set():
                        # 🙂 Keep faces: each face is edited again on its own, close up (it fills the picture, so Klein
                        # keeps its features), with the original face as a second picture, and blended into the result
                        result, faces_redone = self._klein_faces(image, result, prompt, seed, steps, tmp, on_event, face_files)
                    if (ew, eh) != (width, height) and not self.cancel_event.is_set():
                        try:  # 🌾 back to the size it works at
                            result = self.steppe_upscale({"scale": 2, "seed": seed, "_return_image": True}, image=result,
                                                         on_event=lambda ev: ev.get("type") == "status" and self.emit(ev))
                        except mlx_engine.CancelledError:
                            raise
                        except Exception as e:  # noqa: BLE001
                            print("[steppe] edit fit upscale failed:", e, flush=True)
                        result = result.resize((width, height), Image.LANCZOS) if not panels_cropped else result
                finally:
                    for f in [out, *map(Path, ref_files), *face_files]:
                        try:
                            Path(f).unlink()
                        except OSError:
                            pass
            except mlx_engine.CancelledError:
                raise Cancelled()
            except mlx_engine.EngineError as e:
                raise UserError(str(e))
        # a small picture worked on bigger keeps the bigger result (unless only a painted part changed)
        if panels_cropped:
            pass  # the kept panel has its own shape: not stretched back to the picture's
        elif mask is not None or width * height < image.width * image.height * 1.3:
            result = result.resize(image.size, Image.LANCZOS)
        if ps_orig is not None:  # 🧍 the new person goes onto the original (never onto the black shape)
            whole_orig, crop_orig = ps_orig if isinstance(ps_orig, tuple) else (ps_orig, ps_orig)
            image = crop_orig
            if stitch is not None:
                stitch = (whole_orig, stitch[1], stitch[2])
        if mask is not None:
            # only the painted area changes, with a soft edge; everything else is the untouched original
            m = mask.convert("L").point(lambda v: 255 if v > 127 else 0).filter(ImageFilter.MaxFilter(5))
            if args.get("recipe") == "tf_remove_painted":
                # 🖌 Remove what you paint: a little wider than the paint, so no edge of a fence wire or a sign is left
                grow = max(3, min(image.size) // 120) | 1
                m = mask.convert("L").point(lambda v: 255 if v > 127 else 0).filter(ImageFilter.MaxFilter(grow))
            m = m.filter(ImageFilter.GaussianBlur(max(2, min(image.size) // 200)))
            if args.get("recipe") in PERSON_RECIPES and _is_box(mask):
                # 🧑 a ▭ box around a head: a wide soft edge inside the box, so no straight seam shows round the new head
                import numpy as np
                r = max(6, int(min(image.size) * 0.05))
                a = (np.asarray(mask.convert("L")) > 127).astype(np.uint8) * 255
                import cv2
                a = cv2.erode(a, np.ones((3, 3), np.uint8), iterations=r // 2)
                m = Image.fromarray(cv2.GaussianBlur(a, (0, 0), r / 2.5))
            try:  # the redraw often comes out a little lighter overall: match its light to the original around it
                import color_match
                if args.get("mask_light", True):  # 🔤 Fill a shape: no (the material has its own colours)
                    result = color_match.match_to_original(result, image, m)
            except Exception as e:
                print("[engine] colour match skipped:", e, flush=True)
            if args.get("recipe") in PERSON_RECIPES and args.get("change_matte", True):
                # 🧑 only what the model really changed (the new person, their hair) is taken, with its own crisp edge;
                # the background and anyone else in the box stay the original, so no soft halo and no seam
                try:
                    m = change_matte(image, result, m) or m
                except Exception as e:  # noqa: BLE001
                    print("[engine] change matte skipped:", e, flush=True)
            result = Image.composite(result, image, m)
        if stitch is not None:  # ✂ the edited piece back in its place in the whole picture
            whole = stitch[0].copy()
            whole.paste(result.resize((stitch[2][2] - stitch[2][0], stitch[2][3] - stitch[2][1]), Image.LANCZOS), stitch[2][:2])
            image, mask, result = stitch[0], stitch[1], whole
        if mask is not None and painted_unchanged(image, result, mask):  # ⚠ the model changed something else
            self.emit({"type": "status", "msg": "⚠ The painted area came back almost unchanged: the model changed another part "
                                                 "(only the painted area is kept). Paint or ▭ box just the one to change, "
                                                 "or say which in the words (“the man on the left”), and try again."})
        if args.get("cast_fix") and ref_imgs and combine is None and not panels_cropped and result.size == image.size:
            # 🎨 an extra picture tinted the whole result: measured where nothing was meant to change, taken off everywhere
            try:
                import color_match
                result, moved = color_match.fix_cast(result, image)
                print(f"[engine] colour cast taken off: {moved}", flush=True)
            except Exception as e:  # noqa: BLE001
                print("[engine] colour cast fix skipped:", e, flush=True)
        if args.get("graft") in ("light", "texture") and not panels_cropped and result.size == image.size:
            # 🌗 inside what changed, keep the original's broad light (and with "texture", its colours too)
            try:
                import color_match
                if mask is not None:
                    from PIL import ImageFilter as _IF
                    area = mask.convert("L").filter(_IF.GaussianBlur(max(2, min(image.size) // 200)))
                else:
                    area = change_matte(image, result, Image.new("L", image.size, 255))
                if area is not None:
                    result = color_match.graft(result, image, area, args["graft"])
            except Exception as e:  # noqa: BLE001
                print("[engine] keep-the-light skipped:", e, flush=True)
        if args.get("match_colors") and mask is None and not panels_cropped:
            # 🎨 Keep the original's colours: the whole result's colours moved back towards the picture's
            try:
                import color_match
                result = color_match.match_global(result, image, float(args.get("match_colors_strength") or 0.8))
            except Exception as e:  # noqa: BLE001
                print("[engine] colour match skipped:", e, flush=True)
        secs = time.time() - started
        print(f"[timing] edit with words: {secs:.1f}s for {steps} steps at {width}x{height}", flush=True)
        settings = {"model": edit_id, "prompt": prompt, "negative_prompt": "", "width": result.width,
                    "height": result.height, "steps": steps, "cfg": 1.0, "sampler": "flow_euler", "seed": seed,
                    "engine": "h3" if h3 else "mlx", "loras": [], "seconds": round(secs, 1),
                    "edit": {"painted": mask is not None, "kept_painted": bool(args.get("mask_kept")), "extra_pictures": len(refs), "faces_redone": faces_redone,
                             "match_colors": bool(args.get("match_colors")) and mask is None}}
        if k2:
            settings["edit"]["krea2_kind"] = k2["kind"]
            settings["edit"]["krea2_speed"] = "fast" if k2fast else "best"
        if isinstance(args.get("camera"), dict):  # 📷 Camera angle
            settings["camera"] = {k: args["camera"].get(k) for k in ("az", "el", "zoom", "view", "layout")}
            settings["camera"]["panel_cropped"] = panels_cropped
            settings["camera"]["colour_retried"] = grey_retried
            if still_grey:
                self.emit({"type": "status", "msg": "📷 It still came out black and white: try another seed, or add “in full colour” to the prompt."})
        if combine is not None:
            settings["combine"] = {"placed": bool(combine.get("place")), "cut_out": combine.get("cutout") is not False,
                                   "match_light": combine.get("match_light") is not False}
        if args.get("loras"):
            settings["loras"] = [{"name": l["name"], "weight": float(l.get("weight", 1.0))} for l in args["loras"] if isinstance(l, dict) and l.get("name")]
        recipe = args.get("recipe") if (args.get("recipe") in ("mid_transform", "replace_subject", "copy_pose", "head_swap", "character_swap", "pose_transfer")
                                          or str(args.get("recipe") or "").startswith("tf_")) else None  # 🎭 Transform a person
        if recipe:
            settings["recipe"] = recipe
            if recipe_opts(args):
                settings["recipe_opts"] = recipe_opts(args)
            if recipe == "tf_illusion":  # 🌀 (shown in the Library's info: was it made black and white first?)
                settings["edit"]["stencil"] = stencilled
        if h3:
            settings["h3_speed"] = {2: "draft", 4: "balanced"}.get(steps, "best")
        # ↺ Use these settings brings an edit back into Image to image: your picture, your own words, the extra pictures,
        # the recipe card's choices (Fill a shape, Seamless pattern, a look's boxes) and the work size
        if src.get("path"):
            settings["init_image"] = str(src["path"])
        if (args.get("prompt") or "").strip() and args.get("prompt") != prompt:
            settings["user_prompt"] = str(args["prompt"])[:4000]
        if refs:
            settings["edit_refs"] = [str(r) for r in refs]
        rs = args.get("recipe_state")
        if isinstance(rs, dict) and len(json.dumps(rs, default=str)) < 8000:
            settings["recipe_state"] = rs
        if h3 and args.get("h3_side"):
            settings["h3_side"] = str(args["h3_side"])
        if ps_orig is not None:
            settings["recipe"] = "person_swap"
            settings["person_swap"] = dict(getattr(self, "_person_swap_last", None) or {})
            self._swap_safeguard(result, "Person swap")
        if recipe in ("replace_subject", "head_swap", "character_swap"):
            # 🔁 Replace subject / 🧑 Head swap / 🔄 Character swap put a person from another photo into the picture: the
            # same safeguard as face swap (never saved when the checker is clearly sure the result is explicit)
            self._swap_safeguard(result, {"replace_subject": "Replace subject", "head_swap": "Head swap"}.get(recipe, "Character swap"))
        # (🌀 Hidden picture, 🔤 Fill a shape, 🔁 Seamless pattern redraw the whole picture: “untouched” parts pasted back
        # from the black-and-white shape put the shape itself back over the scene, as black ink)
        whole_recipes = ("copy_pose", "pose_transfer", "character_swap", "depth_ref", "tf_illusion", "tf_shape", "tf_pattern")
        if (args.get("pixel_keep", True) and mask is None and combine is None and not isinstance(args.get("camera"), dict)
                and args.get("recipe") not in whole_recipes and src.get("path")):
            # 🧷 Keep the untouched parts pixel-perfect: only what the edit really changed comes from the model
            try:
                from postprocess.pixel_perfect import keep_untouched
                original = Image.open(src["path"]).convert("RGB")
                if abs(original.width / original.height - result.width / result.height) < 0.03:
                    kept, how = keep_untouched(original, result)
                    if how == "kept":
                        result = kept
                    settings["edit"]["pixel_keep"] = how
            except Exception as e:  # noqa: BLE001
                print("[edit] pixel keep skipped:", e, file=sys.stderr, flush=True)
        if args.get("_return_image"):  # (📁 Restore a folder: the picture itself, saved in your output folder only)
            return {"image": result, "settings": settings}
        kind = "combined" if combine is not None else "camera_angle" if isinstance(args.get("camera"), dict) else "word_edit"
        path = self._save(result, settings, suffix={"combined": "combined", "camera_angle": "angle"}.get(kind, "wordedit"))
        record = self.library.add_image(path, settings, parent_id=src.get("id"), kind=kind)
        record["thumb"] = str(thumbs.make(record["id"], path, result) or "") or None
        record = self._content_check(record, result)
        self.emit({"type": "image", "record": record})
        return record

    def _person_swap_prepare(self, image, hint, words, args):
        """🧍 Person swap: SAM 3.1 finds the person (the one under a painted / boxed area, else the biggest), they're
        painted black with their OpenPose skeleton on top, and the picture reader puts their pose and expression in
        words -> (the picture for the edit, the area to redraw (L), the edit's instruction)"""
        import numpy as np
        import net
        import person_swap
        import platform_info
        small = 0 < total_ram_gb() < 16
        if small:  # SAM 3.1 (~3.4 GB while it works) doesn't fit beside an image model in 8 GB
            self.unload()
            self.enhancer = None
            self.drop_helpers()
        hint_a = (np.asarray(hint.convert("L").resize(image.size)) > 127) if hint is not None else None
        found = []
        if args.get("ps_finder", "sam") != "paint" or hint_a is None:
            self.emit({"type": "status", "msg": "🎭 Finding the person with SAM 3.1…"})
            try:
                path = person_swap.download(self.emit, allow_download=net.is_online())
            except Exception as e:  # noqa: BLE001
                if hint_a is None:
                    if not net.is_online() and not net.strict:  # (the job asks again with the connection open)
                        raise UserError("offline: SAM 3.1 isn't on this Mac yet") from e
                    raise UserError("🧍 Person swap needs SAM 3.1 (~1.7 GB, downloaded once) to find the person. "
                                    "Go online for the download, or 🖌 paint over the person instead.") from e
                path = None
            if path:
                self.emit({"type": "status", "msg": "🎭 SAM 3.1 is finding the person…"})
                import torch
                dev = platform_info.torch_device()
                dt = torch.bfloat16 if dev == "cuda" else torch.float32
                try:
                    masker = getattr(self, "_sam_masker", None) or person_swap.SamMasker(dev, dt, local_dir=path)
                    found = masker.masks(image, str(args.get("ps_target") or "person").strip()[:200] or "person")
                    self._sam_masker = None if small else masker  # (kept for the next swap on bigger machines)
                    del masker
                except Exception as e:  # noqa: BLE001
                    self._sam_masker = None
                    if hint_a is None:
                        raise UserError(f"🧍 SAM 3.1 couldn't look at the picture ({e}). 🖌 Paint over the person instead.") from e
                    print("[person swap] SAM skipped:", e, file=sys.stderr, flush=True)
                gc.collect()
        m = person_swap.pick(found, hint_a)
        if m is None:
            if hint_a is None or not hint_a.any():
                raise UserError("🧍 SAM 3.1 found no person to swap. Describe who to find (“the woman in the red coat”) "
                                "or 🖌 paint over them.")
            m = hint_a  # (nothing found: the painted area itself)
        m = person_swap.grow(m, image.size)
        try:  # the coloured skeleton keeps the pose (the person is painted black)
            mine = person_swap.person_keypoints(self._get_pose_detector().keypoints(image), m)
        except Exception as e:  # noqa: BLE001
            print("[person swap] no skeleton:", e, file=sys.stderr, flush=True)
            mine = []
        if not mine:
            self.emit({"type": "status", "msg": "🧍 No pose skeleton found for that person: the new one follows the outline only."})
        how = ""
        if args.get("ps_describe", True):  # the picture reader: their pose and expression in words (a skeleton can't smile)
            try:
                import vlm
                if vlm.supported():
                    tmp = paths.HOME / "tmp"
                    tmp.mkdir(parents=True, exist_ok=True)
                    f = tmp / f"ps_pose_{os.getpid()}.png"
                    image.save(f)
                    try:
                        if small or vlm.needs_room():
                            self.unload()
                        how = vlm.describe(f, style="pose", emit=self.emit, cancel_event=self.cancel_event,
                                           allow_download=net.is_online(), max_tokens=120)
                    finally:
                        try:
                            f.unlink()
                        except OSError:
                            pass
            except Exception as e:  # noqa: BLE001
                if self.cancel_event.is_set():
                    raise Cancelled()
                print("[person swap] pose words skipped:", e, file=sys.stderr, flush=True)
        if self.cancel_event.is_set():
            raise Cancelled()
        marks = None
        face = bool(args.get("swap_face_items", False))  # 🕶 off: no face & skin sentence at all (only your words)
        refs = [r for r in (args.get("refs") or []) if isinstance(r, str) and r]
        if face and refs and args.get("read_marks", False):  # 🕶 the new person's glasses and skin markings (vitiligo, freckles…)
            marks = self._read_marks(refs[0])
        if self.cancel_event.is_set():
            raise Cancelled()
        self._person_swap_last = {"found": len(found), "skeleton": bool(mine), "pose_words": how, "marks": marks}
        return (person_swap.blackout(image, m, mine), person_swap.mask_image(m),
                person_swap.prompt_for(words, how, marks, face=face))

    def _read_marks(self, ref):
        """🕶 What the new person (the extra picture `ref`, a path) has on their face and skin, read once by the
        picture reader: {"glasses": bool|None, "glasses_look", "skin"} or None (no reader, offline, failed).
        Remembered per file, so a second swap with the same person doesn't read it again."""
        try:
            import pictures
            import vlm
            import net
            import person_swap
            src = pictures.prepare(ref)
            key = (str(src), os.path.getmtime(src))
            cache = getattr(self, "_marks_cache", None)
            if cache is None:
                cache = self._marks_cache = {}
            if key in cache:
                return cache[key]
            if not vlm.supported():
                return None
            if (0 < total_ram_gb() < 16) or vlm.needs_room():
                self.unload()
            self.emit({"type": "status", "msg": "🕶 Checking the new person's glasses and skin markings…"})
            text = vlm.describe(src, style="marks", emit=self.emit, cancel_event=self.cancel_event,
                                allow_download=net.is_online(), max_tokens=110)
            marks = person_swap.read_marks(text)
            print(f"[person swap] marks: {text!r} -> {marks}", flush=True)
            cache[key] = marks
            return marks
        except Exception as e:  # noqa: BLE001
            if self.cancel_event.is_set():
                raise Cancelled()
            print("[person swap] marks skipped:", e, file=sys.stderr, flush=True)
            return None

    @staticmethod
    def _faces_to_keep(before, after, size, min_frac=0.045):
        """🙂 Keep faces: of the faces in the original (boxes in the result's size), the ones to redo: at least
        min_frac of the picture's shorter side across, and still a face in the edited picture (overlapping one)."""
        side = min(size)

        def iou(a, b):
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return inter / union if union > 0 else 0.0

        keep = []
        for bx in before:
            if min(bx[2] - bx[0], bx[3] - bx[1]) < min_frac * side:
                continue
            if after is not None and not any(iou(bx, a) > 0.2 for a in after):
                continue
            keep.append(bx)
        return keep

    def _klein_faces(self, original, result, prompt, seed, steps, tmp, on_event, files, max_faces=3):
        """🙂 Keep faces (Edit with words): find the faces in the original; for each, the same edit is made again on a
        close-up crop of the original face (with that face as a reference picture too), then blended into the result
        with its light matched. -> (result, how many faces were redone)"""
        self._face_points_once()
        import detailer
        from PIL import Image
        base = original.resize(result.size, Image.LANCZOS)
        ff = self._face_finder_ready()
        if ff is None:
            self.emit({"type": "status", "msg": "🙂 Keep faces needs the face finder that Restore faces downloads: use Restore faces once (Tools), then it works offline."})
            return result, 0
        try:
            boxes = ff.find(base, min_score=0.6, min_size=12)[:max_faces]
            # only faces that are still there after the edit ("remove the people in the background" takes some away:
            # redoing those would paste them back), and big enough to matter (a tiny face in the distance costs a
            # whole extra edit for a few pixels)
            boxes = self._faces_to_keep(boxes, ff.find(result, min_score=0.5, min_size=12), result.size)
        except Exception as e:
            print("[engine] face finder unavailable:", e, flush=True)
            return result, 0
        if not boxes:
            return result, 0
        work = 768 if 0 < total_ram_gb() < 12 else 1024
        done = 0
        on_event = on_event or (lambda ev: None)
        if boxes:
            on_event({"type": "_more", "passes": len(boxes)})  # the bar and time left cover the face passes too
        for i, box in enumerate(boxes):
            if self.cancel_event.is_set():
                break
            on_event({"type": "_next"})
            self.emit({"type": "status", "msg": f"🙂 Keep faces: redoing face {i + 1} of {len(boxes)} close up, so it stays the same person…"})
            crop, region, fmask = detailer.face_crop(base, box, padding=2.2, work=work)
            src_p, out_p = tmp / f"edit_face_{os.getpid()}_{i}.png", tmp / f"edit_face_out_{os.getpid()}_{i}.png"
            crop.save(src_p)
            files += [src_p, out_p]
            text = (prompt + " This is a close-up of the face: keep exactly the same person, with the same face shape, "
                    "eyes, nose, mouth, age, expression and head angle as in the pictures; change only what the "
                    "instruction asks for.")
            self.mlx.request({"cmd": "generate", "prompt": text, "negative_prompt": None, "width": work, "height": work,
                              "steps": steps, "cfg": 1.0, "seed": seed, "out": str(out_p), "preview": False,
                              "image_paths": [str(src_p), str(src_p)]}, on_event=on_event)
            new = Image.open(out_p).convert("RGB")
            left, top, right, bottom = region
            around = result.crop(region).resize(new.size, Image.LANCZOS)
            try:  # the close-up's light and colour matched to the result around the face, so it blends in
                import color_match
                new = color_match.match_to_original(new, around, fmask)
            except Exception as e:
                print("[engine] face colour match skipped:", e, flush=True)
            result = detailer.paste_back(result, new, region, fmask)
            done += 1
        return result, done

    def _combine_prepare(self, image, refs, ref_imgs, combine, prompt):
        """🧩 Combine: the characters (or things) cut out of their pictures, their light matched to the scene, and
        (when placed by hand) put where they go, so Klein only blends them in.
        -> (picture 1 for Klein, the reference pictures, the area that may change or None, the prompt)"""
        import numpy as np
        from PIL import Image
        import postprocess.compose as comp
        if not ref_imgs:
            raise UserError("Add the character (or thing) to put into the scene: drop its picture under “Add to the scene”.")
        cutout = combine.get("cutout") is not False
        light = combine.get("match_light") is not False
        strength = float(combine.get("light_strength") if combine.get("light_strength") is not None else 0.7)
        boxes = combine.get("place") if isinstance(combine.get("place"), list) else None
        pieces, refs_out = [], []
        for i, (path, im) in enumerate(zip(refs, ref_imgs)):
            rgba = im.convert("RGBA")
            if cutout:
                self.emit({"type": "status", "msg": f"Cutting out picture {i + 2} (finding the character)…"})
                import postprocess.cutout as cut
                m = self._cut_matte({"path": path}, im.convert("RGB"), self.emit)
                alpha = cut.clean_bits(cut.refine(m, threshold=0.5, softness=0.1, grow=0))
                if (alpha > 0.05).any():
                    rgba = cut.compose(im.convert("RGB"), alpha, None, fix_edges=True)
            box = boxes[i] if boxes and i < len(boxes) and isinstance(boxes[i], dict) else None
            if light:
                region = None
                if box:
                    l, t, w, h = comp.fit_box(rgba.size, box, image.size)
                    region = (l - w, t - h // 2, l + 2 * w, t + h + h // 2)  # the scene around where it goes
                rgba = comp.match_light(rgba, image, strength, region)
            if box:
                pieces.append((rgba, box))
            # the reference Klein sees: the cut-out on white, cropped to it (no old background to copy)
            a = np.asarray(rgba.getchannel("A"), np.float32) / 255.0
            bb = comp.subject_bbox(a) if cutout else None
            ref = comp.on_white(rgba.crop(bb) if bb else rgba) if cutout else rgba.convert("RGB")
            refs_out.append(ref)
        mask = None
        if pieces:
            image, cover = comp.place(image, pieces)
            if combine.get("keep_scene") is not False:
                mask = comp.blend_area(cover)
        prompt = comp.combine_prompt(prompt, len(refs_out), placed=bool(pieces))
        return image, refs_out, mask, prompt

    def peel(self, args, emit=None):
        """🧅 Peel layers: the painted / selected part lifted off as its own see-through layer, and what was behind
        it filled in (LaMa), so the next part can be peeled from what's left. Working files, not in the Library
        until saved. -> {"layer", "background"} (paths)"""
        import detailer
        import net
        import postprocess.compose as comp
        import postprocess.heal as heal
        emit = emit or self.emit
        src, image = self._source_picture(args)
        image = image.convert("RGB")
        describe = str(args.get("describe") or "").strip()
        matte = None
        if describe:  # ✂️ Smart: AlphaAnything lifts the part described, see-through edges and all (no painting)
            import numpy as np
            from PIL import Image as _Image
            emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 2})
            matte = self.alpha_anything(image, describe, emit)
            mask = _Image.fromarray(((matte > 0.04) * 255).astype(np.uint8), "L")
            if not mask.getbbox():
                raise UserError(f"✂️ Nothing like “{describe[:60]}” was found: describe it another way, or paint over it.")
        else:
            try:
                mask = detailer.decode_mask(args.get("mask"), image.size)
            except Exception:
                raise UserError("Couldn't read the painted area.")
            if not mask.getbbox():
                raise UserError("Paint over or select the part to peel off first, or describe it (✂️ Smart).")
        emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 2})
        if args.get("tidy") and matte is None:
            import postprocess.cutout as cut
            m = self._cut_matte(src, image, emit)
            matte = cut.refine(m, threshold=0.5, softness=0.1, grow=0)
        try:
            layer, hole = comp.peel(image, mask, matte=matte)
        except ValueError as e:
            raise UserError(str(e))
        emit({"type": "status", "msg": "Filling in what was behind it…"})
        if args.get("fill") == "none":
            background = image
        else:
            if not heal.lama_downloaded():
                if net.strict:
                    raise UserError("Peel layers fills in behind each layer with the LaMa model (~208 MB, a one-time "
                                    "download), and Strict offline mode is on. Turn it off in Settings → Privacy.")
                emit({"type": "status", "msg": f"Downloading the fill model (LaMa, ~{heal.LAMA_MB} MB, first time only)…"})
                net.set_online(True)
                try:
                    sess = heal.lama_session(download=True)
                finally:
                    net.set_online(False)
            else:
                sess = heal.lama_session(download=False)
            background = heal.heal(image, hole, method="lama", session=sess)
        emit({"type": "progress", "image": 1, "images": 1, "step": 2, "steps": 2})
        tmp = paths.HOME / "tmp" / "peel"
        tmp.mkdir(parents=True, exist_ok=True)
        for old in tmp.glob("*.png"):  # working pictures from days ago
            try:
                if time.time() - old.stat().st_mtime > 3 * 86400:
                    old.unlink()
            except OSError:
                pass
        stamp = f"{os.getpid()}_{int(time.time() * 1000)}"
        lp, bp = tmp / f"layer_{stamp}.png", tmp / f"rest_{stamp}.png"
        layer.save(lp)
        background.save(bp)
        return {"layer": str(lp), "background": str(bp), "width": image.width, "height": image.height}

    def peel_save(self, args, emit=None):
        """🧅 Save the peeled layers: a layered Photoshop file (.psd) next to the pictures, and each layer in the
        Library as a see-through PNG. args: {"original", "background", "layers": [{"path", "name", "visible"}]
        (top first)}"""
        from PIL import Image
        import postprocess.compose as comp
        emit = emit or self.emit
        src, original = self._source_picture({"init_image": args.get("original")})
        items = [l for l in (args.get("layers") or []) if isinstance(l, dict) and l.get("path")]
        if not items:
            raise UserError("Peel off at least one layer first.")
        tmp_root = (paths.HOME / "tmp" / "peel").resolve()

        def working(p):
            p = Path(p).resolve()
            if tmp_root not in p.parents:
                raise UserError("That layer isn't one of this app's working files.")
            if not p.exists():
                raise UserError("A peeled layer's working file is gone: peel it again.")
            return Image.open(p)

        size = original.size
        bg = working(args["background"]).convert("RGBA") if args.get("background") else original.convert("RGBA")
        stack = [("Background", bg.resize(size) if bg.size != size else bg, True)]
        for l in reversed(items):  # bottom first in the file
            im = working(l["path"]).convert("RGBA")
            stack.append((str(l.get("name") or "Layer")[:120], im.resize(size) if im.size != size else im,
                          l.get("visible") is not False))
        base = dict(src.get("settings") or {})
        base.update({k: src.get(k) for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")})
        records = []
        for name, im, _vis in stack:
            st = dict(base, width=im.width, height=im.height, layer={"part": name, "of": os.path.basename(src["path"])})
            out = self._save(im if name != "Background" else im.convert("RGB"), st, suffix="layer")
            rec = self.library.add_image(out, st, parent_id=src.get("id"), kind="layer")
            rec["thumb"] = str(thumbs.make(rec["id"], out, im) or "") or None
            records.append(rec)
            emit({"type": "image", "record": rec})
        psd = Path(records[0]["path"]).with_name(Path(records[0]["path"]).stem.replace("_layer", "") + "_layers.psd")
        n = 2
        while psd.exists():
            psd = psd.with_name(f"{psd.stem}~{n}.psd")
            n += 1
        comp.write_psd(psd, size, stack)
        return {"records": records, "psd": str(psd), "layers": len(stack)}

    def chain_peel(self, args, emit=None):
        """🔗🧅 Chain's Peel layer step: the part described (or the 🎯 Select / painted area coming in) lifted off as a
        see-through layer, and the rest with what was behind it filled in, both saved in the Library (the chain's
        next steps read them from there). The layer keeps the whole picture's colours under its see-through parts,
        so a step after it (an edit, a redraw) still sees what's around the part; 🧩 Stack layers then cuts it out
        again with the layer's own outline. -> {"layer": record, "rest": record}"""
        from PIL import Image
        emit = emit or self.emit
        src, _ = self._source_picture(args)
        args = self._peel_quick_find(args, src["path"], emit)
        got = self.peel(args, emit)
        layer, rest = Image.open(got["layer"]), Image.open(got["background"])
        base = dict(src.get("settings") or {})
        what = str(args.get("describe") or "").strip()[:80] or "selected part"
        out = {}
        for key, im, name in (("layer", layer, what), ("rest", rest.convert("RGB"), f"everything but {what}")):
            st = dict(base, width=im.width, height=im.height,
                      layer={"part": name, "of": os.path.basename(src.get("path") or "") or "chain"})
            path = self._save(im, st, suffix="layer" if key == "layer" else "rest")
            rec = self.library.add_image(path, st, parent_id=src.get("id"), kind="layer")
            rec["thumb"] = str(thumbs.make(rec["id"], path, im) or "") or None
            emit({"type": "image", "record": rec})
            out[key] = rec
        for f in (got["layer"], got["background"]):
            try:
                os.remove(f)
            except OSError:
                pass
        return out

    def _peel_quick_find(self, args, path, emit):
        """A part named in words, found the quick way (🔍 Words' Florence-2 outline, a few seconds) instead of ✂️ Smart
        (AlphaAnything on FLUX.2 Klein 9B: best edges, but slow, and made for 16 GB Macs). finder "smart" keeps it."""
        what = str(args.get("describe") or "").strip()
        if not what or args.get("finder") == "smart":
            return args
        emit({"type": "status", "msg": f"Finding “{what[:40]}”…"})
        got = self.find_words({"path": path, "words": what})
        if not got.get("found"):
            raise UserError(f"🧅 Nothing like “{what[:60]}” was found: say it another way (“the bottle”, “the woman on the left”), "
                            "cable in a 🎯 Select, or try ✂️ Smart in the step.")
        return {**args, "describe": "", "mask": got["mask"]}

    def chain_peel_layers(self, args, emit=None):
        """🔗🧅 Chain's Peel step, All into layers: each part named (comma-separated: "the bottle, the table"), or the
        selection coming in, lifted off in turn from what's left (as Image to image's 🧅 Peel layers does), then one
        layered .psd and every layer in the Library. -> {"records", "psd", "rest": the filled-in background record}"""
        emit = emit or self.emit
        src, _ = self._source_picture(args)
        parts = [p.strip() for p in str(args.get("describe") or "").replace("\n", ",").split(",") if p.strip()][:8]
        cur, peeled, work = src["path"], [], []
        try:
            jobs = [(p, None) for p in parts] if parts else [("selected part", args.get("mask"))]
            if not parts and not args.get("mask"):
                raise UserError("Say what to peel off (“the bottle”, or several: “the person, the dog”), or cable a 🎯 Select into it.")
            for i, (what, mask) in enumerate(jobs):
                emit({"type": "status", "msg": f"🧅 Peeling {what[:40]} ({i + 1} of {len(jobs)})…"})
                a = {"init_image": cur, "fill": args.get("fill") or "lama", "finder": args.get("finder")}
                a.update({"describe": what} if mask is None else {"mask": mask})
                a = self._peel_quick_find(a, cur, emit)
                got = self.peel(a, emit)
                peeled.append({"path": got["layer"], "name": what[:120]})
                work += [got["layer"], got["background"]]
                cur = got["background"]
            saved = self.peel_save({"original": src["path"], "background": cur, "layers": list(reversed(peeled))}, emit)
        finally:
            for f in work:
                try:
                    os.remove(f)
                except OSError:
                    pass
        recs = saved["records"]
        return {"records": recs, "psd": saved["psd"], "rest": recs[0], "layers": recs[1:]}

    def chain_stack(self, args, emit=None):
        """🔗🧩 Chain's Stack layers step: layers put back over a bottom picture, top last. Each layer is cut out by its
        own see-through parts; one that came through a step which made it solid (an edit, a redraw) gets the outline
        of the 🧅 Peel layer it came from (`matte`). Per layer: opacity, move (fractions of the picture) and size.
        Saved in the Library, and as a layered .psd beside it when asked. args: {"init_image": bottom,
        "layers": [{"path", "matte", "opacity", "dx", "dy", "scale", "name"}], "psd": bool}"""
        from PIL import Image
        import numpy as np
        import postprocess.compose as comp
        emit = emit or self.emit
        src, bottom = self._source_picture(args)
        size = bottom.size
        canvas = bottom.convert("RGBA")
        stack = [("Background", canvas.copy(), True)]
        items = [l for l in (args.get("layers") or []) if isinstance(l, dict) and l.get("path")]
        if not items:
            raise UserError("Cable at least one layer into 🧩 Stack layers (from a 🧅 Peel layer, or a step after one).")
        for i, l in enumerate(items):
            _, im = self._source_picture({"init_image": l["path"]})
            im = im.convert("RGBA")
            alpha = np.asarray(im.split()[-1])
            if alpha.min() >= 250 and l.get("matte"):  # made solid on the way: the peeled outline again
                _, m = self._source_picture({"init_image": l["matte"]})
                m = m.convert("RGBA").split()[-1].resize(im.size, Image.LANCZOS)
                im.putalpha(m)
            if im.size != size:  # (an upscaled layer: back to the picture's size first)
                im = im.resize(size, Image.LANCZOS)
            scale = max(0.1, min(4.0, float(l.get("scale") or 1.0)))
            if abs(scale - 1.0) > 1e-3:
                im = im.resize((max(1, round(size[0] * scale)), max(1, round(size[1] * scale))), Image.LANCZOS)
            op = max(0.0, min(1.0, float(l.get("opacity") if l.get("opacity") is not None else 1.0)))
            if op < 0.999:
                a = im.split()[-1].point(lambda v, op=op: int(v * op + 0.5))
                im.putalpha(a)
            # placed at its own spot (scaled about the centre), moved by dx / dy of the picture's size
            x = round((size[0] - im.width) / 2 + float(l.get("dx") or 0) * size[0])
            y = round((size[1] - im.height) / 2 + float(l.get("dy") or 0) * size[1])
            placed = Image.new("RGBA", size, (0, 0, 0, 0))
            placed.alpha_composite(im, (max(0, x), max(0, y)), (max(0, -x), max(0, -y)))
            canvas = Image.alpha_composite(canvas, placed)
            stack.append((str(l.get("name") or f"Layer {i + 1}")[:120], placed, True))
            emit({"type": "progress", "image": 1, "images": 1, "step": i + 1, "steps": len(items)})
        result = canvas.convert("RGB")
        st = dict(src.get("settings") or {}, width=size[0], height=size[1], layers_stacked=len(items))
        path = self._save(result, st, suffix="stacked")
        rec = self.library.add_image(path, st, parent_id=src.get("id"), kind="stack")
        rec["thumb"] = str(thumbs.make(rec["id"], path, result) or "") or None
        if args.get("psd"):
            psd = Path(path).with_suffix(".psd")
            comp.write_psd(psd, size, stack, composite=result)
            rec["psd"] = str(psd)
        emit({"type": "image", "record": rec})
        return rec

    QUANT_BITS = {8: "int8", 6: "int6", 4: "uint4"}

    def quantize_model(self, args):
        """🗜 Make a smaller copy of an SD 1.5 / SDXL model: the UNet (most of its size) stored at 8, 6 or 4 bits
        with SDNQ, saved as a new model folder. Uses less memory and disk; pictures look nearly the same
        (8-bit: no visible change, 6-bit: very close, 4-bit: a little softer). It isn't faster per step."""
        import sdnq
        model_id = args.get("model")
        bits = int(args.get("bits") or 8)
        if bits not in self.QUANT_BITS:
            raise UserError("Pick 8, 6 or 4 bits.")
        spec = all_models().get(model_id) or {}
        if spec.get("family") not in ("sd15", "sdxl") or spec.get("engine") == "mlx" or spec.get("sdnq") or spec.get("quantize_unet"):
            raise UserError("Smaller copies can be made of SD 1.5 and SDXL models that aren't already reduced.")
        label = spec["label"].replace(" (your file)", "")
        dest = paths.QUANT_DIR / f"{_slug(label)}_{bits}bit"
        need = 2.6 if spec["family"] == "sdxl" else 1.4
        if free_disk_gb(paths.QUANT_DIR.parent) < need * 1.5 + 2:
            raise UserError(f"Not enough free disk space for the copy (~{need:.1f} GB).")
        phases = 4
        def phase(i, msg):
            if self.cancel_event.is_set():
                raise Cancelled()
            self.emit({"type": "status", "msg": msg})
            self.emit({"type": "progress", "image": 1, "images": 1, "step": i, "steps": phases})
        started = time.time()
        phase(0, f"Loading {label}…")
        self.load(model_id)
        pipe = self.pipe
        phase(1, f"Converting the UNet to {bits}-bit…")
        pipe.unet = sdnq.sdnq_post_load_quant(pipe.unet, weights_dtype=self.QUANT_BITS[bits], torch_dtype=pipe.unet.dtype)
        gc.collect()
        phase(2, f"Saving the {bits}-bit copy…")
        shutil.rmtree(dest, ignore_errors=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            pipe.save_pretrained(str(dest))
            shutil.rmtree(dest / "unet", ignore_errors=True)  # the reduced UNet is written in SDNQ's own format
            sdnq.save_sdnq_model(pipe.unet, str(dest / "unet"))
            (dest / "protoart_quant.json").write_text(json.dumps({"bits": bits, "weights_dtype": self.QUANT_BITS[bits],
                                                                  "family": spec["family"], "from": label}))
        except Exception as e:
            shutil.rmtree(dest, ignore_errors=True)
            raise UserError(f"Couldn't save the copy: {e}")
        finally:
            self.unload()  # the loaded model was changed in place: load it fresh next time
        size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 1e9
        phase(4, f"Saved {label} · {bits}-bit ({size:.1f} GB) in {time.time() - started:.0f} s")
        return {"path": str(dest), "label": f"{label} · {bits}-bit", "bits": bits, "gb": round(size, 2),
                "family": spec["family"]}

    DETAIL_MODEL = "zimage_turbo_mlx_q4"

    def detail_upscale(self, args, flow_dpo=None):
        """✨ Detail upscale (like ComfyUI's Ultimate SD Upscale): the picture is enlarged (Real-ESRGAN), cut into
        overlapping tiles, and each tile is lightly redrawn by Z-Image Turbo (with ✨ Flow-DPO, `flow_dpo` = its file,
        for richer light), then the tiles are blended back with soft seams. Each tile keeps the original's broad colours
        (color_match.keep_tones), so the tiles can't drift apart. Memory: one tile at a time, so it fits 8 GB Macs."""
        import numpy as np
        import mlx_engine
        import color_match
        import tiled
        from PIL import Image
        src, image = self._source_picture(args)
        image, alpha = split_alpha(image)  # a cut-out stays a cut-out
        # 🧱 engine "ztile": Z-Image Turbo with its Fun Tile ControlNet (alibaba-pai, Apache-2.0): each tile is drawn
        # anew following the tile itself (like SD's Tile ControlNet), instead of a light redraw from the tile
        ztile = args.get("engine") == "ztile"
        if ztile and not args.get("_tried"):
            # the newest first; when it can't run here (its download, an older fast engine…), the Z-Image redraw
            try:
                return self.detail_upscale({**args, "_tried": True}, flow_dpo=flow_dpo)
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"[detail] Z-Image Tile didn't run ({e}); using the Z-Image redraw", flush=True)
                self.emit({"type": "status", "msg": "Z-Image Tile couldn't run here, so Z-Image Turbo redraws it instead…"})
                return self.detail_upscale({**args, "engine": None, "_fell_back": str(e)[:200]}, flow_dpo=flow_dpo)
        # 🔷 engine "fluxup": FLUX.1 Dev with Jasper's upscaler ControlNet (both FLUX.1 [dev] Non-Commercial: pictures
        # for personal use, not for selling); FLUX.1 Dev itself needs a 32 GB Mac
        fluxup = args.get("engine") == "fluxup"
        if ztile or fluxup:
            flow_dpo = None
        spec = all_models().get(self.FLUXUP_MODEL if fluxup else self.DETAIL_MODEL)
        if fluxup:
            if spec is None or not self.spec_cached(spec):
                raise UserError("🔷 The FLUX.1 upscaler runs on FLUX.1 Dev: download it in Models first (32 GB Macs; "
                                "its licence is non-commercial).")
            if 0 < total_ram_gb() < spec.get("min_ram_gb", 32):
                raise UserError(f"🔷 The FLUX.1 upscaler needs FLUX.1 Dev, which needs a {spec.get('min_ram_gb', 32)} GB Mac "
                                f"(this one has {total_ram_gb():.0f} GB): use 🧱 Tile or ⚡ Z-Image.")
        if spec is None:
            raise UserError("Detail upscale needs Z-Image Turbo, which isn't in this version.")
        ram = total_ram_gb()
        # 🔍 Add detail (Image to image): scale 1 = the same size, only more detail (like DiffusionBee's Tile)
        keep = float(args.get("scale") or 2) <= 1.0
        scale = 1.0 if keep else max(1.25, min(4.0, float(args.get("scale") or 2)))
        limit = 4096 if ram >= 16 else 3072
        if max(image.size) * scale > limit:
            scale = limit / max(image.size)
            if scale < 1.05 and not keep:
                raise UserError(f"That picture is already about as big as this Mac can upscale ({limit} px).")
        if keep and max(image.size) < 512:  # (a small picture: a little bigger, so each tile has room for detail)
            scale = 512 / max(image.size)
        W, H = int(image.width * scale) // 16 * 16, int(image.height * scale) // 16 * 16
        change = max(0.1, min(0.6, float(args.get("strength") or 0.3)))  # how much each tile is redrawn
        seed = int(args.get("seed") if args.get("seed") not in (None, "", -1) else random.randint(0, 2**31 - 1))
        extra = (args.get("prompt") or "").strip()
        # a detail prompt, not the scene: each tile sees only part of the picture (a scene prompt draws it again in
        # every tile)
        # (no photo words: on a drawing they drew sketchy photo-like texture over the lines)
        prompt = ", ".join(x for x in (extra, "highly detailed, sharp focus, fine detail, crisp clean edges, high quality, "
                                       "same style and colours") if x)
        started = time.time()
        self.emit({"type": "status", "msg": "Detail upscale: enlarging the picture…" if scale >= 1.05 else "Adding detail…"})
        big = None
        try:
            if scale < 1.05:
                raise _SameSize()
            import torch as t
            import postprocess.realesrgan as rs
            dev = t.device(self.device())
            big = rs.upscale("realesr_general_x4v3", image, W / image.width, dev,
                             t.float16 if dev.type in ("mps", "cuda") else t.float32, self.emit, tile=192)
            if dev.type == "mps":
                t.mps.empty_cache()
        except _SameSize:
            pass
        except Exception as e:  # noqa: BLE001
            print("[detail] Real-ESRGAN skipped:", e, flush=True)
        big = (big if big is not None else image).convert("RGB").resize((W, H), Image.LANCZOS)
        tile = 768 if 0 < ram < 12 else 1024
        tile = min(tile, W, H) // 16 * 16
        overlap = tile // 6 // 16 * 16 or 16
        stride = max(16, tile - overlap)
        ys, xs = tiled._starts(H, tile, stride), tiled._starts(W, tile, stride)
        boxes = [(x, y, x + tile, y + tile) for y in ys for x in xs]
        loras = [(flow_dpo, 0.6)] if flow_dpo else []
        mine = [l for l in (args.get("loras") or []) if isinstance(l, dict) and l.get("name") and l.get("on", True) is not False]
        self._mlx_load(spec, mine, extra_loras=loras)  # (🧬 your own Z-Image / FLUX.1 LoRAs too, e.g. a detail LoRA)
        tile_file = self._ztile_file() if ztile else None
        if fluxup:
            self._fluxup_files()
        self.loaded_key = None
        self.family = spec["family"]
        acc = np.zeros((H, W, 3), np.float32)
        wsum = np.zeros((H, W, 1), np.float32)
        ramp = np.minimum(np.arange(tile) + 1, tile - np.arange(tile)).astype(np.float32)
        ramp = np.clip(ramp / max(1, overlap), 0.02, 1.0)
        weight = (ramp[:, None] * ramp[None, :])[..., None]
        steps = int(spec["defaults"]["steps"])
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        tin, tout = tmp / f"detail_in_{os.getpid()}.png", tmp / f"detail_out_{os.getpid()}.png"
        skipped = 0
        try:
            for i, box in enumerate(boxes):
                self.wait_if_paused()
                if self.cancel_event.is_set():
                    raise Cancelled()
                self.emit({"type": "status", "msg": f"Detail upscale: tile {i + 1} of {len(boxes)} ("
                                                    + ("FLUX.1 upscaler" if fluxup else "Z-Image Tile" if ztile else
                                                       "Z-Image Turbo" + (" + Flow-DPO" if flow_dpo else "")) + ")…"})
                part = big.crop(box)
                if plain_tile(part):  # sky, a wall, a blurred background: nothing to add there, so it isn't redrawn
                    skipped += 1
                    acc[box[1]:box[3], box[0]:box[2]] += np.asarray(part, np.float32) * weight
                    wsum[box[1]:box[3], box[0]:box[2]] += weight
                    continue
                part.save(tin)

                def on_event(ev, _i=i):
                    if ev.get("type") == "progress":
                        self.emit({"type": "progress", "image": _i + 1, "images": len(boxes), "step": ev["step"],
                                   "steps": ev["steps"]})

                if ztile:  # (strength: how closely the new tile follows the old one; more change = freer)
                    self.mlx.request({"cmd": "control_generate", "kind": "zimage_tile", "cn_file": tile_file,
                                      "cn_config": self.ZTILE_CONFIG, "quantize": 4, "image": str(tin), "prompt": prompt,
                                      "width": tile, "height": tile, "steps": 8, "scale": 0.85,
                                      # from the picture itself (not noise): Light keeps 65% of it, Medium 55%, Strong 40%
                                      "image_strength": round(max(0.35, min(0.7, 0.95 - change * 1.25)), 3),
                                      "seed": seed + i, "out": str(tout), "low_ram": 0 < ram < 16}, on_event=on_event)
                elif fluxup:
                    self.mlx.request({"cmd": "control_generate", "kind": "flux_upscale", "quantize": spec.get("mlx_quantize"),
                                      "image": str(tin), "prompt": prompt, "width": tile, "height": tile, "steps": 20,
                                      "cfg": 3.5, "scale": round(0.8 - change, 3), "seed": seed + i, "out": str(tout),
                                      "low_ram": False}, on_event=on_event)
                else:
                    self.mlx.request({"cmd": "generate", "prompt": prompt, "negative_prompt": None, "width": tile,
                                      "height": tile, "steps": steps, "cfg": float(spec["defaults"].get("cfg") or 1.0),
                                      "seed": seed + i, "out": str(tout), "preview": False, "init_image": str(tin),
                                      "image_strength": 1.0 - change}, on_event=on_event)
                new = Image.open(tout).convert("RGB").resize(part.size, Image.LANCZOS)
                new = color_match.keep_tones(new, part)  # the tile's broad light and colour stay the original's
                acc[box[1]:box[3], box[0]:box[2]] += np.asarray(new, np.float32) * weight
                wsum[box[1]:box[3], box[0]:box[2]] += weight
        except mlx_engine.CancelledError:
            raise Cancelled()
        except mlx_engine.EngineError as e:
            raise UserError(str(e))
        finally:
            for f in (tin, tout):
                try:
                    f.unlink()
                except OSError:
                    pass
        out = Image.fromarray(np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8))
        out = put_alpha(out, alpha)
        settings = {"model": self.FLUXUP_MODEL if fluxup else self.DETAIL_MODEL, "prompt": prompt,
                    **({"controlnet": self.ZTILE_FILE} if ztile else {"controlnet": self.FLUXUP_REPO, "licence": "FLUX.1 [dev] Non-Commercial"} if fluxup else {}), "negative_prompt": "", "width": W, "height": H,
                    "steps": steps, "cfg": 1.0, "seed": seed, "strength": change, "engine": "mlx",
                    "loras": [{"name": "zit_fdpo_v1", "weight": 0.6}] if flow_dpo else [],
                    **({"fell_back_from": "Z-Image Tile"} if args.get("_fell_back") else {}),
                    "detail_upscale": {"scale": round(scale, 2), "tiles": len(boxes), "plain_tiles_kept": skipped},
                    "seconds": round(time.time() - started, 1)}
        path = self._save(out, settings, suffix="detail")
        record = self.library.add_image(path, settings, parent_id=src.get("id") if isinstance(src, dict) else None, kind="tiled")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        record = self._content_check(record, out)
        self.emit({"type": "image", "record": record})
        return record

    def find_hands(self, args):
        """🖐 Fix hands → 🔍 Find hands (🦶 Fix feet → 🔍 Find feet: what="feet"): the hands or feet in the picture as
        boxes (0..1 of its size), biggest first, to pick from."""
        _src, image = self._source_picture(args)
        image = image.convert("RGB")
        W, H = image.size
        boxes = (self.foot_boxes(image) if args.get("what") == "feet" else self.hand_boxes(image))[:8]
        return {"boxes": [[round(b[0] / W, 4), round(b[1] / H, 4), round(b[2] / W, 4), round(b[3] / H, 4)] for b in boxes]}

    FACE_REDRAW_FAMILIES = ("zimage", "ernie", "flux", "qwen21", "krea2")  # fast-engine kinds that start from a picture

    def _florence_ready(self):
        """Florence-2 (the picture reader 🖐 Fix hands and Select by words use) downloaded once if it isn't here yet:
        the app stays offline otherwise, and its first download was blocked (Fix hands then stopped at "Loading
        Florence-2")."""
        from postprocess.interrogate import FLORENCE_REPO
        from huggingface_hub import snapshot_download
        try:
            snapshot_download(FLORENCE_REPO, local_files_only=True)
        except Exception:  # noqa: BLE001
            self.emit({"type": "status", "msg": "Downloading Florence-2, the picture reader (first time only, ~1.5 GB)…"})
            self._download_once("Finding hands", lambda: snapshot_download(FLORENCE_REPO))

    def foot_boxes(self, image):
        """🦶 The feet in a picture (Florence-2 phrase grounding, "foot", then "feet" or "shoe" if none), biggest first."""
        for word in ("foot", "feet", "shoe"):
            boxes = self.hand_boxes(image, word)
            if boxes:
                return boxes
        return []

    def hand_boxes(self, image, word="hand"):
        """🖐 The hands in a picture (Florence-2 finds "hands", MIT), as boxes, biggest first."""
        self._florence_ready()
        if 0 < total_ram_gb() < 16:
            self.unload()  # Florence-2 and an image model don't fit together on small Macs
        if self.interrogator is None:
            from postprocess.interrogate import Interrogator
            self.interrogator = Interrogator(self.device(), emit=self.emit)
        # (phrase grounding, a box per hand: the outline search found "hands" as one region and gave no boxes, so
        # 🔍 Find hands found none)
        _polys, boxes = self.interrogator.find_words(image, word, boxes_only=True)
        area = image.width * image.height
        boxes = [tuple(float(v) for v in b) for b in (boxes or []) if (b[2] - b[0]) >= 12 and (b[3] - b[1]) >= 12
                 and (b[2] - b[0]) * (b[3] - b[1]) < area * 0.25]  # (not a whole person or the whole picture)
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes

    @staticmethod
    def _fix_words(what, box, region, prompt):
        """✏️ What an edit model (Klein) is told for one hand or face: where it is in the crop (a hand at the picture's
        edge isn't in the middle of its crop, and "the hand in the middle" then fixed nothing, or the wrong thing),
        and to keep the photo's look."""
        left, top, right, bottom = region
        fx = ((box[0] + box[2]) / 2 - left) / max(1, right - left)
        fy = ((box[1] + box[3]) / 2 - top) / max(1, bottom - top)
        v = "upper " if fy < 0.36 else "lower " if fy > 0.64 else ""
        h = "left" if fx < 0.36 else "right" if fx > 0.64 else ""
        where = f"in the {v}{h} part of the picture".replace("  ", " ") if (v or h) else "in the middle of the picture"
        where = where.replace("upper  part", "upper part").replace("lower  part", "lower part")
        if what == "hand":
            return (f"Fix the hand {where}: redraw it as a realistic, anatomically correct human hand with five clearly "
                    f"separated fingers, in the same pose and place ({prompt}). Same skin tone, same light, same photo "
                    "style, grain and sharpness. Keep everything else in the picture exactly as it is.")
        if what == "foot":
            return (f"Fix the foot {where}: redraw it as a realistic, anatomically correct human foot (and its shoe, if it "
                    f"wears one): one foot at the end of one leg, a clear heel, arch and ankle, five separate toes when it's "
                    f"bare, in the same pose and place ({prompt}). Same skin tone, same light, same style, grain and "
                    "sharpness. Keep everything else in the picture exactly as it is.")
        if what == "limbs":
            return (f"Fix the arms and legs {where}: redraw them with correct anatomy. Every arm and leg is separate and "
                    f"joined to the right body at the shoulder or hip, no fused, merged, extra or missing limbs, the right "
                    f"number of hands and feet, in the same pose ({prompt}). Same skin, clothes, light and style. Keep "
                    "everything else in the picture exactly as it is.")
        return f"Fix the {what} {where}: {prompt}. Keep everything else exactly as it is."

    def face_redraw(self, args):
        """🎭 Face detail with a newer model (Chain → Face detail on Z-Image, ERNIE, FLUX…): each face is cut out
        larger with the picture around it, redrawn lightly (strength, ~30%) by a fast-engine model that starts from a
        picture, matched to the original's colours, and blended back with a soft oval (crop and stitch, like
        ComfyUI's FaceDetailer / Inpaint Crop & Stitch). The rest of the picture is never touched."""
        import numpy as np  # noqa: F401
        import color_match
        import detailer
        import mlx_engine
        from PIL import Image
        src, image = self._source_picture(args)
        image, alpha = split_alpha(image)
        image = image.convert("RGB")
        spec = all_models().get(args.get("model") or self.DETAIL_MODEL)
        target = args.get("target") if args.get("target") in BODY_PARTS else "faces"
        body = target in BODY_PARTS  # 🖐 hands, 🦶 feet, 🦵 limbs (a box you draw): a part redrawn with room around it
        hands = target == "hands"
        what, title = BODY_PARTS.get(target, ("face", "🎭 Face detail"))
        ok_family = self.FACE_REDRAW_FAMILIES + (("flux2", "flux3") if body else ())
        if spec is None or spec.get("engine") != "mlx" or spec.get("family") not in ok_family:
            raise UserError("This needs Z-Image Turbo, ERNIE, FLUX.1, Qwen-Image or Krea 2 (fast engine)"
                            + (", or FLUX.2 / FLUX 3 Klein" if body else ", or an SD 1.5 / SDXL model") + ".")
        change = max(0.1, min(0.8, float(args.get("strength") or (0.5 if body else 0.3))))
        seed = int(args.get("seed") if args.get("seed") not in (None, "", -1) else random.randint(0, 2**31 - 1))
        picked = args.get("boxes")  # 🖐 the hands (feet, limbs) you picked or drew (0..1 of the picture): no finding
        if body and picked:
            W, H = image.size
            boxes = [(float(b[0]) * W, float(b[1]) * H, float(b[2]) * W, float(b[3]) * H) for b in picked[:6]
                     if len(b) == 4 and b[2] > b[0] and b[3] > b[1]]
        elif target == "limbs":
            raise UserError("🦵 Fix limbs: draw a box round the fused or extra arms or legs first (✚ Draw a box).")
        elif body:
            self.emit({"type": "status", "msg": f"{title}: finding the {'feet' if target == 'feet' else 'hands'} (Florence-2)…"})
            boxes = (self.foot_boxes(image) if target == "feet" else self.hand_boxes(image))[:6]
        else:
            if self.face_finder is None:
                self.emit({"type": "status", "msg": "Loading the face finder (first time ~100 MB)…"})
                self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
            boxes = self.face_finder.find(image)[:6]
        if not boxes:
            self.emit({"type": "status", "msg": f"{title}: no {'feet' if what == 'foot' else what} found, the picture goes on as it was."})
            return {"path": src["path"], "id": src.get("id")}
        words = (args.get("prompt") or "").strip()
        if hands:  # (a rectangle with room around it, so a bad hand can be drawn again properly: tight masks keep its shape)
            # (Image to image's prompt box starts with this already: then it isn't added twice)
            prompt = words if "hand" in words.lower() else ", ".join(x for x in (words, "a natural, well-formed human hand with five fingers, correct anatomy, "
                                           "detailed, same skin tone, same light and colours") if x)
        elif target == "feet":
            prompt = words if re.search(r"\b(foot|feet|toe)", words.lower()) else ", ".join(x for x in (words, "a natural, well-formed human foot, correct anatomy, a clear heel, arch and ankle, "
                                           "five separate toes, detailed, same skin tone, same light and colours") if x)
        elif target == "limbs":
            prompt = words if re.search(r"\b(arm|leg|limb)", words.lower()) else ", ".join(x for x in (words, "correct human anatomy, separate arms and legs each joined to the body, "
                                           "the right number of hands and feet, same pose, same light and colours") if x)
        else:
            prompt = ", ".join(x for x in (words, "a detailed close-up of a face, natural skin texture, sharp eyes, "
                                           "same person, same expression, same light and colours") if x)
        # ✏️ an edit model is told what to fix instead: Klein, FLUX 3, and (🖐 🦶 🦵) Qwen-Image 2.1 Edit, the newer
        # models that understand "five separate toes" or "no fused legs" far better than a light redraw does
        edit = spec.get("family") in ("flux2", "flux3") or (body and spec.get("family") == "qwen21")
        work = 768 if 0 < total_ram_gb() < 12 else 1024
        if target == "limbs":
            work = 768 if 0 < total_ram_gb() < 12 else 1024  # (arms and legs: a bigger part of the picture)
        elif body and edit:
            # 🖐 a hand doesn't need a big square (a 150 px hand is already enlarged at 576): ~45 % fewer pixels pays
            # for Klein's 6 steps, so a hand on an 8 GB Mac takes less time than before, not more (9B: ~8 → ~4 min)
            work = HAND_WORK_SMALL if 0 < total_ram_gb() < 12 else 768
        started = time.time()
        # 🖐 a correct hand shape to follow (hand_shape: a skeleton found in each hand, drawn as a depth map), for
        # Z-Image (its Union ControlNet, depth) and Klein (a second picture); other models redraw as before
        maps, union = [None] * len(boxes), None
        if hands and args.get("hand_shape") is True and (edit or spec.get("family") == "zimage"):  # (opt-in: on real
            # photos the hand finder can be sure of a wrong pose, and the hand was redrawn to it)
            self.emit({"type": "status", "msg": "🖐 Fix hands: finding each hand's fingers…"})
            maps = self._hand_maps(image, boxes, work)
            if any(m is not None for m in maps) and not edit:
                union = self._zunion_file()
                if union is None:
                    maps = [None] * len(boxes)
            shaped = sum(m is not None for m in maps)
            self.emit({"type": "status", "msg": f"🖐 Fix hands: {shaped} of {len(boxes)} hand(s) get a correct hand shape to follow"
                                               + ("" if shaped == len(boxes) else " (the others are redrawn as before)")})
        self._mlx_load(spec, [], **({"variant": "edit"} if edit else {}))
        self.loaded_key = None
        self.family = spec["family"]
        steps = int(spec["defaults"]["steps"])
        if body and edit and spec["family"] == "flux2":
            # 🖐 FLUX.2 Klein draws hands better past its 4 steps (fingers separate, fewer melted hands): 6 for the
            # hand's small crop only, so it's ~1.5× that crop's time, not the whole picture's
            steps = max(steps, HAND_STEPS_KLEIN)
        tmp = paths.HOME / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        tin, tout = tmp / f"{what}_in_{os.getpid()}.png", tmp / f"{what}_out_{os.getpid()}.png"
        tmap = tmp / f"{what}_shape_{os.getpid()}.png"
        out = image
        try:
            for i, box in enumerate(boxes):
                self.wait_if_paused()
                if self.cancel_event.is_set():
                    raise Cancelled()
                self.emit({"type": "status", "msg": f"{title}: {'part' if what == 'limbs' else what} {i + 1} of {len(boxes)} ({spec['label'].split(' · ')[0]})…"})
                if body:
                    crop, region, mask = detailer.box_crop(out, box, padding=1.6 if what == "limbs" else 2.5, work=work)
                else:
                    crop, region, mask = detailer.face_crop(out, box, padding=1.8, work=work, hair=True)
                crop.save(tin)

                def on_event(ev, _i=i):
                    if ev.get("type") == "progress":
                        self.emit({"type": "progress", "image": _i + 1, "images": len(boxes), "step": ev["step"],
                                   "steps": ev["steps"]})

                req = {"cmd": "generate", "prompt": prompt, "negative_prompt": None, "width": work, "height": work,
                       "steps": steps, "cfg": float(spec["defaults"].get("cfg") or 1.0), "seed": seed + i,
                       "out": str(tout), "preview": False}
                hmap = maps[i] if hands else None
                if hmap is not None and edit:  # 🖐 Klein: the correct hand drawn in its own skin colour on the crop
                    import hand_shape
                    sil = hmap.info.get("silhouette") or hmap.convert("L").point(lambda v: 255 if v > 8 else 0)
                    hand_shape.skin_guide(crop, hmap, sil, hand_shape.box_in_crop(box, region, work),
                                          side=min(512, work)).save(tmap)
                elif hmap is not None:
                    hmap.save(tmap)
                if edit:  # ✏️ Klein: "fix the hand", the crop as the picture it edits
                    req.update(prompt=self._fix_words(what, box, region, prompt), image_paths=[str(tin)],
                               **({"cfg": 1.0} if spec.get("family") in ("flux2", "flux3") else {}))
                    if hmap is not None:  # 🖐 picture 2: the same photo with the hand's correct shape roughly painted
                        # in its own skin colour (smaller, so each step is quicker)
                        req.update(prompt=req["prompt"] + " Picture 2 is the same photo with the correct hand roughly "
                                   "painted in: give the hand in picture 1 that pose, outline and five fingers, as a real, "
                                   "detailed hand with the skin colour, light and grain of the photo (not flat or painted).",
                                   image_paths=[str(tin), str(tmap)])
                elif union:  # 🖐 Z-Image follows the hand-shape map (Union ControlNet, depth); a hand with no map
                    # goes through the same model with the control off
                    req = {"cmd": "control_generate", "kind": "zimage_depth", "cn_file": union, "cn_config": self.ZTILE_CONFIG,
                           "quantize": 4, "image": str(tin), "prompt": prompt, "width": work, "height": work, "steps": 8,
                           "scale": 0.75 if hmap is not None else 0.0, "seed": seed + i, "out": str(tout),
                           "control_image": str(tmap if hmap is not None else tin),
                           # (more of the hand redrawn than without a shape: the map keeps it in place)
                           "image_strength": round(1.0 - min(0.85, change + 0.3), 3), "low_ram": 0 < total_ram_gb() < 16}
                else:  # (a hand redrawn at half strength keeps the bad hand's outline under the new one: ghost fingers)
                    req.update(init_image=str(tin), image_strength=1.0 - (min(0.8, change + 0.15) if body else change))
                self.mlx.request(req, on_event=on_event)
                new = Image.open(tout).convert("RGB").resize(crop.size, Image.LANCZOS)
                if body:  # (the colour cast put right from what wasn't redrawn: keep_tones painted the old picture's
                    # local colours onto the new fingers, a finger over a dark jacket came out grey and dirty)
                    new = color_match.match_around(new, crop, mask)
                else:
                    new = color_match.keep_tones(new, crop)
                out = detailer.paste_back(out, new, region, mask)
        except mlx_engine.CancelledError:
            raise Cancelled()
        except mlx_engine.EngineError as e:
            raise UserError(str(e))
        finally:
            for f in (tin, tout, tmap):
                try:
                    f.unlink()
                except OSError:
                    pass
        if alpha is not None:
            out = out.convert("RGBA")
            out.putalpha(alpha)
        settings = dict(src.get("settings") or {}) if isinstance(src, dict) else {}
        settings.update(model=spec.get("id") or args.get("model") or self.DETAIL_MODEL, prompt=prompt, width=out.width,
                        height=out.height, steps=steps, seed=seed, engine="mlx",
                        **{({"hands": "hand_fix", "feet": "foot_fix", "limbs": "limb_fix"}).get(target, "face_detail"):
                           {"found": len(boxes), (target if body else "faces"): len(boxes),
                            "strength": change, "model": args.get("model") or self.DETAIL_MODEL,
                            **({"shaped": sum(m is not None for m in maps)} if hands else {})}},
                        seconds=round(time.time() - started, 1))
        path = self._save(out, settings, suffix=target)
        record = self.library.add_image(path, settings, parent_id=src.get("id") if isinstance(src, dict) else None, kind="faces")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        record = self._content_check(record, out)
        self.emit({"type": "image", "record": record})
        return record

    # ------------------------------------------------------------ 🌾 Steppe: 2× / 4× bigger in one step
    # 🧱 Z-Image Fun Tile ControlNet 2.1, the lite one (3 control blocks, 1.9 GB; Apache-2.0): its layout from VideoX-Fun's
    # config/z_image/z_image_control_2.1_lite.yaml
    ZTILE_REPO = "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1"
    ZTILE_FILE = "Z-Image-Turbo-Fun-Controlnet-Tile-2.1-lite-2601-8steps.safetensors"
    ZTILE_GB = 1.9
    ZTILE_CONFIG = {"control_layers_places": [0, 10, 20], "control_refiner_layers_places": [0, 1], "control_in_dim": 33,
                    "add_control_noise_refiner": "control_noise_refiner"}

    FLUXUP_MODEL = "flux_dev_mlx_q8"
    FLUXUP_REPO = "jasperai/Flux.1-dev-Controlnet-Upscaler"  # FLUX.1 [dev] Non-Commercial licence

    @staticmethod
    def _download_once(what, fetch):
        """A one-time download from Hugging Face: the app stays offline otherwise, so it's let online for this (unless
        Strict offline is on, Settings → Privacy) and put back as it was."""
        import net
        if net.strict:
            raise UserError(f"{what} needs a one-time download, and Strict offline mode is on (Settings → Privacy).")
        was = net.is_online()
        net.set_online(True)
        try:
            return fetch()
        finally:
            net.set_online(was)

    def _fluxup_files(self):
        from huggingface_hub import snapshot_download
        try:
            return snapshot_download(self.FLUXUP_REPO, local_files_only=True)
        except Exception:  # noqa: BLE001
            self.emit({"type": "status", "msg": "Downloading the FLUX.1 upscaler ControlNet (first time only, ~3.6 GB)…"})
            return self._download_once("The FLUX.1 upscaler", lambda: snapshot_download(self.FLUXUP_REPO))

    def _ztile_file(self):
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        hit = try_to_load_from_cache(self.ZTILE_REPO, self.ZTILE_FILE)
        if isinstance(hit, str):
            return hit
        self.emit({"type": "status", "msg": f"Downloading Z-Image's Tile ControlNet (first time only, ~{self.ZTILE_GB:.1f} GB)…"})
        return self._download_once("Z-Image Tile", lambda: hf_hub_download(self.ZTILE_REPO, self.ZTILE_FILE))

    # 🖐 Fix hands → follow a correct hand shape: Z-Image's Union ControlNet 2.1, the lite one (the same 5-layer
    # layout as the Tile lite: ZTILE_CONFIG; depth among its controls; Apache-2.0)
    ZUNION_FILE = "Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2601-8steps.safetensors"

    def _zunion_file(self):
        """Z-Image's Union ControlNet (lite) for 🖐 hand shapes, downloaded once; None if it can't be had (then the hand
        is redrawn as before, without the shape)."""
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        hit = try_to_load_from_cache(self.ZTILE_REPO, self.ZUNION_FILE)
        if isinstance(hit, str):
            return hit
        self.emit({"type": "status", "msg": f"Downloading Z-Image's Union ControlNet for hand shapes (first time only, ~{self.ZTILE_GB:.1f} GB)…"})
        try:
            return self._download_once("Z-Image Union", lambda: hf_hub_download(self.ZTILE_REPO, self.ZUNION_FILE))
        except UserError:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"[hands] Z-Image Union ControlNet not available: {e}", file=sys.stderr, flush=True)
            return None

    def _hand_pose(self):
        """🖐 The hand keypoint finder (hand_shape.HandPose; ~55 MB from Hugging Face, Apache-2.0), loaded once."""
        if getattr(self, "hand_pose", None) is None:
            import hand_shape
            from huggingface_hub import hf_hub_download, try_to_load_from_cache
            hit = try_to_load_from_cache(hand_shape.REPO, hand_shape.FILE)
            if not isinstance(hit, str):
                self.emit({"type": "status", "msg": f"Downloading the hand finder (first time only, ~{hand_shape.SIZE_MB} MB)…"})
                hit = self._download_once("The hand finder", lambda: hf_hub_download(hand_shape.REPO, hand_shape.FILE))
            self.hand_pose = hand_shape.HandPose(hit)
        return self.hand_pose

    def _hand_maps(self, image, boxes, work):
        """🖐 For each hand box: (its square crop region, the hand-shape depth map at work × work) or None where no
        hand skeleton was found. The crop is detailer.box_crop's, so the map lines up with what's redrawn."""
        import detailer
        import hand_shape
        import numpy as np
        try:
            finder = self._hand_pose()
        except UserError:
            raise
        except Exception as e:  # noqa: BLE001  (no finder: the hands are redrawn as before)
            print(f"[hands] no hand finder: {e}", file=sys.stderr, flush=True)
            return [None] * len(boxes)
        rgb = np.asarray(image.convert("RGB"))
        out = []
        for box in boxes:
            try:
                pts, scores = finder.keypoints(rgb, box)
            except Exception as e:  # noqa: BLE001
                print(f"[hands] keypoints failed: {e}", file=sys.stderr, flush=True)
                out.append(None)
                continue
            if not hand_shape.usable(pts, scores, box) or not hand_shape.confident(scores):
                out.append(None)
                continue
            _c, region, _m = detailer.box_crop(image, box, padding=2.5, work=work)
            depth, sil = hand_shape.render(hand_shape.to_crop(pts, region, work), work)
            depth.info["silhouette"] = sil  # (🖐 Klein's skin-coloured guide needs the hand's outline too)
            out.append(depth)
        return out

    STEPPE_REPO = "TensorForger/Steppe-Flux.2"
    STEPPE_FILE = "steppe_flux_2_200M_1step.safetensors"
    STEPPE_GB = 0.45

    def _steppe_vae(self):
        """A FLUX.2 Klein / FLUX 3 model on this Mac: Steppe borrows its picture decoder (the FLUX.2 VAE)."""
        found = []
        for mid, sp in all_models().items():
            if sp.get("family") in ("flux2", "flux3") and sp.get("mlx_repo") and not sp.get("mlx_class"):
                try:
                    if self.spec_cached(sp):
                        found.append(sp)
                except Exception:  # noqa: BLE001
                    pass
        found.sort(key=lambda sp: sp.get("download_gb") or 99)  # the smallest folder to read the VAE from
        return found[0] if found else None

    def fit_size(self, model_id, kind, width, height, args):
        """📐 (w, h) to draw at (half the size; Steppe doubles it), or None to draw at the size asked. kind: "generate"
        (FLUX.2 Klein / FLUX 3), "edit_words", "moss" (learned per model from the ⏱ timings, else by memory)."""
        import memory
        if args.get("fit_memory", True) is False:
            return None
        fit = memory.fits_px(model_id, "generate" if kind == "moss" else kind, defaults=kind)
        if width * height <= fit:
            return None
        if kind == "moss":  # (MOSS-Image has its own decoder: Steppe only needs to be on the Mac, or downloadable)
            try:
                from huggingface_hub import try_to_load_from_cache
                import net
                if not (isinstance(try_to_load_from_cache(self.STEPPE_REPO, self.STEPPE_FILE), str) or net.is_online()):
                    return None
            except Exception:  # noqa: BLE001
                return None
        elif not self._steppe_available():
            return None
        return max(256, round(width / 32) * 16), max(256, round(height / 32) * 16)

    def _steppe_available(self):
        """Steppe is on this Mac (or can be downloaded now) and a FLUX.2 decoder is here for it."""
        try:
            from huggingface_hub import try_to_load_from_cache
            import net
            have = isinstance(try_to_load_from_cache(self.STEPPE_REPO, self.STEPPE_FILE), str)
            return (have or net.is_online()) and self._steppe_vae() is not None
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def steppe_limit_px(ram=None):
        """The largest picture (pixels) Steppe makes on this Mac: its decoder and the step at the new size must fit."""
        ram = total_ram_gb() if ram is None else ram
        return 4_200_000 if 0 < ram < 12 else (9_500_000 if ram < 24 else 16_800_000)

    def steppe_upscale(self, args, image=None, record_src=None, on_event=None):
        """🌾 Steppe (TensorForger, MIT): the picture 2× (or 4×) bigger, made in the FLUX.2 VAE's latent space by a small
        generative model on the fast engine, in seconds. args: image_id / path (or image=), scale 2 or 4, sharpness."""
        import mlx_engine
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        from PIL import Image
        if image is None:
            record_src, image = self._source_picture(args)
        image, alpha = split_alpha(image)  # a cut-out stays a cut-out
        vae_spec = self._steppe_vae()
        if vae_spec is None:
            raise UserError("🌾 Steppe borrows the picture decoder of FLUX.2 Klein or FLUX 3 Klein: get one of them in "
                            "Models first (it isn't used for anything else here).")
        times = 2 if int(float(args.get("scale") or 2)) >= 4 else 1
        limit = self.steppe_limit_px()
        w, h = image.size
        while times > 1 and w * h * 4 ** times > limit:
            times -= 1
        if w * h * 4 > limit:
            # 🌾 too big to double here: made as big as this Mac can (the picture taken down to what doubles, then
            # doubled), so a 816 × 1376 picture still comes out about 1.7× bigger on an 8 GB Mac, not an error
            if w * h * 1.2 >= limit:
                side = int(limit ** 0.5)
                raise UserError(f"That picture is already as big as 🌾 Steppe makes on this Mac (about {side} × {side} px).")
            f = (limit / 4 / (w * h)) ** 0.5
            nw, nh = max(64, int(w * f) // 16 * 16), max(64, int(h * f) // 16 * 16)
            image = image.resize((nw, nh), Image.LANCZOS)
            if alpha is not None:
                alpha = alpha.resize((nw, nh), Image.LANCZOS)
            self.emit({"type": "status", "msg": f"🌾 {w}×{h} is too big to double on this Mac: making it {nw * 2}×{nh * 2} "
                                                f"(as big as fits, {nw * 2 / w:.1f}×)"})
            w, h = nw, nh
        weights = try_to_load_from_cache(self.STEPPE_REPO, self.STEPPE_FILE)
        if not isinstance(weights, str):
            self.emit({"type": "status", "msg": f"Downloading Steppe (first time only, ~{self.STEPPE_GB:.1f} GB)…"})
            weights = self._download_once("Steppe", lambda: hf_hub_download(self.STEPPE_REPO, self.STEPPE_FILE))
        if self.pipe is not None or self.enhancer is not None:
            self.unload(keep_mlx=True)  # one big thing in memory at a time
        if self.sdxl_mlx is not None:
            self.sdxl_mlx.stop()
        if self.mlx is None:
            self.mlx = mlx_engine.MlxEngine(self.emit, self.cancel_event, self.pause_event)
        self.mlx.install()
        tmp = paths.HOME / "tmp" / f"steppe_in_{os.getpid()}.png"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        image.save(tmp)
        out_tmp = tmp.with_name(f"steppe_out_{os.getpid()}.png")
        seed = int(args.get("seed") or 0)
        started = time.time()
        self.mlx.request({"cmd": "steppe", "image": str(tmp), "out": str(out_tmp), "times": times, "file": weights,
                          "hff": max(0.0, min(1.0, float(args.get("sharpness", 0.9)))), "seed": seed,
                          "vae_repo": vae_spec["mlx_repo"], "vae_family": vae_spec["family"],
                          "vae_revision": vae_spec.get("mlx_revision")},
                         on_event=on_event or self.emit)
        out = Image.open(out_tmp)
        out.load()
        for f in (tmp, out_tmp):
            try:
                f.unlink()
            except OSError:
                pass
        if args.get("_return_image"):
            return out
        out = put_alpha(out, alpha)
        settings = {"model": "steppe", "width": out.width, "height": out.height, "seed": seed,
                    "steppe": {"scale": 2 ** times, "sharpness": args.get("sharpness", 0.9)},
                    "seconds": round(time.time() - started, 1)}
        path = self._save(out, settings, suffix="steppe")
        record = self.library.add_image(path, settings, parent_id=record_src.get("id") if isinstance(record_src, dict) else None,
                                        kind="enhanced")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        record = self._content_check(record, out)
        self.emit({"type": "image", "record": record})
        return record

    def tiled_upscale(self, args):
        """🧩 Tiled upscale (MultiDiffusion): enlarge a picture and let the Create model (SD 1.5 / SDXL) redraw it
        lightly, tile by tile, adding real detail. Saved as a new picture."""
        import tiled
        src, image = self._source_picture(args)
        image, alpha = split_alpha(image)  # a cut-out stays a cut-out
        model_id = args.get("model")
        spec = all_models().get(model_id) or {}
        family = spec.get("family")
        if family not in ("sd15", "sdxl") or spec.get("engine") == "mlx" or spec.get("inpaint"):
            raise UserError("Tiled upscale uses an SD 1.5 or SDXL model: pick one in Create first.")
        scale = max(1.25, min(4.0, float(args.get("scale") or 2)))
        limit = 4096 if total_ram_gb() >= 16 else 3072
        if max(image.size) * scale > limit:
            scale = limit / max(image.size)
            if scale < 1.05:
                raise UserError(f"That picture is already about as big as this Mac can upscale ({limit} px).")
        self.load(model_id)
        pipe = self.pipe
        _set_seamless(pipe, False)
        tile_px = 1024 if family == "sdxl" else 512
        self._tune_for_size(pipe, tile_px, tile_px)  # attention slicing on small Macs (without it: 10× slower)
        sampler = args.get("sampler")
        if sampler:
            try:
                import samplers
                pipe.scheduler = samplers.build_scheduler(family, sampler, pipe.scheduler.config)
            except Exception:
                pass
        steps = int(args.get("steps") or 20)
        strength = max(0.1, min(0.6, float(args.get("strength") or 0.3)))
        cfg = float(args.get("cfg") or (6.0 if family == "sdxl" else 7.0))
        seed = int(args.get("seed") if args.get("seed") not in (None, "", -1) else random.randint(0, 2**31 - 1))
        # A detail prompt, not the picture's scene: each tile only sees part of the picture, and a scene prompt makes
        # every tile draw the whole scene again (extra faces and people). Your words are added for texture / style.
        extra = (args.get("prompt") or "").strip()
        prompt = ", ".join(x for x in (extra, "highly detailed, sharp focus, fine texture, high quality") if x)
        negative = args.get("negative_prompt") or "blurry, lowres, artifacts, extra faces, extra people, duplicate, watermark, text"
        started = time.time()

        def on_step(i, total):
            self.wait_if_paused()
            if self.cancel_event.is_set():
                raise Cancelled()
            self.emit({"type": "progress", "image": 1, "images": 1, "step": i + 1, "steps": total})

        out = tiled.upscale(pipe, family, image, prompt, negative, scale=scale, strength=strength, steps=steps, cfg=cfg,
                            seed=seed, on_step=on_step, emit=self.emit)
        out = put_alpha(out, alpha)
        settings = {"model": model_id, "prompt": prompt, "negative_prompt": negative, "width": out.width,
                    "height": out.height, "steps": steps, "cfg": cfg, "seed": seed, "strength": strength,
                    "tiled_upscale": {"scale": round(scale, 2)}, "seconds": round(time.time() - started, 1)}
        path = self._save(out, settings, suffix="tiled")
        record = self.library.add_image(path, settings, parent_id=src.get("id") if isinstance(src, dict) else None, kind="tiled")
        record["thumb"] = str(thumbs.make(record["id"], path, out) or "") or None
        record = self._content_check(record, out)
        self.emit({"type": "image", "record": record})
        self.release_memory()
        return record

    def faceswap(self, args):
        """🔁 Face swap: the face from args["face"] onto the person (or people) in the picture (init_image / image_id).
        Only for faces you have permission to use; results that the picture checker finds explicit aren't saved."""
        import detailer
        import faceswap as fsw
        if not args.get("consent"):
            raise UserError("Tick “I have permission to use this face” first.")
        _, target = self._source_picture({"image_id": args.get("image_id"), "path": args.get("init_image") or args.get("path")})
        target = target.convert("RGB")

        def photos(face, more):  # the face photo, and more photos of the same person for a steadier likeness
            pic = self._source_picture({"path": face}, "face picture")[1].convert("RGB")
            extra = []
            for p in (more or [])[:4]:
                try:
                    extra.append(self._source_picture({"path": p}, "face picture")[1].convert("RGB"))
                except UserError:
                    pass
            return pic, extra

        # 👥 a different face for each person: [{which ("left:N" / [indexes] / "biggest"), face, more: [...]}], one swap
        # after another on the same picture, each with its own photos
        people = [p for p in (args.get("people") or []) if isinstance(p, dict) and p.get("face")]
        if people:
            jobs = [(photos(p["face"], p.get("more")), p.get("which") or "all") for p in people[:8]]
        else:
            jobs = [(photos(args.get("face"), args.get("more_faces")), args.get("which") or "all")]
        marks = args.get("marks") or None  # faces marked by hand, in the picture's own pixels
        boxes = list(args.get("mark_boxes") or [])  # ▭ the boxes dragged over faces (None for a face clicked by hand)
        if max(target.size) > 3072:  # very big photos: work on a copy that fits memory
            s = 3072 / max(target.size)
            target = target.resize((int(target.width * s), int(target.height * s)))
            if marks:
                marks = [[[x * s, y * s] for x, y in m] for m in marks]
            boxes = [[v * s for v in b] if b else None for b in boxes]
        model = fsw.model_of(args.get("swapper"))  # ★ HyperSwap 1c (default), AlphaFace, GhostFace v1-v3 or inswapper
        self._swapper_ready(model)
        refined = 0
        if marks and any(boxes):  # ▭ a boxed face: the face finder, looking only there, places its eyes, nose and mouth
            marks = [list(m) for m in marks]
            for i, b in enumerate(boxes[:len(marks)]):
                if b and not (args.get("mark_moved") or [False] * len(marks))[i]:
                    got = fsw.refine_in_box(self.face_finder.net, target, b)
                    if got:
                        marks[i] = got
                        refined += 1
        started = time.time()
        image, n, photos_used = target, 0, []
        for k, ((face_pic, extra), which) in enumerate(jobs):
            if len(jobs) > 1:
                self.emit({"type": "status", "msg": f"Face swap: person {k + 1} of {len(jobs)}…"})
            try:
                image, got = self.face_swapper.swap(face_pic, image, which=which,
                                                    source_index=args.get("face_index") or 0, boost=args.get("boost") or 1,
                                                    extra_faces=extra, marks=marks if len(jobs) == 1 else None,
                                                    occlusion=fsw.occlusion_mode(args.get("occlusion")), region=bool(args.get("region")),
                                                    strength=max(0.0, min(1.0, float(args.get("strength", 0.5)))),
                                                    expression=max(0.0, min(1.0, float(args.get("expression") or 0))),
                                                    by_place=bool(args.get("by_place")),
                                                    amount=max(0.0, min(1.0, float(args.get("amount", 1.0)))))
            except ValueError as e:
                msg = str(e)
                if len(jobs) > 1:
                    msg = f"person {k + 1}: {msg}"
                raise UserError(msg[:1].upper() + msg[1:] + ".")
            n += got
            photos_used.append(getattr(self.face_swapper, "photos_used", 1))
        if args.get("by_place") and not n:  # 🙂 Original face back: no face of the original where a face is now
            raise UserError("Original face back: none of the faces in the picture is where a face was in the original "
                            "(the edit moved or re-framed the people). Use 🔁 Face swap with an AI swapper instead, or ✏️ Edit "
                            "in PhotoCraft with the original")
        info = {"faces": n, **({"people": len(jobs)} if len(jobs) > 1 else {}), "boost": int(args.get("boost") or 1), "licence": self.face_swapper.licence,
                "swapper": self.face_swapper.label,
                "likeness_photos": photos_used[0] if len(photos_used) == 1 else photos_used, "marked_by_hand": bool(marks), **({"boxed_faces_found": refined} if refined else {}),
                **{k: args[k] for k in ("occlusion", "region", "strength", "expression", "by_place", "amount") if args.get(k) not in (None, False, 0)}}
        if getattr(self.face_swapper, "skipped", None):
            info["skipped"] = list(self.face_swapper.skipped)
        if args.get("restore", True):  # tidy the new face (CodeFormer, blended so skin texture survives)
            image, finfo = self._restore_faces(image, {"face_model": args.get("face_model") or "codeformer",
                                                       "face_strength": args.get("face_strength", 0.6),
                                                       "face_fidelity": args.get("face_fidelity", 0.7)})
            info["restore"] = finfo
        score = self._swap_safeguard(image, "Face swap")
        settings = {"prompt": "face swap", "model": fsw.MODEL_FILES.get(model, "inswapper_128"),
                    "width": image.width, "height": image.height,
                    "seed": 0, "faceswap": info, "seconds": round(time.time() - started, 1),
                    "licence": self.face_swapper.licence}
        src_id = args.get("image_id")
        path = self._save(image, settings, suffix="faceswap")
        record = self.library.add_image(path, settings, parent_id=int(src_id) if src_id is not None else None, kind="faceswap")
        self.library.set_nsfw_score(record["id"], score)
        record["thumb"] = str(thumbs.make(record["id"], path, image) or "") or None
        self.emit({"type": "image", "record": record})
        return record

    def _swapper_ready(self, model):
        """🔁 The face swap model `model` loaded (downloaded the first time), with the face finder."""
        import detailer
        import faceswap as fsw
        if self.face_swapper is None or getattr(self.face_swapper, "model", "inswapper") != model:
            if self.face_finder is None:
                self.emit({"type": "status", "msg": "Preparing the face finder…"})
                self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
            self.face_swapper = None
            try:
                self.face_swapper = fsw.FaceSwapper(self.face_finder.net, emit=self.emit, model=model)
            except Exception as e:  # noqa: BLE001
                if fsw.is_cached(model):
                    raise
                mb = fsw.download_mb(model)
                if "429" in str(e) or "Too Many Requests" in str(e):
                    raise UserError(f"Hugging Face is limiting downloads right now (too many requests: “429”), so "
                                    f"{fsw.MODELS[model]['label']} couldn't be downloaded yet. Wait a few minutes and try again"
                                    + ("" if os.environ.get("HF_TOKEN") else ", or save a free Hugging Face access token in Settings → Models")
                                    + ". Your internet is fine.") from e
                raise UserError(f"Couldn't download the face swap model {fsw.MODELS[model]['label']}"
                                + (f" (~{mb} MB)" if mb else "") + f": check the internet connection, or pick another model. ({e})")

    def faceswap_files(self, args):
        """🔁 Face swap on many files at once: args["files"] (pictures and videos, up to 50), the face photo
        (args["face"], args["more_faces"]) and Face swap's settings. Pictures go through faceswap() one by one; each
        video is swapped frame by frame with its sound kept (faceswap_video.py). A file that fails is skipped and said
        so. -> the last thing saved."""
        import faceswap as fsw
        import faceswap_video as fv
        if not args.get("consent"):
            raise UserError("Tick “I have permission to use this face” first.")
        if not args.get("face"):
            raise UserError("Add the photo of the face to use.")
        pics, vids, skipped = fv.sort_files(args.get("files") or [])
        if not pics and not vids:
            raise UserError("Add the pictures or videos to change (MP4 or MOV videos; JPG, PNG, HEIC or WebP pictures).")
        which = args.get("which") if args.get("which") in ("all", "biggest") else "all"
        base = {k: v for k, v in args.items() if k not in ("files", "image_id", "path", "marks", "mark_boxes", "mark_moved", "people")}
        total, last, done, failed = len(pics) + len(vids), None, 0, []
        for i, path in enumerate(pics):
            if self.cancel_event.is_set():
                raise Cancelled()
            self.emit({"type": "status", "msg": f"Face swap: picture {i + 1} of {len(pics)} ({Path(path).name})…"})
            try:
                last = self.faceswap({**base, "init_image": path, "which": which})
                done += 1
            except UserError as e:
                failed.append(f"{Path(path).name}: {e}")
        for k, path in enumerate(vids):
            if self.cancel_event.is_set():
                raise Cancelled()
            try:
                last = self._faceswap_video(path, base, which, k + 1, len(vids))
                self.emit({"type": "image", "record": last})
                done += 1
            except (UserError, fv.VideoSwapError) as e:
                failed.append(f"{Path(path).name}: {e}")
        if not done:
            raise UserError("Nothing was swapped. " + " · ".join(failed[:4]))
        note = f"Face swap: {done} of {total} done"
        if failed:
            note += f"; skipped {len(failed)}: " + " · ".join(failed[:3])
        if skipped:
            note += f"; {len(skipped)} file(s) left out (not a picture or video, or over {fv.MAX_FILES})"
        self.emit({"type": "status", "msg": note})
        return last

    def _faceswap_video(self, path, args, which, n, of):
        """🎞 One video: every frame swapped (the face worked out once), tidied if asked, checked every few seconds,
        its sound kept beside it. -> the Library record (kind "video")."""
        import faceswap as fsw
        import faceswap_video as fv
        from PIL import Image
        info = fv.probe(path)
        model = fsw.model_of(args.get("swapper"))
        self._swapper_ready(model)
        sw = self.face_swapper

        def photo(p):
            return self._source_picture({"path": p}, "face picture")[1].convert("RGB")
        face = photo(args["face"])
        extra = []
        for p in (args.get("more_faces") or [])[:4]:
            try:
                extra.append(photo(p))
            except UserError:
                pass
        try:
            prepared = sw.identity_of([face, *extra], args.get("face_index") or 0)
        except ValueError as e:
            raise UserError(str(e)[:1].upper() + str(e)[1:] + ".")
        restore = args.get("restore", True)
        restorer = self.get_face_restorer() if restore else None
        from postprocess.face_restore import model_key
        rkey = model_key(args.get("face_model") or "codeformer")
        opts = dict(which=which, boost=max(1, min(2, int(args.get("boost") or 1))),
                    occlusion=fsw.occlusion_mode(args.get("occlusion")), region=bool(args.get("region")),
                    strength=max(0.0, min(1.0, float(args.get("strength", 0.5)))),
                    expression=max(0.0, min(1.0, float(args.get("expression") or 0))))

        def swap_frame(pic):
            try:
                out, faces = sw.swap(face, pic, prepared=prepared, quiet=True, **opts)
            except ValueError:  # no face in this frame: it stays as it is
                return pic, 0
            if restorer is not None and faces:
                out, _ = restorer.restore(out, float(args.get("face_strength", 0.6)), model=rkey,
                                          fidelity=float(args.get("face_fidelity", 0.7)))
            return out, faces

        started = time.time()
        label = Path(path).name

        def on_frame(done, total, _faces):
            if done == 1 or done % 5 == 0 or done == total:
                el = time.time() - started
                left = el / done * max(0, total - done)
                self.emit({"type": "progress", "image": n, "images": of, "step": done, "steps": total})
                self.emit({"type": "status", "msg": f"Face swap in {label}: frame {done} of {total}"
                                                    + (f" · about {int(left // 60)} min {int(left % 60)} s left" if done > 4 else "")})

        day = paths.IMAGES_DIR / datetime.now().strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stem = f"{datetime.now().strftime('%H%M%S')}_{_slug(Path(path).stem)}_faceswap_video"
        dst = {"video": day / f"{stem}.mp4", "audio": day / f"{stem}.wav", "poster": day / f"{stem}.png"}
        self.emit({"type": "status", "msg": f"Face swap in {label}: {info['seconds']:.0f} s of video, "
                                            f"{info['frames']} frames (one at a time)…"})
        try:
            res = fv.swap_video(path, dst["video"], swap_frame, check=lambda im: self._swap_safeguard(im, "Face swap"),
                                on_frame=on_frame, cancelled=self.cancel_event.is_set)
        except KeyboardInterrupt:
            raise Cancelled()
        if not res["swapped"]:
            dst["video"].unlink(missing_ok=True)
            raise UserError("no face was found in any frame")
        has_sound = fv.extract_audio(path, dst["audio"])
        import cv2
        cap = cv2.VideoCapture(str(dst["video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(res["frames"] - 1, int(res["fps"])))  # a frame a second in
        ok, bgr = cap.read()
        cap.release()
        poster = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) if ok else Image.new("RGB", (res["width"], res["height"]))
        poster.save(dst["poster"])
        secs = time.time() - started
        print(f"[timing] 🔁 video face swap: {res['frames']} frames in {secs:.0f}s", flush=True)
        settings = {"prompt": "face swap", "model": fsw.MODEL_FILES.get(model, "inswapper_128"), "negative_prompt": "",
                    "width": res["width"], "height": res["height"], "seed": 0, "seconds": round(secs, 1),
                    "video": str(dst["video"]), **({"audio": str(dst["audio"])} if has_sound else {}),
                    "fps": round(res["fps"], 3), "frames": res["frames"], "clip_seconds": round(res["frames"] / res["fps"], 1),
                    "faceswap": {"video": label, "frames_swapped": res["swapped"], "swapper": sw.label,
                                 "licence": sw.licence, **({"restore": rkey} if restore else {}),
                                 **{k: v for k, v in opts.items() if v not in (None, False, 0)}},
                    "licence": sw.licence}
        return self.library.add_image(str(dst["poster"]), settings, kind="video")

    def faceswap_faces(self, args):
        """🔁 The faces found in the picture, for picking which to swap: boxes as 0..1 of the picture's size,
        biggest first (the same order the swap uses)."""
        import detailer
        import faceswap as fsw
        _, target = self._source_picture({"image_id": args.get("image_id"), "path": args.get("init_image") or args.get("path")})
        target = target.convert("RGB")
        if max(target.size) > 3072:
            s = 3072 / max(target.size)
            target = target.resize((int(target.width * s), int(target.height * s)))
        if self.face_finder is None:
            self.emit({"type": "status", "msg": "Preparing the face finder…"})
            self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
        faces = fsw.find_faces(self.face_finder.net, target)
        W, H = target.size
        return {"faces": [{"box": [f["box"][0] / W, f["box"][1] / H, f["box"][2] / W, f["box"][3] / H],
                           "score": round(f["score"], 3)} for f in faces]}

    def snapback(self, args):
        """🧲 SnapBack (a Chain step, after any model): the edited picture (path) with every pixel the edit didn't really
        change put back exactly from the original (original), so only the real change comes from the model (AVS Pixel
        Perfect: lined up, the true changes found, a 5-pixel blend at their edges). After a change to the whole picture
        the new colours and light stay and the original's fine detail comes back where the shapes didn't change
        (whole_detail, on unless False). -> the library record."""
        from PIL import Image
        from postprocess.pixel_perfect import snap_back
        path, orig = args.get("path"), args.get("original")
        if not path or not orig:
            raise UserError("🧲 SnapBack needs the edited picture and the original: cable the picture from before the edit into its Original.")
        rec, edited = self._source_picture({"path": path})
        original = Image.open(orig)
        alpha = edited.getchannel("A") if edited.mode == "RGBA" else None
        if abs(original.width / original.height - edited.width / edited.height) > 0.03:
            raise UserError("🧲 SnapBack: the edited picture isn't framed like the original (expanded, cropped or turned), so there's nothing to put back.")
        started = time.time()
        self.emit({"type": "status", "msg": "🧲 SnapBack: putting every unchanged pixel back from the original…"})
        out, how, share, from_orig = snap_back(original, edited, whole_detail=args.get("whole_detail", True) is not False, with_map=True)
        if alpha is not None and alpha.size == out.size:
            out = out.convert("RGBA")
            out.putalpha(alpha)
        settings = dict(rec.get("settings") or {}) if isinstance(rec, dict) else {}
        settings.update(width=out.width, height=out.height, snapback={"how": how, "kept": round(share * 100, 1)},
                        seconds=round(time.time() - started, 1))
        self.emit({"type": "status", "msg": {"kept": f"🧲 SnapBack: {share * 100:.0f}% of the picture put back exactly from the original",
                                             "same": "🧲 SnapBack: nothing had changed, the original is back",
                                             "detail": f"🧲 SnapBack: the whole picture changed, so its new colours and light stay; the original's fine detail is back on {share * 100:.0f}% of it",
                                             "whole": "🧲 SnapBack: the whole picture changed (new light or a new look), so it's left as the edit made it"}[how]})
        path_out = self._save(out, settings, suffix="snapback")
        try:  # 🧲 What changed: the picture dimmed where the original came back, in colour where the model's change stayed
            from postprocess.pixel_perfect import changes_view
            view = changes_view(original, out, from_orig if how != "detail" else (from_orig > 0.5))
            map_path = Path(path_out).with_name(Path(path_out).stem + "_changes.jpg")
            view.save(map_path, quality=88)
            settings["snapback"]["map"] = str(map_path)
        except Exception as e:  # noqa: BLE001
            print("[snapback] What changed view skipped:", e, flush=True)
        record = self.library.add_image(path_out, settings, parent_id=rec.get("id") if isinstance(rec, dict) else None, kind="snapback")
        record["thumb"] = str(thumbs.make(record["id"], path_out, out) or "") or None
        record = self._content_check(record, out)
        self.emit({"type": "image", "record": record})
        return record

    def _expression_prepare(self, image, expr, prompt):
        """😀 Copy an expression: the area that may change (the face in Picture 1: its exact outline from the face
        points, grown a little; or an oval), Picture 2 cut to a close-up of its face (the expression is what's read
        from it, not the person), and the mouth measured from Picture 2 in words. -> (mask or None, picture 2, prompt)"""
        import numpy as np
        import detailer
        from PIL import Image, ImageDraw, ImageFilter
        if self.face_finder is None:
            self.emit({"type": "status", "msg": "Preparing the face finder…"})
            self.face_finder = detailer.FaceFinder(paths.WEIGHTS_DIR / "facexlib")
        self._face_points_once()
        import face_points as fp
        mine = self.face_finder.find(image, min_score=0.6, min_size=24)
        theirs = self.face_finder.find(expr, min_score=0.6, min_size=24)
        if not theirs:
            raise UserError("No face was found in Picture 2: add a clear photo of the expression to copy.")
        if not mine:
            raise UserError("No face was found in Picture 1.")
        mask = Image.new("L", image.size, 0)
        b = mine[0]
        poly = detailer.exact_face(image, b)
        fw = b[2] - b[0]
        if poly is not None:
            ImageDraw.Draw(mask).polygon([tuple(q) for q in poly], fill=255)
            mask = mask.filter(ImageFilter.MaxFilter(int(max(3, fw * 0.06)) // 2 * 2 + 1))
        else:
            ImageDraw.Draw(mask).ellipse([b[0] - fw * 0.08, b[1] - fw * 0.2, b[2] + fw * 0.08, b[3] + fw * 0.1], fill=255)
        close, _region, _m = detailer.face_crop(expr, theirs[0], padding=1.7, work=768)
        said = ""
        if fp.ready():
            got = fp.find(expr, theirs[0])
            if got is not None and fp.plausible(got[0], theirs[0], got[1]):
                said = " In Picture 2 the face has " + ", ".join(fp.expression(got[0])["words"]) + "."
        return mask, close, prompt.rstrip() + said

    def face_outlines(self, args):
        """🎯 Exact outlines of each face and its parts (face, eyes, mouth, nose), from Google's GLR face points, for the
        selection tools' 🙂 Faces. args: path, boxes ([x0, y0, x1, y1] as 0..1, from faceswap_faces). Downloads the
        small model once (~33 MB) when online. -> {"faces": [{face, eyes, mouth, nose} as 0..1 polygons, or None]},
        or {"missing": reason} when it can't run here (the ovals are used then)."""
        import numpy as np
        import face_points as fp
        import net
        print("[face points] outlines asked for", len(args.get("boxes") or []), "face(s); library:", fp.library_ok(), "model:", fp.ready(), flush=True)
        if not fp.library_ok():
            try:
                import ai_edge_litert.interpreter  # noqa: F401
            except Exception as e:  # noqa: BLE001
                return {"missing": f"the face points library didn't load ({e})"}
            return {"missing": "the face points library isn't installed"}
        try:
            if not fp.ensure(self.emit, allow_download=True):
                return {"missing": "the face points model couldn't be downloaded (Strict offline is on, or no internet)"}
        except Exception as e:  # noqa: BLE001
            return {"missing": str(e)}
        _, image = self._source_picture({"image_id": args.get("image_id"), "path": args.get("path")})
        image = image.convert("RGB")
        W, H = image.size
        out = []
        for b in args.get("boxes") or []:
            try:
                box = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
                got = fp.find(image, box)
                if got is None or not fp.plausible(got[0], box, got[1]):  # (against the finder's own box)
                    out.append(None)
                    continue
                h = np.asarray(fp.hull(got[0], fp.FACE))  # once more on the points' own outline: tighter, as GLR expects
                again = fp.find(image, [*h.min(0), *h.max(0)])
                pts = again[0] if again is not None and fp.plausible(again[0], box, again[1]) else got[0]
                norm = lambda poly: [[round(x / W, 5), round(y / H, 5)] for x, y in poly]  # noqa: E731
                out.append({k: [norm(p) for p in fp.outlines(pts, k)] for k in ("face", "eyes", "mouth", "nose")})
            except Exception as e:  # noqa: BLE001
                print("[face points] failed:", e, flush=True)
                out.append(None)
        return {"faces": out}

    def protect_merge(self, args):
        """Patchbay 🛡 Protect: put back the original picture wherever you painted, over the chain's result, with a
        soft edge. Saved as a new picture in the Library (the chain's result stays too)."""
        import detailer
        from PIL import Image, ImageFilter
        res = self.library.get_image(int(args["image_id"]))
        if res is None or not Path(res["path"]).exists():
            raise UserError("The result isn't in the Library any more.")
        result = Image.open(res["path"]).convert("RGB")
        _, original = self._source_picture({"path": args.get("original"), "image_id": args.get("original_id")})
        original = original.convert("RGB").resize(result.size, Image.LANCZOS)
        try:
            mask = detailer.decode_mask(args.get("mask"), result.size)
        except Exception:
            raise UserError("Couldn't read the protected area.")
        if not mask.getbbox():
            raise UserError("Paint over the areas to protect first.")
        soft = mask.convert("L").filter(ImageFilter.GaussianBlur(max(2, min(result.size) // 160)))
        merged = Image.composite(original, result, soft)
        settings = dict(res.get("settings") or {})
        settings["protected_areas"] = True
        path = self._save(merged, settings, suffix="protected")
        record = self.library.add_image(path, settings, parent_id=res.get("parent_id") or res.get("id"), kind=res.get("kind") or "edited")
        record["thumb"] = str(thumbs.make(record["id"], path, merged) or "") or None
        self.emit({"type": "image", "record": record})
        return record

    def vectorize(self, args):
        """✒️ Vectorize: an SVG of flat colour shapes, saved next to the pictures (not in the Library)."""
        import postprocess.vectorize as vec
        src, image = self._source_picture(args)
        if args.get("method") == "ai":
            return self._vectorize_ai(args, src, image)
        colors = int(args.get("colors") or 8)
        detail = args.get("detail") if args.get("detail") in vec.DETAIL else "medium"
        self.emit({"type": "status", "msg": f"Tracing {colors} colours…"})
        self.emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 1})
        svg, stats = vec.vectorize(image, colors=colors, detail=detail, smooth=args.get("smooth", True) is not False)
        day = paths.IMAGES_DIR / datetime.now().strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stem = Path(src["path"]).stem
        out = day / f"{stem}_vector.svg"
        n = 2
        while out.exists():
            out = day / f"{stem}_vector~{n}.svg"
            n += 1
        out.write_text(svg, encoding="utf-8")
        self.emit({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": 1})
        self.emit({"type": "status", "msg": f"Vector saved: {out.name} ({stats['shapes']} shapes)"})
        return {"path": str(out), "source": src["path"], "source_id": src.get("id"), **stats,
                "colors_asked": colors, "detail": detail}

    def _vector_out(self, src, tail):
        day = paths.IMAGES_DIR / datetime.now().strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stem = Path(src["path"]).stem
        out = day / f"{stem}_{tail}.svg"
        n = 2
        while out.exists():
            out = day / f"{stem}_{tail}~{n}.svg"
            n += 1
        return out

    def _vectorize_ai(self, args, src, image):
        """✒️ Vectorize → 🧠 AI redraw: Unlimited-SVG writes the picture out as SVG code (svgmake.py)."""
        import svgmake
        if not svgmake.ready():
            raise UserError("Set up Unlimited-SVG first (✒️ Vectorize → AI redraw → Set up, one time, ~7 GB "
                            "download for a while, 3.9 GB kept).")
        kind = "photo" if args.get("kind") == "photo" else "drawing"
        if 0 < total_ram_gb() < 16:
            self.unload()  # ~5–6 GB while it writes: nothing else in memory on 8 GB Macs
            self.loaded_key = None
            try:
                self.mlx.stop()
            except Exception:  # noqa: BLE001
                pass
        started = time.time()
        self.emit({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": 100})

        def prog(m):
            n, mx_ = int(m.get("tokens") or 0), int(m.get("max") or svgmake.MAX_TOKENS)
            tps = float(m.get("tps") or 0)
            self.emit({"type": "status", "msg": f"✒️ Redrawing as SVG… {n:,} words of code"
                                                + (f" ({tps:.0f}/s)" if tps else "")})
            self.emit({"type": "progress", "image": 1, "images": 1, "step": min(99, n * 100 // max(1, mx_)), "steps": 100})

        try:
            svg, info = svgmake.draw(image, kind, self.emit, self.cancel_event, on_progress=prog)
        except svgmake.SvgError as e:
            raise UserError(str(e))
        out = self._vector_out(src, "ai_vector")
        out.write_text(svg, encoding="utf-8")
        print(f"[timing] Unlimited-SVG: {time.time() - started:.1f}s, {info.get('tokens')} tokens, "
              f"peak {info.get('peak_gb')} GB", flush=True)
        self.emit({"type": "progress", "image": 1, "images": 1, "step": 100, "steps": 100})
        self.emit({"type": "status", "msg": f"SVG saved: {out.name} ({info['shapes']} shapes)"
                                            + (" · it reached the length limit, so the last part may be missing"
                                               if info.get("cut_short") else "")})
        return {"path": str(out), "source": src["path"], "source_id": src.get("id"), "method": "ai", "kind": kind,
                **info}

    def _swap_safeguard(self, image, what):
        """A result that puts a real person's face or body into a picture (face swap, 🔁 Replace subject) is never
        saved when the picture checker finds it explicit. The checker alone often scores ordinary portraits (bare
        shoulders, a close crop, warm skin) around 0.5–0.7, so it looks twice (the picture and its mirror image,
        averaged) and blocks what it is clearly sure about; clearly explicit pictures score well above that and are
        still never saved. -> the score."""
        try:
            from PIL import ImageOps
            chk = self._get_nsfw_checker()
            score = round((chk.score(image) + chk.score(ImageOps.mirror(image))) / 2, 4)
        except Exception as e:
            print(f"[engine] {what} check failed:", e, flush=True)
            raise UserError(f"{what} needs the picture checker (it checks every result). Connect to the internet "
                            "once so it can download (~90 MB), then try again.")
        import nsfw
        print(f"[engine] {what} check: {score}", flush=True)
        if score >= nsfw.FACESWAP_THRESHOLD:
            raise UserError(f"This {what.lower()} wasn't saved: the result looks explicit. {what} only makes "
                            "non-explicit pictures.")
        return score

    def _save(self, image, settings, suffix=None):
        from PIL.PngImagePlugin import PngInfo
        day = paths.IMAGES_DIR / datetime.now().strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        tail = f"_{suffix}" if suffix else ""
        fmt, quality = self.output_format
        if image.mode in ("RGBA", "LA"):  # see-through pictures (✂ Cut out) are always PNG: JPEG has no transparency
            fmt = "png"
        ext = "jpg" if fmt == "jpeg" else "png"
        path = day / f"{datetime.now().strftime('%H%M%S')}_{_slug(settings.get('prompt', ''))}_{settings.get('seed', 0)}{tail}.{ext}"
        n = 2
        while path.exists():  # never overwrite an earlier picture saved in the same second
            path = path.with_name(f"{path.stem.rsplit('~', 1)[0]}~{n}{path.suffix}")
            n += 1
        mode = getattr(self, "embed_meta", "details")
        if mode == "none":  # Settings: don't embed generation details in pictures
            if fmt == "jpeg":
                image.convert("RGB").save(path, "JPEG", quality=int(quality), optimize=True)
            else:
                image.save(path)
            return path
        # What goes into the file is what people see when a picture is shared: file paths on this Mac are
        # cut down to file names (the library keeps the full details).
        settings = _shareable(settings)
        meta = PngInfo()
        lora_txt = "".join(f" <lora:{l['name']}:{l['weight']}>" for l in settings.get("loras") or [])
        meta_text = (f"{settings.get('prompt', '')}{lora_txt}\nNegative prompt: {settings.get('negative_prompt', '')}\n"
                     f"Steps: {settings.get('steps')}, Sampler: {settings.get('sampler')}, CFG scale: {settings.get('cfg')}, "
                     f"Seed: {settings.get('seed')}, Size: {settings.get('width')}x{settings.get('height')}, "
                     f"Model: {settings.get('model')}"
                     + (f", Clip skip: {settings['clip_skip']}" if settings.get("clip_skip") else ""))
        meta.add_text("parameters", meta_text)
        meta.add_text("beestudio", json.dumps(settings))
        if fmt == "jpeg":
            # JPEG has no PNG text chunks: keep the same info in the JPEG comment field.
            comment = meta_text + "\nbeestudio:" + json.dumps(settings)
            image.convert("RGB").save(path, "JPEG", quality=int(quality), optimize=True,
                                      comment=comment.encode("utf-8"))
        else:
            image.save(path, pnginfo=meta)
        return path
