# To look into later

Ideas and projects we've checked and parked: what they are, why not now, and what would change our minds.

## NeDO: Neural Deformable Optimizer (cloth physics)

- **Repo:** https://github.com/zhojyu/nedo · [project page](https://zhoujingyu.com/nedo/) · [paper](https://zhoujingyu.com/nedo.pdf)
- **Suggested:** on Discord, January 2027. Looked at: Jan 2 2027.
- **What it is:** a neural cloth simulator from Dalian University of Technology and NVIDIA. It takes animated 3D bodies and 3D garment meshes and works out how the cloth folds, swings and collides, frame by frame (also squishy volumes, a robot folding a T-shirt). The output is 3D mesh animation, rendered in something like Blender. Small checkpoints (~0.5 MB), trained in under an hour on one RTX 4090.
- **Licence:** code and checkpoints Apache-2.0. The human examples use **SMPL** body models, whose licence is **non-commercial**: that part can't ship.
- **Why not now:**
  - Needs an NVIDIA GPU: built on NVIDIA Warp with CUDA, tested on Linux only. On a Mac, Warp runs on the CPU only.
  - Not an image or video model: it needs 3D garments and animated 3D bodies, which the app doesn't make (Hunyuan3D makes still objects, not rigged, animated people).
- **What would change that:** it's being added to NVIDIA's Newton physics engine as `SolverNeDO` ([newton-neural PR #8](https://github.com/newton-physics/newton-neural/pull/8)). Worth another look if Warp/Newton run on Apple's graphics chip, or if the app gains animated 3D characters (a 3D → video path, or the Windows build with NVIDIA cards).

## Offered, not built yet

- **Mark a face and redraw only that part:** pick a face by hand (Face fix's finder misses stylised faces, such as an anime hero turned real) and redraw just that area with an edit model. Parked Jan 2 2027.
- **🙂 Keep faces off by itself** when the prompt turns a person into another character (the blend left a seam at the neck).
- **Smoother ↔ Split view in Tools**, the same fix as Image to image's Before / after.
- **GB progress during Set-up downloads.**
- **A warning when a turbo LoRA is added to a model that's already turbo.**
