"""🎬 Make a small video bigger: each frame of video.mp4 through a Real-ESRGAN upscaler (the same ones as ⏩ Instant
upscale), written as video_<factor>x.mp4 beside it (video_<factor>x_<upscaler>.mp4 for the others). Making the clip small and enlarging it after is much quicker than
making it big: the video model's work grows faster than the picture size, an upscaler's only as fast.

An upscaler sharpens what is there; it doesn't redraw (no prompt), so it can't add extra subjects or change the motion.

  python h3_video_upscale.py <folder with video.mp4> [factor, 2] [upscaler, realesr_general_x4v3]"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def read_video(path):
    """video.mp4 -> (frames as (F, H, W, 3) uint8 RGB, frames per second)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise SystemExit(f"couldn't read any frames from {path}")
    return np.stack(frames), fps


def write_video(path, frames, fps):
    import cv2
    h, w = frames.shape[1:3]
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if vw.isOpened():
            for f in frames:
                vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            vw.release()
            return path
    raise RuntimeError("couldn't write the video file")


def upscale_frames(frames, enlarge, factor, progress=lambda i, n, secs: None):
    """frames (F, H, W, 3) uint8 -> each through enlarge(PIL image) -> (F, H*factor, W*factor, 3) uint8."""
    from PIL import Image
    h, w = frames.shape[1:3]
    size = (round(w * factor), round(h * factor))
    out = np.empty((len(frames), size[1], size[0], 3), np.uint8)
    t = time.time()
    for i, f in enumerate(frames):
        big = enlarge(Image.fromarray(f))
        if big.size != size:
            big = big.resize(size, Image.LANCZOS)
        out[i] = np.asarray(big.convert("RGB"))
        progress(i + 1, len(frames), (time.time() - t) / (i + 1))
    return out


def main():
    a = sys.argv[1:]
    work = Path(a[0])
    factor = float(a[1]) if len(a) > 1 else 2.0
    mid = a[2] if len(a) > 2 else "realesr_general_x4v3"
    import torch
    import net
    from postprocess import realesrgan
    net.set_online(True)  # (outside the app the connection starts closed: an upscaler not on this Mac yet is downloaded)
    frames, fps = read_video(work / "video.mp4")
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    up = realesrgan.RealESRGAN(mid, dev, torch.float16 if dev.type in ("mps", "cuda") else torch.float32)
    print(f"{len(frames)} frames, {frames.shape[2]}x{frames.shape[1]} -> "
          f"{round(frames.shape[2] * factor)}x{round(frames.shape[1] * factor)} with {realesrgan.MODELS[mid]['label']}",
          flush=True)

    def tell(i, n, each):
        if i == 1 or i % 10 == 0 or i == n:
            print(f"   frame {i}/{n} — about {max(1, round(each * (n - i) / 60))} min to go", flush=True)

    t = time.time()
    big = upscale_frames(frames, lambda im: up.upscale_with_tiling(im, tile=512, overlap=16), factor, tell)
    name = f"video_{factor:g}x" + ("" if mid == "realesr_general_x4v3" else f"_{mid}") + ".mp4"
    write_video(work / name, big, fps)
    print(f"[upscale] done in {round(time.time() - t)} s: {work / name}", flush=True)


if __name__ == "__main__":
    main()
