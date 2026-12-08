"""🔁 Face swap on a video, and on many files at once (Image to image → 🔁 Face swap → 🎞 Videos and more pictures).

The idea comes from NexFace (ExoFi-Labs/Nexface, which has no licence, so none of its code is used): the same face
photo swapped into every frame of a video, the video's sound kept. Written for this app: each frame is read with
OpenCV, swapped with the app's own face swap (the identity worked out once for the whole video), optionally tidied with
Restore faces, and written to an .mp4; the sound is taken out of the video with macOS's own afconvert into a .wav that
plays beside it (as the app's other videos do). Every few seconds of the result is checked like a swapped picture:
a video the checker finds explicit is deleted, not saved.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
PICTURE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".tif", ".tiff", ".bmp"}
MAX_SECONDS = 300      # longer videos are refused (it's one frame at a time on the processor)
MAX_SIDE = 1920        # bigger frames are made smaller first
MAX_FILES = 50         # files in one go
CHECK_EVERY_S = 2.0    # seconds of video between picture checks


class VideoSwapError(Exception):
    pass


def kind_of(path):
    """"video", "picture" or None, by the file's extension."""
    ext = Path(str(path)).suffix.lower()
    return "video" if ext in VIDEO_EXT else "picture" if ext in PICTURE_EXT else None


def sort_files(paths):
    """-> (pictures, videos, skipped), each a list of paths (no repeats, at most MAX_FILES in all)."""
    pics, vids, skipped, seen = [], [], [], set()
    for p in paths or []:
        p = str(p)
        if p in seen:
            continue
        seen.add(p)
        k = kind_of(p)
        if k is None or len(pics) + len(vids) >= MAX_FILES:
            skipped.append(p)
        else:
            (vids if k == "video" else pics).append(p)
    return pics, vids, skipped


def work_size(w, h, max_side=MAX_SIDE):
    """The size frames are swapped at: as they are, or made smaller so the long side is max_side (even numbers)."""
    k = min(1.0, max_side / max(w, h))
    return max(2, int(w * k) // 2 * 2), max(2, int(h * k) // 2 * 2)


def probe(path):
    """-> {fps, frames, width, height, seconds} of a video, or VideoSwapError."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoSwapError(f"couldn't open the video {Path(path).name} (MP4 and MOV work best)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if not (fps > 0 and w > 0 and h > 0):
        raise VideoSwapError(f"couldn't read the video {Path(path).name} (MP4 and MOV work best)")
    fps = min(float(fps), 120.0)
    return {"fps": fps, "frames": n, "width": w, "height": h, "seconds": n / fps if n else 0.0}


def check_frames(fps, frames):
    """The frame numbers that are checked: the first, then one every CHECK_EVERY_S seconds."""
    step = max(1, int(round(fps * CHECK_EVERY_S)))
    return set(range(0, max(1, frames), step))


def open_writer(path, fps, size):
    import cv2
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if vw.isOpened():
            return vw
    raise VideoSwapError("couldn't write the video file")


def extract_audio(src, dst):
    """The video's sound into a .wav with macOS's afconvert. -> True if there was sound to keep."""
    exe = shutil.which("afconvert") or ("/usr/bin/afconvert" if Path("/usr/bin/afconvert").exists() else None)
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "-f", "WAVE", "-d", "LEI16@44100", str(src), str(dst)],
                           capture_output=True, timeout=600)
    except Exception:  # noqa: BLE001
        return False
    ok = r.returncode == 0 and Path(dst).exists() and Path(dst).stat().st_size > 1024
    if not ok:
        Path(dst).unlink(missing_ok=True)
    return ok


def swap_video(src, dst, swap_frame, check=None, on_frame=None, cancelled=None):
    """Every frame of `src` through swap_frame(PIL picture) -> PIL picture, written to `dst` (.mp4).
    check(PIL picture): raises to stop (an explicit result), on the frames check_frames picks.
    on_frame(done, total, faces_found_in_this_frame). cancelled(): True to stop.
    -> {frames, swapped, fps, width, height}. A frame without a face is kept as it is."""
    import cv2
    from PIL import Image
    info = probe(src)
    if info["seconds"] > MAX_SECONDS:
        raise VideoSwapError(f"{Path(src).name} is {info['seconds'] / 60:.1f} minutes long: up to "
                             f"{MAX_SECONDS // 60} minutes at a time (trim it first)")
    w, h = work_size(info["width"], info["height"])
    total = info["frames"] or 1
    checks = check_frames(info["fps"], total)
    cap = cv2.VideoCapture(str(src))
    vw = open_writer(dst, info["fps"], (w, h))
    done = swapped = 0
    try:
        while True:
            if cancelled and cancelled():
                raise KeyboardInterrupt
            ok, bgr = cap.read()
            if not ok:
                break
            if bgr.shape[1] != w or bgr.shape[0] != h:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            pic = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            out, faces = swap_frame(pic)
            swapped += 1 if faces else 0
            if check and done in checks:
                check(out)
            vw.write(cv2.cvtColor(np.asarray(out.convert("RGB")), cv2.COLOR_RGB2BGR))
            done += 1
            if on_frame:
                on_frame(done, max(total, done), faces)
    except BaseException:
        vw.release()
        cap.release()
        Path(dst).unlink(missing_ok=True)
        raise
    vw.release()
    cap.release()
    if not done:
        Path(dst).unlink(missing_ok=True)
        raise VideoSwapError(f"couldn't read any frames from {Path(src).name}")
    return {"frames": done, "swapped": swapped, "fps": info["fps"], "width": w, "height": h}
