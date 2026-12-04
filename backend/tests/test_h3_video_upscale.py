"""🎬 A small video made bigger frame by frame (h3_video_upscale)."""
import numpy as np


def test_every_frame_is_enlarged_in_order():
    import h3_video_upscale as hu
    from PIL import Image
    frames = np.stack([np.full((32, 48, 3), i * 20, np.uint8) for i in range(5)])
    seen = []
    big = hu.upscale_frames(frames, lambda im: im.resize((im.width * 4, im.height * 4), Image.NEAREST), 2,
                            lambda i, n, s: seen.append((i, n)))
    assert big.shape == (5, 64, 96, 3) and big.dtype == np.uint8        # 4x upscaler, resized to the 2x asked for
    assert [int(f.mean()) for f in big] == [0, 20, 40, 60, 80]           # same frames, same order
    assert seen[-1] == (5, 5)


def test_video_file_round_trip(tmp_path):
    try:
        import cv2  # noqa: F401
    except ImportError:
        return
    import h3_video_upscale as hu
    frames = np.stack([np.full((64, 96, 3), 40 + i * 30, np.uint8) for i in range(4)])
    hu.write_video(tmp_path / "video.mp4", frames, 24)
    back, fps = hu.read_video(tmp_path / "video.mp4")
    assert back.shape == frames.shape and round(fps) == 24
    assert abs(int(back[2].mean()) - 100) < 8
