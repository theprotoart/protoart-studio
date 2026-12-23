"""Which edition this is: Protoart Studio Mac (Apple Silicon, MLX fast engine) or Protoart Studio PC (Windows, NVIDIA
GPU through PyTorch CUDA). One codebase: the rest of the backend asks here instead of checking sys.platform itself.

PROTOART_EDITION=pc|mac overrides it (tests run the PC paths on any machine with it)."""
import os
import platform
import sys

_forced = (os.environ.get("PROTOART_EDITION") or "").strip().lower()
IS_MAC = sys.platform == "darwin" if _forced not in ("pc", "mac") else _forced == "mac"
IS_PC = not IS_MAC
IS_WINDOWS = sys.platform.startswith("win")
EDITION = "mac" if IS_MAC else "pc"
NAME = "Protoart Studio Mac" if IS_MAC else "Protoart Studio PC"


def has_mlx():
    """The Mac's fast engine (MLX) can run here: an Apple Silicon Mac."""
    return IS_MAC and sys.platform == "darwin" and platform.machine() == "arm64"


def ram_gb():
    """This computer's memory in GB (0 = unknown)."""
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        pass
    if IS_WINDOWS:
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            s = MEMORYSTATUSEX()
            s.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return round(s.ullTotalPhys / 2**30, 1)
        except Exception:  # noqa: BLE001
            pass
    return 0.0


def torch_device(t=None):
    """The GPU PyTorch should use: "cuda" (PC with an NVIDIA card), "mps" (Mac) or "cpu"."""
    if t is None:
        import torch as t
    try:
        if IS_PC and t.cuda.is_available():
            return "cuda"
        if t.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def gpu_info():
    """{"name", "vram_gb"} of the NVIDIA card (PC), or {} when there's none / PyTorch isn't loaded."""
    if not IS_PC or "torch" not in sys.modules:
        return {}
    t = sys.modules["torch"]
    try:
        if not t.cuda.is_available():
            return {}
        p = t.cuda.get_device_properties(0)
        return {"name": p.name, "vram_gb": round(p.total_memory / 2**30, 1),
                "bf16": bool(t.cuda.is_bf16_supported())}
    except Exception:  # noqa: BLE001
        return {}


def half_dtype(t, device):
    """The half-precision type for this GPU: bf16 on NVIDIA cards that have it and on Macs, fp16 otherwise, fp32 on the
    CPU."""
    if device == "cuda":
        try:
            return t.bfloat16 if t.cuda.is_bf16_supported() else t.float16
        except Exception:  # noqa: BLE001
            return t.float16
    if device == "mps":
        return t.bfloat16
    return t.float32
