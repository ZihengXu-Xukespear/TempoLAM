"""Select the attention implementation for the pinned XPolicyLab XR-1 loader."""
from contextlib import contextmanager
from importlib import import_module
import os
from threading import RLock
from types import SimpleNamespace
import warnings


_construction_lock = RLock()


def select_attention(mode=None):
    """Probe the compiled extension, since package metadata cannot detect ABI errors."""
    if mode is None:
        mode = os.environ.get("TEMPOLAM_ROBODOJO_ATTENTION", "auto")
    if mode == "sdpa":
        return mode
    if mode not in ("auto", "flash_attention_2"):
        raise ValueError("Choose auto, sdpa or flash_attention_2 for RoboDojo attention")
    try:
        import_module("flash_attn")
    except (ImportError, OSError) as exc:
        if mode == "flash_attention_2":
            raise
        warnings.warn(f"FlashAttention unavailable ({exc}). Using PyTorch sdpa for RoboDojo.",
                      RuntimeWarning, stacklevel=2)
        return "sdpa"
    return "flash_attention_2"


@contextmanager
def native_attention(mode=None):
    """Scope the backend override to XR-1 construction, keeping native weight loading."""
    backend = select_attention(mode)
    with _construction_lock:
        if backend == "flash_attention_2":
            yield backend
            return
        # The pinned xr1._build_model hard-codes flash_attention_2. Only replace
        # its local factory binding, leaving the Qwen class and Transformers intact.
        xr1 = import_module("mibot.models.VLA.xr1")
        original = xr1.Qwen3VLForConditionalGeneration

        def build(*args, **kwargs):
            kwargs["attn_implementation"] = "sdpa"
            return original._from_config(*args, **kwargs)

        xr1.Qwen3VLForConditionalGeneration = SimpleNamespace(_from_config=build)
        try:
            yield backend
        finally:
            xr1.Qwen3VLForConditionalGeneration = original
