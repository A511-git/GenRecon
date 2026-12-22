from typing import *

BACKEND = "flash_attn"
DEBUG = False


def _default_attn_backend():
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
            return "sdpa"
    except Exception:
        pass
    return "flash_attn"


def __from_env():
    import os

    global BACKEND
    global DEBUG

    env_attn_backend = os.environ.get("ATTN_BACKEND")
    env_attn_debug = os.environ.get("ATTN_DEBUG")

    BACKEND = _default_attn_backend()
    if env_attn_backend is not None and env_attn_backend in ["xformers", "flash_attn", "flash_attn_3", "sdpa", "naive"]:
        BACKEND = env_attn_backend
    if env_attn_debug is not None:
        DEBUG = env_attn_debug == "1"

    print(f"[ATTENTION] Using backend: {BACKEND}")


__from_env()


def set_backend(backend: Literal["xformers", "flash_attn"]):
    global BACKEND
    BACKEND = backend


def set_debug(debug: bool):
    global DEBUG
    DEBUG = debug
