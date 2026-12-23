import torch
import torch.nn as nn

from ..modules import sparse as sp

_BF16_FALLBACK_LOGGED = False
_RESOLVED_BF16_DTYPE: torch.dtype | None = None

MIX_PRECISION_MODULES = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
    nn.Linear,
    sp.SparseConv3d,
    sp.SparseInverseConv3d,
    sp.SparseLinear,
)


def convert_module_to_f16(l):
    """
    Convert primitive modules to float16.
    """
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.half()


def convert_module_to_f32(l):
    """
    Convert primitive modules to float32, undoing convert_module_to_f16().
    """
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.float()


def convert_module_to(l, dtype):
    """
    Convert primitive modules to the given dtype.
    """
    if isinstance(l, MIX_PRECISION_MODULES):
        for p in l.parameters():
            p.data = p.data.to(dtype)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def manual_cast(tensor, dtype):
    """
    Cast if autocast is not enabled.
    """
    if not torch.is_autocast_enabled():
        return tensor.type(dtype)
    return tensor


def bf16_supported() -> bool:
    """Return True when CUDA is available and the device supports bfloat16."""
    return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def resolve_reduced_dtype(requested: torch.dtype) -> torch.dtype:
    """
    Keep the requested dtype, except map bfloat16 to float16 when bf16 is unavailable.
    """
    global _BF16_FALLBACK_LOGGED, _RESOLVED_BF16_DTYPE
    if requested != torch.bfloat16:
        return requested
    if _RESOLVED_BF16_DTYPE is not None:
        return _RESOLVED_BF16_DTYPE
    if bf16_supported():
        _RESOLVED_BF16_DTYPE = torch.bfloat16
        return _RESOLVED_BF16_DTYPE
    if not _BF16_FALLBACK_LOGGED:
        print("[dtype] bfloat16 is unavailable; falling back to float16")
        _BF16_FALLBACK_LOGGED = True
    _RESOLVED_BF16_DTYPE = torch.float16
    return _RESOLVED_BF16_DTYPE


def str_to_dtype(dtype_str: str):
    dtype = {
        "f16": torch.float16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "f32": torch.float32,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[dtype_str]
    return resolve_reduced_dtype(dtype)
