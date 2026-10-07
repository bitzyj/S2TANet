# DCNv3 CUDA wrapper adapted from InternImage, Copyright (c) 2022 OpenGVLab (MIT).
# Native selective-scan interface follows the accompanying kernel sources.
"""Operators required by the selected DASC decoder.

Use rebuilt native CUDA extensions when available; otherwise use differentiable
PyTorch implementations of the same sampling and state recurrence equations.
The PyTorch scan only supports d_state=1, as used by this method.
"""
from pathlib import Path
import importlib
import sys

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

for folder in ("dcnv3", "selective_scan"):
    path = str(Path(__file__).resolve().parents[2] / "kernels" / folder)
    if path not in sys.path:
        sys.path.append(path)

def _optional_extension(name):
    try:
        return importlib.import_module(name)
    except (ImportError, OSError):
        return None

_dcn = _optional_extension("DCNv3")
_scan = _optional_extension("selective_scan_cuda_oflex_rh")
_backend = "auto"

def set_backend(backend):
    global _backend
    if backend not in ("auto", "torch", "cuda"):
        raise ValueError("backend must be auto, torch, or cuda")
    if backend == "cuda" and (_dcn is None or _scan is None):
        raise RuntimeError("Build both CUDA extensions before selecting --backend cuda.")
    _backend = backend

def backend_status():
    return {"requested": _backend, "DCNv3_available": _dcn is not None,
            "selective_scan_available": _scan is not None}


class _NativeDCNv3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, offset, mask, kh, kw, sh, sw, ph, pw, dh, dw,
                group, group_channels, scale, step, remove_center):
        ctx.settings = (kh, kw, sh, sw, ph, pw, dh, dw, group, group_channels, scale, step, remove_center)
        ctx.save_for_backward(x, offset, mask)
        return _dcn.dcnv3_forward(x, offset, mask, *ctx.settings)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, offset, mask = ctx.saved_tensors
        settings = ctx.settings
        gx, go, gm = _dcn.dcnv3_backward(x, offset, mask, *settings[:11],
                                        grad.contiguous(), *settings[11:])
        return (gx, go, gm) + (None,) * 13


def deform_sample(x, offset, mask, group, scale=1.0):
    """Grouped 1x1 bilinear sampling; offsets are ordered (x, y)."""
    batch, height, width, channels = x.shape
    if channels % group:
        raise ValueError("channels must be divisible by group")
    yy, xx = torch.meshgrid(torch.arange(height, device=x.device, dtype=x.dtype),
                            torch.arange(width, device=x.device, dtype=x.dtype), indexing="ij")
    origin = torch.stack((xx, yy), dim=-1)[None, :, :, None, :]
    locations = origin + offset.reshape(batch, height, width, group, 2) * scale
    grid = torch.stack((2 * (locations[..., 0] + 0.5) / width - 1,
                        2 * (locations[..., 1] + 0.5) / height - 1), dim=-1)
    grid = grid.permute(0, 3, 1, 2, 4).reshape(batch * group, height, width, 2)
    grouped = x.reshape(batch, height, width, group, channels // group)
    grouped = grouped.permute(0, 3, 4, 1, 2).reshape(batch * group, channels // group, height, width)
    sampled = F.grid_sample(grouped, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    sampled = sampled.reshape(batch, group, channels // group, height, width).permute(0, 3, 4, 1, 2)
    return (sampled * mask.reshape(batch, height, width, group, 1)).reshape(batch, height, width, channels)


class DCNv3Function:
    @staticmethod
    def apply(x, offset, mask, kh, kw, sh, sw, ph, pw, dh, dw,
              group, group_channels, scale, step, remove_center):
        if _backend == "cuda" and not x.is_cuda:
            raise RuntimeError("The CUDA backend requires CUDA tensors.")
        if x.is_cuda and _backend != "torch" and _dcn is not None:
            return _NativeDCNv3.apply(x.contiguous(), offset.contiguous(), mask.contiguous(),
                                     kh, kw, sh, sw, ph, pw, dh, dw, group, group_channels,
                                     scale, step, remove_center)
        if (kh, kw, sh, sw, ph, pw, dh, dw, remove_center) != (1, 1, 1, 1, 0, 0, 1, 1, 0):
            raise ValueError("The PyTorch sampler supports this method's 1x1 scan only.")
        return deform_sample(x, offset, mask, group, scale)


class _NativeScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, delta, A, B, bias, softplus):
        B = B[:, None] if B.ndim == 3 else B
        out, state, *_ = _scan.fwd(u.contiguous(), delta.contiguous(), A.contiguous(),
                                  B.contiguous(), None, bias, softplus, 1, True)
        ctx.save_for_backward(u, delta, A, B, bias, state)
        ctx.softplus = softplus
        return out

    @staticmethod
    def backward(ctx, grad):
        u, delta, A, B, bias, state = ctx.saved_tensors
        gu, gd, ga, gb, _, g_bias, *_ = _scan.bwd(
            u, delta, A, B, None, bias, grad.contiguous(), state, ctx.softplus, 1)
        return gu, gd, ga, gb.squeeze(1), g_bias, None


def selective_scan_fn(u, delta, A, B, D=None, z=None, delta_bias=None,
                      delta_softplus=False, return_last_state=False):
    if A.shape[-1] != 1 or D is not None or z is not None or return_last_state:
        raise ValueError("This method uses d_state=1, D=None, z=None, and no returned last state.")
    if _backend == "cuda" and not u.is_cuda:
        raise RuntimeError("The CUDA backend requires CUDA tensors.")
    if u.is_cuda and _backend != "torch" and _scan is not None:
        return _NativeScan.apply(u, delta, A, B, delta_bias, delta_softplus)
    dt = delta + delta_bias[None, :, None] if delta_bias is not None else delta
    if delta_softplus:
        dt = F.softplus(dt)
    transition = torch.exp(dt * A[:, 0][None, :, None])
    coefficient = B[:, 0] if B.ndim == 3 else B[:, 0, 0]
    state = dt * u * coefficient[:, None, :]
    # Associative affine-prefix scan: h[t] = a[t] h[t-1] + b[t].
    # This avoids a Python loop over every pixel, without dividing by products
    # that may underflow for long sequences.
    stride = 1
    while stride < u.shape[-1]:
        next_state = torch.cat((state[..., :stride],
                               state[..., stride:] + transition[..., stride:] * state[..., :-stride]), dim=-1)
        transition = torch.cat((transition[..., :stride],
                                transition[..., stride:] * transition[..., :-stride]), dim=-1)
        state = next_state
        stride *= 2
    return state
