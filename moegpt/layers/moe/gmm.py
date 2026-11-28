from __future__ import annotations
import os
import torch
try:
    from grouped_gemm import backend as _gg_backend
    _HAVE_GG = True
except Exception:
    _gg_backend = None
    _HAVE_GG = False
_LIB = 'moegpt_gmm'

def have_kernel() -> bool:
    return _HAVE_GG

def device_sizes_supported() -> bool:
    return _HAVE_GG and os.environ.get('MOEEVOLVE_GMM_HOST_SIZES', '0') != '1'

def _sizes_list(sizes: torch.Tensor):
    return [int(s) for s in sizes.detach().cpu().tolist()]

def _ref_tb(a, b, sizes):
    out = a.new_empty(a.shape[0], b.shape[1])
    o = 0
    for (g, n) in enumerate(_sizes_list(sizes)):
        if n:
            out[o:o + n] = a[o:o + n] @ b[g].transpose(0, 1)
        o += n
    return out

def _ref_nn(a, b, sizes):
    out = a.new_empty(a.shape[0], b.shape[2])
    o = 0
    for (g, n) in enumerate(_sizes_list(sizes)):
        if n:
            out[o:o + n] = a[o:o + n] @ b[g]
        o += n
    return out

def _ref_ta(a, b, sizes):
    E = sizes.numel()
    out = a.new_zeros(E, a.shape[1], b.shape[1])
    o = 0
    for (g, n) in enumerate(_sizes_list(sizes)):
        if n:
            out[g] = a[o:o + n].transpose(0, 1) @ b[o:o + n]
        o += n
    return out

def _use_kernel(a: torch.Tensor) -> bool:
    return _HAVE_GG and a.is_cuda and (a.dtype == torch.bfloat16)

def _kernel_sizes(sizes: torch.Tensor) -> torch.Tensor:
    return sizes if device_sizes_supported() else sizes.cpu()

@torch.library.custom_op(f'{_LIB}::gmm_tb', mutates_args=())
def gmm_tb(a: torch.Tensor, b: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    if _use_kernel(a):
        return _gg_backend.gmm(a, b, _kernel_sizes(sizes), trans_a=False, trans_b=True)
    return _ref_tb(a, b, sizes)

@gmm_tb.register_fake
def _(a, b, sizes):
    return a.new_empty(a.shape[0], b.shape[1])

@torch.library.custom_op(f'{_LIB}::gmm_nn', mutates_args=())
def gmm_nn(a: torch.Tensor, b: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    if _use_kernel(a):
        return _gg_backend.gmm(a, b, _kernel_sizes(sizes), trans_a=False, trans_b=False)
    return _ref_nn(a, b, sizes)

@gmm_nn.register_fake
def _(a, b, sizes):
    return a.new_empty(a.shape[0], b.shape[2])

@torch.library.custom_op(f'{_LIB}::gmm_ta', mutates_args=())
def gmm_ta(a: torch.Tensor, b: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    if _use_kernel(a):
        return _gg_backend.gmm(a, b, _kernel_sizes(sizes), trans_a=True, trans_b=False)
    return _ref_ta(a, b, sizes)

@gmm_ta.register_fake
def _(a, b, sizes):
    return a.new_empty(sizes.shape[0], a.shape[1], b.shape[1])

def _tb_setup(ctx, inputs, output):
    (a, b, sizes) = inputs
    ctx.save_for_backward(a, b, sizes)

def _tb_backward(ctx, grad):
    (a, b, sizes) = ctx.saved_tensors
    grad = grad.contiguous()
    grad_a = gmm_nn(grad, b, sizes) if ctx.needs_input_grad[0] else None
    grad_b = gmm_ta(grad, a, sizes) if ctx.needs_input_grad[1] else None
    return (grad_a, grad_b, None)
gmm_tb.register_autograd(_tb_backward, setup_context=_tb_setup)

def grouped_swiglu(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    h = gmm_tb(x, w1, sizes)
    g = gmm_tb(x, w2, sizes)
    return gmm_tb(h * torch.nn.functional.silu(g), w3, sizes)
