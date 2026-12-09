"""SmoothQuant W8A8 linear layers with row-wise activation and weight scales."""
from dataclasses import dataclass
from math import prod

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # CPU tools can quantize and inspect weights without Triton.
    triton = None


@dataclass(frozen=True, slots=True)
class Int8LinearWeight:
    w_i8: torch.Tensor       # Contiguous INT8 [N, K].
    w_scale: torch.Tensor    # Contiguous FP32 [N].
    smooth_inv: torch.Tensor | None = None  # Contiguous BF16 [K] when unfolded.


def compute_smooth_scale(act_max: torch.Tensor, weight_bf16: torch.Tensor,
                         alpha: float = 0.5) -> torch.Tensor:
    """Balance the input-channel ranges of activations and a linear weight."""
    act = act_max.float().clamp_min(1e-5).pow(alpha)
    weight = weight_bf16.float().abs().amax(dim=0).clamp_min(1e-5).pow(1 - alpha)
    return (act / weight).clamp(1e-3, 1e3)


def fold_smooth_scale_into_gemma_norm(norm_weight: torch.Tensor,
                                     smooth_scale: torch.Tensor) -> torch.Tensor:
    """Preserve the Gemma RMSNorm convention of applying 1 + weight."""
    return (1 + norm_weight.float()) / smooth_scale.float() - 1


@torch.no_grad()
def quantize_linear_int8(weight_bf16: torch.Tensor, smooth_scale: torch.Tensor | None = None, *,
                         folded: bool = False) -> Int8LinearWeight:
    """Apply the input-channel scale, then symmetrically quantize each output row."""
    scaled = weight_bf16.to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)
    smooth_inv = None
    if smooth_scale is not None:
        smooth_scale = smooth_scale.float()
        scaled.mul_(smooth_scale)
        if not folded:
            smooth_inv = smooth_scale.reciprocal().to(torch.bfloat16).contiguous()
    w_scale = (scaled.abs().amax(dim=1) / 127).clamp_min_(1e-12)
    w_i8 = scaled.div_(w_scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
    return Int8LinearWeight(w_i8, w_scale, smooth_inv)


if triton is not None:
    @triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["X", "Inv"])
    def _quant_row_i8_kernel(X, Inv, Xq, Scale, M, K: tl.constexpr, BLOCK_K: tl.constexpr,
                             HAS_SMOOTH_INV: tl.constexpr):
        row = tl.program_id(0)
        k = tl.arange(0, BLOCK_K)
        values = tl.load(X + row.to(tl.int64) * K + k, (row < M) & (k < K), 0).to(tl.float32)
        if HAS_SMOOTH_INV:
            values *= tl.load(Inv + k, k < K, 0).to(tl.float32)
        scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), 0), 127.0), 1e-12)
        q = libdevice.rint(tl.div_rn(values, scale))
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        tl.store(Xq + row.to(tl.int64) * K + k, q.to(tl.int8), k < K)
        tl.store(Scale + row, scale)

    @triton.jit(do_not_specialize=["M"])
    def _int8w_bf16a_decode_tc_kernel(Xq, Wq, XScale, WScale, Out, M,
                                      N: tl.constexpr, K: tl.constexpr, SPLIT_K: tl.constexpr,
                                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        split = tl.program_id(1)
        m = tl.arange(0, 16)
        n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.full((16, BLOCK_N), 0, tl.int32)

        k_per_split: tl.constexpr = tl.cdiv(K, SPLIT_K * BLOCK_K) * BLOCK_K
        start = split * k_per_split
        end = tl.minimum(start + k_per_split, K)
        for base in range(start, end, BLOCK_K):
            k = base + tl.arange(0, BLOCK_K)
            x = tl.load(Xq + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0)
            w = tl.load(Wq + n[:, None] * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0)
            acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.int32)

        mask = (m[:, None] < M) & (n[None, :] < N)
        if SPLIT_K == 1:
            sa = tl.load(XScale + m, m < M, 0)
            sw = tl.load(WScale + n, n < N, 0)
            values = acc.to(tl.float32) * sa[:, None] * sw[None, :]
            tl.store(Out + m[:, None] * N + n[None, :], values.to(tl.bfloat16), mask)
        else:
            offsets = (split * M + m[:, None]) * N + n[None, :]
            tl.store(Out + offsets, acc.to(tl.float32), mask)

    @triton.jit(do_not_specialize_on_alignment=["WScale"])
    def _dequant_i32_bf16_kernel(Accum, XScale, WScale, Out, N: tl.constexpr, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        offsets = row.to(tl.int64) * N + n
        value = tl.load(Accum + offsets, n < N, 0).to(tl.float32)
        scale_x = tl.load(XScale + row)
        scale_w = tl.load(WScale + n, n < N, 0)
        tl.store(Out + offsets, (value * scale_x * scale_w).to(tl.bfloat16), n < N)

    @triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["WScale"])
    def _int8_splitk_reduce_kernel(Accum, XScale, WScale, Out, M, N: tl.constexpr,
                                   SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        offsets = row.to(tl.int64) * N + n
        value = tl.load(Accum + offsets, n < N, 0).to(tl.float32)
        # A fixed reduction order keeps replay results identical across launches.
        for split in tl.static_range(1, SPLIT_K):
            value += tl.load(Accum + split * M * N + offsets, n < N, 0)
        scale_x = tl.load(XScale + row)
        scale_w = tl.load(WScale + n, n < N, 0)
        tl.store(Out + offsets, (value * scale_x * scale_w).to(tl.bfloat16), n < N)


def _dequantized_linear(x: torch.Tensor, weight: Int8LinearWeight) -> torch.Tensor:
    x = x.float()
    if weight.smooth_inv is not None:
        x = x * weight.smooth_inv.float()
    w = weight.w_i8.float() * weight.w_scale[:, None]
    return F.linear(x, w).to(torch.bfloat16)


def _int8_linear(x: torch.Tensor, weight: Int8LinearWeight, *, decode: bool) -> torch.Tensor:
    m = prod(x.shape[:-1])
    n, k = weight.w_i8.shape
    if x.shape[-1] != k:
        raise ValueError(f"SmoothQuant input width {x.shape[-1]} does not match weight width {k}")
    if triton is None or not x.is_cuda or torch.version.cuda is None or not (m and n and k):
        return _dequantized_linear(x, weight)

    decode = decode and m <= 4
    if not decode and (n % 8 or k % 8 or weight.w_i8.data_ptr() % 4):
        return _dequantized_linear(x, weight)

    x2d = x.reshape(m, k).contiguous()
    # _int_mm needs M > 16. The quantizer writes zeros for the padded rows.
    rows = m if decode or m > 16 else 32
    x_q = torch.empty((rows, k), device=x.device, dtype=torch.int8)
    x_scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    quant_block = triton.next_power_of_2(k)
    _quant_row_i8_kernel[(rows,)](x2d, weight.smooth_inv, x_q, x_scale, m, k, quant_block,
                                 weight.smooth_inv is not None, num_warps=16 if quant_block > 4096 else 4)

    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=torch.bfloat16)
    if decode:
        block_n, block_k = 64, 128
        # SM86: narrow projections need more independent tiles than gate/up.
        splits = min(4 if n <= 4096 else (2 if n <= 12352 else 1), triton.cdiv(k, block_k))
        partials = out
        if splits > 1:
            # Stream-local allocation lets each captured graph own its partials.
            partials = torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
        _int8w_bf16a_decode_tc_kernel[(triton.cdiv(n, block_n), splits)](
            x_q, weight.w_i8, x_scale, weight.w_scale, partials, m,
            n, k, splits, block_n, block_k, num_warps=4, num_stages=2,
        )
        if splits > 1:
            _int8_splitk_reduce_kernel[(m, triton.cdiv(n, 256))](
                partials, x_scale, weight.w_scale, out, m, n, splits, 256, num_warps=4)
    else:
        accum = torch._int_mm(x_q, weight.w_i8.t())
        _dequant_i32_bf16_kernel[(m, triton.cdiv(n, 256))](
            accum, x_scale, weight.w_scale, out, n, 256, num_warps=4)
    return out


def int8_sq_prefill_linear(x: torch.Tensor, weight: Int8LinearWeight) -> torch.Tensor:
    """Apply an INT8 SmoothQuant linear layer with cuBLAS integer matmul."""
    return _int8_linear(x, weight, decode=False)


def int8_sq_decode_linear(x: torch.Tensor, weight: Int8LinearWeight) -> torch.Tensor:
    """Apply a deterministic Split-K INT8 matmul to up to four decode tokens."""
    return _int8_linear(x, weight, decode=True)
