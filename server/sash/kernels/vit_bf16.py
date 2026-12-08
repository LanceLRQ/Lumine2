"""BF16 epilogues for the vision encoder. Inputs and outputs are contiguous rows."""
import torch
import triton
import triton.language as tl


@triton.jit
def _vit_layer_norm(X, WEIGHT, BIAS, UPDATE, UPDATE_BIAS, OUT,
                    WIDTH: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
                    ADD_RESIDUAL: tl.constexpr, ROUND_BIAS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    off = row * WIDTH + col
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    if ADD_RESIDUAL:
        update = tl.load(UPDATE + off, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(UPDATE_BIAS + col, mask=mask, other=0.0).to(tl.float32)
        if ROUND_BIAS:
            # Native BF16 rounds each add. W8A16 historically adds in FP32.
            update = (update + bias).to(tl.bfloat16).to(tl.float32)
            x = x + update
        else:
            x = x + update + bias
        x = x.to(tl.bfloat16).to(tl.float32)
        tl.store(X + off, x, mask=mask)
    mean = tl.sum(x, axis=0) / WIDTH
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / WIDTH
    weight = tl.load(WEIGHT + col, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(BIAS + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + off, centered * tl.rsqrt(var + EPS) * weight + bias, mask=mask)


def fused_add_bias_layernorm_bf16(x, update, update_bias, weight, bias, *, out=None,
                                  eps=1e-6, round_bias=True):
    """Optionally add update + update_bias into x, then normalize into out."""
    if out is None:
        out = torch.empty_like(x)
    rows, width = x.shape
    _vit_layer_norm[(rows,)](
        x, weight, bias, update, update_bias, out, WIDTH=width,
        BLOCK=triton.next_power_of_2(width), EPS=eps,
        ADD_RESIDUAL=update is not None, ROUND_BIAS=round_bias,
    )
    return out


def fused_layernorm_bf16(x, weight, bias, eps=1e-6):
    return fused_add_bias_layernorm_bf16(x, None, None, weight, bias, eps=eps)


@triton.jit
def _vit_bias_gelu(X, BIAS, WIDTH: tl.constexpr, BLOCK: tl.constexpr, ROUND_BIAS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < WIDTH
    off = row * WIDTH + col
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(BIAS + col, mask=mask, other=0.0).to(tl.float32)
    v = x + bias
    if ROUND_BIAS:
        v = v.to(tl.bfloat16).to(tl.float32)
    arg = 0.7978845608028654 * (v + 0.044715 * v * v * v)
    # (1 + tanh(arg)) / 2 = sigmoid(2 * arg).
    tl.store(X + off, v * tl.sigmoid(2.0 * arg), mask=mask)


def fused_bias_gelu_bf16(x, bias, *, round_bias=True):
    """Apply tanh-approximate GELU to x + bias in the GEMM output buffer."""
    rows, width = x.shape
    tile = min(512, triton.next_power_of_2(width))
    _vit_bias_gelu[(rows, triton.cdiv(width, tile))](
        x, bias, WIDTH=width, BLOCK=tile, ROUND_BIAS=round_bias,
    )
    return x
