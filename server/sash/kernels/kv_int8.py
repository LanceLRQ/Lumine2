"""Per-token, per-head symmetric INT8 KV for single-request contiguous caches."""
import torch
import triton
import triton.language as tl


@triton.jit
def _quant_store(x, payload, scale_ptr, dims, mask):
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 127.0, 1e-8)
    normalized = x / scale
    rounded = tl.where(normalized >= 0, normalized + 0.5, normalized - 0.5)
    clamped = tl.minimum(tl.maximum(rounded, -127.0), 127.0)
    tl.store(payload + dims, clamped.to(tl.int8), mask)
    tl.store(scale_ptr, scale)


@triton.jit(do_not_specialize=["START", "stride_kt", "stride_vt"])
def _append(K, V, KC, VC, KS, VS, START, stride_kt, stride_vt,
            CAP: tl.constexpr, KH: tl.constexpr, D: tl.constexpr,
            BD: tl.constexpr, DEVICE_START: tl.constexpr):
    t, h = tl.program_id(0), tl.program_id(1)
    start = tl.load(START) if DEVICE_START else START
    pos = start + t
    if pos >= CAP:
        return
    row = pos.to(tl.int64) * KH + h
    d = tl.arange(0, BD)
    k = tl.load(K + t.to(tl.int64) * stride_kt + h * D + d, d < D, 0).to(tl.float32)
    v = tl.load(V + t.to(tl.int64) * stride_vt + h * D + d, d < D, 0).to(tl.float32)
    _quant_store(k, KC + row * D, KS + row, d, d < D)
    _quant_store(v, VC + row * D, VS + row, d, d < D)


def append(cache, k, v, start):
    _, t, kh, d = k.shape
    _append[(t, kh)](k, v, *cache, start, k.stride(1), v.stride(1),
                     cache[0].size(1), kh, d, triton.next_power_of_2(d),
                     isinstance(start, torch.Tensor), num_warps=4)


@triton.jit(do_not_specialize=["START", "T", "stride_qt"])
def _attend(Q, KC, VC, KS, VS, START, OUT, LSE, T, stride_qt,
            CAP: tl.constexpr, H: tl.constexpr, KH: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, SPLITS: tl.constexpr, DECODE: tl.constexpr):
    """Prefill groups query positions; decode groups query heads sharing one KV head."""
    rows = tl.arange(0, BM)
    d = tl.arange(0, BD)
    if DECODE:
        split, kh, t = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        h = kh * (H // KH) + rows
        valid_q = rows < (H // KH)
        query_row = t.to(tl.int64) * stride_qt + h * D
        out_row = (t * H + h) * SPLITS + split
        end = tl.minimum(tl.load(START) + t + 1, CAP)
        # Only traverse active blocks (including the speculative token's causal suffix).
        blocks = tl.cdiv(end, BN)
        per_split = tl.cdiv(blocks, SPLITS)
        lo = split * per_split * BN
        hi = tl.minimum(lo + per_split * BN, end)
    else:
        t = tl.program_id(0) * BM + rows
        h = tl.program_id(1)
        kh = h // (H // KH)
        valid_q = t < T
        query_row = t.to(tl.int64) * stride_qt + h * D
        out_row = t * H + h
        lo = 0
        hi = START + tl.minimum((tl.program_id(0) + 1) * BM, T)

    q = tl.load(Q + query_row[:, None] + d[None, :],
                valid_q[:, None] & (d[None, :] < D), 0)
    mx = tl.full((BM,), -float("inf"), tl.float32)
    mass = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)
    for base in range(lo, hi, BN):
        n = base + tl.arange(0, BN)
        row = n.to(tl.int64) * KH + kh
        off = row[:, None] * D + d[None, :]
        valid = (n < hi)[:, None] & (d < D)[None, :]
        k = tl.load(KC + off, valid, 0).to(tl.float32)
        ks = tl.load(KS + row, n < hi, 0)
        k = (k * ks[:, None]).to(q.dtype)
        scores = tl.dot(q, tl.trans(k)) * ((D ** -0.5) * 1.4426950408889634)
        if DECODE:
            visible = (n < hi)[None, :]
        else:
            visible = ((n < hi)[None, :] & (n[None, :] <= START + t[:, None]))
        scores = tl.where(visible, scores, -float("inf"))
        new_mx = tl.maximum(mx, tl.max(scores, 1))
        m_safe = tl.where(new_mx == -float("inf"), 0.0, new_mx)
        p = tl.where(visible, tl.exp2(scores - m_safe[:, None]), 0.0)
        alpha = tl.where(new_mx == -float("inf"), 1.0, tl.exp2(mx - m_safe))
        mass = mass * alpha + tl.sum(p, 1)
        v = tl.load(VC + off, valid, 0).to(tl.float32)
        vs = tl.load(VS + row, n < hi, 0)
        v = (v * vs[:, None]).to(q.dtype)
        acc = tl.dot(p.to(q.dtype), v, acc * alpha[:, None])
        mx = new_mx
    # Empty decode splits write zero and -inf, so the parallel merge ignores them.
    out = acc / tl.where(mass > 0, mass, 1.0)[:, None]
    tl.store(OUT + out_row[:, None].to(tl.int64) * D + d[None, :], out,
             valid_q[:, None] & (d[None, :] < D))
    if DECODE:
        lse_val = tl.where(mass > 0, mx + tl.log2(mass), -float("inf"))
        tl.store(LSE + out_row, lse_val, valid_q)


@triton.jit
def _merge(PART, LSE, OUT, D: tl.constexpr, BD: tl.constexpr,
           SPLITS: tl.constexpr, BS: tl.constexpr):
    row = tl.program_id(0)
    s, d = tl.arange(0, BS), tl.arange(0, BD)
    part_row = row * SPLITS + s
    lse = tl.load(LSE + part_row, s < SPLITS, -float("inf"))
    weights = tl.exp2(lse - tl.max(lse, 0))
    partial = tl.load(PART + part_row[:, None].to(tl.int64) * D + d[None, :],
                      (s < SPLITS)[:, None] & (d < D)[None, :], 0)
    out = tl.sum(partial * weights[:, None], 0) / tl.sum(weights, 0)
    tl.store(OUT + row.to(tl.int64) * D + d, out, d < D)


def attention(q, cache, start, splits=1):
    _, t, h, d = q.shape
    kh = cache[0].size(2)
    bd = max(16, triton.next_power_of_2(d))
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    decode = isinstance(start, torch.Tensor)
    if decode:
        partial = torch.empty((t, h, splits, d), device=q.device, dtype=torch.float32)
        lse = torch.empty((t, h, splits), device=q.device, dtype=torch.float32)
        bm = max(16, triton.next_power_of_2(h // kh))
        grid = (splits, kh, t)
    else:
        partial, lse = out, out  # LSE is unused in the prefill specialization.
        bm = 32
        grid = (triton.cdiv(t, bm), h)
    # One 32-key pipeline stage fits GA102 shared memory even for D=256.
    _attend[grid](q, *cache, start, partial, lse, t, q.stride(1),
                  cache[0].size(1), h, kh, d, bd, bm, 32, splits, decode, num_warps=4, num_stages=1)
    if decode:
        _merge[(t * h,)](partial, lse, out, d, bd, splits, triton.next_power_of_2(splits))
    return out
