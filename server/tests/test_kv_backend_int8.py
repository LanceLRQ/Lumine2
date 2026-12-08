"""Numerical and lifecycle regression tests for the contiguous INT8 KV cache."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from sash import config
from sash.kernels.arch_profile import resolve_arch_profile
from sash.kernels.kv_backend import make_kv_backend


def backend(dtype=torch.bfloat16, kv_dtype="int8"):
    arch = resolve_arch_profile((8, 6), sm_count=82, kv_heads=2, env={})
    return make_kv_backend(arch, 8, 2, 256, dtype, kv_dtype)


def reference_quant(x):
    scales = (x.float().abs().amax(-1) / 127).clamp_min(1e-8)
    return (x.float() / scales[..., None]).round().to(torch.int8), scales


def reference_attention(q, k, v):
    # Apply the bottom-right causal mask to a chunk of new queries.
    start = k.size(1) - q.size(1)
    mask = torch.arange(k.size(1)) <= torch.arange(start, k.size(1))[:, None]
    k, v = (x.float().transpose(1, 2).repeat_interleave(4, 1) for x in (k, v))
    scores = q.float().transpose(1, 2) @ k.transpose(2, 3) / 16
    return (scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v).transpose(1, 2)


class Int8CacheTests(unittest.TestCase):
    def test_selection_and_config(self):
        config.validate({"KV_CACHE_DTYPE": "int8"})
        self.assertEqual(backend().kind, "contig_int8")
        self.assertEqual(backend(kv_dtype="auto").kind, "contig_bf16")
        with self.assertRaisesRegex(ValueError, "KV_CACHE_DTYPE"):
            config.validate({"KV_CACHE_DTYPE": "uint8"})

    def test_storage_slide_rotate_and_snapshot(self):
        cache = backend(torch.float32)
        gen = torch.Generator().manual_seed(89)
        k, v = [torch.randn(1, 67, 2, 256, generator=gen) for _ in range(2)]
        k[:, 7, 0] = 0
        v[:, 9, 1] *= 32
        kq, ks = reference_quant(k)
        vq, vs = reference_quant(v)
        ex = SimpleNamespace(kv={3: cache.alloc(72, "cpu")})
        for dst, src in zip(ex.kv[3], (kq, vq, ks, vs), strict=True):
            self.assertEqual(dst.dtype, src.dtype)
            self.assertEqual(dst.shape, (1, 72, *src.shape[2:]))
            dst[:, :67].copy_(src)
        snap = cache.snapshot_state(ex, 67)

        # Rotate only the first half of D, changing the max and therefore the scale.
        def spin_back(x, start, end, cos, sin):
            rotated = x[0, start:end, :, :128]
            left, right = rotated.chunk(2, -1)
            rotated.copy_(rotated * cos + torch.cat((right, -left), -1) * sin)
        ex._spin_back = spin_back
        ex._spinback_factors = lambda count: (0.6, 0.8)
        for offset, drop, rotate in ((2, 3, 0), (1, 4, 1), (5, 0, 1), (1, 65, 0)):
            with self.subTest(offset=offset, drop=drop, rotate=rotate):
                cache.restore_state(ex, snap)
                cache.slide_and_rotate(ex, offset, 67, drop, rotate)
                ck, cv, cs, cvs = ex.kv[3]
                seq = 67 - drop
                idx = torch.cat((torch.arange(offset), torch.arange(offset + drop, 67)))
                torch.testing.assert_close(cv[:, :seq], vq[:, idx], rtol=0, atol=0)
                torch.testing.assert_close(cvs[:, :seq], vs[:, idx], rtol=0, atol=0)
                expected = k[:, idx].clone()
                if rotate:
                    left = expected[:, offset:, :, :64].clone()
                    right = expected[:, offset:, :, 64:128].clone()
                    expected[:, offset:, :, :64] = left * 0.6 + right * 0.8
                    expected[:, offset:, :, 64:128] = right * 0.6 - left * 0.8
                actual = ck[:, :seq].float() * cs[:, :seq, :, None]
                self.assertGreater(F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0).item(), 0.999)
                if rotate:
                    # At least one row needs a larger range after this rotation.
                    self.assertTrue((cs[:, offset:seq] > ks[:, idx[offset:]] * 1.01).any())
                query = torch.randn(1, 3, 8, 256, generator=gen)
                query = query[:, :min(seq, query.size(1))]
                attention = reference_attention(query, actual, cv[:, :seq].float() * cvs[:, :seq, :, None])
                baseline = reference_attention(query, expected, v[:, idx])
                self.assertGreater(F.cosine_similarity(attention, baseline, dim=-1).min().item(), 0.999)
        cache.reset(ex)
        self.assertTrue(all(torch.count_nonzero(x) == 0 for x in ex.kv[3]))
        cache.restore_state(ex, snap)
        for actual, expected in zip(ex.kv[3], (kq, vq, ks, vs), strict=True):
            torch.testing.assert_close(actual[:, :67], expected, rtol=0, atol=0)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for Triton and graph replay")
class Int8CudaTests(unittest.TestCase):
    def test_warmup_covers_new_lengths_and_packed_token_strides(self):
        from sash.kernels import triton_jit_guard as guard

        cache = backend()
        ex = SimpleNamespace(kv={0: cache.alloc(256, "cuda")})
        guard.reset_guard()
        self.addCleanup(guard.reset_guard)
        cache.warmup_attn_splits(ex)
        guard.arm_guard(strict=True)
        packed = torch.zeros((1, 128, 12, 256), device="cuda", dtype=torch.bfloat16)
        for start, n in ((16, 17), (33, 32), (65, 1), (66, 4)):
            q, k, v = packed[:, :n].split((8, 2, 2), 2)
            cache.prefill_attn(ex, 0, q, k, v, start)
            if n <= 4:
                cache.decode_attn(ex, 0, q, k, v, torch.tensor([start], device="cuda", dtype=torch.int32))
        torch.cuda.synchronize()
        self.assertEqual(guard.snapshot()["post_warmup_new_specializations"], 0)

    def test_chunked_attention_quantization_and_graph_replay(self):
        cache = backend()
        ex = SimpleNamespace(kv={0: cache.alloc(321, "cuda")})
        gen = torch.Generator().manual_seed(90)
        q, k, packed_v = [torch.randn(1, 320, h, 256, generator=gen).bfloat16()
                          for h in (8, 2, 6)]
        v = packed_v[:, :, 4:]  # Runtime V is a noncontiguous view of packed QKV.
        k[:, 16, 0] = 0
        v[:, 5, 1] *= 16
        qg, kg = q.cuda(), k.cuda()
        vg = packed_v.cuda()[:, :, 4:]
        pos = 0
        for n in (37, 116, 156, 3):
            sl = slice(pos, pos + n)
            out = cache.prefill_attn(ex, 0, qg[:, sl], kg[:, sl], vg[:, sl], pos)
            pos += n
            self.assertGreater(F.cosine_similarity(out.cpu().float(), reference_attention(
                q[:, sl], k[:, :pos], v[:, :pos]), dim=-1).min().item(), 0.999)
        q4, k4, v4 = (x[:, pos:pos + 4].clone() for x in (qg, kg, vg))
        length = torch.tensor([pos], dtype=torch.int32, device="cuda")
        cache.decode_attn(ex, 0, q4, k4, v4, length)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = cache.decode_attn(ex, 0, q4, k4, v4, length)
        for n in (312, 316):
            sl = slice(n, n + 4)
            for dst, src in zip((q4, k4, v4), (qg, kg, vg)):
                dst.copy_(src[:, sl])
            length.fill_(n)
            graph.replay()
            expected = reference_attention(q[:, sl], k[:, :n + 4], v[:, :n + 4])
            self.assertGreater(F.cosine_similarity(result.cpu().float(), expected, dim=-1).min().item(), 0.999)
        for data, quant, scale in ((k, ex.kv[0][0], ex.kv[0][2]), (v, ex.kv[0][1], ex.kv[0][3])):
            expected_q, expected_s = reference_quant(data)
            torch.testing.assert_close(scale[:, :320].cpu(), expected_s)
            # At exact half-way values a one-ULP division error can break ties.
            torch.testing.assert_close(quant[:, :320].cpu(), expected_q, atol=1, rtol=0)
            self.assertEqual(torch.count_nonzero(quant[:, 320:]).item(), 0)


if __name__ == "__main__":
    unittest.main()
