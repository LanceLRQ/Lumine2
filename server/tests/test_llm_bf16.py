"""BF16 language projections, GDN layouts, and MTP cache seeding."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class GDNLayoutTests(unittest.TestCase):
    def test_conv_split_projection_has_dense_channels(self):
        from sash.kernels.causal_conv1d_triton import causal_conv1d_fn

        torch.manual_seed(7)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for length in (1, 17):
                with self.subTest(device=device, length=length):
                    packed = torch.randn(2, length, 40, dtype=torch.bfloat16, device=device)
                    x = packed[:, :, :32].transpose(1, 2)
                    history = torch.randn(2, 32, 3, dtype=x.dtype, device=device)
                    weight = torch.randn(32, 4, dtype=x.dtype, device=device) * 0.25
                    out = causal_conv1d_fn(x, weight, activation="silu", initial_states=history)
                    ref = F.conv1d(torch.cat([history, x], -1).float(), weight[:, None].float(), groups=32)
                    torch.testing.assert_close(out, F.silu(ref).bfloat16(), atol=0.015625, rtol=0.01)
                    self.assertEqual(out.stride(), (32 * length, 1, 32))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gated_rms_preserves_bf16_and_strided_heads(self):
        from sash.kernels.kernels import fused_rms_norm_gated_bf16

        torch.manual_seed(17)
        packed = torch.randn(19, 4, 160, dtype=torch.bfloat16, device="cuda")
        x = packed[..., :64]
        z = packed[..., 80:144]
        weight = torch.randn(64, dtype=x.dtype, device=x.device)
        norm = (x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()).bfloat16()
        ref = (norm * weight * F.silu(z.float()).bfloat16()).flatten(1)
        actual = fused_rms_norm_gated_bf16(x, z, weight)
        torch.testing.assert_close(actual, ref, rtol=0.008, atol=1e-3)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MODEL_PATH"), "CUDA and MODEL_PATH required")
class Bf16EngineTests(unittest.TestCase):
    def test_prefill_and_speculative_decode_match_bf16_layer(self):
        from sash import engine
        from sash.kernels.kv_backend import ContigBF16Backend

        torch.manual_seed(22)
        dtype = torch.bfloat16
        def rand(*shape):
            return torch.randn(shape, dtype=dtype, device="cuda")

        hidden, dim = 128, 256
        layer = SimpleNamespace(
            norm1=rand(hidden) * 0.1, norm2=rand(hidden) * 0.1,
            qn=rand(dim) * 0.1, kn=rand(dim) * 0.1,
            qkv_fp8=rand(4 * dim, hidden) / hidden ** 0.5, qkv_s=None,
            o_fp8=rand(hidden, dim) / dim ** 0.5, o_s=None,
            gateup_fp8=rand(2 * hidden, hidden) / hidden ** 0.5, gateup_s=None,
            down_fp8=rand(hidden, hidden) / hidden ** 0.5, down_s=None,
        )
        w = SimpleNamespace(layers=[layer], norm=rand(hidden) * 0.1, weight_dtype="bf16")
        backend = ContigBF16Backend(engine._ARCH_PROFILE, 1, 1, dim, dtype)
        ex = SimpleNamespace(w=w, kv_backend=backend, kv={0: backend.alloc(32, "cuda")},
                             kv_seq=torch.zeros(1, dtype=torch.int32, device="cuda"))
        x = rand(1, 4, hidden)
        cos = torch.ones(4, 64, device="cuda", dtype=dtype)
        sin = torch.zeros_like(cos)
        def norm(x, weight):
            inv = (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            return (x.float() * inv).bfloat16() * (1 + weight)

        q, gate, k, v = F.linear(norm(x, layer.norm1), layer.qkv_fp8).chunk(4, -1)
        a = F.scaled_dot_product_attention(norm(q, layer.qn), norm(k, layer.kn), v, is_causal=True)
        residual = x + F.linear((a.float() * gate.float().sigmoid()).bfloat16(), layer.o_fp8)
        gate, up = F.linear(norm(residual, layer.norm2), layer.gateup_fp8).chunk(2, -1)
        ref = residual + F.linear((F.silu(gate.float()) * up.float()).bfloat16(), layer.down_fp8)
        with patch.multiple(engine, ATTN_LAYERS={0}, LOCAL_Q_HEADS=1, LOCAL_KV_HEADS=1,
                            HEAD_DIM=dim, ROT_DIMS=64, is_fused_fp8_decode_enabled=lambda _: True):
            prefill = engine._prefill_layers(x.clone(), ex, cos, sin, 0, keep_tail=4)
            decoded = engine.decode_trunk_forward(x.clone(), w, ex, cos, sin)
        torch.testing.assert_close(prefill, ref, atol=0.035, rtol=0.02)
        torch.testing.assert_close(decoded, norm(ref, w.norm), atol=0.035, rtol=0.02)

    def test_mtp_prefill_stores_key_value_from_next_embedding(self):
        from sash import engine

        torch.manual_seed(31)
        hidden, dim = 64, 256
        def rand(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        def norm(x, weight):
            inv = (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            return (x.float() * inv).bfloat16() * (1 + weight)

        mtp = SimpleNamespace(
            pre_fc_norm_e=rand(hidden) * 0.1, pre_fc_norm_h=rand(hidden) * 0.1,
            fc_fp8=rand(hidden, 2 * hidden) / (2 * hidden) ** 0.5, fc_s=None,
            norm1=rand(hidden) * 0.1, qn=rand(dim) * 0.1, kn=rand(dim) * 0.1,
            qkv_fp8=rand(4 * dim, hidden) / hidden ** 0.5, qkv_s=None)
        w = SimpleNamespace(mtp=mtp, norm=rand(hidden) * 0.1, embed=rand(5, hidden), weight_dtype="bf16")
        cache = torch.zeros(1, 8, 1, dim, dtype=torch.bfloat16, device="cuda")
        ex = SimpleNamespace(w=w, mtp_kc=cache.clone(), mtp_vc=cache.clone(), mtp_max_len=8,
                             mtp_seq=torch.tensor([2], dtype=torch.int32, device="cuda"), _mtp_seq_cpu=2)
        x = rand(1, 5, hidden)
        ids = torch.arange(5, device="cuda")[None]
        e = w.embed[ids]
        cos = torch.ones(5, 64, dtype=x.dtype, device=x.device)
        sin = torch.zeros_like(cos)
        h = norm(x[:, 1:4], w.norm)
        fc = F.linear(torch.cat([norm(e[:, 2:], mtp.pre_fc_norm_e), norm(h, mtp.pre_fc_norm_h)], -1),
                      mtp.fc_fp8)
        _, _, k, v = F.linear(norm(fc, mtp.norm1), mtp.qkv_fp8).chunk(4, -1)
        with patch.multiple(engine, LOCAL_Q_HEADS=1, LOCAL_KV_HEADS=1, HEAD_DIM=dim):
            torch.testing.assert_close(engine._mtp_fc(h, ids[:, 2:], ex), fc)
            count = engine._populate_mtp_prefill_chunk(ex, e, x, cos, sin, 3)
        self.assertEqual((count, ex._mtp_seq_cpu, ex.mtp_seq.item()), (3, 5, 5))
        torch.testing.assert_close(ex.mtp_kc[0, 2:5, 0], norm(k, mtp.kn)[0], rtol=0.01, atol=0.01)
        torch.testing.assert_close(ex.mtp_vc[0, 2:5, 0], v[0])


if __name__ == "__main__":
    unittest.main()
