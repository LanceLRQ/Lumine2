"""Numerical parity and graph replay for the native BF16 vision encoder."""
import os
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F


@unittest.skipUnless(torch.cuda.is_available(), "CUDA or ROCm required")
class TestVitBF16(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def rand(self, *shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    def test_layer_norm_with_and_without_residual(self):
        from sash.kernels.vit_bf16 import fused_layernorm_bf16, fused_add_bias_layernorm_bf16

        x = self.rand(11, 1152)
        # Exercise epsilon and masked columns in the reduction.
        x[0].mul_(0.0001)
        weight, bias = self.rand(1152), self.rand(1152)
        update, update_bias = self.rand(*x.shape), self.rand(1152)
        out = fused_layernorm_bf16(x, weight, bias)
        ref = F.layer_norm(x, (1152,), weight, bias, 1e-6)
        torch.testing.assert_close(out, ref, rtol=0.008, atol=0.0001)

        expected_x = x + (update + update_bias)
        fused_add_bias_layernorm_bf16(x, update, update_bias, weight, bias, out=out)
        self.assertTrue(torch.equal(x, expected_x))
        ref = F.layer_norm(expected_x, (1152,), weight, bias, 1e-6)
        torch.testing.assert_close(out, ref, rtol=0.008, atol=0.0001)

        # The software W8A16 path historically accumulated all three operands in FP32.
        expected_x = (x.float() + update.float() + update_bias.float()).bfloat16()
        fused_add_bias_layernorm_bf16(x, update, update_bias, weight, bias, out=out,
                       round_bias=False)
        self.assertTrue(torch.equal(x, expected_x))

    def test_bias_gelu_unpadded(self):
        from sash.kernels.vit_bf16 import fused_bias_gelu_bf16

        x, bias = self.rand(13, 4304), self.rand(4304)
        ref = F.gelu(x + bias, approximate="tanh")
        software_x = x.clone()
        fused_bias_gelu_bf16(x, bias)
        torch.testing.assert_close(x, ref, rtol=0.008, atol=0.000002)
        ref = F.gelu(software_x.float() + bias.float(), approximate="tanh").bfloat16()
        fused_bias_gelu_bf16(software_x, bias, round_bias=False)
        torch.testing.assert_close(software_x, ref, rtol=0.008, atol=0.000002)

    @unittest.skipUnless(os.environ.get("MODEL_PATH"), "engine import requires MODEL_PATH")
    @torch.inference_mode()
    def test_model_graph_replays_fresh_pixels_and_eager_matches_reference(self):
        from sash import engine

        d, heads, ff, merge = 144, 2, 193, 2

        def weight(rows, cols):
            return self.rand(rows, cols) * (cols ** -0.5)

        blocks = [SimpleNamespace(
            n1w=1 + self.rand(d) * 0.1, n1b=self.rand(d) * 0.1,
            n2w=1 + self.rand(d) * 0.1, n2b=self.rand(d) * 0.1,
            qkv_fp8=weight(3 * d, d), qkv_b=self.rand(3 * d) * 0.1, qkv_s=None,
            proj_fp8=weight(d, d), proj_b=self.rand(d) * 0.1, proj_s=None,
            fc1_fp8=weight(ff, d), fc1_b=self.rand(ff) * 0.1, fc1_s=None,
            fc2_fp8=weight(d, ff), fc2_b=self.rand(d) * 0.1, fc2_s=None,
        ) for _ in range(2)]
        merged = merge * merge * d
        vit = SimpleNamespace(
            hidden=d, heads=heads, blocks=blocks, merge=merge, tp_sharded=False,
            patch_w=weight(d, 48), patch_b=self.rand(d), pos_emb=self.rand(16, d),
            mn_w=self.rand(d), mn_b=self.rand(d),
            mfc1_fp8=weight(merged, merged), mfc1_b=self.rand(merged), mfc1_s=None,
            mfc2_fp8=weight(64, merged), mfc2_b=self.rand(64), mfc2_s=None,
        )

        def reference(pixels, h, w):
            x = F.linear(pixels, vit.patch_w, vit.patch_b) + engine._vit_pos_embed(h, w, vit)
            cos, sin = engine._vit_rope(h, w, vit)
            for b in blocks:
                n = F.layer_norm(x, (d,), b.n1w, b.n1b, 1e-6)
                qkv = F.linear(n, b.qkv_fp8) + b.qkv_b
                q, k, v = qkv.reshape(h * w, 3, heads, d // heads).unbind(1)

                def rotate(t):
                    a, z = t.float().chunk(2, dim=-1)
                    return (t.float() * cos[:, None] + torch.cat((-z, a), -1) * sin[:, None]).bfloat16()

                q, k = rotate(q), rotate(k)
                att = F.scaled_dot_product_attention(
                    q.transpose(0, 1).float(), k.transpose(0, 1).float(), v.transpose(0, 1).float(),
                ).transpose(0, 1).reshape(h * w, d).bfloat16()
                x = x + (F.linear(att, b.proj_fp8) + b.proj_b)
                n = F.layer_norm(x, (d,), b.n2w, b.n2b, 1e-6)
                act = F.gelu(F.linear(n, b.fc1_fp8) + b.fc1_b, approximate="tanh")
                x = x + (F.linear(act, b.fc2_fp8) + b.fc2_b)
            x = F.layer_norm(x, (d,), vit.mn_w, vit.mn_b).reshape(-1, merged)
            x = F.gelu(F.linear(x, vit.mfc1_fp8) + vit.mfc1_b, approximate="tanh")
            return F.linear(x, vit.mfc2_fp8, vit.mfc2_b)

        with (patch.dict(engine._vit_rope_cache, clear=True),
              patch.dict(engine._vit_pos_cache, clear=True)):
            grid = torch.tensor([[1, 6, 10]])
            first, second = self.rand(60, 48), self.rand(60, 48)
            first_out = engine.vit_forward(first, grid, vit).clone()
            second_out = engine.vit_forward(second, grid, vit)
            self.assertEqual(len(vit._cuda_graph_cache), 1)
            self.assertFalse(torch.equal(first_out, second_out))
            eager = engine._vit_forward_eager(second, grid, vit)
            self.assertTrue(torch.equal(second_out, eager))
            small = self.rand(24, 48)
            got = engine.vit_forward(torch.cat((second, small)), torch.tensor([[1, 6, 10], [1, 4, 6]]), vit)
            want = torch.cat((reference(second, 6, 10), reference(small, 4, 6)))
            self.assertEqual(got.shape, want.shape)
            self.assertLess((got - want).float().norm().item() / want.float().norm().item(), 0.02)

            # Captured kernels read these external buffers even after four other
            # eager grids have evicted them from the shared position/rotary caches.
            tables = (weakref.ref(engine._vit_pos_cache[(6, 10)]),
                      *(weakref.ref(t) for t in engine._vit_rope_cache[(6, 10)]))
            for h, w in [(6, 12), (6, 14), (6, 16), (6, 18)]:
                engine._vit_pos_embed(h, w, vit)
                engine._vit_rope(h, w, vit)
            self.assertNotIn((6, 10), engine._vit_pos_cache)
            self.assertTrue(all(t() is not None for t in tables))
            replay = engine.vit_forward(first, grid, vit)
            self.assertTrue(torch.equal(replay, first_out))


if __name__ == "__main__":
    unittest.main()
