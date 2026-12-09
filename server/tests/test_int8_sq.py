"""SmoothQuant scale, W8A8 linear, and CUDA graph regression tests."""
import unittest

import torch
import torch.nn.functional as F

from sash.kernels.int8_sq import (
    Int8LinearWeight,
    compute_smooth_scale,
    fold_smooth_scale_into_gemma_norm,
    int8_sq_decode_linear,
    int8_sq_prefill_linear,
    quantize_linear_int8,
)


class SmoothQuantTests(unittest.TestCase):
    def test_scale_uses_channel_maxima_and_clamps_extremes(self):
        act_max = torch.tensor([16.0, 81.0, 0.0, 1e12, 0.0])
        weight = torch.tensor([[1.0, -16.0, 0.0, 0.0, 1e12],
                               [0.5, 0.25, 0.0, 0.0, 1.0]])
        scale = compute_smooth_scale(act_max, weight, alpha=0.75)
        expected = torch.tensor([8.0, 13.5, 0.00316227766, 1e3, 1e-3])
        torch.testing.assert_close(scale, expected)

    def test_folding_preserves_gemma_norm_linear_identity(self):
        gen = torch.Generator().manual_seed(13)
        x = torch.randn((5, 12), generator=gen)
        norm = torch.randn(12, generator=gen).bfloat16() * 0.1
        w = torch.randn((7, 12), generator=gen)
        smooth = torch.logspace(-1.5, 1.5, 12)
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

        folded = fold_smooth_scale_into_gemma_norm(norm, smooth)
        self.assertEqual(folded.dtype, torch.float32)
        original = F.linear(normalized * (1 + norm.float()), w)
        reconstructed = F.linear(normalized * (1 + folded), w * smooth)
        torch.testing.assert_close(reconstructed, original, atol=1e-4, rtol=0)

    def test_weight_quantization_rounds_per_row_and_stores_unfolded_inverse(self):
        w = torch.tensor([
            [254.0, -508.0, 0.0, 2e-14],
            [0.25, 3.0, 0.0, -2e-14],
            [-0.75, 1.0, 0.0, 0.0],
            [-254.0, 254.0, 0.0, 0.0],
        ]).t()
        smooth = torch.tensor([0.5, 2.0, 2.0, 0.5])
        expected = torch.tensor([
            [127, 0, -2, -127],
            [-127, 3, 1, 64],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], dtype=torch.int8)
        for folded in (True, False):
            with self.subTest(folded=folded):
                weight = quantize_linear_int8(w, smooth, folded=folded)
                torch.testing.assert_close(weight.w_i8, expected)
                torch.testing.assert_close(weight.w_scale, torch.tensor([1.0, 2.0, 1e-12, 1e-12]),
                                           atol=0, rtol=0)
                self.assertTrue(weight.w_i8.is_contiguous())
                self.assertTrue(weight.w_scale.is_contiguous())
                if folded:
                    self.assertIsNone(weight.smooth_inv)
                else:
                    expected_inv = torch.tensor([2.0, 0.5, 0.5, 2.0], dtype=torch.bfloat16)
                    torch.testing.assert_close(weight.smooth_inv, expected_inv)
                    self.assertTrue(weight.smooth_inv.is_contiguous())

    def test_identity_quantization_preserves_a_float32_projection(self):
        rng = torch.Generator().manual_seed(19)
        w = torch.randn((42, 64), generator=rng).bfloat16()
        x = torch.randn((7, 64), generator=rng).bfloat16()
        weight = quantize_linear_int8(w)
        self.assertIsNone(weight.smooth_inv)
        actual = int8_sq_prefill_linear(x, weight).float().flatten()
        expected = F.linear(x.float(), w.float()).flatten()
        self.assertGreater(F.cosine_similarity(actual, expected, dim=0).item(), 0.998)

    def test_cpu_linear_dequantizes_weight_and_preserves_shape(self):
        w_i8 = torch.tensor([[2, -3, 0], [-1, 4, 2]], dtype=torch.int8)
        w_scale = torch.tensor([0.5, 2.0])
        x = torch.tensor([[[1, 2, 3], [-2, 8, 6]]], dtype=torch.bfloat16)
        for inverse, values in (
            (None, [[-2, 26], [-14, 92]]),
            (torch.tensor([2.0, 0.5, 1.0], dtype=torch.bfloat16), [[0.5, 16], [-10, 64]]),
        ):
            weight = Int8LinearWeight(w_i8, w_scale, inverse)
            expected = torch.tensor(values, dtype=torch.bfloat16)
            for linear in (int8_sq_prefill_linear, int8_sq_decode_linear):
                with self.subTest(linear=linear.__name__, folded=inverse is None):
                    torch.testing.assert_close(linear(x, weight), expected[None])
                    torch.testing.assert_close(linear(x[0], weight), expected)


def reference_w8a8(x, weight):
    x = x.reshape(-1, x.shape[-1]).float().cpu()
    if weight.smooth_inv is not None:
        x = x * weight.smooth_inv.float().cpu()
    scale = (x.abs().amax(-1) / 127).clamp_min(1e-12)
    q = (x / scale[:, None]).round().clamp(-127, 127).int()
    dot = (q @ weight.w_i8.cpu().int().t()).float()
    return (dot * scale[:, None] * weight.w_scale.cpu()).bfloat16()


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda is not None,
                     "requires NVIDIA CUDA")
class SmoothQuantCudaTests(unittest.TestCase):
    def test_cuda_quantization_rounds_halfway_values_to_even(self):
        weight = Int8LinearWeight(torch.eye(8, dtype=torch.int8, device="cuda"),
                                  torch.tensor([1, 127 / 3.234375, 1, 1, 1, 1, 1, 1], device="cuda"))
        x = torch.tensor([
            [127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127],
            [3.234375, -1.6171875, 0, 0, 0, 0, 0, 0],
        ], dtype=torch.bfloat16, device="cuda")
        expected = torch.tensor([
            [127, 0, 2, 2, 0, -2, -2, -127],
            [3.234375, -63, 0, 0, 0, 0, 0, 0],
        ], dtype=torch.bfloat16)
        for linear in (int8_sq_prefill_linear, int8_sq_decode_linear):
            with self.subTest(linear=linear.__name__):
                torch.testing.assert_close(linear(x, weight).cpu(), expected, atol=0, rtol=0)

    def test_prefill_matches_integer_reference_for_padded_and_full_lengths(self):
        gen = torch.Generator().manual_seed(75)
        w = torch.randn((120, 520), generator=gen).bfloat16()
        x = torch.randn((1, 47, 520), generator=gen).bfloat16()
        x[0, 0] = 0
        smooth = torch.linspace(0.125, 2.0, 520)
        for folded in (True, False):
            weight_cuda = quantize_linear_int8(w.cuda(), smooth.cuda(), folded=folded)
            for m in (1, 4, 16, 17, 47):
                with self.subTest(folded=folded, m=m):
                    actual = int8_sq_prefill_linear(x[:, :m].cuda(), weight_cuda)
                    expected = reference_w8a8(x[:, :m], weight_cuda).unsqueeze(0)
                    torch.testing.assert_close(actual.cpu(), expected, atol=2e-3, rtol=8e-3)

    def test_prefill_uses_dequantized_weight_when_widths_are_unaligned(self):
        x = torch.tensor([[127.0, 0.5, -1.5]], dtype=torch.bfloat16, device="cuda")
        weight = Int8LinearWeight(torch.eye(3, dtype=torch.int8, device="cuda"),
                                  torch.ones(3, device="cuda"))
        torch.testing.assert_close(int8_sq_prefill_linear(x, weight), x, atol=0, rtol=0)

    def test_decode_split_k_matches_integer_reference_and_is_deterministic(self):
        gen = torch.Generator().manual_seed(76)
        w = torch.randn((123, 531), generator=gen).bfloat16()
        x = torch.randn((1, 4, 531), generator=gen).bfloat16()
        x[0, 1] = 0
        smooth = torch.linspace(0.125, 2.0, 531)
        for folded in (True, False):
            weight_cuda = quantize_linear_int8(w.cuda(), smooth.cuda(), folded=folded)
            for m in (1, 2, 3, 4):
                with self.subTest(folded=folded, m=m):
                    x_cuda = x[:, :m].cuda()
                    actual = int8_sq_decode_linear(x_cuda, weight_cuda)
                    repeated = int8_sq_decode_linear(x_cuda, weight_cuda)
                    self.assertTrue(torch.equal(actual, repeated))
                    expected = reference_w8a8(x[:, :m], weight_cuda).unsqueeze(0)
                    torch.testing.assert_close(actual.cpu(), expected, atol=2e-3, rtol=8e-3)

    def test_warmup_covers_new_lengths_and_unaligned_input_views(self):
        from sash.kernels import triton_jit_guard as guard

        x = torch.randn((65, 256), dtype=torch.bfloat16, device="cuda")
        offset = torch.randn((1 + x.numel(),), dtype=x.dtype, device=x.device)[1:].view_as(x)
        weight = quantize_linear_int8(x[:64], torch.ones(256, device=x.device), folded=True)
        guard.reset_guard()
        self.addCleanup(guard.reset_guard)
        int8_sq_prefill_linear(x[:6], weight)
        int8_sq_decode_linear(x[:1], weight)
        guard.arm_guard(strict=True)
        for m in (1, 4, 16, 17, 32, 65):
            int8_sq_prefill_linear(offset[:m], weight)
        for m in (2, 3, 4):
            int8_sq_decode_linear(offset[:m], weight)
        torch.cuda.synchronize()
        self.assertEqual(guard.snapshot()["post_warmup_new_specializations"], 0)

    def test_decode_replays_two_graphs_on_distinct_streams(self):
        w = torch.randn((128, 512), dtype=torch.bfloat16, device="cuda")
        weight = quantize_linear_int8(w, torch.ones(512, device=w.device), folded=False)
        x0 = torch.randn((4, 512), dtype=torch.bfloat16, device=w.device)
        x1 = torch.randn_like(x0)
        int8_sq_decode_linear(x0, weight)
        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        outputs = []
        for graph, x in zip(graphs, (x0, x1), strict=True):
            with torch.cuda.graph(graph):
                out = int8_sq_decode_linear(x, weight)
            outputs.append(out)

        x0.mul_(2)
        x1.mul_(3)
        expected = [int8_sq_decode_linear(x, weight) for x in (x0, x1)]
        torch.cuda.synchronize()
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        for graph, stream in zip(graphs, streams, strict=True):
            with torch.cuda.stream(stream):
                graph.replay()
        torch.cuda.synchronize()
        for actual, baseline in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual, baseline, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
