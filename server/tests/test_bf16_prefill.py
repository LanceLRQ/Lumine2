"""Prefill callers opt in separately to opening-grammar logits and hidden states."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F


@unittest.skipUnless(os.environ.get("MODEL_PATH") and torch.cuda.is_available(),
                     "engine geometry and CUDA required")
class PrefillTests(unittest.TestCase):
    def test_hidden_tail_crosses_chunk_boundary_and_preserves_continuation_logits(self):
        from sash import engine

        torch.manual_seed(12)
        dim = engine.HIDDEN
        vocab = 31
        weight = torch.randn(vocab, dim, device=engine.DEVICE, dtype=torch.bfloat16)
        w = SimpleNamespace(embed=weight, lm_fp8=weight, lm_s=None, vit=None, layers=[],
                            norm=torch.rand_like(weight[0]), weight_dtype="bf16")
        ex = object.__new__(engine.GraphExecutor)
        ex.w, ex.max_len, ex.tp_ctx = w, 64, None
        ex.kv_seq = torch.zeros(1, device=weight.device, dtype=torch.int32)
        ex._prefill_hidden = torch.empty_like(weight[:1]).unsqueeze(0)
        from sash.kernels.action_grammar_gpu import DeviceActionGrammar
        grammar = object.__new__(DeviceActionGrammar)
        ex.action_grammar = grammar
        grammar.sparse_head, grammar.vocab = True, vocab
        grammar.initial_ids = torch.tensor([13, 18], device=weight.device)
        grammar.initial_w = weight.index_select(0, grammar.initial_ids)
        ids = torch.arange(1, 8, device=weight.device).unsqueeze(0)
        expected = engine.gemma_norm(F.embedding(ids, weight), w.norm)
        with patch.object(engine, "PREFILL_CHUNK", 4), patch.object(engine, "MTP_LOCAL_PREFILL", False):
            req = engine.Req()
            logits, tail = ex.prefill(req, ids, keep_hidden_tail=5)
            torch.testing.assert_close(tail, expected[:, -5:], atol=0, rtol=0)
            torch.testing.assert_close(ex._prefill_hidden, expected[:, -1:], atol=0, rtol=0)
            torch.testing.assert_close(logits, F.linear(expected[:, -1:], weight), atol=0, rtol=0)
            self.assertEqual(req.pos, 7)
            more, deferred = ex.prefill(req, ids[:, :1])
            self.assertIsNone(deferred)
            torch.testing.assert_close(more, F.linear(expected[:, :1], weight), atol=0, rtol=0)
            opening, _ = ex.prefill(req, ids[:, :1], reply_start=True)
            want = torch.full_like(more, -1e30)
            want[..., grammar.initial_ids] = more[..., grammar.initial_ids]
            torch.testing.assert_close(opening, want, atol=0, rtol=0)
            # The first-token mask runs outside the engine's inference_mode.
            from sash.protocol.action_only import mask_reasoning_logits
            masked = mask_reasoning_logits(opening.float(), torch.tensor(True, device=weight.device),
                                           grammar.initial_ids[:1])
            self.assertEqual(masked[..., grammar.initial_ids[0]].item(), torch.tensor(-1e30).item())
            with self.assertRaises(ValueError):
                ex.prefill(req, ids, keep_hidden_tail=-1)
            self.assertEqual(req.pos, 9)
