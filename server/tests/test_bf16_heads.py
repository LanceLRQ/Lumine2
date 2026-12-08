"""BF16 LM heads preserve vocabulary coordinates without a second reasoning head."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import config


class BF16HeadTests(unittest.TestCase):
    def test_load_shortlists_keeps_only_reasoning_ids(self):
        # The engine imports GPU extensions and model geometry at module scope.
        engine = ROOT / "sash" / "engine.py"
        tree = ast.parse(engine.read_text())
        tree.body = [node for node in tree.body if getattr(node, "name", "") in
                     ("_load_draft_head", "_load_reasoning_draft_head")]
        vocab = 12
        w = SimpleNamespace(lm_fp8=torch.arange(vocab * 4).view(vocab, 4).bfloat16(), lm_s=None)
        with tempfile.TemporaryDirectory() as tmp:
            action, reason = Path(tmp) / "action.json", Path(tmp) / "reason.json"
            action.write_text(json.dumps({"ids": [8, 1]}))
            reason.write_text(json.dumps({"ids": [11, 3, 4, 0]}))
            ns = dict(torch=torch, Path=Path, json=json, config=config, DEVICE="cpu", VOCAB=vocab,
                      DRAFT_VOCAB_PATH=str(action), REASONING_DRAFT_VOCAB_PATH=str(reason))
            exec(compile(tree, str(engine), "exec"), ns)
            ns["_load_draft_head"](w)
        self.assertEqual(w.draft_ids.tolist(), [8, 1])
        torch.testing.assert_close(w.draft_lm_fp8, w.lm_fp8[[8, 1]], rtol=0, atol=0)
        self.assertIsNone(w.draft_lm_s)
        self.assertEqual(w.reason_draft_ids.tolist(), [11, 3, 4, 0])
        self.assertIsNone(w.reason_draft_lm_fp8)
        self.assertIsNone(w.reason_draft_lm_s)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_phase_switch_gathers_original_rows_at_replay(self):
        from sash.kernels.phase_draft_head import phase_adaptive_draft_head

        # Small integer products are exact in BF16 so incorrect row mapping,
        # padding or temperature cannot be hidden by a numerical tolerance.
        vocab, hidden = 137, 96
        w = torch.arange(vocab * hidden, device="cuda").view(vocab, hidden).remainder(7).bfloat16()
        x = torch.zeros(1, 4, hidden, device="cuda", dtype=torch.bfloat16)
        x[0, :, [0, 19, 81]] = torch.tensor([1, -2, 3], device="cuda", dtype=x.dtype)
        a = torch.tensor([41, 3, 135], device="cuda")
        r = torch.tensor([136, 27, 67, 4, 88], device="cuda")
        action_w = w[a]
        phase = torch.tensor(True, device="cuda")

        def project():
            return phase_adaptive_draft_head(x, w, None, action_w, None, a, phase,
                                             reason_ids=r, reason_temp=0.5, action_temp=2.)

        project()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = project()
        ref = F.linear(x, w).float()
        for reasoning, ids, temperature in ((True, r, 0.5), (False, a, 2.), (True, r, 0.5)):
            phase.fill_(reasoning)
            graph.replay()
            expected = torch.full_like(ref, -1e30)
            expected[..., ids] = ref[..., ids] / temperature
            torch.testing.assert_close(out, expected, atol=0, rtol=0)

        full = phase_adaptive_draft_head(x, w, None, action_w, None, a, phase)
        torch.testing.assert_close(full, ref, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_grammar_projects_initial_rows_and_action_union(self):
        from sash.kernels.action_grammar_gpu import DeviceActionGrammar
        from sash.protocol.action_grammar import ActionDFA, compile_token_table, AS, TS, MARKERS

        pieces = {0: b"0", 1: b" ", 2: b"W"}
        markers = {name: 10 + i for i, name in enumerate(MARKERS)}
        pieces.update({i: name.encode() for name, i in markers.items()})
        compiled = compile_token_table(ActionDFA(["W"]), pieces, set(markers.values()), markers, vocab_size=32)
        w = torch.arange(32 * 64, device="cuda").view(32, 64).remainder(11).bfloat16()
        weights = SimpleNamespace(lm_fp8=w, lm_s=None)
        with patch.dict(os.environ, {"GRAMMAR_SPARSE_HEAD": "1"}):
            grammar = DeviceActionGrammar(compiled, device="cuda", weights=weights)
        x = torch.zeros(1, 4, 64, dtype=torch.bfloat16, device="cuda")
        x[..., 2] = 1
        x[..., 7] = 3
        full = F.linear(x, w)
        expected = torch.full_like(full[:, :1], -1e30)
        opener_ids = [markers[AS], markers[TS]]
        expected[..., opener_ids] = full[:, :1, opener_ids]
        torch.testing.assert_close(grammar.project_initial(x[:, :1]), expected, rtol=0, atol=0)
        tokens = torch.tensor([markers[AS], 0, 1, 0], device="cuda")
        expected = torch.full_like(full, -1e30)
        expected[..., grammar.ids] = full[..., grammar.ids]
        torch.testing.assert_close(grammar.project(x, tokens, weights), expected, rtol=0, atol=0)
        tokens[0] = markers[TS]
        torch.testing.assert_close(grammar.project(x, tokens, weights), full, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
