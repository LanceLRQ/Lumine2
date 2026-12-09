"""Exercise the production decode loop and rollback on CPU."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from sash import special_tokens as st
from sash.protocol.action_validation import NUM_CHUNK, validate_action_reply
from tests.test_decode_guard import _ProtocolTokenizer
from tests.test_reasoning_decode_checkpoint import make_executor


def decode_methods(mtp_rollback):
    source = Path(__file__).resolve().parents[1] / "sash" / "engine.py"
    cls = next(node for node in ast.parse(source.read_text()).body
               if getattr(node, "name", "") == "GraphExecutor")
    methods = [node for node in cls.body
               if getattr(node, "name", "") in ("run", "truncate_step", "_advance_phase_cpu")]
    ns = dict(torch=torch, st=st, MTP_ROLLBACK=mtp_rollback,
              begin_sampling_request=lambda *_: None)
    exec(compile(ast.Module(methods, type_ignores=[]), str(source), "exec"), ns)
    return ns


class ReasoningCapTests(unittest.TestCase):
    def decode(self, cap, scripted, *, budget=40, mtp_rollback=True):
        methods = decode_methods(mtp_rollback)
        for name in ("run", "truncate_step", "_advance_phase_cpu"):
            setattr(self, name, methods[name].__get__(self))
        self._phase_timing_pool = {"start": Mock(), "end": Mock(), "steps": []}
        self.reasoning_max_tokens = cap
        self.reasoning_min_action_tokens = 8
        self.temperature_phase = torch.tensor(False)
        self.action_grammar = None
        self.spec_seed = self.spec_counter = None
        self.mtp_rollback = mtp_rollback
        self.kv_seq = torch.tensor(0)
        self.mtp_seq = torch.tensor(0)
        self._mtp_seq_cpu = 0
        self.kv, self.prefills, self.notifications = [], [], []
        self.gdn = 0
        self.turns = iter(scripted)
        req = SimpleNamespace(pos=0, rope_pos=10)
        tokens, _, _ = self.run(req, torch.tensor([[st.THOUGHT_START_ID]]), None,
                                max_new_tokens=budget, on_tokens=self.notifications.extend)
        self.assertEqual(self.notifications, tokens)
        self.assertEqual((req.pos, req.rope_pos, self.kv_seq.item(), self.gdn),
                         (len(self.kv), len(self.kv) + 10, len(self.kv), len(self.kv)))
        self.assertEqual(self.mtp_seq.item(), self._mtp_seq_cpu)
        self.assertEqual(self.kv[:req.pos], tokens[:-1] if self.tail_unbacked else tokens)
        return tokens

    def _ensure_mtp_prefill(self, req, confirm, draft):
        return draft

    def decode_step_spec4(self, req, confirm, draft):
        ids = next(self.turns)
        n = len(ids)
        self.kv[req.pos:] = [confirm.item(), *ids[:-1]]
        req.pos += n
        req.rope_pos += n
        self.kv_seq += n
        self.gdn = req.pos
        self._step_kv_rows = n
        self._last_step_drafts = 3
        self._last_step_accept_count = n - 1
        self._last_step_chain_entries = 2
        self._last_draft_token_ids = ids[:-1] + [0] * (4 - n)
        self._emitted_token_ids = ids
        mtp_rows = min(n - 1, 2) + 1 if self.mtp_rollback else 3
        self.mtp_seq += mtp_rows
        self._mtp_seq_cpu += mtp_rows
        return [torch.tensor([[token]], dtype=torch.int32) for token in ids], n - 1, object()

    def _restore_slot(self, slot):
        self.gdn = self.kv_seq.item()
        del self.kv[self.gdn:]

    def prefill(self, req, ids, *, reply_continuation=False):
        self.assertTrue(reply_continuation)
        self.assertEqual(ids.dtype, torch.long)
        appended = ids.flatten().tolist()
        self.prefills.append((appended, self._mtp_seq_cpu))
        self.kv.extend(appended)
        self.kv_seq += len(appended)
        req.pos += len(appended)
        req.rope_pos += len(appended)
        self.gdn = req.pos

    def test_truncates_speculative_suffix_and_continues_with_a_valid_action(self):
        tokenizer = _ProtocolTokenizer()
        thought = tokenizer.encode("想法持续")
        action = tokenizer.encode(st.ACTION_START + "0 0 0" + st.ACTION_SEP + st.ACTION_END)
        tokens = self.decode(1, [thought, *([tok] for tok in action[1:])])
        self.assertEqual(tokens, [st.THOUGHT_START_ID, thought[0], st.THOUGHT_END_ID, *action])
        self.assertEqual(self.prefills, [([st.THOUGHT_END_ID], 1)])
        validate_action_reply(tokenizer.decode(tokens))

    def test_unbacked_thought_tail_is_prefilled_exactly_once(self):
        thought = _ProtocolTokenizer().encode("go")
        tokens = self.decode(len(thought), [thought, [st.ACTION_END_ID]])
        self.assertEqual(tokens, [st.THOUGHT_START_ID, *thought, st.THOUGHT_END_ID,
                                  st.ACTION_START_ID, st.ACTION_END_ID])
        self.assertEqual(self.prefills, [([thought[-1], st.THOUGHT_END_ID], 2)])

    def test_later_cap_keeps_prefill_token_ids_in_the_prewarmed_dtype(self):
        tokens = self.decode(2, [[50], [51], [st.ACTION_END_ID]])
        self.assertEqual(tokens, [st.THOUGHT_START_ID, 50, 51, st.THOUGHT_END_ID,
                                  st.ACTION_START_ID, st.ACTION_END_ID])
        self.assertEqual(self.prefills, [([51, st.THOUGHT_END_ID], 2)])

    def test_cap_discards_excess_step_drafts_even_without_speculative_rollback(self):
        self.decode(1, [[50, 51, 52], [st.ACTION_END_ID]], mtp_rollback=False)
        self.assertEqual(self.prefills, [([st.THOUGHT_END_ID], 1)])
        self.decode(1, [[50], [st.ACTION_END_ID]], mtp_rollback=False)
        self.assertEqual(self.prefills, [([50, st.THOUGHT_END_ID], 0)])

    def test_minimum_budget_counts_all_gpu_action_grammar_separators(self):
        source = Path(__file__).resolve().parents[1] / "sash" / "server.py"
        grammar_env = dict(_processor=SimpleNamespace(tokenizer=_ProtocolTokenizer()),
                           NUM_CHUNK=NUM_CHUNK, special_tokens=st)
        nodes = [node for node in ast.parse(source.read_text()).body
                 if getattr(node, "name", "") == "_min_action_tokens"
                 or (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "")
                     == "_MINIMUM_ACTION_TEMPLATE")]
        exec(compile(ast.Module(nodes, type_ignores=[]), str(source), "exec"), grammar_env)
        count = grammar_env["_min_action_tokens"]
        self.assertEqual(count(grammar=True), count() + NUM_CHUNK - 1)

    def test_disabled_natural_end_and_insufficient_budget_skip_forcing(self):
        for cap, budget in ((0, 40), (3, 40), (1, 6)):
            with self.subTest(cap=cap, budget=budget):
                tokens = self.decode(cap, [[50, 51, st.THOUGHT_END_ID],
                                           [st.ACTION_START_ID, st.ACTION_END_ID]], budget=budget)
                self.assertEqual(tokens, [st.THOUGHT_START_ID, 50, 51, st.THOUGHT_END_ID,
                                          st.ACTION_START_ID, st.ACTION_END_ID])
                self.assertEqual(self.prefills, [])

    def test_continuation_preserves_prompt_hidden_and_original_retry_checkpoint(self):
        ex, req = make_executor()
        ex._last_turn_vision = object()
        checkpoint = ex.snapshot_decode_start(req)
        prompt = ex._prefill_hidden.clone()
        ex.prefill(req, torch.tensor([[st.THOUGHT_END_ID]]), reply_continuation=True)
        self.assertFalse(torch.equal(ex._prefill_hidden, prompt))
        ex.restore_decode_start(req, checkpoint)
        torch.testing.assert_close(ex._prefill_hidden, prompt)
        self.assertEqual((req.pos, req.rope_pos), (7, 5))
