"""CPU checks for the SM86 preset, hardware isolation and server CLI."""
import argparse
import ast
import contextlib
import io
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sash import config
from sash.kernels.arch_profile import resolve_arch_profile


class PresetTests(unittest.TestCase):
    def test_ampere_defaults_and_explicit_value_precedence(self):
        for profile in ("bf16", "int8_sq"):
            with self.subTest(profile=profile):
                self.assertEqual(config.resolve_sm86_profile_defaults(profile, capability=(8, 6)), {
                    "WEIGHT_DTYPE": profile,
                    "PINNED_EMBED_OFFLOAD": "1",
                    "VISION_FEATURE_CACHE": "1",
                    "VISION_CACHE_SIMILARITY_THRESHOLD": "0.008",
                    "VISION_CACHE_MAX_REUSE": "4",
                    "ACTION_SLICE_STREAMING": "1",
                    "REASONING_MAX_TOKENS": "96",
                    "ACTION_WINDOW_FRAMES": "60",
                    "FORCE_THINKING_STEPS": "60",
                })
                env = {"SM86_OPT_PROFILE": profile, "ACTION_WINDOW_FRAMES": "120",
                       "ACTION_SLICE_STREAMING": "0", "PINNED_EMBED_OFFLOAD": "0"}
                self.assertTrue(config.apply_sm86_profile(capability=(8, 6), environ=env))
                self.assertEqual(env["WEIGHT_DTYPE"], profile)
                self.assertEqual(env["ACTION_WINDOW_FRAMES"], "120")
                self.assertEqual(env["ACTION_SLICE_STREAMING"], "0")
                self.assertEqual(env["PINNED_EMBED_OFFLOAD"], "0")
                self.assertEqual(env["REASONING_MAX_TOKENS"], "96")
                self.assertTrue(config.apply_sm86_profile(capability=(8, 6), environ=env))

    def test_off_and_unsupported_devices_leave_settings_untouched(self):
        for cap, rocm, fp8 in (((8, 9), False, None), ((9, 0), False, None),
                               ((12, 0), False, None), ((8, 6), True, False),
                               ((9, 4), True, True), (None, False, None), ((0, 0), False, None)):
            for profile in ("off", "bf16", "int8_sq"):
                with self.subTest(cap=cap, rocm=rocm, profile=profile):
                    traits = dict(capability=cap, is_rocm=rocm, supports_fp8_mm=fp8)
                    env = {"SM86_OPT_PROFILE": profile, "ACTION_WINDOW_FRAMES": "120"}
                    before = env.copy()
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        self.assertFalse(config.apply_sm86_profile(environ=env, **traits))
                    self.assertEqual(env, before)
                    self.assertEqual(config.resolve_sm86_profile_defaults(profile, **traits), {})
                    if profile != "off":
                        self.assertIn(f"SM86_OPT_PROFILE={profile} ignored", stderr.getvalue())
                    else:
                        self.assertEqual(stderr.getvalue(), "")
                    self.assertEqual(resolve_arch_profile(env=env, **traits),
                                     resolve_arch_profile(env={}, **traits))
        self.assertEqual(config.resolve_sm86_profile_defaults("off", capability=(8, 6)), {})

    def test_weight_dtype_int8_sq_is_architecture_gated(self):
        env = {"WEIGHT_DTYPE": "int8_sq"}
        self.assertEqual(resolve_arch_profile((8, 6), env=env).weight_dtype, "int8_sq")
        for cap in ((8, 9), (9, 0), (12, 0)):
            self.assertEqual(resolve_arch_profile(cap, env=env),
                             resolve_arch_profile(cap, env={}))
        for fp8 in (False, True):
            self.assertEqual(resolve_arch_profile((8, 6), env=env, is_rocm=True, supports_fp8_mm=fp8),
                             resolve_arch_profile((8, 6), env={}, is_rocm=True, supports_fp8_mm=fp8))

    def test_optional_ampere_flash_attention_does_not_change_other_backends(self):
        for cap, hip, fa3, expected in (
            ((8, 6), None, False, "fa2"), ((8, 9), None, False, "portable"),
            ((9, 0), None, False, "portable"), ((9, 0), None, True, "fa3"),
            ((12, 0), None, False, "portable"), ((8, 6), "6.4", False, "portable"),
            (None, None, False, "portable"),
        ):
            torch = SimpleNamespace(version=SimpleNamespace(hip=hip), cuda=SimpleNamespace(
                is_available=lambda: cap is not None, get_device_capability=lambda: cap))
            with self.subTest(cap=cap, hip=hip, fa3=fa3), patch.dict(sys.modules, torch=torch), \
                    patch.object(Path, "is_file", return_value=True), \
                    patch.object(config, "_module_installed", side_effect=lambda name: name == "flash_attn" or fa3):
                self.assertEqual(config.recommended_backend(), expected)

    def test_cli_applies_preset_before_engine_and_preserves_original_keys(self):
        class EngineReady(Exception):
            pass

        source = Path(__file__).resolve().parents[1] / "sash" / "server.py"
        main = next(node for node in ast.parse(source.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "main")
        for flags, env in ((["--sm86-profile", "int8_sq"], {"SM86_OPT_PROFILE": "bf16"}),
                           ([], {"SM86_OPT_PROFILE": "int8_sq"})):
            env["ACTION_WINDOW_FRAMES"] = "120"
            with self.subTest(flags=flags), patch.dict(os.environ, env, clear=True), \
                    patch.object(config, "_INITIAL_ENV_KEYS", frozenset(env)), \
                    patch.object(sys, "argv", ["server", *flags]):
                config.apply_defaults()

                def init_engine():
                    self.assertEqual(config.get_str("SM86_OPT_PROFILE"), "int8_sq")
                    self.assertEqual(config.get_str("WEIGHT_DTYPE"), "int8_sq")
                    self.assertEqual(config.get_int("FORCE_THINKING_STEPS"), 60)
                    self.assertEqual(ns["_action_window_frames"], 120)
                    self.assertTrue(ns["_sm86_opt_profile_active"])
                    raise EngineReady

                ns = dict(argparse=argparse, config=config, math=math, os=os,
                          engine=SimpleNamespace(configure_sm86_profile=lambda name:
                                                 config.apply_sm86_profile(name, capability=(8, 6))),
                          _install_log_handlers=lambda _: None, init_engine=init_engine)
                exec(compile(ast.Module(body=[main], type_ignores=[]), str(source), "exec"), ns)
                with self.assertRaises(EngineReady):
                    ns["main"]()
        with patch.object(sys, "argv", ["server", "--sm86-profile", "fp8"]), \
                contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as raised:
            ns["main"]()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("invalid choice", err.getvalue())
