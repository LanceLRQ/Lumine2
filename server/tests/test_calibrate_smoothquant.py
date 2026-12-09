"""CPU regressions for calibration artifacts and recorded frame inputs."""
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from sash import calibrate_smoothquant as sq


GEOMETRY = dict(N_LAYERS=2, ATTN_LAYERS=frozenset({1}), HIDDEN=4, INTER=12,
                Q_HEADS=2, HEAD_DIM=4, DN_VAL_HEADS=3, DN_DIM=2)
WIDTHS = {
    "layer.0.in": 4, "layer.0.out": 6, "layer.0.gateup": 4, "layer.0.down": 12,
    "layer.1.qkv": 4, "layer.1.o": 8, "layer.1.gateup": 4, "layer.1.down": 12,
}


class CalibrationTests(unittest.TestCase):
    def test_maxima_capture_all_rows_across_frames(self):
        stats = sq.ActivationMaxima()
        stats.observe("layer.0.in", torch.tensor([[[-2, 4], [1, -3]]], dtype=torch.bfloat16))
        stats.observe("layer.0.in", torch.tensor([[-5, 1]], dtype=torch.bfloat16))
        torch.testing.assert_close(stats.values["layer.0.in"], torch.tensor([5., 4.]))

    def test_round_trip_pt_and_safetensors(self):
        act_max = {name: torch.arange(width, dtype=torch.float32) for name, width in WIDTHS.items()}
        with tempfile.TemporaryDirectory() as tmp:
            for extension in (".pt", ".safetensors"):
                with self.subTest(extension=extension):
                    path = Path(tmp) / ("scales" + extension)
                    sq.save_calibration(path, act_max, GEOMETRY, alpha=0.35, n_frames=3)
                    loaded = sq.load_calibration(path, GEOMETRY)
                    self.assertEqual((loaded["format_version"], loaded["alpha"], loaded["n_frames"]), (1, 0.35, 3))
                    self.assertEqual(set(loaded["act_max"]), set(WIDTHS))
                    for name, tensor in loaded["act_max"].items():
                        torch.testing.assert_close(tensor, act_max[name])

    def test_load_rejects_invalid_geometry_missing_projection_and_wrong_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scales.pt"
            act_max = {name: torch.ones(width) for name, width in WIDTHS.items()}
            sq.save_calibration(path, act_max, GEOMETRY, alpha=0.5, n_frames=1)
            with self.assertRaisesRegex(ValueError, "model_geometry"):
                sq.load_calibration(path, {**GEOMETRY, "INTER": 16})
            valid = torch.load(path, weights_only=True)
            for change, message in ((lambda d: d.pop("layer.0.in"), "layer.0.in"),
                                    (lambda d: d.update({"layer.1.o": torch.ones(7)}), "layer.1.o"),
                                    (lambda d: d.update({"layer.1.o": torch.full((8,), float("nan"))}), "layer.1.o")):
                bad = valid["act_max"].copy()
                change(bad)
                torch.save({**valid, "act_max": bad}, path)
                with self.assertRaisesRegex(ValueError, message):
                    sq.load_calibration(path, GEOMETRY)
            torch.save({**valid, "alpha": 2}, path)
            with self.assertRaisesRegex(ValueError, "alpha"):
                sq.load_calibration(path, GEOMETRY)

    def test_execution_jsonl_uses_processed_frames_and_limits_count(self):
        buf = io.BytesIO()
        Image.new("RGB", (24, 16), "red").save(buf, "JPEG")
        jpeg = base64.b64encode(buf.getvalue()).decode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frames.jsonl"
            samples = ({"processed_frame": None}, {"processed_frame": jpeg},
                       {"processed_frame": "data:image/jpeg;base64," + jpeg})
            path.write_text("".join(json.dumps(row) + "\n" for row in samples))
            frames = list(sq.iter_frames(execution_jsonl=path, max_frames=1))
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0], (buf.getvalue(), True))
