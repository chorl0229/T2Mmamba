"""Numerical regressions for saliency, periodicity, and differential alignment."""

import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from models.Key import build_phase_matrix_acf, detect_keyframes_tsdpc
from models.DiffCrossattention import MultiHeadCrossDiffAttn
from options.train_options import TrainOptions


class CoreTests(unittest.TestCase):
    def test_resume_uses_saved_values_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            option_path = Path(directory) / "opt.txt"
            option_path.write_text(
                "dataset_name: kit\nname: saved_run\nbatch_size: 64\nlr: 0.0001\n"
            )
            with patch(
                "sys.argv",
                ["train", "--is_continue", "--opt_path", str(option_path), "--batch_size", "16"],
            ):
                options = TrainOptions().parse(SimpleNamespace(is_main_process=True, device="cpu"))
            self.assertEqual(options.dataset_name, "kit")
            self.assertEqual(options.dim_pose, 251)
            self.assertEqual(options.lr, 0.0001)
            self.assertEqual(options.batch_size, 16)

    def test_constant_motion_has_finite_saliency(self):
        for value in (0.0, 1.0):
            motion = torch.full((2, 16, 8), value)
            keys, weights, gamma = detect_keyframes_tsdpc(motion, K=4)
            self.assertTrue(torch.isfinite(gamma).all())
            self.assertTrue(torch.isfinite(weights).all())
            self.assertTrue(((weights >= 1) & (weights <= 2)).all())
            self.assertTrue(all(k[0] == 0 for k in keys))

    def test_periodic_signal_is_detected(self):
        signal = torch.sin(2 * torch.pi * torch.arange(64) / 8).unsqueeze(0)
        features = signal.unsqueeze(-1).repeat(1, 1, 4)
        phi, radians, periods, periodic = build_phase_matrix_acf(features, [[0]])
        self.assertTrue(periodic.item())
        self.assertEqual(periods.item(), 8)
        self.assertTrue(torch.allclose(phi[..., 0], radians.sin(), atol=1e-5))
        self.assertTrue(torch.allclose(phi[..., 1], radians.cos(), atol=1e-5))

    def test_single_frame_segments_do_not_crash(self):
        phi, radians, periods, periodic = build_phase_matrix_acf(
            torch.zeros(1, 4, 3), [[0, 1, 2, 3]]
        )
        self.assertTrue(torch.isfinite(phi).all())
        self.assertTrue(torch.isfinite(radians).all())
        self.assertEqual(periods.tolist(), [1, 1, 1, 1])
        self.assertFalse(periodic.any())

    def test_pd_cam_gradients_and_phase_response(self):
        torch.manual_seed(8)
        layer = MultiHeadCrossDiffAttn(32, 4, 0.8)
        query = torch.randn(2, 12, 32, requires_grad=True)
        context = torch.randn(2, 5, 32, requires_grad=True)
        importance = torch.ones(2, 12)
        phase = torch.linspace(0, 3, 12).repeat(2, 1)
        out = layer(query, context, phase, importance)
        self.assertEqual(out.shape, query.shape)
        self.assertFalse(torch.allclose(out, layer(query, context, phase * 0, importance)))
        out.square().mean().backward()
        self.assertTrue(torch.isfinite(query.grad).all())
        self.assertTrue(torch.isfinite(context.grad).all())
        self.assertGreater(context.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
