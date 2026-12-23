"""Smoke tests for the experimental branches, no dataset or GPU required."""
import unittest

import torch

from model_refinement import EXPERIMENTS, CircleNet, GeometryExperiment
from repro_model import weighted_circle_fit
from train_v2 import losses_and_predictions


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.query = torch.rand(2, 40, 3) * 0.1
        self.context = torch.rand(2, 150, 3) * 0.1

    @torch.no_grad()
    def test_mainline_matches_c2_checkpoint(self):
        original = GeometryExperiment("C2").eval()
        model = CircleNet().eval()
        model.load_state_dict(original.state_dict())
        logits, w, n, z = original(self.query, self.context, return_features=True)
        c, r, _ = original.fit(self.query, logits, w, n, features=z)
        expected = (logits.softmax(-1)[..., 1], c, r, n)
        torch.testing.assert_close(model.predict_circle(self.query, self.context), expected)

    def test_mixed_batch_gradients(self):
        labels = torch.zeros(2, 40, dtype=torch.long)
        labels[0, :15] = 1
        batch = (self.query, self.context, labels, torch.tensor([0, -1]),
                 torch.tensor([[0., 1., 0.]] * 2), torch.zeros(2, 3))
        for variant, build in EXPERIMENTS.items():
            with self.subTest(variant=variant):
                model = build()
                losses, outputs = losses_and_predictions(model, batch, 4.0)
                self.assertEqual(outputs[-1][1].item(), 0)
                (losses['center_loss'] + losses['radius_loss']).backward()
                for name in ('fit_fusion', 'gate', 'refiner', 'center_refiner', 'update_gate'):
                    module = getattr(model, name, None)
                    if module is not None:
                        grads = torch.cat([p.grad.flatten() for p in module.parameters()])
                        self.assertTrue(torch.isfinite(grads).all())
                        self.assertGreater(grads.abs().sum().item(), 0)

    @torch.no_grad()
    def test_boundary_center_independence(self):
        model = EXPERIMENTS["C4"]().eval()
        logits, w, n, z = model(self.query, self.context, return_features=True)
        mask = logits.softmax(-1)[..., 1].square()
        expected, _ = weighted_circle_fit(self.query, mask, n, ridge=1e-4)
        c, r, _ = model.fit(self.query, logits, w, n, features=z)
        other, changed, _ = model.fit(self.query, logits, 100 * self.query[..., 0] - 5,
                                      n, features=z)
        torch.testing.assert_close(c, expected, rtol=0, atol=0)
        torch.testing.assert_close(c, other, rtol=0, atol=0)
        self.assertFalse(torch.allclose(r, changed))

    @torch.no_grad()
    def test_fixed_center(self):
        model = EXPERIMENTS['C2']().eval()
        _, w, n, z = model(self.query, self.context, return_features=True)
        initial, _ = weighted_circle_fit(self.query, w.sigmoid(), n, ridge=1e-4)
        c, r, weights = model.solve(self.query, w.sigmoid(), n, z)
        torch.testing.assert_close(c, initial, rtol=0, atol=0)
        dist = torch.linalg.cross(self.query - c[:, None], n[:, None]).norm(dim=-1)
        torch.testing.assert_close(r.square(), (weights * dist.square()).sum(1) / weights.sum(1))

    @torch.no_grad()
    def test_mask_and_solver(self):
        for variant, build in EXPERIMENTS.items():
            with self.subTest(variant=variant):
                model = build().eval()
                logits, w, n, z = model(self.query, self.context, return_features=True)
                for a, b in zip(model(self.query, self.context), (logits, w, n)):
                    torch.testing.assert_close(a, b)
                mask = torch.zeros_like(w)
                mask[:, :20] = 1
                c, r, weights = model.solve_masked(self.query, mask, torch.full_like(mask, 100), n, z)
                self.assertEqual(weights[:, 20:].count_nonzero(), 0)
                self.assertTrue((weights[:, :20] > 0).all())
                if variant in ('B', 'D'):
                    expected = weighted_circle_fit(self.query, mask, n, ridge=1e-4)
                    torch.testing.assert_close((c, r), expected)
                else:
                    self.assertTrue((weights[:, :20] < 1).all())


if __name__ == '__main__':
    unittest.main()
