import math
import unittest
from unittest.mock import patch

import torch

from mensa.model import MENSA


class WeibullMixtureTest(unittest.TestCase):
    def setUp(self):
        self.model = MENSA(n_features=1, n_events=1, n_dists=2, use_transient=False)

    def test_extreme_component_has_finite_gradients(self):
        # At t=2 the second cumulative hazard is 2**2048. Only the unit-rate
        # exponential contributes to the density and survival of the mixture.
        for dtype in (torch.float32, torch.float64):
            times = torch.tensor([2.], dtype=dtype)
            for method, t in ((self.model.compute_risks, times),
                              (self.model.compute_risks_multi, times[:, None])):
                with self.subTest(dtype=dtype, method=method.__name__):
                    k = torch.tensor([[0., math.log(2048.)]], dtype=dtype, requires_grad=True)
                    b = torch.zeros_like(k, requires_grad=True)
                    gate = torch.zeros_like(k, requires_grad=True)
                    f, s = method([(k, b, gate)], t)
                    self.assertAlmostEqual(f.item(), -2. - math.log(2.), places=6)
                    torch.testing.assert_close(s, f)
                    (f + s).sum().backward()
                    for param in (k, b, gate):
                        self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertAlmostEqual(b.grad[0, 0].item(), -3.)

    def test_each_state_uses_its_own_time(self):
        model = MENSA(n_features=1, n_events=2, n_dists=1, use_transient=False)
        zeros = torch.zeros(2, 1)
        params = [(zeros, zeros, zeros)] * 2  # Unit-rate exponentials
        times = torch.tensor([[0.5, 1.], [2., 3.]])
        f, s = model.compute_risks_multi(params, times)
        torch.testing.assert_close(f, -times)
        torch.testing.assert_close(s, -times)

    def test_extreme_scale_preserves_survival_at_zero(self):
        zeros = torch.zeros(1, 2)
        params = [(zeros, torch.full_like(zeros, 1000.), zeros)]
        with patch.object(self.model.model, 'forward', return_value=params):
            result = self.model.predict_survival(torch.ones(1, 1), torch.tensor([0., 1.]))
        self.assertEqual(result.tolist(), [[1., 0.]])

    def test_prediction_matches_weibull_mixture(self):
        k = torch.tensor([[0., math.log(2.)]], dtype=torch.float64)
        b = torch.tensor([[0., math.log(3.)]], dtype=torch.float64)
        gate = torch.tensor([[0., math.log(2.)]], dtype=torch.float64)
        times = torch.tensor([0., 0.1, 1., 2.], dtype=torch.float64)
        expected = (torch.exp(-times) + 2 * torch.exp(-(3 * times)**2)) / 3
        with patch.object(self.model.model, 'forward', return_value=[(k, b, gate)]):
            result = self.model.predict_survival(torch.ones(1, 1), times)
        torch.testing.assert_close(torch.from_numpy(result), expected[None, :])
