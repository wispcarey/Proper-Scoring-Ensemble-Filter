import math
import unittest

import torch

from psef.filters.benchmark_analysis import PF_WEIGHT_VERSION, bootstrap_particle_filter_analysis


class BPFWeightsTest(unittest.TestCase):
    def test_million_uniform_particles_have_million_effective_particles(self):
        n = 1_000_000
        for method in ("multinomial", "systematic"):
            with self.subTest(method=method):
                _, diagnostics = bootstrap_particle_filter_analysis(
                    torch.zeros(1, n, 1), None, None, 1.0,
                    resampling_method=method, return_diagnostics=True,
                )
                self.assertAlmostEqual(diagnostics["ess"].item(), n, delta=1.0)
                self.assertAlmostEqual(diagnostics["weight_abundance"].item(), n, delta=1.0)
                self.assertAlmostEqual(diagnostics["weight_entropy"].item(), math.log(n), places=5)

    def test_diagnostics_match_known_nonuniform_weights(self):
        particles = torch.tensor([[[0.0], [1.0], [2.0], [4.0]]])
        p = torch.softmax(-0.5 * particles.double().flatten().square(), dim=0)
        expected_entropy = -(p * p.log()).sum()
        for method in ("multinomial", "systematic"):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(method=method, dtype=dtype):
                    _, d = bootstrap_particle_filter_analysis(
                        particles.to(dtype), torch.zeros(1, 1), torch.ones(1, 1), 1.0,
                        resampling_method=method, resample_on_cpu=True, return_diagnostics=True,
                    )
                    self.assertAlmostEqual(d["ess"].item(), p.square().sum().reciprocal().item(), places=6)
                    self.assertAlmostEqual(d["weight_entropy"].item(), expected_entropy.item(), places=6)
                    self.assertAlmostEqual(d["weight_abundance"].item(), expected_entropy.exp().item(), places=6)

    def test_zero_likelihood_particles_are_never_resampled(self):
        n = 100_000
        particles = torch.full((1, n, 1), 1000.0)
        particles[:, -1] = 0.0
        for method in ("multinomial", "systematic"):
            with self.subTest(method=method):
                torch.manual_seed(42)
                analysis, d = bootstrap_particle_filter_analysis(
                    particles, torch.zeros(1, 1), torch.ones(1, 1), 1.0,
                    resampling_method=method, return_diagnostics=True,
                )
                self.assertTrue(torch.equal(analysis, torch.zeros_like(analysis)))
                self.assertEqual(d["ess"].item(), 1.0)
                self.assertEqual(d["weight_abundance"].item(), 1.0)

    def test_half_precision_likelihoods_do_not_overflow(self):
        # Both squared residuals overflow float16, but have a valid posterior.
        particles = torch.tensor([[[300.0], [301.0]]])
        for operator in (torch.ones(1, 1), lambda x: x):
            analysis, d = bootstrap_particle_filter_analysis(
                particles, torch.zeros(1, 1), operator, 1.0,
                use_half_precision=True, return_diagnostics=True, max_chunk_size=1,
            )
            self.assertEqual(analysis.dtype, particles.dtype)
            self.assertTrue(torch.equal(analysis, torch.full_like(analysis, 300.0)))
            self.assertEqual(d["weight_abundance"].item(), 1.0)

    def test_invalid_likelihoods_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "cannot be normalized"):
            bootstrap_particle_filter_analysis(
                torch.full((1, 2, 1), float("nan")),
                torch.zeros(1, 1), torch.ones(1, 1), 1.0,
            )



if __name__ == "__main__":
    unittest.main()
