import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from psef.plotting.pf_results import PFFileMeta, _build_avg_payload, _build_avg_payload_stream
from psef.training.legacy import (
    PF_POST_SUBSAMPLE_GROUP_SIZE,
    PF_POST_SUBSAMPLE_NUM_GROUPS,
    _sample_pf_posterior_subsamples,
    generate_and_cache_pf_results,
)


class PFPosteriorSubsampleTest(unittest.TestCase):
    def test_sampler_draws_independently_for_each_trajectory_and_group(self):
        particle_count = 10_001
        state_dim = 2
        particle_ids = torch.arange(particle_count, dtype=torch.float32)
        particles = torch.empty((2, particle_count, state_dim), dtype=torch.float32)
        particles[0, :, 0] = particle_ids
        particles[0, :, 1] = -particle_ids
        particles[1, :, 0] = particle_ids + particle_count
        particles[1, :, 1] = -(particle_ids + particle_count)

        first_generator = torch.Generator(device=particles.device).manual_seed(31415)
        second_generator = torch.Generator(device=particles.device).manual_seed(31415)
        first = _sample_pf_posterior_subsamples(
            particles,
            generator=first_generator,
        )
        second = _sample_pf_posterior_subsamples(
            particles,
            generator=second_generator,
        )

        self.assertEqual(
            first.shape,
            (2, PF_POST_SUBSAMPLE_NUM_GROUPS, PF_POST_SUBSAMPLE_GROUP_SIZE, state_dim),
        )
        self.assertEqual(first.dtype, particles.dtype)
        self.assertEqual(first.device, particles.device)
        self.assertTrue(torch.equal(first, second))

        self.assertTrue(torch.all((first[0, ..., 0] >= 0) & (first[0, ..., 0] < particle_count)))
        self.assertTrue(
            torch.all(
                (first[1, ..., 0] >= particle_count)
                & (first[1, ..., 0] < 2 * particle_count)
            )
        )
        self.assertFalse(torch.equal(first[0, 0, :, 0], first[0, 1, :, 0]))
        self.assertFalse(
            torch.equal(first[0, 0, :, 0], first[1, 0, :, 0] - particle_count)
        )

        torch.manual_seed(2718)
        expected_next_global_draw = torch.rand(5)
        torch.manual_seed(2718)
        isolated_generator = torch.Generator(device=particles.device).manual_seed(1618)
        _sample_pf_posterior_subsamples(
            particles,
            generator=isolated_generator,
        )
        actual_next_global_draw = torch.rand(5)
        self.assertTrue(torch.equal(actual_next_global_draw, expected_next_global_draw))

    @staticmethod
    def _fake_bpf_analysis(particles_forecast, *args, return_diagnostics=False, **kwargs):
        batch_size, particle_count, _ = particles_forecast.shape
        device = particles_forecast.device
        diagnostics = {
            "ess": torch.full((batch_size,), float(particle_count), device=device),
            "weight_entropy": torch.zeros(batch_size, device=device),
            "weight_abundance": torch.ones(batch_size, device=device),
        }
        if return_diagnostics:
            return particles_forecast, diagnostics
        return particles_forecast

    def _generate_cache_entry(self, particle_count):
        args = SimpleNamespace(
            dataset="lorenz63",
            device=torch.device("cpu"),
            ori_dim=3,
            obs_fn="identity",
            sigma_y=1.0,
            pf_N=particle_count,
            seed=42,
            sigma_reg=None,
            clamp=60.0,
            sigma_ens=0.1,
            sigma_v=0.0,
            dt=0.01,
            dt_iter=1,
            vs_p=1.0,
            pf_num_quantiles=5,
            pf_range_q_lo=0.01,
            pf_range_q_hi=0.99,
            pf_range_pad_int=5,
            suffix="",
            test_plot_index=[0],
        )
        batch = torch.tensor(
            [
                [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]],
                [[1.1, 2.1, 3.1], [2.1, 3.1, 4.1]],
                [[1.2, 2.2, 3.2], [2.2, 3.2, 4.2]],
            ],
            dtype=torch.float32,
        )
        observation_matrix = torch.tensor(
            [[1.0], [0.0], [0.0]], dtype=torch.float32
        )
        observation_fn = lambda states: states[..., :1]

        with tempfile.TemporaryDirectory() as temporary_directory:
            with (
                patch(
                    "psef.training.legacy._build_pf_cache_dir",
                    return_value=temporary_directory,
                ),
                patch(
                    "psef.training.legacy._forecast_ensemble",
                    side_effect=lambda args, ens_v_a, step_idx, forward_fun: ens_v_a,
                ),
                patch(
                    "psef.training.legacy.bootstrap_particle_filter_analysis",
                    side_effect=self._fake_bpf_analysis,
                ),
            ):
                torch.manual_seed(42)
                generate_and_cache_pf_results(
                    [batch],
                    args,
                    (observation_fn, observation_matrix),
                    check_disk=False,
                    calculate_es1=False,
                    save_figure=False,
                )

            cache_paths = list(Path(temporary_directory).glob("*.pt"))
            self.assertEqual(len(cache_paths), 1)
            payload = torch.load(cache_paths[0], map_location="cpu", weights_only=True)
        self.assertEqual(len(payload), 1)
        return payload[0]

    def test_cache_key_uses_strict_particle_threshold_and_expected_shape(self):
        legacy_entry = self._generate_cache_entry(10_000)
        self.assertNotIn("post_subsamples", legacy_entry)

        large_entry = self._generate_cache_entry(10_001)
        self.assertIn("post_subsamples", large_entry)
        post_subsamples = large_entry["post_subsamples"]
        self.assertEqual(post_subsamples.shape, (2, 2, 4, 1_000, 3))
        self.assertEqual(post_subsamples.dtype, torch.float32)
        self.assertEqual(post_subsamples.device.type, "cpu")

    def test_averaged_cache_explicitly_excludes_raw_subsamples(self):
        seed_payloads = [
            [{"post_means": torch.tensor([float(seed)]), "post_subsamples": torch.full((2,), seed)}]
            for seed in (1, 2)
        ]
        averaged = _build_avg_payload(seed_payloads, seeds=[1, 2])

        self.assertNotIn("post_subsamples", averaged[0])
        torch.testing.assert_close(averaged[0]["post_means"], torch.tensor([1.5]))

        with tempfile.TemporaryDirectory() as temporary_directory:
            records = []
            for seed, payload in zip((1, 2), seed_payloads):
                path = Path(temporary_directory) / f"seed_{seed}.pt"
                torch.save(payload, path)
                records.append(
                    PFFileMeta(
                        path=path,
                        sigma="1.0",
                        batch=1,
                        seq_len=2,
                        pf_M=20_000,
                        seed=seed,
                        obs_suffix="",
                    )
                )

            streamed, valid_records = _build_avg_payload_stream(records)

        self.assertEqual(len(valid_records), 2)
        self.assertNotIn("post_subsamples", streamed[0])
        torch.testing.assert_close(streamed[0]["post_means"], torch.tensor([1.5]))


if __name__ == "__main__":
    unittest.main()
