import unittest

import torch

from psef.losses.scoring_rules import compute_loss, compute_variogram_score, compute_vs


def _manual_variogram_score(ensemble, target, p):
    pair_scores = []
    for i in range(target.shape[-1]):
        for j in range(i + 1, target.shape[-1]):
            target_term = torch.abs(target[..., i] - target[..., j]).pow(p)
            ensemble_term = torch.abs(ensemble[..., i] - ensemble[..., j]).pow(p).mean(dim=2)
            pair_scores.append((target_term - ensemble_term) ** 2)
    return torch.stack(pair_scores, dim=-1).mean(dim=-1)


class VariogramScoreTest(unittest.TestCase):
    def test_matches_normalized_pair_average(self):
        ensemble = torch.tensor([[[[0.0, 2.0, 4.0], [2.0, 2.0, 2.0]]]])
        target = torch.tensor([[[0.0, 1.0, 3.0]]])

        score = compute_variogram_score(ensemble, target)

        self.assertEqual(score.shape, (1, 1))
        self.assertTrue(torch.allclose(score, torch.tensor([[2.0 / 3.0]])))
        self.assertTrue(torch.allclose(compute_vs(ensemble, target), score))

    def test_chunking_and_alias_match_manual_formula(self):
        generator = torch.Generator().manual_seed(123)
        ensemble = torch.randn(2, 3, 5, 6, generator=generator, dtype=torch.float64)
        target = torch.randn(2, 3, 6, generator=generator, dtype=torch.float64)

        expected = _manual_variogram_score(ensemble, target, p=0.5)
        actual = compute_variogram_score(ensemble, target, p=0.5, pair_chunk_size=2)
        alias_actual = compute_vs(ensemble, target, p=0.5, pair_chunk_size=2)

        self.assertTrue(torch.allclose(actual, expected))
        self.assertTrue(torch.allclose(alias_actual, expected))

    def test_variogram_remains_an_evaluation_diagnostic(self):
        ensemble = torch.tensor(
            [
                [
                    [[0.0, 2.0, 4.0], [2.0, 2.0, 2.0]],
                    [[1.0, 3.0, 6.0], [2.0, 5.0, 8.0]],
                ]
            ],
            requires_grad=True,
        )
        target = torch.tensor([[[0.0, 1.0, 3.0], [1.0, 2.0, 4.0]]])
        self.assertTrue(torch.isfinite(compute_variogram_score(ensemble, target)).all())
        with self.assertRaisesRegex(ValueError, "Unsupported training loss"):
            compute_loss(ensemble, target, loss_type="vs")

    def test_one_dimension_and_nonpositive_order(self):
        ensemble = torch.randn(2, 3, 4, 1)
        target = torch.randn(2, 3, 1)

        self.assertTrue(torch.equal(compute_variogram_score(ensemble, target), torch.zeros(2, 3)))
        with self.assertRaisesRegex(ValueError, "p must be finite and > 0"):
            compute_variogram_score(ensemble, target, p=0.0)


if __name__ == "__main__":
    unittest.main()
