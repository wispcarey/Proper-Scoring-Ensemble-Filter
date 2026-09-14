from types import SimpleNamespace
import math

import pytest
import torch

from psef.filters.benchmark_analysis import PF_WEIGHT_VERSION
from psef.training import legacy


def _entry():
    return {
        "pf_weight_version": PF_WEIGHT_VERSION,
        "post_means": torch.zeros(2, 2, 1),
        "post_covs": torch.ones(2, 2, 1, 1),
        "post_quantiles": torch.zeros(2, 2, 1, 3),
        "quantile_probs": torch.tensor([0.0, 0.5, 1.0]),
        "post_subsamples": torch.zeros(2, 2, 4, 5, 1),
    }


@pytest.mark.parametrize("version", [None, PF_WEIGHT_VERSION - 1])
def test_references_reject_incorrect_weight_version(version):
    entry = _entry()
    entry["pf_weight_version"] = version
    with pytest.raises(ValueError, match="Regenerate with gen_pf_results.py"):
        legacy._validate_pf_verification_cache([entry], "reference.pt", torch.zeros(3, 2, 1))


def test_references_reject_incompatible_state_dimensions_and_quantiles():
    with pytest.raises(ValueError, match="posterior shape mismatch"):
        legacy._validate_pf_verification_cache([_entry()], "reference.pt", torch.zeros(3, 2, 3))
    entry = _entry()
    entry["quantile_probs"] = torch.tensor([0.0, 1.0])
    with pytest.raises(ValueError, match="quantile shape mismatch"):
        legacy._validate_pf_verification_cache([entry], "reference.pt", torch.zeros(3, 2, 1))


def test_legacy_opt_in_warns_without_relabeling_and_rejects_explicit_old_version():
    entry = _entry()
    del entry["pf_weight_version"]
    with pytest.warns(UserWarning, match="archived reference"):
        legacy._validate_pf_verification_cache(
            [entry], "archive.pt", torch.zeros(3, 2, 1), allow_legacy=True,
        )
    assert "pf_weight_version" not in entry
    entry["pf_weight_version"] = PF_WEIGHT_VERSION - 1
    with pytest.raises(ValueError, match="Outdated PF weights"):
        legacy._validate_pf_verification_cache(
            [entry], "archive.pt", torch.zeros(3, 2, 1), allow_legacy=True,
        )


def test_seed_reference_loading_and_average_subsample_exclusion(tmp_path, monkeypatch):
    args = SimpleNamespace(
        dataset="doubling1d", obs_fn="identity", sigma_ens=0.1,
        sigma_y=0.1, pf_N=20000, seed=42, device=torch.device("cpu"),
        pf_verification_seed=42,
    )
    monkeypatch.setattr(legacy, "_build_pf_cache_dir", lambda args: str(tmp_path))
    batch = torch.zeros(3, 2, 1)
    for average in (False, True):
        filename = legacy._build_pf_cache_filename(args, 2, 3, avg=average)
        torch.save([_entry()], tmp_path / filename)
    per_seed = legacy._load_cached_pf_avg_results([batch], args)
    assert per_seed[0]["post_subsamples"].device.type == "cpu"
    args.pf_verification_seed = None
    averaged = legacy._load_cached_pf_avg_results([batch], args)
    assert "post_subsamples" not in averaged[0]


def test_bpf_generation_uses_circle_metrics_and_supports_optional_energy_score(tmp_path, monkeypatch):
    args = SimpleNamespace(
        dataset="doubling1d", obs_fn="cos2pi", device=torch.device("cpu"),
        ori_dim=1, obs_dim=1, sigma_ens=0.0, sigma_y=0.2, sigma_v=0.0,
        sigma_reg=None, clamp=60.0, seed=42, pf_N=4,
        pf_num_quantiles=3, test_plot_index=[0],
    )
    monkeypatch.setattr(legacy, "_build_pf_cache_dir", lambda args: str(tmp_path))
    monkeypatch.setattr(legacy, "_forecast_ensemble", lambda args, ens, *rest: ens)
    particles = torch.full((2, 4, 1), 0.99)
    monkeypatch.setattr(
        legacy, "_sample_test_initial_ensemble",
        lambda *a, **kw: (particles.clone(), {
            "mean": particles[:, :1], "std": torch.zeros(2, 1, 1),
            "offset": None, "std_multiplier": None,
        }),
    )
    monkeypatch.setattr(
        legacy, "bootstrap_particle_filter_analysis",
        lambda particles, *a, **kw: (particles, {
            "ess": torch.full((2,), 4.0), "weight_entropy": torch.full((2,), math.log(4)),
            "weight_abundance": torch.full((2,), 4.0),
        }),
    )
    results = legacy.generate_and_cache_pf_results(
        [torch.full((3, 2, 1), 0.01)], args,
        (lambda states: states, None), check_disk=False,
        calculate_es1=True, save_figure=False,
    )
    chord = 2 * math.sin(math.pi * 0.02)
    assert results["mean_rmse"] == pytest.approx(chord / math.sqrt(2), abs=1e-6)
    assert results["mean_rrmse"] == pytest.approx(chord, abs=1e-6)
    assert results["mean_es1"] == pytest.approx(chord, abs=1e-6)
