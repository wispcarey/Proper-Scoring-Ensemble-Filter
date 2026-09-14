"""The public entry point exposes the methods and objectives in the paper."""

import sys
from unittest.mock import patch

import pytest
import torch

from config.cli import get_parameters
from grid_search_benchmark import _get_search_metric_info
from psef.filters.benchmark_analysis import bootstrap_particle_filter_analysis
from psef.filters.stochastic_map_filter import stochastic_map_filter_analysis


@pytest.mark.parametrize("loss", ["es", "es_unbiased", "l2", "nl2"])
def test_single_paper_objective_is_accepted(loss):
    with patch.object(sys, "argv", ["train.py", "--device", "cpu", "--loss_type", loss]):
        args = get_parameters()
    assert args.loss_type == [loss]
    assert f"_{loss}_joint_" in args.save_folder
    assert not hasattr(args, "loss_weights")


@pytest.mark.parametrize("arguments", [
    ["--v", "ETPF"],
    ["--v", "ETPF2"],
    ["--v", "EtE"],
    ["--v", "iEnKS-Order1"],
    ["--loss_type", "kes"],
    ["--loss_type", "vs"],
    ["--loss_type", "es,nl2"],
    ["--loss_weights", "1.0"],
    ["--loss_warm_up"],
    ["--detach_training_epoch", "1"],
    ["--loss_type", "pre_es"],
    ["--loss_type", "post_es"],
    ["--st_type", "separate"],
    ["--mlp_y_type", "innov"],
    ["--obs_in_loc"],
    ["--noise_st_input"],
    ["--zero_infl"],
    ["--pf_swd"],
    ["--sigma_reg", "0.1"],
    ["--stochastic_map_order", "1"],
    ["--stochastic_map_order", "3"],
    ["--obs_fn", "cube"],
    ["--obs_fn", "custom"],
])
def test_unpublished_choices_fail_at_argument_parsing(arguments):
    with patch.object(sys, "argv", ["train.py", "--device", "cpu", *arguments]):
        with pytest.raises(SystemExit) as failure:
            get_parameters()
    assert failure.value.code == 2


@pytest.mark.parametrize("flags, running, streaming", [
    ([], False, False), (["--streaming_metrics"], False, True),
    (["--no_running_loss"], False, False), (["--running_loss"], True, True),
    (["--running_loss", "--no_running_loss"], False, False),
    (["--no_running_loss", "--streaming_metrics"], False, True),
    (["--streaming_metrics", "--no_running_loss"], False, True),
    (["--running_loss", "--no_streaming_metrics"], True, False),
    (["--no_streaming_metrics", "--running_loss"], True, False),
])
def test_evaluation_streaming_is_separate_from_training_objective(flags, running, streaming):
    with patch.object(sys, "argv", ["evaluate.py", "--device", "cpu", *flags]):
        args = get_parameters()
    assert args.streaming_metrics is streaming
    assert args.loss_type == ["nl2"]
    assert args.detach_steps == 5
    assert args.running_loss is running
    assert args.no_running_loss is not running
    for name in ("loss_weights", "loss_warm_up", "detach_training_epoch", "rank_num_projections",
                 "obs_in_loc", "noise_st_input", "zero_infl"):
        assert not hasattr(args, name)


def test_legacy_training_attributes_are_writable_without_changing_evaluation():
    with patch.object(sys, "argv", ["train.py", "--device", "cpu"]):
        args = get_parameters()
    args.streaming_metrics = True
    assert args.running_loss is False
    assert args.no_running_loss is True
    args.no_running_loss = False
    assert args.running_loss is True
    args.running_loss = False
    assert args.no_running_loss is True
    assert args.streaming_metrics is True


def test_default_training_mode_is_documented_without_retired_loss_options(capsys):
    with patch.object(sys, "argv", ["train.py", "--help"]):
        with pytest.raises(SystemExit) as failure:
            get_parameters()
    assert failure.value.code == 0
    help_text = capsys.readouterr().out
    assert "--streaming_metrics" in help_text
    assert "--no_running_loss" in help_text
    assert "--running_loss" in help_text
    for flag in ("--loss_weights", "--loss_warm_up", "--detach_training_epoch"):
        assert flag not in help_text


@pytest.mark.parametrize("entrypoint,dataset,model,loss", [
    ("train.py", "lorenz96", "CorrTerms", "nl2"),
    ("train.py", "linear", "EtE-LRes", "es"),
    ("train.py", "doubling1d", "EtE-LRes", "l2"),
    ("evaluate.py", "lorenz63", "EtE-LRes", "es"),
])
def test_original_public_example_commands_still_parse(entrypoint, dataset, model, loss):
    # These shared options come from the scripts shipped by f7aafc0 on GitHub.
    command = [entrypoint, "--dataset", dataset, "--v", model,
               "--loss_type", loss, "--N", "10", "--device", "cpu",
               "--seed", "42", "--sigma_y", "1.0", "--normal_output",
               "--no_running_loss"]
    with patch.object(sys, "argv", command):
        args = get_parameters()
    assert args.loss_type == [loss]
    assert args.sigma_y == 1.0
    assert args.streaming_metrics is False


@pytest.mark.parametrize("window", [0, 1, 5])
def test_training_window_retains_full_and_truncated_backpropagation(window):
    with patch.object(sys, "argv", ["train.py", "--device", "cpu", "--detach_steps", str(window)]):
        args = get_parameters()
    assert args.detach_steps == window


@pytest.mark.parametrize("window", [-1, -2])
def test_training_window_rejects_negative_steps(window):
    with patch.object(sys, "argv", ["train.py", "--device", "cpu", "--detach_steps", str(window)]):
        with pytest.raises(SystemExit) as failure:
            get_parameters()
    assert failure.value.code == 2


@pytest.mark.parametrize("alias", [
    "linear_unc", "linear_uncertainty", "linear_sampling_error",
    "inherent_uncertainty", "sampling_error",
])
def test_documented_linear_uncertainty_aliases_still_select_the_same_method(alias):
    from evaluate_benchmark import _is_linear_uncertainty_request

    with patch.object(sys, "argv", ["evaluate_benchmark.py", "--device", "cpu",
                                   "--dataset", "linear", "--v", alias]):
        args = get_parameters()
    assert args.v == "linear_sampling_error"
    assert _is_linear_uncertainty_request(args)


@pytest.mark.parametrize("order", [1, 3])
def test_direct_smf_api_uses_the_paper_order(order):
    with pytest.raises(ValueError, match="map_order=2"):
        stochastic_map_filter_analysis(
            forecast_ensemble=torch.zeros(1, 8, 1),
            observation_y=torch.zeros(1, 1),
            observation_operator_ens=lambda states: states,
            sigma_y=0.2,
            map_order=order,
        )


def test_linear_grid_does_not_silently_optimize_a_nonlinear_metric():
    from argparse import Namespace

    with pytest.raises(ValueError, match="Linear-Gaussian W2 tuning is not included"):
        _get_search_metric_info(Namespace(dataset="linear", pf_verification=False))


def test_direct_bpf_api_rejects_resampling_jitter():
    with pytest.raises(ValueError, match="no resampling jitter"):
        bootstrap_particle_filter_analysis(
            torch.zeros(1, 8, 1), None, None, 1.0, sigma_reg=0.1
        )
