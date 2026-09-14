"""Keep the published paper-model imports and five-component checkpoints usable."""

import importlib
import inspect
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from psef.models import LearnedAnalysis
from psef.training import legacy
from psef.training.checkpoints import load_checkpoint, save_checkpoint


def _paper_args(architecture):
    return SimpleNamespace(
        v=architecture, device=torch.device("cpu"), ori_dim=3, obs_dim=1,
        input_dim=13, local_input_dim=8, hidden_dim=8, st_output_dim=4,
        st_num_seeds=1, st_type="joint", unfreeze_WQ=False,
        no_localization=True, Lvy=None, Lyy=None, diff_dist=None, num_dist=0,
        use_data_parallel=False, sigma_y=0.4, clamp=None,
    )


def test_original_reexports_keep_function_identity_and_signature():
    from psef.models.ete_lres import set_models as ete_factory
    from psef.models.corr_terms import set_models as corr_factory
    from psef.models.corr_terms import _process_analysis_step as update

    assert ete_factory is legacy.set_models
    assert corr_factory is legacy.set_models
    assert update is legacy._process_analysis_step
    assert str(inspect.signature(ete_factory)) == "(args)"
    assert str(inspect.signature(update)) == (
        "(args, model_list, ens_v_f, hv, obs_y, ens_i_innov, mean_ens_v_f, "
        "mean_hv, sigma_y=None, infl=1.0, loc_radius=None)"
    )
    for module_name in ("ete_lres", "corr_terms"):
        module = importlib.import_module(f"psef.models.{module_name}")
        assert "set_models" in dir(module)
        namespace = {}
        exec(f"from psef.models.{module_name} import *", namespace)
        assert namespace["set_models"] is legacy.set_models


@pytest.mark.parametrize("first_import", ["psef.training.legacy", "psef.models.corr_terms", "psef.models.ete_lres"])
def test_original_model_imports_do_not_create_a_cycle(first_import):
    result = subprocess.run(
        [sys.executable, "-c", f"""
import importlib
importlib.import_module({first_import!r})
from psef.models.ete_lres import set_models
from psef.models.corr_terms import _process_analysis_step
from psef.training import legacy
assert set_models is legacy.set_models
assert _process_analysis_step is legacy._process_analysis_step
"""],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("architecture,module_name", [("EtE-LRes", "ete_lres"), ("CorrTerms", "corr_terms")])
def test_original_factory_and_checkpoint_round_trip(tmp_path, architecture, module_name):
    factory = importlib.import_module(f"psef.models.{module_name}").set_models
    args = _paper_args(architecture)
    models = factory(args)
    assert isinstance(models, list) and len(models) == 5
    optimizer = torch.optim.Adam([p for module in models for p in module.parameters()], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    path = tmp_path / "checkpoint.pth"
    save_checkpoint(models, optimizer, scheduler, filename=path)
    stored = torch.load(path, map_location="cpu", weights_only=True)
    assert set(stored) == {"model_state_dict", "optimizer_state_dict", "scheduler_state_dict"}
    assert isinstance(stored["model_state_dict"], list) and len(stored["model_state_dict"]) == 5

    restored = factory(args)
    returned, returned_optimizer, returned_scheduler = load_checkpoint(
        restored, optimizer, scheduler, filename=path, use_data_parallel=False,
    )
    assert returned is restored
    assert returned_optimizer is optimizer and returned_scheduler is scheduler
    for original_module, restored_module in zip(models, restored):
        for name, tensor in original_module.state_dict().items():
            torch.testing.assert_close(restored_module.state_dict()[name], tensor, rtol=0, atol=0)


def test_new_corrterms_api_matches_original_perturbed_observation_path():
    from psef.models.corr_terms import _process_analysis_step
    from psef.utils.legacy import mean0

    model = LearnedAnalysis(3, 1, architecture="CorrTerms", hidden_dim=8, st_output_dim=4, st_num_seeds=1)
    args = _paper_args("CorrTerms")
    forecast = torch.tensor([[[-1.0, 0.5, 0.0], [0.3, 1.0, 0.2], [1.2, -0.2, 0.7]]])
    observation = torch.tensor([[0.4]])
    predicted = forecast[..., :1]
    perturbations = args.sigma_y * torch.randn(predicted.shape, generator=torch.Generator().manual_seed(61))
    # This is the pre-existing experiment path: center and restore the noise's
    # expected variance after estimating the ensemble mean.
    innovation = observation[:, None, :] - predicted - mean0(perturbations)
    expected, _ = _process_analysis_step(
        args, model.components, forecast, predicted, observation[:, None, :],
        innovation, forecast.mean(dim=1, keepdim=True), predicted.mean(dim=1, keepdim=True),
    )
    actual = model(
        forecast, observation, lambda state: state[..., :1], args.sigma_y,
        generator=torch.Generator().manual_seed(61),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
