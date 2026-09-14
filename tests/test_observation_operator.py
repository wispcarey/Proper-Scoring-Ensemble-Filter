"""Built-in observation maps preserve state selection and matrix output."""

import torch

from psef.utils.legacy import partial_obs_operator


def test_observation_operator_selects_components_and_returns_projection():
    operator, projection = partial_obs_operator(3, [0, 2], "cpu", obs_fn="identity")
    states = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    torch.testing.assert_close(operator(states), states[..., [0, 2]])
    torch.testing.assert_close(projection, torch.tensor([[1., 0.], [0., 0.], [0., 1.]]))
