"""Errors a user meets often: they name what the user passed and how to fix it."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import laplacekit as lk


def _regression():
    torch.manual_seed(0)
    x, y = torch.randn(64, 5), torch.randn(64, 1)
    model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1))

    return model, x, y


# --- inputs that are not tensors (issue #4) ---------------------------------------------


@pytest.fixture(scope="module")
def regression_post():
    model, x, y = _regression()

    return lk.laplace(model, [(x, y)], lk.Gaussian()), x


@pytest.mark.parametrize(
    ("call", "name"),
    [
        (lambda post, x: lk.predict(post, x), "predict"),
        (lambda post, x: lk.predict_outputs(post, x), "predict_outputs"),
        (lambda post, x: lk.sample_outputs(post, x, 2), "sample_outputs"),
    ],
)
def test_numpy_inputs_name_the_call(regression_post, call, name):
    post, x = regression_post

    with pytest.raises(TypeError, match=rf"^{name} takes .*tensor.*got ndarray.*torch\.as_tensor"):
        call(post, x.numpy())


def test_mapping_with_a_numpy_value_is_refused(regression_post):
    post, x = regression_post

    with pytest.raises(TypeError, match=r"^predict takes .*got ndarray at 'x'"):
        lk.predict(post, {"x": x.numpy()})


# --- target shapes (issue #3) -----------------------------------------------------------


def test_target_shape_error_shows_the_users_batch():
    torch.manual_seed(0)
    x, y = torch.randn(500, 5), torch.randn(500)
    model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1))
    loader = DataLoader(TensorDataset(x, y), batch_size=128)

    with pytest.raises(lk.StructureError) as info:
        lk.laplace(model, loader, lk.Gaussian())

    message = str(info.value)

    assert "(128, 1)" in message
    assert "(128,)" in message
    assert "(2," not in message


# --- a random forward pass (issue #15) ----------------------------------------------------


def _dropout():
    torch.manual_seed(0)
    x, y = torch.randn(200, 5), torch.randint(0, 3, (200,))
    model = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, 3))

    return model, [(x[:100], y[:100]), (x[100:], y[100:])], x


@pytest.mark.parametrize("hessian_approx", [None, lk.KFAC()])
def test_laplace_refuses_a_random_forward(hessian_approx):
    model, data, _ = _dropout()
    model.train()

    with pytest.raises(lk.CapabilityError, match=r"random.*model\.eval\(\)"):
        lk.laplace(model, data, lk.Categorical(), hessian_approx=hessian_approx)


@pytest.mark.parametrize("method", [None, lk.WeightSamples(4)])
def test_predict_refuses_a_random_forward(method):
    model, data, x = _dropout()
    model.eval()
    post = lk.laplace(model, data, lk.Categorical(), hessian_approx=lk.KFAC())
    model.train()

    with pytest.raises(lk.CapabilityError, match=r"^predict: .*random.*model\.eval\(\)"):
        lk.predict(post, x[:4], method)


def test_eval_mode_still_fits_and_predicts():
    model, data, x = _dropout()
    model.eval()
    post = lk.laplace(model, data, lk.Categorical())

    assert lk.predict(post, x[:4]).probs.shape == (4, 3)
