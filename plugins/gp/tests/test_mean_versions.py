"""Mean version guards on the by-hand staged GP fits."""

import pytest
import torch
from laplacekit_gp.fsp import _FSP
from torch import nn

import laplacekit as lk


class _WithPrior:
    def __init__(self, method, prior):
        self.method = method
        self.prior = prior

    @property
    def requires(self):
        return self.method.requires

    def plan(self, params, ctx, /):
        return self.method.plan(params, ctx, self.prior)


@pytest.mark.parametrize("kind", ["fsp", "ella", "valla"])
def test_staged_mean_guard(kind):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1, 3), nn.Tanh(), nn.Linear(3, 1)).double()
    x = torch.linspace(-1, 1, 8, dtype=torch.float64).unsqueeze(1)
    y = x.sin()
    likelihood = lk.Gaussian(sigma=torch.tensor([0.1], dtype=torch.float64))
    fn = lk.core.ModelFn.from_module(model)

    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.0)

    params = dict(model.named_parameters())
    caps = lk.core.probe(fn, likelihood, lk.Batch(x, y), params=params)
    prior = lk.priors.Isotropic()

    if kind == "fsp":
        method = _FSP(
            lk.gp.FunctionPrior(lk.gp.RBF(torch.tensor(0.5, dtype=torch.float64))),
            lk.gp.fixed(x[::2]),
            2,
            "reverse-mode",
        )
    elif kind == "ella":
        method = _WithPrior(lk.gp.ELLA(lk.gp.from_data(4), 2), prior)
    else:
        method = _WithPrior(lk.gp.VaLLA(lk.gp.from_data(4)), prior)

    fit = lk.core.fit_curvature(fn, likelihood, params, method, capabilities=caps)
    post = lk.core.run(fit, lk.data.as_data([(x, y)])).result

    post.check_versions()
    assert post.versions == lk.core.param_versions(fn, post.mean)
    assert post.mean["2.weight"].data_ptr() != params["2.weight"].data_ptr()

    with torch.no_grad():
        post.mean["2.weight"].add_(1.0)

    with pytest.raises(RuntimeError, match=r"posterior parameter '2\.weight' changed in place"):
        post.check_versions()
