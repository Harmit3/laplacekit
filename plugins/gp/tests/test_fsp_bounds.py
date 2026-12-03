"""Opt-in marginal variance bounds for FSP-Laplace (issue #33)."""

import pytest
import torch
from laplacekit_gp.fsp import _bound_output_covariance
from torch import nn

import laplacekit as lk
from laplacekit.core import FactorCov, OutputGaussian, PerInputCov, SampleCov

DT = torch.float64


class _Bump(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1, bias=False, dtype=DT)

    def forward(self, x):
        return self.linear(x * (1 - x))


@pytest.mark.parametrize(
    ("strategy", "n_samples"),
    [("forward-mode", "exact"), ("reverse-mode", "exact"), ("forward-mode", 32)],
)
def test_bound_between_context_points(strategy, n_samples):
    # J(x) = x(1-x), which is much larger halfway between the two context points.
    model = _Bump()
    x = torch.zeros(2, 1, dtype=DT)
    c = torch.tensor([[0.1], [0.9]], dtype=DT)
    q = torch.tensor([[0.02], [0.5], [0.98]], dtype=DT)
    prior = lk.gp.FunctionPrior(lk.gp.RBF(torch.tensor(0.05, dtype=DT)))
    lik = lk.Gaussian(sigma=torch.tensor([0.1], dtype=DT))
    post = lk.gp.fsp_laplace(
        model,
        [(x, x)],
        lik,
        prior=prior,
        context=lk.gp.fixed(c),
        rank=1,
        subset=lk.subsets.all,
    )

    def generator():
        return torch.Generator().manual_seed(17)

    raw = lk.predict_outputs(post, q, strategy=strategy, n_samples=n_samples, generator=generator())
    bounded = post.bounded_outputs(
        q, prior=prior, strategy=strategy, n_samples=n_samples, generator=generator()
    )

    assert raw.variance[1, 0] > 1
    assert (raw.variance[[0, 2]] < 1).all()
    torch.testing.assert_close(bounded.mean, raw.mean)
    torch.testing.assert_close(bounded.variance, raw.variance.clamp_max(1))
    assert type(bounded.cov) is type(raw.cov)

    # The original posterior and default prediction are unaffected.
    again = lk.predict_outputs(
        post, q, strategy=strategy, n_samples=n_samples, generator=generator()
    )
    torch.testing.assert_close(again.variance, raw.variance)


@pytest.mark.parametrize("representation", ["factor", "sample", "dense"])
def test_rescale_covariance_and_zero_bound(representation):
    # Two correlated output entries, with input-dependent prior bounds.
    factor = torch.tensor([[[2.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [2.0, 1.0]]], dtype=DT)
    mean = torch.ones(2, 2, dtype=DT)
    bound = torch.tensor([1.0, 0.0], dtype=DT)
    dense = factor @ factor.mT

    if representation == "factor":
        cov = FactorCov(factor)
    elif representation == "sample":
        cov = SampleCov(factor.movedim(-1, 0) * 2**0.5)
    else:
        cov = PerInputCov(dense, (2,))

    got = _bound_output_covariance(OutputGaussian(mean, cov), bound)
    d = torch.diag_embed(torch.tensor([[0.5, 2**-0.5], [1.0, 0.0]], dtype=DT))
    expected = d @ dense @ d

    torch.testing.assert_close(got.mean, mean)
    torch.testing.assert_close(got.cov.per_input(), expected)
    assert (torch.linalg.eigvalsh(got.cov.per_input()) >= -1e-12).all()
    torch.testing.assert_close(got.variance, expected.diagonal(dim1=-2, dim2=-1))


def test_rescaling_has_finite_gradients_at_zero():
    factor = torch.tensor([[[0.0], [2.0]], [[3.0], [0.0]]], dtype=DT, requires_grad=True)
    bound = torch.tensor([1.0, 0.0], dtype=DT, requires_grad=True)
    out = OutputGaussian(torch.zeros(2, 2, dtype=DT), FactorCov(factor))
    got = _bound_output_covariance(out, bound)
    grads = torch.autograd.grad(got.variance.sum(), (factor, bound))

    assert all(torch.isfinite(g).all() for g in grads)
