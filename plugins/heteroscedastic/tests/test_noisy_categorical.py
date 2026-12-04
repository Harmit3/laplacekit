"""`NoisyCategorical` (the fit side) and `NoisyHead`.

The fit treats the mean half as a plain softmax classifier, so the references are a
plain `lk.Categorical` fit of the mean head and dense `torch.func` Jacobians.
"""

import dataclasses
import io

import pytest
import torch
import torch.nn.functional as F
from laplacekit_heteroscedastic import NoisyCategorical, NoisyHead
from torch import nn
from torch.func import functional_call, hessian, jacrev

import laplacekit as lk
from laplacekit.core import (
    CapabilityError,
    HasEventAxes,
    HasOutputCheck,
    HasOutputHessian,
    HasSample,
    HasTargetCheck,
    HasTargetMask,
    StructureError,
)

CONNECTIVITY = "informed" in {f.name for f in dataclasses.fields(lk.core.Capabilities)}

DT = torch.float64
C, HW, N, VOID = 3, 4, 5, 255


class TwoHead(nn.Module):
    """A conv body and a `NoisyHead` on the class axis 1: outputs `[N, 2C, 4, 4]`."""

    def __init__(self, c_in: int = 2, width: int = 4, c: int = C) -> None:
        super().__init__()

        self.body = nn.Conv2d(c_in, width, 1)
        self.head = NoisyHead(nn.Conv2d(width, c, 1), nn.Conv2d(width, c, 1), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.body(x)))


class MeanOnly(nn.Module):
    """`TwoHead` without its noise head: outputs `[N, C, 4, 4]`."""

    def __init__(self, two: TwoHead) -> None:
        super().__init__()

        self.body = two.body
        self.mean = two.head.mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mean(torch.tanh(self.body(x)))


class Flat(nn.Module):
    """An MLP with a `NoisyHead` on the last axis: outputs `[N, 2C]`."""

    def __init__(self) -> None:
        super().__init__()

        self.body = nn.Linear(2, 4)
        self.head = NoisyHead(nn.Linear(4, C), nn.Linear(4, C))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.body(x)))


class NoiseLast(nn.Module):
    """Two heads written by hand, the noise head (on detached features) running last."""

    def __init__(self) -> None:
        super().__init__()

        self.body = nn.Conv2d(2, 4, 1)
        self.mean = nn.Conv2d(4, C, 1)
        self.noise = nn.Conv2d(4, C, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.body(x))
        mean = self.mean(h)

        return torch.cat([mean, self.noise(h.detach())], 1)


class Bumped(nn.Module):
    """`TwoHead` plus the input's third channel on every output channel.

    The third channel is nonzero only at void pixels, so it changes the logits there.
    """

    def __init__(self, two: TwoHead) -> None:
        super().__init__()

        self.two = two

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.two(x[:, :2]) + x[:, 2:]


def _two_head(seed: int = 0) -> TwoHead:
    torch.manual_seed(seed)

    return TwoHead().to(DT)


def _data(seed: int = 1, void: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, 2, HW, HW, generator=g, dtype=DT)
    y = torch.randint(0, C, (N, HW, HW), generator=g)

    if void:
        y[0, 0, 0] = VOID
        y[2, 1:3, :] = VOID

    return x, y


def _outputs(class_dim: int, seed: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Outputs `[N, 2C, 2]` (class axis 1) or `[N, 2, 2C]` (class axis -1), and targets."""

    g = torch.Generator().manual_seed(seed)
    f = torch.randn(N, 2, 2 * C, generator=g, dtype=DT)
    y = torch.randint(0, C, (N, 2), generator=g)

    return (f.movedim(-1, 1) if class_dim == 1 else f), y


def _fit(model, data, lik, **kw) -> lk.LaplacePosterior:
    kw = {"subset": lk.subsets.all, "hessian_approx": lk.DenseGGN(), **kw}

    return lk.laplace(model, data, lik, hyper_tuner=None, **kw)


def _dense_blocks(post: lk.LaplacePosterior) -> dict[str, torch.Tensor]:
    return {k: b.mat for k, b in post.curvature.blocks.items()}


def _reference(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, list]:
    """The masked GGN `Σ_n J_nᵀ M H M J_n / N` over all parameters, in name order."""

    params = {k: v.detach() for k, v in model.named_parameters()}
    jac = jacrev(lambda p: functional_call(model, p, (x,)))(params)
    jac = torch.cat([jac[k].reshape(N, 2 * C * HW * HW, -1) for k in params], -1)

    # H per position: diag(q) - q qᵀ on the mean channels, zero on the noise channels.
    with torch.no_grad():
        mean = model(x)[:, :C]

    q = torch.softmax(mean, 1).movedim(1, -1)  # [N, 4, 4, C]
    block = torch.diag_embed(q) - q.unsqueeze(-1) * q.unsqueeze(-2)
    h = torch.zeros(N, 2 * C, HW * HW, 2 * C, HW * HW, dtype=DT)

    for pos in range(HW * HW):
        h[:, :C, pos, :C, pos] = block.reshape(N, HW * HW, C, C)[:, pos]

    h = h.reshape(N, 2 * C * HW * HW, 2 * C * HW * HW)

    m = (y != VOID).unsqueeze(1).expand(N, 2 * C, HW, HW).reshape(N, -1).to(DT)
    h = h * m[:, :, None] * m[:, None, :]

    ref = torch.einsum("nep,nef,nfq->pq", jac, h, jac) / N

    return ref, [(k, v.numel()) for k, v in params.items()]


def _split_reference(ref: torch.Tensor, sizes: list) -> dict[str, torch.Tensor]:
    """The reference's diagonal blocks per module (`body`, `head.mean`, `head.noise`)."""

    out, start = {}, 0
    modules: dict[str, int] = {}

    for name, n in sizes:
        modules[name.rsplit(".", 1)[0]] = modules.get(name.rsplit(".", 1)[0], 0) + n

    for module, n in modules.items():
        out[module] = ref[start : start + n, start : start + n]
        start += n

    return out


def test_protocols():
    lik = NoisyCategorical()

    for proto in (
        HasOutputHessian,
        HasSample,
        HasTargetMask,
        HasEventAxes,
        HasOutputCheck,
        HasTargetCheck,
    ):
        assert isinstance(lik, proto), proto

    assert not isinstance(lik, lk.Categorical)

    # The mask drops the class axis, made non-negative.
    assert lik.event_axes(torch.zeros(N, 2, 2 * C)) == (2,)
    assert NoisyCategorical(class_dim=1).event_axes(torch.zeros(N, 2 * C, 2)) == (1,)


@pytest.mark.parametrize("class_dim", [1, -1])
def test_log_prob_is_plain_categorical(class_dim):
    f, y = _outputs(class_dim)
    lik = NoisyCategorical(class_dim=class_dim)
    mean, noise = f.chunk(2, class_dim)

    want = -F.cross_entropy(mean.movedim(class_dim, 1), y, reduction="none")
    torch.testing.assert_close(lik.log_prob(f, y), want)

    # The noise half is never read.
    other = torch.cat([mean, noise + torch.randn_like(noise) * 3], class_dim)
    torch.testing.assert_close(lik.log_prob(other, y), want)

    g = torch.func.grad(lambda f: lik.log_prob(f, y).sum())(f)
    _, g_noise = g.chunk(2, class_dim)
    assert torch.equal(g_noise, torch.zeros_like(g_noise))


@pytest.mark.parametrize("class_dim", [1, -1])
def test_output_hessian_matches_autograd(class_dim):
    f, y = _outputs(class_dim)
    lik = NoisyCategorical(class_dim=class_dim)
    op = lik.output_hessian(f)
    dense = op.dense()
    event = f[0].numel()

    assert dense.shape == (N, event, event)

    for n in range(N):

        def nll(flat, n=n):
            return -lik.log_prob(flat.reshape(1, *f.shape[1:]), y[n : n + 1]).sum()

        want = hessian(nll)(f[n].reshape(-1))
        torch.testing.assert_close(dense[n], want)

    # mv and diagonal agree with the dense matrix.
    v = torch.randn_like(f)
    mv = torch.einsum("nef,nf->ne", dense, v.reshape(N, -1)).reshape(f.shape)
    torch.testing.assert_close(op.mv(v), mv)
    torch.testing.assert_close(op.diagonal().reshape(N, -1), dense.diagonal(dim1=1, dim2=2))

    # A from sqrt_mv on a basis: column i is A e_i, and A Aᵀ = H.
    basis = torch.eye(event, dtype=DT).reshape(event, 1, *f.shape[1:]).expand(-1, N, *f.shape[1:])
    cols = torch.stack([op.sqrt_mv(e).reshape(N, event) for e in basis], -1)
    torch.testing.assert_close(cols @ cols.mT, dense, atol=1e-6, rtol=0)


def test_dense_ggn_matches_reference():
    model = _two_head()
    x, y = _data()
    post = _fit(model, [(x, y)], NoisyCategorical(class_dim=1, ignore_index=VOID))

    ref, sizes = _reference(model, x, y)
    want = _split_reference(ref, sizes)
    got = _dense_blocks(post)

    assert set(got) == set(want)

    for k in got:
        torch.testing.assert_close(got[k], want[k], atol=1e-5, rtol=0)

    assert torch.equal(got["head.noise"], torch.zeros_like(got["head.noise"]))
    assert got["head.mean"].abs().max() > 1e-3


def test_diag_ggn_matches_reference():
    model = _two_head()
    x, y = _data()
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID)
    post = _fit(model, [(x, y)], lik, hessian_approx=lk.DiagGGN())

    ref, sizes = _reference(model, x, y)
    want = _split_reference(ref, sizes)

    for k, b in post.curvature.blocks.items():
        torch.testing.assert_close(b.diag, want[k].diagonal(), atol=1e-5, rtol=0)


def test_matches_plain_categorical_fit():
    model = _two_head()
    x, y = _data()

    noisy = _fit(
        model,
        [(x, y)],
        NoisyCategorical(class_dim=1, ignore_index=VOID),
        subset=lk.subsets.named("head.mean.*"),
    )
    plain = _fit(
        MeanOnly(model),
        [(x, y)],
        lk.Categorical(class_dim=1, ignore_index=VOID),
        subset=lk.subsets.named("mean.*"),
    )

    (got,) = _dense_blocks(noisy).values()
    (want,) = _dense_blocks(plain).values()

    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
    torch.testing.assert_close(noisy.log_marglik(), plain.log_marglik(), atol=1e-5, rtol=0)


def test_mc_fisher_is_consistent():
    lik = NoisyCategorical()
    mean = torch.tensor([[0.5, -1.0, 1.5]])
    f = torch.cat([mean, torch.zeros(1, C)], -1).expand(20_000, -1)

    draws = lik.sample(f, generator=torch.Generator().manual_seed(0))
    freq = torch.bincount(draws, minlength=C) / draws.numel()

    # 20k draws: the standard error of each frequency is below 0.004.
    torch.testing.assert_close(freq, torch.softmax(mean, -1)[0], atol=0.02, rtol=0)

    noisy = torch.cat([mean, torch.full((1, C), 4.0)], -1).expand(20_000, -1)
    again = lik.sample(noisy, generator=torch.Generator().manual_seed(0))

    assert torch.equal(draws, again)


def test_ignore_index_drops_void():
    two = _two_head()
    x, y = _data()
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID)
    model = Bumped(two)

    g = torch.Generator().manual_seed(3)
    bump = torch.randn(N, 1, HW, HW, generator=g, dtype=DT) * 5 * (y == VOID).unsqueeze(1)
    plain = _fit(model, [(torch.cat([x, torch.zeros_like(bump)], 1), y)], lik)
    bumped = _fit(model, [(torch.cat([x, bump], 1), y)], lik)

    for k, mat in _dense_blocks(plain).items():
        torch.testing.assert_close(_dense_blocks(bumped)[k], mat)

    torch.testing.assert_close(bumped.log_marglik(), plain.log_marglik())

    # An all-void batch: zero curvature, no NaN.
    void = _fit(two, [(x, torch.full_like(y, VOID))], lik)

    for mat in _dense_blocks(void).values():
        assert torch.equal(mat, torch.zeros_like(mat))

    assert torch.isfinite(void.log_marglik())

    # uint8 targets give the same fit as int64 ones.
    small = _fit(two, [(x, y.to(torch.uint8))], lik)
    full = _fit(two, [(x, y)], lik)

    for k, mat in _dense_blocks(full).items():
        torch.testing.assert_close(_dense_blocks(small)[k], mat)


class _Counted:
    """An iterable of batches that counts how many it handed out."""

    def __init__(self, batches: list) -> None:
        self.batches = batches
        self.seen = 0

    def __iter__(self):
        for b in self.batches:
            self.seen += 1
            yield b


@pytest.mark.parametrize("n_out", [2 * C - 1, 2])
def test_check_outputs_refuses(n_out):
    torch.manual_seed(0)
    model = nn.Conv2d(2, n_out, 1).to(DT)
    x, y = _data()
    data = _Counted([(x, y), (x, y), (x, y)])

    with pytest.raises(StructureError, match="NoisyCategorical"):
        lk.laplace(model, data, NoisyCategorical(class_dim=1, ignore_index=VOID))

    # Only the probe's first batch was read.
    assert data.seen <= 1


def test_check_outputs_refuses_batch_axis_and_bad_fields():
    with pytest.raises(StructureError, match="class_dim=0"):
        NoisyCategorical(class_dim=0)

    with pytest.raises(ValueError, match="n_noise"):
        NoisyCategorical(n_noise=0)

    # A class axis outside the outputs, or one that lands on the batch axis.
    for class_dim in (3, -3):
        with pytest.raises(StructureError, match="NoisyCategorical"):
            NoisyCategorical(class_dim=class_dim).check_outputs(torch.zeros(N, 2 * C))

    NoisyCategorical().check_outputs(torch.zeros(N, 2 * C))


def test_check_targets_refuses_floats():
    lik = NoisyCategorical()

    for dtype in (DT, torch.bool):
        with pytest.raises(ValueError, match="NoisyCategorical needs class indices"):
            lik.check_targets(torch.zeros(N, dtype=dtype))

    lik.check_targets(torch.zeros(N, dtype=torch.uint8))


def test_targets_shape_mismatch_raises():
    f, y = _outputs(-1)

    with pytest.raises(StructureError, match="NoisyCategorical"):
        NoisyCategorical().log_prob(f, y[:, :1])


def test_noisy_head():
    torch.manual_seed(0)
    order: list[str] = []
    head = NoisyHead(nn.Linear(4, C), nn.Linear(4, C))
    head.mean.register_forward_hook(lambda *_: order.append("mean"))
    head.noise.register_forward_hook(lambda *_: order.append("noise"))

    h = torch.randn(N, 4, requires_grad=True)
    out = head(h)

    torch.testing.assert_close(out, torch.cat([head.mean(h), head.noise(h)], -1))
    assert order[:2] == ["noise", "mean"]

    (g,) = torch.autograd.grad(out[:, C:].sum(), h, allow_unused=True, materialize_grads=True)
    assert torch.equal(g, torch.zeros_like(g))

    # On the class axis 1 of a conv head.
    conv = NoisyHead(nn.Conv2d(4, C, 1), nn.Conv2d(4, C, 1), dim=1)
    z = torch.randn(N, 4, HW, HW)
    torch.testing.assert_close(conv(z), torch.cat([conv.mean(z), conv.noise(z)], 1))


def _leaves(post: lk.LaplacePosterior) -> list[torch.Tensor]:
    return [
        b.mat if isinstance(b, lk.core.Dense) else b.diag for b in post.curvature.blocks.values()
    ]


@pytest.mark.parametrize("kind", ["conv", "flat"])
def test_default_subset_with_noisy_head(kind):
    torch.manual_seed(0)

    if kind == "conv":
        model = TwoHead().to(DT)
        x, y = _data()
        lik = NoisyCategorical(class_dim=1, ignore_index=VOID)
    else:
        model = Flat().to(DT)
        x = torch.randn(N, 2, dtype=DT)
        y = torch.randint(0, C, (N,))
        lik = NoisyCategorical()

    post = lk.laplace(model, [(x, y)], lik, hyper_tuner=None)
    subset = dict(post.provenance)["subset"]

    assert "head.mean." in subset
    assert "noise" not in subset and "body" not in subset

    assert any(leaf.abs().max() > 0 for leaf in _leaves(post))


@pytest.mark.skipif(
    not CONNECTIVITY, reason="last_layer on laplacekit 1.3.0 takes the module that runs last"
)
def test_default_subset_is_mean_head():
    torch.manual_seed(0)
    model = NoiseLast().to(DT)
    x, y = _data()

    post = lk.laplace(
        model, [(x, y)], NoisyCategorical(class_dim=1, ignore_index=VOID), hyper_tuner=None
    )
    subset = dict(post.provenance)["subset"]

    assert "mean." in subset
    assert "noise" not in subset and "body" not in subset

    assert any(leaf.abs().max() > 0 for leaf in _leaves(post))


class _Large(nn.Module):
    """Outputs `[N, 130, 6, 6]`, event 4680, from a mean head with `width` input channels."""

    def __init__(self, width: int) -> None:
        super().__init__()

        self.body = nn.Conv2d(2, width, 1)
        self.head = NoisyHead(nn.Conv2d(width, 65, 1), nn.Conv2d(width, 65, 1), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.body(x)))


@pytest.mark.parametrize(
    ("width", "method"), [(64, "DiagGGN(fisher='mc'"), (4, "DenseGGN(fisher='mc'")]
)
def test_large_event_default_curvature(width, method):
    torch.manual_seed(0)
    model = _Large(width)
    x = torch.randn(2, 2, 6, 6)
    y = torch.randint(0, 65, (2, 6, 6))
    y[0, 0] = VOID
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID)
    subset = lk.subsets.named("head.mean.*")

    assert 130 * 36 > lk.core.MAX_DENSE_EVENT

    post = lk.laplace(model, [(x, y)], lik, subset=subset, hyper_tuner=None)
    assert method in dict(post.provenance)["hessian_approx"]

    with pytest.raises(StructureError, match="MAX_DENSE_EVENT"):
        lik.output_hessian(model(x)).dense()

    with pytest.raises(CapabilityError):
        lk.laplace(model, [(x, y)], lik, subset=subset, hessian_approx=lk.KFAC(), hyper_tuner=None)


def test_save_load_roundtrip():
    model = _two_head()
    x, y = _data()
    lik = NoisyCategorical(class_dim=1, ignore_index=VOID, n_noise=7, seed=3)
    post = _fit(model, [(x, y)], lik, subset=lk.subsets.named("head.mean.*"))

    buf = io.BytesIO()
    lk.save(post, buf)
    buf.seek(0)

    assert lk.load(buf, model).likelihood == lik
