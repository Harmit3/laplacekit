"""A posterior's stored state agrees with what it is used with: copies, swaps, data sizes."""

import copy
import io
import pickle

import pytest
import torch
from torch import nn

import laplacekit as lk


def _fit(subset=lk.subsets.last_layer):
    torch.manual_seed(0)
    x, y = torch.randn(32, 2), torch.randn(32, 1)
    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))

    return lk.laplace(model, [(x, y)], lk.Gaussian(), subset=subset), x


# --- copies (issue #2) --------------------------------------------------------------------


@pytest.mark.parametrize("subset", [lk.subsets.last_layer, lk.subsets.all])
def test_deepcopy_predicts_like_the_original(subset):
    post, x = _fit(subset)
    want = lk.predict(post, x[:3])

    got = lk.predict(copy.deepcopy(post), x[:3])

    torch.testing.assert_close(got.mean, want.mean)
    torch.testing.assert_close(got.variance, want.variance)


@pytest.mark.parametrize(
    "roundtrip",
    [
        lambda p: pickle.loads(pickle.dumps(p)),
        lambda p: torch.load(_saved(p), weights_only=False),
    ],
    ids=["pickle", "torch.save"],
)
def test_pickled_posterior_predicts_like_the_original(roundtrip):
    post, x = _fit()
    want = lk.predict(post, x[:3])

    got = lk.predict(roundtrip(post), x[:3])

    torch.testing.assert_close(got.mean, want.mean)
    torch.testing.assert_close(got.variance, want.variance)


def _saved(post):
    buf = io.BytesIO()
    torch.save(post, buf)
    buf.seek(0)

    return buf


def test_copy_of_a_stale_posterior_stays_stale():
    post, x = _fit()

    with torch.no_grad():
        post.model.module[0].weight.add_(1.0)  # a fixed parameter, edited in place

    with pytest.raises(RuntimeError, match="changed in place"):
        lk.predict(post, x[:3])

    with pytest.raises(RuntimeError, match="changed in place"):
        lk.predict(copy.deepcopy(post), x[:3])


def test_copy_follows_its_own_module():
    post, x = _fit()
    twin = copy.deepcopy(post)

    with torch.no_grad():
        twin.model.module[0].weight.add_(1.0)

    lk.predict(post, x[:3])  # the original's module is untouched

    with pytest.raises(RuntimeError, match="changed in place"):
        lk.predict(twin, x[:3])


# --- swapping the likelihood (issue #6) ---------------------------------------------------


def _regression(lik):
    torch.set_default_dtype(torch.float64)

    try:
        torch.manual_seed(0)
        x, y = torch.randn(40, 3), torch.randn(40, 1)
        model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1))
        prior = lk.priors.Isotropic(torch.tensor(1.0))

        return lk.laplace(model, [(x, y)], lik, prior=prior, hyper_tuner=None), x
    finally:
        torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("fitted", [lambda: lk.Gaussian(sigma=0.25), lambda: lk.Gaussian()])
def test_replace_refuses_another_fit_time_sigma(fitted):
    post, _ = _regression(fitted())

    with pytest.raises(lk.StructureError, match=r"fit time.*lk\.replace\(post\.likelihood"):
        lk.replace(post, likelihood=lk.Gaussian(sigma=torch.tensor(0.5, dtype=torch.float64)))


def test_replacing_a_learned_sigma_matches_a_direct_fit():
    direct, x = _regression(lk.Gaussian(sigma=0.5))
    learned, _ = _regression(lk.Gaussian())
    half = torch.tensor(0.5, dtype=torch.float64)

    swapped = lk.replace(learned, likelihood=lk.replace(learned.likelihood, sigma=half))

    torch.testing.assert_close(swapped.log_marglik(), direct.log_marglik())
    torch.testing.assert_close(lk.predict(swapped, x).variance, lk.predict(direct, x).variance)


def test_replace_keeps_a_likelihood_with_the_same_fit_time_part():
    post, _ = _regression(lk.Gaussian(sigma=0.25))

    same = lk.replace(post, likelihood=lk.Gaussian(sigma=torch.tensor(0.25, dtype=torch.float64)))

    torch.testing.assert_close(same.log_marglik(), post.log_marglik())


# --- data sizes: weights and n_data (issue #7) --------------------------------------------


def _weighted(data, **kw):
    torch.set_default_dtype(torch.float64)

    try:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1))
        lik = lk.Gaussian(sigma=torch.tensor(0.5))
        prior = lk.priors.Isotropic(torch.tensor(1.0))

        return lk.laplace(model, data, lik, prior=prior, hyper_tuner=None, **kw)
    finally:
        torch.set_default_dtype(torch.float32)


def _xy():
    g = torch.Generator().manual_seed(1)

    return torch.randn(30, 3, generator=g, dtype=torch.float64), torch.randn(
        30, 1, generator=g, dtype=torch.float64
    )


def _same(a, b):
    torch.testing.assert_close(a.n_data, b.n_data.to(a.n_data.dtype))
    torch.testing.assert_close(a.log_marglik(), b.log_marglik())
    torch.testing.assert_close(a.variance["2.bias"], b.variance["2.bias"])


def test_weight_two_is_the_data_twice():
    x, y = _xy()
    weighted = _weighted([lk.Batch(inputs=x, targets=y, weights=torch.full((30,), 2.0))])
    twice = _weighted([(torch.cat([x, x]), torch.cat([y, y]))])

    _same(weighted, twice)


def test_weight_zero_drops_the_example():
    x, y = _xy()
    w = torch.cat([torch.ones(15), torch.zeros(15)])
    weighted = _weighted([lk.Batch(inputs=x, targets=y, weights=w)])
    dropped = _weighted([(x[:15], y[:15])])

    _same(weighted, dropped)


@pytest.mark.parametrize("lik", ["fixed", "learned"])
def test_n_data_scales_the_data_fit_like_the_curvature(lik):
    x, y = _xy()

    def fit(data):
        torch.set_default_dtype(torch.float64)

        try:
            torch.manual_seed(0)
            model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1))
            g = lk.Gaussian(sigma=torch.tensor(0.5)) if lik == "fixed" else lk.Gaussian()
            prior = lk.priors.Isotropic(torch.tensor(1.0))

            return lk.laplace(model, data, g, prior=prior, hyper_tuner=None)
        finally:
            torch.set_default_dtype(torch.float32)

    scaled = fit(lk.data.from_loader([(x, y)], n_data=60))
    twice = fit([(torch.cat([x, x]), torch.cat([y, y]))])

    _same(scaled, twice)


# --- loading onto the model kind of the fit (issue #11) -----------------------------------


def halved(module):
    """A wrapper the fit takes in place of the module, as plugin wrappers do."""

    call = lk.core.ModelFn.from_module(module)

    def forward(params, inputs):
        return call(params, inputs) / 2

    return lk.core.ModelFn(forward, module)


def _saved_bytes(post):
    buf = io.BytesIO()
    lk.save(post, buf)

    return buf.getvalue()


def _wrapped_fit():
    torch.manual_seed(0)
    x, y = torch.randn(32, 2), torch.randn(32, 1)
    module = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))

    return lk.laplace(halved(module), [(x, y)], lk.Gaussian()), module, x


def test_load_refuses_the_plain_module_of_a_wrapped_fit():
    post, module, x = _wrapped_fit()
    blob = _saved_bytes(post)

    with pytest.raises(lk.StructureError, match=r"halved.*plain module"):
        lk.load(io.BytesIO(blob), module)

    loaded = lk.load(io.BytesIO(blob), halved(module))

    torch.testing.assert_close(lk.predict(loaded, x[:3]).mean, lk.predict(post, x[:3]).mean)


def test_load_refuses_a_wrapper_for_a_plain_fit():
    post, x = _fit()
    blob = _saved_bytes(post)

    with pytest.raises(lk.StructureError, match=r"plain module.*halved"):
        lk.load(io.BytesIO(blob), halved(post.model.module))


def test_a_file_without_the_wrapper_record_still_loads():
    post, module, x = _wrapped_fit()
    blob = torch.load(io.BytesIO(_saved_bytes(post)), weights_only=True)

    def strip(spec):
        if isinstance(spec, dict) and set(spec) == {"model"} and isinstance(spec["model"], dict):
            return {"model": spec["model"]["fingerprint"]}

        if isinstance(spec, dict):
            return {k: strip(v) for k, v in spec.items()}

        if isinstance(spec, list):
            return [strip(v) for v in spec]

        return spec

    blob["spec"] = strip(blob["spec"])
    buf = io.BytesIO()
    torch.save(blob, buf)
    buf.seek(0)

    lk.load(buf, halved(module))


# --- review of #22: copies of closures, mixed dtypes, nested posteriors -------------------


@pytest.mark.parametrize("kind", ["selection", "wrapper"])
def test_a_copy_reads_its_own_module(kind):
    if kind == "selection":
        torch.manual_seed(0)
        x, y = torch.randn(32, 2), torch.randn(32, 1)
        module = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
        mask = {"2.weight": torch.tensor([[True, False] * 4])}
        post = lk.laplace(module, [(x, y)], lk.Gaussian(), subset=lk.subsets.from_mask(mask))
    else:
        post, module, x = _wrapped_fit()

    twin = copy.deepcopy(post)
    want = lk.predict(twin, x[:3]).mean

    with torch.no_grad():
        module[0].weight.add_(1.0)  # the original's module only

    torch.testing.assert_close(lk.predict(twin, x[:3]).mean, want)

    with torch.no_grad():
        twin.model.module[0].weight.add_(1.0)

    with pytest.raises(RuntimeError, match="changed in place"):
        lk.predict(twin, x[:3])


def test_same_tree_compares_an_int_and_a_float_by_value():
    from laplacekit.core._pytree import same_tree

    one, one_and_a_half = torch.tensor(1, dtype=torch.int32), torch.tensor(1.5)

    assert not same_tree(one, one_and_a_half)
    assert not same_tree(one_and_a_half, one)
    assert same_tree(one, torch.tensor(1.0))


def test_load_checks_the_root_posterior_wrapper_not_its_prior():
    first, module, x = _wrapped_fit()
    torch.manual_seed(1)
    x2, y2 = torch.randn(32, 2), torch.randn(32, 1)
    second = lk.laplace(module, [(x2, y2)], lk.Gaussian(), prior=first)

    loaded = lk.load(io.BytesIO(_saved_bytes(second)), module)

    torch.testing.assert_close(lk.predict(loaded, x[:3]).mean, lk.predict(second, x[:3]).mean)


def recursive(module):
    """A wrapper whose forward calls itself on halves of the batch."""

    call = lk.core.ModelFn.from_module(module)

    def forward(params, inputs):
        if inputs.shape[0] > 8:
            half = inputs.shape[0] // 2
            return torch.cat([forward(params, inputs[:half]), forward(params, inputs[half:])])

        return call(params, inputs)

    return lk.core.ModelFn(forward, module)


def test_a_copy_keeps_a_self_referencing_forward():
    torch.manual_seed(0)
    x, y = torch.randn(32, 2), torch.randn(32, 1)
    module = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
    post = lk.laplace(recursive(module), [(x, y)], lk.Gaussian())

    twin = copy.deepcopy(post)

    with torch.no_grad():
        module[0].weight.add_(1.0)

    torch.testing.assert_close(lk.predict(twin, x).mean, lk.predict(copy.deepcopy(twin), x).mean)
    cells = dict(
        zip(twin.model.forward.__code__.co_freevars, twin.model.forward.__closure__, strict=True)
    )

    assert cells["forward"].cell_contents is twin.model.forward
