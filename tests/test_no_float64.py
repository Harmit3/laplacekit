"""Devices without float64 (MPS): nothing on the device turns float64 (#58).

CI has no MPS. `no_float64` stands in for it on the CPU: the device rule treats the CPU as
having no float64, and every torch function that returns a float64 tensor raises. It
can't tell a CPU tensor from a device one, so it suits paths that need no float64 at all.
"""

from collections.abc import Iterator

import pytest
import torch
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

import laplacekit as lk
from laplacekit import _dtypes
from laplacekit.core import _dtypes as core_dtypes

NO_FLOAT64 = frozenset({"cpu", "mps"})


class _RaiseOnFloat64(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))

        for t in out if isinstance(out, tuple | list) else (out,):
            if isinstance(t, Tensor) and t.dtype == torch.float64:
                raise TypeError(f"{func} made a float64 tensor on a device without float64")

        return out


@pytest.fixture
def no_float64(monkeypatch) -> Iterator[None]:
    monkeypatch.setattr(core_dtypes, "_NO_FLOAT64", NO_FLOAT64)
    monkeypatch.setattr(_dtypes, "_NO_FLOAT64", NO_FLOAT64)

    with _RaiseOnFloat64():
        yield


@pytest.mark.parametrize("rule", [core_dtypes.wide_dtype, _dtypes.wide_dtype])
@pytest.mark.parametrize(
    ("device", "want"),
    [
        ("cpu", torch.float64),
        ("cuda", torch.float64),
        ("meta", torch.float64),
        ("mps", torch.float32),
    ],
)
def test_wide_dtype_follows_the_device(rule, device, want) -> None:
    assert rule(torch.device(device)) == want


def test_the_two_rules_agree() -> None:
    assert core_dtypes._NO_FLOAT64 == _dtypes._NO_FLOAT64


def test_tuning_dtype_follows_the_rule(monkeypatch) -> None:
    from laplacekit.core.tuning import _tuning_dtype

    post = {"w": torch.ones(3), "lam": torch.ones(())}

    assert _tuning_dtype(post) == torch.float64

    monkeypatch.setattr(core_dtypes, "_NO_FLOAT64", NO_FLOAT64)

    assert _tuning_dtype(post) == torch.float32


def test_mode_catches_float64() -> None:
    with pytest.raises(TypeError, match="float64"), _RaiseOnFloat64():
        torch.ones(2).double()


def _mlp(k: int) -> nn.Module:
    torch.manual_seed(0)

    return nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, k))


def test_probe_double_vjp(no_float64) -> None:
    """The double-VJP check runs without float64, so the probe still finds it."""

    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(32, 4, generator=g), torch.randint(0, 3, (32,), generator=g)
    post = lk.laplace(_mlp(3), [(x, y)], lk.Categorical(), hyper_tuner=None)

    assert post.caps.vjp_twice


def test_categorical_fit_tune_predict(no_float64) -> None:
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(32, 4, generator=g), torch.randint(0, 3, (32,), generator=g)
    post = lk.laplace(_mlp(3), [(x, y)], lk.Categorical())
    f = lk.sample_outputs(post, x, 4)

    assert float(post.prior.prior_precision) != 1.0
    assert lk.predict(post, x).probs.dtype == torch.float32
    assert lk.predictive.entropies(post.likelihood, f).epistemic.dtype == torch.float32

    for name in ("brier", "ece", "predictive_nll"):
        assert getattr(lk.objectives, name)([(x, y)])(post).dtype == torch.float32
