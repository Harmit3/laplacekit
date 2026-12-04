"""Behaviour probes of the installed core, shared by the plugin's tests.

The plugin supports laplacekit 1.3.0, which lacks two behaviours some tests need. Each
gate probes the behaviour with public names only, so a plugin bug fails instead of
skipping.
"""

import dataclasses

import pytest
import torch

import laplacekit as lk
from laplacekit.core import CapabilityError, pytree

# `last_layer` skips modules the log-likelihood doesn't depend on (after 1.3.0).
CONNECTIVITY = "informed" in {f.name for f in dataclasses.fields(lk.core.Capabilities)}
NEEDS_CONNECTIVITY = pytest.mark.skipif(
    not CONNECTIVITY, reason="last_layer on laplacekit 1.3.0 takes the module that runs last"
)


@pytree
class _Toy:
    """A likelihood whose distribution is a torch `Categorical`, to probe `entropies`."""

    def log_prob(self, f: torch.Tensor, y: torch.Tensor, /) -> torch.Tensor:
        return self.distribution(f).log_prob(y)

    def distribution(self, f: torch.Tensor, /) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=f)


def _entropies_reads_distribution() -> bool:
    """False on cores whose `entropies` knows only the built-in likelihoods (1.3.0)."""

    try:
        lk.predictive.entropies(_Toy(), torch.zeros(1, 1, 2))
    except CapabilityError:
        return False

    return True


ENTROPIES = _entropies_reads_distribution()
NEEDS_ENTROPIES = pytest.mark.skipif(
    not ENTROPIES, reason="lk.predictive.entropies on this core does not read a distribution"
)
