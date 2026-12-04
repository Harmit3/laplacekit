"""Which devices have float64.

`laplacekit/_dtypes.py` holds the same rule for the built-ins, which import no private
core module. Keep the two in step; a test checks they agree.
"""

import torch

_NO_FLOAT64 = frozenset({"mps"})
"""Device types without float64."""


def wide_dtype(device: torch.device, /) -> torch.dtype:
    """float64, or float32 on a device without float64 (MPS)."""

    return torch.float32 if device.type in _NO_FLOAT64 else torch.float64
