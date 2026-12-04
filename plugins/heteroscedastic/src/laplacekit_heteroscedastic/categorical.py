r"""The `NoisyCategorical` likelihood and `NoisyHead`, for classification with noisy logits.

The outputs hold two halves of $C$ entries on the class axis: the mean logits $\mu$ and
the log-variances $\log \sigma^2$. The fit treats the mean half as a plain softmax
classifier, so the Laplace approximation covers the mean head only.
"""

from typing import cast

import torch
from torch import Tensor, nn
from torch.func import vmap

import laplacekit as lk
from laplacekit.core import (
    MAX_DENSE_EVENT,
    OutputHessian,
    Outputs,
    StructureError,
    Targets,
    pytree,
    sample,
    static,
)

__all__ = ["NoisyCategorical", "NoisyHead"]


class NoisyHead(nn.Module):
    r"""A last layer that joins a mean head and a noise head into $[\mu, \log \sigma^2]$.

    Use it to end a classifier for `NoisyCategorical`:

    ```python
    head = lk.heteroscedastic.NoisyHead(nn.Linear(32, 3), nn.Linear(32, 3))
    nn.init.constant_(head.noise.bias, -5.0)  # start near the plain classifier
    ```

    The noise head reads detached features, so its gradients never reach the body or the
    mean head. It runs first and the mean head last, which lets `lk.subsets.last_layer` pick
    the mean head on laplacekit 1.3.0 too, where it takes the module that runs last. The
    noise head is not initialised here.

    Args:
        mean: The head that outputs the mean logits $\mu$, `C` entries on `dim`.
        noise: The head that outputs the log-variances $\log \sigma^2$, shaped like the
            mean logits.
        dim: The class axis of both heads' outputs. Use 1 for a segmentation map
            `[N, C, H, W]`.
    """

    def __init__(self, mean: nn.Module, noise: nn.Module, dim: int = -1) -> None:
        super().__init__()

        self.mean = mean
        self.noise = noise
        self.dim = dim

    def forward(self, h: Tensor) -> Tensor:
        r"""The joined outputs $[\mu, \log \sigma^2]$.

        Args:
            h: The features both heads read.

        Returns:
            `cat([mean(h), noise(h.detach())], dim)`.
        """

        noise = self.noise(h.detach())
        mean = self.mean(h)

        return torch.cat([mean, noise], self.dim)


@pytree
class _MeanHessian:
    """The output Hessian of the mean half on the class axis `dim`, zero on the noise half.

    Its square root is A = diag(A_mean, 0), so A Aᵀ = H.
    """

    inner: OutputHessian
    dim: int = static()

    def _pad(self, mean: Tensor) -> Tensor:
        return torch.cat([mean, torch.zeros_like(mean)], self.dim)

    def _mean(self, v: Tensor) -> Tensor:
        return v.chunk(2, self.dim)[0]

    def mv(self, v: Tensor, /) -> Tensor:
        return self._pad(self.inner.mv(self._mean(v)))

    def sqrt_mv(self, v: Tensor, /) -> Tensor:
        return self._pad(self.inner.sqrt_mv(self._mean(v)))

    def diagonal(self) -> Tensor:
        return self._pad(self.inner.diagonal())

    def dense(self) -> Tensor:
        """[N, E, E] over each example's flattened outputs, both halves."""

        diag = self.diagonal()
        n, event, shape = diag.shape[0], diag[0].numel(), diag.shape[1:]

        if event > MAX_DENSE_EVENT:
            raise StructureError(
                f"dense NoisyCategorical Hessian with event size {event} (both halves) is "
                f'above MAX_DENSE_EVENT={MAX_DENSE_EVENT}; DenseGGN(fisher="mc") and '
                f'DiagGGN(fisher="mc") draw targets instead and work at any output size'
            )

        # Column i of H is H e_i. vmap over the basis axis keeps the outputs' shape in `mv`.
        basis = torch.eye(event, dtype=diag.dtype, device=diag.device)
        basis = basis.reshape(1, event, *shape).expand(n, event, *shape)
        cols = vmap(self.mv, in_dims=1, out_dims=1)(basis)

        return cols.reshape(n, event, event)  # symmetric, so rows and columns agree


@pytree
class NoisyCategorical:
    r"""A softmax likelihood over noisy logits, with the Laplace approximation on the mean.

    The outputs hold two halves of $C$ entries each on the class axis, the mean logits
    $\mu$ and the log-variances $\log \sigma^2$. End the model with `NoisyHead`:

    ```python
    lik = lk.heteroscedastic.NoisyCategorical()  # the model ends with NoisyHead
    post = lk.laplace(model, data, likelihood=lik)  # last_layer: the mean head
    ```

    The fit treats the mean head as a plain classifier at the mode of its softmax
    likelihood. With $q = \operatorname{softmax}(\mu)$ at each position,

    $$\log p(y \mid f) = \log q_y, \qquad H = \operatorname{diag}(q, 0) - (q, 0)(q, 0)^\top,$$

    so the noise half is never read, and the output Hessian $H$ is zero on it. The
    posterior is then that of `lk.Categorical` on the mean head. The noise enters only
    in predictions.

    Targets are class indices shaped like the outputs without the class axis.
    `ignore_index` leaves out the positions with that label, such as the void pixels
    (255) of a segmentation map, from the fit and every curvature.

    Each example's event has $2C$ entries per position. The exact curvatures need $C$
    times the number of positions to be at most 2048, and exact `DiagGGN` spends half its
    passes on the noise half, where the Hessian is zero. Larger outputs get a default
    curvature that draws targets (the MC Fisher). KFAC refuses this likelihood.

    Args:
        class_dim: The class axis of the outputs. Use 1 for a segmentation map
            `[N, 2C, H, W]`. The default is the last axis.
        ignore_index: The label of the positions that don't count. Each batch then needs
            targets.
        n_noise: The number of noise draws in predictions.
        seed: Seeds the noise draws in predictions.

    Raises:
        StructureError: `class_dim` is 0, the batch axis.
        ValueError: `n_noise` is below 1.
    """

    class_dim: int = static(default=-1)
    ignore_index: int | None = static(default=None)
    n_noise: int = static(default=16)
    seed: int = static(default=0)

    def __post_init__(self) -> None:
        if self.class_dim == 0:
            raise StructureError(
                "NoisyCategorical(class_dim=0) puts the classes on the batch axis; outputs are "
                "[N, ...], so use a class axis of 1 or more, or a negative one"
            )

        if self.n_noise < 1:
            raise ValueError(f"NoisyCategorical needs n_noise >= 1, got {self.n_noise}")

    def _categorical(self) -> lk.Categorical:
        """The plain softmax likelihood of the mean half."""

        return lk.Categorical(class_dim=self.class_dim, ignore_index=self.ignore_index)

    def _split(self, f: Outputs) -> tuple[Tensor, Tensor]:
        r"""The mean logits $\mu$ and the log-variances $\log \sigma^2$, each with $C$ classes."""

        self.check_outputs(f)
        mean, log_var = cast(Tensor, f).chunk(2, self.class_dim)

        return mean, log_var

    def check_outputs(self, f: Outputs, /) -> None:
        r"""Raise `StructureError` unless the class axis holds two halves of at least 2 classes.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$, `[N, ..., 2C]` or `[N, 2C, ...]`.
        """

        ft = cast(Tensor, f)
        dim = self.class_dim
        on_axis = ft.ndim >= 2 and -ft.ndim <= dim < ft.ndim and dim % ft.ndim != 0

        if on_axis and ft.shape[dim] % 2 == 0 and ft.shape[dim] >= 4:
            return

        raise StructureError(
            f"NoisyCategorical(class_dim={dim}) needs outputs with 2C entries on the class "
            f"axis, the mean logits and the log-variances of C >= 2 classes joined, and the "
            f"batch axis first; got {tuple(ft.shape)}. End the model with "
            f"lk.heteroscedastic.NoisyHead(mean, noise, dim={dim})"
        )

    def check_targets(self, y: Targets, /) -> None:
        """Raise `ValueError` unless the targets are integer class indices.

        Any integer dtype passes, `uint8` included, and so does `ignore_index`.

        Args:
            y: The batch's targets.
        """

        t = cast(Tensor, y)

        if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
            raise ValueError(
                f"NoisyCategorical needs class indices as targets (an integer tensor), got "
                f"{t.dtype}; pass y.long()"
            )

    def log_prob(self, f: Outputs, y: Targets, /) -> Tensor:
        r"""$\log \operatorname{softmax}(\mu)_y$ at each position, with no mask applied.

        The log-variances are not read. A label `ignore_index` outside the class range is
        evaluated as class 0; `lk.core.log_prob` applies the mask.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$.
            y: The class indices, shaped like $f$ without the class axis.

        Returns:
            The log-likelihood per example and position, shaped like `y`.

        Raises:
            StructureError: $f$ is not shaped as `check_outputs` needs, or `y` is not
                shaped like $f$ without the class axis.
        """

        mean, _ = self._split(f)
        yt = cast(Tensor, y)
        want = mean.movedim(self.class_dim, -1).shape[:-1]

        if yt.shape != want:
            raise StructureError(
                f"NoisyCategorical needs targets shaped like the outputs without the class "
                f"axis, {tuple(want)} for outputs {tuple(cast(Tensor, f).shape)}; got "
                f"{tuple(yt.shape)}"
            )

        return self._categorical().log_prob(mean, y)

    def sample(self, f: Outputs, /, *, generator: torch.Generator | None = None) -> Targets:
        r"""Class indices drawn from $\operatorname{softmax}(\mu)$, ignoring the noise.

        This is the draw the MC Fisher takes, so it matches `log_prob`.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$.
            generator: The generator to draw with. `None` means torch's global RNG.

        Returns:
            Class indices shaped like $f$ without the class axis.
        """

        mean, _ = self._split(f)

        return sample(self._categorical(), mean, generator=generator)

    def output_hessian(self, f: Outputs, /) -> OutputHessian:
        r"""$\operatorname{diag}(q) - q q^\top$ on the mean half, zero on the noise half.

        Args:
            f: The outputs $[\mu, \log \sigma^2]$.

        Returns:
            The output Hessian as an operator over vectors shaped like $f$.
        """

        mean, _ = self._split(f)

        return _MeanHessian(self._categorical().output_hessian(mean), self.class_dim)

    def target_mask(self, y: Targets | None, /) -> Tensor | None:
        """`y != ignore_index`, or None without `ignore_index`.

        Args:
            y: The batch's targets, or `None` when the batch has none.

        Returns:
            A bool tensor shaped like the targets, True where a position counts, or `None`
            without `ignore_index`.

        Raises:
            CapabilityError: `ignore_index` is set and `y` is `None`.
        """

        return self._categorical().target_mask(y)

    def valid_targets(self, y: Targets, /) -> Targets:
        """The targets with class 0 at the ignored positions, in their own dtype.

        Args:
            y: The batch's targets.

        Returns:
            `y` without `ignore_index`, or `y` itself without `ignore_index` set.
        """

        return self._categorical().valid_targets(y)

    def event_axes(self, f: Outputs, /) -> tuple[int, ...]:
        """The class axis, the event of each position.

        Args:
            f: The outputs.

        Returns:
            `(class_dim,)`, made non-negative.
        """

        return (self.class_dim % cast(Tensor, f).ndim,)
