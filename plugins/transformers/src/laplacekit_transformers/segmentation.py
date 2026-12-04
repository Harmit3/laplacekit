"""Semantic segmentation models as `ModelFn`s, with their batches.

`semantic_segmentation` wraps a per-pixel `*ForSemanticSegmentation` model (SegFormer,
UperNet, DPT, BEiT, Data2VecVision, MobileViT) so that it returns its logits, and
`prepare_semantic_segmentation` turns image processor batches into a `Batch` whose labels
match the logits' size.
"""

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor, nn
from transformers.utils import ModelOutput

import laplacekit as lk
from laplacekit.core import Inputs, Outputs, Params

__all__ = ["prepare_semantic_segmentation", "semantic_segmentation"]


_INTEGER = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def semantic_segmentation(model: nn.Module, /) -> lk.core.ModelFn:
    """Wrap a per-pixel segmentation model as a `ModelFn` that returns the logits.

    ```python
    lik = lk.Categorical(class_dim=1, ignore_index=model.config.semantic_loss_ignore_index)
    post = lk.laplace(lk.transformers.semantic_segmentation(model), data, lik)
    x = processor(images, return_tensors="pt")
    f = lk.sample_outputs(post, x, 32)  # [S, N, C, h, w]
    ```

    The logits are usually smaller than the image (a quarter of its height and width for
    SegFormer). For full-size maps, upsample the draws or the uncertainty maps with
    `F.interpolate`. UperNet names the ignored label `config.loss_ignore_index`.

    Args:
        model: A `*ForSemanticSegmentation` model that predicts per pixel, such as
            SegFormer, UperNet, DPT, BEiT, Data2VecVision or MobileViT, plain or
            peft-wrapped.

    Returns:
        A `ModelFn` whose `forward(params, inputs)` calls `model(pixel_values=...)` and
        returns its `.logits`, `[N, C, h, w]`. The inputs are a mapping with
        `pixel_values`; other entries, such as `labels`, are not passed to the model. A call
        raises `StructureError` when the inputs lack `pixel_values`, or the output is not a
        `ModelOutput` with logits `[N, C, h, w]`. Models that predict per query
        (Mask2Former, OneFormer) give logits of another shape and are refused that way.
    """

    call = lk.core.ModelFn.from_module(model)

    def forward(params: Params, inputs: Inputs) -> Outputs:
        x = _pixels(inputs, "semantic_segmentation")

        return _logits(call(params, {"pixel_values": x}))

    return lk.core.ModelFn(forward, model)


def prepare_semantic_segmentation(
    model: nn.Module, /
) -> Callable[[Mapping[str, Tensor], torch.Generator | None], lk.Batch]:
    """Build the `prepare` of `lk.data.from_loader` for a segmentation model.

    ```python
    batches = [processor(images, segmentation_maps=maps, return_tensors="pt") for ...]
    prepare = lk.transformers.prepare_semantic_segmentation(model)
    data = lk.data.from_loader(batches, prepare=prepare)
    ```

    The labels are resized to the size of the model's logits by nearest neighbour, so each
    target pixel keeps one of the original labels, void (255) included. The logits' size
    for an image size comes from one forward of a single example without grad, done once
    per image size, in the model's current mode. Call `model.eval()` first, or the forward
    updates batch-norm running statistics. For ADE20K checkpoints, create the image
    processor with `do_reduce_labels=True`, so that the labels match the model's classes.

    Args:
        model: The model that `semantic_segmentation` wraps.

    Returns:
        A function `prepare(raw, generator)`. `raw` is an image processor's output with
        `pixel_values` `[N, 3, H, W]` and integer `labels` `[N, H, W]`, `int64` from the
        processor or `uint8` from images; `generator` is unused. It returns a `Batch` with
        the inputs `{"pixel_values"}` and the labels resized to the logits' `[N, h, w]`,
        in their dtype, as targets. It raises `StructureError` when `raw` lacks
        `pixel_values` or `labels`, they are not torch tensors, the labels are not
        integers or not `[N, H, W]`, or the model is refused by `semantic_segmentation`.
    """

    sizes: dict[tuple[int, int], tuple[int, int]] = {}

    def prepare(raw: Mapping[str, Tensor], generator: torch.Generator | None, /) -> lk.Batch:
        del generator

        what = "prepare_semantic_segmentation"
        missing = [k for k in ("pixel_values", "labels") if k not in raw]

        if missing:
            raise lk.StructureError(f"{what} needs {', '.join(missing)} in the batch")

        for k in ("pixel_values", "labels"):
            if not isinstance(raw[k], Tensor):
                raise lk.StructureError(
                    f'{what} needs torch tensors (pass return_tensors="pt" to the image '
                    f"processor), got {type(raw[k]).__name__} for {k}"
                )

        x, labels = raw["pixel_values"], raw["labels"]

        if labels.dtype not in _INTEGER:
            raise lk.StructureError(
                f"{what} needs integer labels (class indices), got {labels.dtype}"
            )

        if labels.ndim != 3:
            raise lk.StructureError(f"{what} needs labels [N, H, W], got {tuple(labels.shape)}")

        key = (x.shape[-2], x.shape[-1])

        if key not in sizes:
            with torch.no_grad():
                logits = _logits(model(pixel_values=x[:1]))

            sizes[key] = (logits.shape[-2], logits.shape[-1])

        return lk.Batch({"pixel_values": x}, _nearest(labels, sizes[key]))

    return prepare


def _nearest(labels: Tensor, size: tuple[int, int]) -> Tensor:
    """Resize `[N, H, W]` labels to `size` by nearest neighbour, keeping values and dtype."""

    rows = _indices(labels.shape[-2], size[0], labels.device)
    cols = _indices(labels.shape[-1], size[1], labels.device)

    return labels[:, rows][:, :, cols]


def _indices(n: int, m: int, device: torch.device) -> Tensor:
    """The source index of each of `m` positions among `n`: `floor(i * n / m)`, in integers."""

    return torch.arange(m, device=device) * n // m


def _pixels(inputs: Inputs, what: str) -> Tensor:
    x = inputs.get("pixel_values") if isinstance(inputs, Mapping) else None

    if not isinstance(x, Tensor):
        got = sorted(inputs) if isinstance(inputs, Mapping) else type(inputs).__name__

        raise lk.StructureError(f"{what} needs inputs {{'pixel_values'}}, got {got}")

    return x


def _logits(out: Any) -> Tensor:
    if isinstance(out, ModelOutput) and "logits" in out:
        logits = out["logits"]

        if isinstance(logits, Tensor) and logits.ndim == 4:
            return logits

        got = f"logits {tuple(logits.shape)}" if isinstance(logits, Tensor) else "no logits"
    else:
        got = type(out).__name__

    raise lk.StructureError(
        f"semantic_segmentation needs a model that returns a transformers ModelOutput with "
        f"per-pixel logits [N, C, h, w], got {got}; models that predict per query, such as "
        f"Mask2Former, are not supported"
    )
