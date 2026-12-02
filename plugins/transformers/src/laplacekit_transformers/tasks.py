"""Causal LMs, sequence classifiers and sequence regressors as `ModelFn`s, with their batches.

`CausalLM`, `SequenceClassification` and `SequenceRegression` name the three tasks.
`causal_lm`, `sequence_classification` and `sequence_regression` wrap a model so that it
returns its logits, and the `prepare_*` functions turn tokenizer batches into a `Batch`.
`padding_mask` removes from a causal LM's loss the positions where the token or the next
token is padding. `last_token` selects the logits at each sequence's last real token.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast, runtime_checkable

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

import laplacekit as lk
from laplacekit.core import (
    Inputs,
    Outputs,
    Params,
    is_transformed,
)
from laplacekit_transformers.masks import attention_mask_4d

__all__ = [
    "CausalLM",
    "SequenceClassification",
    "SequenceRegression",
    "causal_lm",
    "last_token",
    "padding_mask",
    "prepare_causal_lm",
    "prepare_sequence_classification",
    "prepare_sequence_regression",
    "sequence_classification",
    "sequence_regression",
]


_INPUTS = ("input_ids", "attention_mask")

# How a sequence model attends, which decides the attention mask it gets; `None` for a model
# that builds its own. Public signatures spell it out, so that the reference shows the values.
Attention = Literal["causal", "bidirectional", "encoder-decoder"] | None


@dataclass(frozen=True)
class CausalLM:
    """The task of `laplace_lora` for a causal LM (`AutoModelForCausalLM`).

    The model predicts each next token, with logits `[N, T, V]` over the vocabulary.
    `laplace_lora` then uses `causal_lm`, `prepare_causal_lm` and `padding_mask`.
    """


@dataclass(frozen=True)
class SequenceClassification:
    """The task of `laplace_lora` for a sequence classifier (`AutoModelForSequenceClassification`).

    The model predicts one of $K$ labels per sequence, with logits `[N, K]`: a
    `ModelOutput` with `logits`, or a tensor. The batches carry `"labels"`, and
    `laplace_lora` uses `sequence_classification` and `prepare_sequence_classification`.

    `attention` names how the model attends, which decides the mask it gets:

    - `"causal"`: a decoder (GPT-2, Llama). The model gets the tokenizer's 2-D
      `attention_mask` and builds its mask itself.
    - `"bidirectional"`: an encoder (BERT, RoBERTa). The model gets the 4-D mask of
      `attention_mask_4d`, which works under `vmap`.
    - `"encoder-decoder"`: a `*ForSequenceClassification` of an encoder-decoder (T5,
      BART). The wrapper runs the model's encoder-decoder with the 4-D mask, takes the
      decoder's state at each row's last `<eos>` token and applies the model's
      `classification_head`. That gives the logits of the model's own forward, and works
      under `vmap`, which the model's own `<eos>` selection does not.
    - `None`: a model that builds its own mask, such as a module of your own that calls
      `attention_mask_4d`. The model gets the 2-D `attention_mask` unchanged.

    Args:
        attention: `"causal"`, `"bidirectional"`, `"encoder-decoder"` or `None`.

    Raises:
        ValueError: `attention` is not one of these.
    """

    attention: Literal["causal", "bidirectional", "encoder-decoder"] | None = "causal"

    def __post_init__(self) -> None:
        _check_attention(self.attention, "SequenceClassification")


@dataclass(frozen=True)
class SequenceRegression:
    r"""The task of `laplace_lora` for a sequence regressor.

    The model is a `*ForSequenceClassification` with `num_labels=m` and
    `problem_type="regression"`, which predicts $m$ real values per sequence, the logits
    `[N, m]`. A module of your own may return them as a tensor instead. The batches carry
    float `"labels"`, `[N]` or `[N, m]`, and `laplace_lora` uses `sequence_regression`,
    `prepare_sequence_regression` and `likelihood`.

    ```python
    task = lk.transformers.SequenceRegression(attention="bidirectional")
    post = lk.transformers.laplace_lora(model, batches, task=task)
    ```

    Args:
        attention: How the model attends, as in `SequenceClassification`.
        likelihood: The Gaussian noise. `lk.Gaussian()` (the default) learns one $\sigma$,
            which the marginal likelihood tunes together with the prior. Pass
            `lk.Gaussian(sigma=...)` to fix it.

    Raises:
        ValueError: `attention` is not one of the values `SequenceClassification` takes.
    """

    attention: Literal["causal", "bidirectional", "encoder-decoder"] | None = "causal"
    likelihood: lk.Gaussian = field(default_factory=lk.Gaussian)

    def __post_init__(self) -> None:
        _check_attention(self.attention, "SequenceRegression")


def causal_lm(model: nn.Module, /) -> lk.core.ModelFn:
    """Wrap a Hugging Face causal LM as a `ModelFn` that returns the logits.

    Args:
        model: The causal LM, plain or peft-wrapped.

    Returns:
        A `ModelFn` whose `forward(params, inputs)` calls
        `model(**inputs, use_cache=False)` and returns its `.logits`, `[N, T, V]`. The
        inputs are `{"input_ids", "attention_mask"}`. A call raises `StructureError` when
        the inputs are not a mapping or the model does not return a `ModelOutput`.
    """

    call = lk.core.ModelFn.from_module(model)

    def forward(params: Params, inputs: Inputs) -> Outputs:
        # from_module passes a mapping's entries as keyword arguments, so the flag rides
        # along with the tensors; this inner call is never vmapped.
        kwargs = cast(Inputs, {**_mapping(inputs, "causal_lm"), "use_cache": False})
        out = call(params, kwargs)

        if not isinstance(out, ModelOutput):
            raise lk.StructureError(
                f"causal_lm needs a model that returns a transformers ModelOutput, got "
                f"{type(out).__name__}"
            )

        return out["logits"]

    return lk.core.ModelFn(forward, model)


def prepare_causal_lm(raw: Mapping[str, Tensor], generator: torch.Generator, /) -> lk.Batch:
    """Turn a tokenizer batch into a `Batch` for next-token prediction.

    Args:
        raw: The tokenizer's output. Keys other than `input_ids` and `attention_mask` are
            dropped.
        generator: Unused: nothing is drawn.

    Returns:
        A `Batch` with the inputs `input_ids` and `attention_mask`, and with `input_ids`
        shifted left by one as targets. The last column has no next token, so it holds a
        placeholder 0, which `padding_mask` removes.

    Raises:
        StructureError: `raw` lacks `input_ids` or `attention_mask`.
    """

    del generator
    missing = [k for k in _INPUTS if k not in raw]

    if missing:
        raise lk.StructureError(f"prepare_causal_lm needs {', '.join(missing)} in the batch")

    ids = raw["input_ids"]
    targets = torch.cat([ids[:, 1:], torch.zeros_like(ids[:, :1])], dim=1)
    inputs = {"input_ids": ids, "attention_mask": raw["attention_mask"]}

    return lk.Batch(inputs, targets)


def sequence_classification(
    model: nn.Module,
    /,
    *,
    attention: Literal["causal", "bidirectional", "encoder-decoder"] | None = "causal",
) -> lk.core.ModelFn:
    """Wrap a Hugging Face sequence classifier as a `ModelFn` that returns the logits.

    Args:
        model: The sequence classifier, plain or peft-wrapped.
        attention: How the model attends, as in `SequenceClassification`. With
            `"bidirectional"`, the model gets the 4-D mask of `attention_mask_4d`, and with
            `"encoder-decoder"`, the wrapper pools the decoder's state at the last `<eos>`
            itself. With `None`, the model gets the 2-D mask and builds its own.

    Returns:
        A `ModelFn` whose `forward(params, inputs)` calls `model(**inputs)` and returns
        its `.logits`, `[N, K]`, or the output itself when it is a tensor. The inputs are
        a tokenizer's output. A call raises `StructureError` when the inputs are not a
        mapping, or the output is neither a 2-D tensor nor a `ModelOutput` with 2-D
        logits `[N, K]`. With `"encoder-decoder"`, it also raises
        `StructureError` when the model has no `base_model` and `classification_head`, or
        when the rows hold different numbers of `<eos>` tokens, or none.

    Raises:
        ValueError: `attention` is not one of the values `SequenceClassification` takes.
    """

    return _sequence(model, attention, "sequence_classification")


def sequence_regression(
    model: nn.Module,
    /,
    *,
    attention: Literal["causal", "bidirectional", "encoder-decoder"] | None = "causal",
) -> lk.core.ModelFn:
    """Wrap a Hugging Face sequence regressor as a `ModelFn` that returns its outputs.

    The regressor is a `*ForSequenceClassification` with `num_labels=m` and
    `problem_type="regression"`. Its logits are the $m$ predicted values.

    Args:
        model: The sequence regressor, plain or peft-wrapped.
        attention: How the model attends, as in `sequence_classification`.

    Returns:
        A `ModelFn` whose `forward(params, inputs)` returns the logits `[N, m]`, and
        raises `StructureError` as `sequence_classification` does.

    Raises:
        ValueError: `attention` is not one of the values `SequenceClassification` takes.
    """

    return _sequence(model, attention, "sequence_regression")


def prepare_sequence_classification(
    raw: Mapping[str, Tensor], generator: torch.Generator, /
) -> lk.Batch:
    """Turn a tokenizer batch with `"labels"` into a `Batch` for sequence classification.

    Args:
        raw: The tokenizer's output plus `"labels"` `[N]`.
        generator: Unused: nothing is drawn.

    Returns:
        A `Batch` with the labels as targets. Every other entry (`input_ids`,
        `attention_mask`, `token_type_ids`, ...) becomes an input that the model receives
        as a keyword argument.

    Raises:
        StructureError: `raw` lacks `input_ids`, `attention_mask` or `labels`.
    """

    del generator
    missing = [k for k in (*_INPUTS, "labels") if k not in raw]

    if missing:
        raise lk.StructureError(
            f"prepare_sequence_classification needs {', '.join(missing)} in the batch"
        )

    inputs = {k: v for k, v in raw.items() if k != "labels"}

    return lk.Batch(inputs, raw["labels"])


def prepare_sequence_regression(
    raw: Mapping[str, Tensor], generator: torch.Generator, /
) -> lk.Batch:
    """Turn a tokenizer batch with float `"labels"` into a `Batch` for sequence regression.

    Args:
        raw: The tokenizer's output plus `"labels"`, float, `[N]` for one output or
            `[N, m]` for $m$.
        generator: Unused: nothing is drawn.

    Returns:
        A `Batch` with the labels as targets `[N, m]`; labels `[N]` become `[N, 1]`. Every
        other entry becomes an input that the model receives as a keyword argument.

    Raises:
        StructureError: `raw` lacks `input_ids`, `attention_mask` or `labels`, or the
            labels are not floating-point or not `[N]` or `[N, m]`.
    """

    del generator
    missing = [k for k in (*_INPUTS, "labels") if k not in raw]

    if missing:
        raise lk.StructureError(
            f"prepare_sequence_regression needs {', '.join(missing)} in the batch"
        )

    labels = raw["labels"]

    if not labels.is_floating_point():
        raise lk.StructureError(
            f"prepare_sequence_regression needs float labels, got {labels.dtype}; integer "
            f"labels are classes, for SequenceClassification()"
        )

    if labels.ndim not in (1, 2):
        raise lk.StructureError(
            f"prepare_sequence_regression needs labels [N] or [N, m], got {tuple(labels.shape)}"
        )

    inputs = {k: v for k, v in raw.items() if k != "labels"}
    targets = labels[:, None] if labels.ndim == 1 else labels

    return lk.Batch(inputs, targets)


@lk.core.serializable
def padding_mask(f: Outputs, inputs: Inputs, /) -> Tensor:
    """Mark the positions that count in a causal LM's loss, as a `mask_fn` for `lk.Categorical`.

    Args:
        f: The logits (unused).
        inputs: The inputs, a mapping with `attention_mask` `[N, T]`.

    Returns:
        A bool tensor `[N, T]`, true at position `t` when tokens `t` and `t + 1` are both
        real. The last position is always false.

    Raises:
        StructureError: `inputs` is not a mapping.
    """

    del f
    real = _mapping(inputs, "padding_mask")["attention_mask"].bool()
    both = real[:, :-1] & real[:, 1:]

    return torch.cat([both, torch.zeros_like(real[:, :1])], dim=1)


def last_token(f: Outputs, inputs: Inputs, /) -> Tensor:
    """The logits at each sequence's last real token, with left or right padding.

    Pass it as the `select` of `lk.predict` to predict the next token after each prompt.

    Args:
        f: The logits `[N, T, V]`.
        inputs: The inputs, a mapping with `attention_mask` `[N, T]`.

    Returns:
        The logits `[N, V]`.

    Raises:
        StructureError: `f` is not a tensor, `inputs` is not a mapping, or a row has no
            real token. The last check is skipped under `vmap`, because `lk.predict` has
            already run it on the whole batch.
    """

    if not isinstance(f, Tensor):
        raise lk.StructureError(f"last_token needs logits [N, T, V], got {type(f).__name__}")

    real = _mapping(inputs, "last_token")["attention_mask"].bool()

    # Under vmap the mask can't be read. `lk.predict` calls `select` on the whole batch
    # first, so the check has run by then.
    if not is_transformed(real):
        empty = (~real.any(dim=1)).nonzero().flatten().tolist()

        if empty:
            rows = ", ".join(str(i) for i in empty)
            noun = "row" if len(empty) == 1 else "rows"

            raise lk.StructureError(
                f"last_token needs a real token in every row; none in {noun} {rows}"
            )

    positions = torch.arange(real.shape[1], device=real.device)
    last = torch.where(real, positions, 0).amax(dim=1)
    index = last[:, None, None].expand(-1, 1, f.shape[-1])

    return f.gather(1, index).squeeze(1)


def _check_attention(attention: object, what: str) -> None:
    if attention not in ("causal", "bidirectional", "encoder-decoder", None):
        raise ValueError(
            f"{what} needs attention='causal', 'bidirectional', 'encoder-decoder' or None, "
            f"got {attention!r}"
        )


def _sequence(model: nn.Module, attention: Attention, what: str) -> lk.core.ModelFn:
    """The `ModelFn` of `sequence_classification` and `sequence_regression`."""

    _check_attention(attention, what)

    if attention == "encoder-decoder":
        # The pool holds the model as `model`, so the params get that prefix.
        call = lk.core.ModelFn.from_module(_EncoderDecoderPool(model))

        def forward(params: Params, inputs: Inputs) -> Outputs:
            prefixed = {f"model.{k}": v for k, v in params.items()}

            return _logits(call(prefixed, _mapping(inputs, what)), what)

        forward.__qualname__ = _qualname(what, attention)

        return lk.core.ModelFn(forward, model)

    call = lk.core.ModelFn.from_module(model)

    def forward(params: Params, inputs: Inputs) -> Outputs:
        x = _mapping(inputs, what)

        if attention == "bidirectional":
            mask = attention_mask_4d(x["attention_mask"], _dtype(model), attention="bidirectional")
            x = {**x, "attention_mask": mask}

        out = call(params, cast(Inputs, x))

        if isinstance(out, Tensor):
            return _logits(out, what)

        if not isinstance(out, ModelOutput) or "logits" not in out:
            raise lk.StructureError(
                f"{what} needs a model that returns a tensor or a transformers ModelOutput "
                f"with logits, got {type(out).__name__}"
            )

        return _logits(out["logits"], what)

    forward.__qualname__ = _qualname(what, attention)

    return lk.core.ModelFn(forward, model)


def _qualname(what: str, attention: Attention) -> str:
    """The forward's name, after the public wrapper and its `attention`.

    `lk.save` records the part before `.<locals>`, and `lk.load` refuses a model wrapped
    another way, naming the wrapper the fit used with this part followed by `(module)`.
    So a non-default `attention` reads as a `functools.partial`, which is valid code there.
    The default keeps the bare name, which files saved before `attention` existed hold.
    """

    if attention == "causal":
        return f"{what}.<locals>.forward"

    return f"partial({what}, attention={attention!r}).<locals>.forward"


def _logits(logits: object, what: str) -> Tensor:
    if not isinstance(logits, Tensor) or logits.ndim != 2:
        shape = tuple(logits.shape) if isinstance(logits, Tensor) else type(logits).__name__
        kind = "[N, K]" if what == "sequence_classification" else "[N, m]"

        raise lk.StructureError(
            f"{what} needs logits {kind}, got {shape}; a causal LM goes with CausalLM() and "
            f"answer_logits"
        )

    return logits


def _dtype(model: nn.Module) -> torch.dtype:
    """The dtype of the model's first floating-point parameter: that of its activations."""

    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype

    return torch.get_default_dtype()


@runtime_checkable
class _Wrapper(Protocol):
    """A peft model, which hands out the model it wraps."""

    def get_base_model(self) -> nn.Module: ...


class _EncoderDecoderPool(nn.Module):
    """An encoder-decoder classifier's forward, with the `<eos>` pooling done by a gather.

    The model's own forward selects the decoder's states at the `<eos>` tokens with a
    boolean index and checks their count with `unique_consecutive`. Both depend on the
    data, so `vmap` fails on them. This forward computes the same logits: the decoder's
    state at each row's last `<eos>`, through the model's `classification_head`.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()

        self.model = model

    def forward(self, input_ids: Tensor, attention_mask: Tensor, **kwargs: Any) -> Tensor:
        """The logits `[N, K]`, from the decoder's state at each row's last `<eos>`."""

        hf = self.model.get_base_model() if isinstance(self.model, _Wrapper) else self.model

        # The layout of T5ForSequenceClassification and BartForSequenceClassification.
        head = dict(hf.named_children()).get("classification_head")

        if not isinstance(hf, PreTrainedModel) or head is None:
            raise lk.StructureError(
                f"attention='encoder-decoder' needs a transformers encoder-decoder classifier "
                f"with base_model and classification_head, such as T5ForSequenceClassification "
                f"or BartForSequenceClassification, got {type(hf).__name__}"
            )

        config = hf.config
        eos = input_ids == config.eos_token_id

        # Under vmap the ids can't be read. The model's own forward refuses these too.
        if not is_transformed(eos):
            counts = eos.sum(dim=1)

            if bool((counts == 0).any()) or bool((counts != counts[0]).any()):
                raise lk.StructureError(
                    f"attention='encoder-decoder' needs the same number of <eos> tokens "
                    f"(id {config.eos_token_id}) in every row, at least one, got "
                    f"{counts.tolist()}"
                )

        # As in the model's own forward, the decoder reads the shifted ids unless the batch
        # brings its own.
        decoder = kwargs.pop("decoder_input_ids", None)

        if decoder is None:
            decoder = _shift_right(input_ids, config)

        mask = attention_mask_4d(attention_mask, _dtype(hf), attention="bidirectional")
        out = hf.base_model(
            input_ids=input_ids,
            attention_mask=mask,
            decoder_input_ids=decoder,
            use_cache=False,
            **kwargs,
        )
        hidden = out[0]

        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        last = torch.where(eos, positions, -1).amax(dim=1)
        index = last[:, None, None].expand(-1, 1, hidden.shape[-1])
        pooled = hidden.gather(1, index).squeeze(1)

        return head(pooled)


def _shift_right(input_ids: Tensor, config: Any) -> Tensor:
    """The decoder's inputs: the ids shifted right by one, after the decoder's start token.

    As T5's `_shift_right` and BART's `shift_tokens_right` compute them.
    """

    start = torch.full_like(input_ids[:, :1], config.decoder_start_token_id)
    shifted = torch.cat([start, input_ids[:, :-1]], dim=1)

    return torch.where(shifted == -100, config.pad_token_id, shifted)


def _mapping(inputs: Inputs, what: str) -> Mapping[str, Any]:
    if not isinstance(inputs, Mapping):
        raise lk.StructureError(
            f"{what} needs inputs {{'input_ids', 'attention_mask'}}, got {type(inputs).__name__}"
        )

    return inputs
