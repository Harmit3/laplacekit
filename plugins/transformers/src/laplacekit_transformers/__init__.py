r"""Laplace on Hugging Face `transformers` models: causal LMs, sequence models, segmentation.

`laplace_lora` fits a Laplace approximation over the LoRA adapters of a peft model:

```python
task = lk.transformers.SequenceClassification()
post = lk.transformers.laplace_lora(model, batches, task=task, n_data=len(train))
probs = lk.predict(post, inputs).probs  # linearized over the K class logits
```

For a causal LM, a batch is a tokenizer's output, `{"input_ids", "attention_mask"}`, each
`[N, T]`. The model predicts token `t + 1` from the tokens up to `t`, so position `t`
counts when both tokens are real (`padding_mask`). Right padding then changes neither the
curvature nor the data-fit term. Masked positions still enter the Jacobian, and a
non-finite activation there leaks through, since `0 * NaN` is NaN. Left padding with eager
attention in float64 gives such NaNs, so pad on the right for the fit.

`transformers` loads models with SDPA attention by default, and the fit works with it.
The linearized predictive, the default of `lk.predict`, differentiates the model's
backward pass, which SDPA does not support, so it raises `CapabilityError`. Load the model
with `attn_implementation="eager"`, or predict with `lk.WeightSamples()`.

A causal LM's logits span the vocabulary. To predict among a few answers, such as
$P(\text{True})$ or a multiple-choice letter, `answer_logits` selects their logits at the
last real token. A sequence classifier (`SequenceClassification()`) has $K$ logits per
sequence to begin with, and a sequence regressor (`SequenceRegression()`) $m$ outputs.

Encoders (BERT) and encoder-decoders (T5, BART) attend in both directions. Given a 2-D
padding mask, `transformers` then runs a check that fails under `vmap`. Pass the
sequence task `attention="bidirectional"`, and the model gets the 4-D mask of
`attention_mask_4d` instead, which works under `vmap`:

```python
task = lk.transformers.SequenceClassification(attention="bidirectional")  # BERT
```

A custom module, such as an encoder with a pooled head, can build the mask with
`attention_mask_4d` itself and go with `attention=None`. An encoder-decoder classifier
fits with `attention=None` as it is, unless the method needs `vmap` (the exact `DiagGGN()`
and `DenseGGN()`, the exact linearized predictive). Those need such a module, which also
pools the decoder's state at the last `<eos>`, as in the "Encoders and regression"
quickstart.

A semantic segmentation model (SegFormer, UperNet, DPT, BEiT) goes through `lk.laplace`
directly, with `semantic_segmentation` and `prepare_semantic_segmentation`:

```python
model.eval()  # prepare runs one forward; in train mode it updates batch-norm statistics
prepare = lk.transformers.prepare_semantic_segmentation(model)
data = lk.data.from_loader(batches, prepare=prepare)
lik = lk.Categorical(class_dim=1, ignore_index=255)
post = lk.laplace(lk.transformers.semantic_segmentation(model), data, lik)
x = processor(images, return_tensors="pt")
u = lk.predictive.entropies(lik, lk.sample_outputs(post, x, 32))  # maps [N, h, w]
```

Code reaches this package as `lk.transformers`, which imports it on first use.
"""

from importlib import metadata
from typing import Literal

import laplacekit as lk
from laplacekit_transformers.answers import Tokenizer, answer_logits
from laplacekit_transformers.lora import laplace_lora
from laplacekit_transformers.masks import attention_mask_4d
from laplacekit_transformers.segmentation import (
    prepare_semantic_segmentation,
    semantic_segmentation,
)
from laplacekit_transformers.tasks import (
    CausalLM,
    SequenceClassification,
    SequenceRegression,
    causal_lm,
    last_token,
    padding_mask,
    prepare_causal_lm,
    prepare_sequence_classification,
    prepare_sequence_regression,
    sequence_classification,
    sequence_regression,
)

__all__ = [
    "CausalLM",
    "SequenceClassification",
    "SequenceRegression",
    "Tokenizer",
    "answer_logits",
    "attention_mask_4d",
    "causal_lm",
    "health",
    "laplace_lora",
    "last_token",
    "padding_mask",
    "prepare_causal_lm",
    "prepare_sequence_classification",
    "prepare_semantic_segmentation",
    "prepare_sequence_regression",
    "semantic_segmentation",
    "sequence_classification",
    "sequence_regression",
]


_OPTIONAL = {
    "peft": "LoRA adapters for laplace_lora",
}


def health() -> tuple[lk.HealthCheck, ...]:
    """Check for `lk.health()` that `transformers` is installed, and `peft` if possible.

    Returns:
        One check per package. Each is `ok` with the version when the package is
        installed. Otherwise it is `error` for `transformers`, which is required, and
        `warning` for `peft`, which is optional.
    """

    checks = [_installed("transformers", "error", "required")]
    checks += [
        _installed(dist, "warning", f"optional, for {use}") for dist, use in _OPTIONAL.items()
    ]

    return tuple(checks)


def _installed(dist: str, missing: Literal["warning", "error"], why: str) -> lk.HealthCheck:
    try:
        return lk.HealthCheck(dist, "ok", metadata.version(dist))
    except metadata.PackageNotFoundError:
        return lk.HealthCheck(dist, missing, f"not installed ({why})")


plugin = lk.Plugin(supports=">=1.4,<2", health=health)
"""The record behind the `laplacekit.plugins` entry point."""
