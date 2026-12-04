# %% [markdown]
# ---
# title: Semantic segmentation
# jupyter: python3
# ---
#
# ::: {.callout-tip title="In short"}
# ```{.python}
# raw = processor(images, segmentation_maps=label_maps, return_tensors="pt")
# prepare = lk.transformers.prepare_semantic_segmentation(model)  # labels resized
# data = lk.data.from_loader([raw], prepare=prepare, n_data=n_train)
# lik = lk.Categorical(class_dim=1, ignore_index=255)  # void pixels left out
# fn = lk.transformers.semantic_segmentation(model)  # returns the logits
# post = lk.laplace(fn, data, lik)  # last layer, diagonal MC Fisher
# h = lk.predictive.entropies(lik, lk.sample_outputs(post, x, 32))  # per-pixel maps
# ```
# :::
#
# On this page, we put a Laplace approximation on the last layer of a published segmentation model, and look at the uncertainty it gives for every pixel.
# The model is SegFormer-B0 (Xie et al., 2021)[^xie2021], fine-tuned on the 150 classes of ADE20K (Zhou et al., 2017)[^zhou2017].
# We look at its uncertainty maps on clean images and on blurred ones.
# At the end, we do the same for SlimSAM, a model the plugin has no wrapper for.
# Nothing on this page is trained.
#
# For an image $x$, SegFormer returns logits $f_\theta(x)_i \in \mathbb{R}^{C}$ at every position $i$ of a $128 \times 128$ grid, with $C = 150$.
# We take $\theta$ to be the weights of the last layer, a $1 \times 1$ convolution, and keep the rest of the network fixed.
# The Laplace approximation is
#
# $$
#   p(\theta \mid \mathcal{D}) \approx \mathcal{N}(\theta \mid \theta_*, \Sigma) , \qquad \Sigma^{-1} = \lambda I + N G ,
# $$
#
# with $\theta_*$ the published weights, $\lambda$ the prior precision, $N$ the number of training images, and $G$ the diagonal of the Fisher, averaged over the images.
# The logits are linear in $\theta$, so we can draw them from the posterior: $f^{(1)}, \dots, f^{(S)}$.
# At pixel $i$, each draw gives class probabilities $p_s = \mathrm{softmax}(f^{(s)}_i)$, and the entropy of their mean splits into two parts (Depeweg et al., 2018)[^depeweg2018]:
#
# $$
#   \underbrace{\mathbb{H}\Big[\frac{1}{S} \sum_{s=1}^S p_s\Big]}_{\text{total}} = \underbrace{\frac{1}{S} \sum_{s=1}^S \mathbb{H}[p_s]}_{\text{aleatoric}} + \text{epistemic} .
# $$
#
# The aleatoric part is the entropy each draw has on its own: the pixel itself is ambiguous, e.g., on the border between two classes.
# The epistemic part is what is left, and it is large where the draws disagree.
# We expect it to grow as an image moves away from the data the model was trained on.

# %%
import warnings

import huggingface_hub
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import hf_hub_download
from matplotlib.patches import Patch, Rectangle
from PIL import Image, ImageFilter
from transformers import (
    AutoImageProcessor,
    SamModel,
    SamProcessor,
    SegformerForSemanticSegmentation,
)

import laplacekit as lk

transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()
huggingface_hub.logging.set_verbosity_error()
warnings.filterwarnings(
    "ignore", category=FutureWarning
)  # deprecation notices from transformers
_ = torch.manual_seed(0)
plt.rcParams["figure.dpi"] = 64  # photos make large PNGs at the default

# %% [markdown]
# ## Model and data
#
# The model is `nvidia/segformer-b0-finetuned-ade-512-512` on the Hugging Face Hub, pinned to one revision.
# Its image processor resizes every image to $512 \times 512$ and normalizes it.
#
# ::: {.callout-note}
# ADE20K's label maps count the classes from 1, and use 0 for the pixels outside the 150 classes.
# With `do_reduce_labels=True`, the processor subtracts one from every label and sends the 0s to 255, which the likelihood then leaves out.
# We also put the model in evaluation mode, since SegFormer's decode head has batch norm.
# :::

# %%
NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
REV = "489d5cd81a0b59fab9b7ea758d3548ebe99677da"

processor = AutoImageProcessor.from_pretrained(
    NAME, revision=REV, do_reduce_labels=True
)
model = SegformerForSemanticSegmentation.from_pretrained(NAME, revision=REV)
_ = model.eval()
classes = model.config.id2label

# %% [markdown]
# The images are the two ADE20K validation images in `hf-internal-testing/fixtures_ade20k`, a house and a castle, with their label maps.

# %%
DATA = "hf-internal-testing/fixtures_ade20k"
DATA_REV = "850d349e5038f291284e7999fcacbedc0922534b"


def ade(name):
    return hf_hub_download(DATA, name, repo_type="dataset", revision=DATA_REV)


images = [
    Image.open(ade(f"ADE_val_0000000{i}.jpg")).convert("RGB") for i in (1, 2)
]
label_maps = [Image.open(ade(f"ADE_val_0000000{i}.png")) for i in (1, 2)]

# %% [markdown]
# ## Fitting the last layer
#
# `lk.transformers.semantic_segmentation` wraps the model so that it returns its logits, `[N, C, h, w]`.
# `lk.transformers.prepare_semantic_segmentation` turns a processor batch into inputs and targets, and resizes the labels to the logits' $128 \times 128$.
# The likelihood is categorical over axis 1 of the logits, and ignores the label 255.
#
# We fit on the castle alone.
# Since $G$ is an average over images, one image gives an estimate of it, and `n_data=20210`, the size of ADE20K's training set, sets $N$ so that the marginal likelihood sees the right amount of data.
# By default, `lk.laplace` fits the last layer and tunes $\lambda$ by the marginal likelihood.

# %%
fn = lk.transformers.semantic_segmentation(model)
prepare = lk.transformers.prepare_semantic_segmentation(model)
lik = lk.Categorical(class_dim=1, ignore_index=255)

raw = processor(images[1], segmentation_maps=label_maps[1], return_tensors="pt")
data = lk.data.from_loader([raw], prepare=prepare, n_data=20210)
post = lk.laplace(fn, data, lik, generator=torch.Generator().manual_seed(0))
print(post)

# %% [markdown]
# The subset is `decode_head.classifier`, and the curvature is the diagonal of the Monte Carlo Fisher.
# One image has about 2.5 million logits, too many for the exact GGN, so the Fisher draws labels from the model and averages their squared gradients.
#
# ::: {.callout-note}
# `lk.KFAC` can't leave outputs out, so it raises a `CapabilityError` for a likelihood with `ignore_index`.
# This is why the default curvature for a segmentation model is the diagonal.
# :::
#
# ## Uncertainty maps
#
# To move the images away from the training data, we blur them with a Gaussian of radius 6 pixels, in the spirit of ImageNet-C (Hendrycks & Dietterich, 2019)[^hendrycks2019].
# For each image, `lk.sample_outputs` draws 32 sets of logits, `[S, N, C, h, w]`, and `lk.predictive.entropies` turns them into the three maps, each `[N, h, w]`.
# The prediction is the class with the highest mean probability over the draws.
# `F.interpolate` brings everything to the image's size for the plot.


# %%
def blur(image):
    return image.filter(ImageFilter.GaussianBlur(6))


def upsample(t, image):
    """Bilinear upsampling of `[C, h, w]` to the image's size."""

    return F.interpolate(t[None], size=image.size[::-1], mode="bilinear")[0]


def uncertainty(image):
    """The predicted classes and the total, aleatoric and epistemic maps."""

    x = processor(image, return_tensors="pt")
    f = lk.sample_outputs(
        post, x, 32, generator=torch.Generator().manual_seed(0)
    )  # [S, 1, C, h, w]
    h = lk.predictive.entropies(lik, f)

    pred = upsample(f.softmax(2).mean(0)[0], image).argmax(0)
    maps = [upsample(e, image)[0] for e in (h.total, h.aleatoric, h.epistemic)]

    return pred.numpy(), [m.detach().numpy() for m in maps]


rows = []

for image in images:
    for shown in (image, blur(image)):
        rows.append((shown, *uncertainty(shown)))

# %% [markdown]
# Each row of the figure is one input: the house and the castle, each clean and then blurred.
# The columns are the input, the prediction, and the total, aleatoric and epistemic entropy.
# The three entropy maps share one colour scale, so the epistemic map is the gap between the total and the aleatoric one.

# %%
tab20 = plt.get_cmap("tab20").colors
palette = tab20[::2] + tab20[1::2]
colors = {}


def color(c):
    """The colour of class `c`, the same in every row."""

    return colors.setdefault(c, palette[len(colors) % len(palette)])


def paint(y):
    """An RGB image of a class map."""

    out = np.zeros((*y.shape, 3))

    for c in np.unique(y):
        out[y == c] = color(int(c))

    return out


def clean_axes(axes):
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

        for side in ax.spines.values():
            side.set_visible(False)


top = max(float(m.max()) for row in rows for m in row[2])
fig, axes = plt.subplots(4, 5, figsize=(12, 8.6), layout="constrained")

for ax, label, (shown, pred, maps) in zip(
    axes,
    ["house", "house, blurred", "castle", "castle, blurred"],
    rows,
    strict=True,
):
    ax[0].imshow(shown)
    ax[0].set_ylabel(label)
    ax[1].imshow(paint(pred))

    for k in range(3):
        im = ax[2 + k].imshow(maps[k], cmap="viridis", vmin=0, vmax=top)

fig.colorbar(
    im,
    ax=axes[:, 2:].ravel().tolist(),
    location="bottom",
    shrink=0.8,
    aspect=40,
    label="entropy (nats)",
)

titles = ["input", "prediction", "total", "aleatoric", "epistemic"]

for ax, title in zip(axes[0], titles, strict=True):
    ax.set_title(title)

clean_axes(axes)
handles = [Patch(color=color(c), label=classes[c]) for c in sorted(colors)]
fig.legend(handles=handles, loc="outside lower center", ncol=9, frameon=False)
plt.show()

# %% [markdown]
# On the clean images, nearly all of the total entropy is aleatoric.
# It follows the borders between classes, such as the roofline against the sky, and the epistemic map is close to dark.
# The blurred house is still segmented cleanly, now as building rather than house, and its epistemic map brightens a little.
# On the blurred castle, the prediction breaks up into classes such as person, towel and animal, and the epistemic entropy rises over the whole image: the draws no longer agree on a class anywhere.
#
# ## A recipe for SAM
#
# SegFormer has a wrapper in the plugin, and many models don't.
# For those, we write the two building blocks ourselves: a `ModelFn` that returns the outputs the likelihood is on, and a `prepare` that turns a batch into inputs and targets.
# We do this for SAM (Kirillov et al., 2023)[^kirillov2023], in its pruned version SlimSAM (Chen et al., 2024)[^chen2024], which is small enough for a CPU.
#
# SAM predicts one mask per prompt, here a box around an object.
# Its mask decoder returns the logits $f_i$ of that mask on a $256 \times 256$ frame, so the likelihood is a Bernoulli per pixel:
#
# $$
#   p(y \mid x, \theta) = \prod_i \sigma(f_i)^{y_i} \big(1 - \sigma(f_i)\big)^{1 - y_i} .
# $$
#
# `forward` asks for one mask per box and returns `pred_masks`.
# `prepare_mask` runs SAM's image encoder once per batch, without gradients, so the fit only sees the prompt encoder and the mask decoder.

# %%
SAM = "Zigeng/SlimSAM-uniform-77"
SAM_REV = "79c09c1ce6b4ae51f00634ed171d9b8e888f6911"

sam = SamModel.from_pretrained(SAM, revision=SAM_REV).eval()
sam_processor = SamProcessor.from_pretrained(SAM, revision=SAM_REV)
call = lk.core.ModelFn.from_module(sam)


def forward(params, x):
    out = call(params, {**x, "multimask_output": False})

    return out.pred_masks  # [N, 1, 1, 256, 256]


mask_fn = lk.core.ModelFn(forward, sam)


def prepare_mask(raw, generator):
    with torch.no_grad():
        embeddings = sam.get_image_embeddings(raw["pixel_values"])

    inputs = {"image_embeddings": embeddings, "input_boxes": raw["input_boxes"]}
    targets = raw["labels"][:, None, None].float() if "labels" in raw else None

    return lk.Batch(inputs, targets)


# %% [markdown]
# The prompt is the box around the building in an image, and the target is the building's mask.
# We fit on the castle, and leave the subset and the curvature to `lk.laplace`.
# We fix $\lambda$ by hand: the marginal likelihood of a single mask picks a $\lambda$ so small that $p(\text{mask})$ is close to one half everywhere.


# %%
def building(i):
    """The box around image i's building pixels, and their mask."""

    mask = np.array(label_maps[i]) == 2  # "building" in the raw label map
    rows, cols = np.nonzero(mask)
    box = [cols.min(), rows.min(), cols.max(), rows.max()]

    return [float(v) for v in box], Image.fromarray(mask.astype(np.uint8))


def sam_batch(image, i):
    box, mask = building(i)

    return sam_processor(
        image, segmentation_maps=mask, input_boxes=[[box]], return_tensors="pt"
    )


data_sam = lk.data.from_loader([sam_batch(images[1], 1)], prepare=prepare_mask)
post_sam = lk.laplace(
    mask_fn,
    data_sam,
    lk.Bernoulli(),
    prior=lk.priors.Isotropic(1000.0),
    hyper_tuner=None,
    generator=torch.Generator().manual_seed(0),
)
print(post_sam)

# %% [markdown]
# The subset is the last layer of the mask path, `proj_out` of the first output hypernetwork MLP.
# The Bernoulli likelihood masks nothing, so the curvature is KFAC.
#
# The figure shows the house, clean and blurred, with the box.
# The columns are the MAP mask, the Laplace predictive's $p(\text{mask})$, and the epistemic entropy.
# For the plot, we crop the $256 \times 256$ maps to the part that holds the image, since SAM pads it below, and resize them to the image's size.


# %%
def crop(t, raw, image):
    """Crop a 256x256 map to the resized image, then resize to the image."""

    h, w = (int(s) // 4 for s in raw["reshaped_input_sizes"][0])
    t = t[None, None, :h, :w].float()

    return F.interpolate(t, size=image.size[::-1], mode="bilinear")[0, 0]


box = building(0)[0]
sam_rows = []

for image in (images[0], blur(images[0])):
    raw = sam_batch(image, 0)
    batch = prepare_mask(raw, None)

    with torch.no_grad():
        p_map = sam(**batch.inputs, multimask_output=False).pred_masks.sigmoid()

    p_lap = lk.predict(post_sam, batch.inputs).probs
    f = lk.sample_outputs(
        post_sam, batch.inputs, 32, generator=torch.Generator().manual_seed(0)
    )
    epi = lk.predictive.entropies(lk.Bernoulli(), f).epistemic
    maps = [crop(t[0, 0, 0], raw, image) for t in (p_map > 0.5, p_lap, epi)]
    sam_rows.append((image, *[m.detach().numpy() for m in maps]))

top = max(float(row[-1].max()) for row in sam_rows)
fig, grid = plt.subplots(
    3, 4, figsize=(11, 5), height_ratios=[1, 1, 0.05], layout="constrained"
)
axes, bars = grid[:2], grid[2]

for ax, label, (image, mask, p_lap, epi) in zip(
    axes, ["clean", "blurred"], sam_rows, strict=True
):
    ax[0].imshow(image)
    ax[0].add_patch(
        Rectangle(
            box[:2],
            box[2] - box[0],
            box[3] - box[1],
            fill=False,
            edgecolor="white",
            linewidth=2,
        )
    )
    ax[0].set_ylabel(label)
    ax[1].imshow(mask, cmap="Blues", vmin=0, vmax=1)
    im_p = ax[2].imshow(p_lap, cmap="Blues", vmin=0, vmax=1)
    im_e = ax[3].imshow(epi, cmap="viridis", vmin=0, vmax=top)

fig.colorbar(im_p, cax=bars[2], orientation="horizontal")
fig.colorbar(im_e, cax=bars[3], orientation="horizontal")

for ax in bars[:2]:
    ax.set_axis_off()

titles = ["input and box", "MAP mask", "p(mask)", "epistemic"]

for ax, title in zip(axes[0], titles, strict=True):
    ax.set_title(title)

clean_axes(axes)
plt.show()

# %% [markdown]
# The epistemic map is small in both rows, and its colour scale ends below 0.1 nats.
# On the clean image, it sits on the windows and on edges inside the building.
# Under the blur, the mask fills in the bush in front of the right wing, and that patch is where the epistemic map is brightest.
#
# ## Wrap-up
#
# For a segmentation model in `transformers`, the last-layer Laplace approximation is one call: `lk.laplace` on `lk.transformers.semantic_segmentation(model)`, with a `prepare_semantic_segmentation` loader and `lk.Categorical(class_dim=1, ignore_index=255)`.
# Then `lk.predictive.entropies` turns `lk.sample_outputs` into per-pixel maps, and the epistemic one grows where the input moves away from the data.
# For a model without a wrapper, such as SAM, a short `ModelFn` and a `prepare` are all it takes.
#
# [^xie2021]: Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and efficient design for semantic segmentation with transformers. *NeurIPS*. <https://arxiv.org/abs/2105.15203>. The weights come under NVIDIA's SegFormer licence, which allows non-commercial use only; these docs are non-commercial.
#
# [^zhou2017]: Zhou, B., Zhao, H., Puig, X., Fidler, S., Barriuso, A., & Torralba, A. (2017). Scene parsing through ADE20K dataset. *CVPR*. <https://doi.org/10.1109/CVPR.2017.544>. The ADE20K images are for non-commercial research and education.
#
# [^depeweg2018]: Depeweg, S., Hernández-Lobato, J. M., Doshi-Velez, F., & Udluft, S. (2018). Decomposition of uncertainty in Bayesian deep learning for efficient and risk-sensitive learning. *ICML*. <https://arxiv.org/abs/1710.07283>
#
# [^hendrycks2019]: Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR*. <https://arxiv.org/abs/1903.12261>
#
# [^kirillov2023]: Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., Xiao, T., Whitehead, S., Berg, A. C., Lo, W.-Y., Dollár, P., & Girshick, R. (2023). Segment anything. *ICCV*. <https://arxiv.org/abs/2304.02643>
#
# [^chen2024]: Chen, Z., Fang, G., Ma, X., & Wang, X. (2024). SlimSAM: 0.1% data makes Segment Anything slim. *NeurIPS*. <https://arxiv.org/abs/2312.05284>. The weights are under the Apache 2.0 licence.
