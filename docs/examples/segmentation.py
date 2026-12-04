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
# post = lk.tune(post, lk.GridSearch(nll, values=lams))  # prior by validation NLL
# h = lk.predictive.entropies(lik, lk.sample_outputs(post, x, 32))  # per-pixel maps
# ```
# :::
#
# The goal of this page is to find out whether a last-layer Laplace approximation tells us where a published segmentation model is wrong.
# We take SegFormer-B0 (Xie et al., 2021)[^xie2021], fine-tuned on the 150 classes of ADE20K (Zhou et al., 2017)[^zhou2017], and fit a Laplace approximation to its last layer.
# Then we look at the uncertainty maps it gives, on clean images and on blurred ones, and ask whether they are high where the model's prediction is wrong.
# At the end, we write the same two building blocks by hand for SlimSAM, a model the plugin has no wrapper for.
# Nothing on this page is trained.
#
# A segmentation model predicts a class for every pixel.
# For an image $x$, SegFormer returns the logits $f_\theta(x) \in \mathbb{R}^{C \times h \times w}$, with $C = 150$ classes and $h = w = 128$ for a $512 \times 512$ input, a quarter of its height and width.
# We treat the pixels as independent given the logits, and leave out the void pixels, which carry the label 255:
#
# $$
#   p(y \mid x, \theta) = \prod_{i \,:\, y_i \neq 255} \mathrm{Cat}\big(y_i \mid \mathrm{softmax}(f_\theta(x)_i)\big) ,
# $$
#
# where $i$ runs over the $h w$ positions.
# SegFormer's last layer is a $1 \times 1$ convolution from 256 features to the 150 classes.
# So at every position, $f_i = W \phi_i + b$, with $\phi_i \in \mathbb{R}^{256}$ the features there.
# We take $\theta = (W, b)$, which has $P = 38{,}550$ entries, and keep the rest of the network fixed.
# The Laplace approximation is
#
# $$
#   p(\theta \mid \mathcal{D}) \approx \mathcal{N}(\theta \mid \theta_*, \Sigma) , \qquad \Sigma^{-1} = \lambda I + N G ,
# $$
#
# with $\theta_*$ the published weights, $\lambda$ the prior precision, $N$ the number of training images, and $G$ the diagonal of the generalized Gauss-Newton matrix (GGN), averaged over the images.
# One image has $C h w \approx 2.5$ million outputs, and computed through autograd, the exact GGN needs a backward pass for each of them.
# So we use the Monte Carlo Fisher instead.
# It draws labels $\hat y^{(s)} \sim p(y \mid x, \theta_*)$ from the model itself, and averages the squared gradients of $\log p(\hat y^{(s)} \mid x, \theta)$ over $S = 32$ draws.
# For a model with this many outputs, this is what **laplacekit** uses by default.
#
# The logits are linear in $\theta$, so they are Gaussian under the posterior, and we can draw them: $f^{(1)}, \dots, f^{(S)}$.
# At pixel $i$, each draw gives class probabilities $p_s = \mathrm{softmax}(f^{(s)}_i)$.
# The entropy of their mean, the total uncertainty, splits into two parts:
#
# $$
#   \underbrace{\mathbb{H}\Big[\frac{1}{S} \sum_{s=1}^S p_s\Big]}_{\text{total}} = \underbrace{\frac{1}{S} \sum_{s=1}^S \mathbb{H}[p_s]}_{\text{aleatoric}} + \text{epistemic} .
# $$
#
# The aleatoric part is the entropy each draw has on its own, the ambiguity of the pixel itself, such as on the boundary between two classes.
# The epistemic part is what is left, and it is large where the draws disagree.
# It estimates the mutual information between the pixel's label and the weights (Depeweg et al., 2018)[^depeweg2018].
# If the posterior knows where the model is wrong, the epistemic map should be high on the wrong pixels.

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
from scipy.stats import rankdata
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
# ADE20K's label maps count the classes from 1, and use 0 for "other", the pixels outside the 150 classes.
# The checkpoint counts its classes from 0.
# With `do_reduce_labels=True`, the processor subtracts one from every label and sends the 0s to 255, which the likelihood then leaves out.
# We also put the model in evaluation mode.
# SegFormer's decode head has batch norm, and in training mode, every forward pass would use the batch's statistics and update the running ones.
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
# The images are the two ADE20K validation images in `hf-internal-testing/fixtures_ade20k`, the fixtures of the `transformers` tests, again at a pinned revision.
# We call them image 1 and image 2, after their file names.
# For each, we print its size, the fraction of void pixels and the classes in its label map.
# Then we print the processor's batch for image 2, with the label map passed as `segmentation_maps`.

# %%
DATA = "hf-internal-testing/fixtures_ade20k"
DATA_REV = "850d349e5038f291284e7999fcacbedc0922534b"


def ade(name):
    return hf_hub_download(DATA, name, repo_type="dataset", revision=DATA_REV)


images = [
    Image.open(ade(f"ADE_val_0000000{i}.jpg")).convert("RGB") for i in (1, 2)
]
label_maps = [Image.open(ade(f"ADE_val_0000000{i}.png")) for i in (1, 2)]


def reduced(label_map):
    """The label map with the model's class ids, void as 255."""

    y = np.asarray(label_map).astype(np.int64) - 1

    return np.where(y < 0, 255, y)


for i, (image, label_map) in enumerate(zip(images, label_maps, strict=True)):
    y = reduced(label_map)
    present = [classes[int(c)] for c in np.unique(y) if c != 255]
    print(
        f"image {i + 1}: {image.size[0]}x{image.size[1]}, "
        f"void {(y == 255).mean():.3f}, classes {present}"
    )

raw_fit = processor(
    images[1], segmentation_maps=label_maps[1], return_tensors="pt"
)

for k, v in raw_fit.items():
    print(f"{k:<13} {tuple(v.shape)} {v.dtype}")

# %% [markdown]
# Image 1 is a house, image 2 a castle.
# Both have wall, building, sky, tree and plant pixels, and 1% of image 1 and 9.5% of image 2 are void.
# The processor returns the pixels as a `[1, 3, 512, 512]` float tensor and the labels as `[1, 512, 512]` integers.
# Here are the two images, next to their label maps.


# %%
tab20 = plt.get_cmap("tab20").colors
palette = [  # the dark shades first, no greys, which would read as void
    c for k, c in enumerate(tab20[::2] + tab20[1::2]) if k not in (7, 17)
]
colors = {}


def color(c):
    """The colour of class `c`, the same in every figure."""

    return colors.setdefault(c, palette[len(colors) % len(palette)])


def paint(y):
    """An RGB image of a class map, void in light grey."""

    out = np.full((*y.shape, 3), 0.85)

    for c in np.unique(y):
        if c != 255:
            out[y == c] = color(int(c))

    return out


def legend(fig, ids):
    handles = [Patch(color=color(c), label=classes[c]) for c in sorted(ids)]
    handles.append(Patch(color=(0.85, 0.85, 0.85), label="void"))
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=min(len(handles), 6),
        frameon=False,
    )


ys = [reduced(m) for m in label_maps]
ids = {int(c) for y in ys for c in np.unique(y) if c != 255}

for c in sorted(ids):
    color(c)

fig, axes = plt.subplots(2, 2, figsize=(8, 6.2), layout="constrained")

for row, image, y in zip(axes, images, ys, strict=True):
    row[0].imshow(image)
    row[1].imshow(paint(y))

for ax, title in zip(axes[0], ["image", "label map"], strict=True):
    ax.set_title(title)

for ax in axes.flat:
    ax.set_axis_off()

legend(fig, ids)
plt.show()

# %% [markdown]
# ## Fitting the last layer
#
# `lk.transformers.semantic_segmentation` wraps the model so that it returns its logits, `[N, C, h, w]`.
# `lk.transformers.prepare_semantic_segmentation` turns a processor batch into inputs and targets.
# It resizes the $512 \times 512$ labels to the logits' $128 \times 128$ by nearest neighbour, so that every target keeps one of the original labels, void included.
# The likelihood is categorical over axis 1 of the logits, and ignores the label 255.
#
# We fit on image 2 alone, and keep image 1 to choose the prior precision.
# Since $G$ is an average over images, one image gives an estimate of it.
# `n_data=20210`, the size of ADE20K's training set, sets $N$.
# By default, `lk.laplace` fits the last layer, and the marginal likelihood tunes $\lambda$.

# %%
fn = lk.transformers.semantic_segmentation(model)
prepare = lk.transformers.prepare_semantic_segmentation(model)
lik = lk.Categorical(class_dim=1, ignore_index=255)

data = lk.data.from_loader([raw_fit], prepare=prepare, n_data=20210)
post_ml = lk.laplace(fn, data, lik, generator=torch.Generator().manual_seed(0))
print(post_ml)

# %% [markdown]
# The subset is `decode_head.classifier`, weight and bias, and the curvature is the diagonal MC Fisher with 32 draws.
# The marginal likelihood chose $\lambda \approx 5.78$.
# We replace it in the next section.
#
# ::: {.callout-note}
# `lk.KFAC` can't leave outputs out, so it raises a `CapabilityError` for a likelihood with `ignore_index`.
# This is why the default curvature for a segmentation model is the diagonal.
# :::
#
# ## Choosing the prior precision
#
# Only 6 of the 150 classes appear in image 2, and the model gives most of the others almost no probability there.
# The curvature follows the predicted probabilities, so the weights of those classes get almost none from image 2, and their posterior variance stays close to the prior's $1 / \lambda$.
# Over most of the last layer, then, $\lambda$ alone sets the width of the posterior, and the marginal likelihood of one image has little to say about it.
# We will see below that at its $\lambda$, the Laplace predictive has a worse NLL than the MAP model on every image.
#
# Changing $\lambda$ needs no refit, so we choose it by the predictive NLL of image 1 instead, over the grid $\{1, 3, 10, 30, 100, 10^3, 10^4\}$.
# `lk.objectives.predictive_nll` sums the NLL over an image's pixels, so we divide it by the number of valid pixels.
# We print each value as the grid search goes, and the MAP model's NLL for reference.

# %%
batches = [
    prepare(processor(im, segmentation_maps=m, return_tensors="pt"), None)
    for im, m in zip(images, label_maps, strict=True)
]


def per_pixel(batch):
    """The validation NLL per valid pixel of `batch`, printed at each call."""

    nll = lk.objectives.predictive_nll(
        [batch], generator=torch.Generator().manual_seed(0)
    )
    n = (batch.targets != 255).sum()

    def val_nll(p):
        value = nll(p) / n
        print(
            f"lambda = {float(p.prior.prior_precision):8.1f}   "
            "validation NLL = "
            f"{float(value):.3f}"
        )

        return value

    return val_nll


def map_nll(batch):
    with torch.no_grad():
        logits = model(**batch.inputs).logits

    return F.cross_entropy(logits, batch.targets, ignore_index=255)


lams = [1.0, 3.0, 10.0, 30.0, 100.0, 1e3, 1e4]
post = lk.tune(post_ml, lk.GridSearch(per_pixel(batches[0]), values=lams))
print(f"MAP                 validation NLL = {float(map_nll(batches[0])):.3f}")
print("chosen lambda:", float(post.prior.prior_precision))

# %% [markdown]
# With two images, which one we fit on and which one we tune on is our choice.
# So we also try the other order: fit on image 1, and tune on image 2.

# %%
raw_val = processor(
    images[0], segmentation_maps=label_maps[0], return_tensors="pt"
)
data_swap = lk.data.from_loader([raw_val], prepare=prepare, n_data=20210)
post_swap = lk.laplace(
    fn, data_swap, lik, generator=torch.Generator().manual_seed(0)
)
post_swap = lk.tune(
    post_swap, lk.GridSearch(per_pixel(batches[1]), values=lams)
)
print(f"MAP                 validation NLL = {float(map_nll(batches[1])):.3f}")
print("chosen lambda:", float(post_swap.prior.prior_precision))

# %% [markdown]
# On image 1, the validation NLL falls from 2.777 at $\lambda = 1$ to 0.760 at $\lambda = 30$, and rises to the MAP value, 0.762, above that.
# The grid search returns $\lambda = 30$, and its gain over MAP is small, 0.002 nats per pixel.
# In the other order, the NLL falls at every step, to the MAP value 0.284, and the grid's largest value, $\lambda = 10^4$, wins.
# So with two images, the answer depends on which one validates.
# In practice, we would fit on a few hundred training images and tune on a validation split.
# Here, we keep $\lambda = 30$ from the first order.
# It is one number chosen on the pixels of image 1, and the blurred images below play no part in it.
#
# ## Predictions and uncertainty maps
#
# To get more errors to detect, we shift the inputs, in the spirit of ImageNet-C (Hendrycks & Dietterich, 2019)[^hendrycks2019].
# We blur each image with a Gaussian of radius 3 and 6 pixels, before the processor sees it.
# The labels stay those of the clean image.
#
# The helper `maps` runs one image through the MAP model and through the posterior.
# `lk.predict(post, x).probs` is `[N, h, w, C]`, with the classes last.
# `lk.sample_outputs(post, x, 32)` returns `[S, N, C, h, w]`, with the classes on the model's axis, and `lk.predictive.entropies` turns them into the three maps, each `[N, h, w]`.
# We call it with one image at a time: in our runs, two images in one call took about 6.6 GB of memory.
# We also keep the predictive at the marginal-likelihood $\lambda$, for the table further down.


# %%
def blur(image, radius):
    return image.filter(ImageFilter.GaussianBlur(radius)) if radius else image


def maps(post, image):
    """MAP and Laplace probabilities and entropy maps, at the logits' size."""

    x = processor(image, return_tensors="pt")

    with torch.no_grad():
        p_map = model(**x).logits.softmax(1)[0].movedim(0, -1)  # [h, w, C]

    p_lap = lk.predict(post, x).probs[0]  # [h, w, C], classes last
    f = lk.sample_outputs(
        post, x, 32, generator=torch.Generator().manual_seed(0)
    )  # [S, 1, C, h, w]
    h = lk.predictive.entropies(lik, f)

    return p_map, p_lap, h


def upsample(t, image):
    """Bilinear upsampling of `[h, w]` or `[h, w, C]` to the image's size."""

    t = t[..., None] if t.ndim == 2 else t
    out = F.interpolate(
        t.movedim(-1, 0)[None], size=image.size[::-1], mode="bilinear"
    )

    return out[0].movedim(0, -1).squeeze(-1)


radii = [0, 3, 6]
shifted = {(i, r): blur(im, r) for i, im in enumerate(images) for r in radii}
results = {}

for (i, r), image in shifted.items():
    p_map, p_lap, h = maps(post, image)
    p_ml = lk.predict(post_ml, processor(image, return_tensors="pt"))
    results[i, r] = (p_map, p_lap, p_ml.probs[0], h)

# %% [markdown]
# For the figures, `F.interpolate` upsamples the class probabilities and the entropy maps to the image's size, bilinearly, and the prediction is the argmax of the upsampled probabilities.
# There is one figure per image, with a row for the clean image and one for each blur.
# The columns are the input, the MAP prediction, its wrong pixels in red (void in white), and the total, aleatoric and epistemic entropy of the Laplace predictive at $\lambda = 30$.
# Each entropy column has one colour scale for its three rows.


# %%
def show(i):
    image, y = images[i], ys[i]
    rows = []

    for r in radii:
        p_map, _, _, h = results[i, r]
        pred = upsample(p_map, image).argmax(-1).numpy()
        hs = [
            upsample(e[0], image).numpy()
            for e in (h.total, h.aleatoric, h.epistemic)
        ]
        rows.append((shifted[i, r], pred, hs))

    ids = {int(c) for _, pred, _ in rows for c in np.unique(pred)}
    ids |= {int(c) for c in np.unique(y) if c != 255}
    tops = [max(float(hs[k].max()) for _, _, hs in rows) for k in range(3)]

    fig, grid = plt.subplots(
        4,
        6,
        figsize=(12, 6),
        height_ratios=[1, 1, 1, 0.06],
        layout="constrained",
    )
    axes, bars = grid[:3], grid[3]

    for row, r, (shown, pred, hs) in zip(axes, radii, rows, strict=True):
        wrong = np.ones((*y.shape, 3))
        wrong[(pred == y) & (y != 255)] = 0.75
        wrong[(pred != y) & (y != 255)] = plt.get_cmap("tab10")(3)[:3]

        row[0].imshow(shown)
        row[0].set_ylabel("clean" if r == 0 else f"blur r={r}")
        row[1].imshow(paint(pred))
        row[2].imshow(wrong)

        for k in range(3):
            im = row[3 + k].imshow(hs[k], cmap="viridis", vmin=0, vmax=tops[k])

            if r == radii[-1]:
                fig.colorbar(im, cax=bars[3 + k], orientation="horizontal")

    for ax in bars[:3]:
        ax.set_axis_off()

    titles = [
        "input",
        "MAP prediction",
        "wrong pixels",
        "total",
        "aleatoric",
        "epistemic",
    ]

    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

        for side in ax.spines.values():
            side.set_visible(False)

    legend(fig, ids)
    plt.show()


show(0)

# %%
show(1)

# %% [markdown]
# The table puts numbers on the figures.
# We compute them at the logits' resolution, $128 \times 128$, and leave the void pixels out.
# For each image and blur, it has the MAP pixel accuracy, the NLL per pixel of the MAP model and of the Laplace predictive at both $\lambda$s, and the mean epistemic entropy, over all pixels and over the wrong and the right ones.
# The clean rows are no test set: image 2 is the one we fitted on, and image 1 the one that chose $\lambda$.
# The last three columns ask whether an uncertainty ranks the MAP model's errors: the AUROC of error detection by the MAP model's entropy, and by the total and epistemic entropy at $\lambda = 30$.
# The AUROC is the probability that a wrong pixel scores above a right one, ties counting one half.
# With about 16,000 pixels per image, we compute it from ranks instead of from all pairs.
# With $R$ the sum of the ranks of the $n_1$ wrong pixels among all of them, and $n_0$ right pixels,
#
# $$
#   \mathrm{AUROC} = \frac{R - n_1 (n_1 + 1) / 2}{n_1 n_0} .
# $$


# %%
def auroc(score, wrong):
    """P(a wrong pixel scores above a right one), ties counting half."""

    ranks = torch.as_tensor(rankdata(score.numpy()))
    n1, n0 = wrong.sum(), (~wrong).sum()

    return float((ranks[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1)


def nll(p, y):
    return float(-p.gather(-1, y[:, None]).clamp_min(1e-30).log().mean())


print(
    f"{'image':<6}{'blur':>5}{'acc':>7}"
    f"{'NLL MAP':>9}{'marglik':>9}{'held-out':>9}"
    f"{'epi mean':>9}{'epi wrong':>10}{'epi right':>10}"
    f"{'AUROC MAP':>10}{'AUROC tot':>10}{'AUROC epi':>10}"
)

for (i, r), (p_map, p_lap, p_ml, h) in results.items():
    y = batches[i].targets[0]
    valid = y != 255
    y = y[valid]
    p_map, p_lap, p_ml = p_map[valid], p_lap[valid], p_ml[valid]
    total, epi = h.total[0][valid], h.epistemic[0][valid]
    wrong = p_map.argmax(-1) != y

    print(
        f"{i + 1:<6}{r:>5}{float((~wrong).float().mean()):7.3f}"
        f"{nll(p_map, y):9.3f}{nll(p_ml, y):9.3f}{nll(p_lap, y):9.3f}"
        f"{float(epi.mean()):9.4f}"
        f"{float(epi[wrong].mean()):10.4f}{float(epi[~wrong].mean()):10.4f}"
        f"{auroc(entropy(p_map), wrong):10.3f}{auroc(total, wrong):10.3f}"
        f"{auroc(epi, wrong):10.3f}"
    )

# %% [markdown]
# One count to go with the table: how many of clean image 1's pixels are building labelled house?

# %%
y = batches[0].targets[0]
pred = results[0, 0][0].argmax(-1)
building, house = (model.config.label2id[k] for k in ("building", "house"))
valid = y != 255

print(
    f"wrong:                     {float((pred != y)[valid].float().mean()):.3f}"
)
print(
    "building predicted house:  "
    f"{float(((y == building) & (pred == house))[valid].float().mean()):.3f}"
)

# %% [markdown]
# In image 1, the MAP model labels most of the building "house", one of ADE20K's 150 classes too, and its accuracy is 0.619.
# Building pixels labelled house make up 0.319 of the image, out of the 0.381 it gets wrong.
# Blur of radius 3 lowers the accuracy a little, to 0.596.
# At radius 6, the model calls the building a building, and its accuracy rises to 0.906.
# On image 2, the accuracy falls in steps, from 0.895 to 0.839 and 0.203.
# At radius 6, the model labels most of the image "person", and much of the rest "sky" or "wall".
#
# At $\lambda = 30$, the Laplace predictive is the MAP model on the clean images: its NLL is 0.760 against 0.762 on image 1, and 0.284 for both on image 2.
# The mean epistemic entropy there is 0.0034 and 0.0002 nats, and the epistemic maps in the figures are dark.
# It grows with the blur, to 0.0204 on image 1 and 0.3726 on image 2 at radius 6, where image 2's map lights up all over.
# In every row, it is higher on the wrong pixels than on the right ones, e.g., 0.0048 against 0.0026 on clean image 1, and 0.0195 against 0.0031 on image 2 at radius 3.
#
# As a ranking of the errors, though, the epistemic entropy does worse than the MAP model's entropy in five rows out of six, e.g., an AUROC of 0.695 against 0.890 on clean image 1.
# In those rows, the total entropy is within 0.005 of the MAP entropy, since the aleatoric part makes up almost all of it, as the figures show.
# The exception is image 2 at radius 6.
# There, the MAP entropy ranks the errors below chance, at 0.347, so the model is surest where it is wrong.
# The epistemic entropy still ranks them at 0.834, while the total entropy ranks them at 0.275, below chance like the MAP entropy.
#
# At $\lambda = 30$, the Laplace predictive improves the NLL by at most 0.002, on the clean images, and is worse than MAP once we blur.
# The gap is small at radius 3 and largest under the heaviest blur: 0.644 against 0.634 on image 1, and 4.351 against 4.082 on image 2.
# At the marginal-likelihood $\lambda$, it is worse than MAP in every row, from 0.775 against 0.762 on clean image 1 to 5.385 against 4.082 on the collapsed image.
#
# So on this model and these two images, the epistemic map stays near zero on clean inputs, grows with the blur, and is higher on wrong pixels throughout.
# For finding errors in a clean image, the MAP entropy does as well or better.
# Where it fails, on the image the model gets mostly wrong, the epistemic part still points at the errors.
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
# `forward` calls the model with `multimask_output=False`, so that it returns one mask per box, and keeps `pred_masks`.
# `prepare_mask` runs SAM's image encoder once per batch, without gradients, and passes its embeddings to the model together with the box.
# So the encoder stays outside the fit, and the gradients run through the prompt encoder and the mask decoder only.
# The targets are the processor's labels, with two axes added to match `pred_masks`.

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
# The prompt is the box $[x_0, y_0, x_1, y_1]$ around an image's building pixels, label 2 in the raw ADE20K map, and the target is the building's mask.
# We pass the mask to the processor as `segmentation_maps`, which resizes and pads it like the image, so it lands in the frame of the mask logits.
# We fit on image 2, and leave the subset and the curvature to `lk.laplace`.
# The prior precision is fixed by hand at $\lambda = 1000$, with tuning switched off; the next cell shows why.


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
# The subset is the last layer of the mask path, `proj_out` of the first output hypernetwork MLP, with 8,224 parameters.
# SAM also has a head that predicts the IoU of each mask, but it doesn't feed `pred_masks`, and **laplacekit** checks which parameters reach the output before it picks a layer.
# The Bernoulli likelihood masks nothing, so the default curvature is KFAC with the MC Fisher.
# `n_data` stays at its default, the one mask we fit on.
# SAM's training set, SA-1B, has over a billion masks, and an $N$ that large would only push the posterior onto the MAP model.
#
# To see what tuning would do, we compute the validation NLL on image 1's building box over a grid, and at the marginal likelihood's $\lambda$.
# `region` keeps the part of the $256 \times 256$ frame that holds the image, and leaves out SAM's padding below it, which is background in both the target and the prediction.
# All SAM numbers below are per pixel of that region.


# %%
def region(raw):
    """True on the part of the 256x256 frame that holds the image."""

    h, w = (int(s) // 4 for s in raw["reshaped_input_sizes"][0])
    inside = torch.zeros(256, 256, dtype=torch.bool)
    inside[:h, :w] = True

    return inside


def image_nll(batch, inside):
    """The validation NLL per pixel of the image region, printed per call."""

    y = batch.targets[0, 0, 0][inside]

    def val_nll(p):
        probs = lk.predict(p, batch.inputs).probs[0, 0, 0][inside]
        value = F.binary_cross_entropy(probs.clamp(1e-7, 1 - 1e-7), y)
        print(
            f"lambda = {float(p.prior.prior_precision):8.2f}   "
            f"validation NLL = {float(value):.3f}"
        )

        return value

    return val_nll


raw_sam = sam_batch(images[0], 0)
val_sam, inside = prepare_mask(raw_sam, None), region(raw_sam)
val_nll = image_nll(val_sam, inside)
grid = lk.GridSearch(val_nll, values=[1.0, 10.0, 100.0, 1e3, 1e4])
_ = lk.tune(post_sam, grid)

with torch.no_grad():
    logits = sam(**val_sam.inputs, multimask_output=False).pred_masks

map_sam = F.binary_cross_entropy_with_logits(
    logits[0, 0, 0][inside], val_sam.targets[0, 0, 0][inside]
)
print(f"MAP                  validation NLL = {float(map_sam):.3f}")

post_sam_ml = lk.tune(post_sam)
print("marginal likelihood:")
_ = val_nll(post_sam_ml)

# %% [markdown]
# The validation NLL falls at every step of the grid, from 0.601 at $\lambda = 1$ to 0.075 at $\lambda = 10^4$, toward the MAP value 0.074.
# The marginal likelihood picks $\lambda \approx 0.11$, where the NLL is 0.684, close to the $\log 2 \approx 0.693$ of a coin flip on every pixel.
# So one tuner gives the MAP model and the other a mask close to uniform.
# We set $\lambda = 1000$ by hand instead, at a cost in NLL of 0.083 against 0.074, and look at where this posterior puts its doubt.
# Like the SegFormer $\lambda$, it was chosen with image 1 in view, and image 1 is also the image the figure below evaluates.
#
# The figure shows image 1 clean and blurred at radius 6, with the box.
# The columns are the MAP mask with its wrong pixels in red, the Laplace predictive's $p(\text{mask})$, and the epistemic entropy, with one colour scale for both rows.
# For the plot, we crop the $256 \times 256$ maps to the part that holds the image and resize them to its size.


# %%
def binary_entropy(p):
    q = 1 - p

    return -(p * p.clamp_min(1e-30).log() + q * q.clamp_min(1e-30).log())


def crop(t, raw, image):
    """Crop a 256x256 map to the resized image, then resize to the image."""

    h, w = (int(s) // 4 for s in raw["reshaped_input_sizes"][0])
    t = t[None, None, :h, :w].float()

    return F.interpolate(t, size=image.size[::-1], mode="bilinear")[0, 0]


def flat(t, inside):
    """The image region of a `[1, 1, 1, 256, 256]` map, as a vector."""

    return t[0, 0, 0][inside]


box = building(0)[0]
shown_y = np.array(label_maps[0]) == 2
rows = []

for r in [0, 6]:
    image = shifted[0, r]
    raw = raw_sam if r == 0 else sam_batch(image, 0)
    batch = val_sam if r == 0 else prepare_mask(raw, None)
    inside = region(raw)
    y = flat(batch.targets, inside) > 0.5

    with torch.no_grad():
        logits = sam(**batch.inputs, multimask_output=False).pred_masks

    p_map = logits.sigmoid()
    p_lap = lk.predict(post_sam, batch.inputs).probs
    f = lk.sample_outputs(
        post_sam, batch.inputs, 32, generator=torch.Generator().manual_seed(0)
    )
    epi = lk.predictive.entropies(lk.Bernoulli(), f).epistemic

    pred = flat(p_map, inside) > 0.5
    wrong = pred != y
    iou = float((pred & y).sum() / (pred | y).sum())
    e = flat(epi, inside)
    print(
        f"{'clean' if r == 0 else f'blur r={r}':<9} IoU {iou:.3f}, "
        f"epistemic {float(e.mean()):.4f}, "
        f"on wrong {float(e[wrong].mean()):.4f}, "
        f"on right {float(e[~wrong].mean()):.4f}\n"
        f"{'':<9} AUROC MAP entropy "
        f"{auroc(binary_entropy(flat(p_map, inside)), wrong):.3f}, epistemic "
        f"{auroc(e, wrong):.3f}"
    )

    shown_pred = crop(p_map[0, 0, 0], raw, image).numpy() > 0.5
    errors = np.ones((*shown_y.shape, 3))
    errors[shown_pred & shown_y] = 0.75
    errors[shown_pred != shown_y] = plt.get_cmap("tab10")(3)[:3]

    shown = (crop(p_lap[0, 0, 0], raw, image), crop(epi[0, 0, 0], raw, image))
    rows.append((r, image, iou, errors, *shown))

top = max(float(row[-1].max()) for row in rows)
fig, grid = plt.subplots(
    3, 4, figsize=(11, 5), height_ratios=[1, 1, 0.06], layout="constrained"
)
axes, bars = grid[:2], grid[2]

for ax, (r, image, iou, errors, p_lap, epi) in zip(axes, rows, strict=True):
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
    ax[0].set_ylabel("clean" if r == 0 else f"blur r={r}")
    ax[1].imshow(errors)
    ax[1].set_title(f"MAP mask, IoU {iou:.2f}")
    im_p = ax[2].imshow(p_lap, cmap="Blues", vmin=0, vmax=1)
    im_e = ax[3].imshow(epi, cmap="viridis", vmin=0, vmax=top)

fig.colorbar(im_p, cax=bars[2], orientation="horizontal")
fig.colorbar(im_e, cax=bars[3], orientation="horizontal")

for ax in bars[:2]:
    ax.set_axis_off()

for ax, title in zip(
    axes[0, [0, 2, 3]], ["input and box", "p(mask)", "epistemic"], strict=True
):
    ax.set_title(title)

for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])

    for side in ax.spines.values():
        side.set_visible(False)

plt.show()

# %% [markdown]
# The MAP mask has an IoU of 0.942 with the building on the clean image, and 0.891 on the blurred one, where it takes in the plant at the right of the box.
# The mean epistemic entropy is small, 0.0131 and 0.0099, and does not grow with the blur.
# It is higher on the wrong pixels than on the right ones, 0.0272 against 0.0128 on the clean image, and 0.0190 against 0.0095 on the blurred one.
# In the figure, it is highest on the windows, on edges inside the building and on the lower right of the house, which the mask gets right; the plant that the blurred mask takes in gets little of it.
# As a ranking of the errors, it again trails the MAP model's entropy: an AUROC of 0.805 against 0.939, and 0.818 against 0.863.
#
# The recipe needed nothing from the plugin: from a `ModelFn` of a few lines and a `prepare`, `lk.laplace` found the layer and the curvature by itself.
#
# ## Wrap-up
#
# For a segmentation model in `transformers`, the last-layer Laplace approximation is one call: `lk.laplace` on `lk.transformers.semantic_segmentation(model)`, with a `prepare_semantic_segmentation` loader and `lk.Categorical(class_dim=1, ignore_index=255)`.
# The default curvature is the diagonal MC Fisher, and `lk.predictive.entropies` turns `lk.sample_outputs` into per-pixel maps.
# For SAM, without a wrapper, the same took a hand-written `ModelFn`, a `prepare` and `lk.Bernoulli()`.
#
# On SegFormer, at the held-out $\lambda$, the Laplace predictive is the MAP model on clean images, and its NLL is never better than MAP's by more than 0.002.
# The epistemic entropy grows under blur and is higher on wrong pixels in every row.
# As a ranking of the errors, it trails the MAP model's entropy, except on the image the model gets mostly wrong, where the MAP entropy is below chance and the epistemic entropy is not.
# On SAM, the epistemic entropy is again higher on the wrong pixels, and again ranks them below the MAP entropy.
#
# All of this rests on two images: one estimates $G$, and the other chooses one $\lambda$.
# With real data, we would estimate $G$ on a few hundred training images and tune $\lambda$ on a validation split, and the numbers above could move.
# Daxberger et al. (2021)[^daxberger2021] discuss these choices for last-layer Laplace in more depth.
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
#
# [^daxberger2021]: Daxberger, E., Kristiadi, A., Immer, A., Eschenhagen, R., Bauer, M., & Hennig, P. (2021). Laplace redux: Effortless Bayesian deep learning. *NeurIPS*. <https://arxiv.org/abs/2106.14806>
