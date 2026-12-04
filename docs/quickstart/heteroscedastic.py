# %% [markdown]
# ---
# title: Heteroscedastic regression and classification
# jupyter: python3
# ---
#
# When the noise changes with the input, the network should predict it too.
# Our data are a sine with noise that grows away from the origin, and a gap in the middle with no data at all.
#
# ::: {.callout-note title="Plugin"}
# This page uses the [`laplacekit-heteroscedastic`](https://github.com/laplacekit/laplacekit/tree/main/plugins/heteroscedastic) plugin.
# Install it with:
#
# ```bash
# pip install "laplacekit[heteroscedastic]"
# ```
# :::

# %%
import matplotlib.pyplot as plt
import torch
from torch import nn

import laplacekit as lk

torch.set_default_dtype(torch.float64)
torch.manual_seed(2023)

side = torch.randint(0, 2, (150, 1)) * 2 - 1
x = side * (0.7 + 2.3 * torch.rand(150, 1))  # in [-3, -0.7] and [0.7, 3]
y = torch.sin(2 * x) + (0.05 + 0.15 * x.abs()) * torch.randn(150, 1)
x_test = torch.linspace(-4.0, 4.0, 201).reshape(-1, 1)

# %% [markdown]
# The network has two outputs, which `lk.heteroscedastic.NaturalHead` turns into the natural parameters of a Gaussian.
# The likelihood, `lk.heteroscedastic.NaturalGaussian`, reads them.
# We train with its negative log-likelihood.

# %%
lik = lk.heteroscedastic.NaturalGaussian()
model = nn.Sequential(
    nn.Linear(1, 32),
    nn.Tanh(),
    nn.Linear(32, 32),
    nn.Tanh(),
    nn.Linear(32, 2),
    lk.heteroscedastic.NaturalHead(),
)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)

for _ in range(1000):
    opt.zero_grad()
    (-lik.log_prob(model(x), y).mean()).backward()
    opt.step()

# %% [markdown]
# The fit is the usual call.
# The network is small, so we take all of its weights and a dense GGN for each layer.

# %%
post = lk.laplace(
    model,
    [(x, y)],
    likelihood=lik,
    subset=lk.subsets.all,
    hessian_approx=lk.DenseGGN(),
)
print(post)

# %% [markdown]
# `lk.predict` gives a Normal whose variance is the sum of two parts.
# `lk.heteroscedastic.moments` returns them one by one: the epistemic part, from our uncertainty over the weights, and the aleatoric part, the noise the network predicts.

# %%
pred = lk.predict(post, x_test)
parts = lk.heteroscedastic.moments(
    post.likelihood, lk.predict_outputs(post, x_test)
)

mean = pred.mean.squeeze()
epistemic = parts.epistemic.sqrt().squeeze()
total = pred.stddev.squeeze()

for at in [0.0, 1.0, 3.0, 4.0]:
    i = int((x_test.squeeze() - at).abs().argmin())
    print(
        f"x = {at}: noise std {float(parts.aleatoric[i].sqrt()):.3f} "
        f"(true {0.05 + 0.15 * at:.3f}), epistemic std "
        f"{float(epistemic[i]):.3f}"
    )

# %%
t = x_test.squeeze()

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(x.squeeze(), y.squeeze(), s=8, color="0.5", label="data")
ax.plot(t, mean, label="mean")
ax.fill_between(t, mean - 2 * total, mean + 2 * total, alpha=0.2, label="total")
ax.fill_between(
    t, mean - 2 * epistemic, mean + 2 * epistemic, alpha=0.4, label="epistemic"
)
ax.set_title("mean ± 2 std")
ax.set_ylim(-3, 3)
ax.legend()
plt.show()

# %% [markdown]
# On the data, the network gets the noise roughly right: a standard deviation of 0.238 at $x = 1$, where the truth is 0.200, and 0.380 at $x = 3$, where it is 0.500.
# Past the data, the predicted noise drops, to 0.209 at $x = 4$ against a true 0.650.
# The epistemic part grows there, from 0.240 at $x = 3$ to 0.334 at $x = 4$, but makes up only some of the difference.
# Between the two clusters, the network has seen nothing, and the epistemic standard deviation at $x = 0$ is 42.7, far off the plot.
#
# ::: {.callout-note collapse="true" title="The math"}
# A Gaussian $\mathcal{N}(y \mid \mu, \sigma^2)$ in its natural parameters $\eta = (\eta_1, \eta_2) = (\mu / \sigma^2, -1 / (2 \sigma^2))$ is
#
# $$
#   p(y \mid \eta) = \exp\big(\eta_1 y + \eta_2 y^2 - A(\eta)\big) / \sqrt{2 \pi} ,
#   \qquad A(\eta) = -\frac{\eta_1^2}{4 \eta_2} - \frac{1}{2} \log(-2 \eta_2) ,
# $$
#
# so $\mu = -\eta_1 / (2 \eta_2)$ and $\sigma^2 = -1 / (2 \eta_2)$.
# The head keeps $\eta_2 < 0$.
# The Hessian of $-\log p(y \mid \eta)$ in $\eta$ is $\nabla^2 A(\eta)$ whatever $y$ is.
# It is the Fisher, and it is positive semi-definite, so the GGN $J^\top \nabla^2 A(\eta) J$ is a valid curvature (Immer et al., 2023).
#
# With the Gaussian $\mathcal{N}(\hat\eta(x), \Sigma_\eta(x))$ over the outputs from the linearized network, the predictive is
#
# $$
#   p(y \mid x, \mathcal{D}) \approx \mathcal{N}\big(y \mid \mu(\hat\eta), \; g^\top \Sigma_\eta g + \sigma^2(\hat\eta)\big) ,
#   \qquad g = \nabla_\eta \mu = (\sigma^2, 2 \mu \sigma^2) ,
# $$
#
# i.e., the epistemic variance $g^\top \Sigma_\eta g$ plus the aleatoric one.
# :::
#
# The full tutorial: [Heteroscedastic regression](../examples/heteroscedastic.py)

# %% [markdown]
# ## Classification
#
# For classes, the noise goes on the logits.
# The network outputs mean logits $\mu$ and log-variances $\log \sigma^2$, and the class probabilities average the softmax of $\mu + \sigma \varepsilon$ over Gaussian $\varepsilon$.
# Our data are three blobs in a row.
# A label flips to one of the other two classes with a probability that grows from 0 at the bottom to 0.6 at the top.

# %%
from sklearn.datasets import make_blobs


def noisy_blobs(n, seed):
    x_np, y_np = make_blobs(
        n_samples=n,
        centers=[(-4.0, 0.0), (0.0, 0.0), (4.0, 0.0)],
        cluster_std=1.3,
        random_state=seed,
    )
    x, y = torch.tensor(x_np), torch.tensor(y_np)
    flip = 0.6 * torch.sigmoid(1.5 * x[:, 1])  # grows along the second axis

    g = torch.Generator().manual_seed(seed)
    other = (y + torch.randint(1, 3, (n,), generator=g)) % 3
    y = torch.where(torch.rand(n, generator=g) < flip, other, y)

    return x, y, flip


x, y, _ = noisy_blobs(1000, seed=0)
x_test, y_test, flip_test = noisy_blobs(1000, seed=1)

# %% [markdown]
# `lk.heteroscedastic.NoisyHead` joins a mean head and a noise head.
# We first train the body and the mean head as a plain classifier.

# %%
torch.manual_seed(0)
body = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
head = lk.heteroscedastic.NoisyHead(nn.Linear(32, 3), nn.Linear(32, 3))
model = nn.Sequential(body, head)
plain = nn.Sequential(
    body, head.mean
)  # the same weights, without the noise head

opt = torch.optim.Adam(plain.parameters(), lr=1e-2, weight_decay=1e-3)

for _ in range(1000):
    opt.zero_grad()
    nn.functional.cross_entropy(plain(x), y).backward()
    opt.step()

# %% [markdown]
# Then we train the noise head alone, with `noisy_log_prob`.
# The optimizer gets `head.noise.parameters()` only, because the fit below assumes the mean head sits at the mode of a plain classifier.
# A bias of $-5$ starts the noise head with almost no noise.

# %%
lik = lk.heteroscedastic.NoisyCategorical()
nn.init.constant_(head.noise.bias, -5.0)
opt = torch.optim.Adam(head.noise.parameters(), lr=1e-2)

for _ in range(1000):
    opt.zero_grad()
    (-lik.noisy_log_prob(model(x), y).mean()).backward()
    opt.step()

# %% [markdown]
# The fit is the usual call, and `last_layer` picks the mean head.
# For comparison, we also fit `lk.Categorical` to the network without the noise head.

# %%
post = lk.laplace(model, [(x, y)], likelihood=lik)
post_plain = lk.laplace(plain, [(x, y)], likelihood=lk.Categorical())
print(post)

# %% [markdown]
# We score both on fresh test data, and compare the aleatoric entropy with the entropy of the true label noise.
# We also move the test inputs 15 units down, far from the blobs, to see the epistemic part.


# %%
def gen():
    return torch.Generator().manual_seed(0)


test = [(x_test, y_test)]
far = x_test - torch.tensor([0.0, 15.0])
true_h = -(1 - flip_test) * torch.log(1 - flip_test) - flip_test * torch.log(
    flip_test / 2
)

for name, p in [("noisy", post), ("plain", post_plain)]:
    nll = lk.objectives.predictive_nll(test, generator=gen())(p)
    ece = lk.objectives.ece(test, generator=gen())(p)
    h = lk.predictive.entropies(
        p.likelihood, lk.sample_outputs(p, x_test, 32, generator=gen())
    )
    h_far = lk.predictive.entropies(
        p.likelihood, lk.sample_outputs(p, far, 32, generator=gen())
    )
    r = torch.corrcoef(torch.stack([h.aleatoric, true_h]))[0, 1]
    print(
        f"{name}: NLL {float(nll):.3f}, ECE {float(ece):.3f}, "
        f"corr(aleatoric, true) {float(r):.3f}, epistemic "
        f"{float(h.epistemic.mean()):.3f} on the data, "
        f"{float(h_far.epistemic.mean()):.3f} far off"
    )

    if name == "noisy":
        assert r > 0

with torch.no_grad():
    near = model(x_test)[:, 3:].mul(0.5).exp().amax(-1).median()
    away = model(far)[:, 3:].mul(0.5).exp().amax(-1).median()

print(
    f"median of the largest noise std: {float(near):.3f} on the data, "
    f"{float(away):.3f} far off"
)

# %% [markdown]
# The two are about as good on the test data: an NLL of 0.865 with the noise head and 0.864 without, an ECE of 0.051 against 0.056, and an aleatoric entropy that follows the true label noise with a correlation of 0.761 against 0.777.
# The plain classifier's softmax already learns how often the labels flip, so the noise head has little to add here: the median of its largest standard deviation is 0.091 on the data.
# Far off the data, the epistemic entropy rises for both, from 0.014 to 0.215 with the noise head and from 0.015 to 0.416 without.
# The noise head is a point estimate, and out there it predicts a lot of noise (a median of 5.586), so part of the entropy there counts as aleatoric.
#
# ::: {.callout-note collapse="true" title="The math"}
# With mean logits $\mu(x)$ and noise scales $\sigma(x) = \exp(\tfrac{1}{2} \log \sigma^2(x))$, the likelihood is
#
# $$
#   p(y \mid x) = \mathbb{E}_{\varepsilon \sim \mathcal{N}(0, I)} \big[ \operatorname{softmax}\big(\mu(x) + \sigma(x) \odot \varepsilon\big)_y \big] ,
# $$
#
# which `noisy_log_prob` estimates with `n_noise` draws of $\varepsilon$.
# The fit treats the mean head as a plain classifier, $\log p(y \mid x) \approx \log \operatorname{softmax}(\mu(x))_y$, so its posterior is that of `lk.Categorical` on the mean head (Stirn et al., 2023).
#
# The linearized network gives a Gaussian $\mathcal{N}(\hat\mu(x), \Sigma_\mu(x))$ over the mean logits.
# The predictive draws $\mu_s$ from it and one $\varepsilon_s$ per draw:
#
# $$
#   p(y \mid x, \mathcal{D}) \approx \frac{1}{S} \sum_{s=1}^S \operatorname{softmax}(\mu_s + \sigma \odot \varepsilon_s)_y ,
# $$
#
# the softmax averaged over $\mathcal{N}(\hat\mu, \Sigma_\mu + \operatorname{diag} \sigma^2)$.
# `lk.predictive.entropies` takes draws $\mu_s$ and the noisy probabilities $p_s$ of each.
# The total entropy is $\mathbb{H}[\frac{1}{S} \sum_s p_s]$, the aleatoric part $\frac{1}{S} \sum_s \mathbb{H}[p_s]$, which holds the logit noise, and the epistemic part their difference.
# :::
