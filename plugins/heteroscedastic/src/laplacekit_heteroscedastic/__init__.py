r"""Heteroscedastic regression and classification, where the noise depends on the input.

End the model with `NaturalHead`, fit with `NaturalGaussian`, and split the predictive
variance with `moments`:

```python
lik = lk.heteroscedastic.NaturalGaussian()  # the model ends with NaturalHead()
post = lk.laplace(model, data, likelihood=lik, subset=lk.subsets.all, hessian_approx=lk.DenseGGN())
parts = lk.heteroscedastic.moments(lik, lk.predict_outputs(post, x_test))
parts.mean, parts.epistemic, parts.aleatoric
```

There are two Gaussian likelihoods. In both, the model's last axis holds two halves of
$K$ entries each, for $K$ targets.

- `NaturalGaussian` follows Immer et al. 2023. The halves are the natural parameters
  $[\eta_1, \eta_2]$ of $K$ Gaussians, with $\eta_2 < 0$. This is laplace-torch's
  `join_mean_variance` layout, with natural parameters in place of the mean and variance.
- `MeanVarianceGaussian` takes the halves as `[mean, var]`, and the Laplace approximation covers
  the mean only, as in laplace-torch's `HeteroscedasticGaussianLikelihood`.

`moments` gives the predictive mean with its epistemic and aleatoric variances.
`NoisyMean`, the default predictive of both likelihoods, is a Normal whose variance is
the sum of the two.

`lk.marglik.train` does marginal-likelihood training, the other half of Immer et al.,
with either likelihood. The output Hessian of `NaturalGaussian` stays differentiable in
$f$, and none of its checks run under vmap, so that training can use it.

For classification, end the model with `NoisyHead`, train its noise head with
`NoisyCategorical.noisy_log_prob`, and fit with `NoisyCategorical`:

```python
head = lk.heteroscedastic.NoisyHead(nn.Linear(32, 3), nn.Linear(32, 3))
lik = lk.heteroscedastic.NoisyCategorical()
post = lk.laplace(nn.Sequential(body, head), data, likelihood=lik)
probs = lk.predict(post, x_test).probs

# Needs a laplacekit newer than 1.3.0:
h = lk.predictive.entropies(lik, lk.sample_outputs(post, x_test, 32))
h.aleatoric, h.epistemic
```

Fitting and prediction work on laplacekit 1.3.0.

The model outputs mean logits $\mu$ and log-variances $\log \sigma^2$, and the class
probabilities average the softmax of $\mu + \sigma \varepsilon$ over Gaussian noise
$\varepsilon$ (Kendall and Gal 2017; Collier et al. 2020). The fit treats the mean head
as a plain classifier, following Stirn et al. 2023, so the Laplace approximation covers
it alone. `NoisyMC`, the default predictive, draws from both the posterior and the logit
noise.

Code reaches this package as `lk.heteroscedastic`, which imports it on first use.
"""

import laplacekit as lk
from laplacekit_heteroscedastic.categorical import NoisyCategorical, NoisyHead
from laplacekit_heteroscedastic.mean_variance import MeanVarianceGaussian
from laplacekit_heteroscedastic.natural import NaturalGaussian, NaturalHead
from laplacekit_heteroscedastic.predictive import Moments, NoisyMC, NoisyMean, moments

__all__ = [
    "MeanVarianceGaussian",
    "Moments",
    "NaturalGaussian",
    "NaturalHead",
    "NoisyCategorical",
    "NoisyHead",
    "NoisyMC",
    "NoisyMean",
    "moments",
]


plugin = lk.Plugin(supports=">=1.3,<2")
