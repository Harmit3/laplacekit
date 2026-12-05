"""A check, shared by the GP posteriors, that the parameters they were built from are unchanged.

Each posterior's `check_versions` calls it. Having that method makes the posterior a
`HasVersions`, so `lk.core.mean_outputs`, `lk.predict_outputs` and `lk.sample_outputs` also call it
before they run a weight-space posterior (`FSPPosterior`). Function-space posteriors
(`NystromGP`, `VariationalGP`) call it in `at`.
"""

from collections.abc import Mapping

from laplacekit.core import ModelFn, Params


def check_versions(model: ModelFn, mean: Params, versions: Mapping[str, int], used: str) -> None:
    """Raise `RuntimeError` if a parameter in `versions` changed in place since the fit.

    `versions` maps names to the version counters taken at fit time, as
    `lk.core.param_versions(model, mean)` takes them: a name in `mean` is compared with that
    tensor, and any other name with the module's parameter. A fit records the mean's counters
    after cloning its tensors and keeps the fixed parameters' fit-time counters. `used` names
    what the posterior computed from the old value, for the error message.
    """

    module = model.module
    live = dict(module.named_parameters()) if module is not None else {}

    for name, version in versions.items():
        if name in mean:
            what, now = "posterior parameter", mean[name]._version
        else:
            what, now = "fixed parameter", live[name]._version if name in live else None

        if now != version:
            raise RuntimeError(
                f"{what} {name!r} changed in place since the fit (version {version}, now "
                f"{now}); {used}; refit the posterior"
            )
