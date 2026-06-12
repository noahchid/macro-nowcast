"""Task 2: the bootstrap_excludes_covid flag controls the residual draw set.

Default (False) keeps COVID residuals in the bootstrap (Finding F3 — coverage is
already deficient, so excluding COVID would only narrow intervals further).
"""
import numpy as np
import pandas as pd

from gdp.models.factor_model import FactorModel


def _make_factor(bootstrap_excludes_covid):
    fm = FactorModel(n_factors=2, exclude_quarters=["2020-04-01"],
                     bootstrap_excludes_covid=bootstrap_excludes_covid)
    # Inject residuals directly (bypass fitting): one big COVID outlier.
    idx = pd.to_datetime(["2019-10-01", "2020-01-01", "2020-04-01",
                          "2020-07-01", "2020-10-01", "2021-01-01"])
    resid = pd.Series([0.1, -0.2, -30.0, 0.3, -0.1, 0.2], index=idx)
    fm.residuals = resid
    fm.residuals_clean = resid[resid.index != pd.Timestamp("2020-04-01")]
    return fm


def test_default_keeps_covid_residual():
    fm = _make_factor(bootstrap_excludes_covid=False)
    draws = fm.bootstrap_samples(2.0, n_boot=20000, rng=np.random.default_rng(0))
    # The -30 COVID residual must be reachable -> some very low draws.
    assert draws.min() < -20


def test_flag_excludes_covid_residual():
    fm = _make_factor(bootstrap_excludes_covid=True)
    draws = fm.bootstrap_samples(2.0, n_boot=20000, rng=np.random.default_rng(0))
    # COVID residual dropped -> no extreme low draws; spread is tight.
    assert draws.min() > -5
