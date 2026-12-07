"""``differential(method="limma")`` must agree with limma's eBayes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

pylimma = pytest.importorskip("pylimma")


def _two_group_adata(seed: int = 0, n_a: int = 4, n_b: int = 4, n_feat: int = 500):
    rng = np.random.default_rng(seed)
    # Feature variances drawn from a scaled inverse chi-square prior, the
    # model limma's empirical Bayes step assumes (d0 = 4, s0^2 = 0.25).
    sigma2 = 0.25 * 4.0 / rng.chisquare(4.0, n_feat)
    X = rng.normal(0.0, np.sqrt(sigma2), size=(n_a + n_b, n_feat))
    X[:n_a, :25] += 1.5
    obs = pd.DataFrame(
        {"group": ["case"] * n_a + ["control"] * n_b},
        index=[f"s{i}" for i in range(n_a + n_b)],
    )
    var = pd.DataFrame(index=[f"m{j}" for j in range(n_feat)])
    return AnnData(X=X, obs=obs, var=var)


def test_limma_moderated_t_matches_pylimma_ebayes():
    from omicverse.metabol import differential

    adata = _two_group_adata()
    res = differential(adata, group_col="group", group_a="case",
                       group_b="control", method="limma")

    is_a = (adata.obs["group"] == "case").to_numpy().astype(float)
    design = np.column_stack([np.ones_like(is_a), is_a])
    fit = pylimma.ebayes(pylimma.lm_fit(adata.X.T, design))

    np.testing.assert_allclose(res["stat"].to_numpy(), fit.t[:, 1], rtol=1e-5)
    np.testing.assert_allclose(res["pvalue"].to_numpy(), fit.p_value[:, 1], rtol=1e-5)
