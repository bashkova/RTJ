"""Numerical properties of the fixed-target EPDE adapter."""
from importlib.util import find_spec

import numpy as np
import pytest

from rtj.collective.flux_epde import _loss, search


def test_ols_averages_recordings_not_grid_rows():
    rng = np.random.default_rng(42)
    rows = [rng.normal(size=(k, 5))*[.001, 2., 1., 300., .2] for k in (19, 53)]
    gram = np.mean([x.T @ x / len(x) for x in rows], axis=0)
    z = np.vstack([x/np.sqrt(2*len(x)) for x in rows])
    pred = z[:, [0, 1, 3]]
    target = z[:, -1]
    coef = np.linalg.lstsq(pred, target, rcond=None)[0]
    assert np.isclose(_loss(gram, (0, 1, 3)), np.sum((pred@coef-target)**2), rtol=1e-12)
    assert _loss(gram, (0, 1, 1)) is None


def test_no_holdout_in_search_matrix():
    with pytest.raises(ValueError, match='30 finite training Grams'):
        search(np.zeros((45, 44, 44)), 42)


@pytest.mark.skipif(find_spec("epde") is None, reason="optional pinned EPDE optimizer")
def test_pinned_engine_keeps_objective_ties_and_repeats_exactly():
    # Two distinct library columns are identical to the target. Both exact
    # one-term fits must survive, independent of tournament randomness.
    x = np.eye(43)
    x[:, 1] = x[:, 0]
    z = np.column_stack((x, x[:, 0]))
    grams = np.repeat((z.T @ z / len(z))[None], 30, axis=0)
    assert search(grams, 42) == [[0], [1]]
    assert search(grams, 42) == [[0], [1]]
