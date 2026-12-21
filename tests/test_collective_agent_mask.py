"""Synthetic tracking stress tests. No particle model is evaluated here."""
from dataclasses import replace

import numpy as np
import pytest

from rtj.collective.agent_data import Stage
from rtj.collective.agent_mask import _masks, stress
from rtj.collective.agent_metrics import score


def fixture():
    # Fixed endpoint zones for 4 links per sign and region. Recorded masks
    # are all false so accidental reuse would leave every score undefined.
    x = np.array([17., -17., 5., -5.])
    y = np.array([0., .1, -.4, -.1, .1])
    pos = np.stack(np.broadcast_arrays(x, y[:, None]), axis=2)
    tracking = tuple(dict(spin=spin, region=zone, link_rate_valid=rate,
                          link_rate_finite=0.)
                     for spin, zone, rate in [('cw', 'wall', .75), ('cw', 'interior', 0.),
                                              ('ccw', 'wall', .5), ('ccw', 'interior', 1.)])
    v = np.zeros((5, 4), bool)
    stage = Stage(4, 4, 'test', np.arange(4), 17.565, np.zeros_like(pos), v,
                  np.array([-1, 1, -1, 1]), v.copy(), np.zeros_like(v, float), tracking)
    return stage, pos


def test_link_counts_rates_seed_and_invariants():
    st, p = fixture()
    masks = _masks(st, p, 608)
    assert set(masks) == {'random', 'fast'}
    for links in masks.values():
        assert not links[0].any()
        np.testing.assert_array_equal(links.sum(axis=0), [3, 2, 0, 4])
    rng = np.random.default_rng(4_000_608)
    dropped = np.flatnonzero(~masks['random'][1:, 0])
    np.testing.assert_array_equal(dropped, rng.choice(4, size=1, replace=False))
    np.testing.assert_array_equal(masks['fast'][:, 0], [False, True, False, True, True])
    np.testing.assert_array_equal(masks['fast'][:, 1], [False, True, False, False, True])
    result = stress(st, p, 608)
    full = score(st, p, 'complete')
    for row in result.values():
        assert row.keys() == full.keys()
        for key in ('occ', 'p3', 'p4'):
            assert row[key] == full[key]
        assert row['links_cw'] == 3 and row['links_ccw'] == 2
    assert result['fast']['p7_cw'] > 0 and result['fast']['p7_ccw'] < 0
    assert result == stress(st, p, 608)
    assert not st.links.any() and not st.valid.any()


def test_endpoint_zone_and_tangential_speed_not_total_speed():
    st, p = fixture()
    p[0, 0] = [1., 0.]  # huge radial entry into the wall band on step 1
    links = _masks(st, p, 3)['fast']
    assert links[1, 0] and not links[2, 0]
    with pytest.raises(ValueError, match='tracking rate'):
        stress(replace(st, tracking=()), p, 3)
    p[2, 1, 1] = np.nan
    with pytest.raises(ValueError, match='complete'):
        stress(st, p, 3)
