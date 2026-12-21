"""Parity of the native scorer with measured stage 1 observables."""
from dataclasses import replace

import numpy as np
import pytest

from rtj.collective.agent_data import Stage
from rtj.collective.agent_metrics import gate_metrics, score
from rtj.collective.dynamics import dynamics
from rtj.collective.geometry import D, spatial_stats


def recording(pos, radius=17.565):
    pos = np.asarray(pos, float)
    t, n = pos.shape[:2]
    ids = np.arange(n)
    valid = np.ones((t, n), bool)
    links = valid.copy()
    links[0] = False
    return Stage(1, n, 'test', ids, radius, pos, valid, (ids % 2)*2 - 1,
                 links, np.zeros((t, n)))


def test_pooled_connected_components_and_missing_bridge():
    # A transitive triple, pair and singleton. Only the first frame has the bridge.
    st = recording([[[-15, 0], [-10, 0], [-5, 0], [5, 0], [10, 0], [0, 10]]]*2)
    st.valid[1, 1] = False
    assert score(st, st.pos)['p4'] == pytest.approx(3/11)
    assert score(st, st.pos, mask='complete')['p4'] == .5


def test_strict_geometric_boundaries():
    wall = 17.565 - D/4
    st = recording([[[0, 0], [1.1*D, 0], [1.1*D+5, 0], [-wall, 0]]])
    out = score(st, st.pos)
    assert out['p4'] == out['p3'] == 0.
    st.pos[:, 1, 0] -= 1e-13  # Rounded to exact threshold
    assert score(st, st.pos)['p4'] == 0.
    st.pos[:, 1, 0] -= 1e-8
    st.pos[:, 3, 0] -= 1e-8
    out = score(st, st.pos)
    assert out['p4'] == .75 and out['p3'] == .25
    assert out['occ'] == pytest.approx(D/(2*np.pi*st.radius))


def test_endpoint_signed_flow_and_certification():
    st = recording([[[16, .2], [-16, .4]], [[17, 0], [-17, 0]]])
    out = score(st, st.pos)
    assert out['p7_cw'] == -1 and out['p7_ccw'] == 2 and out['mag'] == 1.5
    assert out['links_cw'] == out['links_ccw'] == 1
    assert out['p3'] == .5
    st.links[1, 0] = False  # Bad native frame between two valid grid samples
    st.valid[0, 1] = False  # Missing left endpoint
    masked = score(st, st.pos)
    assert masked['links_cw'] == masked['links_ccw'] == 0
    assert np.isnan(masked['mag'])
    assert score(st, st.pos, 'complete') == out
    with pytest.raises(ValueError):
        score(st, st.pos, 'unknown')


def test_mixed_masks_match_stage1_and_permutation():
    t = np.arange(130)[:, None]
    i = np.arange(28)[None, :]
    theta = .1*t + .3*i
    r = 17.2 - (i % 6)*.8
    st = recording(np.stack((r*np.cos(theta), r*np.sin(theta)), axis=-1))
    st.valid[(i+t) % 17 == 0] = False
    st.links[(2*i+t) % 19 == 0] = False
    st.pos[~st.valid] = np.nan
    reference = np.ones(62)
    g, _ = spatial_stats(st.pos, st.valid, np.ones((1, len(t))), reference, st.radius)
    d, _ = dynamics(st.pos, st.valid, st.spin, np.empty((0, len(t))), st.radius, st.links)
    values = {(r['param'], r['subgroup']): r['value'] for r in d}
    out = score(st, st.pos)
    assert out['p4'] == g['P4', 'share_ge3'][0]
    assert out['p3'] == g['P3', 'all'][0]
    for spin in ('cw', 'ccw'):
        assert out['p7_'+spin] == pytest.approx(values['P7', spin], abs=1e-12)
    reverse = replace(st, spin=st.spin[::-1], valid=st.valid[:, ::-1],
                      links=st.links[:, ::-1])
    permuted = score(reverse, st.pos[:, ::-1])
    for key in out:
        assert out[key] == pytest.approx(permuted[key], abs=1e-12)
    with pytest.raises(ValueError):
        score(st, st.pos, 'complete')


def test_gate_values_and_interrupted_spans():
    x = .1*np.arange(111)
    st = recording(np.stack((x, np.zeros_like(x)), axis=-1)[:, None])
    centres = x[9:] - .45
    expected = dict(p2=x.mean(), msd5=2.5**2, msd20=10**2, p13=.5,
                    p14_mean=centres.mean(), p14_var=centres.var())
    assert gate_metrics(st, st.pos) == pytest.approx(expected)
    st.links[50] = False
    assert np.isnan(gate_metrics(st, st.pos)['msd20'])
