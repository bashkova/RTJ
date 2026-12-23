"""Small analytic fixtures for motion calibration and the matched noise streams."""
import json
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.collective.agent_motion import (
    BLOCK, _free_anchors, _source, draw, fit_pool, mean_params, prepare_pool,
)


def _track(sign=1, series=1, n=1):
    # A translated, periodically modulated orbit, reflected for the other spin.
    t = np.arange(53)
    x = 1.5*np.cos(.66*t) + .13*np.sin(1.7*t)
    y = (1.5*np.sin(.66*t) + .17*np.cos(1.1*t))*sign
    ang = ((.61*t+.14*np.sin(1.4*t))*sign+np.pi)%(2*np.pi)-np.pi
    pos = np.broadcast_to(np.column_stack([x,y])[:, None], (len(t),n,2)).copy()
    # Other robots deliberately have no usable free anchors.
    pos[:, 1:, 0] = 17.
    valid = np.ones(pos.shape[:2], dtype=bool)
    links = valid.copy()
    links[0] = False
    return SimpleNamespace(series=series, n=n, ids=np.arange(n)+series*10,
                           radius=17.565, pos=pos, valid=valid, spin=np.full(n,sign),
                           angle=np.broadcast_to(ang[:,None], valid.shape).copy(),
                           links=links)


def test_body_fit_matches_direct_stacked_least_squares_and_mirrors():
    a, b = _track(), _track(-1)
    profile = _source(a,0)
    theta = a.angle[1:-1,0]
    axis = np.exp(-1j*theta)
    vel = np.diff(a.pos[:,0], axis=0) @ np.array([1.,1j]) / .2
    src = vel[:-1]*axis
    dst = vel[1:]*axis
    x = np.column_stack((np.r_[src.real,src.imag], np.repeat([1.,0.],len(src)),
                         np.repeat([0.,1.],len(src))))
    beta, *_ = np.linalg.lstsq(x, np.r_[dst.real,dst.imag], rcond=None)
    assert_allclose(profile['params'][:3], beta, atol=1e-12)
    other = _source(b,0)
    assert_allclose(profile['params'], np.array(other['params'])*[1,1,1,-1,1], atol=1e-12)
    assert_allclose(profile['residuals'], np.array(other['residuals'])*[1,1,-1], atol=1e-12)
    assert_allclose(profile['params'][3],np.diff(np.unwrap(a.angle[:,0])).mean()/.2, atol=.03)


def test_free_blocks_never_stitch_across_missing_links_or_close_neighbours():
    a = _track(n=2)
    a.links[12,0] = False
    a.valid[20,1] = False
    a.pos[30:34,1] = a.pos[30:34,0]+[8,0]
    anchors = _free_anchors(a,0)
    assert not set(anchors).intersection([11,12,20,30,31,32,33])
    p = _source(a,0)
    for start in p['block_starts']:
        assert_array_equal(np.diff(anchors[start:start+BLOCK]),np.ones(BLOCK-1))
    a.valid[::4,1] = False
    assert _source(a,0) is None


def test_pool_only_reads_training_keys_and_draws_share_sources_and_phase():
    stages = {(s,n): _track(sign,series=s,n=n)
              for s,sign in [(1,-1),(3,1)] for n in range(1,6)}
    stages[2,1] = object()
    stages[1,6] = object()
    pool = fit_pool(stages,held=2)
    json.dumps(pool, allow_nan=False)
    assert len(pool)==10
    assert all(p['series'] in (1,3) and p['n']<=5 for p in pool)
    st = SimpleNamespace(n=2, spin=np.array([-1,1]), pos=range(22), ids=[10,30])
    g = draw(pool,st,50,'gaussian')
    b = draw(prepare_pool(pool),st,50,'block')
    for j in (0,1,3):
        assert_array_equal(g[j],b[j])
    assert b[2].shape == (21,2,3)
    for i,j in enumerate(b[3]):
        p = pool[j]
        assert p['spin'] == st.spin[i]
        for k in range(0,21,BLOCK):
            actual = b[2][k:k+BLOCK,i]
            assert any(np.array_equal(p['residuals'][r:r+len(actual)],actual)
                       for r in p['block_starts'])
    for expected,actual in zip(b,draw(pool,st,50,'block')):
        assert_array_equal(expected,actual)
    assert_allclose(mean_params(pool,st),g[0],atol=1e-12)


def test_personal_uses_last_earlier_matched_id_or_population():
    p = _source(_track(),0)
    pool = [dict(p,n=n,id=11) for n in range(1,6)]
    stage = SimpleNamespace(n=4, spin=np.ones(4), ids=[11,40,41,42], pos=range(17))
    personal = draw(pool,stage,123,'gaussian',True)[3]
    assert personal[0] == 2
    assert personal[1:] == draw(pool,stage,123,'gaussian')[3][1:]
