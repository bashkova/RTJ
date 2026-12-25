"""Small synthetic inventories. No trajectories or simulated bank needed."""

from itertools import product

import numpy as np
import pandas as pd

from rtj.encounters.tables import _gate, _metrics, _prepare, build


def _events():
    return pd.DataFrame([
        dict(series=s, n=n, id1=1, id2=m, pid1='M1', pid2=f'M{m}', spin1=1, spin2=-1,
             kind='cw+ccw', zone=z, reason='ok', start=True, isolated=True,
             known=(m == 2), third=(m == 3), profiles=True, censored=(m == 3),
             approach=30., vrel=m, duration=2 * m, yield_side='cw', dv1=1., dv2=-1.,
             outcome='pass')
        for s, n, m, z in product((1, 2, 3), (3, 30), (2, 3), ['wall', 'inner'])])


def _tables(events):
    robots = pd.DataFrame([dict(series=s, marker=m, physical_id=f'M{m}')
                           for s in (1, 2, 3) for m in (1, 2, 3)])
    grid = product((1.05, 1.10, 1.15), (1.25, 1.5, 2.), (.15, .25, .35))
    return build(((k, events, None) for k in grid), robots, robots.assign(n=3), pd.DataFrame())


def test_complete_grid_and_no_holdout_outcomes():
    x = _events()
    t = _tables(x)
    inv = t['T1']
    assert len(inv) == 3 * 30 * 3 * 3
    assert inv.known.sum() == 6 and inv.isolated.sum() == 24
    assert inv.loc[inv.n.gt(10) | inv.zone.eq('middle'), 'known'].isna().all()
    assert len(t['T6']) == 27 * 6
    assert t['T3'].known.sum() == 12
    assert t['T4'].known.sum() == 6
    wall = t['wall_bounds'].set_index('kind').loc['cw+ccw']
    # Unilateral yields known before censoring still contribute to J.
    assert wall.known_upper == 9 and wall.J_upper == 12 and wall.status == 'fail'
    ci = t['bootstrap'].query("zone == 'inner' and kind == 'cw+ccw'").set_index('metric')
    assert ci.loc['known_rate', 'value'] == .5
    assert ci.loc['known_rate', 'clusters'] == 6
    assert ci.loc['known_rate', 'lo'] < .5 < ci.loc['known_rate', 'hi']
    assert pd.isna(ci.loc['duration', 'lo'])  # one pair in each stratum


def test_empty_summary_and_participant_concentration():
    x = _prepare(_events())
    empty = _metrics(x.iloc[:0], 'wall', 'cw+ccw')
    assert empty['known'] == 0 and np.isnan(empty['profiles_rate'])
    cell = x[x.zone.eq('wall') & x.n.le(10)]
    m = _metrics(cell, 'wall', 'cw+ccw')
    assert m['max_robot'] == 1 and m['pairs'] == 1 and m['robots'] == 2
    assert m['third_rate'] == .5 and m['J'] == 6 and m['known'] == 3


def test_gate_boundaries_and_untestable_synthetic():
    row = dict(zone='wall', kind='cw+ccw', known=30, pairs=10, robots=6, cw=3,
               ccw=3, J=15, max_robot=.30, max_series=.60, profiles_rate=.80,
               sectors=4, third_rate=.30)
    t8 = pd.DataFrame([dict(zone='wall', kind='cw+ccw', endpoint='primary',
                            mu=mu, tested=100, rate=rate) for mu, rate in ((.2, .8), (0., .1))])
    _gate(row, t8)
    assert row['selection'] == row['status'] == 'pass'
    t8.loc[t8.mu.eq(0), 'tested'] = 0
    _gate(row, t8)
    assert row['status'] == 'undefined'
    row['J'] = 14
    _gate(row, t8)
    assert row['selection'] == row['status'] == 'fail'
