"""Small controls for the distinction between wall speed, flux and conservation."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from rtj.collective.fields import fields
from rtj.collective.stage2 import PROTOCOL, PIN, SPINS, gate, diagnose, wall_statistics


def test_frozen_continuity_rule():
    assert sha256(PROTOCOL.read_bytes()).hexdigest() == PIN
    spec = json.loads(PROTOCOL.read_text())
    assert spec['conditional_search']['only_if_K2']
    assert spec['inputs']['folds_held_out'] == {'A':3, 'B':2, 'C':1}


def test_gate_requires_every_stage_and_both_chiralities(tmp_path):
    checks = pd.DataFrame([dict(series=s, N=n, spin=z, recording=f'S{s}_N{n}', passes=1)
                           for s in (1, 2, 3) for n in range(16, 31) for z in SPINS])
    with pytest.raises(ValueError):
        gate(checks.iloc[1:], tmp_path)
    checks.loc[0, 'passes'] = 0
    status = gate(checks, tmp_path)
    assert status['passed_signs'] == 89 and status['passed_recordings'] == 44
    assert status['fitted'] is False
    assert pd.read_csv(tmp_path/'scores.csv').rmse.isna().all()
    assert json.loads((tmp_path/'equations.json').read_text())['equations'] == []


def test_tracking_and_velocity_budget_decompose_the_residual():
    rng = np.random.default_rng(42)
    pos = rng.normal(size=(70, 5, 2))*4
    valid = rng.random(size=(70, 5)) > .1
    links = valid.copy()
    links[::7] = False
    f = fields(pos, valid, [-1,-1,1,1,1], links)
    rows, profile = diagnose(f, np.ones((3, 69)))
    for row in rows:
        np.testing.assert_allclose(row['k2'], row['source_k2']+row['mismatch_k2']+row['cross_k2'])
        assert row['source_k2'] > 0
        assert np.isclose(sum(r['energy_share'] for r in profile if r['spin']==row['spin']), 1)
        assert np.isclose(row['lo'], row['k2'])


def test_wall_missing_neighbour_is_not_isolation():
    angle = np.arange(6)*.02
    pos = np.zeros((6, 2, 2))
    pos[:, 0] = 17*np.stack((np.cos(angle), np.sin(angle)), axis=1)
    pos[2:, 1, 0] = 11
    valid = np.ones((6, 2), bool)
    valid[3, 1] = False
    links = valid.copy()
    links[0] = False
    rows = wall_statistics(pos, valid, np.array([1,-1]), links, np.ones((10,6)))
    ccw = {r['group']:r for r in rows if r['spin']=='ccw'}
    assert ccw['all']['n_links'] == 5
    assert ccw['isolated']['n_links'] == 1
    assert ccw['near']['n_links'] == 2
    assert np.isclose(ccw['all']['value'], 17*np.sin(.02)/.2)
    assert np.isclose(ccw['contrast']['value'], 0)
