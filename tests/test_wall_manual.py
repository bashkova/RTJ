"""The angle gate uses only synthetic steps in these tests."""
from io import StringIO
import json

import numpy as np
import pandas as pd
import pytest

from rtj.contact.manual import evaluate, sample


@pytest.fixture
def steps():
    rows = []
    for s in range(1, 6):
        for n in ([19, 20, 23] if s <= 3 else [40]):
            for k, kind in enumerate(['same', 'other', 'mixed', 'none']):
                for j in range(20):
                    rows.append(dict(label=f'S{s}_N{n}', series=s, n=n, step=j+1, id=15+k,
                                     frame0=100+10*j, frame1=110+10*j, front=kind,
                                     contact=kind != 'none', omega=4.0, u=-2.0))
    return pd.DataFrame(rows)


def annotated(steps):
    blind, key = sample(steps)
    blind['signed_delta_deg'] = np.rad2deg(4.0 * 0.2)
    blind['id_swap'] = blind['tracking_gap'] = 0
    return blind, key


def test_blind_fixed_without_kinematics(steps):
    form, key = sample(steps.drop(columns=['omega', 'u']))
    repeat, key2 = sample(steps.sample(frac=1, random_state=44))
    pd.testing.assert_frame_equal(form, repeat)
    pd.testing.assert_frame_equal(key, key2)
    assert form.columns.tolist() == ['task_id','series','n','frame0','frame1','id',
                                     'signed_delta_deg','id_swap','tracking_gap','notes']
    assert form.iloc[:, 6:].eq('').all().all()
    assert len(key) == form.task_id.nunique() == 200
    assert (form.n >= 20).all() and (form.series <= 3).all()
    assert not key.duplicated(['label', 'id', 'step']).any()
    assert form.merge(key, on='task_id').groupby(['series', 'front']).size().tolist() == [
        34, 34, 33, 33, 33, 33]
    assert not sample(steps, seed=100)[1].equals(key)


def test_no_substitution(steps):
    with pytest.raises(ValueError, match='need 34'):
        sample(steps[steps.n != 20])
    with pytest.raises(ValueError, match='ambiguous'):
        sample(pd.concat([steps, steps]))


def test_unavailable_or_incomplete(steps):
    blind, key = sample(steps)
    absent = evaluate(None, key, steps)
    assert not absent['pass_angle'] and absent['reason'] == 'no_annotations'
    assert absent['swap_fraction'] is None
    assert not evaluate(blind, key, steps)['pass_angle']
    form, key = annotated(steps)
    for partial in [form.iloc[1:], pd.concat([form.iloc[1:],form.iloc[1:2]])]:
        assert evaluate(partial, key, steps)['reason'] == 'invalid_assignments'
    bad = form.copy()
    bad.loc[0, 'id'] += 1
    assert evaluate(bad, key, steps)['reason'] == 'location_mismatch'
    bad = form.copy()
    bad.loc[10, 'frame1'] += 1
    assert not evaluate(bad, key, steps)['pass_angle']
    badkey = key.copy()
    badkey.loc[1, 'step'] = 5000
    assert not evaluate(form, badkey, steps)['pass_angle']


def test_signed_error_and_scale(steps):
    form, key = annotated(steps)
    form = pd.read_csv(StringIO(form.to_csv(index=False))).sample(frac=1, random_state=9)
    assert evaluate(form, key, steps)['pass_angle']
    assert evaluate(form, key, steps.assign(omega=4.4))['pass_angle']
    assert evaluate(form, key, steps.assign(omega=4.41))['reason'] == 'median_error'
    steps.loc[steps.front == 'same', 'omega'] = 4.2
    assert evaluate(form, key, steps)['pass_angle']
    steps.loc[steps.front == 'other', 'omega'] = 3.8
    score = evaluate(form, key, steps)
    assert score['reason'] == 'differential_error'
    assert score['relative_bias_gap'] == pytest.approx(0.1)
    assert score['relative_error'] == pytest.approx(0.05)
    assert evaluate(form.assign(signed_delta_deg=0), key, steps)['reason'] == 'invalid_scale'
    json.dumps(score, allow_nan=False)


def test_tracking_flags_and_missing_angles(steps):
    form, key = annotated(steps)
    form.loc[3, 'signed_delta_deg'] = np.inf
    assert evaluate(form, key, steps)['reason'] == 'incomplete_angles'
    form.loc[2, 'id_swap'] = 1
    form.loc[3:4, 'tracking_gap'] = 1
    score = evaluate(form, key, steps)
    assert score['reason'] == 'tracking_error'
    assert score['swap_fraction'] == 1/200 and score['gap_fraction'] == 2/200
    form.loc[2, 'id_swap'] = 2
    score = evaluate(form, key, steps)
    assert not score['pass_angle'] and score['n_swap_checked'] == 199
