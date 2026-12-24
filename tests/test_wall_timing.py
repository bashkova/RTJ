"""Synthetic archives only. No access to videos, team labels or tracked angles."""
import hashlib
import pickle
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from rtj.contact import timing
from rtj.io.sweeps import DIGESTS


def tasks():
    k = np.arange(200)
    return pd.DataFrame(dict(task_id=[f'W{i+1:03d}' for i in k], series=1, n=20+k%2,
                             frame0=k*10, frame1=(k+1)*10, id=1, notes='private'))


def make_archive(folder, monkeypatch, clock):
    path = folder / 'Experiment_1.zip'
    with ZipFile(path, 'w') as archive:
        for n in (20, 21):
            name = f'Experiment_1/time_N={n}_[N=[1,30]_PWM_20_ccw_cw_D_40cm_exp_1].MP4.pickle'
            archive.writestr(name, pickle.dumps(clock))
    monkeypatch.setitem(DIGESTS, 1, hashlib.sha256(path.read_bytes()).hexdigest())


def test_untrimmed_stage_clock_and_blind_order(tmp_path, monkeypatch):
    make_archive(tmp_path, monkeypatch, np.arange(2001) / 50)
    blind = tasks().iloc[::-1].reset_index(drop=True)
    table = timing.locate(blind, tmp_path)
    assert list(table) == ['task_id', 'series', 'n', 'frame0', 'frame1', 'id',
                           'source_video', 't0_stage_s', 't1_stage_s']
    pd.testing.assert_frame_equal(table.iloc[:, :6], blind.iloc[:, :6])
    assert table.t0_stage_s.iloc[-1] == 0
    assert table.t1_stage_s.iloc[0] == 40
    np.testing.assert_allclose(table.t0_stage_s, blind.frame0 / 50)
    np.testing.assert_allclose(table.t1_stage_s - table.t0_stage_s, .2)
    assert table.source_video.str.endswith('exp_1].MP4').all()
    assert 'notes' in blind and 't0_stage_s' not in blind


@pytest.mark.parametrize('clock,reason', [
    (np.arange(2000) / 50, 'Frame outside'),
    (np.arange(2001) / 25, 'Unexpected stage clock'),
    (np.arange(1, 2002) / 50, 'Unexpected stage clock'),
])
def test_bad_axes_rejected(tmp_path, monkeypatch, clock, reason):
    make_archive(tmp_path, monkeypatch, clock)
    with pytest.raises(ValueError, match=reason):
        timing.locate(tasks(), tmp_path)


@pytest.mark.parametrize('field,value', [
    ('task_id', 'W002'), ('series', 4), ('n', 40), ('frame0', -1), ('frame1', 9),
])
def test_bad_location_rejected(tmp_path, field, value):
    blind = tasks()
    blind.loc[0, field] = value
    with pytest.raises(ValueError):
        timing.locate(blind, tmp_path)


def test_archive_verified_before_unpickling(tmp_path):
    (tmp_path / 'Experiment_1.zip').write_bytes(b'wrong file')
    with pytest.raises(ValueError, match='Unexpected checksum'):
        timing.locate(tasks(), tmp_path)
