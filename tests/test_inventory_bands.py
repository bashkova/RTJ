"""Artificial pair forecasts only."""
import numpy as np
import pandas as pd

from rtj.collective.agent_data import Stage
from rtj.encounters import bands, detect


def test_recontact_requires_same_zone_and_preserves_input():
    # The deterministic M0 pair moves 0.6 cm per robot per step.
    # Separation drops from 6.3 to 5.1 cm exactly at the nominal onset.
    pos = np.tile([[-5.55, 0.], [5.55, 0.]], (16, 1, 1))
    angle = np.tile([0., np.pi], (len(pos), 1))
    mask = np.ones_like(angle, bool)
    st = Stage(1, 2, 'artificial', np.array([4, 17]), 17.565,
               pos, mask, np.array([1, -1]), mask, angle)
    profiles = {(1, int(marker)): dict(spin=s, params=[0., 3., 0., 0., 0.],
                                       sigma=0., sdw=0.)
                for marker, s in zip(st.ids, st.spin)}
    rows = pd.DataFrame(index=[13, 9], columns=detect.FIELDS, dtype=float)
    rows['rep'], rows['i'], rows['j'], rows['t'] = 0, 0, 1, [5, 6]
    rows['z'], rows['duration'], rows['known'] = [1, 2], .8, True
    args = st, profiles, pos[None], angle[None]
    result = bands.forecast(*args, rows, .01, [7])
    pd.testing.assert_frame_equal(rows, result[rows.columns])
    assert result.matched.tolist() == [200, 0]
    assert result.warm1.tolist() == result.warm2.tolist() == [False, True]
    assert result.p_match.tolist() == [1, 0]
    assert result.duration_outside.isna().all()
    assert result.p_pass.isna().all()
    empty = bands.forecast(*args, rows.iloc[:0], .01, [7])
    assert empty.empty and empty.columns.equals(result.columns)


def test_partial_support_and_known_wall_timeout():
    recorded = pd.DataFrame(index=[3, 5], columns=detect.FIELDS, dtype=float)
    recorded['duration'], recorded['known'] = [.3, np.nan], True
    recorded['stop'], recorded['z'] = [0, 4], [1, 2]
    sim = pd.DataFrame(index=range(5), columns=detect.FIELDS, dtype=float)
    sim['rep'], sim['z'] = [0, 11, 12, 208, 333], [1, 1, 1, 2, 2]
    sim['known'], sim['stop'] = [1, 0, 1, 1, 0], [0, 0, 0, 4, 1]
    sim['duration'] = [.4, .6, .8, np.nan, np.nan]
    sim['side'] = [np.nan, np.nan, np.nan, 3, 2]
    sim['fate'] = [np.nan, np.nan, np.nan, 2, np.nan]
    result = bands._summarize(recorded, sim.to_numpy(), np.zeros((2, 2), bool))
    assert result.matched.tolist() == [3, 2]
    assert result.matched_known.tolist() == [2, 1]
    assert result.duration_n.tolist() == [3, 1]
    np.testing.assert_allclose(result.duration_p05, [.42, 5])
    np.testing.assert_allclose(result.duration_p95, [.78, 5])
    assert result.duration_outside.tolist() == [1, 0]
    assert result.at[5, 'p_side2'] == result.at[5, 'p_both'] == .5
    assert result.at[5, 'p_stall'] == 1.
