"""Directed residuals, event labels and reference counts for all three series."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.io.sweeps import ARCHIVES, load_stage
from rtj.rule.config import CONTACT, D, FPS, LAG, RESERVE, SHIFT, TEST, TRAIN, WARMUP
from rtj.rule.encounters import _append, count_rows, raw_counts, read_stages, table


def example(length=260):
    t = np.arange(length) / FPS
    p = np.zeros((length, 3, 2))
    p[:, :, 0] = [-5., 0., 8.]
    p[:, :, 0] += .2 * np.sin(t[:, None] * [4., 1., 2.])
    p[:, :, 1] = .2 * np.cos(t[:, None] * [1., 3., 2.])
    phi = t[:, None] * [3., -2., 4.] + .1 * np.cos(2*t[:, None])
    track = dict(series=2, n=3, positions=p, time=t, angles=phi,
                 sign=np.array([1, -1, 1]), valid=np.ones_like(phi, dtype=bool),
                 robot_ids=np.array([21, 33, 45]))
    own = dict(omega=np.array([2.9, -1.9, 3.9]), kappa=np.array([.5, .6, .7]),
               rho=np.array([.3, .4, .45]), heading=np.array([.2, .7, .4]),
               lateral=np.array([.05, .01, .04]))
    return track, own


class EncounterTests(unittest.TestCase):
    def test_known_radial_tangential_and_angular_impulse(self):
        track, own = example()
        k = WARMUP + LAG
        # Focal robot at x=-5, clockwise, neighbour on its right.
        t = (np.arange(len(track['time'])) - k) / FPS
        p = track['positions']
        p[:, :, 0], p[:, :, 1] = [-5., 0., 10.], 0.
        p[:, 0, 0] += 2. * np.minimum(t, 0.) - np.maximum(t, 0.)
        p[:, 0, 1] = .7 * np.maximum(t, 0.)
        track['angles'][:, 0] = -3. * t - .8 * np.maximum(t, 0.)
        track['sign'][0] = -1
        own['omega'][0], own['kappa'][0], own['rho'][0] = -4., .5, .25
        own['heading'][0], own['lateral'][0] = .1, .2
        rows = table(track, own)
        row = rows.query('robot == 21 and frame == @k and neighbour == 33').iloc[0]
        self.assertEqual(row.chi, 1)
        # v_own = (0.6, -0.2), u = (-1, 0), s_i J u = (0, 1).
        assert_allclose([row.ux, row.uy, row.closing, row.beta], [-1., 0., 2., 0.])
        assert_allclose([row.res_radial, row.res_tangential, row.res_spin], [1.6, .9, .3])

    def test_reflection_preserves_mirrored_responses(self):
        track, own = example()
        reflected = dict(track, positions=track['positions'] * [1., -1.],
                         angles=-track['angles'], sign=-track['sign'])
        obs = table(track, own)
        mirror = table(reflected, dict(own, omega=-own['omega']))
        for key in obs.columns:
            parity = -1 if key in ('sign', 'omega', 'uy', 'dy') else 1
            assert_allclose(obs[key], parity * mirror[key], atol=1e-10, err_msg=key)

    def test_rigid_motion_and_renumbering(self):
        track, own = example()
        # Positions are relative to the centre. Transform the arena and centre together.
        shift = np.array([4.3, 8.5])
        a = .74
        rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        order = np.array([2, 0, 1])
        new_ids = np.array([1, 4, 8])
        moved = dict(track, positions=(track['positions'][:, order] @ rotation.T + shift) - shift,
                     angles=track['angles'][:, order] + a, sign=track['sign'][order],
                     robot_ids=new_ids)
        keys = ['robot', 'neighbour', 'frame']
        original = table(track, own).sort_values(keys)
        other = table(moved, {key: value[order] for key, value in own.items()})
        for column in ('robot', 'neighbour'):
            other[column] = other[column].map(dict(zip(new_ids, track['robot_ids'][order])))
        other = other.sort_values(keys)
        fields = keys + ['r', 'chi', 'beta', 'closing', 'n_near', 'at_wall',
                         'res_radial', 'res_tangential', 'res_spin', 'isolated']
        assert_allclose(original[fields], other[fields], atol=1e-10)
        assert_allclose(original[['ux', 'uy']].values @ rotation.T, other[['ux', 'uy']], atol=1e-10)
        for key in ('encounter_id', 'visit', 'block'):
            # Relabelling changes arbitrary visit numbers but preserves the partition.
            assert_array_equal(original[key].values > 0, other[key].values > 0)
            self.assertEqual(len(set(zip(original[key], other[key]))), original[key].nunique())
            self.assertEqual(original[key].nunique(), other[key].nunique())

    def test_eligibility_does_not_split_a_contact(self):
        track, own = example()
        track['positions'][:, :, 0] = [-5., 0., 10.]
        track['positions'][:, :, 1] = 0.
        track['valid'][160, 1] = False
        rows = table(track, own)
        contact = rows.loc[rows.encounter_id > 0]
        self.assertEqual(contact.encounter_id.nunique(), 1)
        self.assertEqual(contact.robot.nunique(), 2)
        self.assertFalse((np.abs(contact.frame - 160) <= LAG).any())
        self.assertTrue((contact.groupby(['encounter_id', 'frame']).size() == 2).all())
        self.assertEqual(contact.frame.min(), WARMUP + LAG)
        self.assertEqual(list(count_rows(track, rows))[0]['clean'], 1)
        track['positions'][:, 0, 0] = -CONTACT * D
        self.assertTrue((table(track, own).encounter_id == -1).all())

    def test_cyclic_control_never_differences_across_the_wrap(self):
        track, own = example(1400)
        t = track['time']
        track['positions'][:, :, 0] = [-5., 0., 7.]
        track['positions'][:, :, 1] = t[:, None] * .03
        rows = table(track, own, shift=SHIFT)
        part = rows[(rows.robot == 21) & (rows.neighbour == 33)]
        self.assertTrue((np.abs(part.frame - part.neighbour_frame) >= SHIFT).all())
        self.assertEqual(part.block.nunique(), 2)
        assert_allclose(part.closing, 0., atol=1e-12)

    def test_streamed_stage_reader(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = table(*example())
            with (path / 'encounters.csv').open('w', encoding='utf-8') as out:
                _append(out, data)
            subset = read_stages(path, [3], columns=('frame', 'r', 'visit'))
            assert_allclose(subset, data[['frame', 'r', 'visit']], atol=1e-10)
            self.assertTrue(read_stages(path, [4]).empty)

    @unittest.skipUnless(all((ARCHIVES / f'Experiment_{s}.zip').is_file() for s in (1, 2, 3)),
                         'Run python -m rtj.io.sweeps to check the pinned recording archives')
    def test_all_reference_counts_before_filtering(self):
        # Rows are series 1, 2 and 3. Columns are opposite, cw-cw and ccw-ccw.
        reference = {TRAIN: [(38, 48, 29), (110, 22, 3), (47, 28, 15)],
                     RESERVE: [(69, 35, 55), (139, 64, 35), (100, 20, 89)],
                     TEST: [(1794, 844, 1042), (1908, 1319, 1104), (2153, 1035, 1041)]}
        for stages, targets in reference.items():
            for series, values in enumerate(targets, 1):
                total = np.zeros(3, dtype=int)
                for n in stages:
                    rec = load_stage(series, n)
                    counts = raw_counts(dict(positions=rec.positions,
                                             sign=np.sign(rec.angles[-1] - rec.angles[0])))
                    total += [counts[k] for k in ('opposite', 'cw_cw', 'ccw_ccw')]
                assert_array_equal(total, values)


if __name__ == '__main__':
    unittest.main()
