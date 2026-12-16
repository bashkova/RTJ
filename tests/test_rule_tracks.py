import unittest

import numpy as np

from rtj.io.recording import Recording
from rtj.local.spin import Recording as LegacyRecording
from rtj.rule.tracks import prepare, split_manifest


class TrackTests(unittest.TestCase):
    def test_whole_series(self):
        for name, split in split_manifest().items():
            held = {'A': 3, 'B': 2, 'C': 1}[name]
            self.assertEqual(split['test_small'], [[held, n] for n in (2, 3, 4, 5)])
            self.assertEqual(split['test_scale'], [[held, n] for n in (10, 20, 30)])
            self.assertEqual(split['train'], [[s, n] for s in (1, 2, 3)
                             if s != held for n in (2, 3, 4, 5)])
            self.assertEqual(split['reserve'], [[s, n] for s in (1, 2, 3) for n in (6, 8)])
            keys = [tuple(x) for parts in split.values() for x in parts]
            self.assertEqual(len(keys), len(set(keys)))

    def test_flags_and_signs(self):
        self.assertIs(Recording, LegacyRecording)
        time = np.arange(6)/50
        pos = np.zeros((6, 2, 2))
        pos[:, 0, 0] = [0, .5, .5, 1.1, 1.1, 1.1]
        pos[:, 1, 0] = [17.9, 18., 18.1, 18., 17.9, 17.8]
        rec = Recording(time, pos+7, np.outer(time, [-.5, 3]), [1, 2], (7, 7), 20, "toy")
        arr, summary, robots = prepare(rec, 1)
        self.assertEqual((summary['jumps'], summary['outside'], summary['invalid']), (1, 1, 2))
        self.assertEqual([x['sign'] for x in robots], [-1, 1])
        np.testing.assert_allclose([x['omega'] for x in robots], [-.5, 3])
        np.testing.assert_allclose(arr['positions'], pos)

    def test_reject_25hz(self):
        t = np.arange(6)/25
        rec = Recording(t, np.zeros((6, 1, 2)), t[:, None], [1], (0, 0), 20, 'slow')
        with self.assertRaisesRegex(ValueError, '50 Hz'):
            prepare(rec, 1)
