"""Check graph sizes, crossing rates and signs against elementary examples."""
import unittest

import numpy as np

from rtj.simulation.braid import metrics


def orbit(angle):
    p = np.zeros((len(angle), 2, 2))
    p[:, 1] = 7 * np.column_stack((np.cos(angle), np.sin(angle)))
    return p


class BraidTests(unittest.TestCase):
    def test_rotation_sign_and_no_neighbours(self):
        # A complete revolution in one second exchanges order twice on every axis.
        p = orbit(np.linspace(0, 2*np.pi, 17))
        result = metrics(p, 1/16)
        self.assertEqual(result, dict(crossings_s=2., writhe_s=2.,
                                      largest_fraction=.5, components=2.))
        self.assertEqual(result, metrics(p[:, ::-1] + [10., -4.], 1/16))
        self.assertEqual(metrics(p[::-1], 1/16)["writhe_s"], -2.)
        self.assertEqual(metrics(p, 1/8)["crossings_s"], 1.)

    def test_out_and_back_cancels_writhe(self):
        s = metrics(orbit([0, np.pi/2, 0]), .5)
        self.assertEqual(s["crossings_s"], 1.)
        self.assertEqual(s["writhe_s"], 0.)

    def test_projection_ties_count_only_a_change_of_order(self):
        # One projection is perpendicular to the separation at angle pi/16.
        a = np.pi/16
        s = metrics(orbit([a, a-.1, a, a, a+.1, a]), .2)
        self.assertEqual(s["crossings_s"], 1/8)
        self.assertEqual(s["writhe_s"], 1/8)
        self.assertEqual(metrics(orbit([a+.1, a, a, a+.1]))["crossings_s"], 0.)
        self.assertEqual(metrics(orbit([a, a, a]))["crossings_s"], 0.)

    def test_components_include_isolates_but_exclude_start_frame(self):
        p = np.zeros((4, 4, 2))
        p[:, :, 0] = [[0, 1, 2, 3], [-10, -5, 0, 10], [-10, -5, 5, 10], [-10, -4, 4, 10]]
        s = metrics(p)
        self.assertEqual(s["components"], (2+2+4)/3)
        self.assertEqual(s["largest_fraction"], (3+2+1)/12)
        self.assertEqual(s["crossings_s"], 0.)
        self.assertEqual(metrics(p[:, :1])["largest_fraction"], 1.)
        p[:, 0, 0], p[:, 1, 0] = 0., 5.357
        self.assertEqual(metrics(p[:, :2])["components"], 2.)

    def test_reject_undefined_braids_and_invalid_samples(self):
        for p in (orbit([0, np.pi]), np.zeros((2, 2, 2)), orbit([0, np.nan]),
                  orbit([0]), np.zeros((3, 0, 2)), np.zeros((3, 2))):
            with self.assertRaises(ValueError):
                metrics(p)
        with self.assertRaises(ValueError):
            metrics(orbit([0, 1]), step=0)


if __name__ == "__main__":
    unittest.main()
