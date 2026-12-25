import numpy as np
from rtj.encounters.detect import BASE, D, FIELDS, scan


def hit(near=1.5, third=None, count=False, gap=None, wall=False):
    pos = np.zeros((1, 41, 2 if third is None else 3, 2))
    pos[0, :, :2, 0] = [-3.6, 3.6]
    pos[0, 4, :2, 0] = [-near*D/2, near*D/2]
    pos[0, 5:7, :2, 0] = [-2.5, 2.5]
    pos[0, 8:, :2, 0] = [-4., 4.]
    if third is not None:
        pos[0, :, 2, 1] = 15.
        pos[0, third, 2, 1] = 5.
    if wall:
        pos[0, :, :, 1] = 16.8
        pos[0, 5:, :2, 0] = [-2.5, 2.5]
    a = np.zeros(pos.shape[:-1])
    a[:, :5] = 2*np.pi - .1
    links = valid = np.ones(a.shape[1:], bool)
    if gap:
        links = links.copy()
        links[gap, 0] = False
    rows = scan(pos, a, valid, links, *BASE, .02, count, np.empty(0, np.int64))
    return dict(zip(FIELDS, rows[0]))


def test_strict_onset_and_confirmed_exit():
    x = hit()
    assert x['why'] == 5 and x['t'] == 5 and x['exit_t'] == 7
    assert x['duration'] == .4 and x['known'] == 1
    assert abs(x['w1'] - .1) < 1e-10
    assert hit(near=1.2)['why'] == 2
    assert hit(near=1.25)['why'] == 5


def test_isolation_and_gaps():
    assert hit(third=3)['why'] == 4
    assert hit(gap=4)['why'] == 1
    assert hit(gap=6)['stop'] == 2
    assert hit(third=6)['stop'] == 1
    assert hit(third=7)['stop'] == 0
    assert hit(third=7)['after_third'] == 1


def test_embargo_and_stall():
    x = hit(count=True)
    assert x['why'] == 5 and x['stop'] == 5 and np.isnan(x['dv1'])
    x = hit(wall=True)
    assert x['side'] == 4 and x['stop'] == 4 and x['known'] == 1
    assert x['fate'] == 2 and np.isnan(x['duration']) and x['lower_s'] == 5
