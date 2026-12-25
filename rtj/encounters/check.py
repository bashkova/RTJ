"""Independent geometric census, without observing contact outcomes or model results.

Run from the repo: python -m rtj.encounters.check ../sweeps
Provide the local inventory directory as second argument. No outcomes above N=10.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from rtj.encounters.profiles import load

D = 4.87
Z = ('inner', 'wall', 'middle')
K = ('cw+ccw', 'cw+cw', 'ccw+ccw')
COLUMNS = 'transitions linked edge pair_gap prev_1 prev_2_5 starts third_gap third isolated'.split()


def audit(st):
    # Compute the full time x ID x ID distance matrix. Select the strictly
    # upper triangular part to count an unordered pair exactly once.
    sq = np.square(st.pos[:, :, None, :] - st.pos[:, None, :, :]).sum(axis=-1)
    near = sq < (1.10 * D)**2
    visible = st.valid[1:] & st.valid[:-1]
    trans = np.triu(near[1:] & ~near[:-1] & visible[:, :, None] & visible[:, None, :], k=1)
    t, i, j = np.nonzero(trans)
    t += 1
    linked = st.links[t, i] & st.links[t, j]
    radii = np.linalg.norm(st.pos, axis=-1)
    wall = np.minimum(radii[t, i], radii[t, j]) > st.radius - D/4
    inner = np.maximum(radii[t, i], radii[t, j]) < st.radius - D
    zone = np.select((inner, wall), (0, 1), 2)
    kind = np.select((st.spin[i] != st.spin[j], st.spin[i] == -1), (0, 1), 2)
    # Before onset: exclude truncated windows. Index clipping is only
    # relevant for the truncated cases, already excluded by the edge mask.
    edge = t < 5
    past = np.maximum(0, t[:, None] - np.arange(1, 6)[None, :])
    continuity = st.links[past + 1].all(axis=1)
    u = np.arange(len(t))
    pair_gap = ~edge & ~(continuity[u, i] & continuity[u, j])
    eligible = ~(edge | pair_gap)
    prior_close = sq[past, i[:, None], j[:, None]] < (D*1.25)**2
    prev1 = eligible & prior_close[:, 0]
    prev2to5 = eligible & ~prior_close[:, 0] & prior_close[:, 1:].any(axis=1)
    starts = eligible & ~prior_close.any(axis=1)
    third_gap = starts & ~continuity.all(axis=1)
    history = np.column_stack((past, t))
    left = sq[history, i[:, None], :]
    right = sq[history, j[:, None], :]
    around = (np.minimum(left, right) < (D*1.50)**2).any(axis=1)
    around[u, i] = False
    around[u, j] = False
    third = starts & ~third_gap & around.any(axis=1)
    isolated = starts & ~(third_gap | third)
    masks = (np.ones_like(t, bool), linked, edge, pair_gap, prev1, prev2to5,
             starts, third_gap, third, isolated)
    totals = np.stack([np.bincount((zone * 3 + kind)[m], minlength=9) for m in masks], axis=-1)
    assert np.array_equal(totals[:, 0], totals[:, 2:7].sum(axis=1))
    assert np.array_equal(totals[:, 6], totals[:, 7:].sum(axis=1))
    return totals.reshape(3, 3, -1)


def verify(data, out):
    stages = load(data)[0]
    t1 = pd.read_csv(out / 'T1.csv').set_index(['series', 'n', 'zone', 'kind'])
    if len(t1) != 810 or t1.index.has_duplicates:
        raise ValueError('T1 keys')
    if t1[t1.index.get_level_values('n') > 10].known.notna().any():
        raise ValueError('Embargo on N > 10')
    rows = []
    for (s, n), st in sorted(stages.items()):
        counts = audit(st) if n > 1 else np.zeros((3, 3, len(COLUMNS)), int)
        for z, zone in enumerate(Z):
            for k, kind in enumerate(K):
                row = dict(zip(COLUMNS, counts[z, k]))
                expected = t1.loc[(s, n, zone, kind)]
                for name in ('transitions', 'starts', 'isolated'):
                    if int(expected[name]) != row[name]:
                        raise ValueError((s, n, zone, kind, name))
                if n > 1:
                    rows.append(dict(scope='train' if n <= 10 else 'counts', zone=zone, kind=kind, **row))
    census = pd.DataFrame(rows).groupby(['scope', 'zone', 'kind'])[COLUMNS].sum()
    census.to_csv(out / 'census.csv')
    print('Independent check: 810 T1 cells agree. No N>10 endpoints.')


if __name__ == '__main__':
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
