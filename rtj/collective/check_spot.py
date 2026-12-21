"""Small independent check of P2, P3, P4 and P10 from the frozen stage 1 protocol.

Run from repository root with python -m rtj.collective.check_spot.
"""
import csv
import math
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from rtj.io.sweeps import load_stage

D = 4.87
KEYS = [('P2', 'mean_radius'), ('P3', 'all'), ('P4', 'mean_size'),
        ('P4', 'share_ge3'), ('P10', 'all')] + [('P2', j + .5) for j in range(18)]


def recalculate(series, n):
    record = load_stage(series, n)
    per_frame = []
    for t in range(100, len(record.time), 10):
        robots = [xy for xy, prev, angle in zip(record.positions[t], record.positions[t-1], record.angles[t])
                  if math.isfinite(angle) and math.hypot(*xy) <= 18 and math.dist(xy, prev) <= .5]
        radii = [math.hypot(*xy) for xy in robots]
        graph = cdist(robots, robots) < 1.10 * D if robots else np.zeros((0, 0), bool)
        np.fill_diagonal(graph, False)
        _, labels = connected_components(graph, directed=False)
        sizes = np.bincount(labels)
        hist = np.histogram(radii, bins=np.arange(19))[0]
        per_frame.append([len(robots), math.comb(len(robots), 2), sum(radii),
                          sum(20 - r - D / 2 < D / 4 for r in radii),
                          sum(sizes**2), sum(sizes[sizes >= 3]), graph.sum() / 2, *hist])
    stats = np.asarray(per_frame, float)
    rng = np.random.default_rng(20261221 + 100 * series + n)
    samples = [stats.sum(0)]
    for _ in range(1000):
        starts = rng.integers(len(stats), size=math.ceil(len(stats)/25))
        idx = ((starts[:, None] + np.arange(25)) % len(stats)).ravel()[:len(stats)]
        samples.append(stats[idx].sum(0))
    sums = np.asarray(samples)
    vals = sums[:, 2:] / sums[:, :1]
    vals[:, 4] = sums[:, 6] / sums[:, 1]
    vals[:, 5:] /= np.pi * np.arange(1, 36, 2)
    result = np.vstack([vals[0], np.percentile(vals[1:], [2.5, 97.5], axis=0)]).T
    return dict(zip(KEYS, result)), (stats[:, :2] > 0).sum(axis=0)


def main():
    directory = Path('runs/collective/stage1')
    maximum = 0.
    for series, n in [(1, 10), (2, 20), (3, 30)]:
        expected, frames = recalculate(series, n)
        errs = []
        for csv_name in ['order_params.csv', 'curves.csv']:
            with (directory / csv_name).open(encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    if row['recording'] != f'S{series}_N{n}':
                        continue
                    key = (row['param'], float(row['x']) if 'x' in row else row['subgroup'])
                    if key not in expected:
                        continue
                    assert int(row['n_frames']) == frames[int(row['param'] == 'P10')]
                    errs.append(abs(expected.pop(key) - [float(row[k]) for k in ('value', 'lo', 'hi')]))
        assert not expected, expected
        print(series, n, len(errs), 'max absolute error (value, lo, hi):', np.max(errs, axis=0))
        maximum = max(maximum, np.max(errs))
    print('Global maximum:', maximum)
    assert maximum < 1e-6


if __name__ == '__main__':
    main()
