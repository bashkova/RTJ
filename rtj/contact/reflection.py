"""Audit y, heading -> -y, -heading for the 45 PWM 20 growth recordings.

Run from the root of the local contact-stage1 checkout with verified sweeps:
    python -m rtj.contact.reflection --out /path/to/reflection.csv
Checks the two generated samples against the registered hashes in memory.
No individual reference angles, assignment keys, or group labels are exported.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.collective.tracks import records
from rtj.contact.manual import sample
from rtj.contact.select import META, SEED
from rtj.contact.steps import extract
from rtj.io.sweeps import ARCHIVES


def compare(rec, series):
    ids, pos, angle, fps, drop, radius = rec
    flip = (ids, pos * np.array([1., -1.]), -angle, fps, drop, radius)
    a, qa = extract(rec, series, 18.)
    b, qb = extract(flip, series, 18.)
    minus = ['spin', 'omega']
    same = [c for c in a.columns if c not in minus]
    pd.testing.assert_frame_equal(a[same], b[same], check_exact=True)
    pd.testing.assert_frame_equal(a[minus], -b[minus], check_exact=True)
    spins = [np.fromstring(q.pop('spins'), sep='|', dtype=int) for q in (qa, qb)]
    np.testing.assert_array_equal(spins[0], -spins[1])
    pd.testing.assert_series_equal(pd.Series(qa), pd.Series(qb), check_exact=True)

    def peak(x):
        return x.abs().max(skipna=True) if x.notna().any() else np.nan

    front = ['front_id', 'front', 'front_ids']
    checks = dict(series=series, n=len(ids), rows=len(a),
                  n_contacts=int(a.contact.sum()), n_front=int(a.front.ne('none').sum()),
                  n_finite_r=int(np.isfinite(a.r_omega).sum()),
                  same_ids_steps_frames=a[['id','step','frame0','frame1']].equals(
                      b[['id','step','frame0','frame1']]),
                  same_front=a[front].equals(b[front]), same_age=a.age.equals(b.age),
                  same_q=a.q.equals(b.q), same_u=a.u.equals(b.u),
                  same_r=a.r_omega.equals(b.r_omega), spin_reversed=a.spin.equals(-b.spin),
                  omega_reversed=a.omega.equals(-b.omega),
                  max_abs_du=peak(a.u-b.u), max_abs_dq=peak(a.q-b.q),
                  max_abs_dage=peak(a.age-b.age), max_abs_dr=peak(a.r_omega-b.r_omega),
                  max_abs_omega_sum=peak(a.omega+b.omega))
    return a, b, checks


def audit(out):
    original, reflected, rows = [], [], []
    for s in (1, 2, 3):
        for rec in records(ARCHIVES, s):
            if 16 <= len(rec[0]) <= 30:
                a, b, check = compare(rec, s)
                original.append(a)
                reflected.append(b)
                rows.append(check)
    if [(r['series'], r['n']) for r in rows] != [(s,n) for s in (1,2,3) for n in range(16,31)]:
        raise ValueError('Growth recording set incomplete')
    first = sample(pd.concat(original, ignore_index=True), SEED)
    second = sample(pd.concat(reflected, ignore_index=True), SEED)
    registered = {name: digest for digest, name in
                  (x.split() for x in (META/'sample.sha256').read_text().splitlines())}
    for name, a, b in zip(('RTJ_blind_200.csv', 'private_key.csv'), first, second):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        for t in (a, b):
            data = t.to_csv(index=False, float_format='%.12g', lineterminator='\n').encode()
            if len(t) != 200 or sha256(data).hexdigest() != registered[name]:
                raise ValueError(f'Sample changed: {name}')
        print(f'{name}: all 200 assignments identical to registered SHA-256 before and after reflection')
    counts = first[0].groupby(['series', 'n']).size()
    for r in rows:
        r['registered_tasks_matched'] = int(counts.get((r['series'], r['n']), 0))
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False, lineterminator='\n')
    print(table.groupby('series')[['rows','n_contacts','n_front','n_finite_r',
                                   'registered_tasks_matched']].sum().to_string())
    print('Max errors:', table.filter(regex='^max_').max().to_dict())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).with_suffix('.csv'))
    audit(parser.parse_args().out)
