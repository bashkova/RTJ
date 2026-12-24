"""Look up the two endpoints of each blind video task on the PWM 20 stage clock.

Frame 0 is the first archived frame of the given (series, n), before trimming.
To seek in the continuous MP4, first synchronise that frame with the video,
then add t0_stage_s and t1_stage_s to its timestamp. Each stage clock restarts
at zero. The archive provides no offset in the MP4.
"""
import argparse
from io import BytesIO
from pathlib import Path
import pickle
from zipfile import ZipFile

import numpy as np
import pandas as pd

from rtj.io.sweeps import ARCHIVES, verify


_COLUMNS = ['task_id', 'series', 'n', 'frame0', 'frame1', 'id']


def _clocks(folder, series, sizes):
    raw = (folder / f'Experiment_{series}.zip').read_bytes()
    verify(raw, series)
    video = f'[N=[1,30]_PWM_20_ccw_cw_D_40cm_exp_{series}].MP4'
    with ZipFile(BytesIO(raw)) as archive:
        for n in sizes:
            name = f'Experiment_{series}/time_N={n}_{video}.pickle'
            t = np.asarray(pickle.loads(archive.read(name)), dtype=float)
            if (t.ndim != 1 or not t.size or not np.isfinite(t).all() or t[0] != 0
                    or not np.allclose(np.diff(t), .02, rtol=0, atol=1e-10)):
                raise ValueError(f'Unexpected stage clock in {name}')
            yield n, video, t


def locate(blind, folder=ARCHIVES):
    """Return a separate index in task order using only identifiers and time_N."""
    rows = blind[_COLUMNS].copy().reset_index(drop=True)
    if (len(rows) != 200 or set(rows.task_id) != {f'W{k:03d}' for k in range(1, 201)}
            or rows.duplicated(_COLUMNS[1:]).any()):
        raise ValueError('Expected 200 distinct blind video tasks')
    for column in _COLUMNS[1:]:
        values = pd.to_numeric(rows[column], errors='raise')
        if not np.isfinite(values).all() or (values % 1 != 0).any():
            raise ValueError(f'Invalid integer in {column}')
        rows[column] = values.astype(int)
    if (not rows.series.isin([1, 2, 3]).all() or not rows.n.between(20, 30).all()
            or (rows.frame0 < 0).any() or not (rows.frame1 - rows.frame0).eq(10).all()):
        raise ValueError('Expected 10-frame PWM 20 steps in series 1–3, N=20–30')
    rows['source_video'] = ''
    rows[['t0_stage_s', 't1_stage_s']] = np.nan
    for series, group in rows.groupby('series'):
        for n, video, t in _clocks(Path(folder), series, group.n.unique()):
            idx = group.index[group.n == n]
            frames = rows.loc[idx, ['frame0', 'frame1']].to_numpy()
            if frames.max() >= len(t):
                raise ValueError(f'Frame outside S{series} N={n}')
            rows.loc[idx, 'source_video'] = video
            rows.loc[idx, ['t0_stage_s', 't1_stage_s']] = t[frames]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ARCHIVES)
    args = parser.parse_args()
    if args.sample.resolve() == args.out.resolve():
        parser.error('Choose an output path distinct from the blind sample')
    rows = locate(pd.read_csv(args.sample, usecols=_COLUMNS), args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False, float_format='%.2f')


if __name__ == '__main__':
    main()
