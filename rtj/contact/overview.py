"""Descriptive pooling by observed wall step. This output never enters verdict()."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from rtj.paths import ROOT
from .select import save


def overview(wall):
    wall = wall[wall.variant == 'primary'].copy()
    wall['group'] = np.where(wall.series <= 3, 'growth', wall.label)
    result = []
    for group, part in wall.groupby('group', sort=False):
        for qbin, x in [('all', part), *part.groupby('qbin')]:
            front = x.front.isin(['same', 'other'])
            result.append(dict(group=group, qbin=qbin, steps=len(x), records=x.label.nunique(),
                               q_min=x.q.min(), q_max=x.q.max(), mean_u=x.u.mean(),
                               mean_abs_u=x.u.abs().mean(), free=(~x.contact).sum(),
                               mean_u_free=x.loc[~x.contact, 'u'].mean(),
                               n_front=front.sum(), other_fraction=x.loc[front, 'front'].eq('other').mean(),
                               negative_fraction=(x.u < 0).mean(), positive_fraction=(x.u > 0).mean()))
    return pd.DataFrame(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT/'runs/contact/stage1')
    path = parser.parse_args().folder
    save(overview(pd.read_csv(path/'wall_steps.csv.gz')), path/'overview.csv')
