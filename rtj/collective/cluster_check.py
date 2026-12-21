"""Post hoc scale check for the P4 finding. No dependency from assess()."""
import numpy as np
import pandas as pd
from .geometry import _frames, _cluster_totals
from .null_model import rsa


def check(values):
    """Use only the original RSA draws and retain the original masks in the data.

    The surrogate assumes independent snapshots or independent 5 s blocks.
    Neither surrogate is intended as a hypothesis about physical motion.
    """
    output = []
    rng = np.random.default_rng(20261222)
    for n, rows in values[(values.param == "P4") &
                           (values.subgroup == "share_ge3")].groupby("N"):
        pos, _ = rsa(int(n), 17.565, 4.87, 422+int(n))
        if pos is None:
            continue
        valid = np.ones(pos.shape[:2], dtype=bool)
        i,j,_,_,_,contacts = _frames(pos, valid)
        _, large = _cluster_totals(valid, contacts, i, j)
        frac = large/n
        for length, records in rows.groupby("n_frames"):
            for name, count in (("configuration", 1), ("5s_blocks", int(np.ceil(length/25))),
                                ("grid_frames", int(length))):
                dist = frac if count == 1 else rng.choice(frac, size=(10000, count)).mean(1)
                lo, hi = np.quantile(dist, [.025,.975])
                for row in records.itertuples():
                    output.append(dict(series=row.series, N=n, unit=name, draws_per_mean=count,
                                       positive_configs=int(np.count_nonzero(frac)),
                                       null_mean=frac.mean(), null_lo=lo, null_hi=hi,
                                       observation=row.value, obs_lo=row.lo, obs_hi=row.hi,
                                       above=int(row.lo > hi), below=int(row.hi < lo)))
    return pd.DataFrame(output)
