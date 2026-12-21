"""Protocol invariants independent of any tracked experiment."""
import hashlib
import json

import numpy as np
import pandas as pd
from rtj.collective.stage1 import FROZEN, SHA
from rtj.collective.decision import assess
from rtj.collective.tracks import sample, block_weights


def test_protocol_and_block_multiplicities():
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == SHA
    w = block_weights(276, 11)
    assert w.shape == (1000, 276)
    assert (w.sum(1) == 276).all()
    assert (w == block_weights(276, 11)).all()
    assert (block_weights(25, 4) == 1).all()


def test_gap_between_grid_samples_and_chirality():
    for fps in (50, 25):
        x = np.zeros((3*fps, 2, 2))
        t = np.arange(len(x))/fps
        theta = np.remainder(t[:, None] * np.array([3., -4.]), 2*np.pi)
        x[2*fps+2, 0, 1] = 2.
        pos, valid, spin, links, meta = sample([5, 6], x, theta, fps, 2, 17.565)
        assert np.all(valid) and len(pos) == 5
        assert np.array_equal(spin, [1,-1])
        np.testing.assert_allclose([r["omega_rad_s"] for r in meta], [3,-4])
        assert not links[1, 0] and links[1, 1] and np.all(links[2:])
        assert np.isclose(meta[0]["rejected_fraction"],2/fps)


def test_same_N_and_three_series_strict_criterion(tmp_path):
    proto = json.loads(FROZEN.read_bytes())
    rows = [dict(series=s, N=n, param="P4", subgroup="mean_size", value=n,
                 lo=n-.1, hi=n+.1, null_lo=0., null_hi=n-.1)
            for s in (1, 2, 3) for n in (2, 3, 4)]
    for i in [0, 3, 7]:
        rows[i]["null_hi"] = 1.
    def check():
        assess(pd.DataFrame(rows), pd.DataFrame({"N":[2,3,4]}), proto, tmp_path)
        return len(pd.read_csv(tmp_path/"candidate_targets.csv"))
    assert check() == 0
    rows[6]["null_hi"] = 1.
    assert check() == 1
    assert pd.read_csv(tmp_path/"trends.csv").K1.iloc[0]
