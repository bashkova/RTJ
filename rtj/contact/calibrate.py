"""Internal PWM 20 calibration. This module has no external data input."""
import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.io.sweeps import ARCHIVES
from rtj.paths import ROOT
from . import motion
from .cal_metrics import measure
from .physics import rollout
from .select import save

DOC = ROOT / 'docs/contact/stage2'
SPEC = json.loads((DOC / 'protocol.json').read_text())
COUNT = SPEC['replicates']
SPLITS = SPEC['held']
TARGETS = SPEC['targets']
GRIDS = SPEC['grids']
TRACE = np.dtype([('substep','<i4'),('i','i1'),('j','i1'),('before','<f8'),('after','<f8')])


def stages():
    return motion.load_growth(ARCHIVES, max_n=max(SPEC['calibration_n']))


def observations(data):
    return pd.DataFrame([dict(series=s, n=n, **measure(x, x.pos, x.angle))
                         for (s,n),x in data.items() if n in SPEC['calibration_n']])


def support(obs):
    rows = []
    for split, held in SPLITS.items():
        x = obs[obs.series != held]
        counts = x.groupby('series').long_episodes.sum()
        rows.append(dict(split=split, held=held, train='|'.join(map(str,counts.index)),
                         long_episodes=counts.sum(), min_series=counts.min(),
                         without_long=(x.long_episodes==0).sum(),
                         weak=bool(counts.sum()<SPEC['weak_below_per_split'] or
                                   counts.min()<SPEC['weak_below_per_series'])))
    return pd.DataFrame(rows)


def count(out):
    out.mkdir(parents=True, exist_ok=False)
    obs = observations(stages())
    save(obs, out/'observations.csv')
    save(support(obs), out/'support.csv')
    print(obs.groupby('series')[['episodes','long_episodes','contact_steps','long_steps']].sum())
    print(support(obs).to_string(index=False))
