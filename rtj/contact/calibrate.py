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


def _dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+'\n')


def _grid():
    yield 'M0', 0.
    yield 'pooled', 0.
    for model, values in GRIDS.items():
        for par in values[1:]:
            yield model, par


def _validate_count(data, out):
    saved = pd.read_csv(out/'observations.csv')
    pd.testing.assert_frame_equal(saved, observations(data), check_dtype=False,
                                  rtol=1e-10, atol=1e-10)
    pd.testing.assert_frame_equal(pd.read_csv(out/'support.csv'), support(saved))


def _encode(slips):
    q = np.empty(len(slips), dtype=TRACE)
    for k, name in enumerate(q.dtype.names):
        q[name] = slips[:,k]
    return q.tobytes()


def simulate(out, *, betas=None):
    """If betas are given, do the two descriptive M3 runs, never another fit."""
    data = stages()
    _validate_count(data, out)
    extra = betas is not None
    profiles = {a: motion.fit_pool(data,held) for a,held in SPLITS.items()}
    if not extra:
        _dump(out/'profiles.json', profiles)
    for split,held in SPLITS.items():
        rows = []
        offset = 0
        pool = motion.prepare_pool(profiles[split])
        tag = 'sensitivity' if extra else 'grid'
        configs = ([('M3',betas[split],t) for t in SPEC['tau_sensitivity_s']] if extra
                   else [(model,par,SPEC['tau0_s']) for model,par in _grid()])
        with gzip.GzipFile(out/f'{tag}_{split}.bin.gz','wb',compresslevel=1,mtime=0) as trace:
            for (s,n), st in data.items():
                if s == held or n not in SPEC['calibration_n']:
                    continue
                print(tag, split, s, n, flush=True)
                for k in range(COUNT):
                    seed = [SPEC['seed'],held,s,n,k]
                    common = motion.draw(pool, st, seed, SPEC['noise'])
                    for model,par,tau in configs:
                        inputs = (motion.draw(pool,st,seed,SPEC['noise'],pooled=True)
                                  if model == 'pooled' else common)
                        params,phase,noise,_ = inputs
                        physical = 'M0' if model=='pooled' else model
                        r = rollout(st.pos[0],st.spin,st.radius,params,phase,noise,
                                    physical,par,tau,trace=physical in ('M4','M4w'))
                        rows.append(dict(split=split,series=s,n=n,k=k,model=model,param=par,
                                         tau=tau,**measure(st,r.pos,r.angle,wrapped=False),
                                         offset=offset,**r.summary()))
                        if r.n_slips:
                            trace.write(_encode(r.slips))
                            offset += r.n_slips
        save(pd.DataFrame(rows),out/f'{tag}_{split}.csv.gz')
        if extra:
            (out/f'{tag}_{split}.bin.gz').unlink()
        print('saved',split,len(rows),offset,flush=True)
