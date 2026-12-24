"""Recompute the three registered observations using stage 1 and independent aggregation.

Run with PYTHONPATH set to the repo root, after the freeze. No simulations are run.
python -B obs_replay.py OUTPUT_CSV [--compare PATH_TO_OBSERVED_CSV]
"""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

from rtj.io import swarm
from rtj.collective.geometry import _frames, _cluster_totals
from rtj.contact.steps import extract


CHECKSUMS = {
    'N30_PWM10_D41':'cf783a988474cbb85191c6f622af5770470c426926dadaf253f3790aaccbc885',
    'N40_PWM10_D40':'713545cceed56a2feca274bf5a9d82e1fcbaa8c9e14a25b1af413759224009d0',
    'N40_PWM10_D41':'42dbf4ab302dc60325898c104e4da96f6c81f4729d87184988cb40784f853607',
}
D = 4.87


def measure(path):
    meta = swarm.swarm_meta(path)
    label = meta['tag']
    if sha256(Path(path).read_bytes()).hexdigest() != CHECKSUMS[label]:
        raise ValueError(f'Unexpected file {path}')
    seconds, x, y, angle, ids = swarm.load_swarm(path)
    n = len(ids)
    cut = 1250
    assert seconds[cut] == 50 and n == meta['n']
    radius = (meta['arena_cm']-D)/2
    limit = meta['arena_cm']/2-2
    ox,oy,scale = swarm.arena_envelope(x[:cut],y[:cut])
    pos = np.stack([x-ox,oy-y],axis=-1)*radius/scale
    # Stage 1 extraction handles pure/mixed front types and contact age.
    # Grouping by label is unnecessary because each recording is handled separately.
    frame, audit = extract((ids,pos,-angle,25,50.,radius), 1, limit)
    mean_speed = frame.groupby('spin').u.mean()
    cw,ccw = mean_speed.loc[-1],mean_speed.loc[1]
    # Rebuild C directly, without calling the stage 2 metric or optimizer.
    clean = frame[frame.front.isin(['same','other']) & frame.age.notna()]
    cells = []
    for _,g in clean.groupby(['qbin','agebin']):
        a = g.u[g.front=='other']
        b = g.u[g.front=='same']
        w = min(len(a),len(b))
        if w>=10:
            cells.append((w, a.mean()-b.mean()))
    c = sum(w*d for w,d in cells)/sum(w for w,d in cells) if cells else np.nan
    # Rebuild the visibility and link masks on the native video clock.
    p = pos[cut:]
    good = np.isfinite(angle[cut:]) & np.isfinite(p).all(axis=2)
    good &= np.hypot(p[:,:,0],p[:,:,1])<=limit
    good[1:] &= (np.diff(p,axis=0)**2).sum(axis=2)<=.25
    sampled = good[::5]
    chain = np.lib.stride_tricks.sliding_window_view(good,6,axis=0)[::5].all(axis=-1)
    wall = np.hypot(p[::5,:,0],p[::5,:,1]) > radius-D/4
    assert (chain & wall[1:]).sum()==len(frame)
    q = n * (sampled[1:] & wall[1:]).sum() / sampled[1:].sum() * D / (2*np.pi*radius)
    i,j,_,_,_,edges = _frames(p[::5],sampled)
    grouped = _cluster_totals(sampled,edges,i,j)[1]
    spins = np.fromstring(audit['spins'],dtype=int,sep='|')
    assert len(spins)==n
    return dict(label=label,n=n,n_cw=int((spins==-1).sum()),n_ccw=int((spins==1).sum()),
                valid=int(sampled.sum()),links=int(chain.sum()),U_cw=cw,U_ccw=ccw,
                q=q,C=c,p4=grouped.sum()/sampled.sum(),m=.5*(cw+ccw),C_cells=len(cells),
                C_weight=sum(w for w,d in cells),wall_cw=int((frame.spin==-1).sum()),
                wall_ccw=int((frame.spin==1).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--compare',type=Path)
    args = parser.parse_args()
    files = {swarm.swarm_meta(f)['tag']:f for f in swarm.swarm_files() if swarm.swarm_meta(f)['pwm']==10}
    if set(files) != set(CHECKSUMS):
        raise SystemExit('Not all three assays available')
    obs = pd.DataFrame([measure(files[label]) for label in CHECKSUMS])
    obs.to_csv(args.output, index=False, float_format='%.17g')
    print(obs.to_string(index=False))
    if args.compare:
        ref = pd.read_csv(args.compare, float_precision='round_trip').set_index('label')
        assert len(ref)==len(obs)
        calc = obs.set_index('label')
        ref = ref.loc[calc.index]
        columns = 'n n_cw n_ccw valid links U_cw U_ccw q C p4 m'.split()
        d = (calc[columns]-ref[columns]).abs()
        np.testing.assert_allclose(calc[columns],ref[columns],rtol=0,atol=1.e-11,equal_nan=True)
        print('Max absolute difference:',d.max().max())
