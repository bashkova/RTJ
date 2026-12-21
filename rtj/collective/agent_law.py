"""One-step interaction calibration inside the projected disc model.

Rows are unordered pair-anchors. An event is a consecutive run of certified
anchors at distance < 1.20 D for that pair. Nonclosing anchors do not split
events, but contribute no regression rows. Both focal velocities enter each
row with equal weight. Each event receives equal weight regardless of length.
"""
from dataclasses import dataclass

import numpy as np

from .agent_motion import mean_params
from .agent_physics import projected_steps

D = 4.87
DT = .2
GRID = np.arange(81)/20.


@dataclass
class _StageRows:
    radius: float
    pos: np.ndarray
    own: np.ndarray
    radial: np.ndarray
    observed: np.ndarray
    anchor: np.ndarray
    i: np.ndarray
    j: np.ndarray
    event: np.ndarray
    counts: np.ndarray
    chi: np.ndarray
    force: np.ndarray
    tangent: np.ndarray
    spin: np.ndarray

    def residual(self, a):
        proposal = self.own + a*self.radial
        return self.observed - projected_steps(self.pos, proposal, self.radius)

    def event_mean(self, values):
        return np.bincount(self.event, weights=values) / self.counts

    def sum_loss(self, a):
        residual = self.residual(a)
        sq = (residual*residual).sum(axis=-1)
        return self.event_mean(.5*(sq[self.anchor, self.i] + sq[self.anchor, self.j])).sum()

    def tangent_moments(self, a):
        residual = self.residual(a)
        # Reversing the focal robot reverses the local outward normal.
        directed = (self.spin[self.i, None]*residual[self.anchor, self.i]
                    - self.spin[self.j, None]*residual[self.anchor, self.j])*.5
        target = (directed*self.tangent).sum(axis=-1)
        return np.column_stack((self.chi, self.counts, self.event_mean(self.force*target),
                                self.event_mean(self.force**2)))


def _events(near, active):
    """Integer label per active row. Gaps in near end the corresponding run."""
    run_start = near & ~np.vstack((np.zeros((1,near.shape[1]),bool), near[:-1]))
    runs = np.cumsum(run_start,axis=0)
    anchor,pair = np.nonzero(active)
    keys = np.column_stack((pair,runs[anchor,pair]))
    pairs,event,counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return anchor,pair,event.ravel(),counts,pairs[:,0]


def _prepare(stage, params):
    spin = np.asarray(stage.spin, dtype=float)
    pos = np.asarray(stage.pos, dtype=float)
    link = stage.links.all(axis=1)
    good = stage.valid.all(axis=1)
    certified = link[1:-1] & link[2:] & good[:-2] & good[1:-1] & good[2:]
    t = np.flatnonzero(certified)+1
    if not t.size:
        return None
    p = pos[t]
    v = (p-pos[t-1])/DT
    ii,jj = np.triu_indices(stage.n,1)
    delta = p[:,ii]-p[:,jj]
    distance = np.linalg.norm(delta,axis=2)
    if np.any(distance <= 0):
        raise ValueError(f'Coincident centres in {stage.label}')
    u = delta/distance[...,None]
    closing = ((v[:,jj]-v[:,ii])*u).sum(axis=-1)
    force = np.maximum(0.,closing)*np.maximum(0.,1.2-distance/D)
    # Keep uncertified anchors as False so partial runs cannot bridge gaps.
    near = np.zeros((len(pos),len(ii)),bool)
    active = np.zeros_like(near)
    near[t] = distance < 1.2*D
    active[t] = near[t] & (force > 0)
    if not active.any():
        return None
    rows,pair,event,counts,event_pairs = _events(near,active)
    frames,anchor = np.unique(rows,return_inverse=True)
    idx = np.searchsorted(t,frames)
    lookup = idx[anchor]
    i,j = ii[pair],jj[pair]
    direction = u[lookup,pair]
    f = force[lookup,pair]
    tangent = np.column_stack((-direction[:,1],direction[:,0]))
    chi = spin[ii[event_pairs]] * spin[jj[event_pairs]]

    # Move all robots in a frame simultaneously, even those outside the pair.
    radial = np.zeros_like(p[idx])
    np.add.at(radial,(anchor,i),f[:,None]*direction)
    np.add.at(radial,(anchor,j),-f[:,None]*direction)
    angle = stage.angle[frames]
    e = np.stack((np.cos(angle),np.sin(angle)),axis=-1)
    perp = np.stack((-e[...,1],e[...,0]),axis=-1)
    rho,h,g = np.asarray(params)[:,:3].T
    own = rho[:,None]*v[idx] + h[:,None]*e + (spin*g)[:,None]*perp
    observed = (pos[frames+1]-pos[frames])/DT
    return _StageRows(float(stage.radius),p[idx],own,radial,observed,anchor,i,j,event,
                      counts,chi,f,tangent,spin)


def _fit_tangent(events, held, chi):
    """Whole-event bootstrap, conditional on the fitted radial coefficient."""
    rows = events[events[:,0]==chi]
    count = len(rows)
    seed = 78000 + 10*held + int(chi>0)
    if not count:
        raise ValueError(f'No training events of chirality product {chi}')
    sums = rows[:,2:].sum(axis=0)
    ids = np.random.default_rng(seed).integers(count,size=(1000,count))
    boot = rows[ids,2:].sum(axis=1)
    lo,hi = np.quantile(boot[:,0]/boot[:,1],[.025,.975])
    active = int(rows[:,1].sum())
    return dict(b=float(sums[0]/sums[1]),lo=float(lo),hi=float(hi),n_events=count,
                n_rows=active,n_focal_rows=2*active,seed=seed)


def calibrate(stages, held, pool):
    """Fit on two training series at sizes 2..10, using a fixed own-motion pool."""
    if held not in (1,2,3):
        raise ValueError('Invalid held series')
    if any(src['series'] not in {1,2,3}-{held} or not 1 <= src['n'] <= 5 for src in pool):
        raise ValueError('Own-motion pool contains a non-training record')
    samples = []
    provenance = {}
    for series in (1,2,3):
        if series == held:
            continue
        for n in range(2,11):
            stage = stages[series,n]
            if (stage.series,stage.n) != (series,n):
                raise ValueError('Training key does not match recording')
            data = _prepare(stage,mean_params(pool,stage))
            provenance[stage.label] = dict(n_events=0,n_rows=0,n_frames=0)
            if data is not None:
                samples.append(data)
                provenance[stage.label] = dict(n_events=len(data.counts),n_rows=len(data.force),
                                               n_frames=len(data.pos))
    if not samples:
        raise ValueError('No approaching pairs in training stages')
    n_events = sum(len(d.counts) for d in samples)
    n_rows = sum(len(d.force) for d in samples)
    losses = [dict(a=float(a),loss=float(sum(d.sum_loss(a) for d in samples)/n_events))
              for a in GRID]
    if not all(np.isfinite(row['loss']) for row in losses):
        raise ArithmeticError('Non-finite one-step prediction loss')
    best = min(losses,key=lambda row:(row['loss'],row['a']))
    events = np.vstack([d.tangent_moments(best['a']) for d in samples])
    result = dict(a=best['a'],loss=best['loss'],loss_m0=losses[0]['loss'],
                  n_events=n_events,n_rows=n_rows,n_focal_rows=2*n_rows,
                  same=_fit_tangent(events,held,1),diff=_fit_tangent(events,held,-1),
                  train=provenance)
    return result, losses
