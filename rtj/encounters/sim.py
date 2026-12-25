"""Replicate stage-2 M0 and M4 using individual robot profiles.

The only extra native code is an outer loop calling contact_rollout. Full
trajectories start at frame zero with the recorded poses. Conditional paths
start 1 s before an onset and use the incoming step if certified. Both return
unmasked trajectories. Use the stage's valid and links masks when applying
the common detection procedure to full simulations.
"""
import ctypes as ct
from dataclasses import dataclass
from operator import index
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from ..collective.agent_motion import DT
from ..collective.agent_physics import _ARRAY, _FLAGS, _check, _validate

_LOCK = Lock()
_KERNEL = None
_LAG = 5


@dataclass(frozen=True)
class Batch:
    """pos and angle have leading trial index, then time and robot.

    For multiple starts, the trial index is event * repeats + replicate.
    warm[event, robot] records whether the incoming AR state was observed.
    A non-ok status means no simulated trajectories for this request.
    """
    pos: np.ndarray | None = None
    angle: np.ndarray | None = None
    status: str = 'ok'
    warm: np.ndarray | None = None


def _solver():
    global _KERNEL
    with _LOCK:
        if _KERNEL is None:
            source = Path(__file__).with_suffix('.cpp')
            with TemporaryDirectory(prefix='rtj-encounters-') as directory:
                dest = Path(directory) / 'batch.so'
                subprocess.run(['g++', *_FLAGS, str(source), '-o', str(dest)], check=True)
                fn = ct.CDLL(str(dest)).encounter_rollouts
            fn.argtypes = [ct.c_int] * 4 + [ct.c_double] * 2 + [_ARRAY] * 7
            fn.restype = ct.c_int
            _KERNEL = fn
    return _KERNEL


def _double(x):
    return np.require(x, dtype=np.float64, requirements=['A', 'C'])


def _sample(stage, profiles, columns, initial, phase, warm, previous, prev_angle,
            seed, repeats, steps, mu):
    if mu is not None and not 0 <= mu <= 1:
        raise ValueError('M4 requires 0 <= mu <= 1')
    events, n = columns.shape
    repeats, steps = index(repeats), index(steps)
    _validate(stage.radius, n, steps)
    if not 0 < repeats <= np.iinfo(np.int32).max or steps < 1:
        raise ValueError('Expected positive repeats and number of steps')
    if not 0 < events <= np.iinfo(np.int32).max:
        raise ValueError('Expected at least one initial state')

    signs = np.asarray(stage.spin)
    ids = np.asarray(stage.ids)
    if signs.shape != (stage.n,) or ids.shape != (stage.n,):
        raise ValueError('Mismatched stage metadata')
    params = np.empty((stage.n, 5))
    scale = np.empty((stage.n, 3))
    for col in np.unique(columns):
        profile = profiles.get((int(stage.series), int(ids[col])))
        if profile is None:
            return Batch(status='missing_profile')
        if signs[col] not in (-1, 1) or signs[col] != profile['spin']:
            return Batch(status='spin_mismatch')
        params[col] = profile['params']
        scale[col] = [profile['sigma'], profile['sigma'], profile['sdw']]

    params, scale, signs = (_double(x[columns]) for x in (params, scale, signs))
    initial, phase = _double(initial), _double(phase)
    if (initial.shape != (events, n, 2) or phase.shape != (events, n)
            or warm.shape != (events, n)):
        raise ValueError('Mismatched initial shape')
    if not np.isfinite(initial).all() or not np.isfinite(phase).all():
        return Batch(status='invalid_start')
    if not np.isfinite(params).all() or not np.isfinite(scale).all() or (scale < 0.).any():
        raise ValueError('Invalid parameter or noise scale in profile')

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((events, repeats, steps, n, 3))
    noise *= scale[:, None, None, :, :]
    if warm.any():
        # contact_rollout always initializes v=0 and omega=mu_omega.
        # To encode measured AR history exactly, add the missing rho*v
        # (in body's forward / sign-adjusted lateral frame) and
        # phi*(omega-mu_omega) only to the first step's driving terms.
        # No dynamics, future innovation, or profile is changed.
        v = (initial - previous) / DT
        dtheta = phase - prev_angle
        w = np.arctan2(np.sin(dtheta), np.cos(dtheta)) / DT
        c, s = np.cos(phase), np.sin(phase)
        rho = params[:, :, 0]
        offset = np.stack([
            rho * (c*v[..., 0] + s*v[..., 1]),
            rho * signs * (c*v[..., 1] - s*v[..., 0]),
            params[:, :, 4] * (w - params[:, :, 3]),
        ], axis=-1)
        offset[~warm] = 0.
        if not np.isfinite(offset).all():
            return Batch(status='invalid_start')
        noise[:, :, 0] += offset[:, None]

    pos = np.empty((events * repeats, steps + 1, n, 2))
    angle = np.empty(pos.shape[:-1])
    info = _solver()(events, repeats, steps, n, stage.radius, -1. if mu is None else mu,
                     initial, signs, params, phase, noise, pos, angle)
    if info in (-5, -6):
        raise RuntimeError(f'Contact constraint error {info}')
    _check(info)
    return Batch(pos, angle, 'ok', warm)


def full(stage, profiles, seed, *, repeats=200, mu=None):
    """Full M0 (mu=None) or M4 stage with observed positions and angles."""
    if not stage.valid[0].all():
        return Batch(status='invalid_start')
    return _sample(stage, profiles, np.arange(stage.n)[None], stage.pos[:1],
                   stage.angle[:1], np.zeros((1, stage.n), bool), None, None,
                   seed, repeats, len(stage.pos)-1, mu)


def conditional_many(stage, profiles, pos, angle, b, t, i, j, seed, *,
                     repeats=200, steps=35):
    """Pair-only M0 forecasts for a batch of already-selected encounters.

    pos[B,T,N,2] and angle[B,T,N] may refer to full synthetic trajectories.
    b, t, i, j are 1-D arrays giving trial, onset grid index, and the two
    robot column indices. The forecast at output index zero starts at t-5.
    The preceding step t-6 to t-5 initializes each robot separately only
    if certified by the shared recording mask.
    """
    pos, angle = np.asarray(pos), np.asarray(angle)
    if (angle.ndim != 3 or angle.shape[1:] != (len(stage.pos), stage.n)
            or pos.shape != (*angle.shape, 2)):
        raise ValueError('Expected trajectories [batch, stage frames, robots, (xy)]')
    b, t, i, j = map(np.asarray, (b, t, i, j))
    if any(v.ndim != 1 or v.shape != t.shape or v.dtype.kind not in 'iu'
           for v in (b, t, i, j)):
        raise ValueError('Need matching 1D integer columns b, t, i and j')
    if ((b >= len(pos)).any() or (b < 0).any() or (t < _LAG).any()
            or (t >= pos.shape[1]).any() or (i == j).any()
            or (i < 0).any() or (j < 0).any()
            or (i >= stage.n).any() or (j >= stage.n).any()):
        raise ValueError('Encounter indices outside stage or self-pair')
    b = b[:, None]
    start = t.astype(np.intp)[:, None] - _LAG
    columns = np.stack((i, j), axis=1).astype(np.intp)
    if not stage.valid[start, columns].all():
        return Batch(status='invalid_start')
    prev = np.maximum(0, start - 1)
    warm = (start > 0) & stage.links[start, columns] & stage.valid[prev, columns]
    return _sample(stage, profiles, columns, pos[b, start, columns],
                   angle[b, start, columns], warm, pos[b, prev, columns],
                   angle[b, prev, columns], seed, repeats, steps, None)


def conditional(stage, profiles, t, i, j, seed, *, repeats=200, steps=35):
    """One observed start, same forecast convention as conditional_many."""
    return conditional_many(stage, profiles, stage.pos[None], stage.angle[None],
                            [0], [t], [i], [j], seed, repeats=repeats, steps=steps)
