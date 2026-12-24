"""Recording-level calibration targets, shared by observations and rollouts."""
import ctypes as ct
from functools import lru_cache

import numpy as np

from rtj.collective.geometry import D
from .physics import load_library
from .steps import DT


@lru_cache(maxsize=1)
def _kernel():
    f = load_library('cal_metrics').measure_contacts

    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags=('C_CONTIGUOUS', 'ALIGNED'))

    f.argtypes = [ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_int,
                  ptr(np.float64), ptr(np.float64), ptr(np.uint8), ptr(np.uint8),
                  ptr(np.int8), ptr(np.float64)]
    f.restype = ct.c_int
    return f


def _mean(total, count):
    return float(total / count) if count else float('nan')


def measure(stage, pos, angle, *, wrapped=None):
    """Score one stage with the original point and transition masks.

    Pass stage.angle for observed headings (wrapped increments) and the
    continuous rollout angle for simulations. Set wrapped=True for a copy of
    measured headings. Positions are in cm, angles in radians, time in s.

    Contacts use valid neighbours at the endpoint of a certified focal step.
    A gap ends the episode but switching neighbours does not. A long episode
    contributes every step including its first four. P4 uses valid points,
    including t=0. The wall rotation diagnostic uses pure front types as in
    stage 1, without matching on occupancy or contact age. Its sums/counts
    can be pooled over recordings after each ID's reference is computed.
    """
    if wrapped is None:
        wrapped = angle is stage.angle
    p = np.require(pos, dtype=np.float64, requirements=['A', 'C'])
    a = np.require(angle, dtype=np.float64, requirements=['A', 'C'])
    valid = np.ascontiguousarray(stage.valid, dtype=np.uint8)
    links = np.ascontiguousarray(stage.links, dtype=np.uint8)
    signs = np.asarray(stage.spin)
    t, n = valid.shape
    if (n != stage.n or min(t, n) < 1 or max(t, n) > np.iinfo(np.int32).max
            or p.shape != (t, n, 2) or a.shape != (t, n) or links.shape != (t, n)
            or signs.shape != (n,) or not np.all((signs == 1) | (signs == -1))
            or not np.isfinite(stage.radius) or stage.radius <= .25*D):
        raise ValueError('Incompatible tracks, masks, spins or radius')
    totals = np.zeros(13)
    status = _kernel()(t, n, D, stage.radius - .25*D, DT, int(bool(wrapped)),
                       p, a, valid, links, np.ascontiguousarray(signs, dtype=np.int8), totals)
    if status:
        raise ValueError('Nonfinite coordinate on valid point or angle on certified step')
    (steps, contacts, long, episodes, long_episodes, speed, omega, points, grouped,
     same_sum, other_sum, same_count, other_count) = totals
    return dict(contact=_mean(contacts, steps), long_contact=_mean(long, steps),
                speed=_mean(speed, long), omega=_mean(omega, contacts),
                p4=_mean(grouped, points), episodes=int(episodes),
                long_episodes=int(long_episodes), valid_steps=int(steps),
                long_steps=int(long), contact_steps=int(contacts),
                r_same_sum=float(same_sum), r_other_sum=float(other_sum),
                r_same_count=int(same_count), r_other_count=int(other_count))
