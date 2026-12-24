"""Simulate M0, M3, M4 and M4w in a disc, with input innovations shared across models."""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from ..collective.agent_physics import _ARRAY, _FLAGS, _array, _check, _validate


_MODELS = {'M0': 0, 'M3': 1, 'M4': 2, 'M4w': 3}
_LOCK = Lock()
_LIBRARIES = {}
_KERNEL = None


def load_library(name):
    """Compile the selected C++17 kernel once per process."""
    if name not in ('physics', 'cal_metrics'):
        raise ValueError('Unknown contact module')
    with _LOCK:
        if name not in _LIBRARIES:
            source = Path(__file__).with_name(name + '.cpp')
            with TemporaryDirectory(prefix='rtj-contact-') as folder:
                target = Path(folder) / (name + '.so')
                subprocess.run(['g++', *_FLAGS, str(source), '-o', str(target)], check=True)
                _LIBRARIES[name] = ct.CDLL(str(target))
        return _LIBRARIES[name]


def _solver():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    lib = load_library('physics')
    with _LOCK:
        if _KERNEL is None:
            function = lib.contact_rollout
            function.argtypes = (
                [ct.c_int, ct.c_int, ct.c_double] + 5 * [_ARRAY]
                + [ct.c_int, ct.c_double, ct.c_double] + 4 * [_ARRAY]
                + [ct.c_longlong, _ARRAY]
            )
            function.restype = ct.c_int
            _KERNEL = function
    return _KERNEL


@dataclass(frozen=True)
class Result:
    """The angular rate is averaged over each 0.2 s step. Angles are unwrapped."""

    pos: np.ndarray
    angle: np.ndarray
    omega: np.ndarray
    peak: int
    n_slips: int
    max_error: float
    min_before: float
    max_before: float
    ssq_before: float
    min_after: float
    max_after: float
    ssq_after: float
    slips: np.ndarray | None

    def summary(self):
        """Projection sweeps and slip diagnostics, excluding raw arrays.

        Slip and max_error are in cm/s. ssq denotes a sum of squares in
        (cm/s)^2. Minima and maxima are NaN if no friction constraints arose.
        """
        return {key: value for key, value in vars(self).items()
                if key not in ('pos', 'angle', 'omega', 'slips')}


def rollout(initial, spin, radius, params, phase, noise, model='M0', value=0., tau0=1.,
            *, trace=False, trace_hint=0):
    """Run a trajectory using the accepted M0 step and projection.

    Coordinates are in cm, time in seconds and angles in radians (+CCW).
    radius is the accessible radius for disc centres. Each row of params is
    (rho, h, g, signed mean omega, phi). The innovations in noise[T,N,3]
    follow the same convention as collective.agent_physics.rollout.
    value is beta for M3 or mu for M4/M4w. tau0 only affects M3.

    pos[T+1,N,2] includes the projected start. angle[T+1,N] includes phase.
    omega[T,N] is the angular displacement divided by 0.2 s. The next AR
    update uses the final substep rate. For M4/M4w, trace=True returns all
    friction rows as slips[:, (substep, i, j, s_before, s_after)]. Counting
    starts at zero and j=-1 labels the wall. Both slips refer to the same
    geometry, immediately before and after the simultaneous correction,
    before projecting positions. max_error = max |s_after - (1-mu) s_before|.
    """
    if model not in _MODELS:
        raise ValueError(f'Expected one of {tuple(_MODELS)}')
    if not 0. <= value <= 1. or (model == 'M0' and value != 0.):
        raise ValueError('Expected beta or mu in [0,1], zero for M0')
    if not np.isfinite(tau0) or tau0 <= 0.:
        raise ValueError('Expected a positive finite tau0')
    initial = _array(initial, (None, 2))
    n = len(initial)
    signs = _array(spin, (n,))
    if not (np.abs(signs) == 1).all():
        raise ValueError('Expected spin in {-1,1}')
    motion = _array(params, (n, 5))
    phase = _array(phase, (n,))
    eps = _array(noise, (None, n, 3))
    steps = len(eps)
    _validate(radius, n, steps)
    pos = np.empty((steps + 1, n, 2))
    angle = np.empty((steps + 1, n))
    omega = np.empty((steps, n))
    stats = np.empty(8)
    kernel = _solver()

    def run(rows):
        info = kernel(steps, n, radius, initial, signs, motion, phase, eps,
                      _MODELS[model], value, tau0, pos, angle, omega, stats, len(rows), rows)
        if info == -5:
            raise RuntimeError('Invalid physical contact configuration')
        if info == -6:
            raise RuntimeError('Slip residual exceeds solver tolerance')
        _check(info)
        return info

    # Optional initial capacity avoids a second pass for long dense rollouts.
    # An underestimate is harmless. The kernel always counts all events.
    if not isinstance(trace_hint,int) or trace_hint < 0:
        raise ValueError('Trace capacity must be a nonnegative integer')
    rows = np.empty((trace_hint if trace else 0, 5))
    peak = run(rows)
    count = int(stats[0])
    if trace and count>len(rows):
        rows = np.empty((count, 5))
        if run(rows) != peak or stats[0] != count:
            raise RuntimeError('Non-reproducible contact trace')
    return Result(pos, angle, omega, peak, count, *stats[1:].tolist(), rows[:count] if trace else None)
