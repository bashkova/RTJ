"""Rigid-disc integration for the stage 3 rollouts and the calibration step.

Compile the adjacent source in a process-private temporary directory. ctypes
releases the GIL during integration. There is no shared mutable solver state.
"""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np


_LIBRARIES = {}
_LOCK = Lock()
_FLAGS = ('-O3', '-std=c++17', '-shared', '-fPIC', '-ffp-contract=off', '-fno-math-errno')


def load_library(name):
    """Compile and load one of the packaged C++17 kernels on Linux."""
    if name not in ('agent_physics', 'agent_metrics'):
        raise ValueError('Unknown native module')
    with _LOCK:
        if name not in _LIBRARIES:
            src = Path(__file__).with_name(name+'.cpp')
            key = sha256(src.read_bytes()).hexdigest()[:16]
            with TemporaryDirectory(prefix='rtj-'+key+'-') as folder:
                target = Path(folder)/(name+'-'+key+'.so')
                subprocess.run(['g++', *_FLAGS, str(src), '-o', str(target)], check=True)
                _LIBRARIES[name] = ct.CDLL(str(target))
        return _LIBRARIES[name]


_DOUBLE = ct.c_double
_INT = ct.c_int
_ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS','ALIGNED'))
_KERNEL = None


def _solver():
    global _KERNEL
    if _KERNEL is None:
        lib = load_library('agent_physics')
        with _LOCK:
            if _KERNEL is None:
                lib.projected_steps.argtypes = [_INT,_INT,_DOUBLE,_ARRAY,_ARRAY,_ARRAY]
                lib.rollout.argtypes = [_INT,_INT,_DOUBLE]+5*[_ARRAY]+3*[_DOUBLE]+[_INT,_ARRAY]
                lib.projected_steps.restype = lib.rollout.restype = _INT
                _KERNEL = lib
    return _KERNEL


def _array(values, shape):
    a = np.require(values, dtype=np.float64, requirements=['A','C'])
    if a.ndim != len(shape) or any(m != n for m,n in zip(a.shape, shape) if n is not None):
        raise ValueError(f'Expected shape {shape}, got {a.shape}')
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite numerical input')
    return a


def _validate(radius, n, steps):
    if not 1 <= n <= 64 or steps > np.iinfo(np.int32).max:
        raise ValueError('Expected 1..64 discs and at most INT_MAX steps')
    if not np.isfinite(radius) or radius <= 0.:
        raise ValueError('Invalid centre-accessible radius')


def _check(info):
    if info < 0:
        msg = {-1:'contact solver exceeded 50,000 sweeps',
               -2:'coincident centres', -3:'nonfinite integration state',
               -4:'invalid disc count'}
        raise RuntimeError(msg.get(info, 'unknown native solver error'))


def projected_steps(pos, proposed, radius):
    """Realized velocities after projecting starts and ten steps of 0.02 s."""
    pos = _array(pos, (None,None,2))
    velocity = _array(proposed, pos.shape)
    m,n,_ = pos.shape
    _validate(radius, n, m)
    out = np.empty_like(pos)
    _check(_solver().projected_steps(m,n,radius,pos,velocity,out))
    return out


def rollout(initial, spin, radius, params, phase, noise, a, b_same, b_diff, gate=False):
    """Return positions [time, ID, xy] including projected start, and peak sweeps.

    params[i] = rho, h, g, signed mean angular rate, angular AR coefficient.
    noise[t,i] = forward, spin-adjusted lateral and angular innovations.
    gate=True applies the wall alone, including at the initial sample.
    """
    initial = _array(initial, (None,2))
    n = len(initial)
    signs = _array(spin,(n,))
    model = _array(params,(n,5))
    angle = _array(phase,(n,))
    eps = _array(noise,(None,n,3))
    _validate(radius, n, len(eps))
    if not (np.abs(signs)==1).all() or not np.isfinite([a,b_same,b_diff]).all():
        raise ValueError('Expected spin in {-1,1} and finite interaction coefficients')
    out = np.empty((len(eps)+1,n,2),dtype=np.float64)
    peak = _solver().rollout(len(eps),n,radius,initial,signs,model,angle,eps,
                             a,b_same,b_diff,int(bool(gate)),out)
    _check(peak)
    return out,peak
