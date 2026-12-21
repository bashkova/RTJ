"""Stage 3 observables for measured and simulated tracks on the same grid."""
import ctypes as ct
from functools import lru_cache

import numpy as np

from .agent_physics import load_library
from .dynamics import dynamics
from .geometry import D


_GATE_KEYS = {'p2': ('P2', 'mean_radius'), 'msd5': ('P11', 'lag_5s'),
              'msd20': ('P11', 'lag_20s'), 'p13': ('P13', 'all'),
              'p14_mean': ('P14', 'mean_radius'), 'p14_var': ('P14', 'variance')}


@lru_cache(maxsize=1)
def _kernel():
    func = load_library('agent_metrics').score_tracks

    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags=('C_CONTIGUOUS', 'ALIGNED'))

    func.argtypes = [ct.c_int, ct.c_int, ct.c_double, ct.c_double, ct.c_double,
                     ptr(np.float64), ptr(np.uint8), ptr(np.uint8), ptr(np.int8),
                     ptr(np.float64)]
    func.restype = ct.c_int
    return func


def _positions(stage, pos):
    p = np.require(pos, dtype=np.float64, requirements=['A', 'C'])
    t, n = stage.valid.shape
    if (p.shape != (t, n, 2) or n != stage.n or not 1 <= n <= 64
            or not 1 <= t <= np.iinfo(np.int32).max or stage.links.shape != (t, n)
            or stage.spin.shape != (n,) or not np.all(np.abs(stage.spin) == 1)
            or not np.isfinite(stage.radius) or stage.radius <= .25*D):
        raise ValueError('Incompatible stage, masks or tracks')
    return p


def gate_metrics(stage, pos):
    """Use the original dynamics implementation with no bootstrap replicates."""
    p = _positions(stage, pos)
    valid = np.asarray(stage.valid, dtype=bool)
    radii = np.round(np.linalg.norm(p, axis=-1), 12)[valid]
    rows, _ = dynamics(p, valid, stage.spin, np.empty((0, len(p))),
                       stage.radius, stage.links)
    values = {(r['param'], r['subgroup']): r['value'] for r in rows}
    values['P2', 'mean_radius'] = float(radii.mean()) if radii.size else np.nan
    return {name: values[key] for name, key in _GATE_KEYS.items()}


def score(stage, pos, mask='observed'):
    """Pool P4, P3 by robot-frame and signed P7 by certified wall step.

    The default replays the original point and transition masks by time and
    ID. 'complete' scores a complete trajectory, with no tracking losses.
    No contribution to P7 means unknown speed, including in the absolute mean.
    """
    p = _positions(stage, pos)
    if mask == 'observed':
        valid = np.require(stage.valid, dtype=np.uint8, requirements=['C'])
        links = np.require(stage.links, dtype=np.uint8, requirements=['C'])
    elif mask == 'complete':
        valid = links = np.ones(p.shape[:2], dtype=np.uint8)
    else:
        raise ValueError('Expected observed or complete mask')
    spin = np.ascontiguousarray(stage.spin, dtype=np.int8)
    totals = np.zeros(7)
    wall = stage.radius - .25*D
    status = _kernel()(len(p), stage.n, D, wall, round(wall, 12),
                       p, valid, links, spin, totals)
    if status:
        raise ValueError('Nonfinite coordinate on valid support or invalid robot count')
    count, near, grouped, clockwise, anticlockwise, n_cw, n_ccw = totals
    p3 = near/count if count else np.nan
    p4 = grouped/count if count else np.nan
    cw = clockwise/n_cw if n_cw else np.nan
    ccw = anticlockwise/n_ccw if n_ccw else np.nan
    return dict(p4=p4, p3=p3, occ=stage.n*p3/(2*np.pi*stage.radius/D),
                p7_cw=cw, p7_ccw=ccw, mag=(abs(cw)+abs(ccw))/2,
                links_cw=int(n_cw), links_ccw=int(n_ccw))


def audit(stages):
    """Re-score measured tracks against stage 1 CSVs. No model is run or fitted."""
    import pandas as pd
    from .agent_data import BASE, _observation

    tables = [BASE/'stage1/order_params.csv']
    if any(s > 3 for s, _ in stages):
        tables.append(BASE/'stage2_review/external/stage1/order_params.csv')
    source = pd.concat([pd.read_csv(p, float_precision='round_trip') for p in tables])
    index = source.set_index(['recording', 'param', 'subgroup'], verify_integrity=True)
    values = index.value.sort_index()
    errors = {}
    for st in stages.values():
        rows = values.loc[st.label]
        reference = _observation(st, rows)
        reference.update({name: rows[key] for name, key in _GATE_KEYS.items()})
        actual = score(st, st.pos) | gate_metrics(st, st.pos)
        for key, x in actual.items():
            y = reference[key]
            np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-10, equal_nan=True,
                                       err_msg=f'{st.label} {key}')
            if np.isfinite(x):
                errors[key] = max(errors.get(key, 0.), float(abs(x-y)))
    return errors


if __name__ == '__main__':
    import argparse
    from rtj.io.sweeps import ARCHIVES
    from .agent_data import load_stages

    parser = argparse.ArgumentParser(description=audit.__doc__)
    parser.add_argument('--external', action='store_true', help='include both N=40 arenas')
    records = load_stages(ARCHIVES, external=parser.parse_args().external)
    print(f'{len(records)} records, maximum absolute errors', audit(records))
