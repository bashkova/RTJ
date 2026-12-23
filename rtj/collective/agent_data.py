"""Stage 3 observations and masks. No target information is fitted here.

Positions, headings and flags refer to the 0.2 s grid after the original crop.
Point validity and certified displacements are different observation processes.
Raw position data stay in memory while assembling each recording.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import tracks
from .geometry import D

BASE = Path(__file__).resolve().parents[2] / 'results' / 'collective'
SPINS = (('cw', -1), ('ccw', 1))


@dataclass
class Stage:
    series: int
    n: int
    label: str
    ids: np.ndarray
    radius: float
    pos: np.ndarray
    valid: np.ndarray
    spin: np.ndarray
    links: np.ndarray
    angle: np.ndarray
    tracking: tuple = field(default=(), repr=False)


def _ratio(count, total):
    return count / total if total else np.nan


def _before_gap(st, grid):
    """Exploratory comparison in cm/s on the last *observed* step.

    The region refers to the current endpoint. Losing the next link can
    reflect any native mask failure. The unavailable speed is never imputed.
    """
    t, i = np.nonzero(grid[1:-1] & st.links[1:-1])
    t += 1
    xy = st.pos[t, i]
    velocity = (xy - st.pos[t-1, i]) / .2
    speed = np.linalg.norm(velocity, axis=1)
    radius = np.linalg.norm(xy, axis=1)
    tang = np.abs(xy[:, 0]*velocity[:, 1] - xy[:, 1]*velocity[:, 0])
    retained = st.links[t+1, i]
    stats = {}
    for kind, sel in [('loss', ~retained), ('kept', retained)]:
        known = sel & (radius > 0)
        stats[f'n_before_{kind}'] = int(sel.sum())
        stats[f'speed_before_{kind}'] = speed[sel].mean() if sel.any() else np.nan
        stats[f'abs_tangent_before_{kind}'] = (
            (tang[known] / radius[known]).mean() if known.any() else np.nan)
    return stats


def _tracking(st, pos, angle, stride):
    """Classify measured radii before the 18 cm and displacement filters.

    A nonfinite location cannot be assigned to either region. Time zero is
    a possible point observation but never a possible link endpoint.
    """
    finite = np.isfinite(pos).all(axis=2)
    radius = np.linalg.norm(pos, axis=2)
    wall = radius > st.radius - .25 * D
    ok = finite & np.isfinite(angle) & (radius <= 18.)
    ok[1:] &= np.linalg.norm(np.diff(pos, axis=0), axis=2) <= .5
    if not np.array_equal(ok[::stride], st.valid):
        raise ValueError(f'Native mask mismatch in {st.label}')
    for name, sign in (*SPINS, ('both', None)):
        members = np.ones(st.n, bool) if sign is None else st.spin == sign
        for region, selected in [('wall', wall), ('interior', ~wall)]:
            hit = finite & selected & members
            grid = hit[::stride]
            nf = int(hit.sum())
            nv = int(np.count_nonzero(hit & ok))
            gf = int(grid.sum())
            gv = int(np.count_nonzero(grid & st.valid))
            ef = int(grid[1:].sum())
            ev = int(np.count_nonzero(grid[1:] & st.valid[1:]))
            links = int(np.count_nonzero(grid[1:] & st.links[1:]))
            yield dict(label=st.label, series=st.series, n=st.n, radius=st.radius,
                       spin=name, region=region, native_finite=nf, native_valid=nv,
                       native_rate=_ratio(nv, nf), grid_finite=gf, grid_valid=gv,
                       grid_rate=_ratio(gv, gf), link_finite_end=ef, link_valid_end=ev,
                       n_links=links, link_rate_finite=_ratio(links, ef),
                       link_rate_valid=_ratio(links, ev),
                       native_above_18=int(np.count_nonzero(hit & (radius > 18.))),
                       native_unlocalized_both_regions=int(np.count_nonzero(~finite & members)),
                       **_before_gap(st, grid))


def _stage(series, rec):
    ids, pos, angle, fps, drop, length = rec
    n = len(ids)
    label = f'S{series}_N{n}' if series <= 3 else f'N40_PWM20_D{series+36}'
    grid, valid, spin, links, _ = tracks.sample(*rec)
    cut, stride = int(fps * drop), round(.2 * fps)
    phi = angle[cut::stride].copy()
    # Do not fill from later frames. Nonfinite headings are masked by tracks.sample.
    phi[~np.isfinite(phi)] = 0.
    st = Stage(series, n, label, np.asarray(ids, dtype=int), length,
               grid, valid, spin, links, phi)
    if series > 3:
        st.tracking = tuple(_tracking(st, pos[cut:], angle[cut:], stride))
    return st


def load_stages(data, external=False, max_n=30):
    """Read internal sizes 1..max_n. The two arenas require explicit opt-in."""
    if max_n not in range(1, 31):
        raise ValueError('Internal max_n must be between 1 and 30')
    stages = {}
    for series in (1, 2, 3):
        for rec in tracks.records(Path(data), series):
            n = len(rec[0])
            if n > max_n:
                break
            stages[series, n] = _stage(series, rec)
            if n == max_n:
                break
        if not all((series, n) in stages for n in range(1, max_n+1)):
            raise ValueError(f'Incomplete internal series {series}')
    if external:
        for series in (4, 5):
            st = _stage(series, tracks.external(series+36))
            if st.n != 40:
                raise ValueError('Expected exactly 40 external robots')
            stages[series, 40] = st
    return stages


def _save(rows, out, name):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    table = pd.DataFrame(rows)
    table.to_csv(out/name, index=False, float_format='%.12g', lineterminator='\n')
    return table


def _observation(st, values):
    p4 = values['P4', 'share_ge3']
    p3 = values['P3', 'all']
    cw, ccw = (values['P7', name] for name, _ in SPINS)
    wall = st.links & (np.linalg.norm(st.pos, axis=2) > st.radius - .25 * D)
    counts = [int(np.count_nonzero(wall & (st.spin == s))) for _, s in SPINS]
    for count, speed in zip(counts, [cw, ccw]):
        if bool(count) != bool(np.isfinite(speed)):
            raise ValueError(f'Inconsistent P7 support in {st.label}')
    cap = 2*np.pi*st.radius/D
    # Mean of absolute signed subgroup means. Missing P7 is not stationary motion.
    return dict(label=st.label, series=st.series, n=st.n, radius=st.radius,
                p4=p4, p3=p3, occ=st.n*p3/cap, p7_cw=cw, p7_ccw=ccw,
                mag=(abs(cw)+abs(ccw))/2, links_cw=counts[0], links_ccw=counts[1],
                cap=cap)


def observations(stages, out):
    """Read the frozen stage 1 point estimates, separately from model inputs."""
    tables = [BASE/'stage1/order_params.csv']
    if any(s > 3 for s, n in stages):
        tables.append(BASE/'stage2_review/external/stage1/order_params.csv')
    source = pd.concat([pd.read_csv(p, float_precision='round_trip') for p in tables])
    idx = source.set_index(['recording', 'param', 'subgroup'], verify_integrity=True).value.sort_index()
    return _save([_observation(st, idx.loc[st.label]) for _, st in sorted(stages.items())],
                 out, 'observations.csv')


def tracking_summary(stages, out):
    """External completeness by sign and region, reported as fractions."""
    rows = [r for _, st in sorted(stages.items()) for r in st.tracking]
    if not rows:
        raise ValueError('External stages required for tracking diagnostics')
    return _save(rows, out, 'tracking.csv')
