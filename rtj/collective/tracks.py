"""Read the pinned sweeps, including N=1 which the old loader omitted."""
import io
import pickle
import re
from zipfile import ZipFile

import numpy as np
from rtj.io.sweeps import CALIBRATION, verify


def records(folder, series):
    raw = (folder / f"Experiment_{series}.zip").read_bytes()
    verify(raw, series)  # pin the whole pickle container before deserialisation
    with ZipFile(io.BytesIO(raw)) as z:
        pattern = rf"Experiment_{series}/data_N=(\d+)_.*_PWM_20_ccw_cw_D_40cm_exp_{series}\]\.MP4\.pickle"
        names = sorted((int(m[1]), name) for name in z.namelist()
                       if (m := re.fullmatch(pattern, name)) and 1 <= int(m[1]) <= 30)
        if not names or len(set(n for n, _ in names)) != len(names):
            raise ValueError(f"Empty or ambiguous stage index, series {series}")
        for n, name in names:
            frames = pickle.loads(z.read(name))
            t = np.asarray(pickle.loads(z.read(name.replace("/data_", "/time_"))))
            if len(t) != len(frames) or not np.allclose(np.diff(t), .02):
                raise ValueError(f"Unexpected time axis at {name}")
            ids = sorted({int(item[0]) for row in frames for item in row})
            if len(ids) != n:
                raise ValueError(f"Unexpected IDs at {name}")
            col = {rid: k for k, rid in enumerate(ids)}
            coords = np.full((len(t), n, 3), np.nan)
            for k, row in enumerate(frames):
                for rid, a, point in row:
                    j = col[int(rid)]
                    if np.isfinite(coords[k, j, 2]):
                        raise ValueError(f"Duplicate observation at {name}")
                    coords[k, j] = (*point, a)
            cx, cy, scale = CALIBRATION[series]
            pos = (coords[:, :, :2] - [cx, cy]) * (scale / 10.)
            yield ids, pos, np.deg2rad(coords[:, :, 2]), 50, 2, 17.565


def external(diameter):
    """Call only after internal acceptance. Estimate camera from excluded 50 s."""
    from rtj.io.swarm import arena_envelope, load_swarm, swarm_files, swarm_meta
    source, = [f for f in swarm_files() if swarm_meta(f)["tag"] == f"N40_PWM20_D{diameter}"]
    time, x, y, angle, ids = load_swarm(source)
    cut = int(np.searchsorted(time, 50.))
    cx, cy, r = arena_envelope(x[:cut], y[:cut])
    radius = diameter / 2 - 4.87 / 2
    pos = (np.stack((x, y), axis=-1) - [cx, cy]) * (radius / r)
    return list(ids), pos, angle, 25, 50, radius


def sample(ids, pos, angle, fps, drop, radius):
    start, stride = int(fps * drop), round(.2 * fps)
    if fps not in (25, 50) or len(pos) <= start + stride:
        raise ValueError("Invalid native rate or duration")
    raw_frames = len(pos)
    pos, angle = pos[start:], angle[start:]
    ok = np.isfinite(pos).all(axis=2) & np.isfinite(angle)
    ok &= np.linalg.norm(pos, axis=2) <= 18.
    ok[1:] &= np.linalg.norm(np.diff(pos, axis=0), axis=2) <= .5
    pairs = ok[1:] & ok[:-1]
    dtheta = np.diff(angle, axis=0)
    dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))
    if not pairs.any(axis=0).all():
        raise ValueError("Missing angular motion")
    omega = fps * np.where(pairs, dtheta, 0.).sum(axis=0) / pairs.sum(axis=0)
    spin = np.sign(omega).astype(int)
    if (spin == 0).any():
        raise ValueError("Unidentified spin")
    grid = np.arange(0, len(pos), stride)
    valid = ok[grid]
    missed = np.cumsum(~ok, axis=0)[grid]
    links = np.zeros_like(valid)
    links[1:] = valid[:-1] & (missed[1:] == missed[:-1])
    summary = [dict(robot_id=int(rid), sign=int(spin[j]), omega_rad_s=omega[j],
                    fps=fps, raw_frames=raw_frames, excluded_prefix=start,
                    n_native=len(pos), n_grid=len(grid), n_valid=int(valid[:, j].sum()),
                    rejected_fraction=1-ok[:, j].mean(), stage_rejected_fraction=1-ok.mean())
               for j, rid in enumerate(ids)]
    return np.nan_to_num(pos[grid]), valid, spin, links, summary


def block_weights(length, seed, draws=1000, block=25):
    """Circular moving blocks: resample the contribution of each anchor frame."""
    rng = np.random.default_rng(seed)
    start = rng.integers(length, size=(draws, (length+block-1)//block))
    idx = (start[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :length] % length
    counts = np.zeros((draws, length))
    np.add.at(counts, (np.arange(draws)[:, None], idx), 1)
    return counts
