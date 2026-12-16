"""Autonomous 0.20 s dynamics with shared velocity and spin regressions."""
from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np
from scipy.spatial.distance import pdist

from rtj.local import drift_transfer as drift
from rtj.local import shared_spin as spin
from rtj.local.spin import trailing_slopes
from rtj.paths import LOCAL_RESULTS

H = drift.HORIZON
D = drift.DIAMETER
HISTORY = 10
TOL = 1e-5  # maximum permitted penetration at a simulated endpoint, cm


@dataclass(frozen=True)
class Initial:
    """The simulator only receives the final position, past velocity and two seconds of angles."""
    pos: np.ndarray
    velocity: np.ndarray
    angles: np.ndarray
    omega: np.ndarray
    radius: float


@dataclass(frozen=True)
class Trajectory:
    pos: np.ndarray
    angle: np.ndarray
    correction: np.ndarray  # displacement added by the disk constraints at each step


def coefficients():
    def read(name):
        return json.loads((LOCAL_RESULTS / name / "models.json").read_text(encoding="utf-8"))

    move, turn = read("drift_transfer"), read("shared_spin")
    if (move["source"] != turn["train"] or move["source"] != "exp1_N16"
            or move["source_commit"] != turn["source_commit"]
            or move["horizon_s"] != H or turn["step_s"] != H or turn["history_s"] != HISTORY * H
            or move["diameter_cm"] != D or move["alpha"] != drift.ALPHA
            or move["wall_band"] != drift.WALL_BAND or move["gap_frames"] != 0
            or set(turn["coefficients"]["selected"]) != set(spin.BASE)):
        raise ValueError("Check geometry, time scale or terms of the saved local rules")
    return dict(local=move["coefficients"]["local"], base=move["coefficients"]["base"],
                spin=turn["coefficients"]["selected"])


def initialise(rec, start):
    """Read history ending at frame start, inclusive. Positions are relative to the arena centre."""
    dt = float(rec.time[1] - rec.time[0])
    h = round(H / dt)
    if h < 2 or not np.isclose(h * dt, H) or not HISTORY * h <= start < len(rec.time):
        raise ValueError("Need two seconds of history and an integral number of frames per step")
    angles = np.unwrap(rec.angles[start - HISTORY*h:start + 1], axis=0)
    omega = np.array([trailing_slopes(a[-h:], dt, h)[0] for a in angles.T])
    velocity = (rec.positions[start] - rec.positions[start-h]) / H
    return Initial(rec.positions[start] - rec.center, velocity, angles[::h].copy(), omega, rec.radius)


def training_residuals(rec, laws):
    """Time-by-robot residuals in body and arena coordinates, from the fit stage only."""
    if rec.name != "exp1_N16" or len(rec.robot_ids) != 16:
        raise ValueError("Use the original N=16 training stage for the noise model")
    inputs, velocity, _ = drift.rows(rec)
    angular, delta, _ = spin.observations(rec)
    # Both targets end at the same instant. Spin needs an extra 1.8 s of history.
    h = round(H / (rec.time[1] - rec.time[0]))
    offset = (HISTORY - 1) * h
    dv = velocity - sum(c * inputs[k] for k, c in laws["local"].items())
    dw = delta - sum(c * angular[k] for k, c in laws["spin"].items())
    heading = inputs["heading"][offset:]
    lateral = heading[..., ::-1] * [-1, 1]
    body = np.stack(((dv[offset:] * heading).sum(axis=-1),
                     (dv[offset:] * lateral).sum(axis=-1), dw), axis=-1)
    arena = np.concatenate((dv[offset:], dw[:, :, None]), axis=-1)
    return {name: pool - pool.mean(axis=(0, 1)) for name, pool in
            (("body", body), ("arena", arena))}


def draw_blocks(pool, steps, n, seed, length=HISTORY, rotate=False):
    """Sample consecutive residuals at the simulation clock, staying on one training track."""
    # The source tensors start every camera frame. Adjacent simulation steps are 10 frames apart.
    stride = round(H * 50)
    choices = len(pool) - (length - 1) * stride
    if length < 1 or choices < 1:
        raise ValueError("Block must fit within the training stage")
    rng = np.random.default_rng(seed)
    shape = ((steps + length - 1) // length, n)
    start = rng.integers(choices, size=shape)
    robot = rng.integers(pool.shape[1], size=shape)
    frames = start[:, None, :] + stride * np.arange(length)[None, :, None]
    samples = pool[frames, robot[:, None, :]]
    if rotate:
        # Preserve relative vector directions within a block, without a preferred lab axis.
        phase = rng.uniform(-np.pi, np.pi, (shape[0], 1, n))
        c, s = np.cos(phase), np.sin(phase)
        x, y = samples[..., 0].copy(), samples[..., 1].copy()
        samples[..., 0], samples[..., 1] = c*x - s*y, s*x + c*y
    return samples.reshape(-1, n, 3)[:steps]


@lru_cache(maxsize=64)
def _upper(n):
    return np.triu_indices(n, k=1)


def constrain(proposal, radius, max_iter=5000):
    """Project endpoints into the arena and split overlap corrections between equal disks."""
    p = np.array(proposal, dtype=float, copy=True)
    if not np.isfinite(p).all() or radius <= D / 2:
        raise ValueError("Invalid positions or arena")
    limit = radius - D / 2
    i, j = _upper(len(p))
    for _ in range(max_iter):
        r = np.hypot(p[:, 0], p[:, 1])
        outside = r > limit
        if outside.any():
            p[outside] *= (limit / r[outside])[:, None]
        dist = pdist(p)
        overlap = dist < D - TOL
        if not overlap.any():
            return p
        a, b, d = i[overlap], j[overlap], dist[overlap]
        if (d == 0).any():
            raise ValueError("Coincident proposed centres have no separation direction")
        shift = (p[a] - p[b]) * (0.5 * (D - d) / d)[:, None]
        np.add.at(p, a, shift)
        np.add.at(p, b, -shift)
    raise RuntimeError("Disk projection failed to converge")


def propose(pos, velocity, theta, previous, omega, mean, radius, move, turn):
    """One simultaneous, unconstrained step. Each term matches a training feature."""
    heading = np.column_stack((np.cos(theta), np.sin(theta)))
    transverse = heading[:, ::-1] * [-1, 1]
    r = np.hypot(pos[:, 0], pos[:, 1])
    wall = radius - D/2 - r < drift.WALL_BAND * D
    inward = np.divide(-pos, r[:, None], out=np.zeros_like(pos), where=wall[:, None])
    v = (move["velocity"] * velocity + move["heading"] * heading
         + move["turn"] * np.sin(theta - previous)[:, None] * transverse
         + move["wall"] * inward + move["wall_closing"] * drift.closing(velocity, inward))
    if "outward" in move:
        a, b = _upper(len(pos))
        d = pdist(pos)
        mask = d < drift.ALPHA * D
        a, b, length = a[mask], b[mask], d[mask]
        if (length == 0).any():
            raise ValueError("Coincident robot centres")
        unit = (pos[a] - pos[b]) / length[:, None]
        pair = move["outward"] * unit + move["closing"] * drift.closing(velocity[a] - velocity[b], unit)
        np.add.at(v, a, pair)
        np.add.at(v, b, -pair)

    # The spin fit uses the outward radial direction, opposite to the wall velocity term.
    wall_sin = wall * np.sin(np.arctan2(pos[:, 1], pos[:, 0]) - theta)
    dw = (turn["omega"] * omega + turn["mean_spin"] * mean
          + wall * (turn["wall_omega"] * omega + turn["wall_mean"] * mean)
          + turn["wall_sin"] * wall_sin)
    return v, omega + dw


def simulate(initial, steps, laws, *, neighbours=True, fixed_spin=False, innovations=None,
             body_frame=True, anchored=False):
    """Free run from a bounded history. No future measurements enter this interface."""
    n = len(initial.pos)
    if steps < 1 or initial.angles.shape != (HISTORY + 1, n):
        raise ValueError("Expected a positive horizon and eleven angle samples")
    if innovations is not None and (innovations.shape != (steps, n, 3) or fixed_spin):
        raise ValueError("Use a (steps, N, 3) innovation array with the dynamic spin model")
    if fixed_spin and anchored:
        raise ValueError("Choose either constant spin or dynamic spin with a fixed reference")
    pos = np.empty((steps + 1, n, 2))
    theta = np.empty((HISTORY + steps + 1, n))
    corrections = np.empty((steps, n))
    pos[0], theta[:HISTORY + 1] = initial.pos, initial.angles
    omega, velocity = initial.omega, initial.velocity
    intrinsic = (initial.angles[-1] - initial.angles[0]) / (HISTORY * H)
    move = laws["local" if neighbours else "base"]
    for k in range(steps):
        t = k + HISTORY
        mean = intrinsic if anchored else (theta[t] - theta[k]) / (HISTORY * H)
        v, omega = propose(pos[k], velocity, theta[t], theta[t-1], omega, mean,
                           initial.radius, move, laws["spin"])
        if fixed_spin:
            omega = intrinsic
        if innovations is not None:
            longitudinal, lateral, dw = innovations[k].T
            c, s = (np.cos(theta[t]), np.sin(theta[t])) if body_frame else (1., 0.)
            v += np.column_stack((c * longitudinal - s * lateral, s * longitudinal + c * lateral))
            omega += dw
        # Treat the predicted window slope as constant for the next H seconds.
        theta[t+1] = theta[t] + H * omega
        raw = pos[k] + H * v
        pos[k+1] = constrain(raw, initial.radius)
        corrections[k] = np.linalg.norm(pos[k+1] - raw, axis=-1)
        velocity = (pos[k+1] - pos[k]) / H
    return Trajectory(pos, theta[HISTORY:], corrections)
