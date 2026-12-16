"""One focal robot at a time: local prediction of the change in angular speed.

Positions and arena dimensions in cm, times in seconds, orientations in radians.
See docs/LOCAL_SPIN.md for the estimand and the chronological selection protocol.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class Recording:
    time: np.ndarray
    positions: np.ndarray
    angles: np.ndarray
    robot_ids: np.ndarray
    center: tuple[float, float] | np.ndarray
    radius: float  # physical arena radius, not the envelope of robot centres
    name: str

    def __post_init__(self):
        # Convert unsigned camera coordinates before subtracting positions.
        for key in ("time", "positions", "angles", "center"):
            object.__setattr__(self, key, np.asarray(getattr(self, key), dtype=float))
        object.__setattr__(self, "robot_ids", np.asarray(self.robot_ids))
        t, ids = self.time, self.robot_ids
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Expected integer robot IDs")
        if t.ndim != 1 or len(t) < 2 or ids.ndim != 1 or len(np.unique(ids)) != len(ids):
            raise ValueError("Expected a time vector and unique robot IDs")
        if self.positions.shape != (len(t), len(ids), 2) or self.angles.shape != (len(t), len(ids)):
            raise ValueError("Expected positions[T,N,2] and angles[T,N]")
        if np.shape(self.center) != (2,) or not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Specify the physical arena centre and radius")
        if not all(np.isfinite(v).all() for v in (t, self.positions, self.angles, self.center)):
            raise ValueError("Missing or non-finite observations: use separate continuous recordings")
        dt = np.diff(t)
        if dt[0] <= 0 or not np.allclose(dt, dt[0], rtol=1e-5, atol=1e-10):
            raise ValueError("Time must be strictly increasing and uniform; split at gaps")


@dataclass(frozen=True)
class Rows:
    index: np.ndarray
    features: dict[str, np.ndarray]
    target: np.ndarray
    step: float
    pair_lengths: np.ndarray  # descriptive only, never enter the design matrix


def _geometry(rec, i, alpha, wall_band, diameter):
    """Use raw positions at the forecast origin. Sum pair terms before regression."""
    p = rec.positions[:, i]
    theta = rec.angles[:, i]
    others = np.arange(len(rec.robot_ids)) != i
    dx, dy = np.moveaxis(rec.positions[:, others] - p[:, None], -1, 0)
    distance = np.hypot(dx, dy)
    if np.any(distance == 0):
        raise ValueError("Coincident robot centres: check tracking")
    contact = distance < alpha * diameter
    bearing = np.arctan2(dy, dx) - theta[:, None]
    relative = rec.angles[:, others] - theta[:, None]

    x, y = (p - rec.center).T
    gap = rec.radius - diameter / 2 - np.hypot(x, y)
    wall = gap < wall_band * diameter
    outward = np.arctan2(y, x) - theta
    return contact, {
        "n": contact.sum(axis=1),
        "proximity": np.maximum(alpha - distance / diameter, 0).sum(axis=1),
        "bearing_cos": (contact * np.cos(bearing)).sum(axis=1),
        "bearing_sin": (contact * np.sin(bearing)).sum(axis=1),
        "align_cos": (contact * np.cos(relative)).sum(axis=1),
        "align_sin": (contact * np.sin(relative)).sum(axis=1),
        "wall": wall.astype(float),
        "wall_depth": np.maximum(wall_band - gap / diameter, 0),
        "wall_cos": wall * np.cos(outward),
        "wall_sin": wall * np.sin(outward),
    }


def trailing_slopes(angles, dt, window):
    """OLS angular velocities indexed by the last frame of each past window."""
    offsets = (np.arange(window) - (window - 1) / 2) * dt
    angle = np.unwrap(angles)
    return sliding_window_view(angle, window) @ (offsets / (offsets @ offsets))


def make_rows(rec, robot_id, window=5, alpha=1.1, wall_band=0.25, diameter=4.87):
    """OLS slopes over [t-window+1,t] and [t+1,t+window], without shared frames."""
    if not isinstance(window, (int, np.integer)) or window < 2 or len(rec.time) < 2 * window:
        raise ValueError("Need two disjoint windows of at least two frames each")
    if (not np.isfinite([diameter, alpha, wall_band]).all() or diameter <= 0 or
            alpha <= 0 or wall_band < 0 or rec.radius <= (0.5 + wall_band) * diameter):
        raise ValueError("Invalid diameter, contact threshold or wall band")
    matches = np.flatnonzero(rec.robot_ids == robot_id)
    if len(matches) != 1:
        raise ValueError(f"Unknown robot {robot_id} in {rec.name}")
    i = matches[0]
    dt = (rec.time[-1] - rec.time[0]) / (len(rec.time) - 1)
    slopes = trailing_slopes(rec.angles[:, i], dt, window)
    idx = np.arange(window - 1, len(rec.time) - window)
    contact, raw = _geometry(rec, i, alpha, wall_band, diameter)
    # Pad and scan each directed pair separately. A change of neighbour ends a run.
    edges = np.diff(np.pad(contact[idx].T.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    lengths = np.nonzero(edges == -1)[1] - np.nonzero(edges == 1)[1]
    features = {key: values[idx] for key, values in raw.items()}
    features["const"] = np.ones(len(idx))
    features["omega"] = slopes[:-window]
    return Rows(idx, features, slopes[window:] - slopes[:-window], float(window * dt), lengths)


# Sine and cosine enter together so a different heading origin cannot change the search.
PAIR = (("n",), ("proximity",), ("bearing_cos", "bearing_sin"), ("align_cos", "align_sin"))
WALL = (("wall",), ("wall_depth",), ("wall_cos", "wall_sin"))
FAMILIES = {"self": (), "pair": PAIR, "wall": WALL, "full": PAIR + WALL}


def column(features, term):
    """Build a monomial of observed features without evaluating arbitrary text."""
    if term in features:
        return features[term]
    left, right = term.split("*")
    return features[left] * features[right]


def _fit(rows, mask, terms):
    X = np.column_stack([column(rows.features, k)[mask] for k in terms])
    if len(X) <= X.shape[1]:
        return None
    coef, _, rank, _ = np.linalg.lstsq(X, rows.target[mask], rcond=1e-10)
    return dict(zip(terms, coef.tolist())) if rank == len(terms) else None


def predict(features, coefficients):
    """Predict delta omega [rad/s] given only local features at the origin."""
    return sum(value * column(features, key) for key, value in coefficients.items())


def fit_laws(rec, robot_id, window=5, alpha=1.1, wall_band=0.25, diameter=4.87):
    """Select supports on the last quarter, then refit only on this recording."""
    rows = make_rows(rec, robot_id, window, alpha, wall_band, diameter)
    split = 3 * len(rec.time) // 4
    train = rows.index + window < split
    valid = rows.index - window + 1 >= split
    if train.sum() < 3 or valid.sum() < 1:
        raise ValueError("Training recording too short for a chronological validation block")

    base = ("const", "omega")
    if _fit(rows, train, base) is None:
        base = ("const",)  # constant spin in the training prefix
    scores = {}
    for size in range(4):  # up to three additional groups
        for groups in combinations(PAIR + WALL, size):
            terms = base + sum(groups, ())
            coef = _fit(rows, train, terms)
            if coef is None:
                continue
            err = (predict(rows.features, coef) - rows.target)[valid]
            scores[groups] = float(np.sqrt(np.mean(err ** 2)))

    laws = {}
    for name, allowed in FAMILIES.items():
        choices = [g for g in scores if all(block in allowed for block in g)]
        best = min(scores[g] for g in choices)
        # Prefer fewer coefficients within 0.1% of the best validation RMSE.
        near = [g for g in choices if scores[g] <= 1.001 * best + 1e-12]
        winner = min(near, key=lambda g: (len(sum(g, ())), scores[g]))
        terms = base + sum(winner, ())
        coef = _fit(rows, slice(None), terms)
        if coef is None:
            raise ValueError("Selected equation became rank deficient on refit")
        laws[name] = dict(terms=list(terms), coefficients=coef, validation_rmse=scores[winner],
                          step=rows.step, n_train=int(train.sum()), n_valid=int(valid.sum()),
                          train_pair=int(np.count_nonzero(rows.features["n"][train])),
                          train_wall=int(np.count_nonzero(rows.features["wall"][train])))
    return laws


def regimes(rows):
    pair = rows.features["n"] > 0
    wall = rows.features["wall"] > 0
    return {"all": np.ones_like(pair), "free": ~pair & ~wall, "pair_only": pair & ~wall,
            "wall_only": wall & ~pair, "both": pair & wall,
            "any_pair": pair, "any_wall": wall}


def evaluate(rows, laws):
    """Errors for identical forecast origins. Empty strata have no score."""
    out = {}
    masks = regimes(rows)
    for name, law in laws.items():
        if not np.isclose(rows.step, law["step"]):
            raise ValueError("Time scale differs from training; match window duration")
        error = predict(rows.features, law["coefficients"]) - rows.target
        out[name] = {}
        for regime, mask in masks.items():
            n = int(mask.sum())
            episodes = int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]]))
            rmse = float(np.sqrt(np.mean(error[mask] ** 2))) if n else None
            out[name][regime] = dict(n=n, episodes=episodes, rmse=rmse)
    return out
