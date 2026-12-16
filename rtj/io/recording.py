"""Validated time series of tracked positions and unwrapped orientations."""
from dataclasses import dataclass

import numpy as np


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
