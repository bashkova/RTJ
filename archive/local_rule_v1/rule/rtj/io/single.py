"""Read the four CSV channels of the single-robot experiment."""
import numpy as np

from rtj.paths import SINGLE_DATA

STATIC_LEAD_IN = 7  # The marker is stationary during the first frames.


def load(tag: str) -> np.ndarray:
    files = sorted(SINGLE_DATA.glob(f"data_{tag}_*.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one '{tag}' channel in {SINGLE_DATA}, found {len(files)}")
    raw = files[0].read_text(encoding="utf-8").strip().strip(",")
    return np.array([float(v) for v in raw.split(",") if v.strip()])


def load_track():
    """Return seconds, pixel coordinates and unwrapped orientation in radians."""
    t, x, y, ang = (load(k) for k in ("time", "x", "y", "ang"))
    if not (len(t) == len(x) == len(y) == len(ang) > STATIC_LEAD_IN):
        raise ValueError("Check single-robot channel lengths")
    phi = np.unwrap(np.deg2rad(ang))
    sl = slice(STATIC_LEAD_IN, None)
    return t[sl] - t[STATIC_LEAD_IN], x[sl], y[sl], phi[sl]
