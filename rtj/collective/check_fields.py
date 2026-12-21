"""Recompute the 90 K2 values from saved raw arrays and audit three recordings.

This check uses the original sweep loader, independent masks and histograms,
direct time convolution, a root solve for annular kernel normalization, and
scalar interpolation at bin faces. It imports no production field code.
Run after stage 2: python -m rtj.collective.check_fields --out runs/collective/stage2
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import root

from rtj.io.sweeps import ARCHIVES, load_stage


SPOT = {(1, 16), (2, 20), (3, 30)}
EDGES = np.r_[np.arange(18.), 17.565]
AREA = np.pi * np.diff(EDGES**2)
R = (EDGES[1:] + EDGES[:-1]) / 2


def raw(series, n, folder):
    """Build annular counts, currents and the event budget from original tracks."""
    rec = load_stage(series, n, folder)
    xy, angles = rec.positions[100:], rec.angles[100:]
    ok = np.isfinite(angles) & (np.hypot(*xy.transpose(2, 0, 1)) <= 18)
    dxy = np.diff(xy, axis=0)
    ok[1:] &= np.hypot(dxy[..., 0], dxy[..., 1]) <= 0.5
    spin = np.sign(np.where(ok[1:] & ok[:-1], np.diff(angles, axis=0), 0).sum(axis=0))
    counts = np.zeros((2, len(xy[::10]), len(R)))
    jr = np.zeros_like(counts[:, 1:])
    jphi = np.zeros_like(jr)
    source = np.zeros_like(jr)
    flux = np.zeros(jr.shape[:-1] + (len(EDGES),))

    def hist(points, weights=None):
        radius = np.hypot(points[:, 0], points[:, 1])
        return np.histogram(np.minimum(radius, EDGES[-1]), EDGES, weights=weights)[0]

    for side, sign in enumerate((-1, 1)):
        mask = spin == sign
        for t, k in enumerate(range(0, len(xy), 10)):
            counts[side, t] = hist(xy[k, mask & ok[k]])
            if t == 0:
                continue
            linked = mask & ok[k - 10:k + 1].all(axis=0)
            a, b = xy[k - 10, linked], xy[k, linked]
            mid = (a + b) / 2
            theta = np.arctan2(mid[:, 1], mid[:, 0])
            chord = (b - a) * 5.
            chord[np.all(mid == 0, axis=1)] = 0.
            v = (chord[:, 0] + 1j * chord[:, 1]) * np.exp(-1j * theta)
            jr[side, t-1] = hist(mid, v.real) / AREA
            jphi[side, t-1] = hist(mid, v.imag) / AREA
            source[side, t-1] = (hist(xy[k, mask & ok[k] & ~linked])
                                 - hist(xy[k - 10, mask & ok[k - 10] & ~linked])) * 5 / AREA
            flux[side, t-1, 1:] = 5 * np.cumsum(hist(a) - hist(b))
    return dict(counts=counts, jr_raw=jr, jphi_raw=jphi, tracking_source=source,
                face_flux=flux)


def _kernels():
    # More distant reflected copies contribute less than 1e-60 here.
    sep = R[:, None] - R
    mirror = R[:, None] + R
    g = np.exp(-sep**2 / 2)
    reflected = np.exp(-mirror**2 / 2) + np.exp(-(2 * EDGES[-1] - mirror)**2 / 2)
    even, odd = g + reflected, g - reflected

    def equation(log_factor):
        scale = np.exp(log_factor)
        return scale * (even @ (AREA * scale)) - 1.

    result = root(equation, -0.5 * np.log(even @ AREA), tol=1e-12)
    if np.abs(result.fun).max() > 1e-12:
        raise ArithmeticError("Inaccurate area weights")
    factor = np.exp(result.x)
    return [(matrix * np.outer(factor, factor * AREA)).T for matrix in (even, odd)]


def _smooth(x, name):
    kernel = np.exp(-0.5 * (np.arange(-20, 21) / 5.)**2)
    kernel /= kernel.sum()
    mode = "reflect" if name == "rho" else "symmetric"
    padded = np.pad(x, ((0, 0), (20, 20), (0, 0)), mode=mode)
    if name == "jr":
        padded[:, :20] *= -1
        padded[:, -20:] *= -1
    return np.apply_along_axis(np.convolve, 1, padded, kernel, "valid")


def recompute(data, kernels):
    even, odd = kernels
    rho = _smooth(data['counts'] / AREA, "rho") @ even
    jr = _smooth(data['jr_raw'], "jr") @ odd
    jphi = _smooth(data['jphi_raw'], "jphi") @ even
    face = np.array([np.interp(EDGES, R, row, left=0, right=0)
                     for row in jr.reshape(-1, len(R))])
    div = np.diff(face * EDGES, axis=1).reshape(jr.shape) * (2 * np.pi / AREA)
    dt_rho = (rho[:, 1:] - rho[:, :-1]) * 5.
    residual = dt_rho + div
    k2 = np.array([np.sum(e*e) / np.sum((d - d.mean())**2)
                   for e, d in zip(residual, dt_rho)])
    return dict(rho=rho, jr=jr, jphi=jphi, div=div, dt_rho=dt_rho, residual=residual, k2=k2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/collective/stage2"))
    parser.add_argument("--folder", type=Path, default=ARCHIVES)
    args = parser.parse_args()
    kernels = _kernels()
    maxima = {}
    for series in (1, 2, 3):
        for n in range(16, 31):
            label = f"S{series}_N{n}"
            with np.load(args.out / "fields" / f"{label}.npz", allow_pickle=False) as data:
                expected = {}
                if (series, n) in SPOT:
                    expected = raw(series, n, args.folder)
                    predicted = recompute(expected, kernels)
                    print(label, "K2 (cw, ccw) from tracks:", *predicted["k2"])
                else:
                    predicted = recompute(data, kernels)
                expected.update(predicted)
                for key, values in expected.items():
                    actual = data[key]
                    if (actual.shape != values.shape
                            or not np.allclose(actual, values, atol=1e-6, rtol=0)):
                        raise ValueError(f"{label} {key} mismatch")
                    maxima[key] = max(maxima.get(key, 0.), np.abs(actual - values).max())
    print("45 records × 2 signs, 3 track checks. Max absolute errors:")
    for key, value in maxima.items():
        print(f"{key}: {value:.3e}")


if __name__ == "__main__":
    main()
