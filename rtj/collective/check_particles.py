"""Audit particle fields by a cosine/sine expansion of the reflected Gaussian.

The three spot checks start at the independent sweep loader. Production image
sums, time filters, sample masks and derivative code are not imported.
"""
import argparse
from pathlib import Path

import numpy as np

from rtj.io.sweeps import ARCHIVES, load_stage


SPOT = {(1, 16), (2, 25), (3, 30)}
L = 17.565
R = np.r_[np.arange(.5, 17.), (L + 17.) / 2]
W = np.pi * np.arange(65) / L
WEIGHTS = 2 * np.exp(-.5 * W**2) / L
WEIGHTS[0] /= 2
COS = WEIGHTS[:, None] * np.cos(np.outer(W, R))
SIN = WEIGHTS[:, None] * np.sin(np.outer(W, R))


def _smooth(x, kind):
    """Direct convolution including 20 reflected values at each end."""
    kernel = np.exp(-.5 * (np.arange(-20, 21) / 5.)**2)
    kernel /= kernel.sum()
    mode = "reflect" if kind == "samples" else "symmetric"
    padded = np.pad(x, ((20, 20), (0, 0)), mode=mode)
    if kind == "odd":
        padded[:20] *= -1
        padded[-20:] *= -1
    return np.apply_along_axis(np.convolve, 0, padded, kernel, "valid")


def _moments(z, good, links):
    """Group each sign in Fourier space before evaluating at the sample radii."""
    rad = abs(z)
    dx = np.diff(rad, axis=0)
    angle = np.angle(z[:-1] + z[1:])
    vphi = (np.diff(z, axis=0) * np.exp(-1j*angle)).imag * 5
    vphi[z[:-1] + z[1:] == 0] = 0.
    # G_even(R,x) = 1/L + (2/L) sum_m exp(-w_m²/2) cos(w_m x) cos(w_m R).
    # G_odd uses sines instead of cosines. The derivative in R acts on the
    # rightmost factor only. Compute one moment per frame, mode and sign.
    cosx = np.cos(rad[..., None] * W)
    sample = np.einsum("ti,tim->tm", good, cosx)
    cert = np.einsum("ti,tim->tm", links, np.diff(cosx, axis=0)) * 5
    tangent = np.zeros_like(cert)
    radial = np.zeros_like(cert)
    density = np.zeros_like(cert)
    nodes, weights = np.polynomial.legendre.leggauss(2)
    for node, weight in zip(nodes, weights):
        radius = rad[:-1] + (.5 + node/2) * dx
        cx = np.cos(radius[..., None] * W)
        sx = np.sin(radius[..., None] * W)
        tangent += weight/2 * np.einsum("ti,tim->tm", vphi*links, cx)
        radial += weight/2 * np.einsum("ti,tim->tm", 5*dx*links, sx)
        density += weight/2 * np.einsum("ti,tim->tm", links, cx)
    mid = np.sin((rad[:-1] + dx/2)[..., None] * W)
    midpoint = np.einsum("ti,tim->tm", 5*dx*links, mid)
    return dict(sample=sample, cert=cert, radial=radial, tangent=tangent, density=density,
                midpoint=midpoint)


def _calculate(m):
    n = _smooth(m["sample"], "samples") @ COS
    dt = _smooth(m["cert"], "odd") @ COS
    flux = _smooth(m["radial"], "odd")
    along = _smooth(m["tangent"], "even") @ COS
    matched = _smooth(m["density"], "even")
    derivative = (flux * W) @ COS
    dt_raw = m["cert"] @ COS
    all_raw = np.diff(m["sample"], axis=0) @ COS * 5
    mid_raw = (m["midpoint"] * W) @ COS
    return dict(n=n, dt_cert=dt, phi=flux @ SIN, jphi=along, div=derivative,
                dt_cert_raw=dt_raw, dt_all_raw=all_raw, source_raw=all_raw-dt_raw,
                div_raw=(m["radial"] * W) @ COS, div_mid_raw=mid_raw,
                div_mid=_smooth(mid_raw, "odd"),
                dt_all=5*np.diff(n, axis=0), source=5*np.diff(n, axis=0) - dt,
                residual=dt + derivative,
                n_link=matched @ COS, dn=-(matched * W) @ SIN,
                ddn=-(matched * W**2) @ COS)


def _raw(series, n, folder):
    rec = load_stage(series, n, folder)
    pos = rec.positions[100:]
    z = pos[..., 0] + 1j * pos[..., 1]
    theta = rec.angles[100:]
    ok = np.isfinite(theta) & (abs(z) <= 18.)
    ok[1:] &= abs(np.diff(z, axis=0)) <= .5
    spin = np.sign(np.where(ok[:-1] & ok[1:], np.diff(theta, axis=0), 0.).sum(0))
    links = np.stack([ok[k-10:k+1].all(0) for k in range(10, len(z), 10)])
    rows = []
    for sign in (-1, 1):
        ids = spin == sign
        moments = _moments(z[::10, ids], ok[::10, ids], links[:, ids])
        rows.append(_calculate(moments))
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def _q(dt, error):
    return np.array([np.sum(e*e) / np.sum((d - d.mean())**2)
                     for d, e in zip(dt, error)])


def audit(out, data):
    maxima = {}
    for series in (1, 2, 3):
        for size in range(16, 31):
            label = f"S{series}_N{size}"
            path = out / "fields" / f"{label}.npz"
            with np.load(path, allow_pickle=False) as arrays:
                if (series, size) in SPOT:
                    expected = _raw(series, size, data)
                else:
                    # Audit signs, layout, derivative and accounting identity
                    # from the stored independent parts, without using residual.
                    dt_all = np.diff(arrays["n"], axis=1)*5
                    dt = dt_all - arrays["source"]
                    expected = dict(dt_all=dt_all, dt_cert=dt, residual=dt + arrays["div"])
                expected.update(signs=np.array([-1, 1]), r=R)
                expected["k2"] = _q(expected["dt_cert"], expected["residual"])
                if (series, size) in SPOT:
                    print(label, "K2 (cw, ccw) from Fourier modes:", *expected["k2"])
                for key, values in expected.items():
                    actual = arrays[key]
                    if (actual.shape != values.shape or not np.isfinite(values).all()
                            or not np.allclose(actual, values, atol=1e-6, rtol=0)):
                        raise ValueError(f"{label} {key} mismatch")
                    maxima[key] = max(maxima.get(key, 0.), np.abs(actual - values).max())
    return maxima


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/collective/stage2_v2"))
    parser.add_argument("--data", type=Path, default=ARCHIVES)
    args = parser.parse_args()
    maxima = audit(args.out, args.data)
    print("45 records × 2 signs, 3 independent track checks. Max absolute errors:")
    for key, value in maxima.items():
        print(f"{key}: {value:.3e}")


if __name__ == "__main__":
    main()
