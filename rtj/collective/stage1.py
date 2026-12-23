"""Stage 1 only. One command rebuilds all internal tables and plots."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rtj.io.sweeps import ARCHIVES, download
from .tracks import sample, records, block_weights, external
from .geometry import geometry
from .dynamics import dynamics
from .null_model import reference_hist, null_model, rsa

HERE = Path(__file__).resolve().parents[2]
FROZEN = HERE / "results/collective/stage1/protocol.json"
SHA = "6c2d93f70288e5bc7755908fdd03ac2240f86afa4da5b1d1cc9e5c4881852e11"
NA = np.nan


def save(df, file):
    df.to_csv(file, index=False, float_format="%.12g", lineterminator="\n")


def key(row):
    return row["param"], row["subgroup"], round(row.get("x", -1), 8)


def controls(n, radius, reference):
    scalars, bins, status = null_model(n, reference, radius)
    lookup = {key(v): {k: v[k] for k in ("null_mean", "null_lo", "null_hi")}
              for v in scalars + bins}
    first = [(q["x"], q["null_mean"]) for q in bins if q["param"] == "P1"
             and q["x"] < 1.3 and np.isfinite(q["null_mean"])]
    x, y = max(first, key=lambda a: a[1]) if first else (NA, NA)
    status.update(N=n, radius_cm=radius, pooled_height=y,
                  pooled_position=x if y > 0 else NA)
    positions = rsa(n, radius, 4.87, 422+n)[0] if status["status"] == "ok" else None
    return lookup, status, positions


def sorting_control(positions, spin, seed):
    """Same P5 on RSA, with observed label counts and relabelled disk indices."""
    if positions is None or len(spin) < 2:
        return dict(rsa_value=NA, rsa_lo=NA, rsa_hi=NA)
    i, j = np.triu_indices(len(spin), 1)
    contact = np.linalg.norm(positions[:, i]-positions[:, j], axis=-1) < 1.10*4.87
    totals = contact.sum(axis=0)
    if not totals.sum():
        return dict(rsa_value=NA, rsa_lo=NA, rsa_hi=NA)
    shuffled = np.random.default_rng(seed).permuted(np.tile(spin, (1000, 1)), axis=1)
    dist = (shuffled[:, i] == shuffled[:, j]).astype(float) @ totals / totals.sum()
    avg = dist.mean()
    lo, hi = np.quantile(dist-avg, [.025, .975])
    value = np.dot((spin[i] == spin[j]).astype(float), totals) / totals.sum() - avg
    return dict(rsa_value=value, rsa_lo=lo, rsa_hi=hi)


def measure(groups, out):
    stages, scalar, curve, cache, refs = [], [], [], {}, {}
    for series, record in groups:
        pos, valid, spin, links, robots = sample(*record)
        radius, n = record[-1], len(spin)
        if radius not in refs:
            refs[radius] = reference_hist(radius)
        ref = refs[radius]
        if (radius, n) not in cache:
            cache[radius, n] = controls(n, radius, ref)
        lookup, status, positions = cache[radius, n]
        sid = series * 100 + n
        seed = 16122026 + sid
        meta = dict(recording=f"S{series}_N{n}" if series <= 3 else f"N40_PWM20_D{36+series}",
                    series=series, N=n)
        stages.extend({**meta, **q} for q in robots)
        weights = block_weights(len(pos), 20261221+sid)
        a, b = geometry(pos, valid, spin, weights, ref, radius, seed)
        c, d = dynamics(pos, valid, spin, weights, radius, links)
        for items, dest in ((a+c, scalar), (b+d, curve)):
            for q in items:
                ctl = lookup.get(key(q), dict(null_mean=NA, null_lo=NA, null_hi=NA))
                if q["param"] == "P5":
                    ctl = dict(null_mean=0. if np.isfinite(q["value"]) else NA,
                               null_lo=q.pop("perm_lo"), null_hi=q.pop("perm_hi"))
                    q.update(sorting_control(positions, spin, seed))
                dest.append({**meta, **q, **ctl})
        print(meta["recording"], len(pos), flush=True)
    diagnostics = pd.DataFrame([v[1] for v in cache.values()])
    values, curves = pd.DataFrame(scalar), pd.DataFrame(curve)
    for frame, filename in ((pd.DataFrame(stages), "stages"), (values, "order_params"),
                            (curves, "curves"), (diagnostics, "null_diagnostics")):
        save(frame, out/(filename+".csv"))
    return values, curves, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "runs/collective/stage1")
    parser.add_argument("--data", type=Path, default=ARCHIVES)
    parser.add_argument("--external-after-acceptance", action="store_true",
                        help="Separate, one-time N=40 run only after internal acceptance")
    args = parser.parse_args()
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != SHA:
        raise ValueError("Check the registered stage 1 protocol")
    protocol = json.loads(FROZEN.read_text(encoding="utf-8"))
    out = args.out
    if args.external_after_acceptance:
        out = out / "external"
        out.mkdir(exist_ok=False, parents=True)
        measure(((s, external(s+36)) for s in (4, 5)), out)
        return
    out.mkdir(exist_ok=True, parents=True)
    download(args.data)
    groups = ((s, rec) for s in (1, 2, 3) for rec in records(args.data, s))
    values, curves, controls_table = measure(groups, out)
    from .decision import assess
    from .plots import plot_all, cluster_intervals
    assess(values, controls_table, protocol, out)
    from .cluster_check import check
    sensitivity = check(values)
    save(sensitivity, out/"p4_sensitivity.csv")
    plot_all(values, curves, out/"figures")
    cluster_intervals(sensitivity, out/"figures")


if __name__ == "__main__":
    main()
