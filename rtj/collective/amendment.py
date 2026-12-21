"""Post-review comparison of stage 1 time averages with expected static controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist

from .stage1 import HERE, FROZEN, SHA, save  # also limits BLAS thread count
import numpy as np
import pandas as pd

from rtj.io.sweeps import ARCHIVES, download
from .geometry import (D, PAIR_EDGES, RADIAL_EDGES, _cluster_totals, _divide,
                       _frames, _histogram)
from .null_model import reference_hist, rsa
from .tracks import block_weights, records, sample

PROTOCOL = HERE / "results/collective/stage1_v11/protocol.json"
DIGEST = "8940bdc8fcaf88e86c325db12d8e272c273038574c3569f4953b21ee675c47b1"
RADIUS = 17.565
PAIR = (PAIR_EDGES[1:] + PAIR_EDGES[:-1]) / 2
ANNULI = (RADIAL_EDGES[1:] + RADIAL_EDGES[:-1]) / 2
SHELL = PAIR < 1.30
P1 = slice(6, 6 + len(PAIR))
P2 = slice(P1.stop, P1.stop + len(ANNULI))
Z = NormalDist().inv_cdf(.975)
Z_PEAK = NormalDist().inv_cdf(1 - .025 / SHELL.sum())
MISSING = np.nan


def totals(pos, valid, spin):
    """Additive numerators per frame, before any normalization or peak selection."""
    i, j, r, d, pairs, edges = _frames(pos, valid)
    cluster, large = _cluster_totals(valid, edges, i, j)
    same = edges[:, spin[i] == spin[j]].sum(1)
    wall = (r > round(RADIUS - .25 * D, 12)) & valid
    return np.column_stack((np.where(valid, r, 0).sum(1), wall.sum(1),
                            cluster, large, edges.sum(1), same,
                            _histogram(d, pairs, PAIR_EDGES),
                            _histogram(r, valid, RADIAL_EDGES)))


def probabilities(spin, valid):
    """Exact random label match probability among each row of live robots."""
    n = valid.sum(axis=1)
    plus = valid[:, spin > 0].sum(axis=1)
    minus = n - plus
    return _divide(plus * (plus-1) + minus * (minus-1), n * (n-1))


def divisors(valid, ref):
    n = valid.sum(1)
    pairs = n * (n-1) / 2
    return np.column_stack((n, n, n, n, pairs, np.ones_like(n),
                            pairs[:, None] * ref,
                            n[:, None] * np.pi * np.diff(RADIAL_EDGES**2)))


def peak(g):
    shell = g[..., SHELL]
    index = np.argmax(np.where(np.isfinite(shell), shell, -np.inf), axis=-1)
    high = np.take_along_axis(shell, np.asarray(index)[..., None], axis=-1)[..., 0]
    return high, np.where(high > 0, PAIR[index], np.nan)


def _observations(values, valid, ref, weights, center):
    w = np.vstack((np.ones(len(values)), weights))
    num = w @ values
    den = w @ divisors(valid, ref)
    den[:, 5] = num[:, 4]
    obs = _divide(num, den)
    height, where = peak(obs[:, P1])
    obs = np.column_stack((obs, obs[:, 5] - center, height, where))
    result = []
    for row in obs.T:
        nonempty = row[1:][np.isfinite(row[1:])]
        ci = np.quantile(nonempty, [.025, .975]) if nonempty.size else (np.nan, np.nan)
        result.append((row[0], *ci))
    return result


@dataclass
class Control:
    """MC mean and the variance of that mean, both in pooled count units."""
    num: np.ndarray
    var: np.ndarray
    cov_same_total: float

    def estimates(self, valid, ref, center):
        den = divisors(valid, ref).sum(0)
        den[5] = self.num[4]
        value = _divide(self.num, den)
        variance = self.var.copy()
        q = value[5]
        # Delta method for the ratio sum(E[same]) / sum(E[contacts]).
        variance[5] += q*q*variance[4] - 2*q*self.cov_same_total
        se = _divide(np.sqrt(np.maximum(0, variance)), den)
        result = [(m, e, m-Z*e, m+Z*e) for m, e in zip(value, se)]
        result.append((q-center, se[5], q-center-Z*se[5], q-center+Z*se[5]))
        return result + peak_bounds(value[P1], se[P1])


def peak_bounds(g, se):
    """Propagate a simultaneous first-shell band through max and argmax."""
    if not np.isfinite(g[SHELL]).all():
        return [(MISSING,) * 4] * 2
    high, where = peak(g)
    lower = (g-Z_PEAK*se)[SHELL].max()
    upper = (g+Z_PEAK*se)[SHELL]
    choices = PAIR[SHELL][upper >= lower]
    pos = (where, MISSING, choices.min(), choices.max()) if high > 0 else (MISSING,) * 4
    return [(high, MISSING, lower, upper.max()), pos]


def rsa_bank(k, count=10000):
    """Independent ensembles indexed by observed live population, shared by series."""
    positions, attempts = rsa(k, RADIUS, D, 110000+k, configs=count, max_attempts=20000)
    if positions is None:
        raise RuntimeError(f"RSA quota of {count} not reached for k={k} after {attempts}")
    spin = np.ones(k, dtype=int)
    raw = np.vstack([totals(block, np.ones(block.shape[:2], bool), spin)
                     for block in np.array_split(positions, (count+511)//512)])
    return k, (raw.mean(0), raw.var(0, ddof=1)/count, attempts, count)


def mix_rsa(bank, valid, spin):
    """Replicate layouts by k only once. Reuse across frames is not replication."""
    pk = probabilities(spin, valid)
    live = valid.sum(1)
    mu = np.zeros(P2.stop)
    var = np.zeros_like(mu)
    cov = 0.
    for k in np.unique(live[live > 0]):
        avg, uncertainty, _, _ = bank[k]
        group = live == k
        w = np.full(P2.stop, group.sum(), dtype=float)
        # Bank label slots are exchangeable. Column 5 initially counts all contacts.
        w[5] = np.nansum(pk[group])
        mu += avg*w
        var += uncertainty*w**2
        cov += uncertainty[4] * w[4] * w[5]
    return Control(mu, var, cov)


def frame_control(raw, success):
    """Independent restarts within each frame. Retain the original time support."""
    n = success.sum(0)
    keep = n >= 2
    raw = np.where(success[:, :, None], raw, 0.)
    mean = raw.sum(0) / np.maximum(n, 1)[:, None]
    diff = np.where(success[:, :, None], raw-mean, 0.)
    denom = np.maximum(1, n*(n-1))
    var = (diff**2).sum(0) / denom[:, None]
    cov = (diff[:, :, 4]*diff[:, :, 5]).sum(0) / denom
    return Control(mean[keep].sum(0), var[keep].sum(0), cov[keep].sum()), keep


def angle_control(pos, valid, spin, seed, repeats=8):
    from .angle_model import draw_angles

    radii = np.where(valid, np.linalg.norm(pos, axis=2), np.nan)
    layouts, diagnostics = draw_angles(radii, repeats, np.random.default_rng(seed))
    success = ~diagnostics["failed"]
    live = valid[None, :, :] & success[:, :, None]
    assert np.array_equal(np.isfinite(layouts).all(3), live)
    expected = np.broadcast_to(radii, live.shape)[live]
    actual = np.linalg.norm(layouts[live], axis=1)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-8)
    raw = np.stack([totals(np.nan_to_num(x), ok, spin)
                    for x, ok in zip(layouts, live, strict=True)])
    control, keep = frame_control(raw, success)
    info = dict(n_frames=len(pos), n_attempts=success.size,
                n_success=int(success.sum()), dropped_frames=int((~keep).sum()),
                out_of_arena=int((radii > RADIUS).sum()),
                valid_positions=int(valid.sum()), lost_positions=int(valid[~keep].sum()))
    for key, flag in diagnostics.items():
        info[key] = int(flag.sum())
        info[key+"_fraction"] = flag.mean()
    # Full-support sensitivity bounds, not a surrogate angle distribution.
    total = valid.sum()
    info["share_ge3_min"] = control.num[3]/total
    info["share_ge3_max"] = (control.num[3]+valid[~keep].sum())/total
    return control, keep, info


def permutation(pos, valid, spin, seed, draws=10000):
    i, j, *_, contact = _frames(pos, valid)
    freq = contact.sum(0)
    if not freq.sum():
        return (MISSING,) * 4
    rng = np.random.default_rng(seed)
    match = np.empty(draws)
    for start in range(0, draws, 512):
        n = min(draws-start, 512)
        shuffled = rng.permuted(np.broadcast_to(spin, (n, len(spin))), axis=1)
        match[start:start+n] = ((shuffled[:, i] == shuffled[:, j]) @ freq) / freq.sum()
    mu, se = match.mean(), match.std(ddof=1)/np.sqrt(draws)
    return mu, se, mu-Z*se, mu+Z*se


def labels():
    return ([("P2", "mean_radius", MISSING), ("P3", "all", MISSING),
             ("P4", "mean_size", MISSING), ("P4", "share_ge3", MISSING),
             ("P10", "all", MISSING), ("P5", "same_share", MISSING)]
            + [("P1", "all", x) for x in PAIR] + [("P2", "all", x) for x in ANNULI]
            + [("P5", "all", MISSING), ("P1", "peak_height", MISSING),
               ("P1", "peak_position", MISSING)])


def compare(label, obs, estimate, model):
    param, subgroup, x = label
    point, lo, hi = obs
    mean, se, low, high = estimate
    centered = param == "P5" and subgroup == "all"
    ratio = point/mean if mean > 0 and not centered else MISSING
    fixed = model == "angles" and param in ("P2", "P3")

    def sign(left, right):
        if not np.isfinite([point, lo, hi, left, right]).all():
            return MISSING
        if fixed:  # no angular degrees of freedom in radial summaries
            return 0
        return int(lo > right) - int(hi < left)

    return dict(model=model, param=param, subgroup=subgroup, x=x,
                value=point, lo=lo, hi=hi, null_mean=mean, mc_se=se,
                mc_lo=low, mc_hi=high, ratio=ratio, fixed=fixed,
                direction_mean=sign(mean, mean), direction=sign(low, high))


def evaluate(series, pos, valid, spin, bank, ref):
    n = len(spin)
    sid = series * 100 + n
    meta = dict(recording=f"S{series}_N{n}", series=series, N=n)
    raw = totals(pos, valid, spin)
    weights = block_weights(len(pos), 20261221+sid)
    center = probabilities(spin, np.ones((1, n), bool))[0]
    observed = _observations(raw, valid, ref, weights, center)
    angle, keep, status = angle_control(pos, valid, spin, 120000+sid)
    status.update(meta)
    angular = valid & keep[:, None]
    matched = observed if keep.all() else _observations(
        raw * keep[:, None], angular, ref, weights, center)
    static = mix_rsa(bank, valid, spin)
    output = []
    for model, null, obs, mask in (
        ("rsa", static, observed, valid),
        ("angles", angle, matched, angular)
    ):
        full = model == "rsa" or keep.all()
        stats = null.estimates(mask, ref, center)
        for label, point, est in zip(labels(), obs, stats, strict=True):
            output.append(dict(**meta, full_support=full, n_positions=int(mask.sum()),
                               **compare(label, point, est, model)))
    mu, se, lo, hi = permutation(pos, valid, spin, 130000+sid)
    status.update(permutation_exact=center, permutation_mc=mu, permutation_se=se)
    for idx, ctl in ((5, (mu, se, lo, hi)), (-3, (mu-center, se, lo-center, hi-center))):
        output.append(dict(**meta, full_support=True, n_positions=int(valid.sum()),
                           **compare(labels()[idx], observed[idx], ctl, "permutation")))
    return output, status


def agreement(df):
    """Report label agreement without changing the registered target list."""
    rows = []
    for key, group in df.groupby(["model", "param", "subgroup", "N"], sort=False):
        group = group.sort_values("series")
        if list(group.series) != [1, 2, 3]:
            raise ValueError(f"Expected three series for {key}")
        row = dict(zip(("model", "param", "subgroup", "N"), key))
        row["full_support"] = group.full_support.all()
        for col in ("direction_mean", "direction"):
            signs = group[col].values
            for s, d in enumerate(signs, start=1):
                row[f"{col}_S{s}"] = d
            row[f"common_{col}"] = int(signs[0]) if row["full_support"] and (
                (signs == 1).all() or (signs == -1).all()) else 0
        rows.append(row)
    return pd.DataFrame(rows)


def run(out, data, workers):
    if sha256(PROTOCOL.read_bytes()).hexdigest() != DIGEST or sha256(FROZEN.read_bytes()).hexdigest() != SHA:
        raise ValueError("Check stage 1 protocols")
    cfg = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if cfg["frozen_stage3_target"] != ["P4.share_ge3"]:
        raise ValueError("Stage 3 endpoint is unchanged")
    download(data)
    out.mkdir(parents=True, exist_ok=True)
    ref = reference_hist(RADIUS)
    rows, diagnostics = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        bank = dict(pool.map(rsa_bank, range(1, 31)))
        print("RSA complete", flush=True)
        futures = []
        for series in (1, 2, 3):
            for record in records(data, series):
                pos, valid, spin, *_ = sample(*record)
                futures.append(pool.submit(evaluate, series, pos, valid, spin, bank, ref))
        for future in futures:
            result, info = future.result()
            rows.extend(result)
            diagnostics.append(info)
            print(info["recording"], info["n_success"], info["dropped_frames"], flush=True)
    all_rows = pd.DataFrame(rows)
    scalars = all_rows[all_rows.x.isna()].drop(columns="x")
    save(scalars, out/"effects.csv")
    save(all_rows[all_rows.x.notna()], out/"profiles.csv")
    save(agreement(scalars), out/"agreement.csv")
    save(pd.DataFrame(diagnostics).sort_values(["series", "N"]), out/"angle_diagnostics.csv")
    save(pd.DataFrame([dict(k=k, attempts=a, successes=s, failed_fraction=1-s/a)
                       for k, (_, _, a, s) in bank.items()]), out/"rsa_diagnostics.csv")
    p4 = scalars.loc[scalars.subgroup == "share_ge3"].copy()
    save(p4, out/"p4_ratios.csv")
    plot_ratio(p4, out/"p4_ratios.png")
    # Additional post-hoc check, not used to determine any direction above.
    from .angle_sensitivity import run as angle_sensitivity
    angle_sensitivity(data, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "runs/collective/stage1_v11")
    parser.add_argument("--data", type=Path, default=ARCHIVES)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.out, args.data, args.workers)


def plot_ratio(frame, filename):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = Figure(figsize=(13, 6.5), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.073, .93, "Доля роботов в контактных группах из трёх и более",
             fontsize=18, fontweight="bold", color="#163047")
    fig.text(.073, .865, "Наблюдаемая доля, делённая на среднее по нулевой модели",
             color="#3e5264", fontsize=13)
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.075, right=.979, top=.70, bottom=.23, wspace=.105)
    colors = ("#006599", "#B85310", "#237E62")
    markers = ("o", "s", "^")
    handles = [Line2D([], [], color=c, marker=m, lw=1.2, label=f"Серия {s}")
               for s, (c, m) in enumerate(zip(colors, markers), 1)]
    handles.append(Line2D([], [], color="#636d75", ls="--", label="Совпадение со средним"))
    handles.append(Patch(color="#dbede7", label="Избыток во всех трёх сериях"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.064, .80), ncol=5,
               columnspacing=1.5, frameon=False)
    agree = agreement(frame)
    for ax, model in zip(axes, ("rsa", "angles")):
        ax.set_title("Последовательная укладка дисков" if model == "rsa" else
                     "Случайные углы при заданных радиусах", fontsize=12, pad=10)
        positive = agree[(agree.model == model) & (agree.common_direction == 1)]
        for n in positive.N:
            ax.axvspan(n-.5, n+.5, color="#dbede7", linewidth=0, zorder=0)
        ax.axhline(1., color="#636d75", ls="--", zorder=1, lw=1.1)
        for series, (color, marker) in enumerate(zip(colors, markers), 1):
            q = frame.loc[(frame.model == model) & (frame.series == series)].sort_values("N")
            ax.plot(q.N, q.ratio, color=color, lw=1.1, marker=marker, ms=4, zorder=2)
            missing = q[~q.full_support]
            ax.scatter(missing.N, missing.ratio, edgecolors=color, facecolors="white",
                       marker=marker, s=22, zorder=3)
        ax.set_xticks([3, 5, 10, 15, 20, 25, 30])
        ax.set_xlim(2.4, 30.6)
        ax.set_xlabel("Число роботов, N", labelpad=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Отношение долей", labelpad=7)
    axes[0].set_yscale("symlog", base=2, linthresh=1., linscale=.75)
    axes[0].set_yticks([0., .5, 1., 2., 4., 8., 16., 32.],
                       labels=["0", "0,5", "1", "2", "4", "8", "16", "32"])
    axes[0].set_ylim(-.12, 34.)
    fig.text(.073, .086, "Единица повтора — серия (n = 3). Заливка отмечает превышение с учётом обоих 95%-х интервалов.",
             fontsize=10, color="#3e5264")
    fig.text(.073, .041, "Выше 1 шкала логарифмическая. Пустой маркер означает потерю одного кадра. При нулевом знаменателе точка пропущена.",
             fontsize=10, color="#3e5264")
    fig.savefig(filename, dpi=160)


if __name__ == "__main__":
    main()
