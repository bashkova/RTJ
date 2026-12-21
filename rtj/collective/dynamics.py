"""Dynamic observables for stage 1 on the 0.2 s sampling grid.

Statistics keep their original time anchors. Resampling gives multiplicities
to these anchors, so a change of block cannot create a transition, a long
displacement, or a new contact episode.
"""

import numpy as np


def _divide(num, den):
    """Leave a missing measurement undefined, including in resampled data."""
    out = np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), np.nan)
    return np.divide(num, den, out=out, where=den > 0)


def _complete_events(inside, valid, links):
    """Entry times and lengths in samples, with both outside states observed.

    The inputs are boolean arrays of shape (time, pair). Invalid samples
    censor *both* neighbouring runs. A contact across a gap cannot qualify
    by joining its two observed pieces.
    """
    padded = np.pad((inside & valid).T, ((0, 0), (1, 1)))
    changes = np.diff(padded.astype(np.int8), axis=1)
    pairs, starts = np.nonzero(changes == 1)
    ends = np.nonzero(changes == -1)[1]
    observed = np.pad(valid.T, ((0, 0), (1, 1)))
    complete = observed[pairs, starts] & observed[pairs, ends + 1]
    # links[t] certifies all native frames between t-1 and t. A gap
    # inside a sampled run also censors it even if both endpoints are good.
    missed = np.pad(np.cumsum(~links.T, axis=1), ((0, 0), (1, 1)), mode="edge")
    missed[:, 0] = 0
    complete &= missed[pairs, ends + 1] == missed[pairs, starts]
    return starts[complete], (ends - starts)[complete]


def _duration_quantiles(starts, lengths, weights):
    """Linear quartiles of complete events replicated by entry-frame count."""
    if len(starts) == 0:
        return np.full((len(weights), 3), np.nan)
    values, bins = np.unique(lengths, return_inverse=True)
    by_time = np.zeros((weights.shape[1], len(values)))
    np.add.at(by_time, (starts, bins), 1)
    cumulative = np.cumsum(weights @ by_time, axis=1)
    count = cumulative[:, -1]
    result = np.empty((len(weights), 3))
    for k, q in enumerate((0.25, 0.5, 0.75)):
        rank = (count - 1) * q
        a = (cumulative > np.floor(rank)[:, None]).argmax(axis=1)
        b = (cumulative > np.ceil(rank)[:, None]).argmax(axis=1)
        result[:, k] = values[a] + (values[b] - values[a]) * (rank - np.floor(rank))
    result[count == 0] = np.nan
    return result


def _estimate(param, subgroup, estimates, n_frames, x=None):
    """The first estimate is the observation. The rest are bootstrap draws."""
    finite = estimates[1:][np.isfinite(estimates[1:])]
    lo, hi = np.quantile(finite, [0.025, 0.975]) if finite.size else (np.nan, np.nan)
    row = dict(param=param, subgroup=subgroup, value=float(estimates[0]),
               lo=float(lo), hi=float(hi), n_frames=int(n_frames))
    if x is not None:
        row["x"] = float(x)
    return row


def _contacts(pos, valid, spin, links, weights, dt, diameter):
    """Every valid pair transition contributes dt seconds of exposure."""
    result = []
    i, j = np.triu_indices(len(spin), 1)
    space = pos[:, i] - pos[:, j]
    inside = np.sum(space * space, axis=-1) < (1.10 * diameter) ** 2
    observed = valid[:, i] & valid[:, j]
    pair_steps = links[:, i] & links[:, j]
    entry = inside & pair_steps
    entry[1:] &= ~inside[:-1]
    same = spin[i] == spin[j]
    for name, mask in (("all", np.ones_like(same)), ("same", same), ("diff", ~same)):
        exposure = pair_steps[:, mask].sum(axis=1)
        events = entry[:, mask].sum(axis=1)
        rate = _divide(60.0 * (weights @ events), dt * (weights @ exposure))
        result.append(_estimate("P8", name, rate, np.count_nonzero(exposure)))
        starts, lengths = _complete_events(
            inside[:, mask], observed[:, mask], pair_steps[:, mask]
        )
        quartiles = _duration_quantiles(starts, lengths, weights) * dt
        n_starts = np.unique(starts).size
        for key, estimates in zip(("q25", "median", "q75"), quartiles.T):
            result.append(_estimate("P9", f"{name}_{key}", estimates, n_starts))
    return result


def _orbit(pos, valid, missed, weights):
    """Use ten consecutive samples per centre. Retain the final timestamp."""
    t, n, _ = pos.shape
    samples = 10
    k = samples - 1
    centres = np.zeros_like(pos)
    usable = np.zeros_like(valid)
    if t >= samples:
        centres[k:] = np.lib.stride_tricks.sliding_window_view(
            pos, samples, axis=0
        ).mean(axis=-1)
        usable[k:] = valid[:-k] & (missed[k:] == missed[:-k])
    centres[~usable] = 0.0
    radii = np.linalg.norm(centres, axis=-1)
    counts = weights @ usable
    total = counts.sum(axis=1)
    mean_radius = _divide(weights @ radii.sum(axis=1), total)

    # Calculate trace(Cov) separately for each robot before averaging.
    square = np.sum(centres ** 2, axis=-1)
    variance = _divide(weights @ square, counts)
    for axis in (0, 1):
        variance -= _divide(weights @ centres[:, :, axis], counts) ** 2
    per_robot = _divide(np.nansum(np.maximum(variance, 0), axis=1),
                        (counts > 0).sum(axis=1))
    frame_count = np.count_nonzero(usable.any(axis=1))
    scalars = [_estimate("P14", "mean_radius", mean_radius, frame_count),
               _estimate("P14", "variance", per_robot, frame_count)]

    # Unit-width bins in cm. A radius exactly at 18 belongs to the last bin.
    bins = np.zeros((t, 18))
    ti, ri = np.nonzero(usable)
    which = np.minimum(17, np.floor(radii[ti, ri]).astype(int))
    np.add.at(bins, (ti, which), 1)
    density = _divide(weights @ bins, total[:, None])
    curves = [_estimate("P14", "radial_pdf", y, frame_count, x=b + 0.5)
              for b, y in enumerate(density.T)]
    return scalars, curves


def dynamics(pos, valid, spin, weights, radius=17.565, step_valid=None):
    """Return stage 1 scalar rows and long-format curves for one recording.

    pos is (time, robot, xy) in cm, valid is the point mask, spin is
    −1 for clockwise or +1 for counterclockwise. weights is (draw, time)
    with block-bootstrap multiplicities. step_valid[t] additionally tests
    the raw-frame span ending at t, including every skipped native sample.
    """
    dt, diameter = 0.2, 4.87
    pos = np.asarray(pos, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    spin = np.asarray(spin)
    t, n = valid.shape
    if t == 0 or pos.shape != (t, n, 2) or spin.shape != (n,):
        raise ValueError("Expected a non-empty time axis and one spin per robot")
    weights = np.vstack([np.ones(t), np.asarray(weights, dtype=float)])
    pos = np.where(valid[..., None], pos, 0.0)
    links = valid.copy()
    links[0] = False
    links[1:] &= valid[:-1]
    if step_valid is not None:
        links &= np.asarray(step_valid, dtype=bool)
    missed = np.cumsum(~links, axis=0)

    vel = np.zeros_like(pos)
    vel[1:] = np.diff(pos, axis=0) / dt
    vel[~links] = 0
    speed = np.linalg.norm(vel, axis=-1)
    radial = np.linalg.norm(pos, axis=-1)
    cross = pos[..., 0] * vel[..., 1] - pos[..., 1] * vel[..., 0]
    momentum = _divide(cross.sum(axis=1), radius * speed.sum(axis=1))
    defined = np.isfinite(momentum)
    angular = _divide(weights @ np.where(defined, momentum, 0.0), weights @ defined)
    scalars = [_estimate("P6", "all", angular, defined.sum())]
    curves = []

    wall = links & (radial > radius - 0.25 * diameter)
    azimuthal = np.divide(cross, radial, out=np.zeros_like(cross), where=wall)
    for group, sign in (("cw", -1), ("ccw", 1)):
        mask = wall & (spin == sign)
        flow = _divide(weights @ (azimuthal * mask).sum(axis=1),
                       weights @ mask.sum(axis=1))
        scalars.append(_estimate("P7", group, flow, mask.any(axis=1).sum()))

    scalars.extend(_contacts(pos, valid, spin, links, weights, dt, diameter))
    for sec in (0.2, 1, 5, 10, 20):
        lag = round(sec / dt)
        # Match complete original spans. Both statistics have the same
        # left anchor, but velocity at the left endpoint needs an extra step.
        ok = valid[:-lag] & (missed[lag:] == missed[:-lag])
        displacement = pos[lag:] - pos[:-lag]
        dist2 = (displacement * displacement).sum(axis=2)
        w = weights[:, :-lag]
        msd = _divide(w @ (dist2 * ok).sum(axis=1), w @ ok.sum(axis=1))
        pair = links[:-lag] & ok
        dot = (vel[:-lag] * vel[lag:]).sum(axis=2)
        corr = _divide(w @ (dot * pair).sum(axis=1),
                       w @ (speed[:-lag] ** 2 * pair).sum(axis=1))
        for key, values, active in (("P11", msd, ok), ("P12", corr, pair)):
            count = active.any(axis=1).sum()
            scalars.append(_estimate(key, f"lag_{sec}s", values, count))
            curves.append(_estimate(key, "all", values, count, x=sec))

    pooled = _divide(weights @ speed.sum(axis=1), weights @ links.sum(axis=1))
    scalars.append(_estimate("P13", "all", pooled, links.any(axis=1).sum()))
    orbit, radial_pdf = _orbit(pos, valid, missed, weights)
    return scalars + orbit, curves + radial_pdf
