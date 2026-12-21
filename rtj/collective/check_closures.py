"""Audit proposed supports and held-out predictions without importing EPDE.

Each recording keeps equal weight. A thin QR factor preserves the squared
prediction error for *any* linear combination of the columns on that stage.
Using those factors, rather than normal equations, permits inexpensive direct
least-squares validation of every proposed support under 30 stage deletions.
Nothing in this module proposes terms or reruns the evolutionary search.
"""
import argparse
import csv
from itertools import combinations_with_replacement
import json
from pathlib import Path

import numpy as np


FOLDS = dict(A=3, B=2, C=1)
# The last 3 columns in a record hold the transformed diffusion predictor,
# the measured radial current, and the mirrored tangential current.
AREAL, PHI, AZIMUTH = 43, 44, 45


def _design(file):
    """Build the whole flattened design directly from particle fields."""
    with np.load(file, allow_pickle=False) as a:
        n, g, h = a["n_link"], a["dn"], a["ddn"]
        r = np.broadcast_to(a["r"], n.shape)
        wall = (17.565 - r < .25*4.87).astype(float)
        columns = [n, n[::-1], g, g[::-1], h, h[::-1], r, wall]
        for i, j in combinations_with_replacement(range(8), 2):
            if (i, j) != (7, 7):
                columns.append(columns[i]*columns[j])
        columns.extend([n/r - g, a["phi"], a["signs"][:, None, None] * a["jphi"]])
        return np.column_stack([x.ravel() for x in columns]) / np.sqrt(n.size)


def _records(out):
    factors = {}
    for series in (1, 2, 3):
        for size in range(16, 31):
            file = out/"fields"/f"S{series}_N{size}.npz"
            design = _design(file)
            if not np.isfinite(design).all():
                raise ValueError(f"{file}: nonfinite features")
            factors[series, size] = np.linalg.qr(design, mode='r')
    return factors


def _fit(train, target, rhs):
    a = train.reshape(-1, train.shape[-1])
    x = a[:, rhs]
    scale = np.linalg.norm(x, axis=0)
    if np.any(scale == 0):
        raise ValueError("Null term in candidate")
    coefficients, _, _, sv = np.linalg.lstsq(x/scale, a[:, target], rcond=None)
    if sv[-1] <= 1e-6*sv[0]:
        raise ValueError("Singular candidate")
    return coefficients/scale


def _mse(record, target, rhs, beta):
    delta = record[:, target] - record[:, rhs] @ beta
    return float(delta @ delta)


def _cross_validate(train, target, supports):
    """Leave a whole stage out for each proposed model on every fold."""
    if len(train) != 30:
        raise ValueError("Expected 30 training stages")
    scores = {}
    for rhs in sorted(set(supports)):
        if not (1 <= len(rhs) <= 6 and tuple(sorted(set(rhs))) == rhs
                and 0 <= rhs[0] and rhs[-1] < AREAL):
            raise ValueError(f"Invalid candidate {rhs}")
        errors = []
        for i, held in enumerate(train):
            beta = _fit(np.delete(train, i, 0), target, rhs)
            errors.append(_mse(held, target, rhs, beta))
        scores[rhs] = np.sqrt(np.mean(errors))
    cutoff = min(scores.values()) * 1.01
    selected = min((k for k in scores if scores[k] <= cutoff),
                   key=lambda k: (len(k), scores[k], k))
    return selected, scores, _fit(train, target, selected)


def _baseline(train, predictor):
    """Nonnegative one-column fit, switching sign for the plain gradient."""
    x = train[:, :, predictor].ravel()
    if predictor == 2:
        x = -x
    y = train[:, :, PHI].ravel()
    return max(0., float(x @ y) / float(x @ x))


def _check(maxima, label, actual, estimated):
    actual, estimated = np.asarray(actual, float), np.asarray(estimated, float)
    if actual.shape != estimated.shape or not np.allclose(actual, estimated, atol=1e-6, rtol=0):
        raise ValueError(f"{label} mismatch: reported {actual}, recomputed {estimated}")
    maxima[label] = max(maxima.get(label, 0.), float(np.abs(actual-estimated).max()))


def _stage_errors(records, held, models, area, line):
    """Predictions on 15 full held-out records, in order from N=16 to 30."""
    errors = []
    for n in range(16, 31):
        a = records[held, n]
        err = [_mse(a, target, *models[target]) for target in (PHI, AZIMUTH)]
        az0 = float(a[:, AZIMUTH] @ a[:, AZIMUTH])
        baseline = _mse(a, PHI, [AREAL], [area])
        plain = _mse(a, PHI, [2], [-line])
        errors.append([[err[0], baseline, plain], [err[1], az0, az0]])
    return np.asarray(errors)


def _score_table(out):
    index = {}
    with (out/"scores.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["fold"], row["N"], row["flux"]
            if key in index or int(row["held_series"]) != FOLDS[row["fold"]]:
                raise ValueError(f"Duplicated or mislabelled score {key}")
            index[key] = row
    if len(index) != 153:
        raise ValueError("Expected 3 folds x 17 sizes or ranges x 3 targets")
    return index


def _check_scores(scores, fold, errors, maxima):
    windows = {str(n): slice(n-16, n-15) for n in range(16, 31)}
    windows["16-30"] = slice(None)
    windows["20-30"] = slice(4, None)
    for size, keep in windows.items():
        by_target = errors[keep].mean(axis=0)
        for label, mse in zip(("Phi", "Jphi", "joint"), (*by_target, by_target.mean(axis=0))):
            row = scores[fold, size, label]
            rmse = np.sqrt(mse)
            for column, score in zip(("rmse_epde", "rmse_area", "rmse_line"), rmse):
                _check(maxima, column, row[column], score)
            _check(maxima, "gain_pct", row["gain_pct"], 100*(1 - rmse[0]/rmse[1]))


def audit(out):
    records = _records(out)
    scores = _score_table(out)
    eqs = json.loads((out/"equations.json").read_text(encoding="utf-8"))["folds"]
    candidates = json.loads((out/"candidates.json").read_text(encoding="utf-8"))["folds"]
    maxima = {}
    for fold, held in FOLDS.items():
        train = np.stack([x for (series, _), x in records.items() if series != held])
        area, line = _baseline(train, AREAL), _baseline(train, 2)
        _check(maxima, "D_area", eqs[fold]["D_area"], area)
        _check(maxima, "D_line", eqs[fold]["D_line"], line)
        models = {}
        for label, target in (("Phi", PHI), ("Jphi", AZIMUTH)):
            eq = eqs[fold][label]
            fronts = candidates[fold][label]["fronts"]
            if set(fronts) != {"42", "43", "44"} or not all(fronts.values()):
                raise ValueError(f"{fold} {label}: incomplete seed fronts")
            supports = {tuple(row["indices"]) for front in fronts.values() for row in front}
            rhs, cv, beta = _cross_validate(train, target, supports)
            seeds = sorted(int(seed) for seed, front in fronts.items()
                           if any(tuple(row["indices"]) == rhs for row in front))
            if rhs != tuple(eq["indices"]) or seeds != sorted(map(int, eq["seeds"])):
                raise ValueError(f"{fold} {label}: inconsistent selection or seeds")
            _check(maxima, "coefficients", eq["coefficients"], beta)
            _check(maxima, "cv_rmse", eq["cv_rmse"], cv[rhs])
            models[target] = (rhs, beta)
            print(f"{fold} {label}: {len(cv)} unique supports, selected {rhs}, seeds {seeds}")
        _check_scores(scores, fold, _stage_errors(records, held, models, area, line), maxima)
    return maxima


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/collective/stage2_v2"))
    args = parser.parse_args()
    maxima = audit(args.out)
    print("All 6 support choices and 153 held-out score rows checked. Max absolute errors:")
    for key, value in maxima.items():
        print(f"{key}: {value:.3e}")


if __name__ == "__main__":
    main()
