"""Transfer calibration from earlier recordings of the same physical robot.

Run python -m cutoff.prior after the interaction law has been frozen.
The primary table uses every admissible earlier stage. The sensitivity table
restricts the calibration sources to N=1..5. Spin terms are intentionally
missing: the radial predictor uses only translational coefficients.
"""
import argparse
import numpy as np
import pandas as pd

from rtj.rule import config as cfg
from .data import GAP, ROOT, OUT, free


SMALL = (1, *cfg.TRAIN)
SOURCES = tuple(n for n in range(1, max(cfg.TEST))
                if n not in (*cfg.TEST, *cfg.RESERVE))
VELOCITY = ('rho', 'heading', 'lateral', 'sigma_v')


def estimate(obs):
    """Fit the same two-axis model as own._calibrate, without fitting spin."""
    audit = dict(n_free=len(obs), rank=np.nan, status='too_few',
                 **dict.fromkeys(VELOCITY, np.nan))
    if len(obs) < cfg.OWN_MIN:
        return audit
    x = np.column_stack([obs[:, k:k+2].ravel() for k in (1, 7, 9)])
    y = obs[:, 3:5].ravel()
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return dict(audit, status='nonfinite')
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    audit['rank'] = rank
    if rank != 3:
        return dict(audit, status='rank')
    sigma = np.sqrt((y - x @ beta).reshape(-1, 2).var(axis=0).mean())
    audit.update(zip(VELOCITY, (*beta, sigma)))
    if not np.isfinite([*beta, sigma]).all():
        return dict(audit, status='nonfinite')
    return dict(audit, status='ok' if abs(beta[0]) < 1 else 'unstable')


def source_table():
    from rtj.io.sweeps import load_stage
    from rtj.rule.tracks import prepare
    rows = []
    for s in (1, 2, 3):
        for n in SOURCES:
            if n in SMALL:
                track = cfg.load_track(ROOT, s, n)
            else:
                track, _, _ = prepare(load_stage(s, n), s)
            assert (int(track['series']), int(track['n'])) == (s, n)
            for rid, sign, obs in free(track, gap=GAP):
                rows.append(dict(series=s, n=n, robot=rid, sign=sign,
                                 **estimate(obs)))
        print(f'S{s} calibration sources ready', flush=True)
    return pd.DataFrame(rows)


def target_ids():
    """Read the identity and chirality arrays only. No test velocities enter."""
    rows = []
    for s in (1, 2, 3):
        for n in cfg.TEST:
            with np.load(cfg.track_path(ROOT, s, n), allow_pickle=False) as t:
                if (int(t['series']), int(t['n'])) != (s, n):
                    raise ValueError(f'Wrong track for S{s} N{n}')
                for rid, sign in zip(t['robot_ids'], t['sign'], strict=True):
                    rows.append(dict(series=s, n=n, robot=int(rid), sign=int(sign)))
    return pd.DataFrame(rows)


def choose(sources, targets, small_only=False):
    """Choose one stage, never combine drivers or aggregate across IDs."""
    stages = SMALL if small_only else SOURCES
    ok = sources.loc[(sources.status == 'ok') & sources.n.isin(stages)]
    if not ((ok.n_free >= cfg.OWN_MIN) & (ok.rho.abs() < 1) & (ok['rank'] == 3)).all():
        raise ValueError('Unreliable parameters marked usable')
    if not np.isfinite(ok[list(VELOCITY)].to_numpy()).all():
        raise ValueError('Missing velocity parameters marked usable')
    valid = {(s, rid): df.sort_values('n')
             for (s, rid), df in ok.groupby(['series', 'robot'])}
    out = []
    for row in targets.to_dict('records'):
        z = valid.get((row['series'], row['robot']))
        if z is not None:
            z = z[z.n < row['n']]
        fit = dict.fromkeys(VELOCITY, np.nan)
        src, count = np.nan, 0
        if z is not None and not z.empty:
            prior = z.iloc[-1]
            if prior.sign != row['sign']:
                raise ValueError(f'Inconsistent spin sign for {row}')
            src, count = int(prior.n), int(prior.n_free)
            fit = {k: prior[k] for k in VELOCITY}
        out.append(dict(**row, source_n=src, n_used=count, **fit,
                        kappa=np.nan, omega=np.nan, sigma_spin=np.nan))
    return pd.DataFrame(out)


def run(reuse=False):
    from .select import verify
    verify()
    path = OUT / 'prior_sources.csv'
    if reuse:
        src = pd.read_csv(path, float_precision='round_trip')
    else:
        src = source_table()
    targets = target_ids()
    for df, sizes in [(src, SOURCES), (targets, cfg.TEST)]:
        if (df.duplicated(['series', 'n', 'robot']).any() or
                df.groupby(['series', 'n']).size().to_dict()
                != {(s, n): n for s in (1, 2, 3) for n in sizes}):
            raise ValueError('Unexpected or missing robot IDs')
    print(src.status.value_counts().to_dict(), flush=True)
    if not reuse:
        src.to_csv(path, index=False)
    for small, name in [(False, 'prior'), (True, 'prior_small')]:
        params = choose(src, targets, small_only=small)
        print(name, params.groupby(['series','n']).rho.count().to_dict(), flush=True)
        params.to_csv(OUT / (name + '.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse', action='store_true',
                        help='Use the archived prior_sources.csv instead of reading raw stages')
    run(parser.parse_args().reuse)
