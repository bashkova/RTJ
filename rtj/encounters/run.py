"""Reproduce the retrospective inventory. Every output directory is private by default."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from . import profiles, sim, stats, tables
from .detect import BASE, DT, frame
from .bands import forecast
from .freq import frequency, distributions

SEED = 20261225
ARMS = (None, 0., .1, .2, .3)
GRID = tuple(product((1.05, 1.10, 1.15), (1.25, 1.50, 2.), (.15, .25, .35)))


def resolution(stages):
    rows = []
    for s in (1, 2, 3):
        data = []
        for n in range(1, 11):
            st = stages[s, n]
            v = st.native_valid
            radii = np.linalg.norm(st.native_pos, axis=2)
            data.append(np.diff(radii, n=2, axis=0)[v[2:] & v[1:-1] & v[:-2]])
        x = np.concatenate(data)
        sigma = 1.4826 * np.median(np.abs(x - np.median(x))) / np.sqrt(3.)
        if not np.isfinite(sigma):
            raise ValueError('Missing radial resolution')
        rows.append(dict(series=s, native_triples=len(x), sigma=sigma, threshold=3*sigma))
    return pd.DataFrame(rows)


def inventory(stages, sigma, robots, key):
    raw = pd.concat([frame(st, st.pos[None], st.angle[None], key, sigma[s], observed=True)
                     for (s, n), st in sorted(stages.items()) if n >= 2], ignore_index=True)
    ref = robots.set_index(['series', 'marker'])
    raw['profiles'] = True
    for num in ('1', '2'):
        lookup = pd.MultiIndex.from_arrays([raw.series, raw['id'+num]])
        matched = ref.loc[lookup]
        raw['pid'+num] = matched.physical_id.astype(str).to_numpy()
        raw['profiles'] &= matched.profile_valid.to_numpy()
    raw['event'] = np.arange(len(raw))
    raw['mu'] = 'obs'
    return raw


def selected(df):
    return df[df.isolated & df.zone.isin(['inner', 'wall']) & df.n.le(10)].copy()


def emit(df, out, name):
    df.to_csv(out/(name+'.csv'), index=False, float_format='%.12g')


def simulate(stages, sigma, fitted, raw):
    real = selected(raw)
    real = real.loc[real.profiles]
    roster, tests, bands = [], [], []
    for (s, n), st in sorted(stages.items()):
        if n > 10:
            continue
        obs = real[real.series.eq(s) & real.n.eq(n)]
        if len(obs):
            bands.append(forecast(st, fitted, st.pos[None], st.angle[None],
                                  obs, sigma[s], [SEED, s, n, 99]))
        for arm, mu in enumerate(ARMS):
            batch = sim.full(st, fitted, [SEED, s, n, arm], repeats=200 if arm == 0 else 100, mu=mu)
            if arm == 0:
                seconds = (len(st.pos)-1)*DT
                roster.append(dict(series=s, n=n, status=batch.status, seconds=seconds,
                                   robot_min=seconds*n/60, n_events=len(obs)))
                if batch.status != 'ok':
                    break
                tests.append(obs)
            if batch.status != 'ok':
                raise RuntimeError(batch.status)
            sample = selected(frame(st, batch.pos, batch.angle, BASE, sigma[s]))
            sample['mu'] = 'M0' if arm == 0 else mu
            tests.append(sample)
            if arm and len(sample):
                bands.append(forecast(st, fitted, batch.pos, batch.angle,
                                      sample, sigma[s], [SEED, s, n, 100+arm]))
        print('stage', s, n, roster[-1]['status'], 'observed pairs', len(obs), flush=True)
    events = pd.concat([real.iloc[:0]]+tests, ignore_index=True)
    # Right censoring is retained in T5. The wall endpoint in the test
    # uses min(duration, 5 s) when passage/stall and side are both known.
    events.loc[events.known & events.stop.eq(4) & events.zone.eq('wall'), 'duration'] = 5.
    return pd.DataFrame(roster), events, pd.concat(bands, ignore_index=True) if bands else real.iloc[:0]


def save_bands(raw, bands, out):
    real = bands.loc[bands.mu.eq('obs')]
    added = [name for name in bands if name not in raw]
    detail = raw.merge(real[['event']+added], how='left', on='event', validate='one_to_one')
    for key in ('known', 'censored', 'third', 'profiles'):
        detail[key] = detail[key].astype('boolean')
    detail.loc[detail.n.gt(10) | ~detail.isolated | detail.zone.eq('middle'),
               ['known','censored','third','profiles','outcome','yield_side','censor_reason']] = np.nan
    emit(detail, out, 'T5')
    if not len(bands):
        return
    rows = []
    for key, x in bands.groupby(['mu', 'zone', 'kind'], sort=False):
        for col in ('duration', 'dv1', 'dv2', 'dw1', 'dw2', 'turn1', 'turn2'):
            v = x[col+'_outside'].dropna()
            rows.append(dict(mu=key[0], zone=key[1], kind=key[2], metric=col,
                             episodes=len(x), matches=int(x.matched.sum()),
                             probability=x.p_match.mean(), no_match=int(x.matched.eq(0).sum()),
                             compared=len(v), outside=int(v.sum()), rate=v.mean(), nominal=.1))
    emit(pd.DataFrame(rows), out, 'conditional')
    cols = ['series','n','zone','kind','mu','rep','matched','matched_known','p_match']
    cols += [k for k in added if k.endswith('_outside')]
    emit(bands[cols], out, 'conditional_runs')


def main(data, out):
    out.mkdir(exist_ok=True, parents=True)
    stages, tracking, fitted, robots = profiles.load(data)
    emit(tracking, out, 'tracking')
    resolution_table = resolution(stages)
    emit(resolution_table, out, 'resolution')
    sigma = dict(zip(resolution_table.series, resolution_table.sigma))
    raw = inventory(stages, sigma, robots, BASE)
    emit(raw.groupby(['zone','reason',raw.n.gt(10).rename('reserved')]).size().reset_index(name='count'),
         out, 'audit')
    print('Recorded transitions', len(raw), 'profiles', len(fitted), flush=True)
    roster, events, bands = simulate(stages, sigma, fitted, raw)
    emit(roster, out, 'roster')
    save_bands(raw, bands, out)
    emit(events.loc[events.mu.isin(['M0','obs']), ['series','n','zone','kind','mu','rep','approach','vrel']],
         out, 'conditions')
    print('Permutation tests', len(events), flush=True)
    t7, t8, tests, replicates = stats.analyze(events)
    emit(t8, out, 'T8')
    emit(tests, out, 'permutations')
    emit(replicates, out, 'm0_replicates')
    t7 = frequency(events, roster, t7)
    emit(t7, out, 'T7')
    emit(distributions(t7), out, 'distributions')
    print('Sensitivity', flush=True)
    grid = ((key, raw if key == BASE else inventory(stages, sigma, robots, key), None) for key in GRID)
    for name, result in tables.build(grid, robots, tracking, t8).items():
        emit(result, out, name)
    print('Complete', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sweeps', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    main(args.sweeps, args.out)
