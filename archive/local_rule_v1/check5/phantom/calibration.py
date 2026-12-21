"""One calibration per robot at N=2..5, using only observations of that ID."""
from pathlib import Path
import numpy as np
import pandas as pd
from rtj.rule import config, own

params = own.params


def eligible(folder, series, n):
    table = pd.read_csv(Path(folder)/'own_params.csv')
    return set(table.loc[(table.series == series) & (table.n == n) &
                         (table.source == 'individual'), 'robot'].astype(int))


def run(folder, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for series in (1, 2, 3):
        last = {}
        for n in config.TRAIN:
            tr = config.load_track(folder, series, n)
            for i,(rid,sign,free) in enumerate(own._free_samples(tr)):
                assert rid == tr['robot_ids'][i]
                count = len(free)
                if count >= config.OWN_MIN:
                    source = 'individual'
                    origin, obs = n, free
                    last[rid] = (n, free)
                elif rid in last:
                    source = 'previous_individual'
                    origin, obs = last[rid]
                elif count:
                    source = 'short_individual'
                    origin, obs = n, free
                else:
                    raise ValueError(f'No personal calibration for {rid}, S{series}, N{n}')
                fit = own._calibrate(obs)
                valid = tr['valid'][:,i]
                da = np.diff(tr['angles'][:,i])[valid[1:] & valid[:-1]]
                rate = float(np.mean(da)*config.FPS)
                assert rate*sign>0
                fit['omega_fit'] = sign*fit['omega']
                fit['omega'] = rate
                records.append(dict(series=series, n=n, robot=rid, sign=sign,
                                    source=source, source_n=origin, n_free=count,
                                    n_used=len(obs), **fit))
    df = pd.DataFrame(records)
    df.to_csv(out/'own_params.csv',index=False)
    return df


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    print(run(args.run,args.out).source.value_counts())
