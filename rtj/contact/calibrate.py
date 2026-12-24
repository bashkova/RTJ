"""Internal PWM 20 calibration. This module has no external data input."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.io.sweeps import ARCHIVES
from rtj.paths import ROOT
from . import motion
from .cal_metrics import measure
from .physics import rollout
from .select import save

DOC = ROOT / 'docs/contact/stage2'
SPEC = json.loads((DOC / 'protocol.json').read_text())
COUNT = SPEC['replicates']
SPLITS = SPEC['held']
TARGETS = SPEC['targets']
GRIDS = SPEC['grids']
TRACE = np.dtype([('substep','<i4'),('i','i1'),('j','i1'),('before','<f8'),('after','<f8')])


def stages():
    return motion.load_growth(ARCHIVES, max_n=max(SPEC['calibration_n']))


def observations(data):
    return pd.DataFrame([dict(series=s, n=n, **measure(x, x.pos, x.angle))
                         for (s,n),x in data.items() if n in SPEC['calibration_n']])


def support(obs):
    rows = []
    for split, held in SPLITS.items():
        x = obs[obs.series != held]
        counts = x.groupby('series').long_episodes.sum()
        rows.append(dict(split=split, held=held, train='|'.join(map(str,counts.index)),
                         long_episodes=counts.sum(), min_series=counts.min(),
                         without_long=(x.long_episodes==0).sum(),
                         weak=bool(counts.sum()<SPEC['weak_below_per_split'] or
                                   counts.min()<SPEC['weak_below_per_series'])))
    return pd.DataFrame(rows)


def count(out):
    out.mkdir(parents=True, exist_ok=False)
    obs = observations(stages())
    save(obs, out/'observations.csv')
    save(support(obs), out/'support.csv')
    print(obs.groupby('series')[['episodes','long_episodes','contact_steps','long_steps']].sum())
    print(support(obs).to_string(index=False))


def _dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+'\n')


def _grid():
    yield 'M0', 0.
    yield 'pooled', 0.
    for model, values in GRIDS.items():
        for par in values[1:]:
            yield model, par


def _validate_count(data, out):
    saved = pd.read_csv(out/'observations.csv')
    pd.testing.assert_frame_equal(saved, observations(data), check_dtype=False,
                                  rtol=1e-10, atol=1e-10)
    pd.testing.assert_frame_equal(pd.read_csv(out/'support.csv'), support(saved))


def _encode(slips):
    q = np.empty(len(slips), dtype=TRACE)
    for k, name in enumerate(q.dtype.names):
        q[name] = slips[:,k]
    return q.tobytes()


def simulate(out, *, betas=None):
    """If betas are given, do the two descriptive M3 runs, never another fit."""
    data = stages()
    _validate_count(data, out)
    extra = betas is not None
    profiles = {a: motion.fit_pool(data,held) for a,held in SPLITS.items()}
    if not extra:
        _dump(out/'profiles.json', profiles)
    for split,held in SPLITS.items():
        rows = []
        offset = 0
        pool = motion.prepare_pool(profiles[split])
        tag = 'sensitivity' if extra else 'grid'
        configs = ([('M3',betas[split],t) for t in SPEC['tau_sensitivity_s']] if extra
                   else [(model,par,SPEC['tau0_s']) for model,par in _grid()])
        with gzip.GzipFile(out/f'{tag}_{split}.bin.gz','wb',compresslevel=1,mtime=0) as trace:
            for (s,n), st in data.items():
                if s == held or n not in SPEC['calibration_n']:
                    continue
                print(tag, split, s, n, flush=True)
                for k in range(COUNT):
                    seed = [SPEC['seed'],held,s,n,k]
                    common = motion.draw(pool, st, seed, SPEC['noise'])
                    for model,par,tau in configs:
                        inputs = (motion.draw(pool,st,seed,SPEC['noise'],pooled=True)
                                  if model == 'pooled' else common)
                        params,phase,noise,_ = inputs
                        physical = 'M0' if model=='pooled' else model
                        r = rollout(st.pos[0],st.spin,st.radius,params,phase,noise,
                                    physical,par,tau,trace=physical in ('M4','M4w'))
                        rows.append(dict(split=split,series=s,n=n,k=k,model=model,param=par,
                                         tau=tau,**measure(st,r.pos,r.angle,wrapped=False),
                                         offset=offset,**r.summary()))
                        if r.n_slips:
                            trace.write(_encode(r.slips))
                            offset += r.n_slips
        save(pd.DataFrame(rows),out/f'{tag}_{split}.csv.gz')
        if extra:
            (out/f'{tag}_{split}.bin.gz').unlink()
        print('saved',split,len(rows),offset,flush=True)


METRICS = ['contact', 'long_contact', 'speed', 'omega', 'p4']
KEYS = ['split','model','param','tau']
RECORD = ['series','n']


def score(y, lo, hi):
    return hi-lo + (2/SPEC['alpha'])*np.maximum(0.,np.maximum(lo-y,y-hi))


def _read(out,tag):
    results = []
    for split,held in SPLITS.items():
        frame = pd.read_csv(out/f'{tag}_{split}.csv.gz')
        assert set(frame.split)=={split} and set(frame.series)=={1,2,3}-{held}
        assert set(frame.n)==set(SPEC['calibration_n'])
        assert not frame.duplicated(KEYS+RECORD+['k']).any()
        assert set(frame.k)==set(range(COUNT))
        if tag=='grid':
            assert set(zip(frame.model,frame.param))==set(_grid())
            assert len(frame)==18*COUNT*len(list(_grid()))
        else:
            assert len(frame)==18*COUNT*len(SPEC['tau_sensitivity_s'])
        results.append(frame)
    return pd.concat(results,ignore_index=True)


def bands(data,obs):
    grouping = KEYS+RECORD
    g = data.groupby(grouping,sort=True)[METRICS]
    a = SPEC['alpha']/2
    pieces = []
    for name, df in [('lo',g.quantile(a)),('median',g.median()),
                     ('hi',g.quantile(1-a)),('finite',g.count())]:
        pieces.append(df.melt(ignore_index=False,var_name='target',value_name=name))
    x = pieces[0].copy()
    for piece in pieces[1:]:
        assert piece.index.equals(x.index) and piece.target.equals(x.target)
        x[piece.columns[-1]] = piece.iloc[:,-1].to_numpy()
    y = obs.melt(id_vars=RECORD,value_vars=METRICS,var_name='target',value_name='observed')
    x = x.reset_index().merge(y,on=RECORD+['target'],validate='m:1')
    x['width'] = x.hi-x.lo
    x['score'] = score(x.observed,x.lo,x.hi)
    x['enough'] = x.finite >= SPEC['min_finite_for_conditional']
    return x


def scaled(b):
    ref = ['split','target']
    key = ref+RECORD
    ok = b[(b.model=='M0') & b.enough & b.observed.notna()]
    den = ok.groupby(ref).width.median().rename('m0_scale').reset_index()
    if len(den)!=len(SPLITS)*len(METRICS) or not (den.m0_scale>0).all():
        raise ValueError('Undefined or zero M0 scale. No selection.')
    z = b.merge(ok[key].assign(eligible=True),on=key,how='left',validate='m:1')
    z['eligible'] = z.eligible.eq(True)
    z = z.merge(den,on=ref,validate='m:1')
    z['scaled'] = np.where(z.eligible, np.where(z.enough,z.score/z.m0_scale,np.inf),np.nan)
    return z


def aggregate(detail):
    rows = []
    for keys,z in detail.groupby(KEYS):
        row = dict(zip(KEYS,keys))
        for target in METRICS:
            sub = z[(z.target==target) & z.eligible]
            row[target] = float(np.mean(sub.scaled.to_numpy()))
            row['n_'+target] = len(sub)
            row['missing_'+target] = int((~sub.enough).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def choose(agg):
    rows, selected = [], {}
    for split, z in agg.groupby('split'):
        selected[split] = {}
        for model,targets in TARGETS.items():
            base = z[z.model=='M0'].iloc[0]
            null = base.copy()
            null['model'] = model
            g = pd.concat([pd.DataFrame([null.to_dict()]),z[z.model==model]],ignore_index=True)
            g['loss'] = np.mean(g[targets].to_numpy(float),axis=1)
            g['loss_m0'] = g.loss.iloc[0]
            g['p4_ratio'] = g.p4 / base.p4 if base.p4>0 else np.nan
            winner = g.sort_values(['loss','param']).index[0]
            if not np.isfinite(g.loc[winner,'loss']):
                raise ValueError('No valid candidate')
            g['selected'] = g.index==winner
            selected[split][model] = float(g.loc[winner,'param'])
            rows.append(g)
    return pd.concat(rows,ignore_index=True),selected


def rotation(data):
    keys = KEYS+['k']
    columns = [f'r_{kind}_{stat}' for kind in ('same','other') for stat in ('sum','count')]
    x = data.groupby(keys)[columns].sum().reset_index()
    rows = []
    for ks,sub in x.groupby(KEYS):
        for kind in ['same','other']:
            counts = sub[f'r_{kind}_count']
            ratios = sub[f'r_{kind}_sum']/counts.replace(0,np.nan)
            ratios = ratios[np.isfinite(ratios)]
            n = len(ratios)
            lo,med,hi = np.quantile(ratios,[.05,.5,.95]) if n else (np.nan,)*3
            a,b = SPEC['ratio_bounds']
            state = ('unknown' if n<SPEC['min_replicates_ratio'] else
                     'inside' if a<=med<=b else 'outside')
            rows.append(dict(**dict(zip(KEYS,ks)),front=kind,valid=n,steps=int(counts.sum()),
                             lo=lo,median=med,hi=hi,status=state))
    return pd.DataFrame(rows)


def rotation_selection(r,selected):
    selected_rows = []
    for split, configs in selected.items():
        for model,param in {'M0':0.,**configs}.items():
            src = model if param else 'M0'
            z = r[(r.split==split)&(r.model==src)&(r.param==param)].copy()
            assert len(z)==2
            selected_rows.append(z.assign(model=model))
    return pd.concat(selected_rows,ignore_index=True)


def evaluate(out):
    obs = pd.read_csv(out/'observations.csv')
    data = _read(out,'grid')
    b = scaled(bands(data,obs))
    save(b,out/'bands.csv')
    agg = aggregate(b)
    save(agg,out/'components.csv')
    g,selected = choose(agg)
    save(g,out/'losses.csv')
    r = rotation(data)
    save(r,out/'rotation.csv')
    save(rotation_selection(r,selected),out/'rotation_selected.csv')
    _dump(out/'training_selection.json',selected)
    print(g[g.selected][['split','model','param','loss','loss_m0','p4_ratio']].to_string(index=False))
    return selected


def sensitivity(out):
    selected = json.loads((out/'training_selection.json').read_text())
    simulate(out,betas={k:v['M3'] for k,v in selected.items()})
    obs = pd.read_csv(out/'observations.csv')
    data = _read(out,'sensitivity')
    base = _read(out,'grid')
    b = scaled(bands(pd.concat([data,base[base.model=='M0']]),obs))
    z = aggregate(b)
    z['loss'] = z[TARGETS['M3']].mean(axis=1)
    save(z,out/'sensitivity.csv')


def verify_slips(out):
    rows = []
    for split in SPLITS:
        table = pd.read_csv(out/f'grid_{split}.csv.gz')
        offset = 0
        err = 0.
        with gzip.open(out/f'grid_{split}.bin.gz','rb') as f:
            for run in table.itertuples(index=False):
                if run.offset != offset:
                    raise ValueError('Trace offset mismatch')
                if run.n_slips:
                    b = np.frombuffer(f.read(TRACE.itemsize*run.n_slips),dtype=TRACE)
                    if len(b)!=run.n_slips:
                        raise ValueError('Truncated slip trace')
                    resid = np.max(np.abs(b['after']-(1-run.param)*b['before']))
                    if not np.isfinite(resid) or resid>1e-8:
                        raise ValueError('Slip residual check failed')
                    err = max(err,resid)
                    offset += run.n_slips
            if f.read(1):
                raise ValueError('Trailing bytes in trace')
        rows.append(dict(split=split,slips=offset,max_error=err,realizations=len(table),
                         peak_projection=table.peak.max()))
    save(pd.DataFrame(rows),out/'slips.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['count','grid','evaluate','sensitivity','verify','all'])
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    for name,fun in [('count',count),('grid',simulate),('evaluate',evaluate),
                     ('sensitivity',sensitivity),('verify',verify_slips)]:
        if args.action in ('all',name):
            fun(args.out)


if __name__=='__main__':
    main()
