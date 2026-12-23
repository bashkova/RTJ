"""Reproduce the registered experiment, or audit saved paired realizations."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from rtj.paths import ROOT
from .agent_eval import evaluate
from .agent_freeze import REGISTERED, FOLDS, REPS, freeze
from .agent_plots import plot
from .agent_runs import run, locked_model, seed


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def check_model(fresh, frozen):
    """Report any refit discrepancy before using the committed parameters."""
    if isinstance(frozen,dict):
        if frozen.keys()!=fresh.keys():
            raise ValueError('Different model fields')
        for key in frozen:
            if key=='innovation_sha256_1e8' and frozen[key]!=fresh[key] and locked_model()['noise']=='gaussian':
                print('Residual fingerprint differs. Gaussian draws use only the stored scales.')
                continue
            check_model(fresh[key],frozen[key])
    elif isinstance(frozen,list):
        for x,y in zip(fresh,frozen,strict=True):
            check_model(x,y)
    elif isinstance(frozen,float):
        np.testing.assert_allclose(fresh,frozen,atol=1e-8,rtol=0)
    elif fresh != frozen:
        raise ValueError(f'Calibration mismatch {fresh!r} vs {frozen!r}')


def check_draws(df, external):
    """Enforce paired random streams, full stage grid and tracking scenarios."""
    expected = 1800*4 if external else 81000+12000
    keys = ['fold','calibration','series','n','arm','mask','j']
    if (len(df)!=expected or df.duplicated(keys).any() or
            not df.j.between(0,REPS-1).all() or not (df.groupby(keys[:-1]).size()==REPS).all()):
        raise ValueError('Missing or duplicated realization')
    diag = df.calibration=='diagnostic'
    offset = np.where(diag,3000000,2000000)
    if not (df.seed==seed(offset,df.fold.map(FOLDS),df.series,df.n,df.j)).all():
        raise ValueError('Seed mismatch')
    if external:
        if set(df['mask'])!={'observed','complete','fast','random'} or not df.n.eq(40).all():
            raise ValueError('Invalid visibility variants')
        full = df[df['mask']!='observed']
        if (full.groupby([k for k in keys if k!='mask'])[['p4','occ']].nunique()!=1).any().any():
            raise ValueError('Link-only sensitivity changed positions')
    elif not df.n.between(1,30).all() or not df['mask'].eq('observed').all():
        raise ValueError('Unexpected internal stages')


def summarize(out, work, source, external):
    internal = read(source/'internal.csv.gz')
    check_draws(internal,False)
    tables = [internal]
    if external:
        outside = read(source/'external.csv.gz')
        check_draws(outside,True)
        tables.append(outside)
    obs = read(out/'observations.csv')
    evaluate(pd.concat(tables,ignore_index=True),obs,out,work)
    plot(out)


def verify(out, external):
    names = {p.name for p in REGISTERED.glob('*.csv')}
    if not external:
        names -= {'tracking.csv','visibility.csv'}
    for name in sorted(names):
        saved, fresh = read(REGISTERED/name),read(out/name)
        if not external:
            if name=='paired.csv':
                saved = saved[saved.subset.eq('primary')]
            elif name.startswith('coverage'):
                saved = saved[~saved.subset.eq('external')]
            elif name in ('envelope.csv','observations.csv'):
                saved = saved[saved.n<=30]
        pd.testing.assert_frame_equal(saved.reset_index(drop=True),fresh,check_dtype=False,
                                      check_exact=False,atol=1e-6,rtol=0)
    print(f'{len(names)} reference tables verified (absolute tolerance 1e-6)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'runs/collective/stage3-reproduction')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--external',action='store_true',help='Include both N40 arenas')
    parser.add_argument('--from-draws',type=Path,help='Audit delivered CSV.GZ outputs without simulation')
    args = parser.parse_args()
    out,work = args.out,args.out/'draws'
    if out.resolve()==REGISTERED.resolve() or (out.exists() and any(out.iterdir())):
        parser.error('Choose an empty directory for --out')
    work.mkdir(parents=True,exist_ok=True)
    frozen = locked_model()
    if args.from_draws is not None:
        for name in ['observations.csv','noise.csv','gate.csv','calibration.csv']:
            shutil.copyfile(REGISTERED/name,out/name)
        if args.external:
            shutil.copyfile(REGISTERED/'tracking.csv',out/'tracking.csv')
        else:
            obs = read(REGISTERED/'observations.csv')
            obs[obs.n<=30].to_csv(out/'observations.csv',index=False,float_format='%.12g')
        print('Reaggregating draws. Calibration and measured values are supplied inputs.')
    else:
        check_model(freeze(out),frozen)
        run(out,work,args.workers)
        if args.external:
            evaluate(read(work/'internal.csv.gz'),read(out/'observations.csv'),out,work,full=False)
            run(out,work,args.workers,external=True)
    summarize(out,work,args.from_draws or work,args.external)
    verify(out,args.external)


if __name__ == '__main__':
    main()
