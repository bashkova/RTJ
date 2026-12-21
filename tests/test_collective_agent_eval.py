import numpy as np
import pandas as pd
import pytest

from rtj.collective.agent_freeze import FOLDS, choose, eligible, seed
from rtj.collective.agent_eval import envelope, pairs, diagnostic
from rtj.collective.agent_runs import locked_model, coefficients, jobs


def test_gate_ties_and_tangent_signs():
    rows = pd.DataFrame({'noise':['block','gaussian'], 'covered':[1,1], 'rel_error':[.1,.1]})
    assert choose(rows).iloc[0].noise=='gaussian'
    rows.loc[0,'rel_error']=.01
    assert choose(rows).iloc[0].noise=='block'
    rows.loc[0,'covered']=0
    assert choose(rows).iloc[0].noise=='gaussian'
    pos,neg = dict(lo=.1,hi=1.),dict(lo=-.8,hi=-.2)
    laws = [dict(same=neg,diff=pos) for i in range(3)]
    assert eligible(laws)
    laws[1]['same'] = pos
    assert not eligible(laws)
    laws[1]['same'] = dict(lo=-.7,hi=0.)
    assert not eligible(laws)


def test_locked_coefficients_and_no_cross_size_fit():
    model = locked_model()
    for fold,held in FOLDS.items():
        fit = model['folds'][fold]
        assert all(p['series']!=held and p['n']<=5 for p in fit['profiles'])
        assert set(fit['law']['train'])=={f'S{s}_N{n}' for s in {1,2,3}-{held} for n in range(2,11)}
        arms = coefficients(model,fold)
        assert arms['M0']==(0,0,0)
        assert arms['M1'][0]==arms['M2'][0] and arms['M1'][1:]==(0,0)
    stages = [(s,n) for s in range(1,4) for n in range(1,31)]+[(4,40),(5,40)]
    main = list(jobs(stages,False))
    ext = list(jobs(stages,True))
    assert len(main)==588 and len(ext)==120
    assert all(n<=30 for f,m,(s,n),a,b in main)
    assert all(n==40 and m!='diagnostic' for f,m,(s,n),a,b in ext)
    assert all(s!=FOLDS[f] and 3<=n<=10 for f,m,(s,n),a,b in main if m=='diagnostic')
    assert len({seed(2000000,h,s,n,j) for h in FOLDS.values() for s,n in stages
                for j in range(50)})==3*92*50


def sample(arm,metric,sim,obs=1):
    return pd.DataFrame(dict(fold='A',calibration='population',arm=arm,series=3,n=10,
                             label='S3_N10',mask='observed',metric=metric,sim=sim,
                             obs=obs,j=range(len(sim))))


def test_rank_missing_and_minimum_support():
    rows = pd.concat([sample('M0','p4',[1]*25+[np.nan]*25),
                      sample('M0','occ',[1]*24+[np.nan]*26),
                      sample('M0','mag',[1]*50,np.nan)],ignore_index=True)
    env = envelope(rows).set_index('metric')
    assert env.loc['p4','rank']==.5 and env.loc['p4','covered']==1
    assert env.loc['occ','covered']==0
    assert np.isnan(env.loc['mag','covered']) and np.isnan(env.loc['mag','rank'])
    with pytest.raises(ValueError):
        diagnostic(rows,None)


def test_paired_errors_require_two_values(tmp_path):
    d = pd.concat([sample('M0','p7_cw',[2, np.nan, 3]),
                   sample('M1','p7_cw',[1, 5, np.nan])],ignore_index=True)
    pairs(d,tmp_path)
    row = pd.read_csv(tmp_path/'paired.csv').set_index('arm').loc['M1']
    assert row.n_pairs==1 and row.mae==0 and row.mae_m0==1 and row.delta_mae==-1
