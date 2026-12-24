import numpy as np
import pandas as pd
import pytest

from rtj.contact.calibrate import (METRICS, TRACE, _encode, _grid, aggregate,
                                   bands, choose, rotation, scaled, score, support)


def test_trace_layout_and_skip_counter():
    trace = np.array([[13,2,-1,3.,1.5],[20,1,2,-.25,-.125]])
    a = np.frombuffer(_encode(trace),dtype=TRACE)
    assert TRACE.itemsize==22
    assert a['j'].tolist()==[-1,2]
    assert np.array_equal(a['before']/2,a['after'])


def test_interval_score_is_width_plus_twenty_fold_miss():
    assert score(.8,.3,1.3)==1.
    assert score(2.,0.,1.)==21.
    assert score(-.5,0.,1.)==11.


def test_long_support_counts_robot_episodes_by_training_series():
    obs = pd.DataFrame({'series':[1,1,2,2,3,3], 'long_episodes':[20,0,9,0,10,0]})
    s = support(obs)
    assert s.weak.tolist()==[True,False,True]
    assert s.long_episodes.tolist()==[29,30,19]
    assert (s.without_long==2).all()


def test_exclude_undefined_observation_not_valid_zero_and_reject_missing_model():
    obs = pd.DataFrame([dict(series=1,n=n,**dict.fromkeys(METRICS,0.)) for n in (2,3)])
    obs.loc[0,'speed'] = np.nan
    rows = []
    for split in 'ABC':
        for model,par in _grid():
            for n in (2,3):
                for i in range(10):
                    row = dict(split=split,series=1,n=n,tau=1.,model=model,param=par,k=i,
                               **dict.fromkeys(METRICS,i/10))
                    if model=='M3' and par==.1 and n==3 and i>3:
                        row['speed'] = np.nan
                    rows.append(row)
    b = bands(pd.DataFrame(rows),obs)
    z = scaled(b)
    scores = aggregate(z)
    losses,picks = choose(scores)
    assert (losses.n_speed==1).all() and (losses.n_contact==2).all()
    assert np.isinf(losses.loc[(losses.model=='M3') & (losses.param==.1),'loss']).all()
    assert all(v==0 for p in picks.values() for v in p.values())
    assert np.allclose(z.m0_scale,.81)
    b.loc[b.model=='M0','width'] = 0.
    with pytest.raises(ValueError):
        scaled(b)


def test_rotation_applies_inclusive_thresholds_to_medians_and_requires_support():
    def status(count, val):
        x = pd.DataFrame([dict(split='A',model='M4',param=.05,tau=1.,k=k,
                               r_same_count=int(k<count),r_same_sum=val if k<count else 0.,
                               r_other_count=2,r_other_sum=2.) for k in range(50)])
        r = rotation(x).set_index('front')
        assert r.loc['other','status']=='inside'
        return r.loc['same','status']
    assert status(24,.5)=='unknown'
    assert status(25,.9)=='inside'
    assert status(50,1.1)=='inside'
    assert status(25,.8999)=='outside'
    assert status(50,1.101)=='outside'
