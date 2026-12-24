from io import BytesIO

import numpy as np
import pytest

from rtj.contact.expanded import fit_repeats, orientations, DOC
from rtj.contact.transfer import paired, Stage
from rtj.contact.physics import rollout


def single(index, shift, spin=1):
    t=np.arange(151)*.04
    a=spin*(2*t+.14*np.sin(2*t))
    x=np.stack((np.sin(a),np.cos(a)),axis=1)+shift
    return str(index),18,x,a,np.ones((len(a),1),bool)


def test_no_cross_repeat_motion():
    f,rows=fit_repeats('Robot_3',[single(i,0) for i in range(3)])
    g,_=fit_repeats('Robot_3',[single(i,1000*i) for i in range(3)])
    assert len(rows)==3 and f['count']==3*29
    for field in ('params','sigma','sdw'):
        np.testing.assert_allclose(f[field],g[field],atol=1.e-10)
    with pytest.raises(ValueError):
        fit_repeats('Robot_3',[single(1,0),single(2,2,-1)])


def test_signature_coverage():
    if not (DOC/'axes/additional/pairs.csv').exists():
        pytest.skip('External video audit not installed')
    assert len(orientations())==10


def test_identical_traces_regardless_of_preallocation():
    x=np.array([[-2.435,0.],[2.435,0.]])
    params=np.array([[.4,1,0,2,.1],[.4,1,0,2,.1]])
    args=(x,np.ones(2),17.565,params,np.array([0.,np.pi]),np.zeros((20,2,3)),'M4w',.05)
    a=rollout(*args,trace=True)
    assert a.n_slips>1
    for cap in (1,1500):
        b=rollout(*args,trace=True,trace_hint=cap)
        assert np.array_equal(a.slips,b.slips) and np.array_equal(a.pos,b.pos)


def test_paired_trial_zero_copies():
    valid=np.ones((21,4),bool)
    links=valid.copy()
    links[0]=False
    pos=np.tile([[0.,0.],[5,0],[0.,5.],[-5,0]],(21,1,1))
    st=Stage(7,4,'artificial',np.arange(4),17.565,pos,valid,np.array([-1,1,-1,1]),links,
             np.zeros_like(links,dtype=float))
    models={'profiles':[dict(spin=s,params=[.4,.1,.2,s*2,.3],sigma=.4,sdw=.5,id=i)
                       for i,s in enumerate((-1,1))],
            'contact':{'A':{'M3':0.,'M4':0.,'M4w':.05}},'noise':'gaussian'}
    rows=paired(st,models,'A',0,BytesIO())
    assert len(rows)==4 and len({r['source_ids'] for r in rows})==1
    for key in ('m','U_cw','U_ccw','C','q','p4'):
        np.testing.assert_equal([r[key] for r in rows[:3]], [rows[0][key]]*3)
