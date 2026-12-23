"""Split, normalization, support selection and wall diagnostics."""
import numpy as np
import pandas as pd
import pytest
from rtj.collective.closures import (design, NAMES, unit, select, gram, discover,
                                      errors, stability, weights, diffusion)
from rtj.collective.stage2_v2 import gate, check_protocol


def test_all_90_primary_checks_required():
    check_protocol()
    table = pd.DataFrame([dict(series=s, N=n, spin=z, Q_cert=.10, Q_all=.4)
                          for s in (1,2,3) for n in range(16,31) for z in ('cw','ccw')])
    assert gate(table)
    table.loc[0,'Q_cert'] = .10001
    assert not gate(table)
    table.loc[0,'Q_cert'] = np.nan
    assert not gate(table)
    with pytest.raises(ValueError):
        gate(table.iloc[1:])


def test_reflected_signs_and_diffusion():
    r = np.array([.5, 6., 16., 17.1])
    g = np.broadcast_to(np.array([1.,2.])[:,None,None], (2,7,len(r)))
    f = dict(n_link=g*r, dn=g, ddn=g*0, phi=g*0, jphi=g, r=r, signs=np.array([-1,1]))
    z = design(f)
    assert z.shape == (7,8,47) and len(set(NAMES))==43
    assert NAMES[11]=='n*dn_other' and unit(11)=='cm^3 s^-1'
    np.testing.assert_allclose(z[...,43],0.,atol=1e-14)
    np.testing.assert_allclose(z[0,:,46],[-1]*4+[2]*4)
    np.testing.assert_allclose(z[0,:,7],[0,0,0,1]*2)
    np.testing.assert_allclose(z[0,:,11],np.tile(2*r,2))
    t = np.zeros((47,47))
    t[43,43],t[43,45] = 2.,-3.
    assert diffusion(t,43)==0.
    t[43,45] = 3.
    assert diffusion(t,43)==1.5


def test_split_fail_closed_and_leave_one_record_out():
    with pytest.raises(ValueError):
        discover([(1,n) for n in range(30)], {}, 1)
    rng = np.random.default_rng(42)
    grams = []
    for n in range(30):
        z = rng.normal(size=(n+30,44))
        # Column one is a real but negligible addition relative to noise.
        z[:,-1] = z[:,0]*3 + .00001*z[:,1] + .1*z[:,-1]
        grams.append(gram(z))
    chosen, info = select(np.array(grams), {42:[[0,1],[0]],43:[[0]],44:[[1]]})
    assert chosen['indices']==[0] and chosen['seeds']==[42,43]
    assert chosen['cv_rmse'] <= info['cv_limit']
    assert np.isclose(chosen['coefficients'][0],3.,atol=.02)
    assert all(weights(270,rng).sum(1).round(12)==1)


def test_common_interval_and_seed_requirements():
    eq = {k:{'Phi':dict(indices=[0],lo=[1],hi=[3],seeds=[42,43])} for k in 'ABC'}
    assert stability(eq,'Phi')['passes']
    eq['B']['Phi']['seeds'] = [42]
    assert not stability(eq,'Phi')['passes']
    eq['B']['Phi'].update(seeds=[42,44],lo=[4],hi=[5])
    assert not stability(eq,'Phi')['passes']
    eq['C']['Phi']['indices'] = [2]
    assert stability(eq,'Phi')['common_intervals'] is None


def test_joint_error_uses_mean_squares():
    z = np.zeros((5,8,47))
    z[:,:,45:] = [3.,4.]
    eq = dict(D_area=0,D_line=0)
    for k in ('Phi','Jphi'):
        eq[k] = dict(indices=[0],coefficients=[1.])
    e = errors(z,eq)
    np.testing.assert_allclose(e[0,:,0], [9.,16.,12.5])
