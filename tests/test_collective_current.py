"""No external recordings required to test the locked evaluator."""
import numpy as np
import pytest
from rtj.collective.wall_current import fit, moments, profile, train_fold, L0
from rtj.collective.external_current import decision, frozen, score_one
from rtj.collective.particle_fields import particles


def test_inverse_fit_and_single_size_check():
    rng = np.random.default_rng(42)
    rows = []
    for n in (16,20,27,30,40):
        g,z = rng.normal(size=(2,100))
        k = -.5-.27*(23/n-1)
        data = np.column_stack((g,g*(23/n-1),z,k*g+.6*z))
        gram = data.T@data/100
        np.testing.assert_allclose(fit(gram,False),[k,.6])
        rows.append(gram)
    np.testing.assert_allclose(fit(np.mean(rows[:-1],axis=0)),[-.5,-.27,.6,-.5+.425*.27])


def test_exclude_held_and_transfer_by_gap():
    with pytest.raises(ValueError):
        train_fold({(1,20):None},{},1,None)
    m = dict(radius=[.5,1.5,2.5], profiles={'30':[[0,2,4],[1,3,5]]})
    np.testing.assert_allclose(profile(m,40,L0+.5,np.array([.5,1.5,2.5,3.5])),
                               [[0,1,3,4],[1,2,4,5]])


def test_locked_thresholds_are_conjunctive():
    model = dict(k40=-1., w=1., limits=dict(k40=[-2.,0.],w=[.8,1.2]),rmse_limit=.42)
    def check(k,w,e,q):
        return decision('A','test',model,np.tile([k,w],(5,1)),np.full(5,e),
                        np.array([q,.05]))['passes']
    assert check(-2,1.2,.42,.1)
    for args in [(-2.01,1,.4,.1),(-1,.7,.4,.1),(-1,1,.43,.1),(-1,1,.4,.11)]:
        assert not check(*args)


@pytest.mark.parametrize('diameter',[40,41])
def test_external_pipeline_on_synthetic_tracks(diameter):
    length = diameter/2-4.87/2
    t = np.arange(60)[:,None]*.2
    r = length - 1 + .85*np.sin(t*np.array([1.,2.,3.,4.]))
    ang = t*np.array([-1.,1.,-2.,2.])
    p = np.stack((r*np.cos(ang),r*np.sin(ang)),axis=2)
    ok = np.ones_like(r,bool)
    f = particles(p,ok,[-1,1,-1,1],ok,length)
    scores = score_one(diameter,f,*frozen())
    assert len(scores['criteria']) == 3 and len(scores['original']) == 9
    assert len(scores['scores']) == 18 and len(scores['balance']) == 2
    assert {row['k2_ok'] for row in scores['criteria']} == {True}
    assert not scores['secondary'][0]['passes']
    assert np.isfinite([row['rmse'] for row in scores['scores']]).all()
