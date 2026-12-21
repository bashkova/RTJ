"""One-step calibration checks, including event boundaries and fold isolation."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rtj.collective import agent_law as law


def example(series=1,n=2,chi=1,a=2.15,b=-.5):
    """One exact closing link, then a prescribed unconstrained response."""
    pos = np.zeros((3,n,2))
    pos[0,:2,0] = [2.9,-2.9]
    pos[1,:2,0] = [2.6,-2.6]
    f = 3*(1.2-5.2/4.87)
    pos[2,:2] = pos[1,:2] + .2*f*np.array([[a,b],[-a,-chi*b]])
    # Stationary spectators are well separated and beyond the action range.
    angle = np.arange(n-2)*(np.pi/4)
    pos[:,2:] = 13*np.column_stack((np.cos(angle),np.sin(angle)))
    spin = np.ones(n)
    spin[1] = chi
    return SimpleNamespace(series=series,n=n,label=f'S{series}_N{n}',radius=17.565,
                           pos=pos,valid=np.ones((3,n),bool),links=np.ones((3,n),bool),
                           spin=spin,angle=np.zeros((3,n)))


def test_event_boundaries_and_weighting():
    near = np.array([[1,0],[1,1],[1,0],[0,0],[1,0],[1,0]],bool)
    active = np.array([[1,0],[0,0],[1,0],[0,0],[1,0],[0,0]],bool)
    t,pair,event,counts,labels = law._events(near,active)
    np.testing.assert_array_equal(t,[0,2,4])
    np.testing.assert_array_equal(pair,[0,0,0])
    np.testing.assert_array_equal(labels,[0,0])
    np.testing.assert_array_equal(event,[0,0,1])
    np.testing.assert_array_equal(counts,[2,1])
    # Each row of the tangent input already contains the event's mean F*Y and F².
    m = np.array([[1,2,-1.,1.],[1,1,1.,1.],[-1,1,100.,1.]])
    assert law._fit_tangent(m,3,1)['b'] == 0.


def test_gap_in_any_track_excludes_full_step():
    stage = example(n=3)
    stage.links[1,2] = False
    assert law._prepare(stage,np.zeros((3,5))) is None


@pytest.mark.parametrize('series,n',[(3,1),(2,6),(4,40)])
def test_reject_pool_contamination(series,n):
    with pytest.raises(ValueError,match='non-training record'):
        law.calibrate({},3,[dict(series=series,n=n)])


def test_own_motion_and_projection():
    stage = example(chi=-1)
    stage.angle[1] = [np.pi,0.]
    params = np.tile([.5,1.,.25,0.,0.],(2,1))
    data = law._prepare(stage,params)
    np.testing.assert_allclose(data.own[0],[[-1.75,-.25],[1.75,-.25]],atol=1e-12)
    # A naive step would end at distance 4.5 cm, below the diameter.
    step = (data.observed-data.residual(0.))[0]
    np.testing.assert_allclose(step,[[-.825,-.25],[.825,-.25]],atol=1e-7)


def test_superposition_uses_all_pairs():
    stage = example(n=3)
    stage.pos[1] = [[0,0],[5.2,0],[0,5.2]]
    stage.pos[0] = [[0,0],[5.8,0],[0,5.8]]
    data = law._prepare(stage,np.zeros((3,5)))
    f = 3*(1.2-5.2/4.87)
    np.testing.assert_allclose(data.radial[0],[[-f,-f],[f,0],[0,f]],atol=1e-12)
    assert len(data.pos)==1 and len(data.counts)==2


def test_two_foci_spin_and_reflection():
    for chi in (1,-1):
        stage = example(chi=chi,b=.75)
        for mirrored in (False,True):
            if mirrored:
                stage.pos[:,:,1] *= -1
                stage.spin *= -1
            d = law._prepare(stage,np.zeros((stage.n,5)))
            f = 3*(1.2-5.2/4.87)
            np.testing.assert_allclose(d.sum_loss(2.15),(.75*f)**2,atol=1e-12)
            np.testing.assert_allclose(d.tangent_moments(2.15),[[chi,1,.75*f*f,f*f]],atol=1e-12)


def test_fold_and_size_scope_with_known_coefficients(monkeypatch):
    stages = {(s,n):example(s,n,chi=(-1)**n,b=.5*(-1)**n) for s in (1,2) for n in range(2,11)}
    # Any attempt to inspect held-out or larger records would fail.
    stages.update({(3,3):object(), (1,11):object(), (4,40):object()})
    monkeypatch.setattr(law,'mean_params',lambda pool,st:np.zeros((st.n,5)))
    fit,grid = law.calibrate(stages,3,[])
    assert fit['a']==2.15 and len(grid)==81
    assert fit['n_rows']==fit['n_events']==18
    assert fit['same']['b']==pytest.approx(.5)
    assert fit['diff']['b']==pytest.approx(-.5)
    assert fit['same']['seed']==78031 and fit['diff']['seed']==78030
    json.dumps([fit,grid],allow_nan=False)
