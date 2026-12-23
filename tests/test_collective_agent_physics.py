"""Synthetic checks of body-frame dynamics, collision signs and non-overlap."""
import math

import numpy as np
import pytest

from rtj.collective.agent_physics import projected_steps, rollout


D = 4.87
L = 17.565


def _direct_project(x, radius):
    """Slow all-pairs, all-rows reference independent of neighbor pruning."""
    for _ in range(50000):
        changed = False
        for i in range(len(x)):
            for j in range(i):
                dx,dy = x[i]-x[j]
                d = math.sqrt(dx*dx+dy*dy)
                if d < D-1e-8:
                    shift = ((D-d)/(2*d)) * (x[i]-x[j])
                    x[i] += shift
                    x[j] -= shift
                    changed = True
            a,b = x[i]
            r = math.sqrt(a*a+b*b)
            if r>radius+1e-8:
                x[i] *= radius/r
                changed = True
        if not changed:
            return x
    pytest.fail('Reference projection did not converge')


def _direct_step(x,v):
    start = _direct_project(x.copy(),L)
    y = start.copy()
    for _ in range(10):
        y = _direct_project(y+.02*v,L)
    return (y-start)/.2


def test_sparse_projection_matches_ordered_reference():
    rng = np.random.default_rng(74511)
    # More than eight particles exercises the dynamic neighbor list.
    x = np.array([(4.8*i,4.8*j) for i in range(-2,3) for j in range(-1,2)])
    starts = x + rng.normal(0,.3,(4,len(x),2)) + [5.,1.]
    velocity = rng.normal(0,7.,starts.shape)
    velocity[1,3] = [35.,-12.]
    expected = [_direct_step(p,v) for p,v in zip(starts,velocity)]
    np.testing.assert_allclose(projected_steps(starts,velocity,L),expected,atol=2e-9,rtol=0.)


@pytest.mark.parametrize('other,slope',[(1,.4),(-1,-.8)])
def test_spin_sign_and_approach(other,slope):
    # First move inward, then move only due to interaction.
    eps = np.zeros((2,2,3))
    eps[0,:,0] = [-1.,1.]
    x,_ = rollout([[3,0],[-3,0]],[1,other],L,np.zeros((2,5)),[0,0],eps,1.3,.4,-.8)
    f = 2*(1.2-5.6/D)
    expected = np.array([[1.3,slope],[-1.3,-other*slope]])*f
    np.testing.assert_allclose((x[2]-x[1])/.2,expected,atol=1e-12)
    eps[0,:,0] *= -1
    x,_ = rollout([[2.5,0],[-2.5,0]],[1,other],L,np.zeros((2,5)),[0,0],eps,1.3,.4,-.8)
    np.testing.assert_allclose(x[1],x[2],atol=1e-12)


def test_orientation_and_angular_recurrence():
    noise = np.array([[[.5,.4,.7]],[[.1,-.2,0.]],[[.5,.9,0.]]])
    x,_ = rollout([[0,0]],[-1],L,[[.25,2.,.3,-3.,.5]],[.4],noise,0,0,0)
    angles = [.4, .4+.2*(-3+.7), .4+.2*(-3+.7)+.2*(-3+.35)]
    v = np.zeros(2)
    for t,a in enumerate(angles):
        rotation = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        v = .25*v + rotation @ np.array([2+noise[t,0,0],-.3-noise[t,0,1]])
        np.testing.assert_allclose((x[t+1,0]-x[t,0])/.2,v,atol=1e-12)


def test_wall_only_gate_and_projection_at_start():
    x = np.array([[17.8,0],[16.4,.1]])
    args = (x,[1,-1],L,np.zeros((2,5)),[0,0],np.zeros((2,2,3)),1.,.1,.1)
    gate,_ = rollout(*args,gate=True)
    np.testing.assert_allclose(gate[0],[[L,0],[16.4,.1]],atol=1e-12)
    hard,_ = rollout(*args)
    assert np.min(np.linalg.norm(hard[:,0]-hard[:,1],axis=1))>=D-1e-8
    assert np.linalg.norm(hard,axis=2).max()<=L+1e-8


def test_rotation_and_constrained_velocity_feedback():
    rng = np.random.default_rng(118)
    n = 12
    theta = np.arange(n)*2*np.pi/n
    initial = 17.0*np.column_stack((np.cos(theta),np.sin(theta)))
    rotation = np.array([[0.,1.],[-1.,0.]])
    signs = np.where(np.arange(n)%2==0,-1,1)
    params = np.tile([.5,2.,1.,0.,.4],(n,1))
    params[:,3] = signs*2.7
    eps = rng.normal(size=(20,n,3))
    x,peak = rollout(initial,signs,L,params,theta,eps,2.,.2,-.4)
    rotated,_ = rollout(initial@rotation,signs,L,params,theta+np.pi/2,eps,2.,.2,-.4)
    np.testing.assert_allclose(rotated,x@rotation,atol=1e-9)
    i,j = np.triu_indices(n,1)
    assert (np.linalg.norm(x[:,i]-x[:,j],axis=2)>=D-1e-8).all()
    assert np.linalg.norm(x,axis=2).max()<=L+1e-8
    assert peak>1
    # Blocked motion cannot survive as an inward/outward velocity on the next step.
    eps = np.array([[[2.,0.,0.]], [[-1.,0.,0.]]])
    x,_ = rollout([[L,0]],[1],L,[[.8,0.,0.,0.,0.]],[0],eps,0.,0.,0.)
    np.testing.assert_allclose(x[:,0,0],[L,L,L-.2])


def test_invalid_states_raise():
    with pytest.raises(RuntimeError,match='coincident'):
        projected_steps(np.zeros((1,2,2)),np.zeros((1,2,2)),L)
    with pytest.raises(ValueError,match='shape'):
        projected_steps(np.zeros((2,3)),np.zeros((2,3)),L)


def test_dense_arena_uses_identical_projection_for_fit_and_rollout():
    rng = np.random.default_rng(42)
    n = 40
    phase = rng.uniform(0, 2*np.pi, n)
    theta = rng.uniform(0, 2*np.pi, n)
    starts = L*np.sqrt(rng.random((n,1)))*np.column_stack((np.cos(theta),np.sin(theta)))
    spin = np.where(np.arange(n)%2==0,-1.,1.)
    params = np.tile([.5,2.,.6,0.,.4],(n,1))
    params[:,3] = 3.5*spin
    noise = rng.normal(0,.7,(275,n,3))
    x,_ = rollout(starts,spin,L,params,phase,noise,2.1,0.,0.)
    i,j = np.triu_indices(n,1)
    assert np.linalg.norm(x[:,i]-x[:,j],axis=2).min() >= D-1e-8
    assert np.linalg.norm(x,axis=2).max() <= L+1e-8
    # No closing speed at initialization. The first proposal is body motion only.
    direction = np.column_stack((np.cos(phase),np.sin(phase)))
    left = np.column_stack((-np.sin(phase),np.cos(phase)))
    proposed = (2.+noise[0,:,0,None])*direction + (spin*(.6+noise[0,:,1]))[:,None]*left
    realized = projected_steps(starts[None],proposed[None],L)
    np.testing.assert_allclose((x[1]-x[0])/.2,realized[0],rtol=0.,atol=1e-11)
