import numpy as np
from rtj.collective.current_diagnostics import split


def test_wall_and_fluctuations_are_separated():
    t = np.zeros((2, 20, 3))
    pred = np.zeros_like(t)
    pred[:,:,2] = 3
    pred[:,::2,0] = 1
    pred[:,1::2,0] = -1
    z = split(t, pred, np.array([False,False,True]))
    np.testing.assert_allclose([z['mse'],z['mean_mse'],z['fluct_mse'],
                                z['mean_wall_mse'],z['wall_mse'],z['pred_wall_T']],
                               [10/3,3,1/3,3,3,3])
