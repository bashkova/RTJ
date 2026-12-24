import numpy as np
import pandas as pd

from rtj.contact.available100 import DEG, audit, permitted


def observations():
    err = np.tile([-.03,.01],50)
    return pd.DataFrame(dict(front=np.tile(['same','other'],50), label='A',
                             id=1, manual_rad_s=2., error_rad_s=err,
                             abs_error_deg=np.abs(err)*DEG,id_swap=0,tracking_gap=0))


def test_normalization_and_signed_bias():
    r=audit(observations())
    np.testing.assert_allclose([r['error_percent'],r['bias_gap_percent']], [1,2])
    assert permitted(r)


def test_tracking_flags_do_not_disappear():
    for field in ('id_swap','tracking_gap'):
        x=observations()
        x.loc[0,field]=1
        assert audit(x)['n']==100
        assert not permitted(audit(x))


def test_cutoffs_and_sample_size():
    r=audit(observations())
    assert permitted(dict(r,error_percent=10.,bias_gap_percent=5.))
    assert not permitted(dict(r,error_percent=10.001))
    assert not permitted(dict(r,bias_gap_percent=5.001))
    assert not permitted(dict(r,n=99))


def test_keep_extreme_error():
    x=observations()
    x.loc[0,['error_rad_s','abs_error_deg']]=[91/DEG,91]
    r=audit(x)
    assert r['n']==100 and r['max_abs_error_deg']==91
    assert permitted(r)
