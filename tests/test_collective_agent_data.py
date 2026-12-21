"""Small observation fixtures. No calibration or particle evolution."""
import numpy as np
import pytest

from rtj.collective import agent_data as data


def fixture():
    # 3 grid samples after the prefix at native frames 1250, 1255 and 1260.
    pos = np.broadcast_to(np.array([[17.95, 0.], [0., 2.]]), (1261,2,2)).copy()
    angle = np.arange(len(pos))[:, None] * np.array([-.05, .06])
    return [12, 14], pos, angle, 25, 50, 18.065


def test_tracking_denominators_and_intermediate_rejection(tmp_path):
    rec = fixture()
    rec[1][1253, 0, 0] = 18.02   # rejection between two valid grid samples
    st = data._stage(5, rec)
    assert st.label == 'N40_PWM20_D41'
    np.testing.assert_array_equal(st.spin, [-1, 1])
    np.testing.assert_array_equal(st.angle, rec[2][1250::5])
    np.testing.assert_array_equal(st.links[:,0], [False,False,True])
    assert np.all(st.valid)
    t = data.tracking_summary({(5,2):st},tmp_path)
    row = t[(t.spin=='both') & (t.region=='wall')].iloc[0]
    assert row.native_finite == 11 and row.native_valid == 10
    assert row.grid_valid == 3 and row.link_valid_end == 2
    assert row.native_above_18 == 1 and row.link_rate_valid == .5
    assert np.isnan(t[(t.spin=='ccw') & (t.region=='wall')].link_rate_valid.item())


def test_nonfinite_heading_and_valid_endpoints():
    rec = fixture()
    rec[2][1255,1] = np.nan
    rec[1][1260,0,0] = 18.02
    st = data._stage(5,rec)
    assert np.isfinite(st.angle).all()
    assert not st.valid[1,1] and not st.links[:,1].any()
    row, = (r for r in st.tracking if r['region']=='wall' and r['spin']=='cw')
    assert row['link_finite_end'] == 2 and row['link_valid_end'] == 1
    assert row['link_rate_valid'] == 1. and row['link_rate_finite'] == .5


def test_pre_gap_speed_uses_only_last_certified_displacement():
    rec = fixture()
    rec[1][1250, 0] = [17.91, -.03]
    rec[1][1258, 0, 0] = 18.02
    st = data._stage(5, rec)
    row, = (r for r in st.tracking if r['region']=='wall' and r['spin']=='cw')
    assert row['n_before_loss'] == 1 and row['n_before_kept'] == 0
    assert row['speed_before_loss'] == pytest.approx(.25)
    assert row['abs_tangent_before_loss'] == pytest.approx(.15)
    assert np.isnan(row['speed_before_kept'])
    interior, = (r for r in st.tracking if r['region']=='interior' and r['spin']=='ccw')
    assert interior['n_before_loss'] == 0 and interior['n_before_kept'] == 1
    assert interior['speed_before_kept'] == 0.


def test_unknown_sign_average_stays_undefined():
    st = data._stage(5, fixture())
    values = {('P4','share_ge3'):0., ('P3','all'):.5,
              ('P7','cw'):0., ('P7','ccw'):np.nan}
    obs = data._observation(st,values)
    assert obs['links_cw'] == 2 and obs['links_ccw'] == 0
    assert obs['p7_cw'] == 0. and np.isnan(obs['mag'])
    assert obs['occ'] == pytest.approx(4.87/(2*np.pi*18.065))
    values['P7','ccw'] = 0.
    with pytest.raises(ValueError):
        data._observation(st,values)


def test_loader_respects_internal_limit_and_external_opt_in(monkeypatch, tmp_path):
    def records(path,series):
        ids,xy,ang,*meta = fixture()
        yield ids[:1],xy[:,:1],ang[:,:1],*meta
        pytest.fail('Loaded a larger stage')

    monkeypatch.setattr(data.tracks,'records',records)
    monkeypatch.setattr(data.tracks,'external',lambda d:pytest.fail('Unrequested external input'))
    stages = data.load_stages(tmp_path,max_n=1)
    assert set(stages)=={(1,1),(2,1),(3,1)}
    assert all(st.label==f'S{s}_N1' for (s,_),st in stages.items())
