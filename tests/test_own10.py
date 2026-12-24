"""Synthetic no-leakage checks for the free PWM 10 population."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from rtj.collective.agent_motion import _source
from rtj.contact.motion import draw, prepare_pool
from rtj.contact.own10 import fit_free


def _orbit(steps=50, stride=4, sign=1):
    t = np.arange(steps * stride + 1) / stride
    phase = (.62*t + .11*np.sin(1.7*t)) * sign
    x = np.cos(phase) + .1*np.cos(1.3*t)
    y = np.sin(phase)
    angle = ((phase + np.pi) % (2*np.pi) - np.pi)[:, None]
    return np.column_stack((x, y))[:, None, :], angle, np.ones_like(angle, dtype=bool)


@pytest.mark.parametrize('spin', [-1, 1])
def test_fully_free_matches_m0_per_profile(spin):
    x, theta, valid = _orbit(sign=spin)
    profile, = fit_free(x, theta, valid, 18., 4, [17], 'solo')
    links = valid[::4].copy()
    links[0] = False
    reference = _source(SimpleNamespace(series=1, n=1, ids=[17], radius=18.,
                                        spin=[spin], pos=x[::4], valid=valid[::4],
                                        angle=theta[::4], links=links), 0)
    for key in ('spin', 'params', 'count', 'sigma', 'sdw', 'residuals', 'block_starts'):
        assert_allclose(profile[key], reference[key], atol=1e-14)
    assert profile['label'] == 'solo' and profile['wall_checked']
    json.dumps(profile, allow_nan=False)


def test_only_ten_isolated_triples_are_sufficient_for_gaussian_motion():
    x, theta, valid = _orbit(steps=38)
    # Keep exactly ten isolated triples at grid indices 1, 5, ..., 37.
    # Both suppressed frames lie strictly between 0.2 s endpoints.
    valid[9::16] = valid[15::16] = False
    profiles = fit_free(x, theta, valid, 18., 4, [17], 'solo')
    assert len(profiles) == 1
    assert profiles[0]['count'] == 10 and profiles[0]['block_starts'] == []
    stage = SimpleNamespace(n=1, spin=np.array([1]), pos=range(22))
    pars, _, eps, _ = draw(prepare_pool(profiles), stage, 123)
    assert pars.shape == (1, 5) and eps.shape == (21, 1, 3)
    valid[1] = False
    assert fit_free(x, theta, valid, 18., 4, [17], 'solo') == []


def test_blocked_frames_cannot_change_spin_or_either_regression():
    x, theta, valid = _orbit(steps=80)
    x = np.concatenate((x, x + [10., 0.]), axis=1)
    theta = np.column_stack((theta, -theta))
    valid = np.column_stack((valid, valid))
    # After the first 20 steps all positions fail the neighbour criterion.
    x[81:, 1] = x[81:, 0] + [4.87, 0.]
    profiles = fit_free(x, theta, valid, 18., 4, [7, 42], 'pair')
    assert [(p['id'], p['count'], p['spin']) for p in profiles] == [
        (7, 19, 1), (42, 19, -1)]
    theta[81:] = np.arange(len(theta)-81)[:, None] * [-2., 2.]
    x[81:, :, 1] = 4.
    assert fit_free(x, theta, valid, 18., 4, [7, 42], 'pair') == profiles
    with pytest.raises(ValueError, match='radius'):
        fit_free(x, theta, valid, None, 4, [7, 42], 'pair')


def test_geometry_and_visibility_checked_between_grid_points():
    x, theta, valid = _orbit()
    # At least one bad native sample on every grid link.
    wall = x.copy()
    wall[1::4, 0] = [17., 0.]
    assert fit_free(wall, theta, valid, 18., 4, [17], 'solo') == []
    p, = fit_free(wall, theta, valid, None, 4, [17], 'solo')
    assert not p['wall_checked'] and p['count'] == 49
    pair = np.concatenate((x, x + [10., 0.]), axis=1)
    headings = np.column_stack((theta, -theta))
    visible = np.column_stack((valid, valid))
    headings[3::4, 1] = np.nan
    assert fit_free(pair, headings, visible, 18., 4, [1, 2], 'pair') == []
    headings[3::4, 1] = 0.
    pair[2::4, 1] = pair[2::4, 0] + [6., 0.]
    assert fit_free(pair, headings, visible, 18., 4, [1, 2], 'pair') == []


def test_degenerate_profiles_skip_without_guessing_a_sign():
    x, theta, valid = _orbit()
    assert fit_free(x, theta * 0, valid, 18., 4, [17], 'solo') == []
    assert fit_free(x * 0, theta, valid, 18., 4, [17], 'solo') == []
