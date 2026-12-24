"""Synthetic-only checks of the coordinate conversion and the two M0 arms."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from rtj.collective import agent_data, agent_motion
from rtj.contact import motion


def _stage(series, n):
    t = np.arange(60)
    sign = 1 if series == 1 else -1
    phase = sign * (.63 * t + .12 * np.sin(.9 * t))
    angle = np.tile(phase[:, None], (1, n))
    pos = np.zeros((len(t), n, 2))
    pos[:, 0, 0] = np.cos(phase) + .2 * np.cos(1.7 * t)
    pos[:, 0, 1] = np.sin(phase)
    # Only the first robot supplies a profile. The others are in the wall band.
    pos[:, 1:, 0] = 17.
    valid = np.ones_like(angle, dtype=bool)
    links = valid.copy()
    links[0] = False
    return agent_data.Stage(series, n, f'S{series}_N{n}', np.arange(n), 17.565,
                            pos, valid, np.full(n, sign), links, angle)


def test_growth_loader_reflects_all_axes_once_and_never_opens_external(monkeypatch):
    old = _stage(1, 2)
    calls = []

    def fake_loader(data, external, max_n):
        calls.append((data, external, max_n))
        return {(1, 2): old}

    monkeypatch.setattr(agent_data, 'load_stages', fake_loader)
    for st in (motion.load_growth('growth')[1, 2],
               motion.load_growth('growth', max_n=30)[1, 2]):
        assert_array_equal(st.pos[..., 0], old.pos[..., 0])
        assert_array_equal(st.pos[..., 1], -old.pos[..., 1])
        assert_array_equal(st.angle, -old.angle)
        assert_array_equal(st.spin, -old.spin)
        assert st.links is old.links and st.valid is old.valid
        assert agent_motion._source(st, 0)['params'][3] < 0
    assert calls == [('growth', False, 10), ('growth', False, 30)]


@pytest.fixture
def pool():
    stages = {(s, n): _stage(s, n) for s in (1, 3) for n in range(1, 6)}
    stages[2, 1] = stages[1, 6] = object()  # Disallow fitting held or larger stages.
    pool = motion.fit_pool(stages, held=2)
    assert [(p['series'], p['n']) for p in pool] == [
        (s, n) for s in (1, 3) for n in range(1, 6)]
    return motion.prepare_pool(pool)


def test_chirality_specific_draw_reuses_m0_exactly(pool):
    target = replace(_stage(2, 2), spin=np.array([-1, 1]))
    actual = motion.draw(pool, target, [7, 11])
    expected = agent_motion.draw(pool, target, [7, 11], 'gaussian')
    for a, b in zip(actual, expected):
        assert_array_equal(a, b)
    assert [pool[j]['spin'] for j in actual[3]] == [-1, 1]


@pytest.mark.parametrize('kind', ['gaussian', 'block'])
def test_pooled_profiles_preserve_body_motion_and_mirror_angular_noise(pool, kind):
    target = _stage(2, 5)
    left = motion.draw(pool, target, 11, kind, pooled=True)
    right = motion.draw(pool, replace(target, spin=-target.spin), 11, kind, pooled=True)
    assert left[3] == right[3]
    assert {pool[j]['spin'] for j in left[3]} == {-1, 1}
    assert np.all(left[0][:, 3] < 0.)
    assert_array_equal(left[0] * [1, 1, 1, -1, 1], right[0])
    assert_array_equal(left[1], right[1])
    assert_array_equal(left[2] * [1, 1, -1], right[2])
