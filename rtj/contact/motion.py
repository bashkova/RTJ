"""M0 profiles for the wall-contact study, in video-counterclockwise coordinates.

The training sample, residuals and random streams are those of collective M0.
Only the growth-series coordinate convention and an optional comparison with
a common population of mirrored profiles are specific to this experiment.
"""
from dataclasses import replace

import numpy as np

from rtj.collective import agent_data, agent_motion
from rtj.collective.agent_motion import fit_pool, prepare_pool

__all__ = ['load_growth', 'fit_pool', 'prepare_pool', 'draw']


def load_growth(data, max_n=10):
    """Load PWM 20 growth recordings only. Larger N requires explicit opt-in.

    The old growth-series coordinates have y down and positive clockwise
    heading increments. Reflect positions, headings and signs together once.
    No such convention is assumed for other recordings.
    """
    stages = agent_data.load_stages(data, external=False, max_n=max_n)
    return {key: replace(st, pos=st.pos * [1., -1.], angle=-st.angle, spin=-st.spin)
            for key, st in stages.items()}


def draw(pool, stage, seed, noise_kind='gaussian', *, pooled=False):
    """Return M0 parameters, initial angles, innovations and profile indices.

    Use fit_pool(load_growth(data), held) to fit both chirality populations
    from the other two series at N=1..5. The main arm samples within the
    target spin. The pooled arm samples across spins and reflects each
    source to the target sign. The transverse body axis already contains
    this sign in M0, so only angular rate and angular noise need reflection.
    """
    if not pooled:
        return agent_motion.draw(pool, stage, seed, noise_kind)
    if not np.isin(stage.spin, [-1, 1]).all():
        raise ValueError('Expected known target spins')
    common = [dict(src, spin=1) for src in pool]
    target = replace(stage, spin=np.ones(stage.n, dtype=int))
    params, phase, eps, indices = agent_motion.draw(common, target, seed, noise_kind)
    mirror = stage.spin * np.array([pool[j]['spin'] for j in indices])
    params[:, 3] *= mirror
    eps[:, :, 2] *= mirror
    return params, phase, eps, indices
