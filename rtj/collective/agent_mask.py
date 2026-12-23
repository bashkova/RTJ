"""Stage 3 external, link-only tracking sensitivities after simulation."""
from dataclasses import replace

import numpy as np

from .agent_data import SPINS
from .agent_metrics import score
from .geometry import D


def _masks(stage, pos, seed):
    """Keep all positions. Remove the same number of links in each scenario."""
    p = np.asarray(pos, dtype=float)
    if p.shape != (*stage.valid.shape, 2) or not np.isfinite(p).all():
        raise ValueError('Expected complete simulated tracks on the reference grid')
    rates = {(row['spin'], row['region']): row['link_rate_valid']
             for row in stage.tracking}
    rng = np.random.default_rng(seed + 4_000_000)
    # All arrays below refer to endpoints 1..T-1. Frame 0 has no incoming step.
    x, y = p[1:, :, 0], p[1:, :, 1]
    r = np.sqrt(x*x + y*y)
    wall = r > stage.radius - .25 * D
    velocity = np.diff(p, axis=0) / .2
    cross = np.abs(x*velocity[:, :, 1] - y*velocity[:, :, 0])
    tangent = np.divide(cross, r, out=np.zeros_like(r), where=r > 0)
    masks = {mode: np.ones(stage.valid.shape, bool) for mode in ('random', 'fast')}
    for links in masks.values():
        links[0] = False
    for name, sign in SPINS:
        for region, selected in [('wall', wall), ('interior', ~wall)]:
            rate = rates.get((name, region), np.nan)
            if not 0 <= rate <= 1:
                raise ValueError(f'Missing or invalid tracking rate for {name} {region}')
            t, i = np.nonzero(selected & (stage.spin == sign))
            count = round(len(t) * (1 - rate))
            if not count:
                continue
            random = rng.choice(len(t), size=count, replace=False)
            # At equal |v_phi| break ties in time, then ID-column order.
            fast = np.argsort(-tangent[t, i], kind='stable')[:count]
            masks['random'][t[random]+1, i[random]] = False
            masks['fast'][t[fast]+1, i[fast]] = False
    return masks


def stress(stage, pos, seed):
    """Score random and fast-link losses. Pass the original main run seed."""
    valid = np.ones(stage.valid.shape, bool)
    return {mode: score(replace(stage, valid=valid, links=links), pos)
            for mode, links in _masks(stage, pos, seed).items()}
