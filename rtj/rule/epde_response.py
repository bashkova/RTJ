"""Use EPDE forward increments to search a common law across robot trajectories."""
from contextlib import redirect_stdout
import io
import random

import numpy as np

from rtj.rule import config


def encode_response(target, width):
    """Encode already measured response rows as forward differences.

    Each observation was computed on the original 10-frame intervals before
    filtering. A trajectory here has m clean rows in chronological order.
    Its first m samples are zero and samples width:width+m hold H * target.
    The forward lag width >= m yields exactly m independent measurement
    equations with elapsed time H. Intermediate padding generates no rows.
    This representation never differences across a gap in the tracking data,
    and prevents the response itself from becoming a predictor at the origin.
    """
    if not 0 < len(target) <= width:
        raise ValueError("Forward width must cover every origin")
    time = np.arange(width + len(target)) * config.H / width
    response = np.concatenate((np.zeros(width), config.H * np.asarray(target)))
    return time, response


def _terms(solution, labels):
    eq = next(iter(solution.vals))
    target = eq.structure[eq.target_idx].structure
    if len(target) != 1 or target[0].label != 'dresponse/dx0':
        raise ValueError("Unexpected forward target")
    terms = []
    for i, term in enumerate(eq.structure):
        if i == eq.target_idx or eq.weights_final[eq.weight_index(i)] == 0:
            continue
        if len(term.structure) != 1 or term.structure[0].label not in labels:
            raise ValueError("EPDE proposed a predictor outside the pair library")
        terms.append(str(term.structure[0].label))
    if eq.weights_final[-1] != 0:
        terms.append("const")
    return tuple(sorted(terms))


def _front(groups, target, predictors, seed):
    from epde import CacheStoredTokens, EpdeSearch

    random.seed(seed)
    np.random.seed(seed)
    # Joint fitting matters: the same-spin columns are identically zero at N=2.
    engine = EpdeSearch(
        evaluation_form='forward', forward_lag=max(map(len, groups)),
        system_rps_mode='plain', system_rps_params={'fill_probability': 0.},
        multisample_mode='joint', multisample_weighting='points',
        instability_metric='chi2_centered', engine='nsga2', use_solver=False,
        default_preprocessor_type='FD', boundary_width='auto',
        population_size=config.EPDE_POP, neighbors_number=3, training_epochs=config.EPDE_EPOCHS,
        equation_terms_max_number=config.EPDE_RULE_TERMS,
        verbose_params={'show_iter_idx': False})
    labels = sorted(predictors)
    tokens = CacheStoredTokens(
        token_type='pair', token_labels=labels, token_tensors=None,
        params_ranges={'power': (1, 1)}, params_equality_ranges=None, meaningful=True,
        available_at_origin=True)
    width = max(map(len, groups))
    tracks = []
    for key, idx in enumerate(groups):
        time, z = encode_response(target[idx], width)
        x = {name: np.pad(predictors[name][idx], (0, width)) for name in labels}
        _, domain = engine.createDomain((time,), ID=key)
        _, track = engine.createTrajectory(
            {'response': z}, domain, cache_id=key, cached_token_tensors={tokens: x})
        tracks.append(track)
    engine.fit(data=tracks, additional_tokens=[tokens], max_deriv_order=(1,), data_fun_pow=1,
               equation_factors_max_number={'factors_num': [1], 'probas': [1.]})
    if getattr(engine.optimizer.pareto_levels, '_init_collapsed', False):
        raise RuntimeError(f"Collapsed EPDE population for seed {seed}")
    for key, idx in enumerate(groups):
        info = engine.measurement_summary[key, "response"]
        if (info["form"] != "forward" or info["rows"] != len(idx)
                or info["forward_lag"] != width
                or not np.allclose(info["elapsed_time_range"], config.H)):
            raise ValueError("EPDE changed the number of response rows or the horizon")
    front = engine.equations(only_print=False, num=1)[0]
    if not front:
        raise RuntimeError(f"Empty EPDE front for seed {seed}")
    return sorted({_terms(sol, labels) for sol in front})


def forward_front(groups, target, predictors, seed):
    """A separate EPDE trajectory for every robot × stage with accepted rows."""
    if not len(target) or any(len(idx) < 3 for idx in groups):
        raise ValueError("chi2_centered needs at least three eligible rows per trajectory")
    if np.max(np.abs(target)) < 1e-12:
        # Zero targets make EPDE's relative error undefined.
        return [()]
    with redirect_stdout(io.StringIO()):
        return _front(groups, target, predictors, seed)
