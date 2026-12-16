"""Discover candidate angular response structures with the EPDE forward evaluator."""
from contextlib import redirect_stdout
from dataclasses import replace
import os
import random

import numpy as np

from rtj.local.spin import _fit, _geometry, make_rows, predict, trailing_slopes

SEEDS = (42, 43, 44)
POPULATION = 12
EPOCHS = 5
INSTABILITY = "chi2_centered"


def forward_inputs(rec, robot_id, window, alpha):
    """Use only the fitting prefix. One omega value and one geometry vector per origin."""
    j = rec.robot_ids.tolist().index(robot_id)
    dt = (rec.time[-1] - rec.time[0]) / (len(rec.time) - 1)
    omega = trailing_slopes(rec.angles[:, j], dt, window)
    time = rec.time[window - 1:]
    _, geometry = _geometry(rec, j, alpha, wall_band=0.25, diameter=4.87)
    tokens = {name: x[window - 1:].astype(float) for name, x in geometry.items()
              if np.ptp(x[window - 1:-window]) > 1e-10}
    return time, omega, tokens


def active_terms(eq, tokens):
    """Keep the intercept for OLS and translate active EPDE terms using the symbolic tree."""
    target = eq.structure[eq.target_idx].structure
    if len(target) != 1 or target[0].label != "domega/dx0":
        raise ValueError(f"Unexpected EPDE target: {eq.text_form}")
    terms = set()
    for i, term in enumerate(eq.structure):
        if i == eq.target_idx or eq.weights_final[eq.weight_index(i)] == 0:
            continue
        labels = []
        for factor in term.structure:
            name = str(factor.label)
            if name != "omega" and name not in tokens:
                raise ValueError(f"Unknown EPDE predictor {name}")
            if not np.array_equal(factor.params, [1]):
                raise ValueError(f"Unexpected factor power in {term.name}")
            labels.append(name)
        if not 1 <= len(labels) <= 2:
            raise ValueError(f"Unsupported product {term.name}")
        terms.add("*".join(sorted(labels)))
    return ("const", *sorted(terms))


def search_prefix(time, omega, tokens, window, seed):
    """Get active linear terms and products from the first Pareto level."""
    from epde import CacheStoredTokens, EpdeSearch

    random.seed(seed)
    np.random.seed(seed)
    search = EpdeSearch(
        evaluation_form="forward", forward_lag=window, system_rps_mode="plain",
        instability_metric=INSTABILITY,
        engine="nsga2", use_solver=False, default_preprocessor_type="FD", boundary_width="auto",
        population_size=POPULATION, neighbors_number=3, training_epochs=EPOCHS,
        equation_terms_max_number=5, verbose_params={"show_iter_idx": False},
    )
    _, domain = search.createDomain((time,), ID=0)
    family = CacheStoredTokens(
        token_type="contact", token_labels=list(tokens), token_tensors=None,
        params_ranges={"power": (1, 1)}, params_equality_ranges=None, meaningful=True,
        available_at_origin=True,
    )
    _, trajectory = search.createTrajectory(
        {"omega": omega}, domain, cache_id=0, cached_token_tensors={family: tokens})
    search.fit(data=[trajectory], additional_tokens=[family], max_deriv_order=(1,),
               data_fun_pow=1, equation_factors_max_number={"factors_num": [1, 2],
                                                            "probas": [0.7, 0.3]})
    if getattr(search.optimizer.pareto_levels, "_init_collapsed", False):
        raise RuntimeError(f"EPDE failed to initialise a population for seed {seed}")
    info = search.measurement_summary[0, "omega"]
    horizon = time[window] - time[0]
    if (info["form"] != "forward" or info["rows"] != len(time) - window
            or info["forward_lag"] != window or not np.allclose(info["elapsed_time_range"], horizon)):
        raise ValueError(f"EPDE and the baseline used different rows: {info}")
    front = search.equations(only_print=False, num=1)[0]
    if not front:
        raise RuntimeError(f"No EPDE solutions for seed {seed}")
    return sorted({active_terms(next(iter(solution.vals)), tokens) for solution in front})


def fit_forward(rec, robot_id, window=10, alpha=1.1, seeds=SEEDS):
    """Select by validation RMSE, then refit only that support on the full development clip."""
    split = 3 * len(rec.time) // 4
    prefix = replace(rec, time=rec.time[:split], positions=rec.positions[:split],
                     angles=rec.angles[:split])
    time, omega, tokens = forward_inputs(prefix, robot_id, window, alpha)
    rows = make_rows(rec, robot_id, window=window, alpha=alpha)
    fit = rows.index + window < split
    valid = rows.index - window + 1 >= split
    if not valid.any() or not fit.any():
        raise ValueError("Both fit and validation need two complete windows")
    if not np.allclose(rows.target[fit], omega[window:] - omega[:-window]):
        raise ValueError("Response definition differs from the baseline")
    if not tokens:
        raise ValueError("No varying geometric features in this fitting prefix")

    seen = {}
    with open(os.devnull, "w") as log, redirect_stdout(log):
        for seed in seeds:
            for terms in search_prefix(time, omega, tokens, window, seed):
                seen.setdefault(terms, []).append(seed)
    candidates = []
    for terms in sorted(seen):
        coef = _fit(rows, fit, terms)
        if coef is None:
            continue
        err = (predict(rows.features, coef) - rows.target)[valid]
        candidates.append(dict(terms=list(terms), seeds=seen[terms],
                               validation_rmse=float(np.sqrt(np.mean(err ** 2)))))
    if not candidates:
        raise ValueError("No full-rank EPDE support in the first Pareto levels")
    best = min(c["validation_rmse"] for c in candidates)
    near = [c for c in candidates if c["validation_rmse"] <= 1.001 * best + 1e-12]
    choice = min(near, key=lambda c: (len(c["terms"]), c["validation_rmse"]))
    coef = _fit(rows, slice(None), choice["terms"])
    if coef is None:
        raise ValueError("Rank-deficient refit")
    return dict(**choice, coefficients=coef, step=rows.step, n_train=int(fit.sum()),
                n_valid=int(valid.sum()), candidates=candidates, tokens=list(tokens))
