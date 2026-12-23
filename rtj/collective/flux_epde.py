"""Fixed-target flux search on EPDE 1e4e6a7's NSGA-II optimizer.

EPDE handles parent tournaments, ranking, crowding, survival, the archive and
the epoch loop. Here the genes are subsets of the prescribed flux library.
This adapter supplies initialization, crossover, mutation and the two
objectives. It does not use EpdeSearch.fit or differentiate a concatenation
of records. Each input Gram represents a single whole training trajectory,
with its measured flux as the last column. Equal-weight OLS on those 30
records is exact up to floating point roundoff.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import warnings

import numpy as np


POPULATION = 48
EPOCHS = 5
N_FEATURES = 43
MAX_TERMS = 6
RANK_RTOL = 1e-12
_SOURCE = {
    'optimizer': 'ec9ea56a4b1d36773d2e2ff45aea2d88d05888a13ecf643951c51367a094487c',
    'operators': '5a18b8a88361d357ee4858ad578609bfa18d0217a70c1e5cfe284294000e990e',
}


def _loss(gram, terms):
    """OLS MSE without intercept. Reject singular correlation submatrices."""
    block = gram[np.ix_(terms, terms)]
    norms = np.sqrt(block.diagonal())
    if not (norms > 0).all():
        return None
    scaled = block / np.outer(norms, norms)
    eig = np.linalg.eigvalsh(scaled)
    if eig[0] <= RANK_RTOL * eig[-1]:
        return None
    rhs = gram[list(terms), -1] / norms
    beta = np.linalg.solve(scaled, rhs)
    return max(0., float(gram[-1, -1] - beta @ rhs))


class _SingleFlux(dict):
    equation_keys = ('flux',)


class _Equation:
    """One labelled fixed-target equation in EPDE's dominance interface."""
    obj_funs = (lambda eq: eq.mse, lambda eq: len(eq.structure_label))

    def __init__(self, terms, mse):
        self.structure_label = terms
        self.equations_labels = (terms,)
        self.text_form = str(terms)
        self.vals = _SingleFlux(flux=self)
        self.mse = mse
        self.obj_fun = np.array([reader(self) for reader in self.obj_funs])
        self.counter = 0

    def incr_counter(self):
        self.counter += 1


class _Variation:
    """Generate one batch of distinct offspring from EPDE's mating pool."""

    def __init__(self, gram, seed):
        from epde.optimizers.nsga.operators import NSGASelection

        self.rng = np.random.default_rng(seed)
        self.select = NSGASelection(['parents_fraction'])
        self.select.params = {'parents_fraction': 1.0}
        self.loss = lru_cache(maxsize=None)(lambda terms: _loss(gram, terms))
        self.generations = 0

    def initial(self):
        population = {}
        for j in range(N_FEATURES):
            mse = self.loss((j,))
            if mse is not None:
                population[j,] = _Equation((j,), mse)
        for _ in range(10000):
            if len(population) == POPULATION:
                return list(population.values())
            size = self.rng.integers(2, MAX_TERMS + 1)
            key = tuple(sorted(self.rng.choice(N_FEATURES, size, replace=False).tolist()))
            if key not in population and (mse := self.loss(key)) is not None:
                population[key] = _Equation(key, mse)
        raise ValueError('Too few nonsingular supports for the initial population')

    def vary(self, a, b):
        """Uniform subset crossover and one admissible add/drop/replace edit."""
        pool = sorted(set(a).union(b))
        size = self.rng.integers(min(len(a), len(b)), max(len(a), len(b))+1)
        child = set(self.rng.choice(pool, size, replace=False).tolist())
        choices = ['replace']
        if size < MAX_TERMS:
            choices.append('add')
        if size > 1:
            choices.append('drop')
        edit = choices[self.rng.integers(len(choices))]
        free = sorted(set(range(N_FEATURES)) - child)
        if edit != 'add':
            child.remove(sorted(child)[self.rng.integers(len(child))])
        if edit != 'drop':
            child.add(free[self.rng.integers(len(free))])
        return tuple(sorted(child))

    def run(self, population_subset, EA_kwargs):
        current = population_subset.population
        self.select.apply(population_subset, arguments=EA_kwargs)
        parents = [eq.structure_label for eq in current for _ in range(eq.counter)]
        if len(parents) != POPULATION:
            raise RuntimeError('Unexpected mating pool size')
        for eq in current:
            eq.counter = 0
        self.rng.shuffle(parents)
        occupied = {eq.structure_label for eq in current}
        children = []
        for attempt in range(10000):
            if len(children) == POPULATION:
                current.extend(children)
                self.generations += 1
                return
            j = attempt % POPULATION
            key = self.vary(parents[j], parents[j ^ 1])
            if key in occupied or (mse := self.loss(key)) is None:
                continue
            occupied.add(key)
            children.append(_Equation(key, mse))
        raise RuntimeError('Unable to generate distinct nonsingular offspring')


def search(grams, seed):
    """Return all nondominated RHS supports, indexed from zero and sorted."""
    grams = np.asarray(grams, dtype=float)
    if grams.shape != (30, N_FEATURES+1, N_FEATURES+1) or not np.isfinite(grams).all():
        raise ValueError('Expected 30 finite training Grams of shape (44,44)')
    if not np.allclose(grams, grams.transpose(0, 2, 1), atol=1e-12, rtol=1e-12):
        raise ValueError('Training Grams must be symmetric')

    import epde.globals as glob
    from epde.interface.search_config import active_config, load_search_config, set_active_config
    from epde.interface.token_family import TFPool
    from epde.optimizers.nsga import optimizer, operators
    from epde.optimizers.moeadd.moeadd import ParetoLevels
    from epde.optimizers.moeadd.supplementary import cycle_safe_nds

    for module in (optimizer, operators):
        source = Path(module.__file__).read_bytes().replace(b'\r\n', b'\n')
        if sha256(source).hexdigest() != _SOURCE[module.__name__.split('.')[-1]]:
            raise RuntimeError('Use the pinned EPDE NSGA-II code at 1e4e6a7')

    cfg = load_search_config(overrides=dict(engine='nsga2', population_size=POPULATION,
                                             training_epochs=EPOCHS, system_rps_mode='plain'))
    old_config, old_rng = active_config(), np.random.get_state()
    old_verbose = getattr(glob, 'verbose', None)
    try:
        # NSGASelection uses NumPy's legacy RNG. Variation has its own PCG64.
        np.random.seed(seed)
        set_active_config(cfg)
        with warnings.catch_warnings():
            glob.init_verbose(show_iter_idx=False, show_warnings=True)
        variation = _Variation(grams.mean(axis=0), seed)
        weights = optimizer.NSGAOptimizer.weights_generation(2, POPULATION-1)
        levels = ParetoLevels([], weights=weights, sorting_method=cycle_safe_nds)
        levels.population = variation.initial()
        levels.levels = levels.sort()
        # The complete initial population is supplied via passed_population.
        # The default random equation constructor therefore needs no tokens.
        engine = optimizer.NSGAOptimizer(
            population_instruct={'pool': TFPool([])}, pop_size=POPULATION,
            solution_params={}, passed_population=levels, best_sol_vals=[0., 1.])
        engine.set_sector_processer(variation)
        engine.optimize(epochs=EPOCHS)
        if variation.generations != 10*EPOCHS:
            raise RuntimeError('Unexpected NSGA-II generation count')
        front = sorted(list(eq.structure_label) for eq in engine.reported_front())
        if not front or front != sorted(list(eq.structure_label) for eq in levels.levels[0]):
            raise RuntimeError('Inconsistent EPDE archive and first level')
        return front
    finally:
        set_active_config(old_config)
        np.random.set_state(old_rng)
        if old_verbose is None:
            if hasattr(glob, 'verbose'):
                del glob.verbose
        else:
            glob.verbose = old_verbose
