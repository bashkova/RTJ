> **Архив.** Эта заметка относится к ранней версии проекта. [Итоги](../README.md) и [команды воспроизведения](reproduce.md) обновлены после приёмки трёх этапов.

# Migrating scripts and notebooks to the rtj package

Run commands from the repository root with `python -m` and the module name in the tables below. Keep the original arguments. For example, replace `python swarm_spin_epde.py --summary` with

```bash
python -m rtj.epde.spin --summary
```

The original `python run_local_spin.py` command still works. It calls [rtj.local.run_spin](../rtj/local/run_spin.py).

## Notebook imports

Import `load_track` directly from [rtj.io.single](../rtj/io/single.py). This lets you read the single-robot CSV files without importing the EPDE search in `robot_discovery.py`.

```python
from rtj.io.single import load_track
from rtj.io.swarm import load_swarm, swarm_files, swarm_meta
from rtj.local.spin import evaluate, fit_laws, make_rows
```

## Reading trajectories

| Original file | Python module |
| --- | --- |
| `robot_discovery.py` (data reader) | [rtj.io.single](../rtj/io/single.py) |
| `swarm_data.py` | [rtj.io.swarm](../rtj/io/swarm.py) |

## Local models

| Original file | Python module |
| --- | --- |
| `local_spin.py` | [rtj.local.spin](../rtj/local/spin.py) |
| `local_law.py` | [rtj.local.translation](../rtj/local/translation.py) |
| `propulsion_space.py` | [rtj.local.propulsion](../rtj/local/propulsion.py) |
| `run_local_spin.py` | [rtj.local.run_spin](../rtj/local/run_spin.py) |

## Model selection and baselines

| Original file | Python module |
| --- | --- |
| `subset_search.py` | [rtj.search.subsets](../rtj/search/subsets.py) |
| `cxfast.py` | [rtj.search.fast](../rtj/search/fast.py) |
| `robot_bestsubset.py` | [rtj.search.best_subset](../rtj/search/best_subset.py) |
| `robot_wide.py` | [rtj.search.wide](../rtj/search/wide.py) |
| `robot_pipeline_per_robot.py` | [rtj.search.per_robot](../rtj/search/per_robot.py) |
| `robot_diffusion.py` | [rtj.search.diffusion](../rtj/search/diffusion.py) |
| `robot_friction.py` | [rtj.search.friction](../rtj/search/friction.py) |
| `robot_vmemory.py` | [rtj.search.memory](../rtj/search/memory.py) |

## Equation discovery with EPDE

| Original file | Python module |
| --- | --- |
| `robot_discovery.py` | [rtj.epde.single](../rtj/epde/single.py) |
| `swarm_drift_epde.py` | [rtj.epde.drift](../rtj/epde/drift.py) |
| `score_drift_forms.py` | [rtj.epde.score_drift](../rtj/epde/score_drift.py) |
| `swarm_robot_epde.py` | [rtj.epde.per_robot](../rtj/epde/per_robot.py) |
| `swarm_spin_epde.py` | [rtj.epde.spin](../rtj/epde/spin.py) |

## Swarm simulation

| Original file | Python module |
| --- | --- |
| `swarm_sim.py` | [rtj.simulation.swarm](../rtj/simulation/swarm.py) |
| `swarm_spin_contact.py` | [rtj.simulation.spin_contact](../rtj/simulation/spin_contact.py) |
| `swarm_contact_law.py` | [rtj.simulation.contact](../rtj/simulation/contact.py) |
| `swarm_heading_replay.py` | [rtj.simulation.heading_replay](../rtj/simulation/heading_replay.py) |
| `swarm_neighbour_drive.py` | [rtj.simulation.neighbour_drive](../rtj/simulation/neighbour_drive.py) |
| `swarm_shared_noise.py` | [rtj.simulation.shared_noise](../rtj/simulation/shared_noise.py) |
| `swarm_system_tokens.py` | [rtj.simulation.system_tokens](../rtj/simulation/system_tokens.py) |

## Field models

| Original file | Python module |
| --- | --- |
| `swarm_fields.py` | [rtj.fields.cartesian](../rtj/fields/cartesian.py) |
| `swarm_fields_binned.py` | [rtj.fields.binned](../rtj/fields/binned.py) |
| `swarm_field_sim.py` | [rtj.fields.simulate](../rtj/fields/simulate.py) |
| `swarm_fields_polar.py` | [rtj.fields.polar](../rtj/fields/polar.py) |

## Reports and visualisation

| Original file | Python module |
| --- | --- |
| `epde_formulas.py` | [rtj.reports.formulas](../rtj/reports/formulas.py) |
| `epde_style.py` | [rtj.reports.equations](../rtj/reports/equations.py) |
| `epde_systems.py` | [rtj.reports.systems](../rtj/reports/systems.py) |
| `swarm_viz.py` | [rtj.reports.viewer](../rtj/reports/viewer.py) |
| `swarm_scoreboard.py` | [rtj.reports.scoreboard](../rtj/reports/scoreboard.py) |

## Tests

| Original file | Python module |
| --- | --- |
| `test_local_spin.py` | [tests.test_local_spin](../tests/test_local_spin.py) |

## Data and results

The nine original recordings and channels retain their filenames under [data/single](../data/single/) and [data/swarm](../data/swarm/). See [the data guide](../data/README.md) for recording tags, units and calibration.

Saved output files retain their names under [results](../results/). Use [rtj.paths](../rtj/paths.py) to locate them in Python.

| Output | Directory |
| --- | --- |
| Local models | [results/local](../results/local/) |
| Model selection and baselines | [results/search](../results/search/) |
| EPDE searches | [results/epde](../results/epde/) |
| Swarm simulations | [results/simulation](../results/simulation/) |
| Field models | [results/fields](../results/fields/) |
| Visualisation files | [results/viz](../results/viz/) |

If you cached fields in `results/fields/*.npz`, move those files to `results/fields/cache/` or recompute them. Keep the visualisation files in `results/viz/*.npz`.
