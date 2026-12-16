# Переход на пакет rtj

Запускайте модуль из корня репозитория командой `python -m`. Например, старой команде `python swarm_spin_epde.py --summary` соответствует `python -m rtj.epde.spin --summary`. Аргументы передаются как раньше. Для `python run_local_spin.py` сохранена совместимость.

В ноутбуках обновите импорты. Например, для загрузки данных используйте

```python
from rtj.io.single import load_track
from rtj.io.swarm import swarm_files, swarm_meta, load_swarm
from rtj.local.spin import make_rows, fit_laws, evaluate
```

Функция `load_track` вынесена из `robot_discovery.py` в [rtj/io/single.py](../rtj/io/single.py). Запускать код отдельного эксперимента при импорте больше не требуется.

## Загрузка данных

| Прежний файл | Модуль |
| --- | --- |
| `swarm_data.py` | [rtj.io.swarm](../rtj/io/swarm.py) |

## Локальные модели

| Прежний файл | Модуль |
| --- | --- |
| `local_spin.py` | [rtj.local.spin](../rtj/local/spin.py) |
| `local_law.py` | [rtj.local.translation](../rtj/local/translation.py) |
| `propulsion_space.py` | [rtj.local.propulsion](../rtj/local/propulsion.py) |
| `run_local_spin.py` | [rtj.local.run_spin](../rtj/local/run_spin.py) |

## Поиск и базовые модели

| Прежний файл | Модуль |
| --- | --- |
| `subset_search.py` | [rtj.search.subsets](../rtj/search/subsets.py) |
| `cxfast.py` | [rtj.search.fast](../rtj/search/fast.py) |
| `robot_bestsubset.py` | [rtj.search.best_subset](../rtj/search/best_subset.py) |
| `robot_wide.py` | [rtj.search.wide](../rtj/search/wide.py) |
| `robot_pipeline_per_robot.py` | [rtj.search.per_robot](../rtj/search/per_robot.py) |
| `robot_diffusion.py` | [rtj.search.diffusion](../rtj/search/diffusion.py) |
| `robot_friction.py` | [rtj.search.friction](../rtj/search/friction.py) |
| `robot_vmemory.py` | [rtj.search.memory](../rtj/search/memory.py) |

## Поиск EPDE

| Прежний файл | Модуль |
| --- | --- |
| `robot_discovery.py` | [rtj.epde.single](../rtj/epde/single.py) |
| `swarm_drift_epde.py` | [rtj.epde.drift](../rtj/epde/drift.py) |
| `score_drift_forms.py` | [rtj.epde.score_drift](../rtj/epde/score_drift.py) |
| `swarm_robot_epde.py` | [rtj.epde.per_robot](../rtj/epde/per_robot.py) |
| `swarm_spin_epde.py` | [rtj.epde.spin](../rtj/epde/spin.py) |

## Симуляция роя

| Прежний файл | Модуль |
| --- | --- |
| `swarm_sim.py` | [rtj.simulation.swarm](../rtj/simulation/swarm.py) |
| `swarm_spin_contact.py` | [rtj.simulation.spin_contact](../rtj/simulation/spin_contact.py) |
| `swarm_contact_law.py` | [rtj.simulation.contact](../rtj/simulation/contact.py) |
| `swarm_heading_replay.py` | [rtj.simulation.heading_replay](../rtj/simulation/heading_replay.py) |
| `swarm_neighbour_drive.py` | [rtj.simulation.neighbour_drive](../rtj/simulation/neighbour_drive.py) |
| `swarm_shared_noise.py` | [rtj.simulation.shared_noise](../rtj/simulation/shared_noise.py) |
| `swarm_system_tokens.py` | [rtj.simulation.system_tokens](../rtj/simulation/system_tokens.py) |

## Поля

| Прежний файл | Модуль |
| --- | --- |
| `swarm_fields.py` | [rtj.fields.cartesian](../rtj/fields/cartesian.py) |
| `swarm_fields_binned.py` | [rtj.fields.binned](../rtj/fields/binned.py) |
| `swarm_field_sim.py` | [rtj.fields.simulate](../rtj/fields/simulate.py) |
| `swarm_fields_polar.py` | [rtj.fields.polar](../rtj/fields/polar.py) |

## Отчёты и визуализация

| Прежний файл | Модуль |
| --- | --- |
| `epde_formulas.py` | [rtj.reports.formulas](../rtj/reports/formulas.py) |
| `epde_style.py` | [rtj.reports.equations](../rtj/reports/equations.py) |
| `epde_systems.py` | [rtj.reports.systems](../rtj/reports/systems.py) |
| `swarm_viz.py` | [rtj.reports.viewer](../rtj/reports/viewer.py) |
| `swarm_scoreboard.py` | [rtj.reports.scoreboard](../rtj/reports/scoreboard.py) |

## Проверки

| Прежний файл | Модуль |
| --- | --- |
| `test_local_spin.py` | [tests.test_local_spin](../tests/test_local_spin.py) |

## Данные и результаты

Имена исходных файлов и сохранённых результатов не изменились. Девять файлов исходных данных расположены в [data](../data/). Результаты сгруппированы по задачам в [results](../results/). Для поиска нужной папки используйте [карту проекта](../README.md#где-искать-код).

Если вы ранее использовали локальный кэш `results/fields/*.npz`, перенесите его в `results/fields/cache/` или пересчитайте поля. Файлы визуализации `results/viz/*.npz` остались на прежнем месте.
