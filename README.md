# RTJ · Динамика роботизированного роя

По траекториям цилиндрических роботов исследуем, как меняются вращение и поступательное движение при сближении с соседями и стенкой. Модели отдельных роботов проверяем на других записях. Для описания всего роя используем агентные симуляции и уравнения полей.

[Локальный закон вращения](docs/LOCAL_SPIN.md) · [Малый рой и EPDE](docs/SMALL_SWARM.md) · [Записи и единицы измерения](data/README.md) · [Таблица переноса скриптов](docs/MIGRATION.md)

## Первый эксперимент

Выполните из корня репозитория в окружении Python 3.10 или новее. Для локального закона достаточно NumPy. В файле зависимостей также указаны SciPy и pandas для остальных расчётов и отчётов.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rtj.local.run_spin --train N40_PWM20_D40 --test N40_PWM20_D41 --robot 45 --out runs/id45.json
```

Команда обучает модель робота 45 на арене диаметром 40 см и проверяет её на арене 41 см при том же ШИМ. В консоли выводятся уравнение для изменения угловой скорости за 0,2 с, ошибки по режимам и статистика контактов. В `runs/id45.json` сохраняются коэффициенты и результаты четырёх моделей. Для отдельного обучения каждого общего ID замените `--robot 45` на `--robot all`.

Подробная [постановка задачи](docs/LOCAL_SPIN.md) включает определение контакта и пример экспорта дополнительных записей из ноутбука. Сохранённые таблицы по роботам доступны для [ШИМ 10](results/local/local_spin_N40_PWM10_D40_to_D41.csv) и [ШИМ 20](results/local/local_spin_N40_PWM20_D40_to_D41.csv).

## Малый рой и перенос с двух роботов на четырёх

Для трёх серий при ШИМ 20 доступны [протокол и выводы](docs/SMALL_SWARM.md), [уравнения и ошибки по каждому ID](results/local/small/scores.csv) и [сводка](results/local/small/summary.json). При переносе с двух роботов на четырёх ни у одного из шести общих ID добавление признаков соседей не снизило ошибку на кадрах сближения. В четырёх случаях на валидации не было сближений.

```bash
python -m rtj.io.sweeps
python -m rtj.local.small --out runs/small_baseline
python -m pip install -r requirements-epde.txt
python -m rtj.local.small --epde --out runs/small_epde
```

Первая команда скачивает три архива и проверяет их SHA-256. Для базового расчёта достаточно NumPy. Настройки воспроизводимости поиска и разбор случая ID 46 приведены в [описании эксперимента](docs/SMALL_SWARM.md).

## Где искать код

| Задача | Модули | Данные или результаты |
| --- | --- | --- |
| Загрузка траекторий одного робота и роя | [rtj/io](rtj/io/) | [data](data/) |
| Изменение угловой скорости, поступательное движение, взаимодействия | [rtj/local](rtj/local/) | [results/local](results/local/) |
| Перебор структур, трение, диффузия, память | [rtj/search](rtj/search/) | [results/search](results/search/) |
| Поиск уравнений с EPDE | [rtj/epde](rtj/epde/) | [results/epde](results/epde/) |
| Моделирование траекторий всех роботов | [rtj/simulation](rtj/simulation/) | [results/simulation](results/simulation/) |
| Поля плотности и поляризации, сравнение моделей | [rtj/fields](rtj/fields/) | [results/fields](results/fields/) |
| Сводные метрики, уравнения, воспроизведение траекторий | [rtj/reports](rtj/reports/) | [results/viz](results/viz/) |

Пути к данным и результатам заданы в [rtj/paths.py](rtj/paths.py) относительно корня проекта. Параметры `--out` и `--table` принимают пути относительно текущей рабочей папки. Для пробных запусков используйте `runs/`. Эта папка исключена из Git. Некоторые исходные программы при повторном расчёте записывают файлы прямо в `results/`.

В [results/fields/runs](results/fields/runs/) лежат результаты по отдельным записям, в [results/fields/combos](results/fields/combos/) — части перебора комбинаций. Сводные файлы находятся на уровень выше. Промежуточные поля в `results/fields/cache/` вычисляются локально.

## Просмотр сохранённых расчётов

Эти команды работают без установки внешнего EPDE.

```bash
python -m rtj.search.per_robot --summary
python -m rtj.epde.spin --summary
python -m rtj.epde.per_robot --summary
python -m rtj.reports.scoreboard
python -m rtj.reports.viewer --out runs/swarm.html
```

Откройте `runs/swarm.html` в браузере, чтобы сопоставить траектории из эксперимента и симуляции. Для загрузки Chart.js нужен доступ к сети.

## Новые поиски EPDE

В [rtj/epde](rtj/epde/) собраны существующие программы поиска. Для запуска новых поисков нужна установленная в том же окружении совместимая версия внешней библиотеки `epde`. Используются методы `EpdeSearch.createDomain`, `createTrajectory` и класс `CacheStoredTokens`. Для нового эксперимента на малом рое версия зафиксирована в [requirements-epde.txt](requirements-epde.txt). Для ранее сохранённых результатов версия EPDE неизвестна. При воспроизведении старых расчётов можно установить совместимую рабочую копию через `python -m pip install -e /path/to/EPDE`.

```bash
python -m rtj.epde.drift --help
python -m rtj.epde.spin --help
python -m rtj.epde.per_robot --help
```

Предыдущая команда `python run_local_spin.py` также работает. Для остальных скриптов используйте [таблицу перехода](docs/MIGRATION.md). Тесты находятся в [tests](tests/).

[Лицензия](LICENSE.txt)
