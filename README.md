# RTJ · Динамика роботизированного роя

По траекториям цилиндрических роботов исследуем, как меняются вращение и поступательное движение при сближении с соседями и стенкой. Модели отдельных роботов проверяем на других записях. Для описания всего роя используем агентные симуляции и уравнения полей.

[Локальный закон вращения](docs/LOCAL_SPIN.md) · [Записи и единицы измерения](data/README.md) · [Таблица переноса скриптов](docs/MIGRATION.md)

## Первый эксперимент

Выполните из корня репозитория в окружении Python 3.10 или новее. Для локального закона достаточно NumPy. В файле зависимостей также указаны SciPy и pandas для остальных расчётов и отчётов.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rtj.local.run_spin --train N40_PWM20_D40 --test N40_PWM20_D41 --robot 45 --out runs/id45.json
```

Команда обучает модель робота 45 на арене диаметром 40 см и проверяет её на арене 41 см при том же ШИМ. В консоли выводятся уравнение для изменения угловой скорости за 0,2 с, ошибки по режимам и статистика контактов. В `runs/id45.json` сохраняются коэффициенты и результаты четырёх моделей. Для отдельного обучения каждого общего ID замените `--robot 45` на `--robot all`.

Подробная [постановка задачи](docs/LOCAL_SPIN.md) включает определение контакта и пример экспорта дополнительных записей из ноутбука. Сохранённые таблицы по роботам доступны для [ШИМ 10](results/local/local_spin_N40_PWM10_D40_to_D41.csv) и [ШИМ 20](results/local/local_spin_N40_PWM20_D40_to_D41.csv).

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

В [rtj/epde](rtj/epde/) собраны существующие программы поиска. Для запуска новых поисков нужна установленная в том же окружении совместимая версия внешней библиотеки `epde`. Используются методы `EpdeSearch.createDomain`, `createTrajectory` и класс `CacheStoredTokens`. Версия библиотеки в исходном репозитории не зафиксирована. Если у вас есть рабочая копия EPDE, установите её через `python -m pip install -e /path/to/EPDE`.

```bash
python -m rtj.epde.drift --help
python -m rtj.epde.spin --help
python -m rtj.epde.per_robot --help
```

Предыдущая команда `python run_local_spin.py` также работает. Для остальных скриптов используйте [таблицу перехода](docs/MIGRATION.md). Тесты находятся в [tests](tests/).

[Лицензия](LICENSE.txt)
