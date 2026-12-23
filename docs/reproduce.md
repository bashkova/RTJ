# Воспроизведение коллективной динамики

Все команды выполняются из корня чистого клона на Linux x86-64 в одной сессии Bash. Расчёты записываются в `runs/collective/`, эталоны остаются в [results/collective/](../results/collective/). Для повторного запуска используйте новый клон или сохраните прежний каталог `runs/collective/` под другим именем. Внешняя проверка этапа 2 и симулятор этапа 3 требуют новых выходных каталогов.

## Подготовка

| Что указано в исходных отчётах | Текущий путь | Назначение |
| --- | --- | --- |
| `.python-version-collective` | [envs/.python-version-collective](../envs/.python-version-collective) | CPython 3.12.16 |
| `requirements-collective.txt` | [envs/requirements-collective.txt](../envs/requirements-collective.txt) | Базовая среда для этапов 1 и 3, проверки готовых уравнений этапа 2 |
| `requirements-stage2-v2.txt` | [envs/requirements-stage2-v2.txt](../envs/requirements-stage2-v2.txt) | Полный поиск на этапе 2 с EPDE и CPU-версией PyTorch |

Нужны Git, Python с модулем `venv` и `g++` с C++17 (в исходной среде версия 14.2). Тесты и этап 3 компилируют две библиотеки во временном каталоге. Процессы симулятора используют `fork`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r envs/requirements-collective.txt
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q
python -m rtj.io.sweeps
```

Для установки пакетов и первой загрузки архивов нужен доступ к сети. При наличии локальных копий положите `Experiment_1.zip`, `Experiment_2.zip` и `Experiment_3.zip` в `data/sweeps/` до последней команды. [Загрузчик](../rtj/io/sweeps.py) проверяет SHA-256 каждого ZIP. Для вычислений используется [чтение стадий](../rtj/collective/tracks.py), включая N = 1. Во всех трёх сериях роста N = 1–30, PWM 20, арена 40 см. Внешние записи N = 40 при PWM 20 для арен 40 и 41 см входят в [data/swarm/](../data/swarm/). Измерения роя при PWM 10 в этот расчёт не входят.

## Этап 1. Группы и нулевые модели

```bash
python -m rtj.collective.stage1
python -m rtj.collective.check_spot
python -m rtj.collective.amendment --workers 1
```

В [исходном расчёте](../results/collective/stage1/stage1.md) восемь CSV. `check_spot` заново вычисляет P2, P3, P4 и P10 на записях S1 N10, S2 N20, S3 N30. В [поправке v1.1](../results/collective/stage1_v11/amendment.md) ещё семь CSV. Для сравнения с геометрией используйте `stage1_v11/p4_ratios.csv` и `agreement.csv`. Анализ чувствительности к числу проходов угловой модели входит в команду `amendment`.

## Этап 2. Поля и замыкание потоков

**Полный поиск EPDE** выполняется в отдельной среде. Пропустите этот блок, если нужна только проверка сохранённых уравнений на внутренних и внешних данных. Для установки закреплённой ревизии требуется доступ к GitHub и индексам пакетов.

```bash
python -m venv runs/epde-env
runs/epde-env/bin/python -m pip install -r envs/requirements-stage2-v2.txt
runs/epde-env/bin/python -m rtj.collective.stage2_v2
runs/epde-env/bin/python -m rtj.collective.check_particles
runs/epde-env/bin/python -m rtj.collective.check_closures
```

Итоговая версия [v2](../results/collective/stage2_v2/stage2.md) строит 45 файлов полей для N = 16–30. Поиск запускается при выполнении К2 для всех 90 оценок. Две последние команды проверяют поля и повторяют выбор уравнений по сохранённым кандидатам. Прежняя схема `stage2` для получения итога не нужна.

**Проверка зафиксированных моделей** запускается в базовой среде. При отсутствии `runs/collective/stage2_v2/fields/` первая команда сама строит поля. При наличии каталога она ожидает полный набор из 45 NPZ. [Уравнения](../results/collective/stage2_v2/equations.json) берутся из принятого расчёта.

```bash
python -m rtj.collective.stage2_review
python -m rtj.collective.check_review --internal-only
python -m rtj.collective.stage2_review --external-after-acceptance
python -m rtj.collective.check_review
python -m rtj.collective.current_diagnostics
```

В разбиениях A, B и C отложены серии 3, 2 и 1 соответственно. Внешний расчёт проверяет идентификаторы двух исходных файлов N = 40 и SHA-256 принятых моделей `frozen.json` и `pooled.json`. [Результаты проверки](../results/collective/stage2_review/review.md) включают шесть решений в `stage2_review/external/criteria.csv`. Значение `false` в [итоговом файле](../results/collective/stage2_review/external/status.json) отражает отрицательный научный результат.

## Этап 3. Модели агентов

Этот этап можно воспроизвести сразу после подготовки. Нужны три архива и, для варианта с `--external`, обе записи N = 40. [Протокол и выводы](../results/collective/stage3/stage3.md).

```bash
(cd results/collective/stage3 && sha256sum -c model.sha256.txt)
python -m rtj.collective.agent_metrics --external
python -m rtj.collective.stage3 --workers 1 --external --out runs/collective/stage3
```

`agent_metrics` сверяет метрики 92 записей с принятыми измерениями. Основная команда повторяет калибровку, сравнивает параметры с [моделью](../results/collective/stage3/model.json), запускает симуляции с зафиксированными параметрами и сверяет 18 таблиц с абсолютным допуском 10⁻⁶. Для параллельного запуска увеличьте `--workers`. Для проверки только внутренних данных уберите `--external` в обеих командах, тогда сравниваются 16 таблиц.

После полного расчёта можно повторить сводку без симуляции. Этот вариант использует готовые калибровку и наблюдения. В чистом клоне файлов реализаций нет.

```bash
python -m rtj.collective.stage3 --from-draws runs/collective/stage3/draws --external --out runs/collective/stage3-audit
```

## Сверка таблиц этапов 1 и 2

После полного расчёта выполните блок ниже. При пропуске поиска EPDE уберите `"stage2_v2"` из списка. Порядок строк и столбцов сохраняется. Для чисел задан абсолютный допуск 10⁻⁶. Списки хешей NPZ исключены из численного сравнения, поскольку упаковка массивов и отрисовка PNG могут зависеть от версий библиотек.

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd

base = Path("results/collective")
for stage in ("stage1", "stage1_v11", "stage2_v2", "stage2_review"):
    count = 0
    for ref in sorted((base / stage).rglob("*.csv")):
        if ref.name in {"fields_manifest.csv", "manifest.csv"}:
            continue
        fresh = Path("runs/collective") / ref.relative_to(base)
        pd.testing.assert_frame_equal(
            pd.read_csv(ref), pd.read_csv(fresh), obj=str(fresh),
            check_dtype=False, check_exact=False, atol=1e-6, rtol=0,
        )
        count += 1
    print(stage, count, "CSV")
PY
```
