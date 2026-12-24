# Воспроизведение опубликованного этапа 2

[Итоговая проверка](external.md) · [Калибровка](report.md) · [Протокол](protocol.md) · [Расширение выборки](extension.md) · [Этап 1](../stage1/report.md) · [Поправка к хиральностям](../../errata.md)

Параметры, код и критерии зафиксированы в локальном коммите e835d45 до расчёта пристенных и контактных показателей PWM 10. Независимая рецензия проверила именно локальную версию. Ветка GitHub опубликована после приёмки. Её даты показывают момент публикации. Порядок исходных этапов сохранён.

## Как повторить

В корне клона ветки contact-stage2 на Linux с Python 3.12 и g++ выполните

```bash
python -m pip install -r envs/requirements-collective.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -rs
d=docs/contact/stage2
sha256sum --check "$d/frozen/SHA256SUMS"
python tools/contact_verification/verify.py "$d/external" "$d/tables/rotation_selected.csv"
```

Последняя команда пересчитывает сравнение моделей по 1 800 строкам, не запуская симулятор. Ожидается итог none. Для полного повтора внешней части нужны доступ к коммиту фиксации и новый каталог вывода. Три групповых записи уже входят в репозиторий. Дополнительные одиночные CSV и видео для этого запуска не требуются.

```bash
rev=5445b146c7638d336f41b3922dedd919d897198e
python -m rtj.contact.transfer evaluate "$rev" runs/check
python tools/contact_verification/verify.py runs/check "$d/tables/rotation_selected.csv"
PYTHONPATH=. python tools/contact_verification/obs_replay.py runs/check_obs.csv --compare runs/check/observed.csv
PYTHONPATH=. python tools/contact_id_audit.py "$rev" runs/check_id.csv
python tools/plot_contact_transfer.py runs/check/bands.csv runs/predictions.png
```

Для повтора калибровки PWM 20 потребуются три архива серий роста. Если нужна повторная оценка самих одиночных профилей PWM 10, переменная TRACKS должна указывать на каталог с [24 исходными CSV](axes/additional/README.md) под оригинальными именами. Код проверяет их SHA-256. Исходные видео и дополнительные CSV не распространяются в этой ветке.

```bash
python -m rtj.io.sweeps
python -m rtj.contact.calibrate all runs/cal
python -m rtj.contact.describe20 runs/cal runs/known
python -m rtj.contact.expanded "$TRACKS" runs/rebuild
```

## Соответствие версий

В публичном экспорте из трёх документов убраны прямые ссылки на исходники. Это [сверка осей](axes/README.md), [дополнительные записи](axes/additional/README.md) и [расширение](extension.md). В двух списках SHA-256 изменено по одной строке для соответствующего Markdown. Код, численные параметры, алгоритм выбора, измерения, таблицы и рисунки совпадают с принятой версией. [Протокол исходного запуска](external/freeze.txt) содержит локальный коммит и исходную сумму списка. Для воспроизведения на GitHub используйте публичный коммит из команды выше. SHA-256 модели в обеих версиях равен `eb35589b164ceffe38678f4293f7070e30e43ca4e0eb4d3134b08d7bc6b45bd4`.

| Содержание | Локальный коммит | Публичный коммит |
|---|---|---|
| Протокол | `8e58d0b` | [352322d9](https://github.com/bashkova/RTJ/commit/352322d97bc4bfe72fc2b0319e23af453200a0fa) |
| Динамика | `1986824` | [bfe8a2d8](https://github.com/bashkova/RTJ/commit/bfe8a2d818b2ed637c90f4d51d22fd0441f1d513) |
| Число эпизодов | `1e88413` | [6fd30d7c](https://github.com/bashkova/RTJ/commit/6fd30d7c3e1fa5650e4d25732712bf090717e68e) |
| Критерии | `696ebc7` | [5702cff2](https://github.com/bashkova/RTJ/commit/5702cff243d5e23456e4147a52e20621bb2eeb08) |
| Калибровка | `f456e50` | [81b8df1d](https://github.com/bashkova/RTJ/commit/81b8df1d1251aadbfc30dfd02e3de90272a76e50) |
| Сверка осей | `55a5f17` | [5c7b8d13](https://github.com/bashkova/RTJ/commit/5c7b8d1316d5a92f797ce6267c444e200cc27bee) |
| Описательная проверка | `807f780` | [3c4b368d](https://github.com/bashkova/RTJ/commit/3c4b368d9158fcebd50f96898d7ed5c9a8bb6ade) |
| Ограничения исходной выборки | `182a096` | [71a40254](https://github.com/bashkova/RTJ/commit/71a4025407d58c43b3d4b2b1c04114b58a870d5e) |
| Расширение | `22a7b7a` | [8f3f57f4](https://github.com/bashkova/RTJ/commit/8f3f57f49e0a51ee4266602c2bf10b502e19f9b8) |
| Фиксация до проверки | `e835d45` | [5445b146](https://github.com/bashkova/RTJ/commit/5445b146c7638d336f41b3922dedd919d897198e) |
| Итог и перепроверка | `4851b43` | [9929f520](https://github.com/bashkova/RTJ/commit/9929f520292b09f29145022b1f7566dd354219c1) |
