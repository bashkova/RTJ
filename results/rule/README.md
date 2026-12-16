# Результаты диагностического расчёта

Все таблицы находятся в [diagnostic](diagnostic/). Формулы имеют статус `candidate`. Слова `pass`, `fail` и `insufficient` в отдельных строках показывают сопоставление с предварительным ориентиром или отсутствие оценки. Утверждённого правила нет.

| Данные | Файлы |
|---|---|
| Разбиение по стадиям, параметры, контроль качества | [Протокол](diagnostic/protocol.json) · [Роботы](diagnostic/robots.csv) · [Фильтры](diagnostic/quality.csv) |
| Собственное движение | [Формы и фронты EPDE](diagnostic/own_form.json) · [Коэффициенты и источник оценки](diagnostic/own_params.csv) |
| Число физических встреч | [До и после отбора](diagnostic/counts.csv) |
| Контроль на обучающих сериях | [Проверки 1 и 5](diagnostic/train_preliminary.csv) · [Отклик](diagnostic/train_response.csv) · [Сдвиг](diagnostic/train_control.csv) |
| Прогон A, тестовая серия 3 | [Формулы](diagnostic/A/rule.json) · [Кандидаты](diagnostic/A/candidates.json) |
| Прогон B, тестовая серия 2 | [Формулы](diagnostic/B/rule.json) · [Кандидаты](diagnostic/B/candidates.json) |
| Прогон C, тестовая серия 1 | [Формулы](diagnostic/C/rule.json) · [Кандидаты](diagnostic/C/candidates.json) |
| Проверки 1–6 | [Значения и интервалы](diagnostic/checks.csv) · [Сравнение направлений вращения](diagnostic/mirror.csv) |
| Отложенные серии по отдельности | [По расстоянию](diagnostic/response.csv) · [Контроль](diagnostic/control.csv) |
| Все малые группы, каждая запись один раз | [По расстоянию](diagnostic/pooled_response.csv) · [Контроль](diagnostic/pooled_control.csv) · [Чувствительность к сдвигу и отбору](diagnostic/placebo.csv) |
| Проверка 7 | [Отдельные повторы](diagnostic/simulation.csv) · [Кривые и квантили](diagnostic/simulation_curves.csv) · [Расхождения](diagnostic/check7.csv) |

В `placebo.csv` буквы A–C обозначают **обучающие** серии каждого прогона. В `control.csv` и `response.csv` они обозначают **отложенную** серию. Значения χ = +1 и −1 соответствуют одинаковому и разному направлению вращения. χ = 0 обозначает общую статистику. Дробные расстояния в таблицах отклика выражены в диаметрах робота.

## Перестроить рисунки без поиска уравнений

Из корня проекта скопируйте сохранённые результаты в отдельный каталог и запустите отчёт. EPDE и исходные архивы для этого шага не требуются.

```bash
python -m pip install -r requirements.txt
python -c "from shutil import copytree; copytree('results/rule/diagnostic', 'runs/plots')"
python -m rtj.rule.report --run runs/plots
```

[Описание анализа](../../docs/LOCAL_RULE.md) · [Начало](../../README.md)
