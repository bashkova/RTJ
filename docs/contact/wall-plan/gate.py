"""Проверка пригодности наблюдений пилота по итоговой таблице пар."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys


PLAN = Path(__file__).with_name("plan.json")
TYPES = ("cw+ccw", "cw+cw", "ccw+ccw")
FIELDS = ("run", "pair_type", "slot_a", "slot_b", "first_contact", "yield_slot")
EXCLUDED = ("outside", "none", "unknown", "unusable", "unknown_yield")
PER_TYPE = 20
MIN_K = 12
MIN_J_MIXED = 8
MIXED = "cw+ccw"


class GateError(ValueError):
    """Ошибка без имён файлов и содержимого полей частного журнала."""


def _plan():
    data = json.loads(PLAN.read_text(encoding="utf-8"))
    if data["gate"] != dict(known_per_type=MIN_K, planned_per_type=PER_TYPE,
                            require_all_types=True, first_contact="wall",
                            known=["slot_a", "slot_b", "both", "neither"],
                            direction=dict(pair_type=MIXED, min_unilateral=MIN_J_MIXED,
                                           requires_all_k=True,
                                           below_threshold="descriptive_only_no_main_direction_study")):
        raise GateError("Порог или определение исходов в plan.json не совпадает с протоколом.")
    rows = data["pairs"]
    plan = {row["run"]: row for row in rows}
    expected = {f"P{i:02}" for i in range(1, 61)}
    if (len(rows) != len(expected) or set(plan) != expected
            or Counter(r["pair_type"] for r in rows) != dict.fromkeys(TYPES, PER_TYPE)):
        raise GateError("Проверьте состав постановок в plan.json.")
    return plan


def _rows(stream):
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    if any(header.count(name) != 1 for name in FIELDS):
        raise GateError("Нужны однозначные заголовки " + ", ".join(FIELDS) + ".")
    columns = [header.index(name) for name in FIELDS]
    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise GateError(f"Строка {reader.line_num}. Проверьте число столбцов.")
        yield reader.line_num, tuple(row[i].strip() for i in columns)


def evaluate(path):
    """Read the six coded fields. Return counts only after all 60 runs validate."""
    plan = _plan()
    seen = set()
    counts = {kind: Counter() for kind in TYPES}
    pairs = {kind: set() for kind in TYPES}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for line, (run, kind, a, b, contact, outcome) in _rows(stream):
            if run not in plan:
                raise GateError(f"Строка {line}. Код постановки отсутствует в плане.")
            if run in seen:
                raise GateError(f"{run}. Нужна одна итоговая строка на постановку.")
            seen.add(run)
            ref = plan[run]
            if (kind, a, b) != (ref["pair_type"], ref["slot_a"], ref["slot_b"]):
                raise GateError(f"{run}. Проверьте тип пары и позиции A и B.")
            result = counts[kind]
            if contact == "wall":
                if outcome not in (a, b, "both", "neither", "unknown"):
                    raise GateError(f"{run}. Укажите допустимое значение yield_slot.")
                if outcome == "unknown":
                    result["unknown_yield"] += 1
                    continue
                result["J" if outcome in (a, b) else outcome] += 1
                if outcome in (a, b):
                    result["first_A" if outcome == a else "first_B"] += 1
                pairs[kind].add(tuple(sorted((ref["slot_a"], ref["slot_b"]))))
            elif contact in ("outside", "none", "unknown", "unusable"):
                if outcome not in ("", "unknown"):
                    raise GateError(f"{run}. Без встречи в полосе уступка не определена.")
                result[contact] += 1
            else:
                raise GateError(f"{run}. Укажите допустимое значение first_contact.")
    if seen != set(plan):
        raise GateError("Пропущены постановки " + ", ".join(sorted(set(plan) - seen)) + ".")
    report = {}
    for kind, count in counts.items():
        report[kind] = {
            "K": count["J"] + count["both"] + count["neither"],
            "unique_pairs": len(pairs[kind]),
            **{name: count[name] for name in ("J", "first_A", "first_B", "both", "neither", *EXCLUDED)},
        }
    return report


def passed(report):
    return all(report[kind]["K"] >= MIN_K for kind in TYPES)


def direction_eligible(report):
    """Minimum counts for planning, not a significance or acceptance test."""
    return passed(report) and report[MIXED]["J"] >= MIN_J_MIXED


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs_csv", help="Итоговый CSV в UTF-8 с разделителем-запятой")
    parser.add_argument("--direction", action="store_true",
                        help="Для кода возврата проверить и K, и J встречных пар")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.pairs_csv)
    except GateError as exc:
        print(exc, file=sys.stderr)
        return 2
    except (OSError, ValueError, csv.Error, KeyError, TypeError):
        print("Проверьте доступность и формат CSV и plan.json.", file=sys.stderr)
        return 2
    print("K — определённые исходы уступки у стенки. J — один робот ушёл первым.")
    for kind, row in report.items():
        mark = "выполнен" if row["K"] >= MIN_K else "не выполнен"
        fraction = f"{row['J']/row['K']:.3f}" if row['K'] else "нет оценки"
        print(f"{kind}   K={row['K']}/{PER_TYPE}   J={row['J']}   "
              f"J/K={fraction}   A={row['first_A']}   B={row['first_B']}   "
              f"both={row['both']}   neither={row['neither']}   "
              f"уникальных пар среди K {row['unique_pairs']}   порог {mark}")
        print("  Исключены   " + "   ".join(f"{key}={row[key]}" for key in EXCLUDED))
    ok = passed(report)
    status = "выполнен" if ok else "не выполнен"
    print(f"Порог пригодности ≥ {MIN_K} из {PER_TYPE} для каждого типа {status}.")
    j = report[MIXED]["J"]
    print(f"Встречные пары cw+ccw. Односторонние уходы J={j}, минимум {MIN_J_MIXED}.")
    if j < MIN_J_MIXED:
        print("Направление уступки только описываем. Основную серию по направлению не планируем.")
    elif not ok:
        print("Минимум J достигнут, но не выполнено условие K. Основную серию не начинаем.")
    else:
        print("Оба порога выполнены. Можно планировать проверку направления уступки.")
    return 0 if (direction_eligible(report) if args.direction else ok) else 1


if __name__ == "__main__":
    sys.exit(main())
