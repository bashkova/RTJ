"""Reproducible, headless publication figures for the three growth series."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

_COLORS = ("#006599", "#B85310", "#237E62")
_MARKS = ("o", "s", "^")
_INK = "#192E3F"
_SECONDARY = "#425D70"
_NULL = "#DAE1E7"
_LAGS = ("0.2", "1", "5", "10", "20")
_GROUPS = {"all": "Все пары", "same": "Одинаковая хиральность",
           "diff": "Разная хиральность"}
_LAG_PANELS = [(f"lag_{s}s", f"Лаг {s.replace('.', ',')} с") for s in _LAGS]
# Title, vertical unit, list of facet selectors and their labels.
_SPECS = {
    1: ("Первый пик парной корреляции", "",
        [("peak_height", "Высота g(r)"), ("peak_position", "Положение пика, D")]),
    2: ("Расстояние от центра арены", "Средний радиус, см", [("mean_radius", "")]),
    3: ("Роботы у стенки", "Доля робото-кадров", [("all", "")]),
    4: ("Контактные кластеры", "",
        [("mean_size", "Средний размер кластера для робота"),
         ("share_ge3", "Доля роботов в кластерах из 3 и более")]),
    5: ("Хиральная сортировка", "Разность долей", [("all", f"Серия {s}") for s in (1, 2, 3)]),
    6: ("Угловой момент роя", "Среднее L(t)", [("all", "")]),
    7: ("Азимутальная скорость у стенки", "Скорость, см/с",
        [("cw", "Вращение по часовой стрелке"), ("ccw", "Против часовой стрелки")]),
    8: ("Частота входов в контакт", "Входы на пару за минуту", list(_GROUPS.items())),
    9: ("Длительность завершённых контактов", "Длительность, с",
        [(f"{g}_{q}", f"{name} · {qname}") for g, name in _GROUPS.items()
         for q, qname in (("q25", "Q1"), ("median", "медиана"), ("q75", "Q3"))]),
    10: ("Время в контакте", "Доля паро-кадров", [("all", "")]),
    11: ("Средний квадрат перемещения", "MSD, см²", _LAG_PANELS),
    12: ("Автокорреляция скорости", "C(τ)", _LAG_PANELS),
    13: ("Поступательная скорость", "Средний модуль, см/с", [("all", "")]),
    14: ("Движение центра орбиты", "",
         [("mean_radius", "Средний радиус, см"), ("variance", "Дисперсия положения, см²")]),
}


def _figure(title, rows, cols, number, dark_null=False, profile=False):
    """Use physical page margins so the title never overlaps the plotting area."""
    width = {1: 11, 2: 12, 3: 15, 4: 16}[cols]
    height = 1.65 + rows * (3.85 if rows == 1 else 3.25)
    fig = Figure(figsize=(width, height))
    FigureCanvasAgg(fig)
    fig.text(.073, 1 - .35 / height, title, size=17, weight="bold", va="center")
    series = [Line2D([], [], lw=1.1, color=color, marker=marker, markersize=5,
                     label=f"Серия {s}")
              for s, (color, marker) in enumerate(zip(_COLORS, _MARKS), 1)]
    if dark_null:
        label = "Перестановки знаков, 95 %" if number == 5 else "Случайные диски, 95 %"
        series.append(Patch(color=_NULL, label=label))
    fig.legend(handles=series, loc="center left", ncol=len(series), frameon=False,
               bbox_to_anchor=(.073, 1 - .77 / height), borderaxespad=0, borderpad=0)
    fig.text(.073, .23 / height, "Единица повтора — серия роста группы (n = 3).  "
             + ("Интервалы скрыты для читаемости профилей." if profile else
                "Отрезки — 95 %-е интервалы бутстрепа по блокам 5 с.  Пропуск — нет оценки."),
             size=9.5, color=_SECONDARY, va="center")
    grid = fig.add_gridspec(rows, cols, left=.080, right=.985, bottom=1.02 / height,
                            top=1 - 1.38 / height, wspace=.23, hspace=.51)
    return fig, grid


def _null_band(ax, data, key, perm=False):
    if data.empty:
        return
    lo, hi = "null_lo", "null_hi"
    if perm and "perm_lo" in data and data["perm_lo"].notna().any():
        lo, hi = "perm_lo", "perm_hi"
    if lo not in data or hi not in data:
        return
    values = data.sort_values(key).drop_duplicates(key)
    x = values[key].to_numpy(dtype=float)
    low, high = (values[col].to_numpy(dtype=float) for col in (lo, hi))
    ax.fill_between(x, low, high, color=_NULL, lw=0, zorder=-3)
    if perm:
        ax.axhline(0, color=_SECONDARY, lw=.9, ls="--", zorder=-1)
    elif "null_mean" in values:
        ax.plot(x, values["null_mean"], "--", lw=1, color=_SECONDARY, zorder=-1)


def _track(ax, data, s, key="N"):
    g = data.loc[data["series"] == s].sort_values(key)
    if g.empty:
        return
    x = g[key].to_numpy(dtype=float)
    color = _COLORS[s - 1]
    if key == "N":
        # Separate the three intervals at a stage without pooling series.
        if data["series"].nunique() > 1:
            x = x + (s - 2) * .15
        ax.vlines(x, g["lo"], g["hi"], color=color, alpha=.62, lw=.9, zorder=1)
    ax.plot(x, g["value"], lw=.95 if key == "N" else 1.15,
            marker=_MARKS[s - 1], ms=4.2 if key == "N" else 3.2,
            markevery=1 if key == "N" else max(1, len(g) // 10),
            mec="white", mew=.42, color=color, zorder=2)


def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5EBEF", lw=.7, zorder=-5)
    ax.tick_params(length=3, colors=_SECONDARY)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.margins(y=.09)


def _scalars(data, number, out):
    title, unit, facets = _SPECS[number]
    rows = 3 if number in (9, 11, 12) else 1
    cols = (len(facets) + rows - 1) // rows
    null = number in (1, 2, 3, 4, 5, 10)
    fig, grid = _figure(f"P{number}    {title}", rows, cols, number, dark_null=null)
    for k, (group, heading) in enumerate(facets):
        row, col = divmod(k, cols)
        slot = grid[row, :] if k == 4 and len(facets) == 5 else grid[row, col]
        ax = fig.add_subplot(slot)
        _style(ax)
        d = data.loc[data["subgroup"] == group]
        stages = (k + 1,) if number == 5 else (1, 2, 3)
        if number == 5:
            d = d.loc[d["series"] == k + 1]
        if null:
            _null_band(ax, d, "N", perm=number == 5)
        for s in stages:
            _track(ax, d, s)
        if d["value"].notna().sum() == 0:
            ax.text(.5, .5, "Нет оценки", transform=ax.transAxes,
                    ha="center", color=_SECONDARY)
        if heading:
            ax.set_title(heading, loc="left", pad=10, size=11.2, weight="medium")
        if unit and col == 0:
            ax.set_ylabel(unit)
        if row == rows - 1:
            ax.set_xlabel("Число роботов, N")
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_xlim(.4, 30.6)
    fig.savefig(out / f"P{number:02d}.png", dpi=170)
    fig.clear()


def _profiles(data, out):
    fig, grid = _figure("Профили роя при четырёх размерах группы", 3, 4, None,
                        dark_null=True, profile=True)
    for row, (param, ylabel, xlabel) in enumerate((
        ("P1", "P1    Парная корреляция g(r)", "Расстояние, D"),
        ("P2", "P2    Плотность ρ(R), см⁻²", "Радиус, см"),
        ("P14", "P14    Распределение радиуса, см⁻¹", "Радиус центра орбиты, см"),
    )):
        for col, n in enumerate((2, 10, 20, 30)):
            ax = fig.add_subplot(grid[row, col])
            _style(ax)
            d = data.loc[(data["param"] == param) & (data["N"] == n)]
            if row < 2:
                _null_band(ax, d, "x")
            for s in (1, 2, 3):
                _track(ax, d, s, key="x")
            if row == 0:
                ax.set_title(f"N = {n}", loc="left", size=12, weight="medium")
            if col == 0:
                ax.set_ylabel(ylabel)
            ax.set_xlabel(xlabel)
            if row == 0:
                ax.set_xticks((1, 2, 3, 4))
                ax.set_xlim(.87, 4.03)
            else:
                ax.set_xticks((0, 5, 10, 15, 18))
                ax.set_xlim(-.15, 18.15)
            ax.set_ylim(bottom=0)
    fig.savefig(out / "profiles.png", dpi=170)
    fig.clear()


def plot_all(scalars, curves, out):
    """Generate P01.png through P14.png and the distance/radius profiles."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    options = {
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": _INK,
        "axes.labelcolor": _INK, "axes.edgecolor": "#A0B1BC", "axes.linewidth": .8,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.labelpad": 6, "axes.unicode_minus": True, "legend.fontsize": 10.5,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "xtick.labelsize": 9, "ytick.labelsize": 9,
    }
    with mpl.rc_context(options):
        growth = scalars.loc[scalars["series"].isin((1, 2, 3))]
        for number in _SPECS:
            _scalars(growth.loc[growth["param"] == f"P{number}"], number, out)
        _profiles(curves.loc[curves["series"].isin((1, 2, 3))], out)


def cluster_intervals(sensitivity, out):
    """Compare the registered interval and two exploratory averaging schemes."""
    fig = Figure(figsize=(11.5, 5.3))
    FigureCanvasAgg(fig)
    fig.text(.05, .93, "Доля роботов в контактных группах из трёх и более", fontsize=16,
             weight="bold", color=_INK)
    fig.text(.05, .865, "Точки и отрезки — наблюдение и его 95%-й интервал. Серые линии — 95%-й диапазон случайных укладок.",
             fontsize=10, color=_SECONDARY)
    grid = fig.add_gridspec(1, 3, left=.16, right=.97, bottom=.23, top=.73, wspace=.25)
    for col, n in enumerate((7, 20, 30)):
        ax = fig.add_subplot(grid[0, col])
        ax.spines[['right','top','left']].set_visible(False)
        s = sensitivity[sensitivity.N == n]
        rows = s[s.unit == 'configuration'].sort_values('series')
        for k,r in enumerate(rows.itertuples()):
            x = r.observation*100
            ax.plot([100*r.obs_lo,100*r.obs_hi], [5-k]*2, color=_COLORS[k], lw=2)
            ax.scatter(x,5-k,color=_COLORS[k],s=35, marker=_MARKS[k],zorder=3)
        for k, unit in enumerate(('configuration', '5s_blocks', 'grid_frames')):
            cur = s[s.unit == unit]
            for j,r in enumerate(cur.itertuples()):
                y = 2-k+(1-j)*.08
                ax.plot([100*r.null_lo,100*r.null_hi],[y]*2,lw=2,
                        solid_capstyle='round',color='#8A9DA9')
                if r.null_lo == r.null_hi:
                    ax.scatter([100*r.null_lo],[y],s=8,color='#8A9DA9')
        ax.set_yticks(range(5,-1,-1), labels=['Серия 1','Серия 2','Серия 3','Одна укладка','По блокам 5 с','По отсчётам'] if not col else ['']*6)
        ax.tick_params(axis='y',length=0,pad=9)
        ax.set_ylim(-.5,5.5)
        ax.set_xlabel('Доля, %')
        ax.set_title(f'N = {n}',loc='left',weight='medium')
        ax.grid(axis='x', color='#E5EBEF', lw=.7)
        ax.set_axisbelow(True)
        ax.set_xlim((-.15,4.7) if n==7 else (-1,38) if n==20 else (-2,75))
    fig.text(.05,.055,'Единица повтора — серия (n = 3). Для каждого N использовано 1 000 укладок. Две нижние строки — проверка чувствительности.',fontsize=9.5,color=_SECONDARY)
    fig.savefig(Path(out)/"P04_intervals.png", dpi=170)
    fig.clear()
