"""Stage 2 diagnostic figures drawn only from the published tables."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

INK = "#192E3F"
MUTED = "#425D70"
GREY = "#E5EBEF"
THRESHOLD = "#647B6B"
SHADE = "#E8F2ED"
SPINS = (("cw", "По часовой стрелке", "#006599", "o"),
         ("ccw", "Против часовой стрелки", "#B85310", "s"))
FOOT = "Единица повтора — серия (n = 3).  "
WALL = 17.565
RIM = WALL - 0.25 * 4.87


def _format(x, _):
    return f"{x:g}".replace("-", "−").replace(".", ",")


def _figure(title, subtitle, note, extra, rows=1):
    h = 6.05 if rows == 1 else 9.05
    fig = Figure(figsize=(14, h))
    FigureCanvasAgg(fig)
    left = .075
    for top, text, size, weight, color in [
        (.33, title, 17, "bold", INK),
        (.72, subtitle, 11.5, "normal", MUTED),
        (h - .24, FOOT + note, 10, "normal", MUTED),
    ]:
        fig.text(left, 1 - top / h, text, va="center", color=color, size=size, weight=weight)
    handles = [Line2D([], [], lw=1.2, marker=symbol, color=color, label=label, ms=5.5)
               for _, label, color, symbol in SPINS]
    fig.legend(handles=handles + [extra], loc="center left", ncol=3, frameon=False,
               bbox_to_anchor=(left, 1 - 1.13/h), borderpad=0, borderaxespad=0)
    ax = fig.subplots(rows, 3, squeeze=False)
    fig.subplots_adjust(left=left, right=.985, bottom=1.02/h, top=1 - 1.83/h,
                        hspace=.42, wspace=.195)
    for (row, col), a in np.ndenumerate(ax):
        if row == 0:
            a.set_title(f"Серия {col+1}", loc="left", size=12, weight="bold", pad=10)
        a.set_axisbelow(True)
        a.grid(axis="y", color=GREY, lw=.7)
        a.tick_params(length=3, colors=MUTED)
        a.yaxis.set_major_formatter(FuncFormatter(_format))
    return fig, ax


def _track(a, x, y, lo, hi, color, symbol, ribbon=False):
    if ribbon:
        a.fill_between(x, lo, hi, color=color, alpha=.16, lw=0)
    else:
        a.vlines(x, lo, hi, color=color, lw=1, alpha=.8)
    a.plot(x, y, color=color, marker=symbol, lw=1.05, ms=4.8, mew=.45, mec="white")


def _finish(fig, out, name):
    fig.savefig(out / name, dpi=170)
    fig.clear()


def _continuity(data, out):
    passed = data.k2.le(.10).groupby([data.series, data.N]).all()
    fig, grid = _figure(
        "Баланс плотности и радиального потока",
        f"В {len(passed) - passed.sum()} из {len(passed)} записей хотя бы одна из двух оценок превышает порог К2. "
        "По вертикали — логарифмическая шкала.",
        "Отрезки показывают 95%-е интервалы бутстрепа по блокам 5 с. Точки слегка сдвинуты по горизонтали.",
        Patch(facecolor=SHADE, edgecolor=THRESHOLD, label="Допустимый уровень ошибки  ≤ 10 %"))
    minimum = min(5., data.lo.min()*85)
    maximum = max(20., data.hi.max()*115)
    ticks = [m*10.**p for p in range(-4, 6) for m in (1, 2, 5)
             if minimum <= m*10.**p <= maximum]
    for s, a in enumerate(grid[0], 1):
        a.set_yscale("log")
        a.set_yticks(ticks)
        a.yaxis.set_minor_locator(NullLocator())
        a.yaxis.set_major_formatter(FuncFormatter(_format))
        a.set_ylim(minimum, maximum)
        a.axhspan(minimum, 10., color=SHADE, zorder=-2)
        a.axhline(10., color=THRESHOLD, lw=1, ls="--", zorder=-1)
        for k, (spin, _, color, symbol) in enumerate(SPINS):
            d = data[(data.series == s) & (data.spin == spin)].sort_values("N")
            _track(a, d.N + (k-.5)*.27, 100*d.k2, 100*d.lo, 100*d.hi, color, symbol)
        a.set_xticks(np.arange(16, 31, 2))
        a.set_xlim(15.45, 30.55)
        a.set_xlabel("Число роботов, N")
    grid[0, 0].set_ylabel(r"$\langle \varepsilon^2\rangle\,/\,\mathrm{Var}(\partial_t\rho)$, %")
    _finish(fig, out, "continuity.png")


def _residual(rings, out):
    fig, grid = _figure(
        "Распределение ошибки от центра арены к стенке",
        "Каждая точка показывает долю суммы квадратов остатка в круге радиуса R. "
        "Линии соединяют медианы по 15 размерам группы.",
        "В каждой серии использованы записи при N от 16 до 30. Полосы отражают разброс между размерами группы.",
        Patch(facecolor="#CBD4DB", edgecolor="none", label="От 25-го до 75-го процентиля по N"))
    for s, a in enumerate(grid[0], 1):
        for spin, _, color, symbol in SPINS:
            d = rings[(rings.series == s) & (rings.spin == spin)]
            # Each record contributes one cumulative curve before taking quantiles.
            values = d.pivot(index="N", columns="r_cm", values="energy_share")
            edges = np.minimum(values.columns.to_numpy() + .5, WALL)
            lo, med, hi = np.quantile(100*values.cumsum(axis=1), [.25, .5, .75], axis=0)
            _track(a, edges, med, lo, hi, color, symbol, ribbon=True)
        a.set_xlim(.4, 18)
        a.set_xticks([1, 3, 5, 8, 11, 14, 17])
        a.set_ylim(0, 103)
        a.set_xlabel("Радиус круга R, см")
    grid[0, 0].set_ylabel("Накопленная доля, %")
    _finish(fig, out, "residual.png")


def _wall(wall, rings, out):
    fig, grid = _figure(
        "Азимутальное движение роботов двух хиральностей",
        "Сверху — скорость у стенки при разных N. Снизу — профиль потока при N = 30. "
        "Положительное направление — против часовой стрелки.",
        "Отрезки и цветные полосы показывают 95%-е интервалы бутстрепа по блокам 5 с. Пропуски означают отсутствие оценки.",
        Patch(facecolor="#E4E8EC", edgecolor="none", label="Полоса у стенки шириной 0,25 D"), rows=2)
    wall = wall[wall.group == "all"]
    rings = rings[rings.N == 30]
    jl, jh = 1000*rings.jphi_lo.min(), 1000*rings.jphi_hi.max()
    for s, (a, b) in enumerate(grid.T, 1):
        for ax in (a, b):
            ax.axhline(0, color="#8A9DA9", lw=1)
        b.axvspan(RIM, WALL, color="#E4E8EC", zorder=-2)
        for spin, _, color, symbol in SPINS:
            d = wall[(wall.series == s) & (wall.spin == spin)].sort_values("N")
            _track(a, d.N, d.value, d.lo, d.hi, color, symbol)
            d = rings[(rings.series == s) & (rings.spin == spin)].sort_values("r_cm")
            _track(b, d.r_cm, 1000*d.jphi, 1000*d.jphi_lo, 1000*d.jphi_hi, color, symbol,
                   ribbon=True)
        a.set_xlim(.35, 30.65)
        a.set_xticks([1, 5, 10, 15, 20, 25, 30])
        a.set_xlabel("Число роботов, N")
        a.set_ylim(-4, 4)
        b.set_xlim(0, WALL)
        b.set_xticks(np.arange(0, 18, 3))
        b.set_xlabel("Расстояние от центра R, см")
        b.set_ylim(jl-.05*(jh-jl), jh+.05*(jh-jl))
        b.yaxis.set_major_locator(MaxNLocator(nbins=6))
    grid[0, 0].set_ylabel("Скорость у стенки, см/с")
    grid[1, 0].set_ylabel(r"Поток $J_\varphi$, $10^{-3}$ см⁻¹·с⁻¹")
    _finish(fig, out, "wall.png")


def plot_all(out: Path):
    out = Path(out)
    figures = out / "figures"
    figures.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#A0B1BC", "axes.linewidth": .8,
        "axes.spines.right": False, "axes.spines.top": False, "axes.labelpad": 6,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    }):
        rings = pd.read_csv(out / "rings.csv")
        _continuity(pd.read_csv(out / "continuity.csv"), figures)
        _residual(rings, figures)
        _wall(pd.read_csv(out / "wall.csv"), rings, figures)
