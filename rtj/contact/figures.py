"""Figures made only from the registered CSV summaries."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from rtj.paths import ROOT

INK = '#182F43'
BLUE, RUST, GREEN, GREY = '#126692', '#B5491C', '#147A6D', '#536572'
PALE = '#E2EBEF'


def num(x, n=2):
    return f'{x:.{n}f}'.replace('.', ',').replace('-', '−')


def panel(ax, title, xlabel, shade=False):
    ax.set_title(title, loc='left', fontweight='semibold', fontsize=13, pad=18)
    ax.set_xlabel(xlabel, labelpad=10)
    ax.tick_params(length=0, pad=7)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: num(x, 1) if x else '0'))
    ax.grid(axis='x', color=PALE, linewidth=.8)
    ax.set_axisbelow(True)
    if shade:
        ax.axvspan(-.1, .1, facecolor='#EBF1E5', zorder=-2)
    ax.axvline(0, color='#7B8995', linewidth=1.1, zorder=-1)
    for sp in ax.spines.values():
        sp.set_visible(False)


def whisker(ax, y, x, lo, hi, color, marker='o'):
    if not np.isfinite([x, lo, hi]).all():
        return
    ax.plot([lo, hi], [y, y], color=color, lw=2, marker='|', ms=8, mew=1.5)
    ax.plot(x, y, marker, color=color, ms=7)


def heading(fig, title, note):
    fig.text(.055, .92, title, weight='bold', size=19)
    fig.text(.055, .86, note, color=GREY, size=11.4)


def growth(frame, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.7, 5.85))
    fig.subplots_adjust(left=.124, right=.962, wspace=.37, bottom=.28, top=.72)
    heading(fig, 'Контакт у стенки в трёх сериях роста',
            'PWM 20   /   N = 16–30     •     Точки — средние по записям. Отрезки — 95%-е интервалы по записям.')
    panel(a, 'A    Сосед другой хиральности минус свой', 'Разность скоростей C, см/с', True)
    panel(b, 'Б    Скорость и длительность контакта', 'Наклон по длительности, см/с²')
    pts = frame[frame.spin == 'all'].sort_values('series')
    for i, t in enumerate(pts.itertuples()):
        y = 2-i
        whisker(a, y, t.c, t.c_lo, t.c_hi, BLUE)
        a.text(t.c, y-.18, num(t.c, 3), color=BLUE, ha='center', va='top', size=10)
        whisker(b, y+.13, t.slope_same, t.slope_same_lo, t.slope_same_hi, GREEN)
        whisker(b, y-.13, t.slope_other, t.slope_other_lo, t.slope_other_hi, RUST, 's')
    a.set_yticks([2, 1, 0], [f'Серия {t.series}\n{t.c_n} из 15' for t in pts.itertuples()])
    a.set_xlim(-.51, .71)
    a.set_xticks(np.arange(-2, 4)/5)
    b.set_yticks([2, 1, 0], [f'Серия {t.series}\n{t.slope_same_n} из 15' for t in pts.itertuples()])
    b.set_xlim(-5.9, .35)
    b.set_xticks(range(-5, 1))
    b.xaxis.set_major_formatter(FuncFormatter(lambda x, _: num(x, 0)))
    for ax in (a, b):
        ax.set_ylim(-.53, 2.45)
    fig.text(.055, .107, 'Зелёная полоса — диапазон ±0,10 см/с.', size=10.4, color=GREY)
    fig.text(.54, .107, '●   Своя хиральность', size=10.4, color=GREEN)
    fig.text(.737, .107, '■   Другая хиральность', size=10.4, color=RUST)
    fig.text(.055, .052, 'Указано число записей с достаточным числом шагов. Наклон описывает связь и не определяет её причину.',
             size=10.4, color=GREY)
    fig.savefig(out/'growth.png', dpi=180)
    plt.close(fig)


def arenas(records, out):
    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    fig.subplots_adjust(left=.225, right=.776, bottom=.29, top=.738)
    heading(fig, 'Влияние границы трекинга при N = 40',
            'PWM 20   /   По одной записи на арену. Две нижние строки получены из одной и той же записи.')
    panel(ax, 'Контраст по типу соседа', 'Разность скоростей C, см/с', True)
    sub = records[(records.series > 3) & (records.spin == 'all')]
    for y, t in zip((2, 1, 0), sub.itertuples()):
        ax.plot([t.perm_lo, t.perm_hi], [y-.1]*2, color='#A2B0BD', lw=4)
        whisker(ax, y+.1, t.c, t.c_lo, t.c_hi, BLUE)
        for col, value in [(1.09, num(t.c, 3)), (1.266, num(100*t.loss, 2)+' %')]:
            ax.text(col, y, value, transform=ax.get_yaxis_transform(), ha='center', va='center',
                    color=INK, fontsize=11)
    for col, label in [(1.09, 'C, см/с'), (1.266, 'Потери')]:
        ax.text(col, 1.09, label, transform=ax.transAxes, ha='center', weight='bold', size=11)
    ax.set_yticks([2, 1, 0], ['Арена 40 см\nпредел 18 см', 'Арена 41 см\nпредел 18,5 см',
                               'Арена 41 см\nпрежний предел 18 см'])
    ax.axhline(1.5, color=PALE, lw=1.1)
    ax.set_xlim(-.544, .36)
    ax.set_ylim(-.49, 2.49)
    fig.text(.066, .115, '●   C и 95%-й интервал по блокам 30 с', color=BLUE, size=10.6)
    fig.text(.48, .115, '━   Центральные 95% перестановок меток соседей', color=GREY, size=10.6)
    fig.text(.066, .055, 'Блоки отражают разброс внутри записи. Потери — доля исключённых шагов у стенки. Полоса — ±0,10 см/с.',
             color=GREY, size=10.1)
    fig.savefig(out/'arenas.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT/'runs/contact/stage1')
    path = parser.parse_args().folder
    plt.rcParams.update({'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': GREY, 'ytick.color': INK, 'font.size': 11})
    growth(pd.read_csv(path/'series.csv'), path)
    arenas(pd.read_csv(path/'records.csv'), path)


if __name__ == '__main__':
    main()
