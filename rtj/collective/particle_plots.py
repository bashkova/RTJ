"""Replot the registered field and prediction diagnostics from aggregate CSVs."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

INK = '#17334b'
MUTED = '#425b6c'
BLUE = '#006898'
ORANGE = '#be4c10'
GREEN = '#11705b'
GRID = '#d7e1e6'
SIZES = np.arange(16, 31)


def _fig(title, subtitle, height=8.5):
    fig = Figure(figsize=(14, height), facecolor='white')
    FigureCanvasAgg(fig)
    fig.text(.073, 1-.28/height, title, size=20, weight='bold', color=INK, va='top')
    fig.text(.073, 1-.73/height, subtitle, size=12, color=MUTED, va='top')
    return fig


def _axis(ax, title):
    ax.set_title(title, fontsize=12, color=INK, fontweight='bold', loc='left', pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, lw=.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#aabfc9')
    ax.tick_params(colors=MUTED, length=3, labelsize=10, pad=4)
    ax.set_xlim(15.45, 30.55)
    ax.set_xticks(SIZES[::2])


def _legend(fig, handles, height=8.5):
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.067, 1-1.28/height),
               frameon=False, labelcolor=INK, ncol=len(handles), fontsize=11,
               handlelength=2.2, columnspacing=2.0, handletextpad=.7)


def _footer(fig, text, height=8.5):
    fig.text(.53, .68/height, 'Число роботов, N', fontsize=12, ha='center', color=INK)
    fig.text(.073, .22/height, text, fontsize=10.5, color=MUTED)


def balance(out):
    """Show the numerical test and the diagnostic including tracking losses."""
    df = pd.read_csv(out/'continuity.csv')
    all_methods = pd.read_csv(out/'quadrature.csv')
    primary = all_methods[(all_methods.method == 'gauss2') & (all_methods.smooth == '1s')]
    keys = ['series', 'spin', 'N']
    cols = ['Q_cert', 'lo', 'hi', 'Q_all']
    pd.testing.assert_frame_equal(df.set_index(keys)[cols].sort_index(),
                                  primary.set_index(keys)[cols].sort_index())
    cert = (df.Q_cert <= .1).sum()
    exceeded = int((df.Q_all > .1).sum())
    title = 'Непрерывность радиального потока'
    subtitle = (f'Для прослеженных роботов допуск К2 выполнен в {cert} из {len(df)} оценок. '
                f'С учётом разрывов траекторий выше порога оказались {exceeded} оценки.')
    fig = _fig(title, subtitle)
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.1, right=.985, bottom=.155, top=.767, wspace=.096, hspace=.315)
    _legend(fig, [Line2D([], [], marker='o', ls='', color=BLUE, ms=6,
                         label='Прослеженные роботы  $Q_{\\mathrm{cert}}$'),
                  Line2D([], [], marker='s', ls='', markerfacecolor='none',
                         mec=ORANGE, mew=1.3, ms=8, label='С учётом разрывов  $Q_{\\mathrm{all}}$'),
                  Line2D([], [], color=INK, ls='--', lw=1.3, label='Допуск К2 для $Q_{\\mathrm{cert}}$  ·  10%')])
    for i, (sign, name) in enumerate([('cw', 'по часовой стрелке'), ('ccw', 'против часовой стрелки')]):
        for j, ax in enumerate(axes[i]):
            series = j + 1
            q = df[(df.series == series) & (df.spin == sign)].sort_values('N')
            np.testing.assert_array_equal(q.N, SIZES)
            x, y = q.N, q.Q_cert*100.
            z = q.Q_all*100.
            _axis(ax, f'Серия {series}  ·  {name}')
            ax.set_yscale('log')
            ax.set_ylim(4e-5, 85)
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_yticks(10.**np.arange(-4, 2),
                          labels=['0,0001', '0,001', '0,01', '0,1', '1', '10'])
            ax.axhline(10, color=INK, lw=1.1, ls=(0, (5, 3)), zorder=1)
            ax.vlines(x, y, z, color='#a9bbc4', lw=1., zorder=2)
            ax.vlines(x, q.lo*100, q.hi*100, color=BLUE, lw=1.1, zorder=3)
            ax.scatter(x, z, s=60, marker='s', facecolors='none', edgecolors=ORANGE, linewidth=1.1, zorder=4)
            ax.scatter(x, y, s=17, marker='o', c=BLUE, zorder=5)
    fig.text(.022, .453, 'Нормированная невязка, %', fontsize=12, va='center',
             ha='center', rotation=90, color=INK)
    _footer(fig, 'Единица повтора — серия (n = 3). Синие отрезки — 95%-е интервалы по блокам 5 с. '
            'Шкала по вертикали логарифмическая.')
    (out/'figures').mkdir(parents=True, exist_ok=True)
    fig.savefig(out/'figures/balance.png', dpi=165)


def _comma(x, _=None):
    return f'{x:g}'.replace('-', '−').replace('.', ',')


def _gain_label(value):
    text = f'{value:+.4f}' if abs(value) < .1 else f'{value:+.1f}'
    return text.replace('.', ',').replace('-', '−') + '%'


def _forecast_figure(scores):
    """Use a common linear scale across folds for each response."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    responses = [('joint', 'Оба потока', GREEN, 'D'),
                 ('Phi', 'Радиальный', BLUE, 'o'),
                 ('Jphi', 'Азимутальный', ORANGE, 's')]
    height = 10.1
    fig = _fig('Ошибка замыкания потоков на отложенных сериях',
               'Показано снижение RMSE относительно диффузионной модели. '
               'Положительные значения означают меньшую ошибку EPDE.', height)
    axes = fig.subplots(3, 3, sharex=True, sharey='row')
    fig.subplots_adjust(left=.085, right=.982, bottom=.144, top=.816, hspace=.36, wspace=.115)
    _legend(fig, [Line2D([], [], marker=marker, markersize=5.5, color=color, lw=1.1, label=name)
                  for _, name, color, marker in responses] +
                 [Line2D([], [], lw=1.2, color=INK, ls='--', label='Равная ошибка')], height)
    for i, (flux, name, color, marker) in enumerate(responses):
        for j, (fold, series) in enumerate(zip('ABC', (3, 2, 1))):
            ax = axes[i, j]
            g = scores.loc[(scores.fold == fold) & (scores.held_series == series)
                           & (scores.flux == flux)].copy()
            overall = g.loc[g.N == '16-30', 'gain_pct'].item()
            g['size'] = pd.to_numeric(g.N, errors='coerce')
            q = g.loc[g['size'].notna()].sort_values('size')
            np.testing.assert_array_equal(q['size'], SIZES)
            x, y = q['size'], q.gain_pct
            _axis(ax, f'{fold}  ·  серия {series}')
            ax.set_title('N = 16–30    ' + _gain_label(overall), loc='right',
                         fontsize=10.6, color=color, fontweight='bold', pad=9)
            ax.axhline(0, color=INK, lw=1.0, ls=(0, (5, 3)), zorder=1)
            ax.vlines(x, q.gain_lo, q.gain_hi, color=color, alpha=.72, lw=1.2, zorder=2)
            ax.plot(x, y, color=color, marker=marker, lw=1., ms=4.4,
                    markeredgewidth=.4, markeredgecolor='white', zorder=3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(FuncFormatter(_comma))
            ax.margins(y=.10)
            if j == 0:
                ax.set_ylabel(name + ', %', fontsize=12, color=INK, labelpad=9)
    _footer(fig, 'Единица повтора — серия (n = 3). Отрезки — 95%-е интервалы по блокам 5 с. '
            'Справа над каждым графиком — результат по всем 15 записям.', height)
    return fig


def plot_all(out: Path):
    """Build both figures from the same decimal CSV values used for review."""
    balance(out)
    scores = pd.read_csv(out/'scores.csv', dtype={'N': str})
    fig = _forecast_figure(scores)
    fig.savefig(out/'figures/forecast.png', dpi=165)
