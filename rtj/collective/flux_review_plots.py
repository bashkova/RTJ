"""Replot the internal bandwidth experiment and same-ID decomposition from CSVs."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .particle_plots import BLUE, ORANGE, GREEN, INK, MUTED, GRID, _fig, _legend, _comma

STYLES = [(BLUE, 'o'), (ORANGE, 's'), (GREEN, 'D')]
CAPTIONS = ['Полные поля', 'Флуктуации относительно среднего профиля']


def _axes(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#aabfc9')
    ax.tick_params(colors=MUTED, labelsize=11, length=3, pad=5)
    scale = getattr(ax, axis+'axis')
    scale.set_major_formatter(FuncFormatter(_comma))
    scale.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    (ax.axhline if axis == 'y' else ax.axvline)(0, color=INK, lw=1.1, ls=(0, (5, 3)))


def _key(labels):
    return [Line2D([], [], marker=marker, ls='', color=color, ms=7, label=label)
            for label, (color, marker) in zip(labels, STYLES, strict=True)]


def _width_figure(table):
    full = table[table.spin == 'both']
    series = sorted(full.series.unique())
    widths = np.array(sorted(full.sigma_cm.unique()))
    fig = _fig('Коэффициенты потоков при разной ширине сглаживания',
               'При оценке κ учитывается движение у стенки. Коэффициент D в модели Φ = D(n/R − ∂$_R$n) оценён без ограничения знака.')
    _legend(fig, _key([f'Серия {s}' for s in series]))
    axes = fig.subplots(2, 2, sharex=True, sharey='row')
    fig.subplots_adjust(left=.116, right=.972, top=.756, bottom=.182,
                        hspace=.143, wspace=.105)
    for j, field in enumerate(('full', 'fluct')):
        axes[0, j].set_title(CAPTIONS[j], fontsize=13, color=INK, fontweight='bold', pad=12)
        for i, (name, ylabel) in enumerate([('kappa', 'Азимутальный поток\nκ, см²/с'),
                                            ('D_area', 'Радиальный поток\nD, см²/с')]):
            ax = axes[i, j]
            _axes(ax, 'y')
            for k, (s, (color, marker)) in enumerate(zip(series, STYLES, strict=True)):
                data = full[(full.series == s) & (full.component == field)].sort_values('sigma_cm')
                np.testing.assert_array_equal(data.sigma_cm, widths)
                x = np.arange(len(widths)) + (k-1)*.116
                low, high = data[name+'_lo'], data[name+'_hi']
                ax.vlines(x, low, high, color=color, lw=1.6)
                ax.hlines([*low, *high], np.tile(x, 2)-.023, np.tile(x, 2)+.023,
                          color=color, lw=1.2)
                ax.scatter(x, data[name], s=54, c=color, marker=marker, edgecolor='white',
                           linewidth=.6, zorder=4)
            ax.margins(y=.09)
            ax.set_xlim(-.48, len(widths)-.52)
            ax.set_xticks(np.arange(len(widths)), [_comma(v) for v in widths])
            if not j:
                ax.set_ylabel(ylabel, fontsize=11.5, color=INK, labelpad=10)
    fig.text(.544, .095, 'Ширина гауссова ядра σ, см', color=INK, fontsize=12, ha='center')
    fig.text(.073, .036, f'Единица повтора — серия (n = {len(series)}). В каждой серии N = 16–30. '
             'Отрезки — 95%-е интервалы по временным блокам длиной 5 с.', color=MUTED, fontsize=10.6)
    return fig


def _pairs_figure(table):
    full = table[(table.spin == 'both') & (table.metric == 'kappa') & (table['resample'] == 'records')]
    series = sorted(full.series.unique())
    if full.n_records.nunique() != 1 or full.N.nunique() != 1:
        raise ValueError('Expected the same size range in all series')
    np.testing.assert_allclose(full.total, full['self']+full.pair, rtol=0., atol=1e-10)
    height = 7.7
    fig = _fig('Вклады в коэффициент κ при градиенте плотности',
               'При σ = 1 см отдельно учтены слагаемые с совпадающими и разными ID. Справа у каждого робота вычтен средний профиль.',
               height)
    _legend(fig, _key(['Один и тот же робот', 'Разные роботы одной хиральности', 'Сумма']), height)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=.112, right=.918, top=.738, bottom=.202, wspace=.374)
    for j, signal in enumerate(('raw', 'fluct')):
        ax = axes[j]
        ax.set_title(CAPTIONS[j], fontsize=12.5, color=INK, fontweight='bold', pad=13)
        _axes(ax, 'x')
        df = full[full.signal == signal].sort_values('series')
        np.testing.assert_array_equal(df.series, series)
        y = np.arange(len(series))[::-1]
        ax.set_yticks(y, [f'Серия {s}' for s in series])
        ax.tick_params(axis='y', labelleft=True, length=0, pad=9)
        ax.set_ylim(-.48, len(series)-.52)
        ax.margins(x=.058)
        for level in y[1:]:
            ax.axhline(level+.5, color=GRID, lw=.9)
        for k, name in enumerate(('self', 'pair', 'total')):
            color, marker = STYLES[k]
            pos = y + (1-k)*.245
            lo, hi = df[name+'_lo'], df[name+'_hi']
            ax.hlines(pos, lo, hi, color=color, lw=1.6)
            ax.vlines([*lo, *hi], np.tile(pos, 2)-.032, np.tile(pos, 2)+.032, color=color, lw=1.2)
            ax.scatter(df[name], pos, marker=marker, c=color, s=56, edgecolor='white',
                       linewidth=.6, zorder=4)
            for p, value in zip(pos, df[name]):
                val = f'{value:+.3f}'.replace('.', ',').replace('-', '−')
                ax.text(1.019, p, val, transform=ax.get_yaxis_transform(), va='center',
                        fontsize=10.8, color=color, weight='bold' if k == 2 else 'normal')
    fig.text(.52, .108, 'Вклад в κ, см²/с', color=INK, fontsize=12, ha='center')
    fig.text(.073, .038, f'Единица повтора — серия (n = {len(series)}). В каждой серии по {int(full.n_records.iloc[0])} '
             'записей при N = 16–30. Отрезки — 95%-е интервалы по целым записям.',
             color=MUTED, fontsize=10.6)
    return fig


def plot_internal(out: Path):
    """Render the two figures from the corresponding review tables."""
    out = Path(out)
    folder = out/'figures'
    folder.mkdir(exist_ok=True, parents=True)
    width = _width_figure(pd.read_csv(out/'bandwidth_series.csv'))
    width.savefig(folder/'bandwidth.png', dpi=165)
    pairs = _pairs_figure(pd.read_csv(out/'flux_pairs.csv'))
    pairs.savefig(folder/'flux_pairs.png', dpi=165)
