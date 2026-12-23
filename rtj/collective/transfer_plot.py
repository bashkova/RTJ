"""External confirmation figure. Uses only the two exported criterion tables."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .particle_plots import BLUE, ORANGE, INK, MUTED, GRID, _fig, _comma


def _num(v):
    return f'{v:.3f}'.replace('.', ',').replace('-', '−')


def _axis(ax, labels, title):
    ax.set_title(title, fontsize=12, color=INK, fontweight='bold', loc='center', pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=GRID, lw=.7)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#aabfc9')
    ax.tick_params(axis='x', colors=MUTED, length=3, labelsize=10, pad=4)
    ax.tick_params(axis='y', colors=INK, length=0, labelsize=11, pad=10)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(_comma))
    ax.set_yticks([3, 2, 1, 0], labels)
    ax.set_ylim(-.52, 3.5)
    ax.axhspan(-.5, .5, color='#f0f5f8', zorder=-1)


def _coeff(ax, col, rows, left):
    y = np.arange(len(rows))[::-1]
    obs = col+'_obs'
    for key in [obs, obs+'_lo', obs+'_hi']:
        if rows[key].nunique() != 1:
            raise ValueError(f'The external estimate for {key} must not depend on the fit')
    one = rows.iloc[0]
    ax.axvspan(one[obs+'_lo'], one[obs+'_hi'], facecolor=ORANGE, alpha=.13)
    ax.axvline(one[obs], color=ORANGE, lw=1.5)
    x = rows[col+'_pred']
    prefix = 'k' if col == 'k40' else 'w'
    lo, hi = rows[prefix+'_min'], rows[prefix+'_max']
    ax.hlines(y, lo, hi, color=BLUE, lw=1.7)
    ax.vlines([*lo, *hi], np.tile(y, 2)-.09, np.tile(y, 2)+.09, color=BLUE, lw=1.25)
    ax.scatter(x, y, marker='o', s=58, color=BLUE, edgecolor='white', linewidth=.7, zorder=4)
    ax.text(0.99 if left else .01, 1.071, _num(one[obs]), color=ORANGE,
            fontsize=12, ha='right' if left else 'left', transform=ax.transAxes, weight='bold')


def _rmse(ax, rows):
    for y, row in zip((3, 2, 1, 0), rows.itertuples()):
        ax.hlines(y, row.rmse_limit, row.rmse, color='#afbec9', lw=1.1)
        ax.scatter(row.rmse_limit, y, marker='|', color=BLUE, s=170, lw=2.3, zorder=4)
        ax.hlines(y, row.rmse_lo, row.rmse_hi, color=ORANGE, lw=1.6)
        ax.scatter(row.rmse, y, marker='D', s=45, color=ORANGE, edgecolor='white',
                   linewidth=.6, zorder=4)
        for val, anchor, offset, ha, color in [(row.rmse_limit, row.rmse_limit, -5, 'right', BLUE),
                                               (row.rmse, row.rmse_hi, 4, 'left', ORANGE)]:
            ax.annotate(_num(val), (anchor, y), xytext=(offset, 0), textcoords='offset points',
                        ha=ha, va='center', color=color, fontsize=10)


def plot_transfer(out: Path):
    """Compare pre-specified limits to measured quantities in each arena."""
    out = Path(out)
    primary = pd.read_csv(out/'external/criteria.csv')
    secondary = pd.read_csv(out/'external/secondary.csv')
    table = pd.concat([primary, secondary], ignore_index=True)
    records, folds = ('D40', 'D41'), ('A', 'B', 'C', 'pooled')
    if set(primary.fold) != set(folds[:3]) or set(secondary.fold) != {folds[3]}:
        raise ValueError('Keep primary fits and sensitivity in distinct files')
    expected = pd.MultiIndex.from_product([records, folds], names=['recording', 'fold'])
    if not table.set_index(['recording', 'fold']).sort_index().index.equals(expected):
        raise ValueError('Expected all folds and the pooled sensitivity in both arenas')
    fig = _fig('Проверка азимутального потока при N = 40',
               'Для переноса двучлена обе оценки должны попасть в интервалы обучения, а RMSE не должна превысить порог.',
               9.0)
    axes = fig.subplots(2, 3, sharex='col', gridspec_kw={'width_ratios': [1, 1, 1.25]})
    fig.subplots_adjust(left=.145, right=.97, top=.766, bottom=.197, wspace=.135, hspace=.45)
    handles = [
        Line2D([], [], lw=1.5, color=BLUE, marker='o', ms=6, label='Оценка по обучению'),
        Line2D([], [], lw=0., color=ORANGE, marker='|', ms=13, mew=2, label='Оценка при N = 40'),
        Line2D([], [], lw=0., color=BLUE, marker='|', ms=12, mew=2, label='Порог RMSE'),
        Line2D([], [], lw=1.5, color=ORANGE, marker='D', ms=5, label='RMSE при N = 40')]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.064, .855),
               frameon=False, labelcolor=INK, ncol=4, fontsize=11, columnspacing=2., handletextpad=.7)
    for i, record in enumerate(records):
        rows = table[table.recording == record].set_index('fold').loc[list(folds)]
        for j, ax in enumerate(axes[i]):
            labels = ['Прогон A', 'Прогон B', 'Прогон C', 'Все серии*'] if j == 0 else ['']*4
            _axis(ax, labels, ['κ(40), см²/с', 'w, см/с', 'RMSE, роботов/с'][j])
        axes[i, 0].text(-.365, 1.071, 'Арена '+record[1:]+' см', transform=axes[i, 0].transAxes,
                        fontsize=12, color=INK, weight='bold')
        _coeff(axes[i, 0], 'k40', rows, True)
        _coeff(axes[i, 1], 'w', rows, False)
        _rmse(axes[i, 2], rows)
    axes[0, 0].margins(x=.065)
    axes[0, 1].margins(x=.065)
    axes[0, 2].margins(x=.22)
    notes = [
        f'Единица внешней проверки — запись (n = {len(records)}, по одной на арену). В обучении каждого прогона 2 серии по 15 записей.',
        '95%-е интервалы для A–C получены по обучающим записям. На внешнем тесте использованы блоки 5 с. Полосы — интервалы для κ и w.',
        '* Дополнительная оценка по всем сериям с перевыборкой серий и записей. Порог — корень из среднего MSE трёх отложенных серий.']
    for i, note in enumerate(notes):
        fig.text(.073, .103-.034*i, note, color=MUTED, fontsize=10.4)
    (out/'figures').mkdir(exist_ok=True, parents=True)
    fig.savefig(out/'figures/transfer.png', dpi=165)
