"""Seven inventory figures from exported summaries. No tracking files required."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from .stats import CELLS, KINDS, MU, ZONES


INK = '#19364a'
MUTED = '#52697b'
GRID = '#d6dfe4'
BLUE = '#176899'
RUST = '#ad491a'
TEAL = '#006f66'
REGION = {'inner': 'Внутри', 'wall': 'У стенки'}
COLOR = {'inner': BLUE, 'wall': RUST}
PAIR = {k: k.replace('+', ' + ') for k in KINDS}
ROWS = [REGION[z] + '     ' + PAIR[k] for z, k in CELLS]
SCALE = mpl.colors.LinearSegmentedColormap.from_list('ink', ['#f4f7f8', '#95cfda', '#12547b'])


def _fig(size, title, caption):
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    fig.text(.035, 1-.22/size[1], title, weight='bold', fontsize=18, va='top')
    fig.text(.035, 1-.63/size[1], caption, color=MUTED, fontsize=11, va='top')
    return fig


def _save(fig, path, note):
    fig.text(.035, .18/fig.get_figheight(), note, color=MUTED, fontsize=10, va='bottom')
    fig.savefig(path, dpi=175, facecolor='white')
    fig.clear()


def _frame(ax, shape, cols, rows):
    h, w = shape
    ax.set(xlim=(-.5, w-.5), ylim=(h-.5, -.5))
    ax.set_xticks(range(w), cols)
    ax.set_yticks(range(h), rows)
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _cells(ax, values, vmax, label, size=11):
    for (r, c), v in np.ndenumerate(values):
        fraction = min(1., v / vmax) if np.isfinite(v) else 0
        face = SCALE(fraction) if np.isfinite(v) else 'white'
        ax.add_patch(Rectangle((c-.5, r-.5), 1, 1, facecolor=face, edgecolor='white'))
        ax.text(c, r, label(v) if np.isfinite(v) else '—', fontsize=size, ha='center',
                va='center', color='white' if fraction >= .72 else INK)


def _funnel(f, path):
    titles = ['Пересечение 1,10 D', 'Есть секунда до встречи', 'Треки пары непрерывны',
              'Пара была на расстоянии ≥ 1,25 D', 'Видны остальные роботы',
              'Нет третьего ближе 1,50 D', 'Третий не прервал встречу',
              'Исход определён', 'У обоих есть профили']
    fig = _fig((13, 9.5), 'Отбор парных встреч',
               'Остаток после каждого фильтра во всех трёх сериях. Справа указано, сколько встреч осталось и сколько выбыло на этом шаге.')
    axes = fig.subplots(2, 2, gridspec_kw={'height_ratios': [9, 6]})
    fig.subplots_adjust(left=.245, right=.965, top=.827, bottom=.075, hspace=.38, wspace=.15)
    for r, (scope, n) in enumerate([('train', '2–10'), ('counts', '11–30')]):
        for c, zone in enumerate(ZONES):
            x = f[(f.scope == scope) & (f.zone == zone)].sort_values('step')
            ax = axes[r, c]
            remaining = np.r_[x.entered.iloc[0], x.remaining]
            _frame(ax, (len(remaining), 1), [''], titles[:len(remaining)] if c == 0 else ['']*len(remaining))
            ax.set_title(f'{REGION[zone]}     ·     N = {n}', loc='left', color=COLOR[zone])
            maximum = max(1, remaining.max())
            ax.set_xlim(0, maximum*1.41)
            ax.barh(range(len(remaining)), remaining, color=COLOR[zone], height=.64)
            for i, count in enumerate(remaining):
                ax.text(.84, i, str(int(count)), ha='right', va='center', transform=ax.get_yaxis_transform())
                if i:
                    ax.text(1, i, f'−{int(x.lost.iloc[i-1])}', color=MUTED, ha='right',
                            va='center', transform=ax.get_yaxis_transform())
    _save(fig, path, 'Длина полосы отсчитывается от начального числа переходов в каждой панели. При N > 10 подсчитаны только начала встреч.')


def _heatmap(t1, path):
    f = t1.groupby(['zone', 'kind', 'n']).isolated.sum().unstack()
    data = f.reindex(index=CELLS, columns=range(2, 31)).to_numpy()
    fig = _fig((17, 5.45), 'Изолированные начала встреч по размеру группы',
               'Сумма по трём сериям. В каждой ячейке указано число встреч до проверки исходов.')
    ax = fig.add_axes([.144, .245, .83, .535])
    _frame(ax, data.shape, range(2, 31), ROWS)
    _cells(ax, data, max(1., np.nanmax(data)), lambda v: str(int(v)))
    ax.axhline(2.5, lw=1.5, color=INK)
    ax.axvline(8.5, lw=2, color=RUST)
    ax.set_xlabel('Число роботов в арене, N', labelpad=8)
    _save(fig, path, 'Вертикальная линия отделяет N = 2–10 от N = 11–30. Промежуточная область исключена. Прочерк означает отсутствие данных.')


def _wall(tracking, path):
    f = tracking.groupby(['series', 'n'])[['grid_wall_valid', 'valid_grid']].sum()
    rates = (100 * f.grid_wall_valid / f.valid_grid).unstack('series')
    fig = _fig((12, 6.8), 'Сколько времени роботы проводят у стенки',
               'Доля всех пригодных наблюдений в полосе шириной 0,25 D у границы движения центров.')
    ax = fig.add_axes([.102, .21, .86, .61])
    ax.axvline(10.5, lw=1, color=MUTED, ls='--')
    for s, style, color in zip([1, 2, 3], ['o-', 's--', '^-.'], [BLUE, RUST, TEAL]):
        ax.plot(rates.index, rates[s], style, lw=1.8, ms=5, mfc='white', mew=1.5,
                color=color, label=f'Серия {s}')
    ax.set(xlim=(.5, 30.5), xticks=[1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30],
           xlabel='Число роботов в арене, N', ylabel='Доля времени, %')
    ax.set_ylim(0, rates.max().max() * 1.18)
    ax.grid(axis='y', color=GRID)
    ax.legend(loc='upper right', frameon=False, ncol=3)
    _save(fig, path, 'Шаг 0,2 с. У каждого наблюдения одного робота одинаковый вес. Штриховая линия отделяет стадии, где не оценивали исходы встреч.')


def _robots(x, path):
    f = x.pivot(index='physical_id', columns=['zone', 'kind'], values='share')
    f = f.reindex(columns=CELLS)
    values = 100 * f.to_numpy(dtype=float)
    height = 2.4 + max(3.2, .34*len(f))
    fig = _fig((12, height), 'Участие каждого робота во встречах при N = 2–10',
               'Доля эпизодов с определённым исходом, %. Рамкой отмечены доли выше допустимых 30%.')
    if len(f):
        ax = fig.add_axes([.13, .65/height, .83, 1-2.25/height])
        _frame(ax, values.shape, [REGION[z] + '\n' + PAIR[k] for z, k in CELLS],
               f.index.map(str))
        ax.xaxis.tick_top()
        ax.set_ylabel('Идентификатор робота')
        _cells(ax, values, 55, lambda v: '0' if not v else f'{v:.1f}'.replace('.', ','), 10)
        for i, j in np.argwhere(values > 30):
            ax.add_patch(Rectangle((j-.48, i-.46), .96, .92, fill=False, lw=2, edgecolor=RUST))
        ax.axvline(2.5, color=INK)
    else:
        fig.text(.5, .5, 'Нет участников с определёнными исходами', ha='center')
    _save(fig, path, 'Каждая встреча учтена у двух участников, поэтому сумма по столбцу равна 200% до округления. Прочерк означает отсутствие оценки.')


def _conditions(x, path):
    x = x[x.zone.isin(ZONES) & x.n.between(2, 10)].dropna(subset=['vrel', 'approach'])
    fig = _fig((14.6, 9.5), 'Угол сближения и относительная скорость до контакта',
               'Изолированные встречи при N = 2–10 на доступных модели стадиях. Угол и скорость измерены по смещениям за последнюю секунду.')
    axes = fig.subplots(3, 4, sharex=True, sharey=True)
    fig.subplots_adjust(left=.11, right=.972, bottom=.14, top=.8, hspace=.16, wspace=.105)
    ymax = max(1, x.vrel.max())*1.22
    for col, (zone, source) in enumerate((z, m) for z in ZONES for m in ['obs', 'M0']):
        for row, kind in enumerate(KINDS):
            ax = axes[row, col]
            sub = x[(x.zone == zone) & (x.mu == source) & (x.kind == kind)]
            color = COLOR[zone]
            if not row:
                title = 'опыт' if source == 'obs' else 'M0'
                ax.set_title(f'{REGION[zone]}    ·    {title}', color=color)
            if not col:
                ax.set_ylabel(PAIR[kind], labelpad=15, fontweight='bold')
            ax.set(ylim=(0, ymax), xlim=(-4, 364), xticks=np.arange(0, 361, 60))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(lw=.75, color=GRID)
            ax.text(.05, .93, f'{len(sub):,}'.replace(',', ' '), transform=ax.transAxes,
                    va='top', weight='bold', color=MUTED)
            if sub.empty:
                ax.text(.5, .5, 'Нет встреч', ha='center', color=MUTED, transform=ax.transAxes,
                        bbox=dict(boxstyle='square,pad=.25', fc='white', ec='none'))
            else:
                many = len(sub) >= 300
                ax.scatter(sub.approach, sub.vrel, color=color, s=6 if many else 26,
                           alpha=.24 if many else .85, linewidths=0)
    fig.text(.017, .47, 'Относительная скорость, см/с', rotation=90, va='center')
    fig.text(.545, .064, 'Угол сближения, градусы', ha='center')
    _save(fig, path, 'Число точек указано слева вверху. В M0 собраны встречи из 200 реализаций. Сравнивайте расположение точек.')


def _thresholds(t6, path):
    index = ['contact', 'isolation', 'width']
    f = t6[t6.zone.isin(ZONES)].set_index(index + ['zone', 'kind']).sort_index()
    counts = f.known.unstack(['zone', 'kind']).reindex(columns=CELLS)
    status = f.selection.unstack(['zone', 'kind']).reindex_like(counts)
    scale = max(1., counts.max().max())
    fig = _fig((13, 11.6), 'Чувствительность отбора к трём порогам при N = 2–10',
               'Числа показывают, сколько изолированных встреч имеют определённый исход. Три расстояния слева даны в диаметрах робота.')
    ax = fig.add_axes([.302, .082, .665, .766])
    _frame(ax, counts.shape, [REGION[z] + '\n' + PAIR[k] for z, k in CELLS], ['']*len(counts))
    ax.xaxis.tick_top()
    _cells(ax, counts.to_numpy(dtype=float), scale, lambda v: str(int(v)), 10)
    locations = [-2.49, -1.68, -.94]
    for x, name in zip(locations, ['Контакт', 'Третий\nробот', 'Полоса\nу стенки']):
        ax.text(x, -.95, name, ha='center', va='bottom', fontsize=10)
    for r, group in enumerate(counts.index):
        base = np.allclose(group, (1.1, 1.5, .25))
        if base:
            ax.add_patch(Rectangle((-2.92, r-.5), 8.44, 1, fill=False, lw=2, ec=RUST,
                                   clip_on=False, zorder=5))
        for x, distance in zip(locations, group):
            ax.text(x, r, f'{distance:.2f}'.replace('.', ','), ha='center', va='center',
                    color=RUST if base else INK, fontsize=10)
        if r and r % 3 == 0:
            ax.plot([-2.92, 5.5], [r-.5]*2, lw=1.3 if r % 9 == 0 else .7,
                    color=INK if r % 9 == 0 else GRID, clip_on=False)
        for j, verdict in enumerate(status.iloc[r]):
            if verdict in ('pass', 'undefined'):
                ax.text(j+.31, r, '+' if verdict == 'pass' else '?', va='center', ha='center',
                        weight='bold', fontsize=11, color='white' if counts.iloc[r, j] / scale >= .72 else INK)
    ax.axvline(2.5, color=INK)
    _save(fig, path, 'Рамка выделяет основной набор. «+» означает, что все критерии отбора выполнены, «?» — недостаточно данных. Без знака — есть провал.\nМощность проверяли только для основного набора. Её в эту таблицу не включали.')


def _detection(t8, path):
    fig = _fig((13, 9.6), 'Как часто метод обнаруживает заданное трение в M4',
               'Значение μ = 0 даёт частоту ложных срабатываний. Отметки показывают пороги 10% при μ = 0 и 80% при μ = 0,2.')
    axes = fig.subplots(3, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.117, right=.965, top=.827, bottom=.143, hspace=.23, wspace=.105)
    panels = [('inner', 'primary', 'Внутри'), ('wall', 'primary', 'У стенки'),
              ('wall', 'yield', 'Уступка у стенки')]
    for col, (zone, endpoint, label) in enumerate(panels):
        for row, kind in enumerate(KINDS):
            ax = axes[row, col]
            x = t8[(t8.zone == zone) & (t8.kind == kind) &
                   (t8.endpoint == endpoint)].set_index('mu').reindex(MU)
            if not row:
                ax.set_title(label, color=COLOR[zone])
            if not col:
                ax.set_ylabel(PAIR[kind], labelpad=12, fontweight='bold')
            ax.set(ylim=(-6, 105), xlim=(-.035, .335), yticks=[0, 25, 50, 75, 100])
            ax.set_xticks(MU, ['0', '0,1', '0,2', '0,3'])
            ax.grid(lw=.75, color=GRID)
            ax.scatter([0, .2], [10, 80], marker='_', color=MUTED, s=440, lw=2)
            ax.plot(MU, x.rate*100, marker='o', ms=6, lw=2, color=COLOR[zone])
            for mu, value in zip(MU, x.rate):
                if pd.isna(value):
                    ax.text(mu, 42, 'н/д', ha='center', color=MUTED)
                else:
                    ax.annotate(f'{100*value:.0f}', (mu, 100*value),
                                xytext=(0, 7 if value < .82 else -15),
                                textcoords='offset points', ha='center', weight='bold')
    fig.text(.017, .49, 'Обнаружения на 100 повторов, %', rotation=90, va='center')
    fig.text(.545, .069, 'Коэффициент трения μ', ha='center')
    _save(fig, path, 'При отсутствии доступных тестов стоит «н/д». В остальных случаях неопределённые тесты входят в знаменатель из 100 повторов.')


def plot(out: Path):
    """Render from the archived CSV tables alone, including unobserved cells."""
    out = Path(out)
    figures = out / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    tasks = [('T2', '1_funnel', _funnel),
             ('T1', '2_heatmap', _heatmap),
             ('tracking', '3_wall', _wall),
             ('contributions', '4_robots', _robots),
             ('conditions', '5_conditions', _conditions),
             ('T6', '6_thresholds', _thresholds),
             ('T8', '7_detection', _detection)]
    with mpl.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titleweight': 'bold', 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.titlepad': 10,
                         'axes.edgecolor': MUTED, 'axes.axisbelow': True,
                         'xtick.color': INK, 'ytick.color': INK,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        for source, name, draw in tasks:
            draw(pd.read_csv(out / f'{source}.csv'), figures / f'{name}.png')


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    plot(parser.parse_args().out)
