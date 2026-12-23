"""Replot stage 3 envelopes, keeping each held series and arena distinct."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .particle_plots import BLUE, GREEN, GRID, INK, MUTED, ORANGE, _comma, _fig, _legend

# Each series is displayed only under the fit excluding that series.
HELD = {1: 'C', 2: 'B', 3: 'A'}
ARENAS = {4: 40, 5: 41}
COLORS = {'obs': INK, 'M0': BLUE, 'M1': ORANGE, 'M2': GREEN}
NAMES = {'obs': 'Наблюдение', 'M0': 'M0 · жёсткие диски',
         'M1': 'M1 · радиальное правило', 'M2': 'M2 · с касательным членом'}
STYLES = {'M0': '-', 'M1': (0, (4, 1.5)), 'M2': (0, (1, 1.5))}
WALL = ('occ', 'p7_cw', 'p7_ccw')
TITLES = {'p4': 'Доля в группах, %', 'occ': 'Заполнение, %',
          'p7_cw': 'P7 · cw, см/с', 'p7_ccw': 'P7 · ccw, см/с',
          'mag': 'Среднее |P7|, см/с'}
SCALE = {'p4': 100, 'occ': 100, 'p7_cw': 1, 'p7_ccw': 1, 'mag': 1}
MASKS = ('observed', 'complete', 'random', 'fast')


def _axis(ax, title='', horizontal=False):
    ax.set_title(title, fontsize=12, color=INK, fontweight='bold', loc='left', pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis='x' if horizontal else 'y', color=GRID, lw=.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#aabfc9')
    ax.tick_params(colors=MUTED, length=3, labelsize=10, pad=4)
    axis = ax.xaxis if horizontal else ax.yaxis
    axis.set_major_formatter(_comma)
    axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))


def _save(fig, out, stem, foot, xlabel=None):
    h = fig.get_figheight()
    gate = out / 'noise.csv'
    if gate.is_file():
        checks = pd.read_csv(gate)
        if len(checks) and (checks.hits < checks.total).all():
            fig.text(.976, 1-.40/h, 'К5 не пройден · оценки условны',
                     fontsize=10.4, ha='right', va='top', color='#8c390e',
                     bbox=dict(boxstyle='round,pad=.38', fc='#fff0e6', ec='none'))
    if xlabel:
        fig.text(.53, .68/h, xlabel, fontsize=12, ha='center', color=INK)
    fig.text(.073, .22/h, foot, fontsize=10.4, color=MUTED)
    path = out / 'figures' / f'{stem}.png'
    for dpi in (155, 140, 125, 110):
        fig.savefig(path, dpi=dpi)
        if path.stat().st_size < 450000:
            break
    fig.clear()


def _panels(height, title, subtitle, rows, arms, scatter=False, external=False):
    fig = _fig(title, subtitle, height)
    axes = fig.subplots(rows, 3, squeeze=False, sharey='row', sharex=True)
    fig.subplots_adjust(left=.089, right=.982, bottom=1.13/height, top=1-1.91/height,
                        wspace=.105, hspace=.17)
    handles = []
    for arm in ['obs', *arms]:
        marker = 'o' if arm == 'obs' or scatter else None
        line = '' if marker else STYLES[arm]
        handles.append(Line2D([], [], ls=line, marker=marker, ms=6, lw=2,
                              mfc='white' if scatter and arm == 'M0' else COLORS[arm],
                              color=COLORS[arm], label=NAMES[arm]))
    if scatter and external:
        for i, marker in zip(ARENAS, ('^', 'D')):
            handles.append(Line2D([], [], ls='', marker=marker, ms=7, mfc='white',
                                  mec=MUTED, label=f'{ARENAS[i]} см'))
    _legend(fig, handles, height)
    return fig, axes


def _slice(data, series, metric, arm, sizes):
    d = data[(data.series == series) & (data.metric == metric) & (data.arm == arm)]
    cols = ['obs', 'lo', 'median', 'hi']
    return d.set_index('n')[cols].reindex(sizes) * SCALE[metric]


def _size(out, internal, arms, groups):
    if groups:
        metrics, sizes, height = ('p4',), np.arange(1, 31), 5.95
        title = 'Доля роботов в группах от трёх · P4'
        note = ('Контакт при расстоянии между центрами меньше 1,10 D. '
                'По записям N = 1 и 2 выбирали модель шума.')
    else:
        metrics, sizes, height = WALL, np.arange(10, 31), 9.9
        title = 'Заполнение кольца и скорость вдоль стенки'
        note = ('Положительная скорость направлена против часовой стрелки. '
                'В серии 3 при N = 14 нет измерения P7 для ccw.')
    fig, axes = _panels(height, title,
        'В каждой колонке показана отложенная серия. Линии дают медианы, полосы — 5-й и 95-й процентили по 50 реализациям.',
        len(metrics), arms)
    for col, (series, fold) in enumerate(HELD.items()):
        for row, metric in enumerate(metrics):
            ax = axes[row, col]
            _axis(ax, '' if row else f'Серия {series}  ·  прогон {fold}')
            if col == 0:
                ax.set_ylabel(TITLES[metric], color=INK, fontsize=11, labelpad=9)
            if metric.startswith('p7'):
                ax.axhline(0, color='#8c9fa9', lw=1.0, zorder=1)
            for i, arm in enumerate(arms):
                d = _slice(internal, series, metric, arm, sizes)
                ax.fill_between(sizes, d.lo, d.hi, color=COLORS[arm], alpha=.16, lw=0)
                ax.plot(sizes, d['median'], color=COLORS[arm], lw=1.8, ls=STYLES[arm], zorder=3)
                if i == 0:
                    ax.scatter(sizes, d.obs, color=INK, s=22, lw=.55, edgecolors='white', zorder=4)
            ax.set_xticks([1, 5, 10, 15, 20, 25, 30] if groups else np.arange(10, 31, 4))
            ax.set_xlim(sizes[0]-.6, sizes[-1]+.6)
            ax.margins(y=.085)
    _save(fig, out, 'p4' if groups else 'wall_size', note, 'Число роботов, N')


def _wall(out, internal, external, arms):
    # The two coordinates of each model marker are separate marginal medians
    # at a common N. In particular simulated speeds never use the observed q.
    extra = not external.empty
    intro = 'Кружки показывают N = 10–30.'
    if extra:
        intro += ' Треугольники и ромбы — две арены при N = 40, по одной записи на арену.'
    metrics = list(WALL[1:])
    if 'mag' in set(internal.metric):
        metrics.append('mag')
    fig, axes = _panels(2.95 + 2.6*len(metrics), 'Скорость вдоль стенки при разном заполнении кольца',
                        intro, len(metrics), arms, scatter=True, external=extra)
    for col, (series, fold) in enumerate(HELD.items()):
        blocks = [(internal, series, range(10, 31), 'o', 31)]
        if extra:
            ext = external[external.fold == fold]
            blocks.extend([(ext, 4, [40], '^', 98), (ext, 5, [40], 'D', 81)])
        for row, metric in enumerate(metrics):
            ax = axes[row, col]
            _axis(ax, '' if row else f'Серия {series}  ·  прогон {fold}')
            ax.axhline(0, color='#8c9fa9', lw=1., zorder=1)
            if col == 0:
                ax.set_ylabel(TITLES[metric], color=INK, fontsize=11, labelpad=9)
            for block, sid, sizes, marker, area in blocks:
                for key in [*arms, 'obs']:
                    arm, value = (arms[0], 'obs') if key == 'obs' else (key, 'median')
                    x = _slice(block, sid, 'occ', arm, sizes)[value]
                    sample = _slice(block, sid, metric, arm, sizes)
                    y = sample[value]
                    if metric == 'mag':
                        y = y.where(sample.obs.notna())
                    hollow = key == 'M0'
                    ax.scatter(x, y, marker=marker, s=area,
                               facecolors='none' if hollow else COLORS[key],
                               edgecolors=COLORS[key] if hollow else 'white', lw=1.1 if hollow else .68,
                               alpha=.9 if marker == 'o' else 1, zorder=3 if marker == 'o' else 4)
            ax.margins(x=.08, y=.1)
    _save(fig, out, 'wall_occupancy',
          'Обе координаты модели — медианы по 50 реализациям при одном N. '
          + ('Внизу усреднены модули двух P7, когда измерены оба.'
             if 'mag' in metrics else 'Положительное направление — против часовой стрелки.'),
          'Заполнение кольца у стенки, %')


def _external(out, data, arms, tracking):
    # Compare each fold against the same single observation per arena.
    if tracking:
        metrics, groups = WALL[1:], MASKS
        labels = ['Как в записи', 'Все шаги', 'Случайные потери', 'Потери быстрых']
        title = 'N = 40 · чувствительность скорости к пропускам'
        subtitle = ('По одной записи на арену. В двух нижних строках каждой панели '
                    'исключены либо случайные, либо самые быстрые шаги вдоль стенки.')
        foot = ('Точки — медианы, отрезки — 5–95% по 50 реализациям. '
                'Сценарии пропусков применены к симуляции. Скорости в пропусках записи неизвестны.')
        height = 8.6
    else:
        metrics, groups = ('p4', *WALL), ('A', 'B', 'C')
        labels = ['Прогон A', 'Прогон B', 'Прогон C']
        title = 'N = 40 · две арены вне обучения'
        subtitle = ('Одна запись на каждую арену. В прогонах A, B и C меняются обучающие серии. '
                    'Во всех случаях учтены пропуски исходной записи.')
        foot = ('Точки — медианы, отрезки — 5–95% по 50 реализациям. '
                'P7 положительна при движении против часовой стрелки.')
        height = 7.6
    fig = _fig(title, subtitle, height)
    cols = 3 if tracking else 4
    rows = 4 if tracking else 2
    axes = fig.subplots(rows, cols, sharex='all' if tracking else 'col', sharey=True)
    fig.subplots_adjust(left=.18 if tracking else .14, right=.98, bottom=.83/height, top=1-1.91/height,
                        wspace=.115, hspace=.27)
    handles = [Line2D([], [], ls='--', color=INK, label='Наблюдение')]
    handles.extend(Line2D([], [], marker='o', color=COLORS[a], label=NAMES[a]) for a in arms)
    _legend(fig, handles, height)
    for i, (sid, diameter) in enumerate(ARENAS.items()):
        for j, metric in enumerate(metrics):
            for col in (range(3) if tracking else [j]):
                row = 2*i+j if tracking else i
                ax = axes[row, col]
                header = f'Прогон {"ABC"[col]}' if tracking else TITLES[metric]
                _axis(ax, '' if row else header, horizontal=True)
                ax.set_yticks(range(len(labels)), labels)
                ax.set_ylim(len(labels)-.5, -.5)
                if col == 0:
                    name = f'{diameter} см'
                    if tracking:
                        name += ' · ' + ('cw' if j == 0 else 'ccw')
                    ax.set_ylabel(name, fontsize=11, color=INK, labelpad=11, weight='bold')
                sel = data[(data.series == sid) & (data.metric == metric)]
                if tracking:
                    sel = sel[sel.fold == 'ABC'[col]]
                obs = sel.loc[sel['mask'] == 'observed', 'obs'].iloc[0] * SCALE[metric]
                ax.axvline(obs, color=INK, ls='--', lw=1.4)
                for k, arm in enumerate(arms):
                    lookup = 'mask' if tracking else 'fold'
                    d = sel[sel.arm == arm].set_index(lookup).reindex(groups)
                    d = d[['lo', 'median', 'hi']] * SCALE[metric]
                    y = np.arange(len(groups)) + (k-(len(arms)-1)/2)*.24
                    ax.hlines(y, d.lo, d.hi, color=COLORS[arm], lw=1.9)
                    ax.scatter(d['median'], y, s=33, color=COLORS[arm], lw=.6,
                               edgecolors='white', zorder=4)
                ax.margins(x=.09)
    if tracking:
        fig.subplots_adjust(bottom=1.13/height)
    _save(fig, out, 'tracking' if tracking else 'external', foot,
          'Скорость P7 вдоль стенки, см/с' if tracking else None)


def plot(out: Path):
    """Make internal figures independently, then add N=40 only when available."""
    data = pd.read_csv(out / 'envelope.csv')
    data = data[data.calibration == 'population'].copy()
    data.loc[data.n_finite < 25, ['lo', 'median', 'hi']] = np.nan
    obs = data[data['mask'] == 'observed']
    internal = obs[obs.series.map(HELD) == obs.fold]
    external = obs[obs.series.isin(ARENAS)]
    arms = sorted(internal.arm.unique())
    (out / 'figures').mkdir(exist_ok=True)
    _size(out, internal, arms, groups=True)
    _size(out, internal, arms, groups=False)
    _wall(out, internal, external, arms)
    if not external.empty:
        _external(out, external, arms, tracking=False)
        all_masks = data[data.series.isin(ARENAS)]
        if set(MASKS).issubset(all_masks['mask']):
            _external(out, all_masks, arms, tracking=True)
