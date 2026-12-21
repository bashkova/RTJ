"""Descriptive P7 comparison for steps with no close neighbour at either endpoint."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from .stage1 import HERE, save
import numpy as np
import pandas as pd
from rtj.io.sweeps import ARCHIVES, download
from .tracks import block_weights, records, sample
from .stage2 import interval, ratio

SMALL = (2, 3, 4, 5)
SIZES = (*SMALL, 30)
SPINS = {-1: 'cw', 1: 'ccw'}
METRICS = ['vphi_cm_s', 'abs_vphi_cm_s', 'speed_cm_s', 'aligned_fraction']


@dataclass
class Steps:
    # First row for the observed sample, remaining rows for bootstrap draws.
    sums: np.ndarray
    frames: int
    ids: frozenset
    stages: int

    def means(self):
        return ratio(self.sums[:, 1:], self.sums[:, :1])

    def meta(self):
        return dict(n_links=int(self.sums[0, 0]), n_frames=self.frames,
                    n_robots=len(self.ids), n_nonempty_stages=self.stages,
                    robot_ids=' '.join(map(str, sorted(self.ids))))


def isolated(pos, valid, spin, links, ids, weights, radius=17.565):
    """Anchor a certified displacement at its end. Test separation at both ends.

    The preceding position need not be at the wall. A missing neighbour at
    either endpoint disqualifies the step. No trajectory is spliced.
    """
    r = np.linalg.norm(pos, axis=2)
    vel = np.zeros_like(pos)
    vel[1:] = np.diff(pos, axis=0) / .2
    vphi = (pos[..., 0]*vel[..., 1] - pos[..., 1]*vel[..., 0]) / np.where(r > 0, r, 1)
    speed = np.linalg.norm(vel, axis=2)
    d2 = np.sum((pos[:, :, None] - pos[:, None, :])**2, axis=-1)
    i = np.arange(len(spin))
    d2[:, i, i] = np.inf
    far = (d2.min(axis=2) >= (1.5 * 4.87)**2) & valid.all(axis=1)[:, None]
    keep = links & (r > radius - .25 * 4.87) & far
    keep[0] = False
    keep[1:] &= far[:-1]
    result = {}
    w = np.vstack((np.ones(len(pos)), weights))
    for sign, label in SPINS.items():
        mask = keep & (spin == sign)
        metrics = (vphi, np.abs(vphi), speed, sign*vphi > 0)
        by_frame = np.column_stack([mask.sum(1)] +
                                   [np.where(mask, x, 0).sum(1) for x in metrics])
        live = frozenset(np.asarray(ids)[mask.any(axis=0)].tolist())
        result[label] = Steps(w @ by_frame, int(mask.any(1).sum()), live, int(mask.any()))
    return result


def pooled(parts):
    """Sum step counts and numerators over independent whole-stage resamples."""
    return Steps(np.sum([x.sums for x in parts], axis=0),
                 sum(x.frames for x in parts), frozenset().union(*(x.ids for x in parts)),
                 sum(x.stages for x in parts))


def summarize(series, spin, stages):
    small, large = pooled([stages[n] for n in SMALL]), stages[30]
    estimates, differences = [], []
    for label, x in [*stages.items(), ('2-5', small)]:
        row = dict(series=series, spin=spin, N_group=str(label), **x.meta())
        for metric, vals in zip(METRICS, x.means().T, strict=True):
            estimates.append(dict(**row, metric=metric, value=vals[0], **interval(vals[1:])))
    overlap = small.ids & large.ids
    paired = dict(series=series, spin=spin, links_small=small.meta()['n_links'],
                  links_30=large.meta()['n_links'], robots_small=len(small.ids),
                  robots_30=len(large.ids), n_shared=len(overlap),
                  shared_ids=' '.join(map(str, sorted(overlap))))
    for metric, a, b in zip(METRICS, small.means().T, large.means().T, strict=True):
        delta = b-a
        differences.append(dict(**paired, metric=metric, small=a[0], at_30=b[0],
                                delta_30_minus_small=delta[0], **interval(delta[1:])))
    return estimates, differences


def validate(steps):
    """Regression check only, after computing the estimates from tracks."""
    old = pd.read_csv(HERE/'results/collective/stage2/wall.csv')
    old = old[old.N.isin(SIZES) & (old.group == 'isolated')].copy()
    old['N_group'] = old.N.astype(str)
    new = steps[(steps.N_group != '2-5') & (steps.metric == 'vphi_cm_s')]
    keys = ['series', 'spin', 'N_group']
    names = ['value', 'lo', 'hi', 'n_boot', 'n_frames', 'n_links', 'n_robots']
    x, y = [df.set_index(keys)[names].sort_index() for df in (new, old)]
    if not x.index.equals(y.index) or not np.allclose(x, y, atol=1e-9, rtol=0, equal_nan=True):
        raise ValueError('The wall comparison must reproduce stage 2 v1 isolated P7')


def run(data, out):
    """Write all five stage estimates and the eligible-step pooled comparison."""
    download(data)
    out = Path(out)
    (out/'figures').mkdir(parents=True, exist_ok=True)
    estimates, differences = [], []
    for s in (1, 2, 3):
        stages = {}
        for rec in records(Path(data), s):
            n = len(rec[0])
            if n not in SIZES:
                continue
            args = sample(*rec)[:4]
            w = block_weights(len(args[0]), 20261221+100*s+n)
            stages[n] = isolated(*args, rec[0], w, rec[-1])
        if set(stages) != set(SIZES):
            raise ValueError('Missing P7 stage')
        for label in SPINS.values():
            a, b = summarize(s, label, {n: stages[n][label] for n in SIZES})
            estimates.extend(a)
            differences.extend(b)
    steps, delta = pd.DataFrame(estimates), pd.DataFrame(differences)
    validate(steps)
    save(steps, out/'wall_steps.csv')
    save(delta, out/'wall_contrasts.csv')
    plot(steps, out/'figures/wall_comparison.png')


def plot(steps, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    main, secondary = '#193348', '#486476'
    cohorts = [('2-5', '#196695', 'o', 'N = 2–5'), ('30', '#BA570E', 's', 'N = 30')]
    fig = Figure(figsize=(13.8, 6.65), facecolor='white')
    FigureCanvasAgg(fig)
    fig.text(.044, .925, 'Движение у стенки без близкого соседа', color=main,
             weight='bold', size=18)
    fig.text(.044, .862, 'На обоих концах шага 0,2 с все соседи видны и удалены минимум на 1,5 диаметра. '
             'Положительное направление — против часовой стрелки.', color=secondary, size=11)
    handles = [Line2D([], [], lw=0, marker=m, color=c, label=name)
               for _, c, m, name in cohorts]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.19, .79),
               frameon=False, ncol=2, fontsize=11)
    axes = fig.subplots(1, 3, gridspec_kw={'width_ratios': [1, 1, .32]})
    fig.subplots_adjust(left=.196, right=.97, bottom=.222, top=.667, wspace=.15)
    rows = [(s, k) for s in (1, 2, 3) for k in ('cw', 'ccw')]
    label = {'cw': 'по часовой', 'ccw': 'против часовой'}
    table = steps.set_index(['series', 'spin', 'N_group', 'metric'])
    for i, ax in enumerate(axes):
        ax.set_ylim(5.55, -.55)
        for sep in (1.5, 3.5):
            ax.axhline(sep, color='#D3DDE3', lw=.9, zorder=-1)
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.tick_params(length=0, pad=8, colors=secondary)
        ax.set_yticks(range(6), [f'Серия {s}   ·   {label[k]}' for s, k in rows] if i == 0 else ['']*6)
        if i == 2:
            ax.set_title('Число шагов', size=12, weight='bold', color=main, pad=10)
            ax.spines['bottom'].set_visible(False)
            ax.set_xlim(0, 1)
            ax.set_xticks([])
            for row, (s, sign) in enumerate(rows):
                for j, (group, c, _, _) in enumerate(cohorts):
                    q = table.loc[s, sign, group, 'vphi_cm_s']
                    ax.text(.25 + .50*j, row, str(q.n_links), color=c, weight='bold',
                            size=11, ha='center', va='center')
            continue
        metric, title = [('vphi_cm_s', 'Средняя азимутальная скорость, см/с'),
                         ('speed_cm_s', 'Средний модуль скорости, см/с')][i]
        ax.set_title(title, size=12, weight='bold', color=main, pad=10)
        ax.spines['bottom'].set_color('#ACBFC9')
        ax.grid(axis='x', color='#E7EDF0', lw=.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color='#82969F', lw=1, zorder=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'.replace('-', '−').replace('.', ',')))
        for row, (s, sign) in enumerate(rows):
            for j, (group, c, m, _) in enumerate(cohorts):
                q = table.loc[s, sign, group, metric]
                if not np.isfinite(q.value):
                    continue
                y = row + (j-.5)*.30
                ax.plot([q.lo, q.hi], [y, y], color=c, lw=1.6)
                ax.plot(q.value, y, marker=m, color=c, ms=6)
    fig.text(.044, .108, 'Единица повтора — серия (n = 3). Отрезки показывают 95%-е интервалы '
             'внутри серии по временным блокам 5 с. В малых группах каждый шаг имеет одинаковый вес.',
             color=secondary, size=10)
    fig.text(.044, .055, 'Число шагов указано для каждой выборки в цвете её маркера. '
             'При отсутствии шагов оценка пропущена. Состав роботов в двух выборках может различаться.',
             color=secondary, size=10)
    fig.savefig(path, dpi=165)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ARCHIVES)
    parser.add_argument('--out', type=Path, default=HERE/'runs/collective/stage2_v2')
    args = parser.parse_args()
    run(args.data, args.out)
