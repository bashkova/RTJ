"""Rebuild the diagnostic figures from a run or its exported summary tables."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from rtj.rule import checks, config

INK, GRAY, LINE = '#182F43', '#496579', '#D6E0E5'
ORANGE, BLUE, GREEN = '#C2580C', '#076EAC', '#007A6B'
PAIRS = [(1, 'одинаковая хиральность', ORANGE, 'o', '-'),
         (-1, 'разная хиральность', BLUE, 's', '--')]
MODELS = [('observed', 'эксперимент', INK, '-'), ('rule', 'с правилом', GREEN, '-'),
          ('control', 'без правила', '#995078', '--')]


def fmt(v, places=2):
    return f'{v:.{places}f}'.replace('.', ',').replace('-', '−')


def pool(folder):
    """Combine the three disjoint test sets once. Never average training folds."""
    if not (folder / 'encounters.csv').exists():
        return
    data = {k: checks._small(folder, k == 'shifted') for k in ('real', 'shifted')}
    curves, controls = [], []
    for chi in (1, -1):
        rng = np.random.default_rng([config.SEEDS[0], 123, chi+1])
        part = {k: v[v.chi == chi] for k, v in data.items()}
        controls.extend(checks._diagnostics(**part, fold='pooled', chi=chi, rng=rng)[1])
        for name, frame in part.items():
            curves.extend(checks._curves(frame, 'pooled', chi, name, rng))
    pd.DataFrame(curves).to_csv(folder / 'pooled_response.csv', index=False)
    pd.DataFrame(controls).to_csv(folder / 'pooled_control.csv', index=False)


def reference(path):
    frame = pd.read_csv(path)
    rows = []
    for row in frame.to_dict('records'):
        low, high = map(float, row['r_bin'].split('-'))
        for source, target in [('rad', 'radial'), ('tan', 'tangential'), ('spin', 'spin')]:
            lo, hi = json.loads(row[source + '_ci'])
            rows.append(dict(chi={'same': 1, 'opposite': -1}[row['pair']], component=target,
                             r_lo=low, r_hi=high, value=row[source], lo=lo, hi=hi))
    return pd.DataFrame(rows)


def label(fig, x, y, s, size=11, color=INK, bold=False, align='left'):
    fig.text(x, y, s, fontsize=size, ha=align, va='center', color=color, linespacing=1.45,
             weight='bold' if bold else 'normal')


def line(fig, y):
    fig.add_artist(Line2D([.055, .947], [y, y], transform=fig.transFigure, lw=.8, color=LINE))


def page(i, title, sub):
    fig = plt.figure(figsize=(12.4, 8.6))
    label(fig, .055, .949, 'RTJ     /     ЛОКАЛЬНОЕ ПРАВИЛО                                     ДИАГНОСТИЧЕСКИЙ РАСЧЁТ', 9, GREEN, True)
    label(fig, .946, .949, f'{i:02}   /   04', 10, GRAY, align='right')
    label(fig, .054, .881, title, 22, bold=True)
    label(fig, .055, .82, sub, 11, GRAY)
    line(fig, .783)
    return fig


def axis(fig, rect, title):
    ax = fig.add_axes(rect)
    ax.set_title(title, fontsize=11, pad=9, weight='bold', loc='left')
    ax.tick_params(length=0, pad=5, labelsize=9, colors=GRAY)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.spines['bottom'].set_color(LINE)
    ax.grid(axis='y', color=LINE, linewidth=.55)
    ax.set_axisbelow(True)
    return ax


def pair_key(fig, y):
    for j, (_, text, color, marker, style) in enumerate(PAIRS):
        x = .059 + j * .312
        fig.add_artist(Line2D([x, x+.021, x+.042], [y]*3, transform=fig.transFigure,
                              color=color, ls=style, marker=marker, markevery=[1], ms=5))
        label(fig, x+.052, y, text, 10)


def response_axes(ax, data, component):
    ax.axhline(0, color=GRAY, lw=.9)
    ax.axvline(config.CONTACT, color=GRAY, ls=':', lw=1.1)
    for chi, _, color, marker, style in PAIRS:
        group = data.loc[(data.chi == chi) & (data.component == component)].sort_values('r_lo')
        x = (group.r_lo + group.r_hi)/2 - chi*.007
        ax.errorbar(x, group.value, yerr=[group.value-group.lo, group.hi-group.value],
                    color=color, marker=marker, ls=style, lw=1.6, elinewidth=1.15, ms=4.5)
    ax.set_xlim(.935, 2.4)
    ax.set_xticks(np.arange(1., 2.35, .2))
    ax.set_xlabel('Расстояние между центрами, D', fontsize=9, color=GRAY, labelpad=5)


def response_page(data, ref):
    fig = page(1, 'Как меняется движение рядом с соседом',
               'Шаг 0,20 с. Положительный радиальный отклик направлен от соседа. Диаметр робота D = 4,87 см.')
    pair_key(fig, .747)
    label(fig, .674, .747, 'Вертикальная линия — 1,10 D', 10, GRAY)
    sets = [(ref, 'Изменение скорости  ·  N = 2–8'), (data, 'Остаток модели  ·  N = 2–5')] if ref is not None else [
        (data, 'Наблюдения  ·  N = 2–5'), (data.loc[data.source == 'shifted'], 'Сдвиг на 10 с  ·  N = 2–5')]
    for j, (component, unit) in enumerate([('radial', 'от соседа'), ('tangential', 'вбок')]):
        axes = []
        for i, (frame, name) in enumerate(sets):
            if frame is data:
                frame = frame.loc[frame.source == 'real']
            ax = axis(fig, [.094 + .466*j, .503 - .316*i, .385, .166], f'{name}   /   {unit}, см/с')
            response_axes(ax, frame, component)
            axes.append(ax)
        bounds = [a.get_ylim() for a in axes]
        for ax in axes:
            ax.set_ylim(min(a for a, _ in bounds), max(b for _, b in bounds))
    line(fig, .102)
    msg = ('Сверху приведена исходная таблица response_by_distance.csv. Снизу вычтено собственное движение.\n'
           'Размеры групп и отбор встреч различаются. Разницу между кривыми нельзя приписать только вычитанию.'
           if ref is not None else
           'Сверху показан остаток после вычитания собственного движения. Снизу сосед сдвинут на 10 с.\n'
           'Для каждой серии использованы стадии N = 2–5. Каждая запись вошла в расчёт один раз.')
    label(fig, .055, .056, msg, 10, GRAY)
    return fig


def controls_page(folder, data):
    controls = pd.read_csv(folder/'pooled_control.csv').query("component == 'radial'")
    shift = pd.read_csv(folder/'placebo.csv').query("component == 'radial' and fold == 'pooled' and lag_s == 10")
    match = shift.query("distance == 'matched' and nearest_real == 'ge1.5'")
    near = shift.query("distance == 'all' and nearest_real == 'lt1.5'").rows.sum()
    total = controls.query("source == 'shifted'").rows.sum()
    overlap = shift.query("distance == 'overlap' and nearest_real == 'all'").rows.sum()
    fig = page(2, 'Что остаётся при сдвиге соседа во времени',
               'Сосед берётся из той же записи на 10 с позже с циклическим переносом. Момент измерения отклика остаётся прежним.')
    pair_key(fig, .739)
    ax = axis(fig, [.095, .369, .381, .275], 'Радиальный остаток при r < 1,10 D, см/с')
    ax.axhline(0, color=GRAY, lw=.9)
    for j, frame in enumerate([controls.query("source == 'real'"), controls.query("source == 'shifted'"), match]):
        for chi, _, color, marker, _ in PAIRS:
            q = frame.loc[frame.chi == chi].iloc[0]
            ax.errorbar(j-chi*.105, q.value, yerr=[[q.value-q.lo], [q.hi-q.value]], color=color,
                        marker=marker, elinewidth=1.8, capsize=3, ms=6)
            ax.annotate(fmt(q.value), (j-chi*.105, q.hi), xytext=(0, 6), textcoords='offset points',
                        ha='center', fontsize=9, color=color)
    ax.set_xticks([0, 1, 2], ['Реальные\nвстречи', 'Сдвиг\nна 10 с', 'Сдвиг после\nотбора*'])
    ax.margins(x=.16, y=.22)
    ax = axis(fig, [.557, .369, .389, .275], 'Остаток угловой скорости, рад/с')
    response_axes(ax, data.loc[data.source == 'real'], 'spin')
    line(fig, .265)
    label(fig, .055, .223, f'В {fmt(100*near/total,1)}% строк контроля рядом был настоящий сосед ближе 1,5 D.', 14, bold=True)
    label(fig, .055, .15, f'При сдвиге в {fmt(100*overlap/total,1)}% строк центры оказались ближе 0,99 D. Эти две группы строк пересекаются.\n'
          '* Дополнительный отбор оставляет расстояния от 0,99 до 1,10 D и исключает реального соседа ближе 1,5 D.\n'
          'Эта проверка чувствительности проведена после основного расчёта. Исходный контроль сохранён.', 10.5)
    label(fig, .055, .05, 'На рисунках показаны 95%-е интервалы по 1 000 выборкам встреч или непрерывных эпизодов наблюдения.', 9.5, GRAY)
    return fig


def grid(fig, xs, start, step, header, rows):
    for i, row in enumerate([header, *rows]):
        y = start - step*i
        for x, s in zip(xs, row):
            label(fig, x, y, s, 9.8 if i == 0 else 10.6, GRAY if i == 0 else INK, not i)
        line(fig, y-step/2)


def formula(group):
    symbols = {'closing': 'c', 'closing_gap': 'c g', 'gap': 'g', 'gap2': 'g²',
               'sin_beta': 'sin β', 'cos_beta': 'cos β', 'abs_omega': '|ω|', 'const': ''}
    expr = ' + '.join(f'{fmt(a,3)} {symbols[t]}' for t,a in zip(group['terms'],group['coef']))
    return (expr.replace('+ −', '− ') or '0') + ('' if group['stable'] else ' *')


def fits_page(folder):
    c = pd.read_csv(folder/'checks.csv')
    fig = page(3, 'Повторяется ли формула в разных сериях',
               'В каждом прогоне две серии дают стадии N = 2–5 для обучения. Третья серия целиком отложена для проверки взаимодействия.')
    rows = []
    for fold in config.FOLDS:
        law = json.loads((folder/fold/'rule.json').read_text(encoding='utf-8'))
        rows.append([fold, ' и '.join(map(str,law['train_series'])), str(law['held_out']),
                     *[formula(law['groups'][key]['radial']) for key in ('1','-1')]])
    grid(fig, [.055,.172,.31,.423,.744], .744,.043,
         ['Прогон','Обучение','Тест','От соседа, χ = +1','От соседа, χ = −1'], rows)
    label(fig,.055,.544,'c — скорость сближения в см/с.  g = max(0, 1,5 − r/D).  Звёздочкой отмечен результат лишь одного из трёх запусков EPDE.',10,GRAY)
    names = ['Отклик вдали от соседа', 'Перенос между размерами групп', 'Повторяемость формул',
             'Сумма вкладов нескольких соседей', 'Сдвиг траектории на 10 с', 'Симметрия направлений вращения']
    rows = []
    for i, name in enumerate(names, 1):
        part = c.loc[c.check==i]
        if i == 3:
            part = part.drop_duplicates(['component','chi'])
        rows.append([str(i), name, *[str((part.passed==s).sum()) for s in ('pass','fail','insufficient')]])
    grid(fig,[.055,.10,.53,.675,.788],.473,.045,['№','Диагностика','В пределах','Вне','Нет оценки'],rows)
    label(fig, .055, .133, 'Числа обозначают сравнения по компонентам и типам пар. Для пункта 3 совпадение проверено сразу во всех трёх прогонах.\n'
          'Пустая формула не позволяет оценить наклон. Сравнения зависят друг от друга и не образуют независимых повторов.', 10, GRAY)
    vel = c[(c.check==4)&(c.component=='velocity')].value
    label(fig,.055,.055,f'При нескольких соседях наклон для скорости составил {fmt(vel.min())}–{fmt(vel.max())}. Предложенный ориентир составляет 0,8–1,2.',11.6,bold=True)
    return fig


def swarm_page(folder, c):
    curves = pd.read_csv(folder/'simulation_curves.csv')
    fig = page(4, 'Что удаётся воспроизвести в симуляции',
               'В каждом опыте обе модели стартуют из одного состояния. Пять повторов используют попарно одинаковые реализации шума.')
    for j, (_, name, color, ls) in enumerate(MODELS):
        x = .059 + j*.213
        fig.add_artist(Line2D([x, x+.04], [.742]*2, transform=fig.transFigure, color=color, ls=ls, lw=2))
        label(fig, x+.05, .742, name, 10)
    label(fig,.684,.742,'Средний квадрат смещения',10,GRAY)
    msd = curves.query("metric == 'msd'").groupby(['n','model','x']).y.mean().reset_index()
    for i, size in enumerate(config.TEST):
        ax = axis(fig, [.094+.302*i, .444, .244, .225], f'N = {size}  ·  ⟨Δr²⟩, см²')
        for model, _, color, style in MODELS:
            q = msd.loc[(msd.n==size)&(msd.model==model)]
            ax.plot(q.x, q.y, ls=style, lw=1.8, color=color)
        ax.set_ylim(bottom=0, top=1.10*msd.y.max())
        ax.set_xlabel('Интервал времени, с', fontsize=9, color=GRAY)
    rows = []
    metrics = [('pair_distance','Расстояния между центрами'),('duration','Длительность встреч, два типа пар'),
               ('msd','Средний квадрат смещения'),('radius','Расстояние до центра арены'),
               ('omega','Средняя угловая скорость со знаком')]
    primary = c.loc[(c.chi == 0) | (c.component == 'duration')]
    for key, name in metrics:
        q = primary[primary.component == key]
        rows.append([name,str(len(q)),str((q.value < q.control).sum()), str((q.passed == 'pass').sum())])
    grid(fig, [.055,.47,.609,.805], .333,.039,
         ['Статистика','Сравнений','Ближе к опыту','Оба условия'], rows)
    both = primary.groupby(['fold','n']).passed.apply(lambda s: (s == 'pass').all())
    label(fig,.055,.083, f'Во всех показателях одновременно оба условия выполнены в {both.sum()} из {len(both)} опытов.',12,bold=True)
    label(fig,.055,.041,'Ошибка должна быть меньше, чем без правила, и не превышать среднего расхождения между реальными сериями.',9.8,GRAY)
    return fig


def run(run, supplied=None):
    folder = Path(run)
    pool(folder)
    data = pd.read_csv(folder/'pooled_response.csv')
    ref = reference(supplied) if supplied else None
    c = pd.read_csv(folder/'check7.csv')
    metadata = {'Title': 'RTJ. Локальное правило движения роботов', 'CreationDate': None}
    with mpl.rc_context({'text.color': INK, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'axes.unicode_minus': True, 'axes.titlecolor': INK}), \
            PdfPages(folder/'RTJ_rule.pdf', metadata=metadata) as pdf:
        for name, builder, args in [('response',response_page,(data,ref)),
                                    ('control',controls_page,(folder,data)),
                                    ('checks',fits_page,(folder,)), ('simulation',swarm_page,(folder,c))]:
            fig = builder(*args)
            pdf.savefig(fig)
            fig.savefig(folder/f'{name}.png', dpi=155)
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='Optional original response_by_distance.csv')
    options = parser.parse_args()
    run(options.run, options.reference)
