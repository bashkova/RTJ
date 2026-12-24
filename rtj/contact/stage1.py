"""Run the registered PWM 20 wall-contact analysis on a frozen masked sample."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.paths import ROOT
from .contrast import analyze
from .manual import evaluate, sample
from .select import inputs, verify, save, META, SEED
from .steps import extract
from .summaries import record_limits, series_limits, profiles
from .verdict import verdict


def check_sample(folder):
    for line in (META/'sample.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if sha256((folder/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Selection mismatch: {name}')


def compute():
    step, quality, estimate, cells, nulls = [], [], [], [], []
    for s, record, limit, variant in inputs():
        frame, qc = extract(record, s, limit)
        frame.attrs.update({k: qc[k] for k in ('label', 'series', 'n')})
        ids, spins = [np.array([int(v) for v in qc[k].split('|')]) for k in ('ids', 'spins')]
        point, detail, distribution = analyze(frame, ids, spins, qc['n_steps'],
                                              SEED + 100*s + qc['n'])
        for field in ('loss', 'limit', 'n_wall_valid', 'n_wall_possible'):
            point[field] = qc[field]
        quality.append(dict(**qc, variant=variant))
        for output, tab in ((step, frame), (estimate, point), (cells, detail),
                            (nulls, distribution)):
            output.append(tab.assign(variant=variant))
    result = [pd.concat(tab, ignore_index=True) for tab in (step, estimate, cells, nulls)]
    return (*result, pd.DataFrame(quality))


def run(folder, out, annotations=None):
    verify()
    check_sample(folder)
    if out.exists():
        raise FileExistsError(out)
    steps, estimates, cells, nulls, quality = compute()
    growth = steps[steps.series <= 3]
    form, key = sample(growth, SEED)
    for table, file in ((form, 'RTJ_blind_200.csv'), (key, 'private_key.csv')):
        pd.testing.assert_frame_equal(table, pd.read_csv(folder/file, keep_default_na=False),
                                      check_dtype=False)
    report = evaluate(pd.read_csv(annotations) if annotations else None, key, growth)
    if annotations:
        report['input_sha256'] = sha256(annotations.read_bytes()).hexdigest()
    estimates = record_limits(estimates, nulls)
    summary, draws = series_limits(estimates, nulls)
    status = verdict(summary, report['pass_angle'])
    out.mkdir(parents=True)
    for name, table in {'wall_steps.csv.gz': steps, 'quality.csv': quality,
                        'records.csv': estimates, 'cells.csv': cells,
                        'resamples.csv.gz': nulls, 'series.csv': summary,
                        'series_draws.csv.gz': draws, 'profiles.csv': profiles(steps),
                        'angle_audit.csv': pd.DataFrame([report]), 'status.csv': status}.items():
        save(table, out/name)
    print(f'{len(steps)} rows including sensitivity. Angle check: {report["reason"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, default=ROOT/'runs/contact/sample')
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'runs/contact/stage1')
    args = parser.parse_args()
    run(args.sample, args.out, args.annotations)
