"""Draw the video sample before computing response variables."""
from hashlib import sha256
from pathlib import Path
import argparse

import pandas as pd
from rtj.paths import ROOT
from rtj.io.sweeps import ARCHIVES, download
from rtj.collective.tracks import records, external
from .steps import extract
from .manual import sample

META = ROOT / 'docs/contact/stage1'
SEED = 20261223


def verify():
    hashes = {
        'protocol.md': '5a68df69b41a5f4d9c35daf9d66258a4beb8af24df28316057447fceda88ed29',
        'protocol.json': 'b67d57ee285351affd35d1357f0af32191e5285559cd0716782cfd90eced0381',
        'inputs.sha256': 'fe9ada77387a426693c258a26c49bd788217fe8ef3951bb0e607ac15379e1baa'}
    for name, digest in hashes.items():
        if sha256((META / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Protocol mismatch: {name}')
    download()
    for line in (META/'inputs.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if 'PWM_10' in name or sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Input mismatch: {name}')


def inputs():
    for series in (1, 2, 3):
        stages = []
        for record in records(ARCHIVES, series):
            if 16 <= len(record[0]) <= 30:
                stages.append(len(record[0]))
                yield series, record, 18., 'primary'
        if stages != list(range(16, 31)):
            raise ValueError(f'Incomplete S{series}')
    yield 4, external(40), 18., 'primary'
    arena41 = external(41)
    yield 5, arena41, 18.5, 'primary'
    yield 5, arena41, 18., 'legacy'


def draw():
    geo = [extract(rec, s, limit, geometry_only=True)[0] for s, rec, limit, _ in inputs()
           if s <= 3 and len(rec[0]) >= 20]
    return sample(pd.concat(geo, ignore_index=True), SEED)


def save(table, path):
    options = dict(method='gzip', mtime=0) if path.suffix == '.gz' else None
    table.to_csv(path, index=False, float_format='%.12g', lineterminator='\n',
                 compression=options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'runs/contact/sample')
    out = parser.parse_args().out
    verify()
    form, key = draw()
    out.mkdir(exist_ok=False, parents=True)
    save(form, out/'RTJ_blind_200.csv')
    save(key, out/'private_key.csv')
    print(f'{len(form)} masked tasks. Give only RTJ_blind_200.csv to the annotator.')


if __name__ == '__main__':
    main()
