"""Regenerate both excluded radial inputs from the three verified upstream ZIPs."""
from hashlib import sha256
from pathlib import Path
import csv
import os
import sys
import argparse

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'rule'), str(HERE / 'radial')]

from rtj.io.sweeps import load_stage
from rtj.rule.tracks import prepare
from cutoff.data import small


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sweeps', type=Path, help='Directory containing Experiment_1.zip through Experiment_3.zip')
    parser.add_argument('output', type=Path, help='New, separate work directory')
    args = parser.parse_args()
    source = args.sweeps.resolve()
    with (HERE / 'sources.csv').open(encoding='utf-8') as f:
        hashes = {row['source']: row['sha256'] for row in csv.DictReader(f)}
    args.output.mkdir(parents=True, exist_ok=False)
    os.chdir(args.output)
    for s in (1, 2, 3):
        for n in range(1, 6):
            arrays, _, _ = prepare(load_stage(s, n, source), s)
            path = Path('discovery/tracks') / f's{s}_n{n}' / 'tracks.npz'
            path.parent.mkdir(parents=True)
            np.savez_compressed(path, **arrays)
    for gap, name in [(1, 'small.csv'), (0, 'original/small.csv')]:
        small(gap)
        path = Path('cutoff/out') / name
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != hashes['RTJ_radial/' + path.as_posix()]:
            raise ValueError(f'Check package versions: {path} SHA-256 {actual}')
        print(path, actual)


if __name__ == '__main__':
    main()
