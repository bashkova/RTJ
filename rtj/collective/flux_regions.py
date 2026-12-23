"""Descriptive decomposition after the primary scores. No selection or refit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .closures import design, FOLDS, TARGETS
from .stage1 import save


def regions(out: Path):
    eqs = json.loads((out/'equations.json').read_text())['folds']
    rows = []
    for fold,held in FOLDS.items():
        eq = eqs[fold]
        for n in range(16,31):
            with np.load(out/f'fields/S{held}_N{n}.npz', allow_pickle=False) as data:
                z = design(data)
            wall = z[...,7] > .5
            for j,flux in enumerate(TARGETS):
                rhs = eq[flux]
                prediction = z[...,rhs['indices']] @ np.asarray(rhs['coefficients'])
                baseline = eq['D_area']*z[...,43] if j==0 else np.zeros_like(prediction)
                y = z[...,45+j]
                for label,mask in [('wall',wall), ('interior',~wall)]:
                    a = np.mean((y[mask]-baseline[mask])**2)
                    b = np.mean((y[mask]-prediction[mask])**2)
                    rows.append(dict(fold=fold, held_series=held, N=str(n), flux=flux,
                                     region=label, fraction=mask.mean(), mse_area=a, mse_epde=b,
                                     contribution=(a-b)*mask.mean()))
    df = pd.DataFrame(rows)
    means = df.groupby(['fold','held_series','flux','region'],as_index=False)[
        ['fraction','mse_area','mse_epde','contribution']].mean()
    means['N'] = '16-30'
    df = pd.concat([df,means], ignore_index=True)
    df['gain_pct'] = 100*(1-np.sqrt(df.mse_epde/df.mse_area))
    df['post_hoc'] = True
    save(df, out/'regions.csv')
