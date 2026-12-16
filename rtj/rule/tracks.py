"""Stage 1. Preserve all frames, with explicit flags for use in derivative windows."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.io.single import load_track as legacy_single
from rtj.io.sweeps import ARCHIVES, REVISION, load_stage
from rtj.rule import config as cfg


def prepare(rec, series):
    p, t, a = rec.positions - rec.center, rec.time, rec.angles
    if not np.allclose(np.diff(t), 1 / cfg.FPS):
        raise ValueError(f"{rec.name} requires 50 Hz tracking")
    n = len(rec.robot_ids)
    jumps = np.zeros_like(a, dtype=bool)
    jumps[1:] = np.linalg.norm(np.diff(p, axis=0), axis=-1) > cfg.MAX_STEP
    beyond = np.linalg.norm(p, axis=-1) > cfg.MAX_RADIUS
    valid = ~(jumps | beyond)
    keep = valid[1:] & valid[:-1]
    denom = keep.sum(axis=0)
    if np.any(denom == 0):
        raise ValueError(f"No valid steps for an ID in {rec.name}")
    omega = np.sum(np.diff(a, axis=0)*keep, axis=0) * cfg.FPS / denom
    sign = np.sign(omega).astype(int)
    if not sign.all():
        raise ValueError(f"Unknown chirality in {rec.name}")
    arrays = dict(series=series, n=n, time=t, positions=p, angles=a, robot_ids=rec.robot_ids,
                  sign=sign, valid=valid, jump=jumps, outside=beyond)
    summary = dict(series=series, n=n, frames=len(t), robot_frames=valid.size,
                   jumps=int(jumps.sum()), outside=int(beyond.sum()), invalid=int((~valid).sum()),
                   frames_affected=int((~valid).any(axis=1).sum()), fraction=1.-valid.mean())
    robots = [dict(series=series, n=n, robot=int(robot), sign=int(s), omega=float(v))
              for robot, s, v in zip(rec.robot_ids, sign, omega)]
    return arrays, summary, robots


def split_manifest():
    manifest = {}
    for fold, (train, test) in cfg.FOLDS.items():
        manifest[fold] = dict(train=[[s,n] for s in train for n in cfg.TRAIN],
                              test_small=[[test,n] for n in cfg.TRAIN],
                              test_scale=[[test,n] for n in cfg.TEST],
                              reserve=[[s,n] for s in (1,2,3) for n in cfg.RESERVE])
    return manifest


def run(run, folder=None):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    folder = folder or ARCHIVES
    manifest = dict(sweeps_revision=REVISION, mode='diagnostic',
                    parameters={k:v for k,v in vars(cfg).items() if k.isupper()},
                    folds=split_manifest())
    (run/'protocol.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    robots, quality, singles = [], [], []
    for series in (1, 2, 3):
        for n in (1, *cfg.SIZES):
            rec = load_stage(series, n, folder)
            arrays, summary, people = prepare(rec, series)
            path = cfg.track_path(run, series, n)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **arrays)
            quality.append(summary)
            robots.extend(people)
            if n == 1:
                single = {k: arrays[k][:, 0] for k in ('positions','angles','valid')}
                single.update(time=rec.time, unit='cm', pwm=20, series=series,
                              robot=int(rec.robot_ids[0]), sign=arrays['sign'][0])
                np.savez_compressed(run / f'single_s{series}.npz', **single)
                if series == 1:
                    np.savez_compressed(run / 'single.npz', **single)
                singles.append(pd.DataFrame(dict(series=series, robot=single['robot'], time_s=rec.time,
                                     x_cm=single['positions'][:,0], y_cm=single['positions'][:,1],
                                     angle_rad=single['angles'],valid=single['valid'].astype(int))))
    pd.concat(singles).to_csv(run/'single_pwm20.csv', index=False, float_format='%.10g')
    t,x,y,theta = legacy_single()
    np.savez_compressed(run/'single_pwm10.npz', time=t, positions=np.column_stack([x,y]),
                        angles=theta, pwm=10, unit='pixels')
    frame = pd.DataFrame(robots)
    frame.to_csv(run/'robots.csv', index=False)
    pd.DataFrame(quality).to_csv(run/'quality.csv', index=False)
    if (frame.groupby(['series','robot']).sign.nunique() != 1).any():
        raise ValueError("Chirality changes within a series. Check robots.csv")
    print(f"Prepared {len(quality)} stages and {len(frame)} robot trajectories.")


if __name__ == '__main__':
    run(cfg.run_path())
