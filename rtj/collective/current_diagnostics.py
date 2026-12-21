"""Descriptive error decomposition after external evaluation. No new fits or tuning."""
import argparse
from pathlib import Path
from .stage1 import save
from .external_current import frozen
from .wall_current import V2, forecasts, L0, data_views, FOLDS
import numpy as np
import pandas as pd


def split(t,p,wall):
    """Orthogonal projection onto time means, with equal weights over R and spin."""
    error = t-p
    avg = error.mean(axis=1,keepdims=True)
    total = np.mean(error**2)
    steady = np.mean(avg**2)
    changing = np.mean((error-avg)**2)
    np.testing.assert_allclose(total,steady+changing,rtol=0,atol=1e-12)
    return dict(mse=total,mean_mse=steady,fluct_mse=changing,
                mean_wall_mse=np.mean(avg**2*wall),
                wall_mse=np.mean(error**2*wall),
                true_wall_T=t[:,:,wall].mean(),pred_wall_T=p[:,:,wall].mean())


def decomposition(out, fields):
    models,secondary,eqs = frozen()
    rows = []
    for fold,held in FOLDS.items():
        tests = [(f'S{held}_N{n}',n,L0,fields) for n in range(16,31)]
        tests.extend((f'D{d}',40,(d-4.87)/2,out/'external/fields') for d in (40,41))
        for label,n,length,root in tests:
            with np.load(root/f'{label}.npz',allow_pickle=False) as a:
                f = {k:a[k] for k in ('n_link','dn','ddn','jphi','r','signs')}
            t,pred = forecasts(f,n,length,models[fold],eqs[fold])
            if n==40 and fold=='A':
                g,z,_ = data_views(f,length)
                pred['pooled'] = secondary['k40']*g+secondary['w']*z
            for name,p in pred.items():
                rows.append(dict(fold='all' if name=='pooled' else fold,recording=label,
                                 model=name,**split(t,p,length-f['r']<.25*4.87)))
    df = pd.DataFrame(rows)
    agg = df[df.recording.str.startswith('S')].groupby(['fold','model'],as_index=False).mean(numeric_only=True)
    agg['recording']='16-30'
    df = pd.concat([df,agg], ignore_index=True)
    df['mean_share_error'] = df.mean_mse/df.mse
    df['mean_wall_share_error'] = df.mean_wall_mse/df.mse
    df['post_hoc'] = True
    obs = pd.concat([pd.read_csv(out/'held.csv'),pd.read_csv(out/'external/scores.csv'),
                     pd.read_csv(out/'external/secondary.csv').assign(model='pooled',fold='all')])
    check = df.merge(obs, on=['fold','recording','model'], validate='one_to_one')
    if len(check)!=len(df):
        raise ValueError('Unmatched primary score')
    np.testing.assert_allclose(np.sqrt(check.mse),check.rmse,rtol=0,atol=1e-8)
    save(df,out/'error_parts.csv')


def targets(out):
    """Observations for later envelopes. Keep measured time CIs separate from simulations."""
    base = V2.parent
    scalar = pd.concat([pd.read_csv(base/'stage1/order_params.csv'),
                        pd.read_csv(out/'external/stage1/order_params.csv')])
    p4 = scalar[(scalar.param=='P4') & (scalar.subgroup=='share_ge3')].copy()
    p4 = p4[['recording','series','N','value','lo','hi']].assign(target='P4.share_ge3',
                  spin='both',r_cm=np.nan,gap_cm=np.nan,unit='fraction')
    wall = pd.read_csv(V2/'profiles.csv')
    wall['gap_cm'] = L0-wall.r_cm
    ext = pd.read_csv(out/'external/profiles.csv').rename(columns={'value_lo':'lo','value_hi':'hi'})
    ext['N'] = 40
    ext['series'] = ext.recording.map({'D40':4,'D41':5})
    ext['recording'] = 'N40_PWM20_'+ext.recording
    wall = pd.concat([wall,ext])
    wall = wall[(wall.field=='jphi') & (wall.gap_cm < 4.87*.25)].copy()
    wall['target'],wall['unit'] = 'Jphi.wall','robots/s'
    wall = wall[p4.columns]
    if len(wall)!=47*4 or len(p4)!=92:
        raise ValueError('Expected 92 P4 observations and 47 two-spin wall profiles')
    all_rows = pd.concat([p4,wall],ignore_index=True).rename(columns={'lo':'obs_lo','hi':'obs_hi'})
    all_rows['external'] = all_rows.N==40
    save(all_rows,out/'stage3_observations.csv')


def main():
    from .observed_profiles import plot
    from .transfer_plot import plot_transfer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('runs/collective/stage2_review'))
    parser.add_argument('--fields',type=Path,default=Path('runs/collective/stage2_v2/fields'))
    args = parser.parse_args()
    decomposition(args.out,args.fields)
    targets(args.out)
    plot(args.out)
    plot_transfer(args.out)


if __name__ == '__main__':
    main()
