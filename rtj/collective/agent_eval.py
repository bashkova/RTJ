"""Summaries of the registered paired experiment. No parameter selection."""
import numpy as np
import pandas as pd

from .agent_data import BASE
from .agent_freeze import FOLDS, save
from .agent_coverage import coverage
from .agent_trend import trends

TARGETS = ['p4','occ','p7_cw','p7_ccw','mag']
RECORD = ['series','n','label']
GROUP = ['fold','calibration','arm','mask']
KEY = GROUP+RECORD+['metric']


def long_format(draws, obs):
    rows = draws.melt(id_vars=GROUP+RECORD+['j'],value_vars=TARGETS,
                      var_name='metric',value_name='sim')
    rows = rows[(rows.n>=10)|(rows.metric=='p4')]
    observed = obs.melt(id_vars=RECORD,value_vars=TARGETS,var_name='metric',value_name='obs')
    return rows.merge(observed,on=RECORD+['metric'],how='left',validate='m:1')


def envelope(rows):
    by = rows.groupby(KEY,observed=True)
    stats = by.sim.quantile([.05,.5,.95]).unstack()
    stats.columns = ['lo','median','hi']
    stats['n_finite'] = by.sim.count()
    stats['obs'] = by.obs.first()
    rank = ((rows.sim<rows.obs).astype(float)+.5*(rows.sim==rows.obs)).where(
        rows.sim.notna() & rows.obs.notna())
    stats['rank'] = rank.groupby([rows[k] for k in KEY]).mean()
    inside = (stats.lo<=stats.obs)&(stats.obs<=stats.hi)&(stats.n_finite>=25)
    stats['covered'] = inside.astype(int).where(stats.obs.notna())
    result = stats.reset_index()
    held = result.series==result.fold.map(FOLDS)
    result['split'] = np.select([result.n==40,result.n>10,~held,result.n<=2],
                                 ['external','transfer','training','gate'],default='held')
    return result


def primary(df):
    return ((df.n>10)|((df.series==df.fold.map(FOLDS))&(df.n>=3))) & (df.n<=30)


def diagnostic(rows,out):
    d = rows[rows.metric!='mag']
    if (d.series.eq(d.fold.map(FOLDS)) | ~d.n.between(3,10)).any():
        raise ValueError('Diagnostic outside training data')
    med = d.groupby(KEY).agg(median=('sim','median'),obs=('obs','first'),
                             count=('sim','count')).reset_index()
    med['variance'] = med.groupby(['fold','arm','n','metric']).obs.transform('var')
    med['loss'] = ((med['median']-med.obs)**2/med.variance.where(med.variance>0)).where(med['count']>=25)
    table = med.groupby(['fold','arm']).loss.agg(['count','sum']).reset_index()
    save(med,out/'diagnostic_cells.csv')
    save(table,out/'diagnostic.csv')


def pairs(rows,out):
    """Same j, same stage, same sources. MAE deltas are arm minus M0."""
    d = rows[rows.obs.notna() & (primary(rows)|(rows.n==40))].copy()
    keys = [k for k in KEY if k!='arm']+['j']
    ref = d.loc[d.arm=='M0',keys+['sim']].rename(columns={'sim':'ref'})
    d = d.merge(ref,on=keys,validate='m:1')
    d['delta'] = d.sim-d.ref
    d['absolute'] = abs(d.sim-d.obs).where(d.ref.notna())
    d['m0_absolute'] = abs(d.ref-d.obs).where(d.sim.notna())
    d['delta_error'] = d.absolute-d.m0_absolute
    d['win'] = (d.delta_error<0).astype(float).where(d.delta_error.notna())
    d['subset'] = np.where(d.n==40,d.label,'primary')
    keys = GROUP+['subset','metric']
    paired = d.groupby(keys).agg(n_pairs=('delta','count'),delta=('delta','mean'),
      mae=('absolute','mean'),mae_m0=('m0_absolute','mean'),delta_mae=('delta_error','mean'),
      better=('win','mean')).reset_index()
    save(paired,out/'paired.csv')
    # Every mask below is applied to exactly the same external trajectory.
    ext = rows[rows.n==40].copy()
    if not ext.empty:
        keys = [k for k in KEY if k!='mask']+['j']
        base = ext.loc[ext['mask']=='complete',keys+['sim']].rename(columns={'sim':'full'})
        ext = ext.merge(base,on=keys,validate='m:1')
        ext['change'] = ext.sim-ext.full
        delta = ext.groupby(KEY).change.quantile([.05,.5,.95]).unstack()
        delta.columns = ['lo','median','hi']
        save(delta.reset_index(),out/'visibility.csv')


def null_comparison(env,out):
    data = pd.read_csv(BASE/'stage1_v11/p4_ratios.csv')
    null = data.rename(columns={'recording':'label','model':'null','direction':'observed_direction'})
    part = env[(env.metric=='p4') & (env.n<=30)]
    merged = part.merge(null[['label','null','null_mean','full_support','observed_direction']],
                        on='label',validate='m:m')
    if len(merged)!=2*len(part):
        raise ValueError('Incomplete reference')
    merged['delta_median'] = merged['median']-merged.null_mean
    merged['delta_lo'] = merged.lo-merged.null_mean
    save(merged[['fold','calibration','arm','series','n','label','null','full_support',
                 'observed_direction','null_mean','delta_median','delta_lo']],out/'p4_null.csv')
    # Descriptive held-series bands, specified after viewing the primary results.
    # Angular estimates with missing frames cannot be extrapolated to a full stage.
    held = merged[(merged.series==merged.fold.map(FOLDS)) & (merged.calibration=='population')]
    summaries = []
    for lo,hi in [(10,20),(21,30),(10,30),(25,30)]:
        part = held[held.n.between(lo,hi)]
        for (arm,null_name),q in part.groupby(['arm','null']):
            ok = q[q.full_support & q.null_mean.notna()]
            summaries.append(dict(n_min=lo,n_max=hi,arm=arm,null=null_name,stages=len(q),
                hits=int(q.covered.sum()),mae=abs(q['median']-q.obs).mean(),
                comparable=len(ok),median_above=int((ok.delta_median>0).sum()),
                lo_above=int((ok.delta_lo>0).sum())))
    save(summaries,out/'held_p4.csv')


def evaluate(draws,obs,out,work,full=True):
    main = draws[draws.calibration!='diagnostic']
    rows = long_format(main,obs)
    env = envelope(rows)
    save(env,out/'envelope.csv')
    k6 = coverage(env,out)
    print(k6[['fold','calibration','arm','hits','total','coverage','k6_all']].to_string(index=False))
    if full:
        diagnostic(long_format(draws[draws.calibration=='diagnostic'],obs),out)
        null_comparison(env,out)
        pairs(rows,out)
        trends(main,obs,out)
        (out/'trend_draws.csv').replace(work/'trend_draws.csv')
    return env
