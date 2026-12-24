"""Post-review analysis, PWM 20 only. Run on the corrected growth tables."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .verdict import verdict
else:
    from verdict import verdict

KEY = ['series', 'n', 'frame0', 'frame1', 'id']
FIELDS = ['signed_delta_deg', 'id_swap', 'tracking_gap']
DEG = .2 * 180 / np.pi


def validate_form(src):
    form = pd.read_csv(src/'manual.csv')
    blank = src/'RTJ_blind_200.csv'
    if sha256(blank.read_bytes()).hexdigest() != 'c3fed54803d5f86a6d3781fc082f2769705562af274cc8df4587d8481507046c':
        raise ValueError('Different assignment set')
    plan = pd.read_csv(blank)
    sync = pd.read_csv(src/'sync.csv')
    for table in (form, sync):
        pd.testing.assert_frame_equal(table[['task_id', *KEY]], plan[['task_id', *KEY]])
    raw = json.loads((src/'manual.json').read_text(encoding='utf8'))
    stamp = '/'.join('|'.join(map(str,row)) for row in
                    sync[['task_id',*KEY,'video_frame0','video_frame1']].itertuples(index=False,name=None))
    if raw['stamp'] != stamp or len(raw['rows']) != 200:
        raise ValueError('Different assignments in JSON')
    for source, target in zip(('angle','swap','gap'), FIELDS):
        values = pd.to_numeric(pd.Series([r[source] for r in raw['rows']]).replace('',np.nan))
        np.testing.assert_allclose(values, form[target], rtol=0, atol=1e-10, equal_nan=True)
    steps = pd.read_csv(src/'wall_steps.csv.gz',low_memory=False)
    if not steps.series.isin((1,2,3)).all() or len(steps) != 69817:
        raise ValueError('Expected corrected growth tables only')
    rows = form.merge(steps, on=KEY, how='left', validate='one_to_one')
    if not (rows.contact.eq(True).all() and rows.omega.notna().all()
            and rows.front.isin(['same','other']).all() and rows.front.eq('same').sum()==100):
        raise ValueError('Incomplete reference')
    rows['complete'] = rows[FIELDS].notna().all(axis=1)
    if rows.complete.sum() != 100:
        raise ValueError('This addendum covers exactly 100 complete assignments')
    checked = rows[rows.complete].copy()
    if not (np.isfinite(checked.signed_delta_deg).all() and
            checked[['id_swap','tracking_gap']].isin([0,1]).all().all()):
        raise ValueError('Invalid data')
    checked['manual_rad_s'] = checked.signed_delta_deg / DEG
    checked['auto_deg'] = checked.omega * DEG
    checked['error_rad_s'] = checked.omega - checked.manual_rad_s
    checked['abs_error_deg'] = checked.error_rad_s.abs()*DEG
    return rows,checked


def audit(x):
    scale = x.manual_rad_s.abs().median()
    if not scale > 0 or set(x.front) != {'same','other'}:
        raise ValueError('Missing reference scale or neighbour type')
    error = x.error_rad_s.abs().median()
    med = x.groupby('front').error_rad_s.median()
    gap = abs(med['same'] - med['other'])
    return dict(n=len(x), n_same=x.front.eq('same').sum(), n_other=x.front.eq('other').sum(),
                records=x.label.nunique(), robots=x.id.nunique(),
                swaps=x.id_swap.sum(), gaps=x.tracking_gap.sum(),
                median_manual_deg=scale*DEG, median_abs_error_deg=error*DEG,
                median_manual_rad_s=scale, median_abs_error_rad_s=error,
                signed_median_same_deg=med['same']*DEG, signed_median_other_deg=med['other']*DEG,
                bias_gap_deg=gap*DEG, error_percent=100*error/scale,
                bias_gap_percent=100*gap/scale, max_abs_error_deg=x.abs_error_deg.max())


def permitted(result):
    return bool(result['n']==100 and result['swaps']==0 and result['gaps']==0
                and result['error_percent']<=10 and result['bias_gap_percent']<=5)


def verify_summary(src, table):
    """Check estimates and intervals using the original record and bootstrap tables."""
    record=pd.read_csv(src/'records.csv')
    draws=pd.read_csv(src/'series_draws.csv.gz')
    for row in table.to_dict('records'):
        def choose(frame):
            return frame[(frame.series==row['series']) & (frame.spin==row['spin'])]
        rec,sim=choose(record),choose(draws)
        assert len(rec)==15 and len(sim)==1000
        for metric in ('c','slope_same','slope_other','r_same','r_other','r_diff'):
            nums = [rec[metric].mean(),*sim[metric].quantile([.025,.975])]
            np.testing.assert_allclose(nums,[row[metric+s] for s in ('','_lo','_hi')],
                                       atol=1e-9, rtol=0)
        assert sim.perm.count() == row['perm_n'] < 950
        assert np.isnan(row['perm_lo']) and np.isnan(row['perm_hi'])


def run(src,out):
    all_rows,x=validate_form(src)
    pooled=audit(x)
    series=pd.read_csv(src/'series.csv')
    verify_summary(src,series)
    original=verdict(series,False)
    pd.testing.assert_frame_equal(original,pd.read_csv(src/'status.csv'))
    active=verdict(series,permitted(pooled))
    strata=[dict(series='all',**pooled)]
    strata.extend(dict(series=s,**audit(sub)) for s,sub in x.groupby('series'))
    leave=[dict(excluded=label,**audit(x[x.label!=label])) for label in sorted(x.label.unique())]
    counts=all_rows.groupby(['series','front']).complete.agg(['size','sum']).reset_index()
    counts=counts.rename(columns={'size':'selected','sum':'completed'})
    columns=['task_id','label',*KEY,'front',*FIELDS,'auto_deg','manual_rad_s','omega',
             'error_rad_s','abs_error_deg']
    outputs={'audit':pd.DataFrame(strata), 'coverage':counts, 'matched':x[columns],
             'without_one_record':pd.DataFrame(leave), 'registered200':original,
             'working100':active, 'series_all':series[series.spin=='all']}
    out.mkdir(exist_ok=False,parents=True)
    for name,t in outputs.items():
        t.to_csv(out/(name+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
    print(pd.DataFrame(strata)[['series','n','error_percent','bias_gap_percent']].to_string(index=False))
    print(active[['series','angle_ok','r_equiv','r_drop','H1','H2','H3']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.inputs,args.output)
