"""Post-review correction for growth series only. Run at local contact-stage1 root."""
import argparse
from pathlib import Path
from hashlib import sha256
import pandas as pd

from rtj.contact.manual import evaluate
from rtj.contact.verdict import verdict
from rtj.contact.select import save
from rtj.contact.stage1 import check_sample

def corrected(data):
    tab=data.copy()
    if not tab.series.isin([1,2,3]).all():
        raise ValueError('This coordinate check applies only to growth series 1–3.')
    if 'spin' in tab.columns:
        if pd.api.types.is_numeric_dtype(tab.spin):
            tab['spin']=-tab.spin
        else:
            tab['spin']=tab.spin.replace({'cw':'ccw','ccw':'cw'})
    if 'omega' in tab.columns:
        tab['omega']=-tab.omega
    if 'spins' in tab.columns:
        tab['spins']=tab.spins.map(lambda row:'|'.join(str(-int(i)) for i in row.split('|')))
    return tab

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,default=Path('runs/contact/stage1'))
    parser.add_argument('--sample',type=Path,default=Path('runs/contact/sample'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--annotations',type=Path)
    args=parser.parse_args()
    check_sample(args.sample)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    for name in ['series.csv','quality.csv','records.csv','profiles.csv','cells.csv',
                 'series_draws.csv.gz','resamples.csv.gz','wall_steps.csv.gz']:
        src=pd.read_csv(args.tables/name,low_memory=False)
        dest=corrected(src.loc[src.series.le(3)])
        save(dest,args.out/name)
        if name=='wall_steps.csv.gz':
            steps=dest
        if name=='series.csv':
            summary=dest
    key=pd.read_csv(args.sample/'private_key.csv')
    audit=evaluate(pd.read_csv(args.annotations) if args.annotations else None,key,steps)
    if args.annotations:
        audit['input_sha256']=sha256(args.annotations.read_bytes()).hexdigest()
    status=verdict(summary,audit['pass_angle'])
    save(status,args.out/'status.csv')
    save(pd.DataFrame([audit]),args.out/'angle_audit.csv')
    print(audit['reason'])
    print(status[['series','H1','H2','H3']].to_string(index=False))
if __name__=='__main__':
    main()
