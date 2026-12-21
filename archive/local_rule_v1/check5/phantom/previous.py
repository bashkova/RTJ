"""Sensitivity: prefer prior individual coefficients whenever possible (including N=1).
If the ID is new, use only its own current windows. Omega always uses the target stage.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from rtj.rule import config, own
from . import calibration


def run(folder,out):
    frame=calibration.run(folder,out)
    baseline=frame.source.copy()
    for s in (1,2,3):
        last={}
        for n in (1,*config.TRAIN):
            tr = config.load_track(folder,s,n)
            for rid,sign,free in own._free_samples(tr):
                if n>1 and rid in last:
                    origin,obs=last[rid]
                    row=(frame.series==s)&(frame.n==n)&(frame.robot==rid)
                    fit=own._calibrate(obs)
                    for key,v in fit.items():
                        if key=='omega':
                            frame.loc[row,'omega_fit']=sign*v
                        else:
                            frame.loc[row,key]=v
                    frame.loc[row,'source_n']=origin
                    frame.loc[row,'n_used']=len(obs)
                if len(free)>=config.OWN_MIN:
                    last[rid]=(n,free)
    frame['source']=baseline
    frame['calibration']=np.where(frame.n==frame.source_n,'current','previous')
    frame.to_csv(out/'own_params.csv',index=False)
    print(frame.calibration.value_counts())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.run,args.out)
