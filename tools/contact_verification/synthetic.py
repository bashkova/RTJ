"""Cross-check only against the synthetic inputs prepared here."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from verify import verify, LABELS, MODELS, SPLITS
from rtj.contact.external_metrics import compare


def generate():
    o,s,r = [],[],[]
    for label in LABELS:
        o.append(dict(label=label, U_cw=.1, U_ccw=.3, C=0., p4=.4, q=.6))
    for split in SPLITS:
        for name, scale in zip(MODELS,[1., .5, .51, .8]):
            for front in ['same','other']:
                r.append(dict(split=split, model=name, front=front, valid=50,
                              median=.9 if front=='same' else 1.1, status='inside'))
            for rec in LABELS:
                for k, z in enumerate(np.linspace(-.1,.1,50)):
                    h = z*scale
                    s.append(dict(split=split, model=name, k=k, label=rec,U_cw=.1+h,
                               U_ccw=.3+h, C=h, q=.6+h, p4=.4+z))
    return pd.DataFrame(o), pd.DataFrame(s), pd.DataFrame(r)


def test(obs,sim,rot):
    out = compare(obs,sim,rot)
    with TemporaryDirectory() as td:
        folder = Path(td)
        for file,frame in [('observed.csv',obs), ('simulations.csv.gz',sim), ('rotation.csv',rot),
                           *((k+'.csv',v) for k,v in out.items())]:
            frame.to_csv(folder/file,index=False,float_format='%.12g')
        verify(folder, folder/'rotation.csv')


if __name__ == '__main__':
    obs,sim,rot = generate()
    test(obs,sim,rot)
    test(obs.iloc[:-1],sim,rot)
    test(obs,sim.iloc[:-1],rot)
    sos = sim.copy()
    sos.loc[sos.model=='M0','C']=0.
    test(obs,sos,rot)
    for count in (25,24,0):
        s = sim.copy()
        s.loc[(s.model=='M4')&(s.k>=count),'C']=np.nan
        test(obs,s,rot)
    rot.loc[(rot.model=='M3') & (rot.split=='A') & (rot.front=='same'),['median','status']] = [1.15,'outside']
    rot.loc[rot.model=='M4','valid']=21
    test(obs,sim,rot)
    for i in range(3):
        rng=np.random.default_rng(i)
        s=sim.copy()
        cols=['U_cw','U_ccw','C','q','p4']
        s[cols] += rng.normal(0,.3,(len(s),len(cols)))
        s.loc[rng.random(len(s))<.2,'C']=np.nan
        test(obs,s,rot)
