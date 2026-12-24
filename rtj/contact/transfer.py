"""Frozen external PWM 10 evaluation. Open targets only after the freeze commit."""
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import subprocess

import numpy as np
import pandas as pd

from rtj.paths import ROOT
from rtj.io import swarm
from rtj.collective.agent_data import Stage
from . import motion
from .physics import rollout
from .steps import _sampling
from .calibrate import SPEC, COUNT, DOC, SPLITS, TRACE, _encode
from .expanded import EXT, digest, orientations
from .fit_pwm10 import group
from .external_metrics import compare, measure_external, MODELS

FROZEN=DOC/'frozen'
MANIFEST=FROZEN/'SHA256SUMS'


def frozen_paths():
    inputs=[DOC/f for f in ('extension.json','extension.md','protocol.md','protocol.json',
                           'tables/training_selection.json','tables/rotation_selected.csv',
                           'tables/free_support.csv')]
    for area in (DOC/'axes',FROZEN):
        inputs.extend(p for p in area.rglob('*') if p.is_file() and p!=MANIFEST
                      and p.suffix in ('.json','.csv','.py'))
    for package in ('rtj/contact','rtj/collective','rtj/io'):
        inputs.extend(p for p in (ROOT/package).glob('*') if p.suffix in ('.py','.cpp'))
    return sorted(set(inputs+[ROOT/'rtj/paths.py']))


def lock():
    if MANIFEST.exists():
        raise FileExistsError('Existing freeze must be preserved')
    if not (FROZEN/'model.json').is_file():
        raise FileNotFoundError('Fit the profiles first')
    MANIFEST.write_text(''.join(f'{digest(p)}  {p.relative_to(ROOT)}\n' for p in frozen_paths()))


def read_lock(commit):
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT)

    revision=git('rev-parse','--verify',commit+'^{commit}').decode().strip()
    stored=git('show',revision+':'+str(MANIFEST.relative_to(ROOT)))
    if stored!=MANIFEST.read_bytes():
        raise ValueError('Commit does not contain this freeze')
    entries={p:h for h,p in (s.split('  ',1) for s in stored.decode().splitlines())}
    if set(entries)!={str(p.relative_to(ROOT)) for p in frozen_paths()}:
        raise ValueError('Frozen file set mismatch')
    for path,expected in entries.items():
        if digest(ROOT/path)!=expected or sha256(git('show',revision+':'+path)).hexdigest()!=expected:
            raise ValueError(f'SHA-256 mismatch for {path}')
    model=json.loads((FROZEN/'model.json').read_text())
    if model['axes']!=orientations() or model['contact']!=json.loads((DOC/EXT['contact_source']).read_text()):
        raise ValueError('Inconsistent signs or interaction parameters')
    if {p['spin'] for p in model['profiles']}!={-1,1} or len(model['profiles'])!=3:
        raise ValueError('Missing profiles')
    return model,revision


def stage(path,model):
    meta=swarm.swarm_meta(path)
    name=meta['tag']
    if name not in SPEC['external'] or meta['pwm']!=10:
        raise ValueError('Not a registered test input')
    p,angles,ids,radius,start=group(path)
    if start!=25*EXT['calibration_lead_s']:
        raise ValueError('Clock changed')
    axis=model['axes'][name]
    pos=p[start:]*[1.,axis['y_sign']]
    a=angles[start:]*axis['theta_sign']
    valid,links,spin,_=_sampling(pos,a,5,EXT['external_valid_limit_cm'][name])
    if not np.isin(spin,[-1,1]).all() or len(ids)!=meta['n']:
        raise ValueError('Unresolved population')
    return Stage(model['seeds'][name],len(ids),name,ids,radius,pos[::5],valid,spin,links,a[::5])


def write(df,path):
    compression=dict(method='gzip',mtime=0,compresslevel=3) if path.suffix=='.gz' else None
    df.to_csv(path,compression=compression,float_format='%.17g',index=False,lineterminator='\n')


def paired(st,model,split,k,trace):
    seed=[EXT['external_seed_prefix'],SPLITS[split],st.series,st.n,k]
    par,phase,eps,source=motion.draw(model['profiles'],st,seed,model['noise'])
    shared=dict(label=st.label,split=split,k=k,source_ids='|'.join(
        str(model['profiles'][j]['id']) for j in source))
    rows=[]
    for name in MODELS:
        value=0. if name=='M0' else model['contact'][split][name]
        if name=='M0' or value:
            friction=name in ('M4','M4w')
            r=rollout(st.pos[0],st.spin,st.radius,par,phase,eps,name,value,
                      trace=friction,trace_hint=(len(eps)*10*st.n if friction else 0))
            values=dict(**measure_external(st,r.pos),**r.summary())
            if name=='M0':
                base=values
            if r.n_slips:
                trace.write(_encode(r.slips))
        else:
            values=base
        rows.append(dict(**shared,model=name,param=value,**values))
    return rows


def block(st,model,split,out):
    tag=f'{st.label}_{split}'
    print('running',tag,flush=True)
    table=out/'batches'/f'{tag}.csv'
    path=out/'traces'/f'{tag}.bin.gz'
    nrows=0
    batch=[]
    with gzip.GzipFile(path,'wb',compresslevel=1,mtime=0) as writer:
        for k in range(COUNT):
            for row in paired(st,model,split,k,writer):
                batch.append(dict(**row,offset=nrows))
                nrows+=row['n_slips']
    frame=pd.DataFrame(batch)
    write(frame,table)
    print('saved',tag,len(frame),nrows,flush=True)
    return frame


def verify_trace(path,frame):
    count=0
    peak=0.
    with gzip.open(path,'rb') as f:
        for row in frame.itertuples(index=False):
            if count!=row.offset:
                raise ValueError('Broken slip index')
            if not row.n_slips:
                continue
            x=np.frombuffer(f.read(TRACE.itemsize*row.n_slips),dtype=TRACE)
            if len(x)!=row.n_slips:
                raise ValueError('Incomplete trace')
            e=np.max(np.abs(x['after']-(1-row.param)*x['before']))
            if not np.isfinite(e) or e>1.e-8:
                raise ValueError('Slip mismatch')
            peak=max(peak,e)
            count+=len(x)
        if f.read(1):
            raise ValueError('Unindexed bytes at end of trace')
    return dict(file=path.name,slips=count,max_error=peak,sha256=digest(path))


def verify_all(out):
    rows=[]
    for name in SPEC['external']:
        for split in SPLITS:
            tag=f'{name}_{split}'
            path=out/'traces'/f'{tag}.bin.gz'
            frame=pd.read_csv(out/'batches'/f'{tag}.csv',float_precision='round_trip')
            rows.append(verify_trace(path,frame))
    write(pd.DataFrame(rows),out/'slips.csv')


def evaluate(commit,out):
    model,revision=read_lock(commit)
    inputs={swarm.swarm_meta(f)['tag']:f for f in swarm.swarm_files() if swarm.swarm_meta(f)['pwm']==10}
    if set(inputs)!=set(SPEC['external']):
        raise ValueError('Expected exactly three PWM 10 assays')
    out.mkdir(exist_ok=False,parents=True)
    (out/'traces').mkdir()
    (out/'batches').mkdir()
    (out/'freeze.txt').write_text(revision+'\n'+digest(MANIFEST)+'\n')
    obs,sim=[],[]
    for name in SPEC['external']:
        st=stage(inputs[name],model)
        obs.append(dict(label=name,n=st.n,n_cw=(st.spin==-1).sum(),n_ccw=(st.spin==1).sum(),
                        valid=int(st.valid.sum()),links=int(st.links.sum()),
                        **measure_external(st,st.pos)))
        for split in SPLITS:
            sim.append(block(st,model,split,out))
    observed=pd.DataFrame(obs)
    runs=pd.concat(sim,ignore_index=True)
    if len(runs)!=len(obs)*len(SPLITS)*len(MODELS)*COUNT or runs.duplicated(
            ['label','split','model','k']).any():
        raise RuntimeError('Unexpected simulations')
    write(observed,out/'observed.csv')
    write(runs,out/'simulations.csv.gz')
    rotation=pd.read_csv(DOC/EXT['spin_gate'],float_precision='round_trip')
    results=compare(observed,runs,rotation)
    for key,frame in results.items():
        write(frame,out/f'{key}.csv')
    print(results['decisions'].to_string(index=False),flush=True)
    verify_all(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    subs.add_parser('lock')
    run=subs.add_parser('evaluate')
    run.add_argument('commit')
    run.add_argument('out',type=Path)
    audit=subs.add_parser('verify')
    audit.add_argument('out',type=Path)
    args=parser.parse_args()
    if args.command=='lock':
        lock()
    elif args.command=='evaluate':
        evaluate(args.commit,args.out)
    else:
        verify_all(args.out)
