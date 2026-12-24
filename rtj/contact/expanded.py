"""Construct PWM 10 profiles from isolated triples. Never read test outcomes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import DOC, SPEC
from .check_axes import check_csv, verified_axes
from .fit_pwm10 import STRIDE, free_inputs, free_mask
from .free_anchors import free_anchors
from .own10 import _free_spin, _profile

EXT = json.loads((DOC/'extension.json').read_text())
AX = DOC/'axes'
ADDED = AX/'additional'
MINIMUM = SPEC['pwm10']['min_free_triples']


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def orientations():
    for path, key in [('protocol.json','protocol_sha256'),('protocol.md','protocol_md_sha256')]:
        if digest(DOC/path)!=EXT[key]:
            raise ValueError('Original protocol changed')
    axes = verified_axes(AX/'pairs.csv')
    extra = {row['source']:row for row in check_csv(ADDED/'pairs.csv')}
    required = {a for labels in EXT['additional_solo'].values() for a in labels}
    if set(extra)!=required or any(row['status']!='resolved' for row in extra.values()):
        raise ValueError('Missing or inconsistent additional signs')
    for name,row in extra.items():
        axes[name]={key:row[key] for key in ('y_sign','theta_sign')}
    return axes


def more_solo(folder,axes):
    info=json.loads((ADDED/'manifest.json').read_text())
    summary=pd.read_csv(ADDED/'summary.csv',float_precision='round_trip').set_index('label',verify_integrity=True)
    for robot,labels in EXT['additional_solo'].items():
        for label in labels:
            entry=info[label.removeprefix('N1_PWM10_')]
            meta=summary.loc[label]
            raw={}
            for channel,expected in entry['channels'].items():
                f=folder/f"data_{channel}_{entry['name']}.csv"
                if digest(f)!=expected:
                    raise ValueError(f'Checksum mismatch for {f.name}')
                raw[channel]=np.loadtxt(f,delimiter=',',dtype=float)
            t=raw['time']
            if (not all(x.shape==t.shape and x.ndim==1 for x in raw.values())
                or not np.allclose(np.diff(t),1/EXT['solo_fps']) or
                int(meta.marker_id)!=int(entry['marker'])):
                raise ValueError('Clock or robot identity mismatch')
            p=np.column_stack([raw['x'],raw['y']])/meta.scale_px_cm
            scaled=np.column_stack([raw['x_scaled'],raw['y_scaled']])
            if not np.allclose(p,scaled,atol=1.e-6,rtol=1.e-8):
                raise ValueError(f'Inconsistent cm scale at {label}')
            k=EXT['skip_initial_samples']
            x=p[k:]*[1.,axes[label]['y_sign']]
            angle=np.unwrap(np.deg2rad(raw['ang']))[k:]*axes[label]['theta_sign']
            valid=free_mask(x[:,None],angle[:,None])
            yield robot,label,int(meta.marker_id),x,angle,valid


def fit_repeats(robot,segments):
    """Pool within-segment triples, including neither an artificial join nor its velocity."""
    pos,angles,times,info=[],[],[],[]
    offset=0
    for label,marker,x,a,valid in segments:
        t=free_anchors(x[:,None],valid,np.finfo(float).max,STRIDE,0)
        if not len(t):
            raise ValueError('No valid triples for '+label)
        spin=_free_spin(a,t,STRIDE)
        pos.append(x)
        angles.append(a)
        times.append(t+offset)
        offset+=len(a)
        info.append(dict(robot=robot,label=label,id=marker,triples=len(t),spin=spin))
    if len({row['id'] for row in info})!=1 or len({row['spin'] for row in info})!=1:
        raise ValueError('Different markers or rotation signs within one individual')
    eligible=np.concatenate(times)
    if len(eligible)<MINIMUM:
        raise ValueError('Insufficient pooled triples')
    fit=_profile(np.concatenate(pos),np.concatenate(angles),eligible,STRIDE)
    if not fit or fit['spin']!=info[0]['spin']:
        raise ValueError(f'No admissible fit for {robot}')
    return dict(label=robot,n=1,id=info[0]['id'],**fit),info


def compact(p):
    return {k:p[k] for k in ('label','n','id','spin','count','params','sigma','sdw')}


def train(folder):
    axes=orientations()
    segments={key:[] for key in EXT['additional_solo']}
    for robot,*segment in more_solo(folder,axes):
        segments[robot].append(segment)
    pool,info=[],[]
    # In the registered six-source analysis only the first isolated robot qualified.
    # Rebuild it from raw channels. No other PWM 10 recording qualified for fitting.
    label,p,a,ids,radius,start=next(free_inputs(axes))
    if label!='N1_PWM10' or radius is not None or start!=0:
        raise ValueError('Unexpected primary single-robot assay')
    x=p[:,0]*[1.,axes[label]['y_sign']]
    ang=a[:,0]*axes[label]['theta_sign']
    segments={'Robot_1':[(label,int(ids[0]),x,ang,free_mask(x[:,None],ang[:,None]))],**segments}
    for robot,data in segments.items():
        profile,individual=fit_repeats(robot,data)
        pool.append(compact(profile))
        info.extend(individual)
    support=pd.read_csv(DOC/'tables/free_support.csv')
    if set(support.label)!=set(SPEC['external']+['N1_PWM10']) or support.loc[
            support.label.isin(SPEC['external']),'ids_with_10'].sum()!=0:
        raise ValueError('The preregistered support table has changed')
    if {r['spin'] for r in pool}!={-1,1} or len(pool)!=3:
        raise ValueError('Both directions and three robot profiles required')
    source_files={f.name:digest(f) for f in sorted(folder.glob('data_*.csv')) if
                  any(tag in f.name for tag in ['_Robot_2_', '_Robot_3_'])}
    return dict(profiles=pool, axes=axes, contact=json.loads((DOC/EXT['contact_source']).read_text()),
                noise=SPEC['noise'], seeds=EXT['record_code'], source_files=source_files),pd.DataFrame(info)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    model,counts=train(args.folder)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'model.json').write_text(json.dumps(model,sort_keys=True,indent=2,allow_nan=False)+'\n')
    counts.to_csv(args.out/'single_support.csv',index=False,lineterminator='\n')
    print(counts.to_string(index=False))
    print(pd.DataFrame(model['profiles']).to_string(index=False))


if __name__=='__main__':
    main()
