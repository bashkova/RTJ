"""One external evaluation using registered predictions. No fit feeds back into them."""
import hashlib
import json
from .stage1 import measure, save
from .tracks import external, sample
from .stage2_v2 import summarize
from .particle_fields import particles
from . import flux_cartesian
from .wall_current import (REGISTERED, V2, PIN, SECONDARY, read_protocol, sha, dump, stat,
                           weights, moments, fit, columns, epde_prediction, forecasts,
                           error_draws, score_rows, data_views)
from rtj.io.swarm import swarm_files, swarm_meta
import numpy as np
import pandas as pd

LOCK = {'frozen.json':'1b52d002a419afc403cef6d86e482cf48cca3dba8bf7c47ff2c7c24cc7c3ea7f',
        'pooled.json':'9bafd1e1ff0b962b83a019f8e82809c1abfc9efc2502b721551d4c1b29480f79'}


def frozen():
    read_protocol()
    for name,pin in LOCK.items():
        if sha(REGISTERED/name) != pin:
            raise ValueError(f'Unregistered fit in {name}')
    frozen = json.loads((REGISTERED/'frozen.json').read_text())
    secondary = json.loads((REGISTERED/'pooled.json').read_text())
    if frozen['protocol_sha256'] != PIN or secondary['secondary_sha256'] != SECONDARY:
        raise ValueError('Wrong pre-registration')
    return frozen['folds'], secondary, json.loads((V2/'equations.json').read_text())['folds']


def verify_source(diameter, expected):
    from pathlib import Path
    name, = [name for name in swarm_files() if swarm_meta(name)['tag']==f'N40_PWM20_D{diameter}']
    payload = Path(name).read_bytes()
    uid = hashlib.sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest()
    if uid != expected:
        raise ValueError(f'Unexpected recording for arena {diameter}')


def decision(fold, label, model, observed, rmse, q):
    k,w = observed[0]
    kl,kh = model['limits']['k40']
    wl,wh = model['limits']['w']
    checks = dict(k_ok=kl<=k<=kh, w_ok=wl<=w<=wh, error_ok=rmse[0]<=model['rmse_limit'],
                  k2_ok=np.all(np.isfinite(q)&(q>=0)&(q<=.1)))
    return dict(fold=fold,recording=label,k40_pred=model['k40'],w_pred=model['w'],
                k_min=kl,k_max=kh,w_min=wl,w_max=wh,rmse_limit=model['rmse_limit'],
                **stat('k40_obs',observed[:,0]),**stat('w_obs',observed[:,1]),
                **stat('rmse',rmse),**checks,passes=all(checks.values()))


def original(fold,label,eq,f,length,w,err):
    x = columns(f,length)
    base = eq['D_area']*(x['n']/x['R']-x['dn'])
    predicted = epde_prediction(x,eq['Phi'])
    r,rb = [w @ ((a-f['phi'])**2).mean((0,2)) for a in (predicted,base)]
    t,tb = err['epde'],err['zero']
    for name,a,b in [('Phi',r,rb),('Jphi',t,tb),('joint',(r+t)/2,(rb+tb)/2)]:
        yield dict(fold=fold, recording=label,flux=name,
                   **stat('rmse_epde', np.sqrt(a)),**stat('rmse_area',np.sqrt(b)),
                   **stat('gain_pct',100*(1-np.sqrt(a/b))),better=a[0]<b[0])


def radial_profiles(label,f,length,w):
    for i,spin in enumerate(['cw','ccw']):
        for key in ('n_link','jphi','phi'):
            vals = w @ f[key][i]
            for j,r in enumerate(f['r']):
                yield dict(recording=label,spin=spin,field=key,r_cm=r,gap_cm=length-r,
                           wall=length-r < 4.87*.25,**stat('value',vals[:,j]))


def score_one(diameter,f,models,secondary,eqs):
    label = f'D{diameter}'
    length = diameter/2-4.87/2
    w = weights(f['phi'].shape[1],65000+diameter)
    out = dict(scores=[],original=[],criteria=[])
    out['balance'] = [dict(recording=label,**row) for row in summarize(f,w[1:])
                      if row['method']=='gauss2' and row['smooth']=='1s']
    out['profiles'] = list(radial_profiles(label,f,length,w))
    # Neither the external regression nor the external time means enter forecasts.
    errors = {}
    for fold,model in models.items():
        t,pred = forecasts(f,40,length,model,eqs[fold])
        err = error_draws(t,pred,w)
        errors[fold] = np.sqrt(err['inverse'])
        out['scores'].extend(score_rows(fold,label,err))
        out['original'].extend(original(fold,label,eqs[fold],f,length,w,err))
    g,z,t = data_views(f,length)
    pred = secondary['k40']*g+secondary['w']*z
    rms = np.sqrt(w @ ((t-pred)**2).mean((0,2)))
    observed = fit(moments(f,40,length,w),False)
    for fold,model in models.items():
        out['criteria'].append(decision(fold,label,model,observed,errors[fold],f['k2']))
    out['secondary'] = [decision('pooled',label,secondary,observed,rms,f['k2'])]
    return out


def evaluate(out):
    """Read each calibrated recording once. Never overwrite an earlier run."""
    models,secondary,eqs = frozen()
    pins = read_protocol()['inputs']['git_blobs']
    out.mkdir(exist_ok=False,parents=True)
    (out/'fields').mkdir()
    (out/'stage1').mkdir()
    tables = {'maps':[]}
    recorded = []
    for diameter in (40,41):
        label = f'D{diameter}'
        verify_source(diameter,pins[label])
        rec = external(diameter)
        recorded.append((diameter-36,rec))
        p,valid,spin,links,_ = sample(*rec)
        f = particles(p,valid,spin,links,length=rec[-1])
        np.savez_compressed(out/'fields'/f'{label}.npz',**f)
        for key,rows in score_one(diameter,f,models,secondary,eqs).items():
            tables.setdefault(key,[]).extend(rows)
        tables['maps'].extend(flux_cartesian.build(p,valid,spin,links,rec[-1],label,out))
    for name,rows in tables.items():
        save(pd.DataFrame(rows),out/(name+'.csv'))
    manifest = [dict(path=p.relative_to(out).as_posix(),sha256=sha(p))
                for p in sorted(out.glob('*/*.npz'))]
    save(pd.DataFrame(manifest),out/'manifest.csv')
    measure(recorded,out/'stage1')
    dump(out/'status.json',dict(primary=all(r['passes'] for r in tables['criteria']),
         secondary=all(r['passes'] for r in tables['secondary']),
         epde_external=bool(all(r['better'] for r in tables['original'] if r['flux']=='joint')
                            and all(r['k2_ok'] for r in tables['criteria'])),
         protocol_sha256=PIN,secondary_sha256=SECONDARY,fits_sha256=LOCK))
