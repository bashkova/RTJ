"""Descriptive PWM 20 comparison, after fitting and before external tests."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from rtj.io import swarm
from .calibrate import DOC, save
from .check_axes import verified_axes
from .describe20 import dense
from .external_metrics import measure_external
from .fit_pwm10 import group
from .steps import _sampling


def sensitivity():
    axes=verified_axes(DOC/'axes/pairs.csv')
    f, = [f for f in swarm.swarm_files() if swarm.swarm_meta(f)['tag']=='N40_PWM20_D41']
    raw,a,ids,L,start=group(f)
    st=dense(f,axes)
    out=[]
    tag=axes[st.label]
    for limit in [18.,18.5]:
        st.valid,st.links,spin,_=_sampling(raw[start:]*[1,tag['y_sign']],
                                           a[start:]*tag['theta_sign'],5,limit)
        np.testing.assert_array_equal(st.spin,spin)
        out.append(dict(limit=limit,**measure_external(st,st.pos)))
    return pd.DataFrame(out)


def figure(bands,dest):
    tab=bands[(bands.target=='m') & bands.model.isin(['M4w','M0']) & bands.label.str.startswith('N40')]
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.55),sharey=True)
    fig.subplots_adjust(left=.085,right=.97,top=.70,bottom=.245,wspace=.10)
    ink='#183446'
    fig.text(.055,.907,'У стенки модель с трением всё ещё движется слишком быстро',
             weight='bold',color=ink,fontsize=16)
    fig.text(.055,.828,'N = 40    /    PWM 20    /    средняя скорость двух хиральностей по ходу движения, см/с',
             color='#415963',fontsize=12)
    for i,ax in enumerate(axes):
        z=tab[tab.label.str.endswith(str(40+i))]
        y=z.observed.unique().item()
        ax.set(title=f'Арена {40+i} см', xlim=(-.48,2.49),ylim=(0,.56),xticks=[0,1,2],xticklabels=list('ABC'))
        ax.spines[['left','right','top']].set_visible(False)
        ax.spines['bottom'].set_color('#aab7bf')
        ax.tick_params(length=0,pad=6,colors=ink,labelsize=11)
        ax.grid(axis='y',color='#e4eaed')
        ax.axhline(y,color='#aa431b',linestyle='--',linewidth=1.6)
        ax.text(-.43,y-.008,'Опыт  '+f'{y:.3f}'.replace('.',','),ha='left',va='top',color='#aa431b',fontsize=11)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.1f}'.replace('.',',')))
        for model,x0,c,m in [('M0',-.085,'#728598','s'),('M4w',.085,'#006b69','o')]:
            t=z[z.model==model].sort_values('split')
            ax.errorbar(np.arange(3)+x0,t['median'],yerr=[t['median']-t.lo,t.hi-t['median']],
                        color=c,lw=2,fmt=m,label=model,ms=7,capsize=4)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.05,.045),
               frameon=False,ncol=2,fontsize=11)
    fig.text(.32,.08,'Точки — медианы 50 реализаций. Отрезки — квантили 5% и 95%.',color=ink,fontsize=11)
    fig.savefig(dest,dpi=165)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    save(sensitivity(),a.folder/'limit41.csv')
    figure(pd.read_csv(a.folder/'bands20.csv'),a.folder/'wall20.png')
