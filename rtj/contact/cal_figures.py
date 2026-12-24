"""Render the internal training diagnostic from the numerical reference tables."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


def render(folder, out):
    losses = pd.read_csv(folder/'losses.csv')
    r = pd.read_csv(folder/'rotation_selected.csv')
    colors = ['#006997','#a74820','#36794b']
    plt.rcParams.update({'font.size':11,'axes.spines.right':False,
        'axes.spines.top':False, 'axes.spines.left':False, 'axes.edgecolor':'#ccd3d9',
        'axes.titlelocation':'left','font.family':'DejaVu Sans','text.color':'#152b3a',
        'axes.labelcolor':'#223544','xtick.color':'#324953','ytick.color':'#324953'})
    fig = plt.figure(figsize=(12.7,7.15))
    fig.text(.055,.939,'Что даёт трение у стенки на малых группах',fontsize=20,weight='bold')
    fig.text(.055,.883,'PWM 20    /    N = 2–10    /    50 реализаций на запись и точку сетки    /    только обучение',
             fontsize=12,color='#435d6b')
    grid = fig.add_gridspec(1,2,left=.09,right=.965,top=.75,bottom=.235,wspace=.31)
    ax, bx = [fig.add_subplot(g) for g in grid]
    ax.set_title('Изменение потери у M4w относительно M0',pad=19,fontsize=13,weight='bold')
    ax.axhline(0,color='#586771',linewidth=1,zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e0e6ea')
    for split,color,marker in zip('ABC',colors,'os^'):
        x = losses[(losses.model=='M4w')&(losses.split==split)]
        gain = 100*(x.loss/x.loss_m0-1)
        ax.plot(np.arange(len(x)),gain,color=color,marker=marker,ms=5,lw=1.6,label=split)
        idx = int(np.flatnonzero(x.selected)[0])
        ax.scatter(idx,gain.iloc[idx],color='none',edgecolors=color,s=150,lw=1.5,zorder=10)
    ax.set_xticks(range(len(x)),['0','0,02','0,05','0,1','0,2','0,5','1'])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}%'.replace('.',',')))
    ax.set_ylim(bottom=-17)
    ax.set_xlabel('Доля гашения скольжения за подшаг, μ',labelpad=10)
    ax.legend(loc='upper left',ncol=3,frameon=False,handlelength=1.5,columnspacing=1.3)
    bx.set_title('Вращение в контакте у выбранной M4w',pad=19,fontsize=13,weight='bold')
    bx.axvspan(.9,1.1,color='#e0f0ea')
    bx.axvline(1,color='#6d7f85',lw=1,ls='--')
    labels = []
    for i,(split,color) in enumerate(zip('ABC',colors)):
        for j,front in enumerate(['same','other']):
            row=r[(r.model=='M4w')&(r.split==split)&(r.front==front)].iloc[0]
            y=6-i*2.35-j*.85
            bx.plot([row.lo,row.hi],[y,y],color=color,lw=1.7)
            bx.plot(row['median'],y,'o' if not j else 's',mfc=color if not j else 'white',
                    mec=color,mew=1.8,ms=6.5)
            labels.append((y,split+'   '+('свой' if not j else 'другой')))
    bx.set_yticks(*zip(*labels))
    bx.tick_params(axis='y',length=0,pad=6)
    bx.set_xticks([.7,.8,.9,1.,1.1,1.2])
    bx.set_xlim(.695,1.23)
    bx.set_ylim(-.35,6.8)
    bx.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.1f}'.replace('.',',')))
    bx.set_xlabel('Отношение к свободному вращению, $r_\\omega$',labelpad=10)
    fig.text(.055,.089,'Слева ниже нуля — улучшение. Кружками отмечены минимумы. Справа точки показывают медианы, отрезки — квантили 5% и 95%.',fontsize=10.4)
    fig.text(.055,.049,'Зелёная полоса задаёт допуск для медианы. А, B и C оставляют вне обучения соответственно серии 3, 2 и 1.',fontsize=10.4)
    fig.savefig(out,dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    render(args.folder,args.out)
