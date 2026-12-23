"""Replot observed P4 and the two grid nodes nearest the wall. No simulations."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from .particle_plots import _fig, _comma, INK, MUTED, GRID, BLUE, ORANGE, GREEN
from matplotlib.ticker import FuncFormatter


def plot(out):
    table = pd.read_csv(out/'stage3_observations.csv')
    fig = _fig('Группы и движение у стенки', 'Вверху — доля роботов в группах от трёх. Внизу — поток в двух ближайших к стенке узлах по каждой хиральности.', 9.6)
    colors = [BLUE, ORANGE, GREEN, '#803872', '#252e39']
    labels = ['Серия 1', 'Серия 2', 'Серия 3', '40 роботов, арена 40 см', '40 роботов, арена 41 см']
    markers = ['o','s','^','D','P']
    handles = [Line2D([],[],color=c,marker=m,ls='',ms=7,label=s)
               for s,c,m in zip(labels,colors,markers)]
    fig.legend(handles=handles,frameon=False,bbox_to_anchor=(.064,.895),loc='upper left',
               labelcolor=INK, fontsize=11, ncol=5,handletextpad=.45,columnspacing=1.6)
    grid = fig.add_gridspec(2,2,left=.078,right=.965,top=.794,bottom=.158,wspace=.18,hspace=.46)
    axes = [fig.add_subplot(grid[0,:]),fig.add_subplot(grid[1,0]),fig.add_subplot(grid[1,1])]
    for k,ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color(GRID)
        ax.grid(axis='y',color=GRID,linewidth=.7)
        ax.tick_params(labelsize=10.2,colors=MUTED,length=3)
        ax.yaxis.set_major_formatter(FuncFormatter(_comma))
        ax.axhline(0,color=MUTED,lw=.9)
        ax.set_title(['Доля в группах, %','По часовой стрелке, роботов/с','Против часовой стрелки, роботов/с'][k],
                     loc='left',color=INK,fontsize=12,weight='bold',pad=8)
        if k:
            ax.set_xlim(15.1,35.65)
            ax.set_xticks([16,18,20,22,24,26,28,30,34],['16','18','20','22','24','26','28','30','40'])
            ax.set_ylim(-3.3,1.2) if k==1 else ax.set_ylim(-1.2,3.3)
            ax.axvspan(32,35.7,color='#eef3f6',zorder=-1)
            part = table[table.spin==['','cw','ccw'][k]]
        else:
            ax.set_xlim(.2,35.8)
            ax.set_xticks([1,5,10,15,20,25,30,34],['1','5','10','15','20','25','30','40'])
            ax.set_ylim(-2,85)
            ax.axvspan(32,35.85,color='#eef3f6',zorder=-1)
            part = table[table.spin=='both']
        for s,(color,mark) in enumerate(zip(colors,markers),1):
            sel = part[part.series==s].copy()
            sel['index'] = sel.groupby('N').gap_cm.rank(method='first').fillna(1)
            for key,rows in sel.groupby('index'):
                x = rows.N.to_numpy()+.13*(s-2) if s<4 else np.full(len(rows),33.4+1.2*(s-4))
                val = rows.value.to_numpy()*(1 if k else 100)
                if k and s>3:
                    x += .22*(2*key-3)
                err = np.array([rows.value-rows.obs_lo,rows.obs_hi-rows.value])*(1 if k else 100)
                ax.errorbar(x,val,yerr=err,fmt=mark,ms=4.8 if s<4 else 6.8,color=color,
                            markerfacecolor='white' if key==2 else color,elinewidth=.8,
                            ls='-' if (not k or key==1) else ':',lw=.9,capsize=1.7)
            if s>=4 and not k:
                ax.text(x[0],val[0]-11,('%0.1f' % val[0]).replace('.',',')+'%',ha='center',
                        color=color,fontsize=10,weight='bold')
    fig.text(.51,.105,'Число роботов, N',color=INK,ha='center',fontsize=11.5)
    fig.text(.075,.062,'Закрашенные маркеры снизу — ближайший к стенке узел, пустые — второй. Положительное направление потока — против часовой стрелки.',
             color=MUTED,fontsize=10.4)
    fig.text(.075,.026,'Единица повтора — серия (n = 3). Справа при N = 40 по одной отдельной записи на арену. Отрезки — 95%-е интервалы по блокам 5 с.',
             color=MUTED,fontsize=10.4)
    (out/'figures').mkdir(exist_ok=True)
    fig.savefig(out/'figures/observations.png',dpi=165)


if __name__ == '__main__':
    plot(Path('runs/collective/stage2_review'))
