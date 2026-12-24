"""Plot forecasts and measurements from the frozen stage 2 band table."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import pandas as pd

INK = '#172d3a'
COLORS = {'M0':'#006e79','M4':'#6756af','M4w':'#c35520'}
ARENAS = ('N30_PWM10_D41','N40_PWM10_D40','N40_PWM10_D41')
TITLES = (('m','Средняя скорость m'), ('U_ccw','Скорость ccw'), ('C','Контраст C'))
NAMES = ('30 роботов\n41 см', '40 роботов\n40 см', '40 роботов\n41 см')


def plot(bands,output):
    frame = pd.read_csv(bands).set_index(['label','split','model','target'])
    mpl.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,
                         'xtick.color':INK, 'ytick.color':INK, 'font.size':12})
    fig,axes = plt.subplots(1,3,figsize=(12,7.3))
    fig.subplots_adjust(left=.152,right=.985,wspace=.115,bottom=.115,top=.81)
    fmt = FuncFormatter(lambda x, _: f'{x:.1f}'.replace('.',',').replace('-','−'))
    for col,(ax,(target,title)) in enumerate(zip(axes,TITLES)):
        ax.set_title(title,fontsize=14,pad=13,loc='left',weight='medium')
        ax.set_ylim(10.15,-.75)
        ax.axvline(0,color='#9babb0',lw=1,ls=':')
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.6,color='#dae3e5')
        ax.tick_params(length=0,pad=7,labelsize=11)
        ax.xaxis.set_major_formatter(fmt)
        ax.set_xlabel('см/с',color='#476472',fontsize=11,labelpad=6)
        for side in ax.spines.values():
            side.set_visible(False)
        for r,(label,name) in enumerate(zip(ARENAS,NAMES)):
            y = r*3.65
            obs = frame.loc[(label,'A','M0',target),'observed']
            ax.vlines(obs,y-.45,y+2.45,color=INK,lw=2.3,zorder=3)
            if col == 0:
                ax.text(-.22,y+1,name,va='center',ha='right',
                        transform=ax.get_yaxis_transform(),fontsize=11)
            if r:
                ax.axhline(y-.825,color='#c4d2d7',lw=.8)
            for s,split in enumerate('ABC'):
                for (model,color),dy in zip(COLORS.items(),(-.245,0,.245)):
                    if model == 'M4' and split != 'B':
                        continue
                    item = frame.loc[(label,split,model,target)]
                    assert item.enough and item.observed == obs
                    level = y+s+dy
                    ax.plot([item.lo,item.hi],[level,level],color=color,lw=2.6,
                            solid_capstyle='round',zorder=4)
                    ax.scatter(item['median'],level,c=color,s=35,edgecolors='white',lw=.65,zorder=5)
        ax.set_yticks([i*3.65+j for i in range(3) for j in range(3)],
                      list('ABC')*3 if col == 0 else ['']*9)
        ax.margins(x=.065)
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(.2))
    handles=[Line2D([],[],color=INK,marker='|',markersize=16,lw=0,markeredgewidth=2.2,label='Опыт')]
    handles.extend(Line2D([],[],color=c,marker='o',lw=2.5,label=k if k!='M4' else 'M4 в B') for k,c in COLORS.items())
    fig.legend(handles=handles,ncol=4,loc='upper left',bbox_to_anchor=(.08,1),
               frameon=False,handlelength=2.2,columnspacing=1.15)
    fig.text(.985,.965,'Медиана и полоса 5–95% по 50 реализациям',
             fontsize=11,ha='right',va='center',color='#476472')
    fig.savefig(output,dpi=190,bbox_inches='tight',pad_inches=.2,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bands',type=Path)
    parser.add_argument('output',type=Path)
    opts = parser.parse_args()
    plot(opts.bands,opts.output)
