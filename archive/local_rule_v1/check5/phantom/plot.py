"""Diagnostic graph for the fixed-point experiment."""
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def ru(x,k=2):
    return f'{x:.{k}f}'.replace('.',',').replace('-','−')


def draw(out):
    data=pd.read_csv(out/'comparison.csv').query("scope=='pooled'")
    ink,muted,grid,teal,orange,blue='#112D42','#466277','#cfdae1','#007562','#BA4B12','#0B679B'
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'font.size':11})
    f=plt.figure(figsize=(13,8.15))
    def txt(x,y,text,size=11,color=ink,bold=False,align='left'):
        f.text(x,y,text,fontsize=size,ha=align,va='center',color=color,
               weight='bold' if bold else 'normal',linespacing=1.35)
    def rule(y):
        f.add_artist(Line2D([.042,.957],[y,y],transform=f.transFigure,lw=.9,color=grid))
    txt(.042,.94,'Проверка 5. Отклик на неподвижную точку',23,ink,True)
    txt(.043,.883,'Три серии, группы из 2–5 роботов. Порог для каждой группы пар равен четверти её среднего радиального отклика.',12,muted)
    rule(.841)
    txt(.043,.795,'Верхняя 95%-я граница среднего отклика в контроле, см/с',15,ink,True)
    for x,clr,mark,name in [(.048,teal,'o','Отбор по расстоянию в момент t'),(.36,orange,'s','Отбор на всём окне ±0,20 с'),(.709,ink,'|','Четверть реального отклика')]:
        f.add_artist(Line2D([x],[.74],marker=mark,color=clr,ms=8 if mark!='|' else 13,
                     markeredgewidth=2,transform=f.transFigure))
        txt(x+.015,.74,name,10.5,clr,True)
    for i,chi in enumerate([1,-1]):
        anchor=.054+.472*i
        ax=f.add_axes([anchor+.107,.462,.302,.172])
        ax.set_xlim(-.044,.435)
        ax.set_ylim(-.6,1.6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_yticks([1,0],['Все 42 записи','33 записи'])
        ax.set_xticks(np.arange(5)/10,['0','0,1','0,2','0,3','0,4'])
        ax.tick_params(length=0,pad=6,colors=muted)
        ax.grid(axis='x',color=grid,lw=.75)
        txt(anchor,.677,'Одинаковое вращение' if chi==1 else 'Разное вращение',13,ink,True)
        for y,subset in [(1,'all'),(0,'direct')]:
            view=data[(data.chi==chi)&(data['sample']==subset)].set_index('test')
            v,w=view.loc['base','upper95'],view.loc['no_overlap','upper95']
            limit=view.loc['base','limit']
            ax.plot([v,w],[y,y],lw=1.6,c=grid)
            ax.vlines(limit,y-.16,y+.16,color=ink,lw=2.1)
            for x,col,mark,dy in [(v,teal,'o',.25),(w,orange,'s',.25),(limit,ink,'|',-.32)]:
                if mark!='|':
                    ax.plot(x,y,marker=mark,ms=7,color=col)
                ax.text(x,y+dy,ru(x,3),color=col,ha='center',va='center',fontsize=10,weight='bold')
    rule(.388)
    txt(.043,.338,'Как условие на расстояние меняет контроль',15,ink,True)
    txt(.043,.288,'В момент t расстояние до точки лежит в диапазоне от 0,99 до 1,10 D. Других роботов ближе 1,5 D к точке и к наблюдаемому\nроботу нет на всём окне. В обоих вариантах D — диаметр робота, 4,87 см.',10.6,muted)
    txt(.043,.2,'В первом варианте расстояние до точки проверяется только в момент t. Во втором добавлено требование\nне подходить к точке ближе 0,99 D до и после t. Такой отбор зависит от будущего движения робота.',11.2,ink)
    rule(.136)
    txt(.043,.087,'Одна запись соответствует одному роботу на одной стадии. Во второй выборке исключены 9 записей с менее чем 100 свободными моментами.\nГраницы оценены по 10 000 повторным выборкам целых стадий внутри серий. Результат диагностический.',10,muted)
    f.savefig(out/'RTJ_fixed_points.png',dpi=165)
    plt.close(f)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    draw(p.parse_args().out)
