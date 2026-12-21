"""Illustrate a real frame and the paired calibration sensitivity of RTJ check 5."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Arc
from matplotlib.lines import Line2D
from rtj.rule import config


def num(x,prec=2):
    return f'{x:.{prec}f}'.replace('.',',').replace('-','−')


def draw(folder,out):
    d=pd.read_csv(out/'own_sensitivity.csv').query("series=='all' and component=='radial'")
    track=config.load_track(folder,1,4)
    i,j=[list(track['robot_ids']).index(rid) for rid in (55,77)]
    t=1751
    s=t+10*config.FPS
    p=track['positions']
    vectors=np.array([p[t,j]-p[t,i],p[s,j]-p[t,i]])
    angles=np.arctan2(vectors[:,1],vectors[:,0])
    rot=np.pi/2-angles.mean()
    c,b=np.cos(rot),np.sin(rot)
    xy=vectors@np.array([[c,b],[-b,c]])
    angle=np.rad2deg(angles[1]-angles[0])
    radius=config.D/2
    ink,grey,rule,blue,orange,teal='#142E42','#486477','#D5E0E6','#12639B','#BB5011','#02776A'
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'font.size':11})
    f=plt.figure(figsize=(13,7.55),facecolor='white')
    def lab(x,y,txt,size=11,clr=ink,bold=False,align='left'):
        f.text(x,y,txt,ha=align,va='center',color=clr,fontsize=size,weight='bold' if bold else 'normal',linespacing=1.42)
    def line(x1,x2,y1,y2):
        f.add_artist(Line2D([x1,x2],[y1,y2],transform=f.transFigure,lw=.85,color=rule))
    lab(.045,.94,'Проверка 5. Что остаётся после сдвига на 10 секунд',23,ink,True)
    lab(.046,.876,'Движение наблюдаемого робота берём в исходный момент. Положение соседа берём из другого момента той же записи.',12,grey)
    line(.045,.956,.831,.831)
    line(.424,.424,.195,.803)
    lab(.045,.778,'Как меняется направление на соседа',13,ink,True)
    lab(.045,.727,'Серия 1, четыре робота. Показана одна пара.',10.5,grey)
    ax=f.add_axes([.047,.236,.355,.45])
    ax.set_aspect('equal')
    ax.set(xlim=(-6.55,6.55),ylim=(-2.7,8.35))
    ax.axis('off')
    ax.add_patch(Circle((0,0),radius,fc='#ECF2F4',ec=ink,lw=1.5))
    ax.add_patch(Circle(xy[0],radius,fc='#DBEAF5',ec=blue,lw=1.7))
    ax.add_patch(Circle(xy[1],radius,fc='none',ec=orange,lw=1.9,ls=(0,(4,2.4))))
    for z,col,sign,txt,sty in [(xy[0],blue,1,'№ 77\n35,02 с','-'),(xy[1],orange,-1,'№ 77\n45,02 с','--')]:
        ax.plot([0,z[0]],[0,z[1]],c=col,lw=1.8,ls=sty)
        ax.plot(*z,'o',color=col,ms=6)
        ax.plot([z[0],sign*3.55],[z[1],z[1]],c=col,lw=1)
        ax.text(sign*3.79,z[1],txt,color=col,ha='left' if sign==1 else 'right',va='center',fontsize=11,weight='bold',linespacing=1.4)
    ax.add_patch(Arc((0,0),3.7,3.7,theta1=90-angle/2,theta2=90+angle/2,color=ink,lw=1.3))
    ax.annotate(num(angle,1)+'°',(0,1.85),xytext=(2.65,1.5),arrowprops={'arrowstyle':'-','color':grey},fontsize=11,weight='bold',color=ink)
    ax.plot(0,0,'o',color=ink,ms=6)
    ax.text(0,-1,'№ 55\n35,02 с',ha='center',va='center',color=ink,weight='bold',linespacing=1.4)
    lab(.227,.207,'Положение № 77 показано дважды.',10.8,grey,False,'center')
    lab(.456,.778,'Радиальный отклик, см/с',13,ink,True)
    lab(.456,.728,'Три серии, группы из 2–5 роботов. Показаны 95%-е интервалы.',10.5,grey)
    for x,col,mark,txt in [(.461,blue,'o','Исходная калибровка'),(.693,teal,'s','Свои коэффициенты из прошлой записи*')]:
        f.add_artist(Line2D([x],[.665],marker=mark,color=col,ms=6,transform=f.transFigure))
        lab(x+.014,.665,txt,9.3,col,True)
    ax=f.add_axes([.632,.263,.304,.355])
    ax.set(xlim=(-.13,1.5),ylim=(-.54,4.33))
    ax.set_xticks([0,.5,1,1.5],['0','0,5','1,0','1,5'])
    ax.tick_params(axis='x',labelsize=10,length=0,labelcolor=grey,pad=8)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color=rule,lw=.8)
    ax.axvline(0,color=grey,lw=1)
    ax.axhline(1.86,color=rule,lw=.85)
    def yy(y):
        return .263+(y+.54)/(4.33+.54)*.355
    for ch,y,head in [(1,3.35,'Одинаковое вращение'),(-1,.74,'Разное вращение')]:
        lab(.456,yy(y+.68),head,11,ink,True)
        for key,diff,txt in [('real',0,'Реальные встречи'),('shifted',-.96,'Сдвиг на 10 с')]:
            row=d[(d.chi==ch)&(d.selection==key)].iloc[0]
            lab(.456,yy(y+diff),txt,10.5,grey)
            for tag,offset,col,marker in [('original',.18,blue,'o'),('prior',-.18,teal,'s')]:
                value=row[tag];lo=row[tag+'_lo'];hi=row[tag+'_hi']
                pos=y+diff+offset
                ax.plot([lo,hi],[pos,pos],lw=1.7,c=col)
                ax.plot(value,pos,marker=marker,color=col,ms=6)
                ax.text(hi+.045,pos,num(value),ha='left',va='center',fontsize=10,color=col,weight='bold')
    line(.045,.956,.164,.164)
    lab(.045,.113,'* При нехватке данных для 8 из 9 оценок удалось взять коэффициенты того же робота из более ранней стадии этой серии.',10.5,grey)
    lab(.045,.062,'Обе калибровки проверены на одних и тех же встречах. Дополнительный расчёт показывает чувствительность результата к выбору модели.',10.5,grey)
    f.savefig(out/'RTJ_check5.png',dpi=166)
    plt.close(f)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    opts=parser.parse_args()
    draw(opts.run,opts.out)
