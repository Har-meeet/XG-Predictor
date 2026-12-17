"""Illustrate the feature extractor using a synthetic freeze frame."""
import json
import math
from matplotlib.patches import Circle, Polygon
import matplotlib.pyplot as plt
from figure_style import export, OUT
from prepare_shot_data import DISK_RADIUS, POSTS, GOAL_X, goal_angle, disk_interval, positioning


def draw():
    shot = (106,37)
    players = [('Defender',109,37.4),('Defender',114,38.55),
               ('Teammate',115,41.0),('Goalkeeper',118,40.9)]
    palette = {'Defender':'#b74e20','Teammate':'#1a6ea0','Goalkeeper':'#158066'}
    raw = [dict(location=[x,y],teammate=k=='Teammate',position={'name':k}) for k,x,y in players]
    values = positioning(shot,raw)
    example = dict(synthetic=True,shot=shot,players=raw,radius=DISK_RADIUS,features=values)
    (OUT/'coverage-example.json').write_text(json.dumps(example,indent=2)+'\n')
    fig,(ax,bars) = plt.subplots(1,2,figsize=(13,5),gridspec_kw={'width_ratios':[1.65,1]})
    bounds = [goal_angle(shot,y) for y in POSTS]
    ax.fill([shot[0],120,120],[shot[1],*POSTS],color='#eef3f7')
    for y in POSTS:
        ax.plot([shot[0],120],[shot[1],y],color='#546a7e',lw=1.3)
    ax.plot([120,120],POSTS,color='#223749',lw=4)
    for k,x,y in players:
        color = palette[k]
        for lo,hi in disk_interval(shot,(x,y),*bounds):
            project = lambda a: shot[1]+(GOAL_X-shot[0])*math.tan(a)
            ax.add_patch(Polygon([shot,(120,project(lo)),(120,project(hi))],
                                 color=color,alpha=.23))
        ax.add_patch(Circle((x,y),DISK_RADIUS,color=color,zorder=4))
    ax.scatter(*shot,color='#223749',s=80,label='Shooter',zorder=5)
    for k,c in palette.items():
        ax.scatter([],[],color=c,label=k,s=80)
    ax.scatter([120,120],POSTS,facecolor='white',edgecolor='#223749',s=55,zorder=5)
    ax.set_aspect('equal')
    ax.set(xlim=(105,121),ylim=(35.5,44.5),xlabel='Pitch x',ylabel='Pitch y')
    ax.set_title('Synthetic shot and projected coverage',loc='left')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,1),ncol=4)
    keys = ['defenders','teammates','goalkeeper','all']
    for i,(key,color) in enumerate(zip(keys,[*palette.values(),'#223749'])):
        value = values[f'coverage_{key}_whole']*100
        bars.barh(i,value,color=color,height=.53)
        bars.text(value+1,i,f'{value:.1f}%',va='center')
    bars.set_yticks(range(4),['Defenders','Teammate','Goalkeeper','Union'])
    bars.invert_yaxis()
    bars.set_xlim(0,60)
    bars.set_xlabel('Share of shooting angle (%)')
    bars.set_title('Overlaps counted once',loc='left')
    export(fig,'coverage-example')


if __name__=='__main__':
    draw()
