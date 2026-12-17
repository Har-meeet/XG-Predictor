"""Shared Matplotlib exports for the report."""
import matplotlib.pyplot as plt

from project_paths import RESULTS as OUT
plt.rcParams.update({'font.size':12,'axes.titlesize':14,'axes.titleweight':'bold',
                     'axes.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,
                     'legend.frameon':False,'legend.fontsize':11,'xtick.labelsize':11,
                     'ytick.labelsize':11,'axes.titlepad':10,'axes.labelpad':7,
                     'axes.formatter.useoffset':False,'svg.fonttype':'path'})


def export(fig,name,layout=True):
    if layout:
        fig.tight_layout(pad=1.4,h_pad=2,w_pad=2)
    for ext in ('png','svg'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=220,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
