import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def draw(out, best, acc, h, z, y):
    with (out / 'history.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for phase in dict.fromkeys(r['phase'] for r in rows):
        part = [r for r in rows if r['phase'] == phase]
        for ax, keys in zip(axes, [('loss','ce'), ('supcon','ntxent'), ('val_acc',)]):
            for key in keys:
                values = [float(r[key]) for r in part if r[key]]
                if any(values):
                    ax.plot(range(1,len(values)+1), values, '.-', label=phase+' '+key)
    for ax, title in zip(axes, ['Objective / CE','Contrastive losses','Validation accuracy (%)']):
        ax.set(title=title, xlabel='Epoch within phase')
        if ax.lines:
            ax.legend()
        else:
            ax.text(.5,.5,'Not used', ha='center')
    fig.tight_layout()
    fig.savefig(out / 'curves.png', dpi=140)
    plt.close(fig)
    features = [('Backbone h',h)]
    if out.name not in ('baseline','limited'):
        features.append(('Projection z',z))
    fig, axs = plt.subplots(1,len(features),figsize=(6*len(features),5),squeeze=False)
    for ax,(name,x) in zip(axs[0],features):
        xy = PCA(2, svd_solver='full').fit_transform(x)
        dots = ax.scatter(*xy.T, c=y, cmap='tab10', vmin=-.5,vmax=9.5,s=7,alpha=.75)
        ax.set_title(out.name+' | '+name+' | PCA')
        fig.colorbar(dots,ax=ax,ticks=range(10))
    fig.tight_layout()
    fig.savefig(out / 'embedding.png',dpi=140)
    plt.close(fig)
    (out / 'metrics.json').write_text(json.dumps(dict(val=best,test=acc),indent=2))


def compare(root, modes):
    scores = {m:json.loads((root/m/'metrics.json').read_text()) for m in modes}
    with (root/'comparison.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['mode','best_val_pct','test_pct','delta_baseline_pp','delta_limited_pp'])
        for m,s in scores.items():
            w.writerow([m,round(s['val'],3),round(s['test'],3)] +
                       [round(s['test']-scores[b]['test'],3) if b in scores else ''
                        for b in ['baseline','limited']])
    fig,ax = plt.subplots(figsize=(8,4))
    bars = ax.bar(list(scores),[s['test'] for s in scores.values()],color='#21747d')
    ax.bar_label(bars,fmt='%.2f')
    ax.set(ylim=(0,110),ylabel='Test accuracy (%)')
    fig.tight_layout()
    fig.savefig(root/'comparison.png',dpi=150)
    plt.close(fig)
