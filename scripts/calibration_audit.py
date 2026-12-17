"""Post-hoc open-play calibration audit. No fitting or model selection."""
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from project_paths import ROOT
R = ROOT / 'results'
D = ROOT / 'data/derived'
MODELS = ['StatsBomb', 'XGBoost B', 'Forest B', 'Logistic D']
EDGES = np.array([0,5,10,20,30,40,50,60,70,80,90,100])
N = 50000


def check_logistic(p):
    spec = json.loads((R/'heldout-plan.json').read_text())['Logistic D']
    pipeline = joblib.load(D/'final-models/Logistic-D.joblib')
    lr = pipeline[-1]
    assert lr.fit_intercept and lr.solver == 'liblinear' and lr.l1_ratio == 1
    rows = pd.read_csv(D/'shot-features-v1.csv.gz').merge(pd.read_csv(R/'match-split.csv'))
    rows = rows[rows.shot_type == 'Open Play'].dropna(subset=spec['columns']).copy()
    rows['probability'] = pipeline.predict_proba(rows[spec['columns']])[:,1]
    test = rows[rows.partition == 'test'].set_index('shot_id').loc[p.index.get_level_values('shot_id')]
    assert len(test) == 15236 and np.allclose(test.probability,p['Logistic D'],atol=1e-12,rtol=0)
    assert np.array_equal(test.is_goal,p.index.get_level_values('is_goal'))
    dev = rows[rows.partition == 'development']
    oof = pd.read_csv(R/'combined-predictions.csv.gz').query("model=='logistic' and experiment=='D'")
    assert len(dev)==len(oof)==86549 and set(dev.shot_id)==set(oof.shot_id)
    def stats(name,frame):
        return dict(sample=name, shots=len(frame), goals=frame.is_goal.sum(),
                    xg=frame.probability.sum(), error=(frame.probability-frame.is_goal).sum())
    output = [stats('development fit',dev),stats('holdout',test)]
    output.extend(stats(f'validation {int(k)}',f) for k,f in oof.groupby('validation_fold'))
    print('intercept',lr.intercept_, '1/C',1/lr.C)
    print(pd.DataFrame(output))
    pd.DataFrame(output).to_csv(R/'logistic-totals.csv',index=False)


def audit():
    raw = pd.read_csv(R/'heldout-predictions.csv.gz')
    p = raw[raw.shot_type=='Open Play'].pivot(index=['match_id','shot_id','is_goal'],
                                                columns='model',values='p')[MODELS]
    assert p.notna().all().all()
    check_logistic(p)
    y = p.index.get_level_values('is_goal').to_numpy()
    mid = p.index.get_level_values('match_id')
    assert mid.nunique()==635
    records, errors = [], []
    for name in MODELS:
        prob = p[name].to_numpy()
        # Include every contiguous span of the original bins to allow for post-hoc pooling.
        for i,left in enumerate(EDGES[:-1]):
            for right in EDGES[i+1:]:
                mask = (prob>=left/100)&((prob<right/100)|(right==100))
                err = np.where(mask,prob-y,0)
                errors.append(pd.Series(err).groupby(mid).sum().values)
                records.append(dict(model=name,start=left,end=right,shots=mask.sum(),
                                    goals=y[mask].sum(),xg=prob[mask].sum(),error=err.sum()))
    tab = pd.DataFrame(records)
    matrix = np.asarray(errors).T
    rng = np.random.default_rng(522)
    draws = np.empty((N,len(tab)))
    for i in range(0,N,1000):
        w = rng.multinomial(635,np.full(635,1/635),size=1000)
        draws[i:i+1000] = w @ matrix
    se = draws.std(axis=0)
    assert np.all(se>0)
    cutoff = np.quantile(np.max(np.abs((draws-tab.error.values)/se),axis=1),.95)
    tab['low'],tab['high'] = np.quantile(draws,[.025,.975],axis=0)
    tab['joint_low'],tab['joint_high'] = tab.error-cutoff*se,tab.error+cutoff*se
    tab.to_csv(R/'calibration-gaps.csv',index=False)
    show = tab.query('(start==0 and end==100) or (start==10 and end==30)')
    print(show.round(3).to_string(index=False))
    print('joint exclusions',len(tab.query('joint_low>0 or joint_high<0')))
    totals = draws[:,tab.index[(tab.start==0)&(tab.end==100)]]
    print('correlations',np.corrcoef(totals.T).round(3))
    observed = abs((p['Logistic D'] - y).sum())
    print('logistic within observed gap', (abs(totals[:,-1])<=observed).mean())
    print('logistic median abs',np.median(abs(totals[:,-1])))
    print(tab[(tab.model=='Logistic D') & (tab.end==tab.start.map(dict(zip(EDGES,EDGES[1:]))))].round(2).to_string(index=False))
    from figure_style import export
    fig,axs = plt.subplots(1,2,figsize=(12,4.8))
    for ax,(start,end) in zip(axs,[(0,100),(10,30)]):
        t = show[(show.start==start)&(show.end==end)]
        ax.axvline(0,color='#58636a',ls='--')
        ax.hlines(t.model,t.joint_low,t.joint_high,color='#adbfcd',lw=2,label='Simultaneous 95%')
        ax.hlines(t.model,t.low,t.high,color='#23618c',lw=5,label='Individual 95%')
        ax.scatter(t.error,t.model,color='#102f40',zorder=3)
        ax.set_title('All open-play shots' if start==0 else 'Each model’s 10–30% shots',loc='left',weight='bold')
        ax.set_xlabel('Predicted goals minus actual goals')
        ax.invert_yaxis()
        ax.margins(y=.18)
        ax.spines[['top','right']].set_visible(False)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
    export(fig,'calibration-gaps')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        audit()
