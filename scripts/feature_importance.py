"""Paired permutation importance for frozen open-play models. No refitting."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

from project_paths import ROOT
R = ROOT / 'results'
D = ROOT / 'data/derived'
MODELS = {'XGBoost B':'XGBoost-B', 'Forest B':'Forest-B'}
SEED, REPEATS, BOOT = 522, 20, 5000


def run():
    plan = json.loads((R/'heldout-plan.json').read_text())
    cols = plan['XGBoost B']['columns']
    assert cols == plan['Forest B']['columns'] and len(cols)==10
    labels = ['Shot distance','Shot angle','Body part','Technique','Nearest defender',
              'Keeper depth','Defender coverage','Teammate coverage','Keeper coverage','Combined coverage']
    groups = {'Shot geometry':cols[:2], 'Body part + technique':cols[2:4],
              'All positioning':cols[4:], 'All coverage':cols[6:],
              **{label:[c] for label,c in zip(labels,cols)}}
    pred = pd.read_csv(R/'heldout-predictions.csv.gz')
    pred = pred[(pred.shot_type=='Open Play') & pred.model.isin(MODELS)]
    saved = pred.pivot(index=['shot_id','match_id','is_goal'],columns='model',values='p').reset_index()
    data = pd.read_csv(D/'shot-features-v1.csv.gz')
    data = saved.merge(data,on=['shot_id','match_id','is_goal'],validate='one_to_one')
    matches, codes = np.unique(data.match_id,return_inverse=True)
    assert len(data)==15236 and len(matches)==635 and (data.shot_type=='Open Play').all()
    assert set(matches)==set(pd.read_csv(R/'match-split.csv').query("partition=='test'").match_id)
    rng = np.random.default_rng(SEED)
    perms = np.stack([rng.permutation(len(data)) for _ in range(REPEATS)])
    weights = rng.multinomial(len(matches),np.full(len(matches),1/len(matches)),size=BOOT)
    counts = weights @ np.bincount(codes)
    scores, details, match_rows = [], [], []
    y = data.is_goal.to_numpy()
    for model,file in MODELS.items():
        pipe = joblib.load(D/'final-models'/f'{file}.joblib')
        clf = pipe[-1]
        clf.set_params(n_jobs=4)
        x = pipe[0].transform(data[cols])
        names = pipe[0].get_feature_names_out()
        original = clf.predict_proba(x)[:,1]
        np.testing.assert_allclose(original,data[model],atol=1e-7,rtol=0)
        loss = (original-y)**2
        for group,features in groups.items():
            idx = [i for i,n in enumerate(names) if any(n=='scale__'+c or
                   n.startswith('encode__'+c+'_') for c in features)]
            assert len(idx)>=len(features)
            diffs = []
            for offset in range(0,REPEATS,5):
                batch = np.tile(x,(5,1))
                batch[:,idx] = x[perms[offset:offset+5].ravel()][:,idx]
                p = clf.predict_proba(batch)[:,1].reshape(5,-1)
                diffs.extend((p-y)**2-loss)
            delta = np.array(diffs)
            per_match = np.bincount(codes,weights=delta.mean(axis=0))
            draws = weights @ per_match / counts
            low,high = np.quantile(draws,[.025,.975])
            key = dict(model=model,feature=group)
            scores.append(dict(**key,kind='group' if len(features)>1 else 'individual',
                               baseline=loss.mean(),permuted=loss.mean()+delta.mean(),
                               increase=delta.mean(),low=low,high=high,shuffle_sd=delta.mean(axis=1).std(ddof=1)))
            details.extend(dict(**key,repeat=i,increase=v) for i,v in enumerate(delta.mean(axis=1),1))
            match_rows.extend(dict(**key,match_id=m,shots=n,sum_change=v)
                              for m,n,v in zip(matches,np.bincount(codes),per_match))
            print(model,group,round(delta.mean(),6),flush=True)
    config = dict(models=MODELS,seed=SEED,repeats=REPEATS,bootstrap_draws=BOOT,
                  cohort='held-out open play',shots=len(data),matches=len(matches),
                  metric='permuted Brier minus original Brier',groups=groups,
                  shuffle='Shared shot permutations across models and groups, jointly within each group',
                  interval='Pointwise 95% match percentile bootstrap after averaging permutations')
    (R/'importance-plan.json').write_text(json.dumps(config,indent=2)+'\n')
    for suffix,rows in [('',scores),('-repeats',details),('-matches',match_rows)]:
        pd.DataFrame(rows).to_csv(R/f'importance{suffix}.csv',index=False)


def contrasts():
    """Compare two importance estimates within each model using the same matches."""
    match = pd.read_csv(R/'importance-matches.csv')
    out = []
    for name,part in match.groupby('model'):
        frame = part.pivot(index='match_id',columns='feature',values='sum_change')
        sizes = part.groupby('match_id').shots.first().loc[frame.index].to_numpy()
        weights = np.random.default_rng(SEED).multinomial(len(frame),np.full(len(frame),1/len(frame)),size=BOOT)
        for left,right in [('Defender coverage','Nearest defender'),('Shot angle','Shot distance'),
                           ('Keeper depth','Keeper coverage')]:
            delta = (frame[left]-frame[right]).to_numpy()
            low,high = np.quantile((weights@delta)/(weights@sizes),[.025,.975])
            out.append(dict(model=name,left=left,right=right,difference=delta.sum()/sizes.sum(),
                            low=low,high=high))
    pd.DataFrame(out).to_csv(R/'importance-contrasts.csv',index=False)


def plot():
    from figure_style import export
    data = pd.read_csv(R/'importance.csv')
    fig,axes = plt.subplots(1,2,figsize=(14,6.3),gridspec_kw={'width_ratios':[1,1.3]})
    for ax,kind,title in zip(axes,['group','individual'],['Groups shuffled together','Single inputs']):
        part = data[data.kind==kind]
        order = part.groupby('feature').increase.mean().sort_values().index
        for i,(model,label) in enumerate(zip(MODELS,['XGBoost B','Random forest B'])):
            rows = part[part.model==model].set_index('feature').loc[order]
            ax.errorbar(rows.increase,np.arange(len(rows))+(i-.5)*.31,
                        xerr=[rows.increase-rows.low,rows.high-rows.increase],
                        fmt=['o','s'][i],color=['#1b658a','#bf501c'][i],capsize=3,label=label)
        ax.axvline(0,ls='--',color='#788591',lw=1)
        ax.set_yticks(range(len(order)),order)
        ax.set_title(title,loc='left')
        ax.set_xlabel('Increase in Brier score (95% CI)')
        ax.locator_params(axis='x',nbins=5)
        ax.grid(axis='x',alpha=.2)
        ax.margins(y=.09)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',
               bbox_to_anchor=(.5,1),ncol=2)
    export(fig,'importance')


if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        run()
        contrasts()
    plot()
