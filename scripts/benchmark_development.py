"""Compare the original development B predictions with provider xG on identical shots."""
import json

import numpy as np
import pandas as pd

from download_data import TARGET
from project_paths import RESULTS


def compare():
    source = pd.read_csv(RESULTS/'random-predictions.csv.gz')
    rows = source[source.experiment=='B'].pivot(
        index=['shot_id','match_id','validation_fold','is_goal'],
        columns='model', values='probability').reset_index()
    assert len(rows)==86549 and rows.match_id.nunique()==3600
    provider = {}
    for match in rows.match_id.unique():
        events = json.loads((TARGET/'data/events'/f'{match}.json').read_bytes())
        provider.update({e['id']:e['shot']['statsbomb_xg'] for e in events if 'shot' in e})
    rows['provider'] = rows.shot_id.map(provider)
    fold = rows.groupby('validation_fold').is_goal
    rows['constant'] = (rows.is_goal.sum()-fold.transform('sum'))/(len(rows)-fold.transform('size'))
    models = ['constant','logistic','tree','forest','xgboost','provider']
    assert rows[models].notna().all().all()
    loss = rows[models].sub(rows.is_goal,axis=0)**2
    scores = loss.groupby(rows.validation_fold).mean().mean()
    rng = np.random.default_rng(522)
    samples = []
    for _,part in rows.groupby('validation_fold'):
        total = loss.loc[part.index].groupby(part.match_id).sum()
        n = part.groupby('match_id').size()
        weights = rng.multinomial(len(n),np.full(len(n),1/len(n)),size=2000).astype(float)
        samples.append(pd.DataFrame((weights@total.values)/(weights@n.values)[:,None],columns=models))
    draws = sum(samples)/len(samples)
    for model in models:
        low,high = np.quantile(draws.xgboost-draws[model],[.025,.975])
        print(f'{model}: xG {rows[model].sum():.1f}, Brier {scores[model]:.6f}, '
              f'XGBoost minus {model} {scores.xgboost-scores[model]:+.6f} [{low:+.6f}, {high:+.6f}]')


if __name__=='__main__':
    compare()
