"""Summarize saved predictions without training or selecting models."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from evaluate_holdout import FINAL, OUT, RESULTS, SEED


def interval(values):
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return dict(low=low, high=high)


def report():
    raw = pd.read_csv(OUT)
    rng = np.random.default_rng(SEED)
    scores, paired, bins = [], [], []
    matches = pd.read_csv(RESULTS / "match-split.csv").query("partition == 'test'").match_id
    assert set(raw.match_id) <= set(matches)
    weights = rng.multinomial(len(matches), np.full(len(matches), 1/len(matches)), size=5000)
    for kind, primary in FINAL.items():
        data = raw[raw.shot_type == kind]
        p = data.pivot(index=["match_id", "shot_id", "is_goal"], columns="model", values="p")
        assert p.notna().all().all() and p.index.get_level_values("shot_id").is_unique
        y = p.index.get_level_values("is_goal").to_numpy()
        loss = p.sub(y, axis=0)**2
        totals = loss.groupby(level=0).sum().reindex(matches, fill_value=0)
        counts = loss.groupby(level=0).size().reindex(matches, fill_value=0)
        draws = pd.DataFrame((weights @ totals.values) / (weights @ counts.values)[:, None],
                             columns=p.columns)
        for name in p:
            key = dict(shot_type=kind, model=name)
            scores.append(dict(**key, shots=len(y), goals=y.sum(), matches=(counts>0).sum(),
                               xg=p[name].sum(), brier=loss[name].mean(), **interval(draws[name]),
                               log_loss=log_loss(y,p[name])))
            if name != primary:
                paired.append(dict(**key, primary=primary, change=(loss[primary]-loss[name]).mean(),
                                   **interval(draws[primary]-draws[name])))
            sub = data[data.model == name]
            edges = [0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.00001]
            for left,right in zip(edges,edges[1:]):
                block = sub[(sub.p >= left) & (sub.p < right)]
                if block.empty:
                    continue
                g = block.groupby("match_id").is_goal.agg(["sum","size"])
                w = weights[:,pd.Index(matches).get_indexer(g.index)]
                n = w @ g["size"].values
                rates = (w @ g["sum"].values) / np.where(n,n,np.nan)
                bins.append(dict(**key, start=left, end=min(right,1), shots=len(block),
                                 goals=block.is_goal.sum(), matches=len(g), predicted=block.p.mean(),
                                 observed=block.is_goal.mean(), **interval(rates)))
    scores, paired, bins = map(pd.DataFrame, (scores, paired, bins))
    for name, table in zip(["scores","paired","calibration"],[scores,paired,bins]):
        table.to_csv(RESULTS / f"heldout-{name}.csv",index=False)
    print(scores.to_string(index=False), paired.to_string(index=False), sep="\n")
    from figure_style import export
    fig, axes = plt.subplots(2,2,figsize=(14,9),width_ratios=[1.15,1])
    for (kind,primary),(ax,cal) in zip(FINAL.items(),axes):
        diff = paired[paired.shot_type == kind].sort_values("change")
        ax.axvline(0,color="#8393a3",ls="--")
        ax.hlines(diff.model,diff.low,diff.high,color="#216384",lw=2)
        ax.scatter(diff.change,diff.model,color="#123b59",zorder=3)
        ax.set_title(f"{kind} · {primary} minus comparator",loc="left",weight="bold")
        ax.set_xlabel("Brier difference (95% CI)")
        ax.locator_params(axis="x",nbins=5)
        ax.ticklabel_format(axis="x",style="plain",useOffset=False)
        b = bins[bins.model == primary]
        limit = min(1.02,max(b.high.max(),b.predicted.max())*1.12)
        cal.plot([0,limit],[0,limit],"--",color="#8393a3",label="Perfect calibration")
        cal.vlines(b.predicted,b.low,b.high,color="#138579",lw=2)
        cal.scatter(b.predicted,b.observed,color="#07564d",zorder=3,label="Observed rate (95% CI)")
        cal.legend(loc="upper left")
        cal.set(xlim=(-.01,limit*1.08),ylim=(-.01,limit),xlabel="Mean predicted xG",ylabel="Goal rate")
        cal.set_title(f"Calibration · {int(b.shots.sum()):,} shots",loc="left",weight="bold")
        for a in (ax,cal):
            a.spines[["top","right"]].set_visible(False)
            a.grid(alpha=.15)
    export(fig, "heldout-results")


if __name__ == "__main__":
    report()
