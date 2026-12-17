"""Build report tables and figures for the selected development configurations."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import export

from project_paths import RESULTS
MODELS = ["logistic", "tree", "forest", "xgboost"]
NAMES = ["Logistic regression", "Decision tree", "Random forest", "XGBoost"]
COLORS = ["#23658a", "#c35020", "#17735c", "#76418b"]
FREE = ["free_geometry", "free_position", "pooled_free_position"]
LABELS = ["Geometry", "Positional", "Pooled"]


def intervals(predictions):
    """Resample matches jointly within each fold, then average the five fold scores."""
    rng = np.random.default_rng(522)
    estimates = []
    contrasts = []
    for free in (False, True):
        cohort = predictions[predictions.experiment.isin(FREE) == free].copy()
        cohort["squared_error"] = (cohort.probability - cohort.is_goal) ** 2
        columns = ["experiment", "model"]
        replicates = []
        for _, fold in cohort.groupby("validation_fold"):
            totals = fold.groupby(["match_id", *columns]).squared_error.agg(["sum", "size"])
            errors = totals["sum"].unstack(columns)
            counts = totals["size"].unstack(columns)
            assert not errors.isna().any().any() and counts.nunique(axis=1).eq(1).all()
            n = len(errors)
            weights = rng.multinomial(n, np.full(n, 1/n), size=2000).astype(float)
            replicate = (weights @ errors.to_numpy()) / (weights @ counts.to_numpy())
            replicates.append(pd.DataFrame(replicate, columns=errors.columns))
        draws = sum(replicates) / len(replicates)
        observed = cohort.groupby([*columns, "validation_fold"]).squared_error.mean().groupby(columns).mean()
        for (experiment, model), values in draws.items():
            low, high = values.quantile([0.025, 0.975])
            estimates.append(dict(experiment=experiment, model=model, low=low, high=high))
        pairs = [(FREE[1], FREE[0]), (FREE[2], FREE[0])] if free else [("B", "A"), ("C", "B"), ("D", "B"), ("D", "C")]
        for model in ["logistic"] if free else MODELS:
            for after, before in pairs:
                delta = draws[after, model] - draws[before, model]
                low, high = delta.quantile([0.025, 0.975])
                contrasts.append(dict(model=model, after=after, before=before,
                                      change=observed[after, model] - observed[before, model],
                                      low=low, high=high))
    pd.DataFrame(contrasts).to_csv(RESULTS / "paired-changes.csv", index=False)
    return pd.DataFrame(estimates)


def comparison(selected):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.4, 1]})
    for i, (model, name) in enumerate(zip(MODELS, NAMES)):
        sub = selected[(selected.model == model) & selected.experiment.isin(list("ABCD"))]
        sub = sub.sort_values("experiment")
        axes[0].errorbar(np.arange(4) + (i - 1.5) * 0.045, sub.mean_brier,
                         yerr=[sub.mean_brier - sub.low, sub.high - sub.mean_brier],
                         color=COLORS[i], fmt="o-", capsize=3, label=name)
    axes[0].set_xticks(range(4), ["A · Baseline", "B · Whole goal", "C · Thirds", "D · Both"])
    axes[0].set_title("Open play · 86,549 shots", loc="left", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,1), ncol=4)
    free = selected[selected.experiment.isin(FREE)].set_index("experiment").loc[FREE]
    axes[1].errorbar(range(3), free.mean_brier, yerr=[free.mean_brier-free.low, free.high-free.mean_brier],
                     color=COLORS[0], fmt="o", capsize=5)
    axes[1].set_xticks(range(3), LABELS)
    axes[1].set_title("Direct free kicks · 4,065 shots", loc="left", weight="bold")
    for ax in axes:
        ax.set_ylabel("Validation Brier (95% CI)")
        ax.grid(axis="y", alpha=0.2)
        ax.margins(x=0.14)
    export(fig, "model-comparisons")


def paired_plot():
    changes = pd.read_csv(RESULTS / "paired-changes.csv")
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    panels = [
        ("B", "A", "Whole goal minus baseline"),
        ("C", "B", "Thirds minus whole goal"),
        ("D", "B", "Both minus whole goal"),
        ("D", "C", "Both minus thirds"),
        (None, "free_geometry", "Direct free kicks vs. geometry"),
    ]
    axes[2, 1].axis("off")
    for ax, (after, before, title) in zip(axes.flat, panels):
        part = changes[changes.before == before]
        if after:
            part = part[part.after == after]
        labels = NAMES if after else LABELS[1:]
        for i, row in enumerate(part.itertuples()):
            ax.plot([row.low, row.high], [i, i], color=COLORS[i], linewidth=2)
            ax.scatter(row.change, i, color=COLORS[i], s=38)
        ax.axvline(0, linestyle="--", color="#667080", linewidth=1)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels)-0.45, -0.55)
        ax.set_xlabel("Change in Brier (95% CI)")
        ax.set_title(title, fontsize=13, weight="bold")
        ax.tick_params(axis="x", labelsize=11)
        ax.locator_params(axis="x", nbins=4)
    export(fig, "paired-changes")


def calibration(frame, experiment="B"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, free in zip(axes, [False, True]):
        ax.plot([0, 1], [0, 1], color="#667080", linestyle="--", linewidth=1, label="Perfect calibration")
        for i, (key, label) in enumerate(zip(FREE if free else MODELS, LABELS if free else NAMES)):
            part = frame[frame.experiment == key] if free else frame[(frame.experiment == experiment) & (frame.model == key)]
            part = part[part.shots >= 30]
            ax.plot(part.mean_prediction, part.observed_rate, "o-", label=label, color=COLORS[i])
        title = "Open play · Whole goal" if experiment == "B" else "Open play · Whole goal and thirds"
        ax.set_title("Free kicks · Logistic regression" if free else title, loc="left", weight="bold")
        limit = 0.3 if free else 1
        ax.set(xlim=(0,limit), ylim=(0,limit), xlabel="Mean predicted probability", ylabel="Observed goal rate")
        ax.legend(frameon=False, fontsize=11)
        ax.grid(alpha=0.2)
    export(fig, "calibration" if experiment == "B" else "combined-calibration")


def search_plots(summary):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, model, name in zip(axes.flat, MODELS, NAMES):
        for i, exp in enumerate("ABCD"):
            sub = summary[(summary.model == model) & (summary.experiment == exp)]
            ax.scatter(sub.train_brier, sub.mean_brier, label=exp, alpha=0.75, color=COLORS[i])
        ax.set(title=name, xlabel="Training Brier score", ylabel="Validation Brier score")
        ax.grid(alpha=0.2)

    fig.legend(axes[0,0].collections, ["A · Baseline", "B · Whole goal", "C · Thirds", "D · Both"], loc="lower center", bbox_to_anchor=(.5,1), ncol=4)
    export(fig, "random-search")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True, layout="constrained")
    sub = summary[summary.model == "xgboost"].copy()
    params = pd.json_normalize(sub.settings.map(json.loads)).set_axis(sub.index)
    for ax, exp in zip(axes.flat, "ABCD"):
        part = sub[sub.experiment == exp]
        settings = params.loc[part.index]
        points = ax.scatter(settings.learning_rate, part.mean_brier, c=settings.max_depth,
                            s=settings.n_estimators*0.47, cmap="viridis", vmin=2, vmax=7, alpha=0.85)
        ax.set_xscale("log")
        ax.set_xticks([0.015, 0.03, 0.06, 0.12, 0.20], ["0.015", "0.03", "0.06", "0.12", "0.20"])
        ax.minorticks_off()
        ax.set_title(f"Feature set {exp}")
        ax.grid(alpha=0.2)
    for ax in axes[1]:
        ax.set_xlabel("Learning rate (log scale)")
    fig.get_layout_engine().set(hspace=.10)
    for ax in axes[:,0]:
        ax.set_ylabel("Mean validation Brier score")
    fig.colorbar(points, ax=axes, label="Tree depth",shrink=.8)
    handles = [plt.Line2D([],[],color="#456579",marker="o",ls="",markersize=(n*.47)**.5,
                          label=f"{n} rounds") for n in (100,200,300)]
    fig.legend(handles=handles,loc="outside upper center",ncol=3)
    export(fig, "learning-rate",layout=False)


def read_runs(suffix):
    return pd.concat([pd.read_csv(RESULTS / f"{prefix}-{suffix}")
                      for prefix in ("random", "combined")], ignore_index=True)


def validate_comparison(predictions, scores):
    """Require identical draws, shot IDs, labels and development folds across A–D."""
    split = pd.read_csv(RESULTS / "match-split.csv").set_index("match_id")
    split = split[split.partition == "development"]
    assert split.index.is_unique
    assert predictions.match_id.map(split.validation_fold).equals(predictions.validation_fold)
    key = ["shot_id", "match_id", "validation_fold", "is_goal"]
    reference = predictions[(predictions.experiment == "B") & (predictions.model == "logistic")]
    reference = reference.set_index(key).index.sort_values()
    draws = scores[scores.experiment == "B"].set_index(["model", "settings", "fold"]).index
    assert draws.is_unique and len(draws) == 400
    for experiment in "ABCD":
        rows = scores[scores.experiment == experiment]
        current = rows.set_index(["model", "settings", "fold"]).index
        assert current.sort_values().equals(draws.sort_values())
        for model in MODELS:
            selected = predictions[(predictions.experiment == experiment) & (predictions.model == model)]
            assert selected.set_index(key).index.sort_values().equals(reference)
    assert not predictions.duplicated(["shot_id", "model", "experiment"]).any()


if __name__ == "__main__":
    predictions = read_runs("predictions.csv.gz")
    summary = read_runs("summary.csv")
    fold_scores = read_runs("fold-scores.csv")
    validate_comparison(predictions, fold_scores)
    matched = summary[summary.experiment.isin(list("ABCD"))].pivot(
        index=["model", "settings"], columns="experiment", values="mean_brier"
    )
    matched["D_minus_B"] = matched.D - matched.B
    matched["D_minus_C"] = matched.D - matched.C
    matched.to_csv(RESULTS / "matched-settings.csv")
    selected = summary[summary.selected].merge(intervals(predictions), on=["experiment", "model"], validate="one_to_one")
    losses = fold_scores.groupby(["experiment", "model", "settings"])[["train_log_loss", "validation_log_loss"]].mean()
    selected = selected.join(losses, on=["experiment", "model", "settings"])
    selected.to_csv(RESULTS / "selected-models.csv", index=False)
    comparison(selected)
    paired_plot()
    bins = read_runs("calibration.csv")
    calibration(bins)
    calibration(bins, "D")
    search_plots(summary)
