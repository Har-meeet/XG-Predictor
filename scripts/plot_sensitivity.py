"""Plot training and validation error as one setting varies on feature set C."""

import json

import matplotlib.pyplot as plt
import pandas as pd


from project_paths import RESULTS
PANELS = [
    ("logistic", "Logistic regression", "C", [0.01, 0.1, 1.0],
     {"l1_ratio": 0}, "Inverse regularization strength · L2"),
    ("tree", "Decision tree", "max_depth", [4, 7, 10],
     {"criterion": "gini", "min_samples_leaf": 25}, "Maximum depth · Gini, 25 minimum per leaf"),
    ("forest", "Random forest", "max_depth", [8, 14, None],
     {"n_estimators": 100, "min_samples_leaf": 5}, "Maximum depth · 100 trees, 5 minimum per leaf"),
    ("xgboost", "XGBoost", "n_estimators", [100, 150, 300],
     {"learning_rate": 0.1, "max_depth": 6}, "Boosting rounds · Depth 6, learning rate 0.1"),
]


def plot():
    from figure_style import export
    scores = pd.read_csv(RESULTS / "sensitivity-fold-scores.csv")
    scores = scores[scores.experiment == "C"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for axis, (model, title, parameter, levels, fixed, label) in zip(axes.flat, PANELS):
        frame = scores[scores.model == model].copy()
        params = frame.settings.map(json.loads)
        subset = frame[params.map(lambda p: all(p[k] == v for k, v in fixed.items()))].copy()
        subset["index"] = subset.settings.map(lambda s: levels.index(json.loads(s)[parameter]))
        grouped = subset.groupby("index")
        assert grouped.size().tolist() == [5, 5, 5]
        for column, line, color, name in [
            ("train_brier", "o--", "#197372", "Training"),
            ("brier", "s-", "#a84319", "Validation"),
        ]:
            axis.errorbar(range(3), grouped[column].mean(), yerr=grouped[column].std(),
                          fmt=line, color=color, capsize=4, label=name)
        axis.set_xticks(range(3), ["Unlimited" if v is None else str(v) for v in levels])
        axis.set_title(title, loc="left", weight="bold")
        axis.set_xlabel(label)
        axis.set_ylabel("Brier score")
        axis.grid(axis="y", alpha=0.2)
        axis.margins(x=0.12)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5,1), ncol=2, title="Feature C · Mean ± 1 fold SD")
    export(fig, "overfitting-checks")


if __name__ == "__main__":
    plot()
