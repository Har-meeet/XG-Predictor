"""Vary one XGBoost B setting at a time around the saved random-search winner."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

from train_development import BASE, RESULTS, SEED, load_development, transform_fold

RATE = 0.15726689820313938
REFERENCE = dict(max_depth=2, learning_rate=RATE, n_estimators=246)
SWEEPS = {
    "max_depth": [1, 2, 3, 4, 5],
    "learning_rate": [0.01, 0.025, 0.05, 0.10, RATE, 0.20, 0.25, 0.30],
    "n_estimators": [50, 100, 150, 200, 246, 300, 350, 400, 500, 750],
}


def run():
    groups = json.loads((RESULTS / "shot-preparation.json").read_text())["predictor_groups"]
    columns = BASE + groups["pressure"] + groups["goalkeeper_depth"] + groups["coverage_whole_goal"]
    shots = load_development(groups)
    shots = shots[shots.shot_type == "Open Play"]
    scores = pd.read_csv(RESULTS / "random-fold-scores.csv")
    original = scores[(scores.experiment == "B") & (scores.model == "xgboost") &
                      (scores.settings == json.dumps(REFERENCE, sort_keys=True))].set_index("fold")
    assert original.index.is_unique and set(original.index) == set(range(1, 6))
    rows = []
    for fold in range(1, 6):
        train = shots[shots.validation_fold != fold]
        valid = shots[shots.validation_fold == fold]
        x_train, x_valid = transform_fold(train, valid, columns)
        saved = original.loc[fold]
        assert (len(train), len(valid), valid.is_goal.sum()) == (
            saved.train_shots, saved.validation_shots, saved.goals
        )
        rows.append(dict(**REFERENCE, fold=fold, varied="reference",
                         train_brier=saved.train_brier, validation_brier=saved.brier,
                         train_log_loss=saved.train_log_loss, validation_log_loss=saved.validation_log_loss))
        for parameter, values in SWEEPS.items():
            for value in values:
                if value == REFERENCE[parameter]:
                    continue
                params = {**REFERENCE, parameter: value}
                model = XGBClassifier(**params, tree_method="hist", random_state=SEED + fold, n_jobs=4)
                model.fit(x_train, train.is_goal)
                assert model.get_booster().num_boosted_rounds() == params["n_estimators"]
                row = dict(**params, fold=fold, varied=parameter)
                for label, features, target in (("train", x_train, train.is_goal),
                                                ("validation", x_valid, valid.is_goal)):
                    prob = model.predict_proba(features)[:, 1]
                    assert np.all((prob >= 0) & (prob <= 1))
                    row[label + "_brier"] = np.mean((prob - target.to_numpy()) ** 2)
                    row[label + "_log_loss"] = log_loss(target, prob)
                rows.append(row)
        print(f"Completed fold {fold} on {len(valid)} validation shots", flush=True)
    scores = pd.DataFrame(rows)
    scores["change_vs_reference"] = scores.validation_brier - scores.fold.map(original.brier)
    scores["gap"] = scores.validation_brier - scores.train_brier
    keys = ["varied", *REFERENCE]
    assert len(scores) == 105 and not scores.duplicated([*REFERENCE, "fold"]).any()
    summary = scores.groupby(keys).agg(
        train_brier=("train_brier", "mean"), validation_brier=("validation_brier", "mean"),
        train_sd=("train_brier", "std"), validation_sd=("validation_brier", "std"),
        gap=("gap", "mean"), change_vs_reference=("change_vs_reference", "mean"),
        folds_better=("change_vs_reference", lambda values: (values < 0).sum()),
        train_log_loss=("train_log_loss", "mean"), validation_log_loss=("validation_log_loss", "mean"),
    ).reset_index()
    assert len(summary) == 21 and scores.groupby(keys).fold.nunique().eq(5).all()
    scores.to_csv(RESULTS / "xgboost-b-folds.csv", index=False)
    summary.to_csv(RESULTS / "xgboost-b-sensitivity.csv", index=False)


def plot_sweeps():
    import matplotlib.pyplot as plt
    from figure_style import export

    scores = pd.read_csv(RESULTS / "xgboost-b-folds.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="col")
    titles = ["Maximum depth", "Learning rate (log scale)", "Boosting rounds"]
    for column, parameter in enumerate(SWEEPS):
        subset = scores[scores.varied.isin(["reference", parameter])]
        top, bottom = axes[:, column]
        avg = subset.groupby(parameter).mean(numeric_only=True)
        for field, label, color in [("train_brier", "Training", "#187668"),
                                    ("validation_brier", "Validation", "#a54118")]:
            top.plot(avg.index, avg[field], "o-", label=label, color=color)
        for _, fold in subset.groupby("fold"):
            fold = fold.sort_values(parameter)
            bottom.plot(fold[parameter], fold.change_vs_reference, color="#abc0d9", linewidth=1)
        bottom.plot(avg.index, avg.change_vs_reference, "o-", color="#204b76")
        bottom.axhline(0, color="#455360", linewidth=0.9)
        top.set_title(titles[column], weight="bold", loc="left")
        for axis in [top, bottom]:
            axis.axvline(REFERENCE[parameter], color="#5c6976", linestyle="--", linewidth=1)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.2)
            axis.ticklabel_format(axis="y", useOffset=False)
        if parameter == "learning_rate":
            bottom.set_xscale("log")
            bottom.set_xticks([0.01, 0.025, 0.05, 0.1, RATE, 0.3],
                              ["0.01", "0.025", "0.05", "0.1", "0.157", "0.3"])
            bottom.minorticks_off()
        elif parameter == "n_estimators":
            bottom.set_xticks([50, 150, 246, 350, 500, 750])
        else:
            bottom.set_xticks(SWEEPS[parameter])
    axes[0, 0].set_ylabel("Mean Brier score")
    axes[1, 0].set_ylabel("Validation Brier minus reference")
    lines = axes[0,0].lines
    lower = axes[1,0].lines
    fig.legend([lines[0],lines[1],lines[-1],lower[0],lower[5]],
               ["Training","Validation","Reference","Single fold","Mean change"],
               loc="lower center",bbox_to_anchor=(.5,1),ncol=5)
    export(fig, "xgboost-b-sensitivity")


if __name__ == "__main__":
    run()
    plot_sweeps()
