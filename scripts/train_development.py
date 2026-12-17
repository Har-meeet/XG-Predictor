"""Compare shot-time models on the saved development folds only."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from project_paths import ROOT, RESULTS
SEED = 522
DRAWS = 20
BASE = ["goal_distance", "goal_angle", "body_part", "technique"]
FREE_BASE = ["goal_distance", "goal_angle"]
FREE_POSITION = FREE_BASE + ["coverage_defenders_whole", "goalkeeper_depth"]
CATEGORICAL = {"body_part", "technique", "shot_type"}


def load_development(groups):
    split = pd.read_csv(RESULTS / "match-split.csv")
    assert split.match_id.is_unique
    development = split.loc[split.partition == "development", ["match_id", "validation_fold"]]
    shots = pd.read_csv(ROOT / "data/derived/shot-features-v1.csv.gz")
    rows = shots.merge(development, on="match_id", validate="many_to_one")
    predictors = [col for columns in groups.values() for col in columns]
    rows = rows.dropna(subset=predictors)
    rows = rows[rows.shot_type.isin(["Open Play", "Free Kick"])]
    assert rows.shot_id.is_unique and set(rows.validation_fold) == set(range(1, 6))
    assert not set(rows.match_id).intersection(split.loc[split.partition == "test", "match_id"])
    return rows


def candidates(seed, detailed):
    for strength, ratio in product((0.01, 0.1, 1.0), (0, 1) if detailed else (0,)):
        params = dict(C=strength, l1_ratio=ratio, solver="liblinear" if ratio else "lbfgs")
        yield "logistic", params, LogisticRegression(**params, max_iter=1000, random_state=seed)
    tree_grid = product((4, 7, 10), (25, 50, 100), ("gini", "entropy"))
    for depth, leaf, criterion in tree_grid:
        if not detailed and (criterion != "gini" or (depth, leaf) not in [(4, 100), (7, 50), (10, 25)]):
            continue
        params = dict(max_depth=depth, min_samples_leaf=leaf, criterion=criterion)
        yield "tree", params, DecisionTreeClassifier(**params, random_state=seed)
    forest_grid = product((8, 14, None), (5, 15, 40), (50, 100))
    for depth, leaf, trees in forest_grid:
        if not detailed and (trees != 100 or (depth, leaf) not in [(8, 40), (14, 15), (None, 5)]):
            continue
        params = dict(max_depth=depth, min_samples_leaf=leaf, n_estimators=trees)
        yield "forest", params, RandomForestClassifier(**params, random_state=seed, n_jobs=4)
    for depth, trees, rate in product((2, 4, 6), (100, 150, 300), (0.025, 0.05, 0.1)):
        if not detailed and (rate != 0.05 or (depth, trees) not in [(2, 100), (4, 150), (6, 150)]):
            continue
        params = dict(max_depth=depth, n_estimators=trees, learning_rate=rate)
        yield "xgboost", params, XGBClassifier(
            **params, tree_method="hist", random_state=seed, n_jobs=4
        )


def random_candidates(seed):
    """Repeat the same hyperparameter draws for each feature set and fold."""
    rng = np.random.default_rng(SEED)
    for _ in range(DRAWS):
        params = dict(C=float(10 ** rng.uniform(-3, 1)), l1_ratio=int(rng.integers(2)),
                      solver="liblinear")
        yield "logistic", params, LogisticRegression(**params, max_iter=1000, random_state=seed)
    for _ in range(DRAWS):
        params = dict(max_depth=int(rng.integers(3, 13)),
                      min_samples_leaf=int(round(10 ** rng.uniform(1, 2.5))),
                      criterion=str(rng.choice(["entropy", "gini"])))
        yield "tree", params, DecisionTreeClassifier(**params, random_state=seed)
    for _ in range(DRAWS):
        params = dict(max_depth=int(rng.integers(6, 23)),
                      min_samples_leaf=int(round(10 ** rng.uniform(0.5, 2))),
                      n_estimators=int(rng.integers(50, 151)))
        yield "forest", params, RandomForestClassifier(**params, random_state=seed, n_jobs=4)
    for _ in range(DRAWS):
        params = dict(max_depth=int(rng.integers(2, 8)),
                      n_estimators=int(rng.integers(80, 351)),
                      learning_rate=float(10 ** rng.uniform(-2, np.log10(0.2))))
        yield "xgboost", params, XGBClassifier(
            **params, tree_method="hist", random_state=seed, n_jobs=4
        )


def make_transform(columns):
    numeric = [col for col in columns if col not in CATEGORICAL]
    categorical = [col for col in columns if col in CATEGORICAL]
    return ColumnTransformer([
        ("scale", StandardScaler(), numeric),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def transform_fold(train, valid, columns):
    assert set(train.match_id).isdisjoint(valid.match_id)
    transform = make_transform(columns)
    x_train = transform.fit_transform(train[columns])
    x_valid = transform.transform(valid[columns])
    return x_train, x_valid


def run(prefix):
    detailed = prefix == "sensitivity"
    groups = json.loads((RESULTS / "shot-preparation.json").read_text())["predictor_groups"]
    rows = load_development(groups)
    position = BASE + groups["pressure"] + groups["goalkeeper_depth"]
    experiments = {
        "A": BASE,
        "B": position + groups["coverage_whole_goal"],
        "C": position + groups["coverage_goal_thirds"],
        "free_geometry": FREE_BASE,
        "free_position": FREE_POSITION,
        "pooled_free_position": FREE_POSITION + ["shot_type"],
    }
    if prefix == "combined":
        experiments = {"D": position + groups["coverage_whole_goal"] + groups["coverage_goal_thirds"]}
    scores = []
    predictions = []
    for experiment, columns in experiments.items():
        open_play = experiment in ("A", "B", "C", "D")
        evaluation_type = "Open Play" if open_play else "Free Kick"
        cohort = rows if experiment.startswith("pooled") else rows[rows.shot_type == evaluation_type]
        for fold in range(1, 6):
            train = cohort[cohort.validation_fold != fold]
            valid = cohort[(cohort.validation_fold == fold) & (cohort.shot_type == evaluation_type)]
            x_train, x_valid = transform_fold(train, valid, columns)
            scoring_mask = (train.shot_type == evaluation_type).to_numpy()
            x_fit = x_train[scoring_mask]
            y_fit = train.is_goal.to_numpy()[scoring_mask]
            y_valid = valid.is_goal.to_numpy()
            fold_predictions = valid[["shot_id", "match_id", "validation_fold", "is_goal"]].copy()
            fold_predictions["experiment"] = experiment
            if prefix in ("random", "combined"):
                search = random_candidates(SEED + fold)
            else:
                search = candidates(SEED + fold, detailed and experiment == "C")
            for model, params, estimator in search:
                if not open_play and model != "logistic":
                    continue
                estimator.fit(x_train, train.is_goal)
                fit_prob = estimator.predict_proba(x_fit)[:, 1]
                train_brier = np.mean((fit_prob - y_fit) ** 2)
                prob = estimator.predict_proba(x_valid)[:, 1]
                assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
                config = json.dumps(params, sort_keys=True)
                fold_predictions[f"{model} {config}"] = prob
                scores.append(dict(
                    experiment=experiment, model=model, settings=config, fold=fold,
                    train_shots=len(train), validation_shots=len(valid), goals=int(y_valid.sum()),
                    train_scored=len(y_fit), train_brier=train_brier,
                    train_log_loss=log_loss(y_fit, fit_prob),
                    validation_log_loss=log_loss(y_valid, prob),
                    brier=np.mean((prob - y_valid) ** 2), mean_xg=prob.mean(),
                ))
            predictions.append(fold_predictions)
            print(experiment, fold, len(valid), flush=True)

    scores = pd.DataFrame(scores)
    scores["gap"] = scores.brier - scores.train_brier
    summary = scores.groupby(["experiment", "model", "settings"]).agg(
        train_brier=("train_brier", "mean"), gap=("gap", "mean"),
        mean_brier=("brier", "mean"), fold_sd=("brier", "std"), folds=("fold", "size"),
    ).reset_index()
    expected = {"combined": 4 * DRAWS, "random": 15 * DRAWS, "sensitivity": 102, "development": 45}
    assert len(summary) == expected[prefix] and (summary.folds == 5).all()
    summary["selected"] = summary.groupby(["experiment", "model"]).mean_brier.rank(method="first") == 1
    selected = summary[summary.selected]
    output = []
    for pred in predictions:
        experiment = pred.experiment.iloc[0]
        for row in selected[selected.experiment == experiment].itertuples():
            key = f"{row.model} {row.settings}"
            result = pred[["shot_id", "match_id", "validation_fold", "is_goal", "experiment"]].copy()
            result["model"] = row.model
            result["probability"] = pred[key]
            output.append(result)
    out = pd.concat(output, ignore_index=True)
    assert not out.duplicated(["shot_id", "experiment", "model"]).any()
    out["bin"] = np.minimum((out.probability * 10).astype(int), 9)
    calibration = out.groupby(["experiment", "model", "bin"]).agg(
        shots=("is_goal", "size"), goals=("is_goal", "sum"),
        observed_rate=("is_goal", "mean"), mean_prediction=("probability", "mean"),
    )
    calibration.to_csv(RESULTS / f"{prefix}-calibration.csv")
    scores.to_csv(RESULTS / f"{prefix}-fold-scores.csv", index=False)
    summary.to_csv(RESULTS / f"{prefix}-summary.csv", index=False)
    out.to_csv(RESULTS / f"{prefix}-predictions.csv.gz", index=False)
    print(selected[["experiment", "model", "mean_brier", "fold_sd"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detailed", dest="prefix", action="store_const", const="sensitivity")
    mode.add_argument("--random", dest="prefix", action="store_const", const="random")
    mode.add_argument("--combined", dest="prefix", action="store_const", const="combined")
    parser.set_defaults(prefix="development")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.prefix)
