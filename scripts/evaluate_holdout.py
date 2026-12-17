"""Refit the fixed development selections and score the saved match holdout once."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from download_data import TARGET
from train_development import (BASE, FREE_BASE, FREE_POSITION, RESULTS, ROOT, SEED,
                               make_transform, random_candidates)

FINAL = {"Open Play": "XGBoost B", "Free Kick": "Geometry"}

EVENTS = TARGET / "data/events"
OUT = RESULTS / "heldout-predictions.csv.gz"


def plan(groups):
    b = BASE + groups["pressure"] + groups["goalkeeper_depth"] + groups["coverage_whole_goal"]
    columns = {"A": BASE, "B": b, "D": b + groups["coverage_goal_thirds"],
               "free_geometry": FREE_BASE, "pooled_free_position": FREE_POSITION + ["shot_type"]}
    selected = pd.read_csv(RESULTS / "selected-models.csv").set_index(["experiment", "model"])
    choices = {"XGBoost B": ("B", "xgboost"), "Forest B": ("B", "forest"),
               "Tree B": ("B", "tree"), "Logistic D": ("D", "logistic"),
               "XGBoost A": ("A", "xgboost"), "Geometry": ("free_geometry", "logistic"),
               "Pooled": ("pooled_free_position", "logistic")}
    specs = {}
    for name, (exp, model) in choices.items():
        settings = json.loads(selected.loc[(exp, model), "settings"])
        if name == "XGBoost B":
            assert settings["max_depth"] == 2 and settings["n_estimators"] == 246
            settings["n_estimators"] = 400
        specs[name] = dict(experiment=exp, model=model, settings=settings, columns=columns[exp],
                           shot_type="Free Kick" if "free" in exp else "Open Play", seed=SEED)
    return specs


def predict():
    assert not OUT.exists(), "Use saved predictions for reporting"
    groups = json.loads((RESULTS / "shot-preparation.json").read_text())["predictor_groups"]
    specs = plan(groups)
    lock = RESULTS / "heldout-plan.json"
    if lock.exists():
        assert json.loads(lock.read_text()) == specs
    else:
        lock.write_text(json.dumps(specs, indent=2) + "\n")
    split = pd.read_csv(RESULTS / "match-split.csv")
    assert split.match_id.is_unique and split.partition.value_counts().to_dict() == {
        "development": 3600, "test": 635}
    rows = pd.read_csv(ROOT / "data/derived/shot-features-v1.csv.gz")
    assert rows.shot_id.is_unique and set(rows.match_id) <= set(split.match_id)
    rows = rows.join(split.set_index("match_id").partition, on="match_id")
    rows = rows[rows.shot_type.isin(FINAL)].dropna(subset=sum(groups.values(), []))
    dev, test = rows[rows.partition == "development"], rows[rows.partition == "test"]
    assert dev.shot_type.value_counts().to_dict() == {"Open Play": 86549, "Free Kick": 4065}
    assert set(dev.match_id).isdisjoint(test.match_id)
    folder = ROOT / "data/derived/final-models"
    folder.mkdir(exist_ok=True)
    provider = {}
    for match in test.match_id.unique():
        events = json.loads((EVENTS / f"{match}.json").read_text())
        provider.update({e["id"]: e["shot"]["statsbomb_xg"] for e in events if "shot" in e})
    output = []
    for kind in FINAL:
        valid = test[test.shot_type == kind]
        train = dev[dev.shot_type == kind]
        frame = valid[["match_id", "shot_id", "shot_type", "is_goal"]].copy()
        frame["Constant"] = train.is_goal.mean()
        frame["StatsBomb"] = valid.shot_id.map(provider)
        for name, spec in specs.items():
            if spec["shot_type"] != kind:
                continue
            cohort = dev if name == "Pooled" else train
            estimator = next(m for key, _, m in random_candidates(SEED) if key == spec["model"])
            estimator.set_params(**spec["settings"])
            cols = spec["columns"]
            pipeline = make_pipeline(make_transform(cols), estimator)
            pipeline.fit(cohort[cols], cohort.is_goal)
            if name == "XGBoost B":
                assert estimator.get_booster().num_boosted_rounds() == 400
            frame[name] = pipeline.predict_proba(valid[cols])[:, 1]
            joblib.dump(pipeline, folder / (name.replace(" ", "-") + ".joblib"), compress=3)
        long = frame.melt(id_vars=list(frame.columns[:4]), var_name="model", value_name="p")
        assert long.p.between(0, 1).all()
        output.append(long)
    pd.concat(output).to_csv(OUT, index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        predict()
