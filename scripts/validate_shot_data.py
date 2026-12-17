"""Validate the frozen shot-time features, match split, and a raw-event sample."""

import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path

from audit_shot_context import load_json, name
from prepare_shot_data import (
    COVERAGE, DEPTH, DISK_RADIUS, FIELDS, FOLDS, GOAL_X, GOAL_Y,
    PRESSURE, make_split, match_metadata, positioning,
)


def geometry_checks():
    def player(x, y, teammate=False, position="Center Back"):
        return {
            "location": [x, y], "teammate": teammate,
            "position": {"name": position},
        }

    shooter = (100, 35)
    defender = player(110, 36)
    off_lane_defender = player(100, 34)
    keeper = player(118, 40, position="Goalkeeper")
    teammate = player(110, 36, teammate=True)
    values = positioning(shooter, [defender, keeper, teammate, off_lane_defender])
    reflected = positioning((100, 45), [
        {**p, "location": [p["location"][0], 80 - p["location"][1]]}
        for p in (defender, keeper, teammate, off_lane_defender)
    ])
    assert all(math.isclose(values[key], reflected[key], abs_tol=1e-12)
               for key in COVERAGE)
    assert values[DEPTH] == 2 and values[PRESSURE] == 1
    assert positioning(shooter, [off_lane_defender])["coverage_defenders_whole"] == 0
    assert positioning(shooter, [player(121, 40)])["coverage_defenders_whole"] == 0

    single = positioning(shooter, [defender])
    duplicate = positioning(shooter, [defender, defender, teammate])
    assert single["coverage_defenders_whole"] > 0
    assert single["coverage_defenders_whole"] == duplicate["coverage_defenders_whole"]
    assert single["coverage_defenders_whole"] == duplicate["coverage_teammates_whole"]
    assert single["coverage_defenders_whole"] == duplicate["coverage_all_whole"]
    assert "coverage_goalkeeper_whole" not in single
    assert "coverage_all_whole" not in positioning(shooter, [])
    assert "coverage_all_whole" not in positioning((120, 40), [keeper])

    # Independently intersect a dense angular ray sample with a disk.
    bins = 20_000
    low, high = (math.atan2(y - shooter[1], GOAL_X - shooter[0]) for y in (36, 44))
    dx, dy = (a - b for a, b in zip(defender["location"], shooter))
    hits = 0
    for i in range(bins):
        angle = low + (i + 0.5) / bins * (high - low)
        ux, uy = math.cos(angle), math.sin(angle)
        t = max(0, min(dx * ux + dy * uy, (GOAL_X - shooter[0]) / ux))
        hits += math.hypot(dx - t * ux, dy - t * uy) <= DISK_RADIUS
    assert abs(hits / bins - single["coverage_defenders_whole"]) <= 2 / bins


def validate(data, features, results):
    geometry_checks()
    with (results / "match-split.csv").open(newline="", encoding="utf-8") as file:
        split_rows = list(csv.DictReader(file))
    split = {
        int(row["match_id"]): (row["partition"], int(row["validation_fold"] or 0) or None)
        for row in split_rows
    }
    raw_ids = {int(path.stem) for path in (data / "events").glob("*.json")}
    assert len(split) == len(split_rows) == len(raw_ids) and split.keys() == raw_ids
    assert all((p == "test" and fold is None) or
               (p == "development" and fold in range(1, FOLDS + 1))
               for p, fold in split.values())
    metadata = match_metadata(data)
    metadata.update({match_id: (-1, -1) for match_id in raw_ids - metadata.keys()})
    assert split == make_split(raw_ids, metadata)
    assert all((int(row["competition_id"]), int(row["season_id"]))
               == metadata[int(row["match_id"])] for row in split_rows)
    summary = load_json(results / "shot-preparation.json")
    assert sum(p == "test" for p, _ in split.values()) == round(len(raw_ids) * 0.15)

    audited = load_json(results / "shot-context-audit.json")["by_shot_type"]
    keys = set()
    type_counts, goals, partition_counts = Counter(), Counter(), Counter()
    sample = {}
    missing_counts = Counter()
    with gzip.open(features, "rt", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == FIELDS
        assert set(FIELDS).isdisjoint({
            "statsbomb_xg", "outcome", "end_location", "key_pass_id", "minute",
        })
        for row in reader:
            shot_id, match_id = row["shot_id"], int(row["match_id"])
            assert shot_id not in keys and match_id in split
            keys.add(shot_id)
            kind, goal = row["shot_type"] or "Unknown", int(row["is_goal"])
            assert goal in (0, 1)
            type_counts[kind] += 1
            goals[kind] += goal
            partition, fold = split[match_id]
            label = "test" if partition == "test" else f"validation_fold_{fold}"
            partition_counts[label, f"{kind}_shots"] += 1
            partition_counts[label, f"{kind}_goals"] += goal
            for field in COVERAGE:
                assert not row[field] or 0 <= float(row[field]) <= 1
            if row["coverage_all_whole"]:
                for field in COVERAGE:
                    value = row[field]
                    if value:
                        segment = field.rsplit("_", 1)[-1]
                        assert float(value) <= float(row[f"coverage_all_{segment}"]) + 1e-12
            if row["has_freeze_frame"] == "0":
                assert not any(row[field] for field in COVERAGE + [PRESSURE, DEPTH])
                missing_counts["freeze_frame"] += 1
            if row["has_goalkeeper_location"] == "0":
                assert not row[DEPTH] and not row["coverage_goalkeeper_whole"]
                missing_counts["goalkeeper"] += 1
            if row["goal_angle"]:
                assert 0 < float(row["goal_angle"]) <= math.pi
            else:
                assert float(row["shot_x"]) >= GOAL_X
                missing_counts["goal_angle"] += 1
            assert not row[PRESSURE] or float(row[PRESSURE]) >= 0
            if row["has_freeze_frame"] == "1" and (label, kind) not in sample:
                sample[label, kind] = row

    assert dict(type_counts) == {kind: row["eligible_shots"] for kind, row in audited.items()}
    assert dict(goals) == {kind: row["goals"] for kind, row in audited.items()}
    assert all(partition_counts[label, key] == count
               for label, bucket in summary["partition_shots_and_goals"].items()
               for key, count in bucket.items())
    for row in sample.values():
        events = load_json(data / "events" / f"{row['match_id']}.json")
        event = next(event for event in events if event["id"] == row["shot_id"])
        shot = event["shot"]
        shooter = tuple(event["location"][:2])
        assert tuple(float(row[key]) for key in ("shot_x", "shot_y")) == shooter
        assert int(row["is_goal"]) == (name(shot, "outcome") == "Goal")
        assert row["shot_type"] == name(shot, "type")
        assert math.isclose(float(row["goal_distance"]), math.dist(shooter, (GOAL_X, GOAL_Y)))
        defenders = [p["location"][:2] for p in shot["freeze_frame"]
                     if p["teammate"] is False and name(p, "position") != "Goalkeeper"]
        if defenders:
            assert math.isclose(float(row[PRESSURE]), min(math.dist(shooter, p) for p in defenders))

    print(json.dumps({
        "status": "passed",
        "matches": len(split),
        "shots": len(keys),
        "goals": sum(goals.values()),
        "test_matches": summary["partition_matches"]["test"],
        "raw_events_spot_checked": len(sample),
        "missing_values_observed": missing_counts,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    validate(args.data, args.features, args.results)
