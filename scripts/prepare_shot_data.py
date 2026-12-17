"""Extract shot-time features and save a reproducible match split."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import random

from audit_shot_context import load_json, name

SOURCE_COMMIT = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
SEED = 522
FOLDS = 5
GOAL_X, GOAL_Y = 120, 40
POSTS = (36, 44)
# NHANES III mean adult male biacromial breadth, scaled by regulation goal width.
DISK_RADIUS = (0.411 / 2) * ((POSTS[1] - POSTS[0]) / 7.32)
GROUPS = ("defenders", "teammates", "goalkeeper", "all")
SEGMENTS = ("whole", "near", "middle", "far")
COVERAGE = [f"coverage_{group}_{segment}" for group in GROUPS for segment in SEGMENTS]
METADATA = ["shot_id", "match_id", "competition_id", "season_id", "is_goal"]
GEOMETRY = ["shot_x", "shot_y", "goal_distance", "goal_angle", "shot_type", "body_part", "technique"]
AVAILABILITY = ["has_freeze_frame", "has_goalkeeper_location"]
DEPTH = "goalkeeper_depth"
PRESSURE = "nearest_defender_distance"
FIELDS = METADATA + GEOMETRY + AVAILABILITY + [DEPTH, PRESSURE] + COVERAGE


def xy(location):
    if isinstance(location, list) and len(location) >= 2 and all(
        isinstance(value, (float, int)) and math.isfinite(value) for value in location[:2]
    ):
        return tuple(location[:2])
    return None


def goal_angle(shooter, y):
    return math.atan2(y - shooter[1], GOAL_X - shooter[0])


def disk_interval(shooter, player, lower, upper):
    """Angular range of rays touching the disk before reaching the goal line."""
    sx, sy = shooter
    px, py = player
    dx, dy = px - sx, py - sy
    distance = math.hypot(dx, dy)
    cuts = [lower, upper]
    if distance >= DISK_RADIUS:
        center = math.atan2(dy, dx)
        half = math.asin(DISK_RADIUS / distance)
        cuts.extend((center - half, center + half))
    x_offset = GOAL_X - px
    if abs(x_offset) <= DISK_RADIUS:
        half_y = math.sqrt(DISK_RADIUS**2 - x_offset**2)
        cuts.extend(goal_angle(shooter, py + offset) for offset in (-half_y, half_y))

    cuts = sorted(cut for cut in cuts if lower <= cut <= upper)
    covered = []
    for left, right in zip(cuts, cuts[1:]):
        if right <= left:
            continue
        angle = (left + right) / 2
        forward = math.cos(angle)
        along = dx * forward + dy * math.sin(angle)
        closest = min(max(along, 0), (GOAL_X - sx) / forward)
        if math.hypot(dx - closest * forward, dy - closest * math.sin(angle)) <= DISK_RADIUS:
            covered.append((left, right))
    return covered


def union_fraction(intervals, lower, upper):
    end = lower
    covered = 0.0
    for start, stop in sorted(intervals):
        start, stop = max(start, lower, end), min(stop, upper)
        if stop > start:
            covered += stop - start
            end = stop
    return min(1.0, covered / (upper - lower))


def positioning(shooter, players):
    groups = defaultdict(list)
    for player in players:
        location = xy(player.get("location"))
        if location is None:
            continue
        if player.get("teammate") is True:
            groups["teammates"].append(location)
        elif player.get("teammate") is False and name(player, "position"):
            group = "goalkeeper" if name(player, "position") == "Goalkeeper" else "defenders"
            groups[group].append(location)

    keepers = groups["goalkeeper"]
    defenders = groups["defenders"]
    values = {
        "has_freeze_frame": int(any(groups.values())),
        "has_goalkeeper_location": int(bool(keepers)),
        DEPTH: abs(GOAL_X - keepers[0][0]) if len(keepers) == 1 else None,
        PRESSURE: min((math.dist(shooter, player) for player in defenders), default=None),
    }
    if not values["has_freeze_frame"] or shooter[0] >= GOAL_X:
        return values

    bounds = [goal_angle(shooter, POSTS[0] + i * (POSTS[1] - POSTS[0]) / 3) for i in range(4)]
    lower, upper = bounds[0], bounds[-1]
    labels = ("near", "middle", "far") if shooter[1] <= GOAL_Y else ("far", "middle", "near")
    regions = {"whole": (lower, upper), **dict(zip(labels, zip(bounds, bounds[1:])))}
    all_intervals = []
    for group in GROUPS[:-1]:
        if group == "goalkeeper" and not keepers:
            continue
        intervals = [
            segment for player in groups[group]
            for segment in disk_interval(shooter, player, lower, upper)
        ]
        all_intervals.extend(intervals)
        for label, region in regions.items():
            values[f"coverage_{group}_{label}"] = union_fraction(intervals, *region)
    for label, region in regions.items():
        values[f"coverage_all_{label}"] = union_fraction(all_intervals, *region)
    return values


def match_metadata(data):
    matches = {}
    for path in sorted((data / "matches").glob("*/*.json")):
        key = int(path.parent.name), int(path.stem)
        for match in load_json(path):
            match_id = match["match_id"]
            if match_id in matches and matches[match_id] != key:
                raise ValueError(f"Conflicting metadata for match {match_id}")
            matches[match_id] = key
    return matches


def make_split(match_ids, metadata):
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for match_id in sorted(match_ids):
        strata[metadata[match_id]].append(match_id)
    # Allocate the exact target number of test matches by largest remainders.
    test_sizes = {key: 15 * len(ids) // 100 for key, ids in strata.items()}
    remainder_order = list(strata)
    rng.shuffle(remainder_order)
    remainder_order.sort(key=lambda key: 15 * len(strata[key]) % 100, reverse=True)
    remaining = round(0.15 * len(match_ids)) - sum(test_sizes.values())
    for key in remainder_order[:remaining]:
        test_sizes[key] += 1

    split = {}
    fold_sizes = [0] * FOLDS
    for key in sorted(strata):
        ids = strata[key]
        rng.shuffle(ids)
        cutoff = test_sizes[key]
        for match_id in ids[:cutoff]:
            split[match_id] = ("test", None)
        fold_order = sorted(range(FOLDS), key=fold_sizes.__getitem__)
        for i, match_id in enumerate(ids[cutoff:]):
            fold = fold_order[i % FOLDS]
            split[match_id] = ("development", fold + 1)
            fold_sizes[fold] += 1
    return split


def shot_rows(paths, metadata):
    for path in paths:
        match_id = int(path.stem)
        competition_id, season_id = metadata[match_id]
        for event in load_json(path):
            if name(event, "type") != "Shot" or event.get("period") not in (1, 2, 3, 4):
                continue
            shot = event["shot"]
            outcome = name(shot, "outcome")
            shooter = xy(event.get("location"))
            if not outcome or shooter is None:
                continue
            yield {
                "shot_id": event["id"],
                "match_id": match_id,
                "competition_id": competition_id,
                "season_id": season_id,
                "is_goal": int(outcome == "Goal"),
                "shot_x": shooter[0],
                "shot_y": shooter[1],
                "goal_distance": math.dist(shooter, (GOAL_X, GOAL_Y)),
                "goal_angle": goal_angle(shooter, POSTS[1]) - goal_angle(shooter, POSTS[0])
                if shooter[0] < GOAL_X else None,
                "shot_type": name(shot, "type"),
                "body_part": name(shot, "body_part"),
                "technique": name(shot, "technique"),
                **positioning(shooter, shot.get("freeze_frame") or []),
            }


def prepare(data, features, results):
    paths = sorted((data / "events").glob("*.json"))
    if not paths:
        raise ValueError(f"No event files found under {data}")
    metadata = match_metadata(data)
    match_ids = [int(path.stem) for path in paths]
    unknown_metadata = sorted(set(match_ids) - metadata.keys())
    for match_id in unknown_metadata:
        metadata[match_id] = (-1, -1)
    split = make_split(match_ids, metadata)
    features.parent.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    partition_matches = Counter()
    for partition, fold in split.values():
        partition_matches[f"validation_fold_{fold}" if fold else partition] += 1
    temporary = features.with_name(features.name + ".tmp")
    with gzip.open(temporary, "wt", newline="", encoding="utf-8", compresslevel=3) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for row in shot_rows(paths, metadata):
            writer.writerow(row)
            partition, fold = split[row["match_id"]]
            label = f"validation_fold_{fold}" if fold else partition
            shot_type = row["shot_type"] or "Unknown"
            counts[label][f"{shot_type}_shots"] += 1
            counts[label][f"{shot_type}_goals"] += row["is_goal"]
    with (results / "match-split.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("match_id", "competition_id", "season_id", "partition", "validation_fold"))
        for match_id, (partition, fold) in sorted(split.items()):
            writer.writerow((match_id, *metadata[match_id], partition, fold))
    summary = {
        "source_commit": SOURCE_COMMIT,
        "seed": SEED,
        "folds": FOLDS,
        "test_fraction_target": 0.15,
        "disk_radius_pitch_units": DISK_RADIUS,
        "matches_without_competition_season_metadata": unknown_metadata,
        "predictor_groups": {
            "geometry_and_attributes": GEOMETRY,
            "pressure": [PRESSURE],
            "goalkeeper_depth": [DEPTH],
            "coverage_whole_goal": [c for c in COVERAGE if c.endswith("_whole")],
            "coverage_goal_thirds": [c for c in COVERAGE if not c.endswith("_whole")],
        },
        "availability_fields": AVAILABILITY,
        "partition_matches": partition_matches,
        "partition_shots_and_goals": counts,
    }
    (results / "shot-preparation.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.features, args.results)
