"""Count available shot-time and prior-event context in StatsBomb Open Data."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def name(event, field):
    return (event.get(field) or {}).get("name")


def has_xy(location):
    return len(location or []) >= 2 and all(
        isinstance(value, (int, float)) for value in location[:2]
    )


def audit(data):
    totals = Counter()
    shot_types = defaultdict(Counter)
    unreadable_360_files = {}
    event_files = sorted((data / "events").glob("*.json"))
    if not event_files:
        raise ValueError(f"No event files found under {data / 'events'}")

    for path in event_files:
        events = load_json(path)
        by_id = {event["id"]: event for event in events}
        frame_file = data / "three-sixty" / path.name
        frames = {}
        if frame_file.is_file():
            try:
                frames = {frame["event_uuid"]: frame for frame in load_json(frame_file)}
            except json.JSONDecodeError as error:
                unreadable_360_files[frame_file.name] = str(error)
        totals["event_files"] += 1
        totals["matches_with_360_file"] += frame_file.is_file()
        last_in_possession = {}

        for event in sorted(events, key=lambda item: item["index"]):
            possession = event.get("possession")
            possession_key = (event.get("period"), possession)
            previous = last_in_possession.get(possession_key)
            if possession is not None:
                last_in_possession[possession_key] = event
            if name(event, "type") != "Shot":
                continue
            if event.get("period") == 5:
                totals["shootout_shots_excluded"] += 1
                continue

            shot = event["shot"]
            outcome = name(shot, "outcome")
            if not outcome:
                totals["shots_without_outcome_excluded"] += 1
                continue

            group = shot_types[name(shot, "type") or "Unknown"]
            players = [
                player for player in shot.get("freeze_frame") or []
                if has_xy(player.get("location"))
            ]
            defenders = [
                player for player in players
                if player.get("teammate") is False
                and name(player, "position") not in (None, "Goalkeeper")
            ]
            goalkeeper = any(
                player.get("teammate") is False
                and name(player, "position") == "Goalkeeper"
                for player in players
            )
            teammate = any(player.get("teammate") is True for player in players)
            location = has_xy(event.get("location"))
            linked = by_id.get(shot.get("key_pass_id"))
            prior_pass = bool(
                linked and name(linked, "type") == "Pass"
                and linked["index"] < event["index"]
            )
            frame = frames.get(event["id"])
            indicators = {
                "eligible_shots": True,
                "goals": outcome == "Goal",
                "shot_xy": location,
                "shot_freeze_frame_with_player_xy": bool(players),
                "shot_xy_and_outfield_defender_xy": location and bool(defenders),
                "shot_xy_and_goalkeeper_xy": location and goalkeeper,
                "shot_xy_and_defender_and_goalkeeper_xy": (
                    location and bool(defenders) and goalkeeper
                ),
                "shot_xy_and_teammate_xy": location and teammate,
                "shot_xy_defender_goalkeeper_and_teammate_xy": (
                    location and bool(defenders) and goalkeeper and teammate
                ),
                "previous_event_in_same_possession": previous is not None,
                "linked_prior_pass": prior_pass,
                "linked_prior_pass_with_origin_xy": (
                    prior_pass and has_xy(linked.get("location"))
                ),
                "shot_xy_defender_and_linked_prior_pass": (
                    location and bool(defenders) and prior_pass
                ),
                "shot_xy_defender_and_previous_possession_event": (
                    location and bool(defenders) and previous is not None
                ),
                "shot_in_match_with_360_file": frame_file.is_file(),
                "matching_360_frame": frame is not None,
                "goal_with_matching_360_frame": outcome == "Goal" and frame is not None,
                "matching_360_frame_and_linked_prior_pass": (
                    frame is not None and prior_pass
                ),
                "goal_with_shot_xy_and_outfield_defender_xy": (
                    outcome == "Goal" and location and bool(defenders)
                ),
                "matching_360_frame_with_visible_area": bool(
                    frame and frame.get("visible_area")
                ),
            }
            for key, available in indicators.items():
                totals[key] += available
                group[key] += available

    return {
        "overall": totals,
        "by_shot_type": shot_types,
        "unreadable_360_files": unreadable_360_files,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="StatsBomb Open Data's data directory")
    args = parser.parse_args()
    print(json.dumps(audit(args.data), indent=2, sort_keys=True))
