"""Compare shot freeze frames with 360 frames in fully visible regions."""

import argparse
from collections import Counter, defaultdict
import json
from math import dist
from pathlib import Path

from shapely.geometry import Point, Polygon, box

from audit_shot_context import has_xy, load_json, name

POSTS = ((120, 36), (120, 44))
PITCH = box(0, 0, 120, 80)
RADII = (1, 2, 3)
POSITION_TOLERANCE = 1.0
GEOMETRY_TOLERANCE = 1e-6


def player_locations(players, use_360):
    groups = defaultdict(list)
    for player in players:
        location = player.get("location")
        if not has_xy(location) or player.get("actor") or "teammate" not in player:
            continue
        if player["teammate"]:
            group = "teammates"
        elif player.get("keeper") if use_360 else name(player, "position") == "Goalkeeper":
            group = "opposing_goalkeeper"
        else:
            group = "opposing_outfield"
        groups[group].append(tuple(location[:2]))
    return groups


def matching_positions(ordinary, reference):
    """Find the largest one-to-one match between coordinates within tolerance."""
    assigned = {}

    def assign(index, visited):
        for j, location in enumerate(ordinary):
            if j in visited or dist(reference[index], location) > POSITION_TOLERANCE:
                continue
            visited.add(j)
            if j not in assigned or assign(assigned[j], visited):
                assigned[j] = index
                return True
        return False

    return sum(assign(i, set()) for i in range(len(reference)))


def compare(counts, ordinary, reference, in_region):
    for group in ("opposing_outfield", "teammates", "opposing_goalkeeper"):
        local = [xy for xy in ordinary[group] if in_region(xy)]
        visible = [xy for xy in reference[group] if in_region(xy)]
        matched = matching_positions(local, visible)
        counts[f"{group}_ordinary_lower_count"] += len(local) < len(visible)
        counts[f"{group}_equal_count"] += len(local) == len(visible)
        counts[f"{group}_ordinary_higher_count"] += len(local) > len(visible)
        counts[f"{group}_all_360_positions_matched"] += matched == len(visible)
        counts[f"{group}_360_nonempty"] += bool(visible)
        counts[f"{group}_all_360_positions_matched_when_nonempty"] += (
            bool(visible) and matched == len(visible)
        )
        counts[f"{group}_ordinary_empty_360_nonempty"] += not local and bool(visible)


def audit(data):
    totals = Counter()
    regions = defaultdict(Counter)
    by_type = defaultdict(lambda: defaultdict(Counter))
    invalid_files = {}

    for path in sorted((data / "three-sixty").glob("*.json")):
        try:
            frames = {frame["event_uuid"]: frame for frame in load_json(path)}
        except json.JSONDecodeError as error:
            invalid_files[path.name] = str(error)
            continue
        totals["readable_360_files"] += 1
        for event in load_json(data / "events" / path.name):
            if name(event, "type") != "Shot" or event.get("period") == 5:
                continue
            shot = event["shot"]
            frame = frames.get(event["id"])
            if frame is None or not name(shot, "outcome"):
                continue
            totals["matched_shots"] += 1
            coords = frame.get("visible_area") or []
            if len(coords) < 6 or len(coords) % 2:
                totals["missing_or_invalid_visible_area"] += 1
                continue
            visible = Polygon(list(zip(coords[::2], coords[1::2])))
            if not visible.is_valid or visible.area == 0:
                totals["missing_or_invalid_visible_area"] += 1
                continue
            if not has_xy(event.get("location")):
                totals["missing_shot_location"] += 1
                continue
            shooter = tuple(event["location"][:2])
            camera = visible.buffer(GEOMETRY_TOLERANCE)
            triangle = Polygon((shooter, *POSTS))
            reference = player_locations(frame.get("freeze_frame") or [], use_360=True)
            ordinary = player_locations(shot.get("freeze_frame") or [], use_360=False)
            have_ordinary = any(ordinary.values())
            shot_type = name(shot, "type") or "Unknown"
            candidates = []
            if triangle.is_valid and triangle.area > 0:
                lane = triangle.buffer(GEOMETRY_TOLERANCE)
                candidates.append(("shot_triangle", triangle, lambda xy: lane.covers(Point(xy))))
            else:
                totals["degenerate_shot_triangle"] += 1
            for radius in RADII:
                disk = Point(shooter).buffer(radius, quad_segs=64).intersection(PITCH)
                candidates.append((
                    f"pressure_{radius}", disk,
                    lambda xy, r=radius: dist(shooter, xy) <= r + GEOMETRY_TOLERANCE,
                ))

            for label, region, contains in candidates:
                if not camera.covers(region):
                    continue
                for counts in (regions[label], by_type[shot_type][label]):
                    counts["fully_visible"] += 1
                    counts["goals"] += name(shot, "outcome") == "Goal"
                    counts["ordinary_frame_available"] += have_ordinary
                    if have_ordinary:
                        compare(counts, ordinary, reference, contains)
    if not totals["matched_shots"]:
        raise ValueError(f"No eligible shots with matched 360 frames found in {data}")
    return {
        "overall": totals,
        "regions": regions,
        "by_shot_type": by_type,
        "invalid_360_files": invalid_files,
        "pressure_radii_pitch_units": RADII,
        "matching_tolerance_pitch_units": POSITION_TOLERANCE,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="StatsBomb Open Data's data directory")
    args = parser.parse_args()
    print(json.dumps(audit(args.data), indent=2, sort_keys=True))
