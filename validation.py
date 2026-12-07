import math
from data import groups, shelters
from map_data import roads
from astar_routing import positions


def valid_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_data(group_list, shelter_list, road_list, position_map):
    group_ids = [g["id"] for g in group_list]
    shelter_ids = [s["id"] for s in shelter_list]

    if any(
        not isinstance(i, str) or not i.strip()
        for i in group_ids + shelter_ids
    ):
        raise ValueError("IDs must be nonempty strings.")

    if len(group_ids) != len(set(group_ids)):
        raise ValueError("Duplicate group ID.")

    if len(shelter_ids) != len(set(shelter_ids)):
        raise ValueError("Duplicate shelter ID.")

    # Positions mein do valid coordinates hone chahiye.
    for point in position_map.values():
        if (
            not isinstance(point, (tuple, list))
            or len(point) != 2
            or not all(valid_number(v) for v in point)
        ):
            raise ValueError("Each map position needs two finite numbers.")

    for group in group_list:
        if type(group["people"]) is not int or group["people"] <= 0:
            raise ValueError("People count must be a positive integer.")

        if (
            type(group["priority"]) is not int
            or group["priority"] not in (1, 2, 3)
        ):
            raise ValueError("Priority must be 1, 2 or 3.")

        if group["area"] not in position_map:
            raise ValueError("Group area is missing from map positions.")

    for shelter in shelter_list:
        if type(shelter["capacity"]) is not int or shelter["capacity"] < 0:
            raise ValueError("Capacity must be a nonnegative integer.")

        if shelter["id"] not in position_map:
            raise ValueError("Shelter is missing from map positions.")

    seen_roads = set()

    for road in road_list:
        a, b = road["from"], road["to"]

        if a not in position_map or b not in position_map or a == b:
            raise ValueError("Road endpoints are invalid.")

        # A-B aur B-A ek hi undirected road hain.
        edge = frozenset((a, b))

        if edge in seen_roads:
            raise ValueError("Duplicate road.")

        seen_roads.add(edge)

        if type(road["blocked"]) is not bool:
            raise ValueError("Blocked must be True or False.")

        if not valid_number(road["distance"]) or road["distance"] < 0:
            raise ValueError("Road distance must be finite and nonnegative.")

        if not valid_number(road["risk"]) or not 0 <= road["risk"] <= 1:
            raise ValueError("Road risk must be between 0 and 1.")

        if math.dist(position_map[a], position_map[b]) > road["distance"]:
            raise ValueError("Road is shorter than straight-line distance.")


if __name__ == "__main__":
    validate_data(groups, shelters, roads, positions)

    print("Data validation: PASS")
    print(
        f"Groups: {len(groups)} | "
        f"Shelters: {len(shelters)} | Roads: {len(roads)}"
    )