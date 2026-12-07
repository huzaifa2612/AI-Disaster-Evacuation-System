from copy import deepcopy
from data import groups, shelters
from map_data import roads
from astar_routing import astar_route, positions
from allocation import allocate_groups
from validation import validate_data


def branch_and_bound(group_list, shelter_list, road_list):
    validate_data(group_list, shelter_list, road_list, positions)
    ordered = sorted(group_list, key=lambda g: (-g["priority"], g["id"]))

    options = {}
    for group in ordered:
        options[group["id"]] = []
        for shelter in shelter_list:
            path, cost = astar_route(road_list, group["area"], shelter["id"])
            if path is not None:
                options[group["id"]].append((cost, shelter["id"], path))
        options[group["id"]].sort()

    best_score = (-1, -1, -1, float("-inf"))
    best_results, best_remaining = [], {}
    stats = {"nodes": 0, "pruned": 0}

    def search(index, remaining, chosen, served, total_cost):
        nonlocal best_score, best_results, best_remaining
        stats["nodes"] += 1

        # Optimistic bound: assume all remaining groups can be served,
        # with zero additional cost, ignoring capacity conflicts.
        upper = served.copy()
        for group in ordered[index:]:
            upper[3 - group["priority"]] += group["people"]

        if tuple(upper) + (-total_cost,) <= best_score:
            stats["pruned"] += 1
            return

        if index == len(ordered):
            # Critical count, High count, Normal count, then lower cost.
            best_score = tuple(served) + (-total_cost,)
            best_results = deepcopy(chosen)
            best_remaining = remaining.copy()
            return

        group = ordered[index]
        record = {
            "group": group["id"], "people": group["people"],
            "shelter": None, "path": None, "cost": None, "reason": None
        }

        # Branch: assign the whole group to each feasible shelter.
        for cost, shelter_id, path in options[group["id"]]:
            if remaining[shelter_id] >= group["people"]:
                next_remaining = remaining.copy()
                next_remaining[shelter_id] -= group["people"]
                next_served = served.copy()
                next_served[3 - group["priority"]] += group["people"]

                assigned = dict(
                    record, shelter=shelter_id, path=path, cost=cost
                )
                search(
                    index + 1, next_remaining, chosen + [assigned],
                    next_served, total_cost + cost * group["people"]
                )

        # Branch: leave this group unallocated.
        search(index + 1, remaining, chosen + [record], served, total_cost)

    capacity = {s["id"]: s["capacity"] for s in shelter_list}
    search(0, capacity, [], [0, 0, 0], 0)

    for item in best_results:
        if item["shelter"] is None:
            if not shelter_list:
                item["reason"] = "No shelters available."
            elif not options[item["group"]]:
                item["reason"] = "No open route to any shelter."
            else:
                item["reason"] = "No reachable shelter can fit the whole group."

    return best_results, best_remaining, stats


if __name__ == "__main__":
    test_shelters = deepcopy(shelters)
    for shelter in test_shelters:
        if shelter["id"] == "S2":
            shelter["capacity"] = 20

    baseline, _ = allocate_groups(groups, test_shelters, roads)
    optimized, remaining, stats = branch_and_bound(
        groups, test_shelters, roads
    )

    print("Test: S2 capacity = 20")
    for name, results in [("Baseline", baseline), ("B&B", optimized)]:
        allocated = sum(
            r["people"] for r in results if r["shelter"] is not None
        )
        unallocated = sum(
            r["people"] for r in results if r["shelter"] is None
        )
        print(f"{name}: allocated={allocated}, unallocated={unallocated}")

    for item in optimized:
        destination = item["shelter"] or "UNALLOCATED"
        print(f'{item["group"]} -> {destination}')

    print("Remaining capacity:", remaining)
    print("Search:", stats)