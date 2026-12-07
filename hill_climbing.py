from copy import deepcopy
from data import groups, shelters
from map_data import roads
from astar_routing import astar_route, positions
from validation import validate_data
from allocation import allocate_groups
from branch_bound import branch_and_bound


def hill_climb_allocate(group_list, shelter_list, road_list):
    validate_data(group_list, shelter_list, road_list, positions)
    ordered = sorted(group_list, key=lambda g: (-g["priority"], g["id"]))
    choices = [None] + [s["id"] for s in shelter_list]
    stats = {"neighbours": 0, "accepted_moves": 0}

    routes = {}
    for group in ordered:
        for shelter in shelter_list:
            routes[group["id"], shelter["id"]] = astar_route(
                road_list, group["area"], shelter["id"]
            )

    def evaluate(assignment):
        remaining = {s["id"]: s["capacity"] for s in shelter_list}
        results, served, total_cost = [], [0, 0, 0], 0

        for group, shelter_id in zip(ordered, assignment):
            path, cost = routes.get((group["id"], shelter_id), (None, None))
            record = {
                "group": group["id"], "people": group["people"],
                "shelter": shelter_id, "path": path,
                "cost": cost, "reason": None
            }

            if shelter_id is not None:
                if path is None or remaining[shelter_id] < group["people"]:
                    return None  # Reject infeasible neighbours.

                remaining[shelter_id] -= group["people"]
                served[3 - group["priority"]] += group["people"]
                total_cost += cost * group["people"]

            results.append(record)

        score = tuple(served) + (-total_cost,)
        return score, results, remaining

    baseline, _ = allocate_groups(group_list, shelter_list, road_list)
    assigned = {r["group"]: r["shelter"] for r in baseline}
    current = [assigned[g["id"]] for g in ordered]
    current_data = evaluate(current)

    while True:
        best, best_data = current, current_data

        # A neighbour changes the shelter choice of exactly one group.
        for index in range(len(current)):
            for shelter_id in choices:
                if shelter_id == current[index]:
                    continue

                candidate = current.copy()
                candidate[index] = shelter_id
                stats["neighbours"] += 1
                candidate_data = evaluate(candidate)

                if candidate_data is not None and candidate_data[0] > best_data[0]:
                    best, best_data = candidate, candidate_data

        if best == current:
            break

        current, current_data = best, best_data
        stats["accepted_moves"] += 1

    _, results, remaining = current_data
    for item in results:
        if item["shelter"] is None:
            reachable = [
                sid for sid in choices if sid is not None
                and routes[item["group"], sid][0] is not None
            ]
            if not shelter_list:
                item["reason"] = "No shelters available."
            elif not reachable:
                item["reason"] = "No open route to any shelter."
            else:
                item["reason"] = "No reachable shelter can fit the whole group."

    return results, remaining, stats


if __name__ == "__main__":
    test_shelters = deepcopy(shelters)
    for shelter in test_shelters:
        if shelter["id"] == "S2":
            shelter["capacity"] = 20

    baseline, _ = allocate_groups(groups, test_shelters, roads)
    hill, _, stats = hill_climb_allocate(groups, test_shelters, roads)
    exact, _, _ = branch_and_bound(groups, test_shelters, roads)

    print("Test: S2 capacity = 20")
    for name, results in [
        ("Baseline", baseline), ("Hill Climbing", hill), ("B&B", exact)
    ]:
        allocated = sum(
            r["people"] for r in results if r["shelter"] is not None
        )
        unallocated = sum(
            r["people"] for r in results if r["shelter"] is None
        )
        print(f"{name}: allocated={allocated}, unallocated={unallocated}")

    print("Hill search:", stats)