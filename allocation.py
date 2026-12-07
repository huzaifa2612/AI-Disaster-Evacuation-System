from data import groups, shelters
from map_data import roads
from astar_routing import astar_route


def allocate_groups(group_list, shelter_list, road_list):
    # Duplicate IDs aur invalid counts reject karo.
    if len({g["id"] for g in group_list}) != len(group_list):
        raise ValueError("Group IDs must be unique.")

    if len({s["id"] for s in shelter_list}) != len(shelter_list):
        raise ValueError("Shelter IDs must be unique.")

    if any(
        type(g["people"]) is not int or g["people"] <= 0
        for g in group_list
    ):
        raise ValueError("Group sizes must be positive integers.")

    if any(
        type(s["capacity"]) is not int or s["capacity"] < 0
        for s in shelter_list
    ):
        raise ValueError("Capacities must be nonnegative integers.")

    # Original data change kiye baghair available seats track karo.
    remaining = {s["id"]: s["capacity"] for s in shelter_list}
    results = []

    # Bari priority pehle; equal priority par ID se order.
    for group in sorted(
        group_list, key=lambda g: (-g["priority"], g["id"])
    ):
        options = []
        reachable = False

        for shelter in shelter_list:
            path, cost = astar_route(
                road_list, group["area"], shelter["id"]
            )

            if path is not None:
                reachable = True

                if remaining[shelter["id"]] >= group["people"]:
                    options.append((cost, shelter["id"], path))

        result = {
            "group": group["id"],
            "people": group["people"],
            "shelter": None,
            "path": None,
            "cost": None,
            "reason": None,
        }

        if options:
            # Reachable shelters mein minimum-cost option lo.
            cost, shelter_id, path = min(options)
            remaining[shelter_id] -= group["people"]
            result.update(shelter=shelter_id, path=path, cost=cost)

        elif not shelter_list:
            result["reason"] = "No shelters available."

        elif not reachable:
            result["reason"] = "No open route to any shelter."

        else:
            result["reason"] = (
                "No reachable shelter can fit the whole group."
            )

        results.append(result)

    return results, remaining


if __name__ == "__main__":
    results, remaining = allocate_groups(groups, shelters, roads)

    for item in results:
        if item["shelter"] is None:
            print(
                f'{item["group"]} -> UNALLOCATED | '
                f'People: {item["people"]} | {item["reason"]}'
            )
        else:
            print(
                f'{item["group"]} -> {item["shelter"]} | '
                f'People: {item["people"]} | '
                f'Route: {" -> ".join(item["path"])}'
            )

    allocated = sum(
        r["people"] for r in results if r["shelter"] is not None
    )
    unallocated = sum(
        r["people"] for r in results if r["shelter"] is None
    )

    print("Allocated:", allocated)
    print("Unallocated:", unallocated)
    print("Remaining capacity:", remaining)