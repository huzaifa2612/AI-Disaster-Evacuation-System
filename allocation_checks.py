from copy import deepcopy
from data import groups, shelters
from map_data import roads
from allocation import allocate_groups


def check_plan(label, group_list, shelter_list, road_list, expected):
    original = deepcopy((group_list, shelter_list, road_list))
    results, remaining = allocate_groups(
        group_list, shelter_list, road_list
    )

    allocated = sum(
        r["people"] for r in results if r["shelter"] is not None
    )
    unallocated = sum(
        r["people"] for r in results if r["shelter"] is None
    )

    # Total people preserve hone chahiye.
    assert allocated + unallocated == sum(
        g["people"] for g in group_list
    )
    assert (allocated, unallocated) == expected

    # Har group exactly ek baar result mein hona chahiye.
    by_id = {g["id"]: g for g in group_list}
    assert len(results) == len(by_id)
    assert {r["group"] for r in results} == set(by_id)

    # Shelter capacity aur remaining seats check karo.
    for shelter in shelter_list:
        used = sum(
            r["people"] for r in results
            if r["shelter"] == shelter["id"]
        )
        assert 0 <= used <= shelter["capacity"]
        assert remaining[shelter["id"]] == shelter["capacity"] - used

    # Sirf khuli roads allowed hain.
    open_edges = set()
    for road in road_list:
        if not road["blocked"]:
            open_edges.add((road["from"], road["to"]))
            open_edges.add((road["to"], road["from"]))

    for result in results:
        assert result["people"] == by_id[result["group"]]["people"]

        if result["shelter"] is None:
            assert result["reason"] and result["path"] is None
        else:
            path = result["path"]
            assert path[0] == by_id[result["group"]]["area"]
            assert path[-1] == result["shelter"]
            assert all(
                edge in open_edges
                for edge in zip(path, path[1:])
            )

    # Repeat planning se result/data change nahi hona chahiye.
    assert allocate_groups(
        group_list, shelter_list, road_list
    ) == (results, remaining)
    assert (group_list, shelter_list, road_list) == original

    print(
        f"{label}: PASS | Allocated: {allocated} | "
        f"Unallocated: {unallocated}"
    )


if __name__ == "__main__":
    check_plan("Normal map", groups, shelters, roads, (35, 10))

    closed_roads = deepcopy(roads)
    for road in closed_roads:
        if {road["from"], road["to"]} == {"C", "S2"}:
            road["blocked"] = True

    check_plan(
        "S2 disconnected", groups, shelters, closed_roads, (20, 25)
    )

    larger_shelters = deepcopy(shelters)
    for shelter in larger_shelters:
        if shelter["id"] == "S2":
            shelter["capacity"] = 25

    check_plan(
        "S2 capacity increased", groups, larger_shelters, roads, (45, 0)
    )

    print("All allocation checks passed.")