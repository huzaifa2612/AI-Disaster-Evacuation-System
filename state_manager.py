from copy import deepcopy
from data import groups, shelters
from map_data import roads
from astar_routing import positions
from validation import validate_data
from allocation import allocate_groups


def new_state(group_list, shelter_list, road_list):
    validate_data(group_list, shelter_list, road_list, positions)
    return {
        "groups": deepcopy(group_list),
        "shelters": deepcopy(shelter_list),
        "roads": deepcopy(road_list),
        "arrivals": {},
        "population": sum(g["people"] for g in group_list),
        "version": 0,
        "plan": None,
    }


def occupied_seats(state, shelter_id):
    return sum(
        r["people"] for r in state["arrivals"].values()
        if r["shelter"] == shelter_id
    )


def check_version(state, expected_version):
    if type(expected_version) is not int or expected_version != state["version"]:
        raise ValueError("Stale state version. Refresh before updating.")


def calculate_plan(state):
    available = deepcopy(state["shelters"])
    for shelter in available:
        shelter["capacity"] -= occupied_seats(state, shelter["id"])

    validate_data(state["groups"], available, state["roads"], positions)
    results, remaining = allocate_groups(
        state["groups"], available, state["roads"]
    )
    state["plan"] = {
        "version": state["version"],
        "allocations": results,
        "remaining": remaining,
    }
    return deepcopy(state["plan"])


def set_road_status(state, start, end, blocked, expected_version):
    check_version(state, expected_version)
    if type(blocked) is not bool:
        raise ValueError("blocked must be True or False.")

    updated_roads = deepcopy(state["roads"])
    for road in updated_roads:
        if {road["from"], road["to"]} == {start, end}:
            if road["blocked"] == blocked:
                return

            road["blocked"] = blocked
            validate_data(
                state["groups"], state["shelters"], updated_roads, positions
            )
            state["roads"] = updated_roads
            state["version"] += 1
            state["plan"] = None
            return

    raise ValueError("Road not found.")


def confirm_arrival(state, group_id, expected_version):
    check_version(state, expected_version)

    if group_id in state["arrivals"]:
        raise ValueError("Group has already arrived.")

    plan = state["plan"]
    if plan is None or plan["version"] != state["version"]:
        raise ValueError("Calculate a fresh plan before confirming arrival.")

    assigned = next(
        (r for r in plan["allocations"] if r["group"] == group_id), None
    )
    if assigned is None or assigned["shelter"] is None:
        raise ValueError("Group has no shelter allocation.")

    group = next(
        (g for g in state["groups"] if g["id"] == group_id), None
    )
    if group is None or assigned["people"] != group["people"]:
        raise ValueError("Group data does not match the current plan.")

    shelter_id = assigned["shelter"]
    capacity = next(
        s["capacity"] for s in state["shelters"] if s["id"] == shelter_id
    )
    if occupied_seats(state, shelter_id) + group["people"] > capacity:
        raise ValueError("Shelter capacity exceeded.")

    # Only this explicit event confirms the simulated arrival.
    state["arrivals"][group_id] = deepcopy(assigned)
    state["groups"] = [
        g for g in state["groups"] if g["id"] != group_id
    ]
    state["version"] += 1
    state["plan"] = None


def show_summary(label, plan):
    allocated = sum(
        r["people"] for r in plan["allocations"]
        if r["shelter"] is not None
    )
    unallocated = sum(
        r["people"] for r in plan["allocations"]
        if r["shelter"] is None
    )
    print(
        f"{label}: version={plan['version']}, "
        f"allocated={allocated}, unallocated={unallocated}"
    )


if __name__ == "__main__":
    state = new_state(groups, shelters, roads)
    calculate_plan(state)

    confirm_arrival(state, "G1", expected_version=0)
    after_arrival = calculate_plan(state)
    show_summary("After G1 arrival", after_arrival)

    set_road_status(state, "C", "S2", True, expected_version=1)
    updated = calculate_plan(state)
    show_summary("After road block", updated)

    arrived = sum(r["people"] for r in state["arrivals"].values())
    waiting = sum(g["people"] for g in state["groups"])

    assert arrived + waiting == state["population"]
    assert calculate_plan(state) == updated

    print("Confirmed arrivals:", arrived)
    print("Waiting people:", waiting)
    print("Population total:", arrived + waiting)
    print("Remaining seats:", updated["remaining"])

    try:
        confirm_arrival(state, "G1", expected_version=2)
    except ValueError as error:
        print("Duplicate arrival:", error)