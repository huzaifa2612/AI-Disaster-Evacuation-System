from copy import deepcopy
from data import groups, shelters
from map_data import roads
from astar_routing import astar_route, positions
from validation import validate_data

# MIN can choose no closure or one of these declared at-risk roads.
AT_RISK = [("A", "S1"), ("B", "C"), ("C", "S2")]


def new_scenario(group_list, shelter_list, road_list):
    validate_data(group_list, shelter_list, road_list, positions)
    return {
        "waiting": deepcopy(group_list),
        "remaining": {s["id"]: s["capacity"] for s in shelter_list},
        "roads": deepcopy(road_list),
        "served": [0, 0, 0],
        "cost": 0,
        "budget": 1,
        "last": None,
    }


def planner_actions(state):
    actions = []
    ordered = sorted(
        state["waiting"], key=lambda g: (-g["priority"], g["id"])
    )

    for group in ordered:
        for shelter_id in state["remaining"]:
            if state["remaining"][shelter_id] >= group["people"]:
                path, _ = astar_route(
                    state["roads"], group["area"], shelter_id
                )
                if path is not None:
                    actions.append((group["id"], shelter_id))

    return actions + [None]  # None means wait.


def disruption_actions(state):
    if state["budget"] == 0:
        return [None]

    open_edges = {
        frozenset((r["from"], r["to"]))
        for r in state["roads"] if not r["blocked"]
    }
    return [None] + [
        edge for edge in AT_RISK if frozenset(edge) in open_edges
    ]


def simulate_round(state, move, closure):
    if move not in planner_actions(state):
        raise ValueError("Illegal planner move.")
    if closure not in disruption_actions(state):
        raise ValueError("Illegal road disruption.")

    result = deepcopy(state)

    if closure is not None:
        for road in result["roads"]:
            if {road["from"], road["to"]} == set(closure):
                road["blocked"] = True
        result["budget"] -= 1

    if move is None:
        result["last"] = {"status": "WAIT"}
        return result

    group_id, shelter_id = move
    group = next(g for g in result["waiting"] if g["id"] == group_id)

    # Recalculate after the closure, before confirming movement.
    path, cost = astar_route(
        result["roads"], group["area"], shelter_id
    )

    if path is None:
        result["last"] = {"status": "NO_ROUTE", "group": group_id}
        return result

    result["remaining"][shelter_id] -= group["people"]
    result["served"][3 - group["priority"]] += group["people"]
    result["cost"] += cost * group["people"]
    result["waiting"] = [
        g for g in result["waiting"] if g["id"] != group_id
    ]
    result["last"] = {
        "status": "MOVED", "group": group_id,
        "shelter": shelter_id, "path": path, "cost": cost
    }
    return result


def evaluate_state(state):
    return tuple(state["served"]) + (-state["cost"],)


if __name__ == "__main__":
    initial = new_scenario(groups, shelters, roads)
    updated = simulate_round(initial, ("G1", "S1"), ("A", "S1"))

    print("Road closed: A <-> S1")
    print("Outcome:", updated["last"]["status"])
    print("Route:", " -> ".join(updated["last"]["path"]))
    print("Waiting people:", sum(g["people"] for g in updated["waiting"]))
    print("Remaining capacity:", updated["remaining"])
    print("Disruptions left:", updated["budget"])