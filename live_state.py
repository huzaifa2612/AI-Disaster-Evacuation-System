from copy import deepcopy

from state_manager import calculate_plan, occupied_seats


def get_live_snapshot(state):
    plan = calculate_plan(state)

    confirmed = sum(
        item["people"]
        for item in state["arrivals"].values()
    )
    waiting = sum(
        group["people"] for group in state["groups"]
    )
    planned = sum(
        item["people"]
        for item in plan["allocations"]
        if item["shelter"] is not None
    )
    unallocated = sum(
        item["people"]
        for item in plan["allocations"]
        if item["shelter"] is None
    )

    if confirmed + waiting != state["population"]:
        raise ValueError("Population count mismatch.")

    if planned + unallocated != waiting:
        raise ValueError("Waiting people count mismatch.")

    shelter_rows = []

    for shelter in state["shelters"]:
        sid = shelter["id"]
        occupied = occupied_seats(state, sid)

        assigned = sum(
            item["people"]
            for item in plan["allocations"]
            if item["shelter"] == sid
        )

        free_now = shelter["capacity"] - occupied
        free_after_plan = free_now - assigned

        if (
            free_after_plan < 0
            or free_after_plan != plan["remaining"][sid]
        ):
            raise ValueError("Shelter capacity mismatch.")

        shelter_rows.append({
            "id": sid,
            "capacity": shelter["capacity"],
            "confirmed_people": occupied,
            "physically_free": free_now,
            "planned_waiting_people": assigned,
            "unreserved_after_plan": free_after_plan,
        })

    return {
        "source": "application_state",
        "simulation": True,
        "version": state["version"],
        "population": {
            "total": state["population"],
            "confirmed": confirmed,
            "waiting": waiting,
            "planned_waiting": planned,
            "unallocated_waiting": unallocated,
        },
        "shelters": shelter_rows,
        "allocations": deepcopy(plan["allocations"]),
        "blocked_roads": [
            {
                "from": road["from"],
                "to": road["to"],
            }
            for road in state["roads"]
            if road["blocked"]
        ],
    }


def show_snapshot(label, snapshot):
    p = snapshot["population"]

    print(f"\n{label} | version={snapshot['version']}")
    print(
        f"People: confirmed={p['confirmed']}, "
        f"waiting={p['waiting']}, "
        f"planned={p['planned_waiting']}, "
        f"unallocated={p['unallocated_waiting']}"
    )

    for shelter in snapshot["shelters"]:
        print(
            f"{shelter['id']}: "
            f"confirmed={shelter['confirmed_people']}, "
            f"free_now={shelter['physically_free']}, "
            f"planned={shelter['planned_waiting_people']}, "
            f"free_after_plan={shelter['unreserved_after_plan']}"
        )


if __name__ == "__main__":
    from data import groups, shelters
    from map_data import roads
    from state_manager import (
        new_state,
        confirm_arrival,
        set_road_status,
    )

    state = new_state(groups, shelters, roads)

    initial = get_live_snapshot(state)
    show_snapshot("Initial state", initial)

    confirm_arrival(
        state,
        "G1",
        expected_version=initial["version"],
    )
    arrived = get_live_snapshot(state)
    show_snapshot("After G1 arrival", arrived)

    set_road_status(
        state,
        "C",
        "S2",
        True,
        expected_version=arrived["version"],
    )
    blocked = get_live_snapshot(state)
    show_snapshot("After road block", blocked)

    assert get_live_snapshot(state) == blocked

    print("\nRepeated snapshot: SAME")
    print("Source: application_state | Simulation only")