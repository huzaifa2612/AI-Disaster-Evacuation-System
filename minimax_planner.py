from data import groups, shelters
from map_data import roads
from scenario_engine import (
    new_scenario, planner_actions, disruption_actions,
    simulate_round, evaluate_state
)


def minimax_plan(state, depth=4):
    if type(depth) is not int or depth < 0 or depth % 2 != 0:
        raise ValueError("Depth must be a nonnegative even integer.")

    stats = {"nodes": 0, "leaves": 0}

    def max_value(current, remaining_depth):
        stats["nodes"] += 1

        if remaining_depth == 0 or not current["waiting"]:
            stats["leaves"] += 1
            return evaluate_state(current), None

        best_value = None
        best_move = None

        for move in planner_actions(current):
            value = min_value(current, move, remaining_depth - 1)

            if best_value is None or value > best_value:
                best_value = value
                best_move = move

        return best_value, best_move

    def min_value(current, move, remaining_depth):
        stats["nodes"] += 1
        worst_value = None

        for closure in disruption_actions(current):
            next_state = simulate_round(current, move, closure)
            value, _ = max_value(next_state, remaining_depth - 1)

            if worst_value is None or value < worst_value:
                worst_value = value

        return worst_value

    value, move = max_value(state, depth)
    return move, value, stats


if __name__ == "__main__":
    state = new_scenario(groups, shelters, roads)
    move, value, stats = minimax_plan(state, depth=4)

    print("Depth: 4 plies (2 rounds)")
    print("Best move:", move)
    print("Worst-case served (Critical, High, Normal):", value[:3])
    print(f"Worst-case person-cost: {-value[3]:.2f}")
    print("Search:", stats)