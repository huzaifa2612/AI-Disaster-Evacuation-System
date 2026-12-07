from data import groups, shelters
from map_data import roads
from scenario_engine import (
    new_scenario, planner_actions, disruption_actions,
    simulate_round, evaluate_state
)
from minimax_planner import minimax_plan


def alpha_beta_plan(state, depth=4):
    if type(depth) is not int or depth < 0 or depth % 2 != 0:
        raise ValueError("Depth must be a nonnegative even integer.")

    stats = {"nodes": 0, "leaves": 0, "cutoffs": 0}

    def max_value(current, remaining_depth, alpha, beta):
        stats["nodes"] += 1

        if remaining_depth == 0 or not current["waiting"]:
            stats["leaves"] += 1
            return evaluate_state(current), None

        best_value = None
        best_move = None

        for move in planner_actions(current):
            value = min_value(
                current, move, remaining_depth - 1, alpha, beta
            )

            if best_value is None or value > best_value:
                best_value, best_move = value, move

            if alpha is None or best_value > alpha:
                alpha = best_value

            if beta is not None and alpha >= beta:
                stats["cutoffs"] += 1
                break

        return best_value, best_move

    def min_value(current, move, remaining_depth, alpha, beta):
        stats["nodes"] += 1
        worst_value = None

        for closure in disruption_actions(current):
            next_state = simulate_round(current, move, closure)
            value, _ = max_value(
                next_state, remaining_depth - 1, alpha, beta
            )

            if worst_value is None or value < worst_value:
                worst_value = value

            if beta is None or worst_value < beta:
                beta = worst_value

            if alpha is not None and alpha >= beta:
                stats["cutoffs"] += 1
                break

        return worst_value

    # None represents an unbounded alpha or beta.
    value, move = max_value(state, depth, None, None)
    return move, value, stats


if __name__ == "__main__":
    state = new_scenario(groups, shelters, roads)
    move1, value1, stats1 = minimax_plan(state, depth=4)
    move2, value2, stats2 = alpha_beta_plan(state, depth=4)

    assert move1 == move2, "Best moves differ."
    assert value1 == value2, "Root scores differ."

    print("Minimax move:", move1)
    print("Alpha-Beta move:", move2)
    print("Same move and score:", move1 == move2 and value1 == value2)
    print("Minimax nodes:", stats1["nodes"])
    print("Alpha-Beta nodes:", stats2["nodes"])
    print("Alpha-Beta cutoffs:", stats2["cutoffs"])