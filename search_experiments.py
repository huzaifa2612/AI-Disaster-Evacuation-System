import math
from copy import deepcopy
from data import groups, shelters
from map_data import roads
from astar_routing import positions
from ucs_routing import ucs_route
from validation import validate_data


def build_graph(road_list):
    graph = {}
    for road in road_list:
        a, b = road["from"], road["to"]
        graph.setdefault(a, [])
        graph.setdefault(b, [])
        if not road["blocked"]:
            cost = road["distance"] + 2 * road["risk"]
            graph[a].append((b, cost))
            graph[b].append((a, cost))
    return graph


def dfs_route(road_list, start, goal):
    graph = build_graph(road_list)
    if start not in graph or goal not in graph:
        return None, float("inf")

    stack = [(start, [start], 0)]
    visited = set()

    while stack:
        current, path, cost = stack.pop()
        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            return path, cost

        for neighbour, road_cost in graph[current]:
            if neighbour not in visited:
                stack.append((neighbour, path + [neighbour], cost + road_cost))

    return None, float("inf")


def beam_route(road_list, start, goal, width=2):
    if type(width) is not int or width < 1:
        raise ValueError("Beam width must be a positive integer.")

    graph = build_graph(road_list)
    if start not in graph or goal not in graph:
        return None, float("inf")

    def heuristic(node):
        return math.dist(positions[node], positions[goal])

    frontier = [(heuristic(start), start, [start], 0)]
    visited = set()

    while frontier:
        frontier.sort(key=lambda item: item[0])
        _, current, path, cost = frontier.pop(0)
        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            return path, cost

        for neighbour, road_cost in graph[current]:
            if neighbour not in visited:
                frontier.append((
                    heuristic(neighbour), neighbour,
                    path + [neighbour], cost + road_cost
                ))

        # Limit the global OPEN list, following the supplied slide algorithm.
        frontier = [item for item in frontier if item[1] not in visited]
        frontier.sort(key=lambda item: item[0])
        frontier = frontier[:width]

    return None, float("inf")


def show_result(label, result):
    path, cost = result
    if path is None:
        print(f"{label}: NO ROUTE")
    else:
        print(f'{label}: {" -> ".join(path)} | cost={cost:.2f}')


if __name__ == "__main__":
    validate_data(groups, shelters, roads, positions)
    print("Original map")
    show_result("DFS", dfs_route(roads, "A", "S2"))
    show_result("UCS", ucs_route(roads, "A", "S2"))

    trap = deepcopy(roads)
    for road in trap:
        if {road["from"], road["to"]} in ({"B", "C"}, {"B", "S1"}):
            road["blocked"] = True

    trap.append({
        "from": "S1", "to": "C", "distance": 4,
        "risk": 0.1, "blocked": False
    })
    validate_data(groups, shelters, trap, positions)

    print("Beam trap test")
    show_result("UCS", ucs_route(trap, "A", "S2"))
    show_result("Beam width 1", beam_route(trap, "A", "S2", width=1))
    show_result("Beam width 2", beam_route(trap, "A", "S2", width=2))