import heapq
import math
from map_data import roads
from astar_routing import positions, astar_route


def greedy_route(road_list, start, goal):
    graph = {}

    for road in road_list:
        a, b = road["from"], road["to"]
        graph.setdefault(a, [])
        graph.setdefault(b, [])

        if not road["blocked"]:
            cost = road["distance"] + 2 * road["risk"]
            graph[a].append((b, cost))
            graph[b].append((a, cost))

    if start not in graph or goal not in graph:
        return None, float("inf")

    def heuristic(node):
        return math.dist(positions[node], positions[goal])

    # Greedy mein queue ki main priority sirf h(n) hai.
    queue = [(heuristic(start), 0, start, [start])]
    visited = set()

    while queue:
        _, cost, current, path = heapq.heappop(queue)

        if current in visited:
            continue

        visited.add(current)

        if current == goal:
            return path, cost

        for neighbour, road_cost in graph[current]:
            if neighbour not in visited:
                heapq.heappush(
                    queue,
                    (
                        heuristic(neighbour),
                        cost + road_cost,
                        neighbour,
                        path + [neighbour]
                    )
                )

    return None, float("inf")


if __name__ == "__main__":
    # Comparison ke liye map ki separate copy banao.
    test_roads = [road.copy() for road in roads]

    for road in test_roads:
        if road["from"] == "A" and road["to"] == "B":
            road["distance"] = 10

    print("Test: A-B distance = 10 km")

    for name, algorithm in [
        ("Greedy", greedy_route),
        ("A*", astar_route)
    ]:
        path, cost = algorithm(test_roads, "A", "S2")

        if path is None:
            print(f"{name}: No open route found.")
        else:
            print(
                f'{name}: {" -> ".join(path)} | cost = {cost:.2f}'
            )