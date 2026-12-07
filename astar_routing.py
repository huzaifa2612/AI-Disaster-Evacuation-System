import heapq
import math
from map_data import roads

# Fictional map positions, kilometres mein.
positions = {
    "A": (0, 0),
    "B": (2, 0),
    "C": (4, 0),
    "S1": (1, 2),
    "S2": (4, 2),
}


def astar_route(road_list, start, goal):
    graph = {}

    for road in road_list:
        a, b = road["from"], road["to"]
        distance, risk = road["distance"], road["risk"]

        # Invalid costs reject karo.
        if not math.isfinite(distance) or distance < 0:
            raise ValueError("Distance must be finite and nonnegative.")

        if not math.isfinite(risk) or not 0 <= risk <= 1:
            raise ValueError("Risk must be between 0 and 1.")

        # Heuristic ke liye map ka relationship check karo.
        if math.dist(positions[a], positions[b]) > distance:
            raise ValueError(
                "Road length is shorter than straight-line distance."
            )

        graph.setdefault(a, [])
        graph.setdefault(b, [])

        if not road["blocked"]:
            road_cost = distance + 2 * risk
            graph[a].append((b, road_cost))
            graph[b].append((a, road_cost))

    if start not in graph or goal not in graph:
        return None, float("inf")

    # h(n): current node se shelter ki straight-line distance.
    def heuristic(node):
        return math.dist(positions[node], positions[goal])

    # Queue: f(n), g(n), current node, path.
    queue = [(heuristic(start), 0, start, [start])]
    best_cost = {start: 0}

    while queue:
        _, cost, current, path = heapq.heappop(queue)

        if cost != best_cost[current]:
            continue

        if current == goal:
            return path, cost

        for neighbour, road_cost in graph[current]:
            new_cost = cost + road_cost

            if new_cost < best_cost.get(neighbour, float("inf")):
                best_cost[neighbour] = new_cost
                priority = new_cost + heuristic(neighbour)

                heapq.heappush(
                    queue,
                    (priority, new_cost, neighbour, path + [neighbour])
                )

    return None, float("inf")


if __name__ == "__main__":
    path, cost = astar_route(roads, "A", "S2")

    if path is None:
        print("No open route found.")
    else:
        print("A* route:", " -> ".join(path))
        print(f"Route cost: {cost:.2f}")