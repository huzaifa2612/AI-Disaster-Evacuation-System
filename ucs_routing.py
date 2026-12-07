import heapq
from map_data import roads


def ucs_route(road_list, start, goal):
    graph = {}

    # Har khuli road ka cost calculate karo.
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

    # Queue mein: total cost, current node, complete path.
    queue = [(0, start, [start])]
    best_cost = {start: 0}

    while queue:
        cost, current, path = heapq.heappop(queue)

        # Purani, mehngi queue entry ko skip karo.
        if cost != best_cost[current]:
            continue

        if current == goal:
            return path, cost

        for neighbour, road_cost in graph[current]:
            new_cost = cost + road_cost

            if new_cost < best_cost.get(neighbour, float("inf")):
                best_cost[neighbour] = new_cost
                heapq.heappush(
                    queue,
                    (new_cost, neighbour, path + [neighbour])
                )

    return None, float("inf")


if __name__ == "__main__":
    path, cost = ucs_route(roads, "A", "S2")

    if path is None:
        print("No open route found.")
    else:
        print("UCS route:", " -> ".join(path))
        print(f"Route cost: {cost:.2f}")