from collections import deque
from map_data import roads


def bfs_route(road_list, start, goal):
    graph = {}

    # Khuli roads ko dono directions mein connect karo.
    for road in road_list:
        a, b = road["from"], road["to"]
        graph.setdefault(a, [])
        graph.setdefault(b, [])

        if not road["blocked"]:
            graph[a].append(b)
            graph[b].append(a)

    if start not in graph or goal not in graph:
        return None

    # Queue pehle aaye hue path ko pehle explore karti hai.
    queue = deque([[start]])
    visited = {start}

    while queue:
        path = queue.popleft()
        current = path[-1]

        if current == goal:
            return path

        for neighbour in graph[current]:
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(path + [neighbour])

    return None


if __name__ == "__main__":
    path = bfs_route(roads, "A", "S2")

    if path is None:
        print("No open route found.")
    else:
        print("BFS route:", " -> ".join(path))
        print("Roads used:", len(path) - 1)