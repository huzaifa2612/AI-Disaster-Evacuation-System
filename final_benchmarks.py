"""Controlled toy-map comparisons. Timings describe this computer only."""
import csv
import hashlib
import json
import math
import platform
import statistics
from copy import deepcopy
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED

from data import groups, shelters
from map_data import roads
from routing import bfs_route
from ucs_routing import ucs_route
from astar_routing import astar_route, positions
from greedy_routing import greedy_route
from search_experiments import dfs_route, beam_route
from allocation import allocate_groups
from branch_bound import branch_and_bound
from hill_climbing import hill_climb_allocate
from genetic_allocation import genetic_allocate
from scenario_engine import new_scenario
from minimax_planner import minimax_plan
from alpha_beta_planner import alpha_beta_plan
from validation import validate_data

ROOT = Path(__file__).resolve().parent
SEEDS = (1, 2, 3, 4, 5)
REPEATS = 5


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def edge_costs(links):
    edges = {}
    for road in links:
        if not road["blocked"]:
            value = road["distance"] + 2 * road["risk"]
            edges[road["from"], road["to"]] = value
            edges[road["to"], road["from"]] = value
    return edges


def all_simple_routes(links, start, goal):
    # Independent exhaustive oracle; suitable only for this five-node map.
    edges = edge_costs(links)
    found = []

    def visit(path, cost):
        if path[-1] == goal:
            found.append((path, cost))
            return
        for (a, b), weight in edges.items():
            if a == path[-1] and b not in path:
                visit(path + [b], cost + weight)

    visit([start], 0.0)
    return found


def path_cost(path, links):
    edges = edge_costs(links)
    require(all(edge in edges for edge in zip(path, path[1:])), "Route uses a blocked/missing road.")
    return sum(edges[edge] for edge in zip(path, path[1:]))


def timed(call, batch=1):
    reference = call()  # Untimed warm-up.
    samples = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        for _ in range(batch):
            result = call()
        samples.append((perf_counter_ns() - start) / batch / 1_000_000)
        require(result == reference, "Repeated deterministic call changed its output.")
    return reference, {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples), "max_ms": max(samples),
        "samples_ms": samples, "batch_size": batch,
    }


def plan_score(records, group_list):
    by_id = {g["id"]: g for g in group_list}
    served, person_cost = [0, 0, 0], 0.0
    for row in records:
        if row["shelter"] is not None:
            group = by_id[row["group"]]
            served[3 - group["priority"]] += group["people"]
            person_cost += row["cost"] * group["people"]
    return tuple(served) + (-person_cost,)


def check_plan(records, remaining, group_list, shelter_list, links):
    by_id = {g["id"]: g for g in group_list}
    capacity = {s["id"]: s["capacity"] for s in shelter_list}
    require(len(records) == len(by_id) and {r["group"] for r in records} == set(by_id), "Missing/duplicate group.")
    used = {sid: 0 for sid in capacity}
    for row in records:
        group = by_id[row["group"]]
        require(row["people"] == group["people"], "Group was split or resized.")
        if row["shelter"] is None:
            require(row["path"] is None and row["cost"] is None, "Unallocated group has a route/cost.")
            continue
        require(row["shelter"] in capacity, "Unknown shelter.")
        path = row["path"]
        require(bool(path) and path[0] == group["area"] and path[-1] == row["shelter"], "Wrong route endpoints.")
        require(math.isclose(row["cost"], path_cost(path, links), abs_tol=1e-9), "Wrong route cost.")
        used[row["shelter"]] += row["people"]
    require(set(remaining) == set(capacity), "Remaining-capacity IDs differ.")
    for sid in capacity:
        require(0 <= used[sid] <= capacity[sid], "Shelter capacity exceeded.")
        require(remaining[sid] == capacity[sid] - used[sid], "Remaining capacity mismatch.")
    require(sum(r["people"] for r in records) == sum(g["people"] for g in group_list), "Population mismatch.")


def exhaustive_allocation(group_list, shelter_list, links):
    capacity = {s["id"]: s["capacity"] for s in shelter_list}
    cheapest = {}
    for group in group_list:
        for sid in capacity:
            paths = all_simple_routes(links, group["area"], sid)
            cheapest[group["id"], sid] = min((cost for _, cost in paths), default=math.inf)
    best = None
    for assignment in product([None, *capacity], repeat=len(group_list)):
        used = {sid: 0 for sid in capacity}
        served, cost, feasible = [0, 0, 0], 0.0, True
        for group, sid in zip(group_list, assignment):
            if sid is None:
                continue
            route_cost = cheapest[group["id"], sid]
            used[sid] += group["people"]
            if not math.isfinite(route_cost) or used[sid] > capacity[sid]:
                feasible = False
                break
            served[3 - group["priority"]] += group["people"]
            cost += route_cost * group["people"]
        score = tuple(served) + (-cost,)
        if feasible and (best is None or score > best):
            best = score
    return best


def same_score(a, b):
    return a[:3] == b[:3] and math.isclose(a[3], b[3], abs_tol=1e-9)


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, tuple, dict)) else v for k, v in row.items()})


def package_results():
    archive = ROOT / "final_evaluation_results.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as handle:
        for name in ("final_classification", "final_numeric", "final_benchmarks"):
            folder = ROOT / "models" / name
            for path in sorted(folder.glob("*")):
                if path.is_file() and path.suffix in (".csv", ".json"):
                    handle.write(path, path.relative_to(ROOT).as_posix())
    return archive


def main():
    original = deepcopy((groups, shelters, roads))
    expensive = deepcopy(roads)
    closed = deepcopy(roads)
    trap = deepcopy(roads)
    for road in expensive:
        if {road["from"], road["to"]} == {"A", "B"}:
            road["distance"] = 10
    for road in closed:
        if {road["from"], road["to"]} == {"C", "S2"}:
            road["blocked"] = True
    for road in trap:
        if {road["from"], road["to"]} in ({"B", "C"}, {"B", "S1"}):
            road["blocked"] = True
    trap.append({"from": "S1", "to": "C", "distance": 4, "risk": 0.1, "blocked": False})
    maps = {"normal": roads, "expensive_A_B": expensive, "S2_disconnected": closed, "beam_trap": trap}
    for links in maps.values():
        validate_data(groups, shelters, links, positions)

    route_rows = []
    methods = {"BFS": bfs_route, "DFS": dfs_route, "UCS": ucs_route,
               "A_star": astar_route, "Greedy": greedy_route,
               "Beam_1": lambda r, a, b: beam_route(r, a, b, width=1),
               "Beam_2": lambda r, a, b: beam_route(r, a, b, width=2)}
    for case, links in maps.items():
        paths = all_simple_routes(links, "A", "S2")
        optimum = min((cost for _, cost in paths), default=None)
        min_hops = min((len(path) - 1 for path, _ in paths), default=None)
        for name, method in methods.items():
            before = deepcopy(links)
            result, timing = timed(lambda: method(links, "A", "S2"), batch=100)
            require(links == before, "Router mutated input.")
            path = result if name == "BFS" else result[0]
            cost = path_cost(path, links) if path is not None else None
            if path is not None:
                require(path[0] == "A" and path[-1] == "S2", "Wrong route endpoints.")
                if name != "BFS":
                    require(math.isclose(cost, result[1], abs_tol=1e-9), "Router reports wrong cost.")
            else:
                if name != "BFS":
                    require(math.isinf(result[1]), "No-route sentinel changed.")
            if name in ("UCS", "A_star"):
                require((cost is None and optimum is None) or (cost is not None and optimum is not None and math.isclose(cost, optimum, abs_tol=1e-9)), "Optimal routing check failed.")
            if name == "BFS":
                require((len(path) - 1 if path else None) == min_hops, "BFS fewest-road check failed.")
            route_rows.append({"case": case, "algorithm": name, "path": path, "cost": cost,
                               "exhaustive_min_cost": optimum, **timing})

    cap20 = deepcopy(shelters)
    for shelter in cap20:
        if shelter["id"] == "S2":
            shelter["capacity"] = 20
    cases = [("normal", shelters, roads), ("S2_capacity_20", cap20, roads), ("S2_disconnected", shelters, closed)]
    allocation_rows = []
    for case, available, links in cases:
        optimal = exhaustive_allocation(groups, available, links)
        methods = [("Baseline", None, lambda: allocate_groups(groups, available, links)),
                   ("B_and_B", None, lambda: branch_and_bound(groups, available, links)),
                   ("Hill_climbing", None, lambda: hill_climb_allocate(groups, available, links))]
        methods += [("GA", seed, lambda seed=seed: genetic_allocate(groups, available, links, seed=seed)) for seed in SEEDS]
        for name, seed, method in methods:
            before = deepcopy((groups, available, links))
            result, timing = timed(method)
            require((groups, available, links) == before, "Allocator mutated input.")
            records, remaining = result[:2]
            check_plan(records, remaining, groups, available, links)
            score = plan_score(records, groups)
            matched = same_score(score, optimal)
            require(score[:3] <= optimal[:3] and (score[:3] != optimal[:3] or score[3] <= optimal[3] + 1e-9), "Result exceeds exhaustive reference.")
            if name == "B_and_B":
                require(matched, "B&B differs from exhaustive optimum.")
            allocation_rows.append({"case": case, "algorithm": name, "seed": seed,
                                    "allocated": sum(score[:3]), "unallocated": sum(g["people"] for g in groups) - sum(score[:3]),
                                    "score": score, "exhaustive_optimum": optimal, "matches_optimum": matched,
                                    "stats": result[2] if len(result) == 3 else {}, **timing})

    planner_rows = []
    for depth in (2, 4):
        state = new_scenario(groups, shelters, roads)
        before = deepcopy(state)
        reference = None
        for name, method in [("Minimax", minimax_plan), ("Alpha_beta", alpha_beta_plan)]:
            result, timing = timed(lambda: method(state, depth=depth))
            require(state == before, "Planner mutated input.")
            move, score, stats = result
            if reference is None:
                reference = (move, score)
            else:
                require((move, score) == reference, "Minimax/alpha-beta differ.")
            planner_rows.append({"algorithm": name, "depth_plies": depth, "move": move,
                                 "score": score, **stats, **timing})

    require((groups, shelters, roads) == original, "Original simulation data changed.")
    source_files = [ROOT / name for name in ["data.py", "map_data.py", "routing.py", "ucs_routing.py", "astar_routing.py",
                    "greedy_routing.py", "search_experiments.py", "allocation.py", "branch_bound.py", "hill_climbing.py",
                    "genetic_allocation.py", "scenario_engine.py", "minimax_planner.py", "alpha_beta_planner.py", "validation.py"]]
    source_files.append(Path(__file__).resolve())
    result = {
        "source": "Controlled synthetic toy-map experiment",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "method": {"warmup_calls": 1, "timed_repeats": REPEATS, "GA_seeds": SEEDS,
                   "timing_note": "Elapsed milliseconds per complete function call, including graph construction; hardware-dependent, not a scalability claim.",
                   "allocation_objective": "Lexicographic Critical, High, Normal people served; then lower person-weighted route cost.",
                   "scope": "Four route maps, three allocation scenarios, two even planner depths; limited controlled checks, not a general proof."},
        "source_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        "routing": route_rows, "allocation": allocation_rows, "planners": planner_rows,
        "invariants": "PASS: input immutability, stable repeated outputs, valid routes/costs, whole groups, capacity and population conservation",
        "reference_checks": "PASS: UCS/A* exhaustive route cost, BFS fewest roads, B&B exhaustive assignment score, minimax/alpha-beta agreement",
    }
    folder = ROOT / "models" / "final_benchmarks"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    payload = json.dumps(result, indent=2, allow_nan=False)
    (folder / f"run_{stamp}.json").write_text(payload, encoding="utf-8")
    (folder / "latest_results.json").write_text(payload, encoding="utf-8")
    for name, rows in [("routing", route_rows), ("allocation", allocation_rows), ("planners", planner_rows)]:
        write_csv(folder / f"{name}.csv", rows)

    print("Source: CONTROLLED SYNTHETIC benchmarks")
    print(f"Cases recorded: routing={len(route_rows)}, allocation={len(allocation_rows)}, planner={len(planner_rows)}")
    print("Route/allocation invariants: PASS")
    print("Exhaustive reference comparisons: PASS")
    print("Minimax / Alpha-Beta agreement: PASS")
    print("\nS2 capacity 20 | allocated / unallocated / median_ms")
    for row in allocation_rows:
        if row["case"] == "S2_capacity_20":
            label = row["algorithm"] + (f" seed={row['seed']}" if row["seed"] is not None else "")
            print(f"{label}: {row['allocated']} / {row['unallocated']} / {row['median_ms']:.4f}")
    print("\nDepth 4 | nodes / median_ms")
    for row in planner_rows:
        if row["depth_plies"] == 4:
            print(f"{row['algorithm']}: {row['nodes']} / {row['median_ms']:.4f}")
    print("GA optimum matches:", sum(r["matches_optimum"] for r in allocation_rows if r["algorithm"] == "GA"), "/", len(cases) * len(SEEDS))
    print("Timings describe this small experiment on this computer only.")
    print("Saved in:", folder)
    print("Results ZIP:", package_results())


if __name__ == "__main__":
    main()
