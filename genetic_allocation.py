import random
from copy import deepcopy
from data import groups, shelters
from map_data import roads
from astar_routing import astar_route, positions
from validation import validate_data
from branch_bound import branch_and_bound


def genetic_allocate(group_list, shelter_list, road_list, seed=1):
    validate_data(group_list, shelter_list, road_list, positions)
    rng = random.Random(seed)
    ordered = sorted(group_list, key=lambda g: (-g["priority"], g["id"]))
    choices = [None] + [s["id"] for s in shelter_list]
    stats = {"seed": seed, "generations": 60, "evaluations": 0}

    routes = {}
    for group in ordered:
        for shelter in shelter_list:
            routes[group["id"], shelter["id"]] = astar_route(
                road_list, group["area"], shelter["id"]
            )

    def decode(chromosome):
        remaining = {s["id"]: s["capacity"] for s in shelter_list}
        results = []

        for group, shelter_id in zip(ordered, chromosome):
            path, cost = routes.get((group["id"], shelter_id), (None, None))
            result = {
                "group": group["id"], "people": group["people"],
                "shelter": None, "path": None, "cost": None, "reason": None
            }

            # Infeasible gene becomes unallocated; never exceed capacity.
            if path is not None and remaining[shelter_id] >= group["people"]:
                remaining[shelter_id] -= group["people"]
                result.update(shelter=shelter_id, path=path, cost=cost)

            results.append(result)

        return results, remaining

    def fitness(chromosome):
        stats["evaluations"] += 1
        results, _ = decode(chromosome)
        served = [0, 0, 0]
        total_cost = 0

        for group, result in zip(ordered, results):
            if result["shelter"] is not None:
                served[3 - group["priority"]] += group["people"]
                total_cost += result["cost"] * group["people"]

        return tuple(served) + (-total_cost,)

    # Each gene is a shelter ID or None, one gene per group.
    population = [
        [rng.choice(choices) for group in ordered]
        for _ in range(30)
    ]

    for _ in range(60):
        population.sort(key=fitness, reverse=True)
        next_population = [population[0][:], population[1][:]]

        while len(next_population) < 30:
            # Selection: choose the best of three random candidates.
            parent1 = max(rng.sample(population, 3), key=fitness)
            parent2 = max(rng.sample(population, 3), key=fitness)

            # Crossover: combine parts of two parents.
            cut = rng.randrange(1, len(ordered)) if len(ordered) > 1 else 1
            child = parent1[:cut] + parent2[cut:]

            # Mutation: randomly change individual shelter choices.
            for index in range(len(child)):
                if rng.random() < 0.15:
                    child[index] = rng.choice(choices)

            next_population.append(child)

        population = next_population

    best = max(population, key=fitness)
    results, remaining = decode(best)

    for item in results:
        if item["shelter"] is not None:
            continue

        reachable = [
            sid for sid in choices if sid is not None
            and routes[item["group"], sid][0] is not None
        ]

        if not shelter_list:
            item["reason"] = "No shelters available."
        elif not reachable:
            item["reason"] = "No open route to any shelter."
        elif not any(remaining[sid] >= item["people"] for sid in reachable):
            item["reason"] = "No reachable shelter can fit the whole group."
        else:
            item["reason"] = "Not selected by GA within its search budget."

    return results, remaining, stats


if __name__ == "__main__":
    test_shelters = deepcopy(shelters)
    for shelter in test_shelters:
        if shelter["id"] == "S2":
            shelter["capacity"] = 20

    # B&B is used only as an independent comparison.
    reference, _, _ = branch_and_bound(groups, test_shelters, roads)
    reference_count = sum(
        r["people"] for r in reference if r["shelter"] is not None
    )
    print("Test: S2 capacity = 20")
    print("B&B allocated:", reference_count)

    for seed in (1, 2, 3):
        results, remaining, stats = genetic_allocate(
            groups, test_shelters, roads, seed=seed
        )
        allocated = sum(
            r["people"] for r in results if r["shelter"] is not None
        )
        unallocated = sum(
            r["people"] for r in results if r["shelter"] is None
        )
        print(
            f"GA seed {seed}: allocated={allocated}, "
            f"unallocated={unallocated}"
        )