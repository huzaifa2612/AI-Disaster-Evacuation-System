from copy import deepcopy
from data import groups, shelters
from map_data import roads
from allocation import allocate_groups

# Fictional simulation rules, not a validated medical triage policy.
RULES = [
    ("R1", {"urgent_medical"}, "urgent_help"),
    ("R2", {"urgent_help"}, "critical"),
    ("R3", {"high_hazard"}, "high"),
    ("R4", {"medium_hazard", "vulnerable"}, "high"),
    ("R5", {"high_hazard", "vulnerable"}, "urgent_help"),
]


def infer_priority(observation):
    if not isinstance(observation, dict):
        raise ValueError("Observation must be a dictionary.")

    if type(observation.get("urgent_medical")) is not bool:
        raise ValueError("urgent_medical must be True or False.")

    if type(observation.get("vulnerable")) is not bool:
        raise ValueError("vulnerable must be True or False.")

    hazard = observation.get("hazard")
    if hazard not in ("low", "medium", "high"):
        raise ValueError("Hazard must be low, medium or high.")

    facts = set()
    if observation["urgent_medical"]:
        facts.add("urgent_medical")
    if observation["vulnerable"]:
        facts.add("vulnerable")
    if hazard == "high":
        facts.add("high_hazard")
    elif hazard == "medium":
        facts.add("medium_hazard")

    trace = []
    changed = True

    # Forward chaining: known facts se naye facts derive karo.
    while changed:
        changed = False

        for rule_id, conditions, conclusion in RULES:
            if conditions.issubset(facts) and conclusion not in facts:
                facts.add(conclusion)
                trace.append(rule_id)
                changed = True

    if "critical" in facts:
        return 3, trace
    if "high" in facts:
        return 2, trace
    return 1, ["R0: normal default"]


if __name__ == "__main__":
    observations = {
        "G1": {"urgent_medical": True, "hazard": "low", "vulnerable": False},
        "G2": {"urgent_medical": False, "hazard": "high", "vulnerable": False},
        "G3": {"urgent_medical": True, "hazard": "low", "vulnerable": False},
    }

    updated_groups = deepcopy(groups)
    labels = {1: "Normal", 2: "High", 3: "Critical"}
    print("Test: G3 needs urgent medical help")

    for group in updated_groups:
        priority, trace = infer_priority(observations[group["id"]])

        # Existing operator-assigned Critical cannot be lowered automatically.
        if group["priority"] == 3 and priority < 3:
            priority = 3
            trace.append("MANUAL: Critical retained")

        group["priority"] = priority
        print(
            f'{group["id"]}: {labels[priority]} | '
            f'Rules: {", ".join(trace)}'
        )

    results, remaining = allocate_groups(updated_groups, shelters, roads)
    for item in results:
        destination = item["shelter"] or "UNALLOCATED"
        print(f'{item["group"]} -> {destination}')

    allocated = sum(
        r["people"] for r in results if r["shelter"] is not None
    )
    unallocated = sum(
        r["people"] for r in results if r["shelter"] is None
    )
    print("Allocated:", allocated)
    print("Unallocated:", unallocated)