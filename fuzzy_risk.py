from validation import valid_number

# Simulated fuzzy rules: hazard, vulnerability, output risk.
RULES = [
    ("low", "low", "low"),
    ("low", "medium", "medium"),
    ("low", "high", "medium"),
    ("medium", "low", "medium"),
    ("medium", "medium", "medium"),
    ("medium", "high", "high"),
    ("high", "low", "high"),
    ("high", "medium", "high"),
    ("high", "high", "high"),
]


def memberships(value):
    return {
        "low": max(0, (50 - value) / 50),
        "medium": max(0, 1 - abs(value - 50) / 50),
        "high": max(0, (value - 50) / 50),
    }


def fuzzy_risk(hazard, vulnerability):
    for value in (hazard, vulnerability):
        if not valid_number(value) or not 0 <= value <= 100:
            raise ValueError("Inputs must be finite numbers between 0 and 100.")

    hazard_levels = memberships(hazard)
    vulnerable_levels = memberships(vulnerability)
    strengths = {"low": 0, "medium": 0, "high": 0}

    # Mamdani inference: AND = min, rule aggregation = max.
    for hazard_label, vulnerable_label, output_label in RULES:
        activation = min(
            hazard_levels[hazard_label],
            vulnerable_levels[vulnerable_label]
        )
        strengths[output_label] = max(strengths[output_label], activation)

    # Approximate centroid using output samples 0, 1, ... 100.
    numerator = 0
    denominator = 0

    for value in range(101):
        output_levels = memberships(value)
        membership = max(
            min(strengths[label], output_levels[label])
            for label in strengths
        )
        numerator += value * membership
        denominator += membership

    if denominator == 0:
        return None, strengths

    return numerator / denominator, strengths


if __name__ == "__main__":
    print("Fuzzy advisory score (not a probability)")

    for hazard, vulnerability in [(20, 10), (50, 50), (90, 80)]:
        score, strengths = fuzzy_risk(hazard, vulnerability)

        if score is None:
            print("Risk unavailable: no rule coverage.")
        else:
            print(
                f"Hazard={hazard}, vulnerability={vulnerability} "
                f"-> score={score:.2f}"
            )