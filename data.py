# Har group ek family/unit hai.
# Priority: 3 = Critical, 2 = High, 1 = Normal
groups = [
    {"id": "G1", "area": "A", "people": 20, "priority": 3},
    {"id": "G2", "area": "B", "people": 15, "priority": 2},
    {"id": "G3", "area": "C", "people": 10, "priority": 1},
]

shelters = [
    {"id": "S1", "capacity": 25},
    {"id": "S2", "capacity": 15},
]

# Ye summary sirf file directly run karne par dikhegi.
if __name__ == "__main__":
    total_people = sum(group["people"] for group in groups)
    total_capacity = sum(shelter["capacity"] for shelter in shelters)

    print("Total people:", total_people)
    print("Total shelter capacity:", total_capacity)