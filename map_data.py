# Har road dono directions mein use ho sakti hai.
# distance = kilometres; risk = simulated penalty between 0 and 1.
# blocked: True = band, False = khuli.
roads = [
    {"from": "A", "to": "B", "distance": 2, "risk": 0.2, "blocked": False},
    {"from": "B", "to": "C", "distance": 2, "risk": 0.1, "blocked": False},
    {"from": "A", "to": "S1", "distance": 4, "risk": 0.2, "blocked": False},
    {"from": "B", "to": "S1", "distance": 3, "risk": 0.3, "blocked": False},
    {"from": "C", "to": "S2", "distance": 2, "risk": 0.1, "blocked": False},
    {"from": "B", "to": "S2", "distance": 4, "risk": 0.8, "blocked": True},
]

if __name__ == "__main__":
    for road in roads:
        status = "BLOCKED" if road["blocked"] else "OPEN"
        print(
            f'{road["from"]} <-> {road["to"]}: '
            f'{road["distance"]} km | {status}'
        )