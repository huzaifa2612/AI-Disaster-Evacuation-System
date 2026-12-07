import re

from live_state import get_live_snapshot


def ask_question(state, question, mode="live"):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if mode == "documents":
        words = set(
            re.findall(r"[a-z0-9]+", question.casefold())
        )
        has_app_id = bool(
            re.search(r"\b(?:s|g)\d+\b", question, re.I)
        )

        current_words = {
            "current", "currently", "now",
            "latest", "abhi", "filhal",
        }
        live_topics = {
            "capacity", "seats", "space", "jagah",
            "shelter", "shelters", "route", "routes",
            "road", "roads", "blocked", "population",
            "waiting", "arrivals", "arrived", "confirmed",
            "allocated", "unallocated", "people",
        }

        if (
            (has_app_id or words & current_words)
            and words & live_topics
        ):
            return {
                "status": "not_found",
                "answer": (
                    "Current shelter, route and population information "
                    "requires live mode. Select live mode for this question."
                ),
                "sources": [],
                "reason": "insufficient_evidence",
                "required_mode": "live",
                "mode": "documents",
            }

        from rag_answer import answer_question

        result = answer_question(question)
        return {**result, "mode": "documents"}

    if mode != "live":
        raise ValueError("Mode must be live or documents.")

    snapshot = get_live_snapshot(state)
    words = set(
        re.findall(r"[a-z0-9]+", question.casefold())
    )

    if words & {"capacity", "seats", "space", "jagah"}:
        ids = {
            sid.upper()
            for sid in re.findall(
                r"\bs\d+\b", question, re.I
            )
        }

        rows = snapshot["shelters"]
        known = {row["id"] for row in rows}

        if ids - known:
            answer = (
                "Unknown shelter: "
                + ", ".join(sorted(ids - known))
            )
            status = "not_found"
        else:
            rows = [
                row for row in rows
                if not ids or row["id"] in ids
            ]

            answer = "\n".join(
                f"{row['id']}: capacity={row['capacity']}, "
                f"confirmed={row['confirmed_people']}, "
                f"physically_free={row['physically_free']}, "
                f"planned={row['planned_waiting_people']}, "
                f"unreserved_after_plan={row['unreserved_after_plan']}"
                for row in rows
            )
            status = "answered"

    elif words & {
        "population", "waiting", "arrivals",
        "confirmed", "unallocated",
    }:
        p = snapshot["population"]

        answer = (
            f"Total={p['total']}; "
            f"confirmed={p['confirmed']}; "
            f"waiting={p['waiting']}; "
            f"planned_waiting={p['planned_waiting']}; "
            f"unallocated_waiting={p['unallocated_waiting']}."
        )
        status = "answered"

    elif words & {"route", "routes"}:
        ids = {
            gid.upper()
            for gid in re.findall(
                r"\bg\d+\b", question, re.I
            )
        }

        waiting_ids = {
            row["group"]
            for row in snapshot["allocations"]
        }
        known = waiting_ids | set(state["arrivals"])

        if ids - known:
            answer = (
                "Unknown group: "
                + ", ".join(sorted(ids - known))
            )
            status = "not_found"
        else:
            lines = []

            for row in snapshot["allocations"]:
                if ids and row["group"] not in ids:
                    continue

                if row["shelter"] is None:
                    lines.append(
                        f"{row['group']}: UNALLOCATED. "
                        f"{row['reason']}"
                    )
                else:
                    lines.append(
                        f"{row['group']} -> {row['shelter']}: "
                        + " -> ".join(row["path"])
                    )

            for gid, arrival in state["arrivals"].items():
                if gid in ids:
                    lines.append(
                        f"{gid}: already arrived at "
                        f"{arrival['shelter']}; no pending route."
                    )

            answer = (
                "\n".join(lines)
                or "No groups are waiting for routes."
            )
            status = "answered"

    elif words & {"blocked", "roads"}:
        links = [
            f"{road['from']} <-> {road['to']}"
            for road in snapshot["blocked_roads"]
        ]

        answer = (
            "Blocked roads: "
            + (", ".join(links) or "None")
        )
        status = "answered"

    else:
        answer = (
            "Supported live queries: capacity S1, "
            "population, route G2, blocked roads."
        )
        status = "not_found"

    return {
        "status": status,
        "answer": answer,
        "mode": "live",
        "sources": [
            {
                "type": "application_state",
                "version": snapshot["version"],
            }
        ],
        "simulation": True,
    }


if __name__ == "__main__":
    from data import groups, shelters
    from map_data import roads
    from state_manager import (
        new_state,
        confirm_arrival,
        set_road_status,
    )

    state = new_state(groups, shelters, roads)

    def show(question):
        result = ask_question(
            state, question, mode="live"
        )
        print("\nQuestion:", question)
        print("Answer:", result["answer"])
        print("Source:", result["sources"][0])

    show("capacity S1")

    confirm_arrival(state, "G1", expected_version=0)
    show("capacity S1")
    show("population")

    set_road_status(
        state, "C", "S2", True, expected_version=1
    )
    show("route G2")
    show("blocked roads")