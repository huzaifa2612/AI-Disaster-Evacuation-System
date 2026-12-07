import json
from pathlib import Path

from rag_answer import answer_question

ROOT = Path(__file__).resolve().parent

CASES = [
    (
        "coastal",
        "For coastal flooding, what should I do before flooding begins?",
        "answered",
        ["coastal", "inland"],
    ),
    (
        "flash_flood",
        "Before a flash flood, where should I plan to go?",
        "answered",
        ["higher ground"],
    ),
    (
        "outside_document",
        "What is the capital of France?",
        "not_found",
        [],
    ),
]


def check_response(result, expected_status, required_terms):
    text = result.get("answer", "").casefold()

    if result.get("status") != expected_status:
        return False

    if expected_status == "not_found":
        return not result.get("sources")

    return (
        bool(result.get("sources"))
        and all(term in text for term in required_terms)
    )


if __name__ == "__main__":
    records = []

    for name, question, expected, terms in CASES:
        print(f"\nTEST: {name}", flush=True)

        result = answer_question(question)
        passed = check_response(result, expected, terms)

        print("Question:", question)
        print("Status:", result["status"])
        print("Answer:", result["answer"])
        print("Check:", "PASS" if passed else "FAIL")

        records.append({
            "test": name,
            "question": question,
            "expected_status": expected,
            "required_terms": terms,
            "passed": passed,
            "result": result,
        })

    output = ROOT / "rag_data" / "rag_checks.json"
    output.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    passed = sum(record["passed"] for record in records)

    print(f"\nChecks passed: {passed}/{len(records)}")
    print("Saved:", output)
    print(
        "These are three smoke checks, "
        "not proof of general reliability."
    )