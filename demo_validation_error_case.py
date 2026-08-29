"""
demo_validation_error_case.py
------------------------------
Standalone demonstration of tools/validation_tool.py's error-handling path,
satisfying the project brief's requirement for "at least one
validation/error case" demonstration -- independent of any LLM call, so it
needs no API key and always produces the same output.

This does NOT simulate an LLM. It constructs a deliberately malformed JSON
string -- the exact kind of mistake a real LLM can plausibly make (an
out-of-range score, and a missing criterion) -- and shows
validate_and_normalize() catching both issues before they ever reach the
Ranking Tool. This is a direct stress-test of the safety net, which is
arguably a clearer demonstration than waiting for a live model to happen
to make a mistake.

Run: python demo_validation_error_case.py
"""

import json
from database.db_setup import init_db, get_active_criteria
from tools import validation_tool


def main():
    init_db()
    active_criteria = get_active_criteria()

    print("=== Active criteria (source of truth for validation) ===")
    for c in active_criteria:
        print(f"  id={c['criterion_id']}  {c['name']!r}  weight={c['weight']}%  max_score={c['max_score']}")
    print()

    # A deliberately malformed "raw LLM response" -- the kind of mistake a
    # real model can plausibly make:
    #   1. "Security & Compliance" (criterion_id=4) scored 15, above its
    #      max_score of 10.
    #   2. "Support & Experience" (criterion_id=5) is missing entirely.
    malformed_raw_response = json.dumps({
        "supplier_name": "Demo Supplier",
        "criteria": [
            {"criterion_id": 1, "score": 8, "max_score": 10,
             "justification": "Strong architecture description.",
             "evidence": "Mentions microservices and load testing."},
            {"criterion_id": 2, "score": 7, "max_score": 10,
             "justification": "Clear phased plan.",
             "evidence": "Four-phase delivery schedule."},
            {"criterion_id": 3, "score": 6, "max_score": 10,
             "justification": "Pricing itemized but high.",
             "evidence": "Price table shows total cost."},
            {"criterion_id": 4, "score": 15, "max_score": 10,
             "justification": "Certifications look strong.",
             "evidence": "SOC 2 and ISO 27001 mentioned."},
            # criterion_id 5 is missing on purpose
        ],
        "risks": ["Schedule risk if credentials are delayed"],
        "overall_summary": "A strong proposal overall.",
    })

    print("=== Deliberately malformed input (simulating a real LLM mistake) ===")
    print(malformed_raw_response)
    print()

    normalized, warnings = validation_tool.validate_and_normalize(
        malformed_raw_response, active_criteria, "Demo Supplier"
    )

    print("=== Validation Tool warnings raised ===")
    if not warnings:
        print("  (none -- this should not happen for this deliberately broken input)")
    for w in warnings:
        print(f"  - {w}")
    print()

    print("=== Normalized output the Ranking Tool actually receives ===")
    for c in normalized:
        print(f"  {c['name']:25s} score={c['score']:>5}/{c['max_score']}  "
              f"(clipped/defaulted safely, never exceeds max_score)")
    print()

    assert len(warnings) == 2, f"Expected exactly 2 warnings, got {len(warnings)}"
    assert any("exceeded max_score" in w for w in warnings), "Expected an out-of-range warning"
    assert any("missing from LLM output" in w for w in warnings), "Expected a missing-criterion warning"
    assert all(c["score"] <= c["max_score"] for c in normalized), "A score still exceeds max_score!"

    print("CONFIRMED: both deliberate errors were caught and safely handled --")
    print("the out-of-range score was clipped to max_score, and the missing")
    print("criterion was defaulted to 0 and flagged for manual review. Neither")
    print("bad value reaches tools/ranking_tool.py.")


if __name__ == "__main__":
    main()
