"""
test_tools_offline.py
Deterministic, offline sanity checks for each tool against all sample
claims. Does NOT require Ollama/an LLM - this only verifies the tool layer
(the "ground truth" the agent reasons over) is correct. Run with:
    PYTHONPATH=src python3 tests/test_tools_offline.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from tools import (  # noqa: E402
    limit_and_receipt_checker,
    duplicate_detector,
    submission_deadline_checker,
    policy_lookup,
    output_validator,
)

BASE_DIR = Path(__file__).resolve().parent.parent
CLAIMS_DIR = BASE_DIR / "claims"

EXPECTED = {
    "claim_1_approve.json": {"any_excess": False, "any_duplicate": False, "within_deadline": True, "any_non_reimbursable": False},
    "claim_2_partial.json": {"any_excess": True, "any_duplicate": False, "within_deadline": True, "any_non_reimbursable": False},
    "claim_3_reject.json": {"any_excess": False, "any_duplicate": False, "within_deadline": False, "any_non_reimbursable": True},
    "claim_4_manual_review_international.json": {"any_excess": False, "any_duplicate": False, "within_deadline": True, "any_non_reimbursable": False},
    "claim_5_manual_review_duplicate.json": {"any_excess": False, "any_duplicate": True, "within_deadline": True, "any_non_reimbursable": False},
}


def run():
    failures = 0
    for fname in sorted(os.listdir(CLAIMS_DIR)):
        claim = json.load(open(CLAIMS_DIR / fname))
        items_json = json.dumps(claim["line_items"])

        limit_report = json.loads(limit_and_receipt_checker.invoke(
            {"line_items_json": items_json, "trip_type": claim["trip_type"]}))
        dup_report = json.loads(duplicate_detector.invoke(
            {"employee_id": claim["employee_id"], "line_items_json": items_json}))
        deadline_report = json.loads(submission_deadline_checker.invoke(
            {"submission_date": claim["submission_date"], "travel_end_date": claim["travel_dates"]["end"]}))

        actual = {
            "any_excess": any(i["excess_amount"] > 0 for i in limit_report),
            "any_duplicate": len(dup_report) > 0,
            "within_deadline": deadline_report["within_deadline"],
            "any_non_reimbursable": any(i["non_reimbursable"] for i in limit_report),
        }

        expected = EXPECTED.get(fname)
        ok = expected == actual
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"[{status}] {fname}: expected={expected} actual={actual}")

    print(f"\n{len(EXPECTED) - failures}/{len(EXPECTED)} claims matched expected tool-layer signals.")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    run()
