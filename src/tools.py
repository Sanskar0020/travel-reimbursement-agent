"""
tools.py
Defines the tool functions the agent can call. Kept deliberately lightweight
(no embeddings / vector DB) so the prototype has zero heavy dependencies and
runs fully offline. Policy retrieval uses simple keyword/section matching,
which is sufficient for a small, static policy document of this size.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from langchain_core.tools import tool

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

with open(DATA_DIR / "policy.md", "r") as f:
    POLICY_TEXT = f.read()

with open(DATA_DIR / "limits.json", "r") as f:
    LIMITS = json.load(f)

with open(DATA_DIR / "claim_history.json", "r") as f:
    CLAIM_HISTORY = json.load(f)

# Split the policy doc into sections by "## " headers for lightweight retrieval
_SECTIONS = re.split(r"\n(?=## )", POLICY_TEXT)


@tool
def policy_lookup(topic: str) -> str:
    """Look up relevant travel reimbursement policy text for a given topic
    (e.g. 'receipt requirements', 'duplicate claims', 'approval matrix',
    'category limits', 'rejections', 'policy exceptions'). Returns the most
    relevant policy section(s) as plain text so the agent can ground its
    decision in actual policy language rather than guessing.
    """
    topic_lower = topic.lower()
    scored = []
    for section in _SECTIONS:
        words = set(re.findall(r"[a-z]+", section.lower()))
        topic_words = set(re.findall(r"[a-z]+", topic_lower))
        overlap = len(words & topic_words)
        if overlap > 0:
            scored.append((overlap, section))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return "No directly matching policy section found. Treat as a possible policy exception and consider Manual Review."
    top = [s for _, s in scored[:2]]
    return "\n---\n".join(top)


@tool
def limit_and_receipt_checker(line_items_json: str, trip_type: str) -> str:
    """Check a list of claim line items against per-day category limits and
    receipt requirements. Input line_items_json is a JSON string list of
    objects with keys: category, date, amount, receipt_attached (bool).
    trip_type is 'domestic' or 'international'. Returns a JSON string report
    listing, per line item, whether it is within_limit, the limit_used,
    excess_amount if any, and missing_receipt flag.
    """
    try:
        items = json.loads(line_items_json)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid line_items_json, could not parse."})

    report = []
    for item in items:
        category = item.get("category", "").lower()
        amount = float(item.get("amount", 0))
        receipt = bool(item.get("receipt_attached", False))

        limit_entry = LIMITS["category_limits_per_day"].get(category)
        limit_value = None
        within_limit = True
        excess = 0.0
        unknown_category = limit_entry is None

        if limit_entry is not None:
            limit_value = limit_entry.get(trip_type)
            if limit_value is not None and amount > limit_value:
                within_limit = False
                excess = round(amount - limit_value, 2)

        missing_receipt = (amount > LIMITS["receipt_required_above"]) and not receipt

        non_reimbursable = any(
            kw in json.dumps(item).lower() for kw in LIMITS["non_reimbursable_keywords"]
        )

        report.append({
            "category": category,
            "date": item.get("date"),
            "amount": amount,
            "limit_used": limit_value,
            "within_limit": within_limit,
            "excess_amount": excess,
            "missing_receipt": missing_receipt,
            "unknown_category": unknown_category,
            "non_reimbursable": non_reimbursable,
        })

    return json.dumps(report, indent=2)


@tool
def duplicate_detector(employee_id: str, line_items_json: str) -> str:
    """Check whether any line item in this claim looks like a duplicate of a
    previously submitted claim for the same employee (same date, same
    category, amount within 10%). line_items_json is a JSON string list of
    line item objects with category, date, amount. Returns a JSON string
    list of any likely duplicate matches found, empty list if none.
    """
    try:
        items = json.loads(line_items_json)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid line_items_json, could not parse."})

    window = LIMITS["duplicate_window_pct"]
    matches = []
    for item in items:
        for hist in CLAIM_HISTORY:
            if hist["employee_id"] != employee_id:
                continue
            if hist["date"] != item.get("date"):
                continue
            if hist["category"] != item.get("category", "").lower():
                continue
            amt = float(item.get("amount", 0))
            hist_amt = float(hist["amount"])
            if hist_amt == 0:
                continue
            pct_diff = abs(amt - hist_amt) / hist_amt
            if pct_diff <= window:
                matches.append({
                    "matched_history_claim_id": hist["claim_id"],
                    "category": hist["category"],
                    "date": hist["date"],
                    "claim_amount": amt,
                    "history_amount": hist_amt,
                })
    return json.dumps(matches, indent=2)


@tool
def submission_deadline_checker(submission_date: str, travel_end_date: str) -> str:
    """Check whether a claim was submitted within the allowed 30-day window
    after travel completion. Dates must be in YYYY-MM-DD format. Returns a
    JSON string with days_elapsed and within_deadline (bool).
    """
    try:
        sub = datetime.strptime(submission_date, "%Y-%m-%d")
        end = datetime.strptime(travel_end_date, "%Y-%m-%d")
    except ValueError:
        return json.dumps({"error": "Invalid date format, expected YYYY-MM-DD."})

    days_elapsed = (sub - end).days
    within_deadline = days_elapsed <= LIMITS["claim_submission_deadline_days"]
    return json.dumps({"days_elapsed": days_elapsed, "within_deadline": within_deadline})


@tool
def output_validator(decision_json: str) -> str:
    """Validate a final decision JSON string against the required output
    schema before it is returned to the caller. Required keys: decision,
    approved_amount, deducted_amount, missing_documents, policy_basis,
    confidence, explanation. decision must be one of Approve, Partial
    Approve, Reject, Manual Review. confidence must be a number 0-1.
    Returns a JSON string: {"valid": true} or {"valid": false, "errors": [...]}.
    """
    required_keys = [
        "decision", "approved_amount", "deducted_amount",
        "missing_documents", "policy_basis", "confidence", "explanation"
    ]
    valid_decisions = {"Approve", "Partial Approve", "Reject", "Manual Review"}
    errors = []
    try:
        data = json.loads(decision_json)
    except json.JSONDecodeError:
        return json.dumps({"valid": False, "errors": ["Output is not valid JSON."]})

    for key in required_keys:
        if key not in data:
            errors.append(f"Missing required key: {key}")

    if "decision" in data and data["decision"] not in valid_decisions:
        errors.append(f"decision must be one of {sorted(valid_decisions)}")

    if "confidence" in data:
        try:
            c = float(data["confidence"])
            if not (0 <= c <= 1):
                errors.append("confidence must be between 0 and 1")
        except (ValueError, TypeError):
            errors.append("confidence must be numeric")

    return json.dumps({"valid": len(errors) == 0, "errors": errors})


ALL_TOOLS = [
    policy_lookup,
    limit_and_receipt_checker,
    duplicate_detector,
    submission_deadline_checker,
    output_validator,
]
