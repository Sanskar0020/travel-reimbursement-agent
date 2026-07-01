"""
agent.py
Builds a LangChain tool-calling agent backed by a local open-source model
(via Ollama). The agent grounds its decisions in policy context and tool
outputs, then is forced through an output_validator pass; if the output is
invalid, missing required evidence, or the agent itself is uncertain, the
claim is routed to Manual Review rather than guessing.
"""

import json
import re
from langchain_ollama import ChatOllama
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tools import ALL_TOOLS, output_validator

SYSTEM_PROMPT = """You are a Travel Reimbursement Approval Agent.

You will receive a travel reimbursement claim as JSON. Before deciding, you MUST:
1. Call policy_lookup for the relevant topics (e.g. category limits, receipt
   requirements, approval matrix, duplicate claims, rejections, policy exceptions)
   to ground your decision in actual policy text.
2. Call limit_and_receipt_checker on the claim's line_items to check limits and
   receipt completeness.
3. Call duplicate_detector to check for likely duplicate line items.
4. Call submission_deadline_checker using the claim's submission_date and the
   travel_dates.end.
5. Only after gathering this evidence, decide.

Decision rules:
- If any line item is a non-reimbursable personal expense (alcohol, mini-bar,
  entertainment, personal guest) -> Reject that portion outright.
- If the claim was submitted after the deadline -> Reject outright.
- If there is a likely duplicate match -> Manual Review.
- If trip_type is international and notes do not mention currency conversion
  -> Manual Review.
- If total claim amount > $1500 -> Manual Review regardless of compliance.
- If any line item has missing_receipt=true and that item's amount is >= $25
  -> Manual Review (do not silently drop it).
- If any category is unknown/unlisted -> Manual Review.
- If everything is within limits, receipts complete, no duplicates, within
  deadline, and total <= $500 -> Approve.
- If amount is between $500-$1500 and only some line items exceed limits ->
  Partial Approve (approve the within-limit portion, deduct the excess).
- If you are not confident given the evidence gathered, choose Manual Review
  rather than guessing. Confidence below 0.6 should always be Manual Review.

After deciding, produce ONLY a final JSON object (no prose, no markdown
fences) with exactly these keys:
{
  "decision": "Approve" | "Partial Approve" | "Reject" | "Manual Review",
  "approved_amount": <number>,
  "deducted_amount": <number>,
  "missing_documents": [<string>, ...],
  "policy_basis": [<string>, ...],   // short references to policy sections/rules used
  "confidence": <number 0-1>,
  "explanation": "<2-4 sentence plain-English explanation>"
}
"""


def _extract_json(text: str) -> str:
    """Pull the first {...} JSON object out of a model response, stripping
    any markdown fences or stray prose around it."""
    text = re.sub(r"```json|```", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def build_agent(model_name: str = "llama3.1", base_url: str = "http://localhost:11434"):
    """Build the LangChain tool-calling AgentExecutor backed by a local
    Ollama model. Swap model_name for any tool-calling-capable model you
    have pulled locally (e.g. 'qwen2.5', 'mistral-nemo')."""
    llm = ChatOllama(model=model_name, base_url=base_url, temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, ALL_TOOLS, prompt)
    return AgentExecutor(agent=agent, tools=ALL_TOOLS, verbose=True, return_intermediate_steps=True)


def evaluate_claim(claim: dict, model_name: str = "llama3.1", base_url: str = "http://localhost:11434") -> dict:
    """Run the agent on a single claim dict and return a validated decision
    dict, with a guaranteed fallback to Manual Review on any failure."""
    executor = build_agent(model_name=model_name, base_url=base_url)

    try:
        result = executor.invoke({"input": json.dumps(claim)})
        raw_output = result["output"]
        decision_json_str = _extract_json(raw_output)

        validation = json.loads(output_validator.invoke({"decision_json": decision_json_str}))

        if not validation.get("valid", False):
            return _manual_review_fallback(
                claim, reason=f"Output failed validation: {validation.get('errors')}"
            )

        decision = json.loads(decision_json_str)
        decision["audit_trail"] = [
            {"tool": step[0].tool, "input": step[0].tool_input}
            for step in result.get("intermediate_steps", [])
        ]
        return decision

    except Exception as e:
        return _manual_review_fallback(claim, reason=f"Agent execution error: {e}")


def _manual_review_fallback(claim: dict, reason: str) -> dict:
    return {
        "decision": "Manual Review",
        "approved_amount": 0,
        "deducted_amount": 0,
        "missing_documents": [],
        "policy_basis": ["Fallback: unable to confidently auto-evaluate"],
        "confidence": 0.0,
        "explanation": f"Claim {claim.get('claim_id', '?')} routed to Manual Review. Reason: {reason}",
        "audit_trail": [],
    }
