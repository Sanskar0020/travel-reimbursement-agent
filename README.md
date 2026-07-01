# Travel Reimbursement Approval Agent

A working prototype of an AI-assisted agent that evaluates travel reimbursement
claims against a mock company policy and returns a structured, validated
decision: **Approve**, **Partial Approve**, **Reject**, or **Manual Review**.

Built with **LangChain** (tool-calling agent) running against a **local,
open-source LLM via Ollama** — no API keys, no cost, fully offline.

## 1. Architecture

```
claims/*.json        <- sample reimbursement claims (intake)
data/policy.md        <- mock travel policy (grounding context)
data/limits.json       <- machine-readable limit/approval-matrix table
data/claim_history.json <- mock prior claims, for duplicate detection
src/tools.py          <- 5 tools the agent can call
src/agent.py          <- LangChain tool-calling agent + structured output + validation
src/app.py            <- Streamlit UI
tests/test_tools_offline.py <- deterministic, LLM-free tests of the tool layer
sample_outputs/        <- example decisions for all 5 sample claims
```

### Agent workflow
1. Claim JSON comes in (file upload, paste, or future API call).
2. The agent (LLM) decides which tools to call and in what order — it is
   instructed to always check policy text, limits/receipts, duplicates, and
   the submission deadline before deciding (it is not hard-coded into a fixed
   pipeline; it's a real tool-calling loop).
3. The agent reasons over the combined tool outputs + policy text and drafts
   a decision.
4. The draft decision is run through `output_validator`, which enforces the
   required JSON schema (decision, approved_amount, deducted_amount,
   missing_documents, policy_basis, confidence, explanation).
5. If validation fails, confidence is low, or the agent call throws an
   exception for any reason, the system **falls back to `Manual Review`**
   rather than ever returning a malformed or unsupported decision.

### Tools (2+ required, 5 implemented)
| Tool | Purpose |
|---|---|
| `policy_lookup` | Lightweight keyword/section retrieval over the markdown policy doc (grounding) |
| `limit_and_receipt_checker` | Checks each line item against per-day category limits and receipt requirements |
| `duplicate_detector` | Flags likely duplicate claims against mock claim history |
| `submission_deadline_checker` | Flags claims submitted >30 days after travel |
| `output_validator` | Enforces the structured output schema before returning a result |

## 2. Setup

```bash
# 1. Install Ollama (https://ollama.com) and pull a tool-calling-capable model
ollama pull llama3.1

# 2. Start the Ollama server (if not already running)
ollama serve

# 3. Python deps
pip install -r requirements.txt
```

No environment variables or API keys are required — everything runs locally.

## 3. Running the demo

**Streamlit UI (recommended):**
```bash
streamlit run src/app.py
```
Select a sample claim from `claims/`, click **Evaluate Claim**, and the
decision, approved/deducted amounts, missing documents, policy basis, and
full audit trail of tool calls are shown.

**Programmatic / CLI:**
```python
import json, sys
sys.path.append("src")
from agent import evaluate_claim

claim = json.load(open("claims/claim_2_partial.json"))
print(json.dumps(evaluate_claim(claim), indent=2))
```

**Offline tool-layer tests (no LLM required):**
```bash
PYTHONPATH=src python3 tests/test_tools_offline.py
```
This verifies the deterministic "ground truth" each tool produces is correct
for all 5 sample claims (5/5 pass) — useful for quickly checking the tool
layer is sound before trusting the LLM's reasoning on top of it.

## 4. Sample claims & expected outcomes

| Claim | Expected decision | Why |
|---|---|---|
| `claim_1_approve.json` | Approve | All items within limits, receipted, under $500, on time |
| `claim_2_partial.json` | Partial Approve | Lodging exceeds daily limit by $80 |
| `claim_3_reject.json` | Reject | Alcohol/mini-bar charge + submitted 79 days late |
| `claim_4_manual_review_international.json` | Manual Review | International + missing currency note + total > $1500 |
| `claim_5_manual_review_duplicate.json` | Manual Review | Likely duplicate of a prior claim |

Full example decisions (with explanations and policy basis) are in
`sample_outputs/expected_decisions.json`.

## 5. Design choices & trade-offs

- **No vector DB / embeddings for policy retrieval.** The policy document is
  small and static, so a lightweight keyword-overlap matcher over markdown
  sections is sufficient and avoids the heavy dependency footprint (this
  also sidesteps the kind of oversized-image/Docker issues encountered when
  pulling in `sentence-transformers`/`faiss-cpu` on a previous project). For
  a larger or frequently-changing policy corpus, this would be the first
  thing to swap for real embeddings + a vector store.
- **Local model via Ollama, not a hosted API.** Keeps the demo free, fast to
  set up, and fully reproducible without API keys — appropriate for the
  assignment's free-tier/local-tools constraint. Any tool-calling-capable
  Ollama model can be swapped in via the UI sidebar or `model_name` param.
- **Hard validation + fallback, not just prompting.** The agent is asked to
  produce structured JSON, but it is never trusted blindly — `output_validator`
  enforces the schema, and any failure (bad JSON, missing fields, exception,
  low confidence) is treated as a signal to route to Manual Review instead of
  forcing an uncertain Approve/Reject.
- **Deterministic tools carry the business logic; the LLM carries judgement.**
  Limit comparisons, duplicate matching, and deadline math are all plain
  Python — deliberately not left to the LLM to compute, since numeric/rule
  logic is exactly where LLMs are least reliable. The LLM's job is to decide
  *which* checks matter, combine the evidence, and explain the result in
  plain English.

## 6. Assumptions & limitations

- Policy, limits, claim history, and sample claims are all mock data created
  for this assignment.
- `duplicate_detector` only checks against a small static `claim_history.json`
  file, not a real claims database.
- Currency conversion is not actually computed for international claims —
  the agent is just instructed to flag the absence of a conversion note for
  Manual Review, since automated FX conversion was out of scope for the
  timebox.
- The agent's tool-calling quality depends on the chosen local model;
  smaller/older models may call tools less reliably than `llama3.1` or
  similar. The validator + Manual Review fallback exists specifically to
  contain that risk.
- No persistence layer (database, claim status tracking) — this is a
  stateless single-claim evaluator, as scoped.

## 7. What I'd improve next

- Swap keyword-based policy retrieval for real embeddings if the policy
  corpus grows beyond a single short document.
- Add a small evaluation harness that runs the *full* agent (not just the
  tool layer) against the 5 sample claims and scores decision accuracy
  automatically, to catch LLM reasoning drift across model swaps.
- Add an actual currency-conversion tool for international claims.
- Add a persistence layer so Manual Review cases can be queued and later
  resolved by a human reviewer with the audit trail attached.
