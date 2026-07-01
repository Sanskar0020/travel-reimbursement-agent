"""
app.py
Lightweight Streamlit UI for the Travel Reimbursement Approval Agent.
Run with: streamlit run src/app.py
"""

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from agent import evaluate_claim  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
CLAIMS_DIR = BASE_DIR / "claims"

st.set_page_config(page_title="Travel Reimbursement Approval Agent", layout="wide")
st.title("✈️ Travel Reimbursement Approval Agent")
st.caption("LangChain tool-calling agent · local LLM via Ollama · grounded in mock policy")

with st.sidebar:
    st.header("Settings")
    model_name = st.text_input("Ollama model", value="llama3.1")
    base_url = st.text_input("Ollama base URL", value="http://localhost:11434")
    st.markdown("---")
    st.markdown("Make sure Ollama is running locally:\n\n`ollama serve`\n\n`ollama pull llama3.1`")

claim_files = sorted(CLAIMS_DIR.glob("*.json"))
claim_names = [f.name for f in claim_files]

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Choose or paste a claim")
    selected = st.selectbox("Sample claims", ["-- choose --"] + claim_names)

    default_text = ""
    if selected != "-- choose --":
        default_text = (CLAIMS_DIR / selected).read_text()

    claim_text = st.text_area("Claim JSON", value=default_text, height=400)
    run_btn = st.button("Evaluate Claim", type="primary")

with col2:
    st.subheader("2. Decision")
    if run_btn:
        if not claim_text.strip():
            st.warning("Paste or select a claim first.")
        else:
            try:
                claim = json.loads(claim_text)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
                claim = None

            if claim is not None:
                with st.spinner("Agent reasoning over policy + tools..."):
                    decision = evaluate_claim(claim, model_name=model_name, base_url=base_url)

                badge_color = {
                    "Approve": "green",
                    "Partial Approve": "orange",
                    "Reject": "red",
                    "Manual Review": "gray",
                }.get(decision.get("decision"), "gray")

                st.markdown(f"### :{badge_color}[{decision.get('decision')}]")
                m1, m2, m3 = st.columns(3)
                m1.metric("Approved", f"${decision.get('approved_amount', 0):.2f}")
                m2.metric("Deducted/Rejected", f"${decision.get('deducted_amount', 0):.2f}")
                m3.metric("Confidence", f"{decision.get('confidence', 0):.2f}")

                if decision.get("missing_documents"):
                    st.warning("Missing documents: " + ", ".join(decision["missing_documents"]))

                st.markdown("**Explanation**")
                st.write(decision.get("explanation", ""))

                st.markdown("**Policy basis**")
                for p in decision.get("policy_basis", []):
                    st.write(f"- {p}")

                with st.expander("Audit trail (tools called)"):
                    st.json(decision.get("audit_trail", []))

                with st.expander("Raw decision JSON"):
                    st.json(decision)
    else:
        st.info("Select a claim and click Evaluate Claim.")
