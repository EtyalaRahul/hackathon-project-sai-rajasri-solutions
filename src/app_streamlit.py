import os
import json
import pandas as pd
from dotenv import load_dotenv
import streamlit as st
try:
    from src.scorer import process_leads
    from src.llm_agent import refine_reasoning
except ModuleNotFoundError:
    from scorer import process_leads
    from llm_agent import refine_reasoning
try:
    # optional import for QA; handled gracefully if not available
    from src.llm_agent import answer_query
except Exception:
    try:
        from llm_agent import answer_query
    except Exception:
        answer_query = None
try:
    from src.llm_agent import llm_available
except Exception:
    try:
        from llm_agent import llm_available
    except Exception:
        def llm_available() -> bool:
            return False

# Streamlit UI for uploading CSV, scoring, optional LLM refinement on top-N, and export.

st.set_page_config(page_title="Lead Scoring & Prioritization Agent", layout="wide")
load_dotenv(override=True)

st.title("Lead Scoring & Prioritization Agent")
st.write(
    "Upload a CSV with columns: Name, Email, Company, Industry, Role, Company_Size, Message, Budget_Hint.\n"
    "The app computes deterministic scores and optionally refines with Gemini Flash 2.5 for top leads."
)

# Initialize session state for QA
if "_latest_context" not in st.session_state:
    st.session_state["_latest_context"] = None
if "_qa_answer" not in st.session_state:
    st.session_state["_qa_answer"] = ""
if "_qa_input_val" not in st.session_state:
    st.session_state["_qa_input_val"] = ""

# Always-visible prompt bar at the top; enabled only when context exists
llm_ok = llm_available()
# Diagnostics to help user configure LLM
env_present = bool(os.getenv("GEMINI_API_KEY"))
try:
    import google.generativeai  # type: ignore  # noqa: F401
    pkg_ok = True
except Exception:
    pkg_ok = False
if not llm_ok:
    st.caption(
        f"LLM features disabled. Status — GEMINI_API_KEY: {'yes' if env_present else 'no'}, package: {'yes' if pkg_ok else 'no'}."
    )
with st.form(key="_qa_form_top", clear_on_submit=False):
    q_disabled = (not llm_ok)
    st.session_state["_qa_input_val"] = st.text_input(
        "Ask a question about the loaded leads (answers use only uploaded data)",
        value=st.session_state.get("_qa_input_val", ""),
        disabled=q_disabled,
    )
    submitted_top = st.form_submit_button("Ask", disabled=q_disabled)
if submitted_top:
    if not answer_query or not llm_ok:
        st.session_state["_qa_answer"] = "LLM question answering unavailable. Install google-generativeai and set GEMINI_API_KEY."
    else:
        with st.spinner("Answering with Gemini (grounded in uploaded data)..."):
            st.session_state["_qa_answer"] = answer_query(
                st.session_state.get("_latest_context", {}),
                st.session_state.get("_qa_input_val", ""),
            )
if st.session_state.get("_qa_answer"):
    st.info(st.session_state["_qa_answer"])

# Controls
colc1, colc2, colc3 = st.columns([1, 1, 1])
with colc1:
    default_topn = 50 if llm_ok else 0
    top_n_llm = st.number_input("LLM calls for top N (limit):", min_value=0, max_value=200, value=default_topn, step=5)
with colc2:
    min_score_filter = st.slider("Min Score Filter", 0, 100, 0, 5)
with colc3:
    industry_filter = st.text_input("Industry filter (optional, e.g., saas)")

uploaded = st.file_uploader("Upload leads CSV", type=["csv"])

if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        st.subheader("Preview")
        st.dataframe(df.head(10), use_container_width=True)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()

    with st.spinner("Scoring leads..."):
        try:
            scored = process_leads(df)
        except Exception as e:
            st.error(f"Scoring error: {e}")
            st.stop()

    # Sort by Lead_Score desc
    scored = scored.sort_values(by="Lead_Score", ascending=False).reset_index(drop=True)

    # Filter controls
    filtered = scored.copy()
    if industry_filter:
        filtered = filtered[filtered["Industry"].astype(str).str.lower() == industry_filter.strip().lower()]
    if min_score_filter > 0:
        filtered = filtered[filtered["Lead_Score"] >= min_score_filter]

    # Save compact context for QA (limit rows/columns)
    try:
        context_cols = ["Name", "Company", "Industry", "Role", "Company_Size", "Message", "Budget_Hint", "Lead_Score", "Reason"]
        compact = filtered[context_cols].head(200).to_dict(orient="records")
        st.session_state["_latest_context"] = {"leads": compact}
    except Exception:
        st.session_state["_latest_context"] = None

    # Top QA form is always shown above; no duplicate form here

    # LLM refinement on top-N of the filtered set
    if llm_ok and top_n_llm > 0 and len(filtered) > 0:
        n = min(int(top_n_llm), len(filtered))
        top_subset = filtered.head(n).copy()
        intents, reasons = [], []
        with st.spinner(f"Refining reasoning with Gemini for top {n} leads..."):
            for _, row in top_subset.iterrows():
                try:
                    intent, reason = refine_reasoning(row.to_dict())
                except Exception as e:
                    intent, reason = "Low", f"LLM error: {e}"
                intents.append(intent)
                reasons.append(reason)
        top_subset["LLM_Intent"] = intents
        top_subset["LLM_Reason"] = reasons

        # Merge LLM results back into filtered
        filtered = filtered.copy()
        filtered["LLM_Intent"] = ""
        filtered["LLM_Reason"] = ""
        filtered.iloc[:n, filtered.columns.get_loc("LLM_Intent")] = top_subset["LLM_Intent"].values
        filtered.iloc[:n, filtered.columns.get_loc("LLM_Reason")] = top_subset["LLM_Reason"].values
    else:
        filtered["LLM_Intent"] = ""
        filtered["LLM_Reason"] = ""

    # Display ranked table with required columns
    display_cols = ["Name", "Company", "Message", "Company_Size", "Lead_Score", "LLM_Intent", "LLM_Reason"]
    st.subheader("Ranked Leads")
    st.dataframe(filtered[display_cols], use_container_width=True, height=500)

    # Export top 10 to CSV
    top10 = filtered.sort_values(by="Lead_Score", ascending=False).head(10)
    csv_bytes = top10.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Top 10 as CSV",
        data=csv_bytes,
        file_name="top10_leads.csv",
        mime="text/csv",
    )

    st.success(f"Processed {len(scored)} leads. Showing {len(filtered)} after filters.")
else:
    st.session_state["_latest_context"] = None
    st.info("Please upload a CSV to begin.")
