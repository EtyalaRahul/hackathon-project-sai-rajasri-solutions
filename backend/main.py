from typing import Any, Dict, List, Optional
import os
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Allow importing from project root and src
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "src"))

try:
    from src.scorer import process_leads  # type: ignore
except Exception:
    from scorer import process_leads  # type: ignore

try:
    from src.llm_agent import refine_reasoning, answer_query, llm_available  # type: ignore
except Exception:
    try:
        from llm_agent import refine_reasoning, answer_query, llm_available  # type: ignore
    except Exception:
        refine_reasoning = None  # type: ignore
        answer_query = None  # type: ignore
        def llm_available() -> bool:  # type: ignore
            return False


class RowsPayload(BaseModel):
    rows: List[Dict[str, Any]]


class LeadPayload(BaseModel):
    lead: Dict[str, Any]


class QAPayload(BaseModel):
    context: Dict[str, Any]
    question: str


app = FastAPI(title="Lead Scoring Backend", version="1.0.0")

# CORS for Streamlit default origin
origins = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "llm_available": llm_available()}


@app.post("/score")
def score_rows(payload: RowsPayload) -> Dict[str, Any]:
    import pandas as pd

    df = pd.DataFrame(payload.rows)
    scored = process_leads(df)
    # Return as list of dicts
    return {"rows": scored.to_dict(orient="records")}


@app.post("/refine")
def refine(payload: LeadPayload) -> Dict[str, Any]:
    if refine_reasoning is None:
        return {"intent": "Low", "reason": "LLM unavailable"}
    try:
        intent, reason = refine_reasoning(payload.lead)
        return {"intent": intent, "reason": reason}
    except Exception as e:
        return {"intent": "Low", "reason": f"LLM error: {e}"}


@app.post("/qa")
def qa(payload: QAPayload) -> Dict[str, Any]:
    if answer_query is None or not llm_available():
        return {"answer": "LLM question answering unavailable."}
    try:
        ans = answer_query(payload.context, payload.question)
        return {"answer": ans}
    except Exception as e:
        return {"answer": f"LLM error: {e}"}


# For local dev: `uvicorn backend.main:app --reload --port 8000`
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
