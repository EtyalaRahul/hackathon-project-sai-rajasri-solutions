import re
from typing import List, Tuple
import pandas as pd
import numpy as np

# Deterministic rule-based lead scoring engine with concise Reason tracing.
# Optional embedding-based tweaks are left as a commented hook for future use.

URGENCY_KEYWORDS = ["urgent", "migration", "deadline", "asap", "next month"]
BUDGET_KEYWORDS = ["budget approved", "budget", "funded", "budgeted"]
SCALE_REGEXES = [
    r"\b100\+\s*users\b",
    r"\b\d+\+\s*users\b",
    r"\benterprise\b",
]
INDUSTRY_BONUS = {"saas", "fintech"}


def _to_lower_text(text) -> str:
    """Safely normalize any value to a lowercased string for matching.
    Handles NaN/None/non-strings.
    """
    try:
        if text is None or (isinstance(text, float) and pd.isna(text)) or (not isinstance(text, str) and pd.isna(text)):
            return ""
    except Exception:
        pass
    if not isinstance(text, str):
        try:
            text = str(text)
        except Exception:
            return ""
    return text.lower()


def _contains_any(text: str, keywords: List[str]) -> List[str]:
    text_l = _to_lower_text(text)
    hits = []
    for kw in keywords:
        if kw in text_l:
            hits.append(kw)
    return hits


def _regex_hits(text: str, patterns: List[str]) -> List[str]:
    text_l = _to_lower_text(text)
    hits = []
    for pat in patterns:
        if re.search(pat, text_l, flags=re.IGNORECASE):
            hits.append(pat)
    return hits


def _safe_int(x) -> int:
    try:
        if pd.isna(x):
            return 0
        return int(float(x))
    except Exception:
        return 0


def score_row(row: pd.Series) -> Tuple[int, str]:
    score = 0
    reasons = []

    msg = row.get("Message", "")
    industry = _to_lower_text(row.get("Industry", ""))
    budget_hint_val = row.get("Budget_Hint", "")
    budget_hint = budget_hint_val if isinstance(budget_hint_val, str) else str(budget_hint_val or "")
    company_size = _safe_int(row.get("Company_Size", 0))

    # +30 urgency keywords
    urg_hits = _contains_any(msg, URGENCY_KEYWORDS)
    if urg_hits:
        score += 30
        reasons.append(f"urgency: {', '.join(sorted(set(urg_hits)))}")

    # +25 scale patterns
    scale_hits = _regex_hits(msg, SCALE_REGEXES)
    if scale_hits:
        score += 25
        reasons.append("scale: users/enterprise")

    # +20 budget hints in message
    budget_hits = _contains_any(msg, BUDGET_KEYWORDS)
    if budget_hits:
        score += 20
        reasons.append("budget signal")

    # Company size
    if company_size >= 200:
        score += 15
        reasons.append("size>=200")
    elif 100 <= company_size < 200:
        score += 8
        reasons.append("100<=size<200")

    # Industry bonus
    if industry in INDUSTRY_BONUS:
        score += 10
        reasons.append(f"industry:{industry}")

    # Budget_Hint field
    if budget_hint == "High":
        score += 5
        reasons.append("Budget_Hint=High")

    score = int(min(100, score))
    reason = "; ".join(reasons) if reasons else "no strong signals"
    return score, reason


def process_leads(df: pd.DataFrame) -> pd.DataFrame:
    # Ensure expected columns exist
    expected = ["Name", "Email", "Company", "Industry", "Role", "Company_Size", "Message", "Budget_Hint"]
    for col in expected:
        if col not in df.columns:
            df[col] = np.nan

    scores, reasons = [], []
    for _, row in df.iterrows():
        s, r = score_row(row)
        scores.append(s)
        reasons.append(r)
    df = df.copy()
    df["Lead_Score"] = scores
    df["Reason"] = reasons
    return df


# Optional: hook for sentence-transformers (commented)
# from sentence_transformers import SentenceTransformer, util
# _model = SentenceTransformer("all-MiniLM-L6-v2")
# def semantic_boost(message: str, patterns: List[str]) -> int:
#     """Example: compute a small similarity-based boost (0-5)."""
#     if not message or not patterns:
#         return 0
#     em_msg = _model.encode(message, convert_to_tensor=True, normalize_embeddings=True)
#     em_refs = _model.encode(patterns, convert_to_tensor=True, normalize_embeddings=True)
#     sim = util.cos_sim(em_msg, em_refs).max().item()
#     return 5 if sim > 0.6 else 0


if __name__ == "__main__":
    # Quick manual test
    sample = pd.DataFrame(
        [
            {
                "Name": "Test A",
                "Email": "a@example.com",
                "Company": "Acme",
                "Industry": "saas",
                "Role": "CTO",
                "Company_Size": 300,
                "Message": "We are planning an urgent migration for 100+ users; budget approved.",
                "Budget_Hint": "High",
            }
        ]
    )
    out = process_leads(sample)
    print(out)
