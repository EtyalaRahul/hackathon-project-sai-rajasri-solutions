import json
import os
import re
from typing import Dict, Tuple

from dotenv import load_dotenv

# Gemini Flash 2.5 wrapper with strict, data-grounded JSON output and robust parsing fallback.

MODEL_NAME = "gemini-2.5-flash"

_system_prompt = (
    "You are a factual assistant. Use ONLY the JSON below. "
    "Output strict JSON: {\"intent\":\"High|Medium|Low\",\"reason\":\"brief text (max 20 words)\"}."
)

_ACTIVE_KEY_INDEX = 0


def _get_api_keys() -> list:
    """Collect API keys from env: GEMINI_API_KEYS (comma-separated) and GEMINI_API_KEY."""
    load_dotenv(override=True)
    keys = []
    multi = os.getenv("GEMINI_API_KEYS", "")
    if multi:
        keys.extend([k.strip() for k in multi.split(",") if k.strip()])
    single = os.getenv("GEMINI_API_KEY", "").strip()
    if single:
        keys.append(single)
    # de-duplicate in order
    seen = set()
    uniq = []
    for k in keys:
        if k and k not in seen:
            seen.add(k)
            uniq.append(k)
    return uniq


def _ensure_client_with_key(api_key: str):
    # Lazy import to avoid module import-time failure when package isn't installed
    try:
        import google.generativeai as genai  # type: ignore
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "google-generativeai is not installed. Run: pip install google-generativeai==0.7.2"
        ) from e
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(MODEL_NAME)


def _try_with_keys(call_fn):
    """Try the provided call_fn(model) with rotating API keys until success or exhaustion."""
    global _ACTIVE_KEY_INDEX
    keys = _get_api_keys()
    if not keys:
        raise RuntimeError("No Gemini API key found. Set GEMINI_API_KEY or GEMINI_API_KEYS in .env.")
    # start from active index, then through rest
    order = list(range(_ACTIVE_KEY_INDEX, len(keys))) + list(range(0, _ACTIVE_KEY_INDEX))
    last_err = None
    for i in order:
        key = keys[i]
        try:
            model = _ensure_client_with_key(key)
            result = call_fn(model)
            _ACTIVE_KEY_INDEX = i  # stick to working key
            return result
        except Exception as e:
            last_err = e
            continue
    # if all keys failed, raise last
    raise last_err if last_err else RuntimeError("All API keys failed.")


def llm_available() -> bool:
    """Return True if google-generativeai is importable and GEMINI_API_KEY is set."""
    load_dotenv(override=True)
    keys = _get_api_keys()
    if not keys:
        return False
    try:
        import google.generativeai  # noqa: F401
        return True
    except Exception:
        return False


def _safe_response_text(resp) -> str:
    """Extract text from a google-generativeai response without raising when no parts exist.
    Returns empty string if nothing usable, or a short notice if blocked by safety filters.
    """
    try:
        if not resp:
            return ""
        # Prefer reading from candidates' parts to avoid quick accessor exceptions
        candidates = getattr(resp, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) if content else None
            if parts:
                texts = []
                for part in parts:
                    t = getattr(part, "text", None)
                    if t:
                        texts.append(t)
                if texts:
                    return ("".join(texts)).strip()
        # Fallback to resp.text if available and safe
        try:
            t = getattr(resp, "text", "")
            if t:
                return (t or "").strip()
        except Exception:
            pass
        # If no text parts, check if likely safety blocked
        for cand in candidates:
            sr = getattr(cand, "safety_ratings", None)
            if sr:
                return "LLM response blocked by safety filters."
        return ""
    except Exception:
        return ""


def _extract_json(text: str) -> dict:
    # Try direct JSON first
    try:
        return json.loads(text)
    except Exception:
        pass
    # Fallback: find first {...} block
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {}


def _normalize_intent(intent: str) -> str:
    intent = (intent or "").strip().title()
    if intent not in {"High", "Medium", "Low"}:
        return "Low"
    return intent


def refine_reasoning(lead_row: Dict) -> Tuple[str, str]:
    """
    Calls Gemini Flash 2.5 to refine/explain lead intent.
    Returns: (intent, reason) as short strings.
    Robust fallback if the response isn't valid JSON.
    """
    # Prepare compact JSON payload with just the single lead
    payload = {
        "lead": {
            "Name": lead_row.get("Name"),
            "Email": lead_row.get("Email"),
            "Company": lead_row.get("Company"),
            "Industry": lead_row.get("Industry"),
            "Role": lead_row.get("Role"),
            "Company_Size": lead_row.get("Company_Size"),
            "Message": lead_row.get("Message"),
            "Budget_Hint": lead_row.get("Budget_Hint"),
            "Lead_Score": lead_row.get("Lead_Score"),
            "Reason": lead_row.get("Reason"),
        }
    }

    prompt = (
        _system_prompt
        + "\n\nLead JSON:\n"
        + json.dumps(payload, ensure_ascii=False)
    )

    def _call(model):
        resp = model.generate_content(
            contents=prompt,
            generation_config={
                "temperature": 0.0,
                "max_output_tokens": 64,
                "top_p": 1.0,
                "top_k": 1,
            },
            safety_settings=None,
        )
        return resp

    try:
        resp = _try_with_keys(_call)
        text = _safe_response_text(resp)
        parsed = _extract_json(text)
        intent = _normalize_intent(parsed.get("intent"))
        reason = (parsed.get("reason") or "").strip()
        if not reason:
            reason = "Concise assessment"
        return intent, reason[:80]
    except Exception:
        # Fallback: map by base score if present
        base = lead_row.get("Lead_Score") or 0
        try:
            base = int(base)
        except Exception:
            base = 0
        if base >= 75:
            return "High", "High potential based on strong signals"
        if base >= 50:
            return "Medium", "Moderate potential from mixed signals"
        return "Low", "Limited signals detected"


def answer_query(context: Dict, question: str) -> str:
    """
    Answers a user question grounded strictly in the provided JSON context.
    Returns a short textual answer. Temperature=0 for determinism.
    """
    payload = {
        "context": context,
        "question": question,
    }
    prompt = (
        "You are a factual assistant. Use ONLY the JSON below as context.\n"
        "Answer concisely (max 60 words). If unknown from context, say 'Not in provided data'.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )

    def _call(model):
        return model.generate_content(
            contents=prompt,
            generation_config={
                "temperature": 0.0,
                "max_output_tokens": 96,
                "top_p": 1.0,
                "top_k": 1,
            },
            safety_settings=None,
        )

    try:
        resp = _try_with_keys(_call)
        text = _safe_response_text(resp)
        return text or "No answer"
    except Exception as e:
        return f"LLM error: {e}"
