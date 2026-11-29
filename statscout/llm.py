import os, json, urllib.request

# Free-tier LLM summarizer, STRICTLY prose-only: never in the probability/ranking path.
# Provider chain, one attempt each with a short timeout; one call per event per day max
# (caller caches in SQLite); deterministic template fallback so picks always ship.
GEMINI_MODEL = "gemini-3.1-flash-lite"   # verified working 2026-11 with a standard-tier key
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"


def _providers():
    out = []
    if os.environ.get("GEMINI_API_KEY"):
        out.append("gemini")
    if os.environ.get("GROQ_API_KEY"):
        out.append("groq")
    if os.environ.get("OPENAI_API_KEY"):
        out.append("openai")
    return out


def _call_gemini(key, prompt, max_tokens, timeout):
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.2}}).encode()
    req = urllib.request.Request(GEMINI_URL, data=body, headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    cand = (d.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    # defensive: empty content or MAX_TOKENS truncation -> treat as failure so the chain falls back
    if not parts or cand.get("finishReason") in ("MAX_TOKENS", "SAFETY", "RECITATION"):
        return ""
    return parts[0]["text"].strip()


def _call_chat(key, url, model, prompt, max_tokens, timeout):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    return d["choices"][0]["message"]["content"].strip()


def summarize_facts(event_label: str, facts: list[str], fallback: str, max_output_tokens: int = 256, timeout: int = 20) -> str:
    """2-3 sentence rationale from ALREADY-FETCHED facts. Fallback on any failure. Never raises."""
    if not facts:
        return fallback
    prompt = ("You are a sports analyst writing for a bettor who knows nothing about analytics. Using ONLY the verified facts below about one event, write 2-3 short, original, plain-English sentences that make the case for the lean: lead with the strongest fact, connect the dots (injuries, rest, form, line movement, public betting), and end with why the model's read differs from the market. Do not invent stats, do not give a win probability, do not mention odds unless in the facts, do not use jargon.\n"
              f"Event: {event_label}\nFacts:\n- " + "\n- ".join(facts[:16]))
    for name in _providers():
        try:
            if name == "gemini":
                text = _call_gemini(os.environ["GEMINI_API_KEY"], prompt, max_output_tokens, timeout)
            elif name == "groq":
                text = _call_chat(os.environ["GROQ_API_KEY"], "https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile", prompt, max_output_tokens, timeout)
            else:
                text = _call_chat(os.environ["OPENAI_API_KEY"], "https://api.openai.com/v1/chat/completions", "gpt-4o-mini", prompt, max_output_tokens, timeout)
            if text:
                # Guard against models echoing the prompt back verbatim
                if text.strip().startswith("You are a sports analyst") or "Event:" in text[:80] and "Facts:" in text[:200]:
                    continue
                return text
        except Exception:
            continue
    return fallback
