import os, json, urllib.request

# Free-tier LLM summarizer, STRICTLY prose-only: never in the probability/ranking path.
# Provider chain, one attempt each with a short timeout; deterministic template fallback
# (built from the same verified facts by engine.picks.summary_facts/event_summary) so
# picks always ship. Output is validated (<=4 sentences, no betting jargon, every number
# grounded in the facts) — any failure falls back to the deterministic summary.
GEMINI_MODEL = "gemini-3.1-flash-lite"   # verified working 2026-11 with a standard-tier key
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

_JARGON_RE = None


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
    req = urllib.request.Request(GEMINI_URL, data=body, headers={"Content-Type": "application/json", "x-goog-api-key": key,
                                                    "User-Agent": "statscout/1.0"})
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


def _valid_summary(text: str, facts: list[str], fallback: str) -> bool:
    """Guardrails before an LLM summary may replace the deterministic one:
    <=4 sentences, <=700 chars, no betting shorthand, every number grounded."""
    import re
    if not text or len(text) > 700:
        return False
    if text.strip().startswith("You are a sports analyst") or ("Event:" in text[:80] and "Facts:" in text[:200]):
        return False
    global _JARGON_RE
    if _JARGON_RE is None:
        _JARGON_RE = re.compile(r"\b(devigged|implied|vig|juice|clv|steam|rlm|edge)\b", re.I)
    if _JARGON_RE.search(text):
        return False
    try:
        from statscout.notify.compliance import BANNED_CLAIMS
        _low = text.lower()
        if any(c in _low for c in BANNED_CLAIMS):
            return False
    except Exception:
        pass
    _protected = re.sub(r"\b(Dr|Mr|Mrs|Ms|St|vs|approx)\.", r"\1<DOT>", text.strip())
    sents = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", _protected) if s.strip()]
    if not (1 <= len(sents) <= 4):
        return False
    allowed = set()

    def _variants(m):
        out = {m, m.rstrip("0").rstrip(".") if "." in m else m}
        try:
            v = float(m)
        except ValueError:
            return out
        for x in (v * 100, v / 100):
            for cand in (str(int(x)) if x == int(x) else str(x), f"{x:.2f}".rstrip("0").rstrip(".")):
                out.add(cand)
        return out

    _has_pct = False
    for src in list(facts) + [fallback or ""]:
        if "%" in str(src):
            _has_pct = True
        for m in re.findall(r"\d+(?:\.\d+)?", str(src)):
            allowed |= _variants(m)
    if _has_pct:
        allowed.add("100")  # "59 in 100" phrasing needs the 100 token
    for m in re.findall(r"\d+(?:\.\d+)?", text):
        if not (_variants(m) & allowed):
            return False
    return True


def summarize_facts(event_label: str, facts: list[str], fallback: str, max_output_tokens: int = 384, timeout: int = 20) -> str:
    """Up-to-4-sentence plain-language rationale from ALREADY-FETCHED facts.
    Fallback (deterministic template) on any failure. Never raises."""
    if not facts or os.environ.get("STATSCOUT_DRY_RUN") == "1":
        print(f"[LLM-SUMMARY-REASON] {event_label}: no facts (empty fact list)")
        return fallback
    prompt = ("You are a sports analyst writing for a reader who knows sports well but "
              "nothing about betting terminology. Using ONLY the verified facts below about one event, "
              "write up to 4 short, original, plain-English sentences that make the case for the lean: "
              "lead with the strongest fact, connect the dots (injuries, rest, weather, opponent defense, "
              "player stats, recent news, line movement) and end with why our estimated chance differs from "
              "the chance implied by the odds, in plain words (for example '59 in 100' or '59%'). "
              "Do not invent stats, names, or numbers. Do not use betting shorthand such as devigged, "
              "implied probability, edge, vig, juice, steam, or handle — explain in ordinary words instead. "
              "Do not give a win probability unless it appears in the facts.\n"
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
                if _valid_summary(text, facts, fallback):
                    return text.strip()
                # Log why it was rejected
                reasons = []
                if len(text) > 700:
                    reasons.append("too_long")
                if text.strip().startswith("You are a sports analyst") or ("Event:" in text[:80] and "Facts:" in text[:200]):
                    reasons.append("template_header")
                if _JARDIN_RE is None:
                    global _JARDIN_RE
                    _JARDIN_RE = re.compile(r"\b(devigged|implied|vig|juice|clv|steam|rlm|edge)\b", re.I)
                if _JARDIN_RE.search(text):
                    reasons.append("jargon")
                import re as _re
                _protected = _re.sub(r"\b(Dr|Mr|Mrs|Ms|St|vs|approx)\.", r"\1<DOT>", text.strip())
                _sents = [s for s in _re.split(r"(?<=[.!?])\s+(?=[A-Z])", _protected) if s.strip()]
                if not (1 <= len(_sents) <= 4):
                    reasons.append(f"sentence_count={len(_sents)}")
                print(f"[LLM-SUMMARY-REASON] {event_label}: rejected ({'; '.join(reasons)}) text={text[:60]}...")
            else:
                print(f"[LLM-SUMMARY-REASON] {event_label}: empty response from {name}")
        except Exception as e:
            print(f"[LLM-SUMMARY-REASON] {event_label}: provider error ({type(e).__name__})")
    return fallback
