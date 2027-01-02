import os, json, urllib.request, urllib.parse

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


def _facts_from_candidate(c: dict) -> list[str]:
    """Extract plain-English facts from a candidate dict's context fields."""
    facts: list[str] = []
    if not c:
        return facts
    side = c.get("side") or c.get("side_role") or "this side"
    opp = c.get("_opponent_name") or c.get("opponent") or "they"
    if c.get("_side_rest_days") is not None:
        facts.append(f"{side} has {c['_side_rest_days']} days rest")
    if c.get("_opp_rest_days") is not None:
        facts.append(f"{opp} has {c['_opp_rest_days']} days rest")
    if c.get("_opp_def_rating") is not None:
        facts.append(f"{opp} defense rating {c['_opp_def_rating']}")
    if c.get("_opp_pts_against") is not None:
        facts.append(f"{opp} allows {c['_opp_pts_against']:.1f} points per game")
    if c.get("_opp_pace") is not None:
        facts.append(f"{opp} pace {c['_opp_pace']:.1f}")
    if c.get("_side_form") is not None:
        facts.append(f"{side} recent form win rate {c['_side_form']:.0f}%")
    if c.get("_side_streak"):
        facts.append(f"{side} on a {c['_side_streak']} streak")
    if c.get("_side_travel_miles") is not None and c.get("_side_travel_miles") > 500:
        facts.append(f"{side} traveled {c['_side_travel_miles']:.0f} miles")
    if c.get("_side_altitude") is not None and c.get("_side_altitude") > 1000:
        facts.append(f"{side} plays at {c['_side_altitude']:.0f} ft elevation")
    if c.get("_side_travel_miles") is not None and c.get("_side_travel_miles") > 500:
        facts.append(f"{side} traveled {c['_side_travel_miles']:.0f} miles")
    if c.get("_side_density") is not None:
        facts.append(f"{side} crowd density {c['_side_density']:.0f}")
    if c.get("_side_form") is not None:
        facts.append(f"{side} last-10 win rate {c['_side_form']:.0f}%")
    if c.get("_side_streak"):
        facts.append(f"{side} on a {c['_side_streak']} streak")
    if c.get("_opp_form") is not None:
        facts.append(f"{opp} last-10 win rate {c['_opp_form']:.0f}%")
    if c.get("_opp_streak"):
        facts.append(f"{opp} on a {c['_opp_streak']} streak")
    if c.get("_line_change") is not None:
        facts.append(f"line moved {c['_line_change']:+.2f}")
    if c.get("_opening_price") and c.get("price"):
        facts.append(f"opened at {c['_opening_price']}, now {c['price']}")
    if c.get("_ticket_pct") is not None:
        facts.append(f"{c['_ticket_pct']:.0f}% of tickets on {side}")
    if c.get("_handle_pct") is not None:
        facts.append(f"{c['_handle_pct']:.0f}% of money on {side}")
    if c.get("_pp_avg") is not None:
        facts.append(f"{c.get('_pp_player','player')} averages {c['_pp_avg']} {c.get('_pp_stat_key','')} per game")
    if c.get("_pp_last5"):
        facts.append(f"{c.get('_pp_player','player')} last-5 avg {c.get('_pp_last5',{}).get('avg','N/A')}")
    if c.get("edge") is not None:
        facts.append(f"model {c.get('win_prob',0)*100:.0f}% vs odds-implied {c.get('implied',0)*100:.0f}%")
    if c.get("ev") is not None:
        facts.append(f"expected value {c['ev']:+.2f} units per unit bet")
    if c.get("_clv") is not None:
        facts.append(f"CLV {c['_clv']:+.2f}")
    if c.get("_side_weather"):
        w = c["_side_weather"]
        if w.get("temp_f") is not None:
            facts.append(f"{w['temp_f']}°F, {w.get('condition','')}")
    if c.get("live"):
        facts.append("game is live/in-play right now")
    if c.get("_line_change") is not None and c.get("_opening_price") and c.get("price"):
        facts.append(f"from open {c['_opening_price']} to {c['price']} ({c['_line_change']:+.2f})")
    return facts[:16]


def summarize_facts(event_label: str, facts: list[str] | dict | None, fallback: str, max_output_tokens: int = 384, timeout: int = 20) -> str:
    """Up-to-4-sentence plain-language rationale from candidate facts.
    Accepts a list of fact strings or a candidate dict (extracts facts from ctx fields).
    Fallback (deterministic template) on any failure. Never raises."""
    if isinstance(facts, dict):
        facts = _facts_from_candidate(facts)
    if not facts or os.environ.get("STATSCOUT_DRY_RUN") == "1":
        return fallback
    prompt = ("You are a sports analyst writing for a reader who knows sports well but "
              "nothing about betting terminology. Using ONLY the verified facts below about one event, "
              "write up to 4 short, original, plain-English sentences that make the case for the lean: "
              "lead with the strongest fact from THIS specific event, connect the dots (injuries, rest, "
              "weather, opponent defense, player stats, recent news, line movement) and end with why our "
              "estimated chance differs from the chance implied by the odds, in plain words (for example "
              "'59 in 100' or '59%'). Each summary must sound different from any other pick — focus on "
              "the unique facts of this event only, not generic betting advice. "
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
            if text and _valid_summary(text, facts, fallback):
                return text.strip()
        except Exception:
            continue
    return fallback
