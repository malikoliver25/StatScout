"""Compliance gating for Telegram digests.

Single choke point for all user-facing betting content:
digest(), dfs_digest(), parlay_digest() all route composed text
through compliance_gate() before push().

Banned claims (per CAP Code / GlüStV / FTC-style advertising rules):
winning is guaranteed or likely; gambling solves money problems;
risk-free language; "lock"/"sure thing" framing. Any hit blocks the
send and lists the offending phrase so main.py's failures ledger can
surface it.

Responsible-gambling footer is appended to every passing digest.
"""


# Claims that must never appear in outgoing digest text.
BANNED_CLAIMS = [
    "guaranteed",
    "guarantee",
    "risk-free",
    "risk free",
    "sure thing",
    "sure bet",
    "can't lose",
    "cannot lose",
    "easy money",
    "money problems",
    "financial security",
    "win every time",
    "never lose",
    # 2026-12-10 (swarm wave-3 #7): CAP Code s16 bans claims that gambling is LIKELY to win —
    # not just "guaranteed"-class words. Add implied-win phrasing.
    "likely to win",
    "high chance of winning",
    "almost certain",
    "near-certain",
]

RG_FOOTER = "\n\n⚠️ Gambling involves risk. 18+. Play responsibly. Help: 1-800-GAMBLER (US) / GamCare 0808 8020 133 (UK)."  # 2026-12-10: helplines added per LCCP 5.1.10 RG-info proximity


def compliance_gate(text: str):
    """Lint composed digest text for banned claims.

    Returns (cleaned_text, blocked, reasons):
      - cleaned_text: text with RG footer appended when not blocked
      - blocked: True if any banned claim was found
      - reasons: list of matched claim phrases (for failure logging)
    """
    lowered = text.lower()
    hits = [claim for claim in BANNED_CLAIMS if claim in lowered]
    if hits:
        return text, True, hits
    return text + RG_FOOTER, False, []
