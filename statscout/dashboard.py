"""Private local dashboard for StatScout. Binds to 127.0.0.1 only, requires a token
from STATCHECK_TOKEN env (or .env) — never expose on 0.0.0.0. Run: streamlit run statscout/dashboard.py
"""
import os
import secrets
import sqlite3

import streamlit as st

TOKEN = os.environ.get("STATCHECK_TOKEN", "")
if not TOKEN:
    st.error("STATCHECK_TOKEN not set — dashboard refuses to start. Set it in .env (gitignored).")
    st.stop()

st.set_page_config(page_title="StatScout (private)", layout="wide")

# --- auth gate ---
qs = st.query_params
if qs.get("token") != TOKEN:
    with st.sidebar:
        guess = st.text_input("Access token", type="password")
        if guess and guess != TOKEN:
            st.error("wrong token")
    if qs.get("token") != TOKEN and (not st.session_state.get("authed")):
        if guess == TOKEN:
            st.session_state["authed"] = True
        else:
            st.warning("Private dashboard. Open with ?token=... in the URL or enter it here.")
            st.stop()

st.title("StatScout — private picks dashboard")
st.caption("Local only (127.0.0.1). Token-gated. Never expose publicly.")

# --- data ---
DB = "statscout.db"
if not os.path.exists(DB):
    st.info("No statscout.db yet — run `python -m statscout.cli run` first.")
    st.stop()

db = sqlite3.connect(DB)
db.row_factory = sqlite3.Row

tab_day, tab_week, tab_month, tab_ledger = st.tabs(["Today", "Week", "Month", "Ledger / CLV"])

def show_picks(rows, title):
    st.subheader(title)
    if not rows:
        st.write("_no picks_")
        return
    for r in rows:
        imp = r["implied_prob"]
        raw = "" if not r["implied_raw"] else " (raw, single-sided)"
        st.markdown(
            f"**{r['outcome']}** — {r['market']}{(' ' + str(r['entry_point'])) if r['entry_point'] is not None else ''} "
            f"@ {r['entry_price']:+.0f} | model {r['model_prob']:.0%} vs market {imp:.0%}{raw}"
            + (f" | venue {r['book']}" if r["book"] else "")
            + (f" | edge {r['edge']:+.1%}" if r["edge"] is not None else "")
        )

import datetime
day = datetime.date.today().isoformat()
week_ago = (datetime.date.today() - datetime.timedelta(days=7)).isoformat()
month_ago = (datetime.date.today() - datetime.timedelta(days=30)).isoformat()

with tab_day:
    rows = db.execute("SELECT * FROM picks WHERE date(ts,'unixepoch')=? ORDER BY ts DESC LIMIT 30", (day,)).fetchall()
    show_picks(rows, f"Picks today ({day})")

with tab_week:
    rows = db.execute("SELECT * FROM picks WHERE date(ts,'unixepoch')>=? ORDER BY ts DESC LIMIT 60", (week_ago,)).fetchall()
    show_picks(rows, f"Last 7 days (since {week_ago})")

with tab_month:
    rows = db.execute("SELECT * FROM picks WHERE date(ts,'unixepoch')>=? ORDER BY ts DESC LIMIT 120", (month_ago,)).fetchall()
    show_picks(rows, f"Last 30 days (since {month_ago})")

with tab_ledger:
    sys_path = "."
    sys.path.insert(0, ".")
    from statscout.engine import clv as clv_mod
    st.subheader("Rolling CLV")
    c = clv_mod.rolling_clv(db)
    st.write({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()})
    st.subheader("CLV by market")
    st.write(clv_mod.per_league_clv_volatility(db))
    st.subheader("Recent picks ledger")
    rows = db.execute("SELECT ts, market, outcome, entry_price, entry_point, model_prob, implied_prob, edge, clv_delta, clv_excluded, result FROM picks ORDER BY ts DESC LIMIT 50").fetchall()
    if rows:
        st.table([dict(r) for r in rows])
    else:
        st.write("_empty ledger_")
