"""
Project 5 — 2026 World Cup Live Prediction Hub (post-tournament edition)

Four tabs:
  🔴 Final Results  — how the knockout stage actually resolved
  🎯 Predictions    — every logged prediction, tournament complete
  🏆 Path to Final  — the full bracket as it played out
  📊 Track Record   — real-time verified vs backtested, clearly separated

Data: football-data.org (primary, requires free key) → openfootball (fallback)
ML:   Logistic regression, honest eval split + production refit on all data
"""

import streamlit as st
from dotenv import load_dotenv
from datetime import datetime, timezone

load_dotenv()

from live_data import (
    get_all_knockout_matches,
    get_completed_matches,
    has_api_key,
    STAGE_DISPLAY,
    STAGE_ORDER,
)
from predictor import load_model, predict_match
from prediction_log import (
    log_prediction_if_new,
    update_results,
    get_track_record,
    get_calibration_summary,
    _load_log,
    _match_key,
)


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="2026 World Cup Hub", page_icon="⚽", layout="wide")


@st.cache_resource(show_spinner=False)
def get_predictor():
    return load_model()

with st.spinner("Training ML predictor on historical international data…"):
    _, _, _, _, auc = get_predictor()


# ── Header ────────────────────────────────────────────────────────────────────
st.title("⚽ 2026 World Cup — Live Prediction Hub")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tournament", "FIFA World Cup 2026")
c2.metric("Champion", "🏆 Spain")
c3.metric(
    "ML model AUC",
    f"{auc:.3f}",
    help=(
        "Area under the ROC curve on a **temporal holdout** (post-2022 matches). "
        "0.5 = coin flip · 1.0 = perfect. "
        "Evaluated on matches the model had never seen, using only pre-2022 data for "
        "team strength ratings. A random split would give ~0.78; the lower temporal "
        "figure is the honest one."
    ),
)
c4.metric("Data source", "football-data.org" if has_api_key() else "openfootball ↗")
st.divider()


# ── Fetch data ─────────────────────────────────────────────────────────────────
with st.spinner("Fetching tournament data…"):
    all_matches = get_all_knockout_matches()

completed = get_completed_matches(all_matches)

newly_resolved = update_results(all_matches)
if newly_resolved:
    st.toast(f"📬 {newly_resolved} logged prediction(s) just resolved!", icon="🎯")


# ── Helper components ─────────────────────────────────────────────────────────

def _stage_label(stage: str) -> str:
    return STAGE_DISPLAY.get(stage, stage)


def _final_score(m: dict) -> tuple:
    """Scoreline to display, including extra time.

    openfootball stores the 90-minute score in score1/score2 and the
    cumulative 120-minute score in et1/et2, so the et pair is the real
    result when present. football-data.org's fullTime already includes
    extra-time goals, so score1/score2 is used as is.
    """
    if (
        m.get("source") == "openfootball"
        and m.get("et1") is not None
        and m.get("et2") is not None
    ):
        return m["et1"], m["et2"]
    return m["score1"], m["score2"]


def _render_score(m: dict) -> None:
    with st.container(border=True):
        badge_col, _, date_col = st.columns([2, 3, 2])
        with badge_col:
            st.markdown(f"✅ *{_stage_label(m['stage'])}*")
        with date_col:
            st.caption(f"{m['date']}  {m['time']} UTC" if m["time"] else m["date"])

        score_html = ""
        if m["score1"] is not None:
            s1, s2 = _final_score(m)
            notes = []
            if m.get("et1") is not None and m.get("et2") is not None:
                notes.append("AET")
            if m.get("pen1") is not None:
                notes.append(f"{m['pen1']}–{m['pen2']} pens")
            note_html = ""
            if notes:
                note_html = (
                    f"<div style='font-size:12px;color:var(--text-muted);margin-top:-4px'>"
                    f"({', '.join(notes)})</div>"
                )
            score_html = (
                f"<div style='font-size:24px;font-weight:600;padding:0 16px'>"
                f"{s1} – {s2}</div>{note_html}"
            )
            
        st.markdown(
            f"""
            <div style='display:flex; justify-content:space-between; align-items:center; width:100%; margin:8px 0'>
                <div style='flex:1; text-align:right; font-size:1.3rem; font-weight:600; word-break:break-word'>
                    {m['team1']}
                </div>
                <div style='text-align:center; display:flex; flex-direction:column; align-items:center'>
                    {score_html}
                </div>
                <div style='flex:1; text-align:left; font-size:1.3rem; font-weight:600; word-break:break-word'>
                    {m['team2']}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# Confidence label → color and threshold shown to user
_CONF_COLOR  = {"High": "green", "Moderate": "orange", "Closely contested": "gray"}
_CONF_THRESH = {"High": ">55%",  "Moderate": "44–55%", "Closely contested": "<44%"}


def _render_prediction(m: dict) -> None:
    """Render a prediction card. If a ledger entry already exists, display
    the originally logged probabilities rather than recomputing — this
    ensures the card always matches what the Track Record evaluates."""
    t1, t2 = m["team1"], m["team2"]
    if "TBD" in (t1, t2) or not t1 or not t2:
        return

    # Check if this match already has a ledger entry
    log = _load_log()
    key = _match_key(m)
    existing = log.get(key)

    if existing:
        # Use the originally logged values
        pred = {
            "team1": t1, "team2": t2,
            "team1_win": existing["team1_win_prob"],
            "draw": existing["draw_prob"],
            "team2_win": existing["team2_win_prob"],
            "favourite": existing["favourite"],
            "confidence": existing["confidence"],
        }
    else:
        # First time seeing this match — compute and log
        pred = predict_match(t1, t2, neutral=True)
        was_new = log_prediction_if_new(m, pred)
        if was_new:
            # If this match already finished (e.g. logging a Quarter-final
            # for the first time weeks after it was played), resolve it right
            # away instead of leaving it null until the next rerun.
            update_results(all_matches)

    p1, p2 = pred["team1_win"], pred["team2_win"]
    conf  = pred["confidence"]
    fav   = pred["favourite"]

    with st.container(border=True):
        head_left, head_right = st.columns([3, 1])
        with head_left:
            st.markdown(f"**{t1}** vs **{t2}** · *{_stage_label(m['stage'])} · {m['date']}*")
        with head_right:
            st.badge(
                f"{conf} ({_CONF_THRESH[conf]})",
                color=_CONF_COLOR[conf],
                icon=":material/analytics:",
            )

        st.caption(f"Model favoured: **{fav}** — historical win rates since 2006")

        # ── Win-probability split bar (draw is a fixed 25% prior, not shown as
        #    a separate bar — it would always read 25% for every match)
        t1_pct = p1 / (p1 + p2) * 100
        t2_pct = p2 / (p1 + p2) * 100
        st.markdown(
            f"""
            <div style="display:flex;border-radius:6px;overflow:hidden;
                        height:28px;font-size:13px;font-weight:500;margin:4px 0">
              <div style="width:{t1_pct:.0f}%;background:#1d6fa8;display:flex;
                          align-items:center;justify-content:center;color:white;
                          padding:0 8px;min-width:0;overflow:hidden">
                {t1} {p1*100:.0f}%
              </div>
              <div style="width:{t2_pct:.0f}%;background:#b23a48;display:flex;
                          align-items:center;justify-content:center;color:white;
                          padding:0 8px;min-width:0;overflow:hidden">
                {p2*100:.0f}% {t2}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Outcome — shown for completed matches ──────────────────────────
        if existing and existing.get("actual_result"):
            res_col, verdict_col = st.columns([4, 1])
            with res_col:
                st.caption(
                    f"Result: **{existing['actual_result']}** — "
                    f"{existing['actual_winner']} won"
                )
            with verdict_col:
                if existing["correct"]:
                    st.badge("Correct", color="green", icon=":material/check_circle:")
                else:
                    st.badge("Missed", color="red", icon=":material/cancel:")


def _render_ledger_entry(e: dict) -> None:
    """Shared ledger row — used in both the real-time and backtest sections."""
    with st.container(border=True):
        head_l, head_r = st.columns([4, 1])
        with head_l:
            st.markdown(
                f"**{e['team1']}** vs **{e['team2']}** · "
                f"*{STAGE_DISPLAY.get(e['stage'], e['stage'])} · {e['date']}*"
            )
        with head_r:
            if e["actual_result"] is None:
                st.badge("Pending", color="gray", icon=":material/schedule:")
            elif e["correct"]:
                st.badge("Correct", color="green", icon=":material/check_circle:")
            else:
                st.badge("Missed", color="red", icon=":material/cancel:")

        logged_time = e["predicted_at"][:16].replace("T", " ")
        confidence_pct = max(e["team1_win_prob"], e["team2_win_prob"]) * 100
        advance_tag = ":blue-badge[🔒 real-time]" if e.get("logged_in_advance") else ":gray-badge[🔄 backtest]"
        st.markdown(
            f"Predicted: **{e['favourite']}** to win ({confidence_pct:.0f}%) · "
            f"logged {logged_time} UTC · {advance_tag}"
        )
        if e["actual_result"] is not None:
            st.caption(f"Result: **{e['actual_result']}** — {e['actual_winner']} won")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔴 Final Results", "🎯 Predictions", "⚙️ Model", "📊 Track Record"]
)

with tab1:
    now_utc = datetime.now(timezone.utc).strftime("%H:%M UTC — %d %b %Y")
    st.caption(f"Last updated: {now_utc}")
    st.success("Tournament complete — Spain are 2026 World Cup champions.", icon="🏆")
    prev_stage = None
    for m in sorted(completed, key=lambda x: STAGE_ORDER.get(x["stage"], 9)):
        if m["stage"] != prev_stage:
            if prev_stage is not None:
                st.space("medium")
            st.subheader(_stage_label(m["stage"]))
            prev_stage = m["stage"]
        _render_score(m)

with tab2:
    st.markdown(
        "Win probabilities from a **logistic regression model**, evaluated on a temporal "
        f"held-out split (post-2022 matches) before being refit on all pre-tournament data. "
        f"Honest test-set AUC: **{auc:.3f}**."
    )
    st.caption(
        "📌 The draw probability is a fixed 25% prior, not learned from data. "
        "Predictions logged with today's date on first render were computed after their match "
        "already happened — see Track Record for which is which."
    )

    stages_seen: dict[str, list] = {}
    for m in all_matches:
        stages_seen.setdefault(m["stage"], []).append(m)

    for stage in sorted(stages_seen.keys(), key=lambda s: STAGE_ORDER.get(s, 9)):
        st.subheader(_stage_label(stage))
        for m in stages_seen[stage]:
            _render_prediction(m)
        st.space("medium")

with tab3:
    st.markdown("### How the Model Works")
    st.markdown(
        "This project uses a Logistic Regression model trained on historical "
        "international football matches since 2006. It predicts the probability of a "
        "team winning based on team strength and home advantage."
    )
    
    st.space("small")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### The Features")
        st.markdown(
            "- **Team Strength:** Computed as the historical win rate for each team. "
            "A global mean is used as a fallback for teams with little to no data.\n"
            "- **Home Advantage:** A binary flag (1 if playing at home, 0 if neutral or away). "
            "For the World Cup, all matches are treated as neutral venues (0)."
        )
    with c2:
        st.markdown("#### The Evaluation (AUC 0.717)")
        st.markdown(
            "To get an **honest** evaluation, the model was tested using a strict **temporal split**:\n"
            "- Trained on matches **before 2022**.\n"
            "- Evaluated on matches **2022 and later**.\n\n"
            "This ensures no future data leaks into the training set, mimicking a real-world scenario. "
            "A random split would improperly inflate the AUC to ~0.78."
        )

    st.space("small")
    st.markdown("#### The 25% Draw Prior")
    st.markdown(
        "The underlying classifier is **binary** (Team 1 wins vs. Team 1 doesn't win). "
        "To present a three-way probability (Win/Draw/Loss), a flat **25% draw probability** "
        "is manually carved out. This reflects typical elite football draw rates, but it is a "
        "fixed assumption, not something the model actively learns per matchup."
    )
    
    st.space("small")
    st.markdown("#### Known Limitations")
    st.markdown(
        "- The 25% draw rate is fixed, making the three-way probabilities an approximation rather than a true multi-class output.\n"
        "- The 'Closely contested' / 'Moderate' / 'High' confidence buckets have very small sample sizes (n=1 to 4) in the backtest, meaning they are observational, not statistically significant.\n"
        "- The backtest specifically evaluates the Quarter-finals onward (8 matches), not the entire 32-match knockout bracket."
    )
    st.space("medium")

with tab4:
    # ── Verified in real time — the gold standard, however small ──────────
    st.subheader("🔒 Verified in real time")
    st.caption("Timestamped before kickoff. This is the evidence that can't be faked after the fact.")

    advance = get_track_record(advance_only=True)
    ac1, ac2, ac3 = st.columns(3)
    ac1.metric("Predictions", advance["total_logged"])
    ac2.metric("Resolved", advance["resolved"])
    ac3.metric("Accuracy", f"{advance['accuracy']*100:.0f}%" if advance["accuracy"] is not None else "—")

    if 0 < advance["resolved"] < 5:
        st.caption(
            f"⚠️ n = {advance['resolved']} — too small to draw statistical conclusions from, "
            "but every one of these is genuine, independently verifiable evidence."
        )

    for e in reversed(advance["entries"]):
        _render_ledger_entry(e)

    st.space("medium")

    # ── Full backtest — larger sample, still honest, not real-time proof ──
    full = get_track_record(advance_only=False)
    backtest_entries = [e for e in full["entries"] if not e.get("logged_in_advance")]

    st.subheader("🔄 Late-stage backtest (QF onwards)")
    st.caption(
        "Same frozen model — trained only on pre-2026 historical data — applied to "
        "matches that had already been played by the time this ran. Supplementary "
        "validation, not real-time proof."
    )

    if full["resolved"] >= 3:
        calib = get_calibration_summary(advance_only=False)
        cal_cols = st.columns(3)
        for col, label in zip(cal_cols, CONFIDENCE_BUCKETS := ["High", "Moderate", "Closely contested"]):
            stats = calib["buckets"][label]
            with col:
                st.markdown(f"**{label}**")
                if stats["n"] == 0:
                    st.caption("No resolved predictions in this tier")
                else:
                    st.metric("Actual win rate", f"{stats['actual_accuracy']*100:.0f}%")
                    st.caption(f"n = {stats['n']} · model said {stats['avg_confidence']*100:.0f}% on average")

        if calib["brier_score"] is not None:
            st.divider()
            bc1, bc2 = st.columns([1, 2])
            bc1.metric("Brier score", f"{calib['brier_score']:.3f}")
            bc2.caption("0.00 = perfect calibration · 0.25 = coin-flip guessing · 1.00 = worst. Lower is better.")

    st.space("small")
    for e in reversed(backtest_entries):
        _render_ledger_entry(e)

    st.caption(
        "💡 Commit `predictions_log.json` to git. The git commit timestamp is "
        "independent, tamper-evident proof of when each entry was written."
    )


# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align: center; color: var(--text-muted); font-size: 14px;'>"
    "🗂️ <b>Portfolio series:</b> Project 1 (Match Outcome Predictor) · "
    "Project 2 (xG Engine & AI Scout) · "
    "Project 4 (World Cup RAG Chatbot) · "
    "<b>Project 5 (Live 2026 Hub)</b>"
    "</div>",
    unsafe_allow_html=True
)