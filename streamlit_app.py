"""
streamlit_app.py

The moneyline model as a web page.

Run it with:
    py -m streamlit run streamlit_app.py

It opens in your browser at http://localhost:8501. All the math lives in
moneyline_model.py; this file only builds the page.

Saving Odds API credits: the odds for a date are fetched at most once per hour
(Streamlit remembers the answer), no matter how many times the page reloads.
The "Refresh odds" button in the sidebar forces a new fetch.
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------

import io
import os
from contextlib import redirect_stdout          # captures text the other programs print
from datetime import datetime

import pandas as pd
import streamlit as st

# If the app is hosted online (Streamlit Community Cloud), the API key comes from
# the site's "Secrets" settings instead of the .env file. This has to happen
# BEFORE moneyline_model is imported, because that's when the key is read.
try:
    if "ODDS_API_KEY" in st.secrets:
        os.environ["ODDS_API_KEY"] = st.secrets["ODDS_API_KEY"]
except Exception:                                # no secrets file: running locally with .env
    pass

import moneyline_model as mm                     # your model (training, predictions, grading)

# ---------------------------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------------------------

st.set_page_config(page_title="NBA Moneyline Model", page_icon="🏀", layout="wide")


# ---------------------------------------------------------------------------
# CACHED DATA (Streamlit remembers these so they don't re-run on every click)
# ---------------------------------------------------------------------------

@st.cache_resource
def get_model():
    """Load the saved model once (trains one first if none exists)."""
    with redirect_stdout(io.StringIO()):
        return mm.load_model()


@st.cache_data(ttl=3600, show_spinner=False)
def get_odds(day_text: str):
    """
    DraftKings odds for one date, fetched at most once per hour.
    Returns (games, credits_remaining, error_message).
    """
    day = datetime.strptime(day_text, "%Y-%m-%d").date()
    printed = io.StringIO()
    try:
        with redirect_stdout(printed):           # fetch_odds prints "Credits remaining: N"
            games = mm.fetch_odds(day)
    except SystemExit as error:                  # fetch_odds stops the program on an API error
        return [], None, str(error)
    credits = None
    for line in printed.getvalue().splitlines():
        if line.startswith("Credits remaining:"):
            credits = line.split(":", 1)[1].strip()
    return games, credits, None


@st.cache_data(ttl=3600, show_spinner=False)
def get_predictions(day_text: str, model_trained: str):
    """Model % vs DraftKings % for every game that day (also saved to predictions_log.csv)."""
    games, credits, error = get_odds(day_text)
    if error or not games:
        return [], credits, error
    day = datetime.strptime(day_text, "%Y-%m-%d").date()
    with redirect_stdout(io.StringIO()):         # hide download messages from the page
        results = mm.predict_games(day, games, get_model())
        mm.save_log([row for r in results for row in r["rows"]])
    return results, credits, None


@st.cache_data(ttl=3600, show_spinner=False)
def get_graded():
    with redirect_stdout(io.StringIO()):
        return mm.graded_results()


# ---------------------------------------------------------------------------
# HELPERS FOR SHOWING TABLES
# ---------------------------------------------------------------------------

def color_edge(value):
    """Green for positive edge, red for negative (used to color the Edge column)."""
    if value >= mm.VALUE_EDGE:
        return "color: #1a7f37; font-weight: 600"
    if value <= -mm.VALUE_EDGE:
        return "color: #cf222e"
    return ""


def game_table(rows: list[dict]):
    """Turn one game's two team rows into a nicely formatted table."""
    df = pd.DataFrame(rows)[["team", "moneyline", "dk_fair_prob", "model_prob", "edge", "ev_per_100", "verdict"]]
    df.columns = ["Team", "ML", "DK fair %", "Model %", "Edge", "EV/$100", "Verdict"]
    return (
        df.style
        .format({"ML": "{:+d}", "DK fair %": "{:.1%}", "Model %": "{:.1%}", "Edge": "{:+.1%}", "EV/$100": "{:+.1f}"})
        .map(color_edge, subset=["Edge"])
    )


# ---------------------------------------------------------------------------
# SIDEBAR (date picker, refresh, model info)
# ---------------------------------------------------------------------------

saved = get_model()

with st.sidebar:
    st.header("Settings")
    today = datetime.now(mm.EASTERN).date()
    day = st.date_input("Game date", value=today)
    day_text = day.strftime("%Y-%m-%d")
    only_value = st.toggle("Show only games with a VALUE pick", value=False)

    if st.button("Refresh odds", help="Fetches new DraftKings odds now (uses Odds API credits)."):
        get_odds.clear()
        get_predictions.clear()

    st.divider()
    st.subheader("Model")
    st.caption(f"Trained {saved['trained']} on {saved['games']:,} games.")
    if st.button("Retrain model", help="Re-downloads this season's games and retrains (about a minute)."):
        with st.spinner("Training..."):
            printed = io.StringIO()
            with redirect_stdout(printed):
                mm.train()
        get_model.clear()
        get_predictions.clear()
        st.session_state["train_report"] = printed.getvalue()
        st.rerun()
    if "train_report" in st.session_state:
        with st.expander("Last training report"):
            st.code(st.session_state["train_report"], language=None)


# ---------------------------------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------------------------------

st.title("🏀 NBA Moneyline Model")
st.caption("The model's win % for each team compared with the % implied by the DraftKings moneyline.")

if not mm.API_KEY:
    st.error("Missing ODDS_API_KEY. Add it to your .env file (or the app's Secrets when hosted online).")
    st.stop()

tab_games, tab_record, tab_help = st.tabs(["Games", "Track record", "What the columns mean"])

# --- Tab 1: the games for the chosen date --------------------------------------------------------
with tab_games:
    with st.spinner("Getting DraftKings odds and NBA stats..."):
        results, credits, error = get_predictions(day_text, saved["trained"])

    if error:
        st.error(error)
    elif not results:
        st.info(f"No NBA games found for {day:%A, %B %d, %Y}.")
    else:
        all_rows = [row for r in results for row in r["rows"]]
        value_rows = [row for row in all_rows if row["value_flag"]]

        c1, c2, c3 = st.columns(3)
        c1.metric("Games", len(results))
        c2.metric("VALUE picks", len(value_rows))
        c3.metric("Odds API credits left", credits or "?")

        if value_rows:
            picks = ", ".join(f"**{r['team']}** ({r['moneyline']:+d}, edge {r['edge']:+.1%})" for r in value_rows)
            st.success(f"Model's VALUE picks: {picks}")

        for r in results:
            has_value = any(row["value_flag"] for row in r["rows"])
            if only_value and not has_value:
                continue
            with st.container(border=True):
                st.subheader(f"{r['away']} @ {r['home']}")
                st.caption(f"Tip-off {r['tip']:%I:%M %p ET}")
                if r["p_home"] is None:
                    st.warning("Couldn't match these teams to NBA stats.")
                elif not r["rows"]:
                    st.write(f"No DraftKings moneyline yet. Model: **{r['home']} {r['p_home']:.1%}**, "
                             f"**{r['away']} {1 - r['p_home']:.1%}**")
                else:
                    st.dataframe(game_table(r["rows"]), hide_index=True, width="stretch")

        st.caption(f"Odds are saved for up to an hour to save credits. VALUE = edge of at least "
                   f"{mm.VALUE_EDGE:.0%} and positive expected value. The model doesn't know about injuries.")

# --- Tab 2: how past predictions turned out -----------------------------------------------------
with tab_record:
    graded = get_graded()
    if graded.empty:
        st.info("No finished games in predictions_log.csv yet. Every date you open on the Games tab is "
                "saved, and its results show up here once those games are played.")
    else:
        s = mm.grade_summary(graded)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Graded", s["n"], help=f"Team-predictions graded, from {s['days']} game days")
        c2.metric("Model Brier score", f"{s['brier_model']:.4f}",
                  delta=f"{s['brier_model'] - s['brier_dk']:+.4f} vs DK", delta_color="inverse",
                  help="Lower is better. Negative difference = model more accurate than DraftKings.")
        if s["bets"]:
            c3.metric("VALUE picks record", f"{s['bet_wins']}-{s['bets'] - s['bet_wins']}")
            c4.metric("Profit", f"{s['profit']:+.2f} u", delta=f"{s['profit'] / s['bets']:+.1%} ROI",
                      help="Betting 1 unit on every VALUE pick.")
        else:
            c3.metric("VALUE picks record", "none yet")

        show = graded[["date", "team", "opponent", "moneyline", "dk_fair_prob", "model_prob", "edge", "value_flag", "WIN"]]
        show = show.sort_values("date", ascending=False).rename(columns={
            "date": "Date", "team": "Team", "opponent": "Opponent", "moneyline": "ML", "dk_fair_prob": "DK fair %",
            "model_prob": "Model %", "edge": "Edge", "value_flag": "VALUE pick", "WIN": "Won"})
        show["VALUE pick"] = show["VALUE pick"].astype(bool)
        show["Won"] = show["Won"].astype(bool)
        st.dataframe(
            show.style.format({"ML": "{:+d}", "DK fair %": "{:.1%}", "Model %": "{:.1%}", "Edge": "{:+.1%}"})
            .map(color_edge, subset=["Edge"]),
            hide_index=True, width="stretch",
        )

# --- Tab 3: explanation --------------------------------------------------------------------------
with tab_help:
    st.markdown(f"""
| Column | Meaning |
|---|---|
| **Team** | The team this row is about (away team listed first). |
| **ML** | The DraftKings moneyline. **−180** = bet $180 to win $100 (favourite). **+150** = bet $100 to win $150 (underdog). |
| **DK fair %** | The win chance DraftKings' odds imply, with their built-in cut (the "vig") removed. The market's opinion. |
| **Model %** | The win chance according to the model (team ratings, shooting, turnovers, rebounding, recent form, rest). |
| **Edge** | Model % minus DK fair %. **Positive** = team should do *better* than its moneyline suggests. **Negative** = *worse*. |
| **EV/$100** | Average profit or loss per $100 bet, *if the model is right*. |
| **Verdict** | **ABOVE line → VALUE**: edge of {mm.VALUE_EDGE:.0%}+ and positive EV. **below line**: edge of −{mm.VALUE_EDGE:.0%} or worse. **about fair**: in between. |

**Data:** game results and box scores from stats.nba.com (2021-22 onward) train the model; the DraftKings
moneyline comes from The Odds API.

**Caution:** real edges are usually a few points at most. A very large edge more often means the model is
missing something (like an injured star) than that DraftKings is wrong.
""")
