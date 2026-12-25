"""
moneyline_model.py

A machine-learning model that estimates each team's real chance of winning
and compares it with the chance implied by the DraftKings moneyline.

    Model says 61% to win, DraftKings' line implies 55%
      -> the team is likely to do BETTER than its moneyline suggests (value bet)
    Model says 40% to win, DraftKings' line implies 48%
      -> the team is likely to do WORSE than its moneyline suggests (avoid)

Where the data comes from (the same two sources as your other programs):
  1. nba_api (stats.nba.com): every game result + box score since 2021-22.
     It's used to TRAIN the model and to build each team's current form.
  2. The Odds API (DraftKings moneyline): today's prices, which become the
     "market" probability that the model is compared against.
     (fetch_odds() is reused from todays_games_report.py.)

How to run it:
    py moneyline_model.py train      # download history, train, test, save the model
    py moneyline_model.py predict    # today's games: model % vs DraftKings %
    py moneyline_model.py grade      # check the logged predictions against real results

Running with no command is the same as "predict" (and trains first if needed).
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------

import sys                                       # reads the command (train / predict / grade)
import time                                      # pauses between retries
from datetime import datetime
from pathlib import Path                         # file and folder paths

import joblib                                    # saves / loads the trained model to a file
import numpy as np                               # fast math on columns of numbers
import pandas as pd                              # tables of data ("DataFrames")
from nba_api.stats.endpoints import leaguegamelog    # every team's box score for every game
from sklearn.linear_model import LogisticRegression  # the model: turns stats into a win probability
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler     # puts every stat on the same scale

# Reuse the pieces you already wrote, so the odds come in exactly the same way.
from todays_games_report import API_KEY, EASTERN, fetch_odds, get_current_season, normalize

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"                         # cached game logs go here
MODEL_PATH = HERE / "models" / "moneyline_model.joblib"
LOG_PATH = HERE / "predictions_log.csv"          # every prediction is saved here for grading later

FIRST_SEASON_START = 2021                        # train from 2021-22 on (2020-21 had no fans: odd home edge)
PRIOR_GAMES = 10                                 # early in a season, blend in last season as if it were 10 games
PRIOR_KEEP = 0.7                                 # keep 70% of last season, pull 30% back toward league average
LAST_N = 10                                      # "recent form" window
VALUE_EDGE = 0.03                                # model must beat DraftKings by 3+ points to flag VALUE
MAX_RETRIES = 4

# The per-game stats we calculate for every team in every game.
METRICS = [
    "WIN",        # 1 = won, 0 = lost
    "OFF_RTG",    # points scored per 100 possessions
    "DEF_RTG",    # points allowed per 100 possessions
    "NET_RTG",    # OFF_RTG - DEF_RTG (the single best measure of team strength)
    "PACE",       # possessions per 48 minutes
    "EFG",        # effective FG% (3-pointers count 1.5x)
    "OPP_EFG",    # opponent's effective FG%
    "TOV_PCT",    # turnovers per possession used
    "OPP_TOV_PCT",
    "OREB_PCT",   # share of own misses rebounded
    "DREB_PCT",   # share of opponent misses rebounded
    "FTR",        # free throws made per field goal attempt
    "OPP_FTR",
]

# The inputs the model actually sees for each game. "D_" = home team minus away team.
FEATURES = (
    ["D_" + m for m in METRICS if m != "PACE"]
    + ["D_L10_NET_RTG", "D_L10_WIN", "HOME_REST", "AWAY_REST", "HOME_B2B", "AWAY_B2B"]
)


# ---------------------------------------------------------------------------
# STEP 1: DOWNLOAD GAME LOGS (nba_api)
# ---------------------------------------------------------------------------

def season_label(start_year: int) -> str:
    """2025 -> '2025-26'."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def all_seasons() -> list[str]:
    """Every season from FIRST_SEASON_START up to and including the current one."""
    current_start = int(get_current_season()[:4])
    return [season_label(y) for y in range(FIRST_SEASON_START, current_start + 1)]


def load_season(season: str, refresh: bool = False) -> pd.DataFrame:
    """
    One row per team per game for a whole regular season.
    Finished seasons are saved to data/ so they only download once.
    The current season is always re-downloaded (new games every night).
    """
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"gamelogs_{season}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, dtype={"GAME_ID": str})

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"Downloading {season} game logs (attempt {attempt}/{MAX_RETRIES})...")
            df = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star="Regular Season",
                player_or_team_abbreviation="T",          # T = team rows (not players)
                timeout=60,
            ).get_data_frames()[0]
            df["SEASON"] = season
            df.to_csv(cache, index=False)
            return df
        except Exception as error:
            print(f"  Failed: {error}")
            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)
    if cache.exists():                                     # download failed: fall back to old copy
        print(f"  Using the saved copy of {season} instead.")
        return pd.read_csv(cache, dtype={"GAME_ID": str})
    raise SystemExit(f"Could not download {season} game logs from stats.nba.com.")


def load_all_logs() -> pd.DataFrame:
    """Every season stacked into one table. The current season is refreshed."""
    current = get_current_season()
    frames = [load_season(s, refresh=(s == current)) for s in all_seasons()]
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# STEP 2: TURN BOX SCORES INTO ADVANCED STATS
# ---------------------------------------------------------------------------

def team_games(logs: pd.DataFrame) -> pd.DataFrame:
    """
    Pair each team's row with its opponent's row from the same game, then
    calculate ratings and the "four factors" for that single game.
    """
    box = ["PTS", "FGM", "FGA", "FG3M", "FTM", "FTA", "OREB", "DREB", "TOV", "MIN"]
    me = logs[["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ID", "TEAM_NAME", "MATCHUP", "WL"] + box]
    opp = logs[["GAME_ID", "TEAM_ID"] + box].rename(
        columns={c: "OPP_" + c for c in ["TEAM_ID"] + box}
    )
    g = me.merge(opp, on="GAME_ID")
    g = g[g["TEAM_ID"] != g["OPP_TEAM_ID"]].copy()        # drop "team vs itself" pairs

    g["GAME_DATE"] = pd.to_datetime(g["GAME_DATE"])
    g["HOME"] = g["MATCHUP"].str.contains("vs.").astype(int)   # "LAL vs. GSW" = home, "GSW @ LAL" = away
    g["WIN"] = (g["WL"] == "W").astype(float)

    # Possessions estimate (averaged over both teams, the standard formula).
    own_poss = g["FGA"] - g["OREB"] + g["TOV"] + 0.44 * g["FTA"]
    opp_poss = g["OPP_FGA"] - g["OPP_OREB"] + g["OPP_TOV"] + 0.44 * g["OPP_FTA"]
    poss = (own_poss + opp_poss) / 2

    g["OFF_RTG"] = 100 * g["PTS"] / poss
    g["DEF_RTG"] = 100 * g["OPP_PTS"] / poss
    g["NET_RTG"] = g["OFF_RTG"] - g["DEF_RTG"]
    g["PACE"] = 48 * poss / (g["MIN"] / 5)                 # MIN is team minutes (240 in a normal game)
    g["EFG"] = (g["FGM"] + 0.5 * g["FG3M"]) / g["FGA"]
    g["OPP_EFG"] = (g["OPP_FGM"] + 0.5 * g["OPP_FG3M"]) / g["OPP_FGA"]
    g["TOV_PCT"] = g["TOV"] / (g["FGA"] + 0.44 * g["FTA"] + g["TOV"])
    g["OPP_TOV_PCT"] = g["OPP_TOV"] / (g["OPP_FGA"] + 0.44 * g["OPP_FTA"] + g["OPP_TOV"])
    g["OREB_PCT"] = g["OREB"] / (g["OREB"] + g["OPP_DREB"])
    g["DREB_PCT"] = g["DREB"] / (g["DREB"] + g["OPP_OREB"])
    g["FTR"] = g["FTM"] / g["FGA"]
    g["OPP_FTR"] = g["OPP_FTM"] / g["OPP_FGA"]

    g["KEY"] = g["TEAM_NAME"].apply(normalize)              # matches the Odds API's team names
    return g[["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ID", "KEY", "HOME"] + METRICS]


# ---------------------------------------------------------------------------
# STEP 3: WHAT DID EACH TEAM LOOK LIKE *BEFORE* EACH GAME?
# ---------------------------------------------------------------------------
# The model must only see information that existed before tip-off. Otherwise
# it would "cheat" by peeking at the game it is predicting.

def add_pregame_features(g: pd.DataFrame) -> pd.DataFrame:
    """
    For every row, compute the team's averages using only EARLIER games that season.
    Rows for games not played yet (today's games) have empty stats; they get
    features too, which is exactly how today's predictions are made.
    """
    g = g.sort_values(["KEY", "GAME_DATE"]).reset_index(drop=True)
    seasons = sorted(g["SEASON"].unique())
    prev_season = {s: seasons[i - 1] for i, s in enumerate(seasons) if i > 0}

    # Each team's full-season averages, and the league's, for the "prior".
    team_season_avg = g.groupby(["KEY", "SEASON"])[METRICS].mean()
    league_season_avg = g.groupby("SEASON")[METRICS].mean()
    overall_avg = g[METRICS].mean()

    def prior_for(key, season):
        """Last season's numbers, pulled 30% toward league average (or league average if none)."""
        prev = prev_season.get(season)
        if prev is not None and (key, prev) in team_season_avg.index:
            last = team_season_avg.loc[(key, prev)]
            return PRIOR_KEEP * last + (1 - PRIOR_KEEP) * league_season_avg.loc[prev]
        return overall_avg

    priors = pd.DataFrame(
        [prior_for(k, s) for k, s in zip(g["KEY"], g["SEASON"])], index=g.index
    )

    grp = g.groupby(["KEY", "SEASON"])
    played = g["WIN"].notna().astype(int)
    games_before = grp["WIN"].transform(lambda s: s.notna().cumsum()) - played

    for m in METRICS:
        filled = g[m].fillna(0)
        sum_before = filled.groupby([g["KEY"], g["SEASON"]]).cumsum() - filled
        # Season-to-date average, blended with last season while the sample is small.
        g["PRE_" + m] = (sum_before + PRIOR_GAMES * priors[m]) / (games_before + PRIOR_GAMES)

    # Recent form: average of the previous LAST_N games.
    for m in ["NET_RTG", "WIN"]:
        recent = grp[m].transform(lambda s: s.shift(1).rolling(LAST_N, min_periods=1).mean())
        g[f"L10_{m}"] = recent.fillna(g["PRE_" + m])

    # Rest: days since the team's previous game (first game of the season counts as well rested).
    rest = grp["GAME_DATE"].diff().dt.days
    g["REST"] = rest.fillna(7).clip(upper=7)
    g["B2B"] = (g["REST"] == 1).astype(int)              # back-to-back (played yesterday)
    return g


def build_matchups(g: pd.DataFrame) -> pd.DataFrame:
    """One row per game: home team's pre-game numbers minus the away team's."""
    home = g[g["HOME"] == 1].set_index("GAME_ID")
    away = g[g["HOME"] == 0].set_index("GAME_ID")
    away = away.loc[away.index.intersection(home.index)]
    home = home.loc[away.index]

    games = pd.DataFrame(index=home.index)
    games["GAME_DATE"] = home["GAME_DATE"]
    games["SEASON"] = home["SEASON"]
    games["HOME_KEY"] = home["KEY"]
    games["AWAY_KEY"] = away["KEY"]
    games["HOME_WIN"] = home["WIN"]                       # the answer the model learns (empty for future games)
    for m in METRICS:
        if m != "PACE":
            games["D_" + m] = home["PRE_" + m] - away["PRE_" + m]
    games["D_L10_NET_RTG"] = home["L10_NET_RTG"] - away["L10_NET_RTG"]
    games["D_L10_WIN"] = home["L10_WIN"] - away["L10_WIN"]
    games["HOME_REST"] = home["REST"]
    games["AWAY_REST"] = away["REST"]
    games["HOME_B2B"] = home["B2B"]
    games["AWAY_B2B"] = away["B2B"]
    return games.sort_values("GAME_DATE")


# ---------------------------------------------------------------------------
# STEP 4: TRAIN AND TEST THE MODEL
# ---------------------------------------------------------------------------

def new_model():
    """Logistic regression: a simple, well-calibrated model for win probabilities."""
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=2.0, max_iter=2000))   # alpha = how strongly to avoid overfitting


def train() -> None:
    logs = load_all_logs()
    games = build_matchups(add_pregame_features(team_games(logs)))
    games = games.dropna(subset=["HOME_WIN"] + FEATURES)

    # Honest test: train on older seasons, test on the most recent FINISHED season,
    # which the model never sees during this step.
    current = get_current_season()
    finished = sorted(s for s in games["SEASON"].unique() if s != current)
    test_season = finished[-1]
    train_set = games[games["SEASON"] < test_season]
    test_set = games[games["SEASON"] == test_season]

    model = new_model().fit(train_set[FEATURES], train_set["HOME_WIN"])
    p = model.predict_proba(test_set[FEATURES])[:, 1]
    y = test_set["HOME_WIN"]
    home_rate = train_set["HOME_WIN"].mean()
    baseline = np.full(len(y), home_rate)

    print(f"\nTest on {test_season} ({len(test_set)} games; trained on {len(train_set)} earlier games)")
    print(f"  {'':<28}{'Model':>10}{'Baseline*':>12}")
    print(f"  {'Accuracy (picked winner)':<28}{accuracy_score(y, p > 0.5):>10.1%}{max(home_rate, 1 - home_rate):>12.1%}")
    print(f"  {'Log loss (lower = better)':<28}{log_loss(y, p):>10.4f}{log_loss(y, baseline):>12.4f}")
    print(f"  {'Brier score (lower = better)':<28}{brier_score_loss(y, p):>10.4f}{brier_score_loss(y, baseline):>12.4f}")
    print(f"  * Baseline = always give the home team {home_rate:.1%}")

    # Calibration: when the model says ~X%, does the team win ~X% of the time?
    print("\n  Calibration check (model's predicted % vs. how often it really happened):")
    bins = pd.cut(p, [0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0])
    table = pd.DataFrame({"bin": bins, "p": p, "y": y.values}).groupby("bin", observed=True)
    for b, row in table.agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size")).iterrows():
        print(f"    {str(b):<12} predicted {row.pred:6.1%}   actual {row.actual:6.1%}   ({int(row.n)} games)")

    # Final model: refit on EVERY played game (including this season so far) and save it.
    final = new_model().fit(games[FEATURES], games["HOME_WIN"])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {"model": final, "features": FEATURES, "trained": datetime.now().isoformat(timespec="minutes"),
         "games": len(games)},
        MODEL_PATH,
    )
    print(f"\nSaved model trained on {len(games)} games -> {MODEL_PATH.relative_to(HERE)}")

    # Which stats matter most (bigger = more influence; sign shows direction for the home team).
    coefs = pd.Series(final[-1].coef_[0], index=FEATURES).sort_values(key=abs, ascending=False)
    print("\n  Most important inputs (standardized weights):")
    for name, w in coefs.head(6).items():
        print(f"    {name:<16} {w:+.3f}")


# ---------------------------------------------------------------------------
# STEP 5: MONEYLINE MATH
# ---------------------------------------------------------------------------

def implied_prob(american: int) -> float:
    """-150 -> 60.0%,  +130 -> 43.5%. (Includes DraftKings' built-in margin, the 'vig'.)"""
    return -american / (-american + 100) if american < 0 else 100 / (american + 100)


def profit_per_dollar(american: int) -> float:
    """How much a $1 winning bet profits: -150 -> $0.667, +130 -> $1.30."""
    return 100 / -american if american < 0 else american / 100


# ---------------------------------------------------------------------------
# STEP 6: TODAY'S PREDICTIONS
# ---------------------------------------------------------------------------

def load_model():
    if not MODEL_PATH.exists():
        print("No saved model yet, so training one first...\n")
        train()
    return joblib.load(MODEL_PATH)


def predict_games(day, odds_games: list[dict], saved: dict) -> list[dict]:
    """
    The prediction math, with no printing, so both the terminal version and the
    Streamlit web page (streamlit_app.py) can use it.
    Returns one dict per game: teams, tip-off time, model %, and a row per team
    comparing the model with the DraftKings moneyline ("rows" is empty if no line yet).
    """
    model, features = saved["model"], saved["features"]

    # Each team's history up to now, plus a blank "not played yet" row for every game that day.
    g = team_games(load_all_logs())
    g = g[g["GAME_DATE"] < pd.Timestamp(day)]             # ignore anything on/after the chosen day
    season = get_current_season()
    future = []
    for i, game in enumerate(odds_games):
        for team, is_home in [(game["home_team"], 1), (game["away_team"], 0)]:
            future.append({"GAME_ID": f"TODAY_{i}", "GAME_DATE": pd.Timestamp(day), "SEASON": season,
                           "KEY": normalize(team), "HOME": is_home})
    g = pd.concat([g, pd.DataFrame(future)], ignore_index=True)
    upcoming = build_matchups(add_pregame_features(g))

    results = []
    for i, game in enumerate(odds_games):
        home, away = game["home_team"], game["away_team"]
        tip = datetime.fromisoformat(game["commence_time"].replace("Z", "+00:00")).astimezone(EASTERN)
        result = {"home": home, "away": away, "tip": tip, "p_home": None, "rows": []}
        results.append(result)

        game_id = f"TODAY_{i}"
        if game_id not in upcoming.index or upcoming.loc[[game_id], features].isna().any(axis=None):
            continue                                       # teams couldn't be matched to NBA stats
        p_home = float(model.predict_proba(upcoming.loc[[game_id], features])[0, 1])
        result["p_home"] = p_home
        model_p = {home: p_home, away: 1 - p_home}

        # DraftKings moneyline prices.
        h2h = next((m for b in game["bookmakers"] for m in b["markets"] if m["key"] == "h2h"), None)
        if h2h is None:
            continue                                       # no DraftKings moneyline posted yet
        price = {o["name"]: o["price"] for o in h2h["outcomes"]}
        raw = {t: implied_prob(price[t]) for t in (home, away)}
        vig_total = raw[home] + raw[away]
        fair = {t: raw[t] / vig_total for t in (home, away)}     # remove the vig so both sides sum to 100%

        for t in (away, home):
            edge = model_p[t] - fair[t]
            ev = 100 * (model_p[t] * profit_per_dollar(price[t]) - (1 - model_p[t]))
            if edge >= VALUE_EDGE and ev > 0:
                verdict = "ABOVE line -> VALUE"
            elif edge <= -VALUE_EDGE:
                verdict = "below line"
            else:
                verdict = "about fair"
            result["rows"].append({"date": str(day), "team": t, "opponent": away if t == home else home,
                                   "home": int(t == home), "moneyline": price[t],
                                   "dk_fair_prob": round(fair[t], 4), "model_prob": round(model_p[t], 4),
                                   "edge": round(edge, 4), "ev_per_100": round(ev, 2), "verdict": verdict,
                                   "value_flag": int(verdict.endswith("VALUE"))})
    return results


def predict(day_text: str | None = None) -> None:
    """Terminal version: ask for a date, print the comparison, save it to the log."""
    if not API_KEY:
        raise SystemExit("Missing ODDS_API_KEY. Set it in your .env file first.")
    saved = load_model()

    if day_text is None:
        day_text = input("Enter a date (YYYY-MM-DD), or press Enter for today: ").strip()
    day = datetime.now(EASTERN).date() if day_text == "" else datetime.strptime(day_text, "%Y-%m-%d").date()

    odds_games = fetch_odds(day)                          # DraftKings moneyline + spread (your existing code)
    if not odds_games:
        raise SystemExit(f"No games found for {day}.")
    results = predict_games(day, odds_games, saved)

    print(f"\nModel win % vs DraftKings moneyline for {day}   (model trained {saved['trained']})")
    print("=" * 78)
    for r in results:
        home, away = r["home"], r["away"]
        print(f"\n{away} @ {home}  ({r['tip']:%I:%M %p ET})")
        if r["p_home"] is None:
            print("  Could not match these teams to NBA stats; skipping.")
            continue
        if not r["rows"]:
            print(f"  Model: {home} {r['p_home']:.1%}, {away} {1 - r['p_home']:.1%}   (no DraftKings moneyline yet)")
            continue
        print(f"  {'Team':<26}{'ML':>6}{'DK fair %':>11}{'Model %':>10}{'Edge':>8}{'EV/$100':>9}  Verdict")
        for row in r["rows"]:
            print(f"  {row['team']:<26}{row['moneyline']:>+6d}{row['dk_fair_prob']:>11.1%}{row['model_prob']:>10.1%}"
                  f"{row['edge']:>+8.1%}{row['ev_per_100']:>+9.1f}  {row['verdict']}")

    print("\nEdge = model % - DraftKings fair % (vig removed). Positive = team should beat its moneyline.")
    print(f"VALUE is flagged when edge >= {VALUE_EDGE:.0%} and the bet has positive expected value.")
    save_log([row for r in results for row in r["rows"]])


def save_log(rows: list[dict]) -> None:
    """Append today's predictions to predictions_log.csv (re-running a day replaces that day's rows)."""
    if not rows:
        return
    new = pd.DataFrame(rows).drop(columns=["verdict"], errors="ignore")
    if LOG_PATH.exists():
        old = pd.read_csv(LOG_PATH)
        old = old[~old.set_index(["date", "team"]).index.isin(new.set_index(["date", "team"]).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["date", "team"]).to_csv(LOG_PATH, index=False)
    print(f"Saved {len(rows)} predictions to {LOG_PATH.name}")


# ---------------------------------------------------------------------------
# STEP 7: GRADE PAST PREDICTIONS (does the model actually beat DraftKings?)
# ---------------------------------------------------------------------------

def graded_results() -> pd.DataFrame:
    """Logged predictions joined with the real results (WIN column). Empty if none have finished."""
    if not LOG_PATH.exists():
        return pd.DataFrame()
    log = pd.read_csv(LOG_PATH)
    g = team_games(load_all_logs())
    results = g.assign(date=g["GAME_DATE"].dt.strftime("%Y-%m-%d"))[["date", "KEY", "WIN"]]
    log["KEY"] = log["team"].apply(normalize)
    return log.merge(results, on=["date", "KEY"], how="inner")


def grade_summary(graded: pd.DataFrame) -> dict:
    """Model vs DraftKings accuracy, plus the record and profit of the VALUE picks."""
    y = graded["WIN"]
    bets = graded[graded["value_flag"] == 1]
    profit = float(np.where(bets["WIN"] == 1, bets["moneyline"].apply(profit_per_dollar), -1.0).sum()) if len(bets) else 0.0
    return {
        "n": len(graded), "days": graded["date"].nunique(),
        "brier_model": brier_score_loss(y, graded["model_prob"]),
        "brier_dk": brier_score_loss(y, graded["dk_fair_prob"]),
        "bets": len(bets), "bet_wins": int(bets["WIN"].sum()), "profit": profit,
    }


def grade() -> None:
    if not LOG_PATH.exists():
        raise SystemExit("No predictions_log.csv yet. Run 'predict' on a few game days first.")
    graded = graded_results()
    if graded.empty:
        raise SystemExit("None of the logged games have finished yet.")
    s = grade_summary(graded)
    print(f"\nGraded {s['n']} team-predictions from {s['days']} game days")
    print(f"  Brier score  model {s['brier_model']:.4f}   DraftKings {s['brier_dk']:.4f}   (lower = better)")
    if s["bets"]:
        print(f"  VALUE picks: {s['bet_wins']}-{s['bets'] - s['bet_wins']}, "
              f"{s['profit']:+.2f} units on 1-unit bets (ROI {s['profit'] / s['bets']:+.1%})")
    else:
        print("  No VALUE picks have been graded yet.")


# ---------------------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "predict"
    if command == "train":
        train()
    elif command == "predict":
        predict(sys.argv[2] if len(sys.argv) > 2 else None)
    elif command == "grade":
        grade()
    else:
        raise SystemExit("Usage: py moneyline_model.py [train | predict [YYYY-MM-DD] | grade]")
