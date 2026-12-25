"""
todays_games_report.py

Combines two things into one report:
  1. DraftKings moneyline + spread for the games on a chosen day (The Odds API),
     using the same request logic as dk-data-collection.py.
  2. Team stats for BOTH teams in each game (nba_api / stats.nba.com):
     record, offensive / defensive / net rating, pace, shooting efficiency, etc.

The team stats are printed directly UNDER each game's odds lines.
Your original dk-data-collection.py is not touched or imported by this file.
"""

# ---------------------------------------------------------------------------
# IMPORTS (libraries we borrow code from)
# ---------------------------------------------------------------------------

# Reads your .env file and loads the ODDS_API_KEY into the program.
from dotenv import load_dotenv
load_dotenv()

import os                                        # lets us read the API key from the environment
import time                                      # lets us pause between retries
import requests                                  # downloads odds data from the internet
import pandas as pd                              # tables of data ("DataFrames") for the team stats
from datetime import datetime, timedelta, timezone   # dates, times and time arithmetic
from zoneinfo import ZoneInfo                    # time zone support (Eastern time)
from nba_api.stats.endpoints import leaguedashteamstats   # nba_api tool that returns team stats

# ---------------------------------------------------------------------------
# SETTINGS (change these if you want different behavior)
# ---------------------------------------------------------------------------

API_KEY = os.environ.get("ODDS_API_KEY")         # the Odds API key from your .env file
EASTERN = ZoneInfo("America/New_York")           # NBA game days are counted in Eastern time
MAX_RETRIES = 4                                  # how many times to retry the NBA stats site if it fails
REQUEST_TIMEOUT = 60                             # seconds to wait for the NBA stats site
LAST_N_GAMES = 10                                # "recent form" window (last 10 games)

# The Odds API calls the Clippers "Los Angeles Clippers", but stats.nba.com calls
# them "LA Clippers". This table translates names so the two sources line up.
NAME_FIXES = {"la clippers": "los angeles clippers"}

# Width (in characters) of each column when we print the side-by-side table.
LABEL_WIDTH = 26                                 # width of the stat name column
TEAM_WIDTH = 32                                  # width of each team's column (fits "Portland Trail Blazers (away)")


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS: SEASON AND NAMES
# ---------------------------------------------------------------------------

def get_current_season() -> str:
    """Return the current NBA season in the format the API wants, e.g. '2026-27'."""
    today = datetime.now(EASTERN).date()         # today's date in Eastern time
    # The NBA season starts in October, so Oct-Dec belongs to the season starting this year.
    start_year = today.year if today.month >= 10 else today.year - 1
    end_short = str(start_year + 1)[-2:]         # last two digits of the end year, e.g. '27'
    return f"{start_year}-{end_short}"           # combine into '2026-27'


def normalize(name: str) -> str:
    """Make a team name easy to compare: lowercase, trimmed, and with known name differences fixed."""
    name = name.strip().lower()                  # remove stray spaces and capital letters
    return NAME_FIXES.get(name, name)            # swap in the matching name if we know a difference


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS: DOWNLOADING TEAM STATS
# ---------------------------------------------------------------------------

def fetch_team_stats(season: str, measure_type: str, last_n_games: int = 0) -> pd.DataFrame:
    """
    Download one table of team stats (one row per team).
    measure_type: 'Advanced' (ratings, pace, efficiency) or 'Base' (points, etc.)
    last_n_games: 0 means the whole season; 10 means only each team's last 10 games.
    """
    for attempt in range(1, MAX_RETRIES + 1):    # try up to MAX_RETRIES times
        try:
            label = f"{measure_type}, last {last_n_games}" if last_n_games else measure_type
            print(f"Downloading team stats ({label}) attempt {attempt}/{MAX_RETRIES}...")
            response = leaguedashteamstats.LeagueDashTeamStats(
                season=season,                                  # which season
                season_type_all_star="Regular Season",          # regular season games only
                measure_type_detailed_defense=measure_type,     # 'Advanced' or 'Base'
                per_mode_detailed="PerGame",                    # per-game averages
                last_n_games=last_n_games,                      # 0 = full season
                timeout=REQUEST_TIMEOUT,                        # give up waiting after this long
            )
            df = response.get_data_frames()[0]                  # turn the response into a table
            df["KEY"] = df["TEAM_NAME"].apply(normalize)        # add a matching key column
            return df.set_index("KEY")                          # use that key to look teams up fast
        except Exception as error:                              # anything went wrong
            print(f"  Failed: {error}")
            if attempt < MAX_RETRIES:                           # if we have attempts left...
                wait_seconds = 5 * attempt                      # ...wait longer each time (5s, 10s, 15s)
                print(f"  Retrying in {wait_seconds} seconds...")
                time.sleep(wait_seconds)
    return pd.DataFrame()                                       # all attempts failed: return an empty table


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS: FORMATTING TEAM STATS FOR PRINTING
# ---------------------------------------------------------------------------

def get_value(row, column):
    """Safely read one value from a team's row. Returns None if it's missing."""
    if row is None or column not in row.index:   # no row, or this column doesn't exist
        return None
    value = row[column]                          # read the value
    return None if pd.isna(value) else value     # treat empty values as missing


def stat_with_rank(row, column, decimals=1, scale=1.0, suffix=""):
    """
    Format a stat like '118.4 (#3)'. The (#3) is the team's league rank (1 = best).
    scale=100 turns fractions like 0.557 into 55.7; suffix adds a '%' sign.
    """
    value = get_value(row, column)               # the stat itself
    if value is None:
        return "n/a"                             # stat not available
    text = f"{value * scale:.{decimals}f}{suffix}"   # round it and add the suffix
    rank = get_value(row, column + "_RANK")      # the stats site stores ranks in "<STAT>_RANK" columns
    if rank is not None:
        text += f" (#{int(rank)})"               # add the league rank
    return text


def build_team_lines(key, adv, last10, base):
    """Build a list of (label, value) lines of stats for ONE team."""
    # Look up this team's row in each table (None if the team wasn't found).
    adv_row = adv.loc[key] if key in adv.index else None
    last_row = last10.loc[key] if key in last10.index else None
    base_row = base.loc[key] if key in base.index else None

    # Season record, e.g. '9-3  (75.0%)'.
    wins, losses = get_value(adv_row, "W"), get_value(adv_row, "L")
    win_pct = get_value(adv_row, "W_PCT")
    if wins is None or losses is None:
        record = "n/a"
    else:
        record = f"{int(wins)}-{int(losses)}"
        if win_pct is not None:
            record += f"  ({win_pct * 100:.1f}%)"

    # Last-10 record, e.g. '7-3'.
    l_wins, l_losses = get_value(last_row, "W"), get_value(last_row, "L")
    last_record = "n/a" if l_wins is None or l_losses is None else f"{int(l_wins)}-{int(l_losses)}"

    # Points per game comes from the 'Base' table.
    ppg = get_value(base_row, "PTS")
    ppg_text = "n/a" if ppg is None else f"{ppg:.1f}"

    # Each tuple is (what to call the stat, the formatted value).
    return [
        ("Record (W-L)", record),
        ("Points per game", ppg_text),
        ("Offensive rating", stat_with_rank(adv_row, "OFF_RATING")),
        ("Defensive rating", stat_with_rank(adv_row, "DEF_RATING")),
        ("Net rating", stat_with_rank(adv_row, "NET_RATING")),
        ("Pace", stat_with_rank(adv_row, "PACE")),
        ("Effective FG% (eFG)", stat_with_rank(adv_row, "EFG_PCT", scale=100, suffix="%")),
        ("True shooting% (TS)", stat_with_rank(adv_row, "TS_PCT", scale=100, suffix="%")),
        ("Turnover %", stat_with_rank(adv_row, "TM_TOV_PCT", scale=100, suffix="%")),
        ("Assist %", stat_with_rank(adv_row, "AST_PCT", scale=100, suffix="%")),
        ("Rebound %", stat_with_rank(adv_row, "REB_PCT", scale=100, suffix="%")),
        (f"Last {LAST_N_GAMES} record", last_record),
        (f"Last {LAST_N_GAMES} off. rating", stat_with_rank(last_row, "OFF_RATING")),
        (f"Last {LAST_N_GAMES} def. rating", stat_with_rank(last_row, "DEF_RATING")),
        (f"Last {LAST_N_GAMES} net rating", stat_with_rank(last_row, "NET_RATING")),
    ]


def print_team_comparison(away, home, adv, last10, base):
    """Print both teams' stats side by side, one stat per row."""
    away_lines = build_team_lines(normalize(away), adv, last10, base)   # stats for the away team
    home_lines = build_team_lines(normalize(home), adv, last10, base)   # stats for the home team

    print("  Team stats (league rank in parentheses, #1 = best):")
    print(f"    {'':<{LABEL_WIDTH}}{away + ' (away)':<{TEAM_WIDTH}}{home + ' (home)':<{TEAM_WIDTH}}")
    # zip() walks through both lists together so each row shows the same stat for both teams.
    for (label, away_value), (_, home_value) in zip(away_lines, home_lines):
        print(f"    {label:<{LABEL_WIDTH}}{away_value:<{TEAM_WIDTH}}{home_value:<{TEAM_WIDTH}}")


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS: DRAFTKINGS ODDS (same logic as dk-data-collection.py)
# ---------------------------------------------------------------------------

def fetch_odds(day):
    """Ask The Odds API for DraftKings moneyline + spread for every NBA game on `day`."""
    # Start = midnight Eastern on the chosen day. End = 24 hours later.
    start_et = datetime(day.year, day.month, day.day, tzinfo=EASTERN)
    end_et = start_et + timedelta(days=1)

    fmt = "%Y-%m-%dT%H:%M:%SZ"                                   # the time format the API expects
    start_utc = start_et.astimezone(timezone.utc).strftime(fmt)  # convert to UTC and format
    end_utc = end_et.astimezone(timezone.utc).strftime(fmt)

    url = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/"   # NBA odds address
    params = {
        "apiKey": API_KEY,                # proves who you are
        "regions": "us",                  # US sportsbooks
        "markets": "h2h,spreads",         # h2h = moneyline, spreads = point spread
        "bookmakers": "draftkings",       # only DraftKings
        "oddsFormat": "american",         # odds like -150 or +130
        "commenceTimeFrom": start_utc,    # only games starting in our window
        "commenceTimeTo": end_utc,
    }

    response = requests.get(url, params=params, timeout=30)      # send the request
    if response.status_code != 200:                              # 200 = success
        raise SystemExit(f"API error {response.status_code}: {response.text}")

    print(f"Credits remaining: {response.headers.get('x-requests-remaining')}")   # free credits left
    return response.json()                                       # list of games


def print_odds(game):
    """Print the DraftKings moneyline and spread lines for one game."""
    # If DraftKings hasn't posted odds yet, say so.
    if not game["bookmakers"]:
        print("  No DraftKings odds posted yet.")
        return

    # bookmakers[0] is DraftKings, since it's the only one we asked for.
    for market in game["bookmakers"][0]["markets"]:
        if market["key"] == "h2h":                               # moneyline
            print("  Moneyline:")
            for o in market["outcomes"]:
                print(f"    {o['name']:<25} {o['price']:+d}")
        elif market["key"] == "spreads":                         # point spread
            print("  Spread:")
            for o in market["outcomes"]:
                print(f"    {o['name']:<25} {o['point']:+g}  ({o['price']:+d})")


# ---------------------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------------------

def main() -> None:
    # If no key was found, stop with a clear message.
    if not API_KEY:
        raise SystemExit("Missing ODDS_API_KEY. Set it in your .env file first.")

    # Let the user type a date. Pressing Enter means today.
    day_text = input("Enter a date (YYYY-MM-DD), or press Enter for today: ").strip()
    if day_text == "":
        day = datetime.now(EASTERN).date()                       # today in Eastern time
    else:
        day = datetime.strptime(day_text, "%Y-%m-%d").date()     # convert typed text to a date

    games = fetch_odds(day)                                      # get the day's games and odds
    if not games:                                                # empty list = no games that day
        raise SystemExit(f"No games found for {day}.")

    # Download the team stats once (not once per game) to keep things fast.
    season = get_current_season()
    adv = fetch_team_stats(season, "Advanced")                   # ratings, pace, efficiency, record
    last10 = fetch_team_stats(season, "Advanced", LAST_N_GAMES)  # same stats, last 10 games only
    base = fetch_team_stats(season, "Base")                      # points per game, etc.
    if adv.empty:
        print("\nWARNING: team stats could not be downloaded, so only odds will be shown.")

    print(f"\nNBA odds + team stats for {day} (DraftKings, {season} season)\n" + "=" * 70)

    for game in games:                                           # repeat for every game
        home, away = game["home_team"], game["away_team"]

        # Convert tip-off from UTC to Eastern, like "07:30 PM ET".
        tip = datetime.fromisoformat(game["commence_time"].replace("Z", "+00:00"))
        tip_et = tip.astimezone(EASTERN).strftime("%I:%M %p ET")

        print(f"\n{away} @ {home}  ({tip_et})")
        print_odds(game)                                         # the lines from your original program
        if not adv.empty:
            print_team_comparison(away, home, adv, last10, base) # team stats go UNDER the lines


# Only run main() when this file is run directly (not when imported).
if __name__ == "__main__":
    main()
