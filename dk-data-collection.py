# Reads your .env file and loads the key into the program.
from dotenv import load_dotenv
load_dotenv()

# os: lets us read the key. requests: downloads data from the internet.
# datetime/zoneinfo: handle dates and time zones.
import os
import requests
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

# Get the key from the .env file.
API_KEY = os.environ.get("ODDS_API_KEY")

# If no key was found, stop with a clear message.
if not API_KEY:
    raise SystemExit("Missing ODDS_API_KEY. Set it in your terminal first.")

# NBA game days are counted in Eastern time, so we use that time zone.
EASTERN = ZoneInfo("America/New_York")

# Pause and let the user type a date. .strip() removes accidental spaces.
day_text = input("Enter a date (YYYY-MM-DD), or press Enter for today: ").strip()

# If they just pressed Enter, use today's date. Otherwise, convert
# their typed text (like "2026-11-11") into a real date.
if day_text == "":
    day = datetime.now(EASTERN).date()
else:
    day = datetime.strptime(day_text, "%Y-%m-%d").date()

# The API wants a start and end time in UTC (worldwide standard time).
# Start = midnight Eastern on your chosen day. End = 24 hours later.
start_et = datetime(day.year, day.month, day.day, tzinfo=EASTERN)
end_et = start_et + timedelta(days=1)

# This is the exact text format the API expects.
fmt = "%Y-%m-%dT%H:%M:%SZ"

# Convert both times to UTC and write them in that format.
start_utc = start_et.astimezone(timezone.utc).strftime(fmt)
end_utc = end_et.astimezone(timezone.utc).strftime(fmt)

# The web address for NBA odds.
url = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/"

# The settings we send with the request.
params = {
    "apiKey": API_KEY,                # proves who you are
    "regions": "us",                  # US sportsbooks
    "markets": "h2h,spreads",         # h2h = moneyline, spreads = point spread
    "bookmakers": "draftkings",       # only DraftKings
    "oddsFormat": "american",         # odds like -150 or +130
    "commenceTimeFrom": start_utc,    # only games starting in our window
    "commenceTimeTo": end_utc,
}

# Send the request (give up after 30 seconds).
response = requests.get(url, params=params, timeout=30)

# 200 means success. Anything else means a problem, so stop and show it.
if response.status_code != 200:
    raise SystemExit(f"API error {response.status_code}: {response.text}")

# Turn the response into Python lists and dictionaries.
games = response.json()

# Show how many free credits are left.
print(f"Credits remaining: {response.headers.get('x-requests-remaining')}")

# An empty list means no games were found for that day.
if not games:
    raise SystemExit(f"No games found for {day}.")

#Print each game
print(f"\nNBA odds for {day} (DraftKings)\n" + "=" * 50)

# Repeat the block below once for every game.
for game in games:
    home = game["home_team"]
    away = game["away_team"]

    # Convert the tip-off time from UTC to Eastern, like "07:30 PM ET".
    tip = datetime.fromisoformat(game["commence_time"].replace("Z", "+00:00"))
    tip_et = tip.astimezone(EASTERN).strftime("%I:%M %p ET")

    print(f"\n{away} @ {home}  ({tip_et})")

    # If DraftKings hasn't posted odds yet, say so and skip to the next game.
    if not game["bookmakers"]:
        print("  No DraftKings odds posted yet.")
        continue

    # bookmakers[0] is DraftKings, since it's the only one we asked for.
    for market in game["bookmakers"][0]["markets"]:

        # Moneyline: print each team and its price.
        if market["key"] == "h2h":
            print("  Moneyline:")
            for o in market["outcomes"]:
                print(f"    {o['name']:<25} {o['price']:+d}")

        # Spread: print each team, its point spread, and the price.
        elif market["key"] == "spreads":
            print("  Spread:")
            for o in market["outcomes"]:
                print(f"    {o['name']:<25} {o['point']:+g}  ({o['price']:+d})")
                