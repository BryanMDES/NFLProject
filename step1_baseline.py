"""
Step 1: NFL win-probability baseline vs. the betting market.

- Loads every NFL game since 1999 (nflverse via nflreadpy).
- Builds a simple Elo rating model, updated game by game (no peeking at the future).
- Converts closing moneylines into the market's no-vig win probability.
- Compares model vs. market on accuracy, Brier score, and log loss.
"""
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.metrics import brier_score_loss, log_loss

# ---------- 1. Load data ----------
games = nfl.load_schedules().to_pandas()
games = games[games["result"].notna()].copy()          # finished games only
games = games.sort_values(["season", "week", "gameday"]).reset_index(drop=True)
games["home_win"] = (games["result"] > 0).astype(int)  # result = home score - away score
games = games[games["result"] != 0]                    # drop ties (rare)

# ---------- 2. Elo model ----------
K = 20            # how fast ratings react to results
HFA = 48          # home-field advantage in Elo points (~2.5-3 pts on the spread)
REVERT = 1 / 3    # pull ratings 1/3 toward average between seasons

ratings, last_season = {}, None
elo_prob = []
for g in games.itertuples():
    if g.season != last_season:                       # new season: regress to mean
        ratings = {t: 1500 + (r - 1500) * (1 - REVERT) for t, r in ratings.items()}
        last_season = g.season
    h, a = ratings.get(g.home_team, 1500), ratings.get(g.away_team, 1500)
    hfa = 0 if g.location == "Neutral" else HFA
    p_home = 1 / (1 + 10 ** (-(h + hfa - a) / 400))
    elo_prob.append(p_home)                            # prediction made BEFORE the game

    # update after the game, scaled by margin of victory
    mov_mult = np.log(abs(g.result) + 1) * (2.2 / ((abs(h + hfa - a) * 0.001) + 2.2))
    shift = K * mov_mult * (g.home_win - p_home)
    ratings[g.home_team] = h + shift
    ratings[g.away_team] = a - shift

games["elo_prob"] = elo_prob

# ---------- 3. Market probability from moneylines ----------
def implied(ml):
    return np.where(ml < 0, -ml / (-ml + 100), 100 / (ml + 100))

has_ml = games["home_moneyline"].notna() & games["away_moneyline"].notna()
ph = implied(games.loc[has_ml, "home_moneyline"])
pa = implied(games.loc[has_ml, "away_moneyline"])
games.loc[has_ml, "market_prob"] = ph / (ph + pa)      # remove the bookmaker's vig

# ---------- 4. Evaluate on games where we have market odds ----------
test = games[has_ml & (games["season"] >= 2010)]
y = test["home_win"]

def report(name, p):
    acc = ((p > 0.5).astype(int) == y).mean()
    print(f"{name:<14} accuracy {acc:6.1%}   Brier {brier_score_loss(y, p):.4f}   "
          f"log loss {log_loss(y, p):.4f}")

print(f"Games evaluated: {len(test):,} ({test.season.min()}-{test.season.max()})\n")
report("Always home", np.full(len(y), y.mean()))
report("Elo model", test["elo_prob"])
report("Market", test["market_prob"])

# ---------- 5. The "bet heavy favorites" idea from earlier ----------
# Buy the favorite whenever market says >= 85%, at the market's no-vig price.
fav_home = test["market_prob"] >= 0.85
fav_away = test["market_prob"] <= 0.15
price = np.where(fav_home, test["market_prob"], 1 - test["market_prob"])
won = np.where(fav_home, test["home_win"] == 1, test["home_win"] == 0)
mask = (fav_home | fav_away).values
profit = np.where(won[mask], 1 - price[mask], -price[mask])
print(f"\nHeavy favorites (>=85%): {mask.sum()} bets, won {won[mask].mean():.1%}, "
      f"avg price {price[mask].mean():.1%}, profit per $1 staked "
      f"{profit.sum() / price[mask].sum():+.1%} (before fees/spread)")

games.to_csv("games_with_probs.csv", index=False)
