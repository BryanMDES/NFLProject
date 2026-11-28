"""
Step 2: add the information Elo can't see, then test whether the model beats the market.

New features (all computed from games BEFORE kickoff — no peeking):
  - Team offensive / defensive EPA per play (expected points added, from play-by-play),
    exponentially weighted so recent games count more
  - Starting QB's own EPA per dropback (career-weighted) -> captures backup QBs & injuries
  - QB change flag, rest days, divisional game, neutral site, dome, wind, temperature
  - Elo difference from step 1

Evaluation is walk-forward: to predict season S we train only on seasons before S.
"""
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import brier_score_loss, log_loss
from xgboost import XGBClassifier

FIRST_PBP, LAST = 2003, 2026
TEST_FROM = 2014
RELOCATE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}   # keep franchise history continuous

# ---------- Games + Elo + market (from step 1) ----------
g = pd.read_csv("games_with_probs.csv")
g = g[g.season >= FIRST_PBP].copy()
for c in ["home_team", "away_team"]:
    g[c + "_f"] = g[c].replace(RELOCATE)

# ---------- Play-by-play -> team-game efficiency ----------
cols = ["game_id", "season", "week", "posteam", "defteam", "epa", "play_type",
        "qb_dropback", "passer_player_id", "qb_epa"]
pbp = nfl.load_pbp(list(range(FIRST_PBP, LAST + 1))).select(cols).to_pandas()
plays = pbp[pbp.play_type.isin(["pass", "run"]) & pbp.epa.notna()].copy()
plays["posteam"] = plays.posteam.replace(RELOCATE)
plays["defteam"] = plays.defteam.replace(RELOCATE)

order = g[["game_id", "gameday"]].drop_duplicates()

off = plays.groupby(["game_id", "posteam"]).epa.mean().rename("off_epa").reset_index() \
           .rename(columns={"posteam": "team"})
dfn = plays.groupby(["game_id", "defteam"]).epa.mean().rename("def_epa").reset_index() \
           .rename(columns={"defteam": "team"})
tg = off.merge(dfn, on=["game_id", "team"]).merge(order, on="game_id") \
        .sort_values("gameday")

# Pre-game rating = EWM of PREVIOUS games only (shift(1)), carried across seasons
for col in ["off_epa", "def_epa"]:
    tg[col + "_pre"] = tg.groupby("team")[col].transform(
        lambda s: s.shift(1).ewm(span=10, min_periods=3).mean())

# QB efficiency: each QB's EPA per dropback, EWM over his own previous games
db = plays[plays.qb_dropback == 1]
qg = db.groupby(["game_id", "passer_player_id"]).agg(qb_epa=("qb_epa", "mean"),
                                                     n=("qb_epa", "size")).reset_index()
qg = qg[qg.n >= 10].merge(order, on="game_id").sort_values("gameday")
# rating after each game; a QB's next game looks this up (strictly earlier dates only)
qg["qb_epa_post"] = qg.groupby("passer_player_id").qb_epa.transform(
    lambda s: s.ewm(span=12, min_periods=1).mean())

qb_hist = qg[["passer_player_id", "gameday", "qb_epa_post"]].rename(
    columns={"passer_player_id": "qb_id"}).sort_values("gameday")
QB_PRIOR = -0.05   # unknown / rookie QB: below-average prior

def attach_qb(side):
    left = g[["game_id", "gameday", f"{side}_qb_id"]].rename(columns={f"{side}_qb_id": "qb_id"})
    left["qb_id"] = left.qb_id.fillna("unknown")
    left = left.sort_values("gameday")
    left["gameday"] = pd.to_datetime(left.gameday)
    right = qb_hist.copy()
    right["gameday"] = pd.to_datetime(right.gameday) + pd.Timedelta(days=1)  # strictly before
    m = pd.merge_asof(left, right, on="gameday", by="qb_id", direction="backward")
    return m.set_index("game_id")["qb_epa_post"].fillna(QB_PRIOR)

g["home_qb_epa"] = g.game_id.map(attach_qb("home"))
g["away_qb_epa"] = g.game_id.map(attach_qb("away"))

# QB changed vs. the team's previous game?
long = pd.concat([
    g[["game_id", "gameday", "home_team_f", "home_qb_id"]].set_axis(["game_id", "gameday", "team", "qb"], axis=1),
    g[["game_id", "gameday", "away_team_f", "away_qb_id"]].set_axis(["game_id", "gameday", "team", "qb"], axis=1),
]).sort_values("gameday")
long["qb_changed"] = (long.groupby("team").qb.shift(1) != long.qb).astype(int)

def side_merge(df, side):
    team_col = f"{side}_team_f"
    t = tg[["game_id", "team", "off_epa_pre", "def_epa_pre"]].rename(
        columns={"team": team_col, "off_epa_pre": f"{side}_off", "def_epa_pre": f"{side}_def"})
    q = long[["game_id", "team", "qb_changed"]].rename(
        columns={"team": team_col, "qb_changed": f"{side}_qb_changed"})
    return df.merge(t, on=["game_id", team_col], how="left").merge(q, on=["game_id", team_col], how="left")

g = side_merge(side_merge(g, "home"), "away")

# ---------- Feature matrix ----------
elo_logit = np.log(g.elo_prob / (1 - g.elo_prob))
X = pd.DataFrame({
    "elo_logit": elo_logit,
    "off_diff": g.home_off - g.away_off,
    "def_diff": g.home_def - g.away_def,          # positive = home defense WORSE
    "qb_diff": g.home_qb_epa - g.away_qb_epa,
    "home_qb_changed": g.home_qb_changed,
    "away_qb_changed": g.away_qb_changed,
    "rest_diff": (g.home_rest - g.away_rest).clip(-7, 7),
    "div_game": g.div_game,
    "neutral": (g.location == "Neutral").astype(int),
    "dome": g.roof.isin(["dome", "closed"]).astype(int),
    "wind": g.wind.fillna(0),
    "temp": g.temp.fillna(65),
})
X = X.fillna(0)
y = g.home_win.values
season = g.season.values

# ---------- Walk-forward evaluation ----------
pred_lr = np.full(len(g), np.nan)
pred_xgb = np.full(len(g), np.nan)
for s in range(TEST_FROM, LAST + 1):
    tr, te = (season < s) & (season >= FIRST_PBP + 1), season == s
    if te.sum() == 0:
        continue
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
    lr.fit(X[tr], y[tr]); pred_lr[te] = lr.predict_proba(X[te])[:, 1]
    xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                        eval_metric="logloss", verbosity=0)
    xgb.fit(X[tr], y[tr]); pred_xgb[te] = xgb.predict_proba(X[te])[:, 1]

g["p_lr"], g["p_xgb"] = pred_lr, pred_xgb
test = g[(g.season >= TEST_FROM) & g.market_prob.notna() & g.p_lr.notna()].copy()
yt = test.home_win

def report(name, p):
    acc = ((p > 0.5).astype(int) == yt).mean()
    print(f"{name:<22} accuracy {acc:6.1%}   Brier {brier_score_loss(yt, p):.4f}   "
          f"log loss {log_loss(yt, p):.4f}")

print(f"Test games: {len(test):,} ({TEST_FROM}-{test.season.max()}), walk-forward\n")
report("Elo only (step 1)", test.elo_prob)
report("Logistic + features", test.p_lr)
report("XGBoost + features", test.p_xgb)
report("Market", test.market_prob)

# Feature weights (last logistic model) for interpretation
coefs = pd.Series(lr[-1].coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
print("\nLogistic weights (standardized; + favors home):")
print(coefs.round(3).to_string())

# ---------- Betting backtest: only bet when model disagrees with the price ----------
def implied(ml):
    return np.where(ml < 0, -ml / (-ml + 100), 100 / (ml + 100))

test["price_home"] = implied(test.home_moneyline)   # real price, vig included
test["price_away"] = implied(test.away_moneyline)

def backtest(p_col, edge):
    p = test[p_col].values
    fee_h = 0.07 * test.price_home * (1 - test.price_home)   # Kalshi-style taker fee
    fee_a = 0.07 * test.price_away * (1 - test.price_away)
    ev_h = p - test.price_home - fee_h
    ev_a = (1 - p) - test.price_away - fee_a
    bet_h, bet_a = (ev_h > edge) & (ev_h >= ev_a), (ev_a > edge) & (ev_a > ev_h)
    cost = np.where(bet_h, test.price_home + fee_h, np.where(bet_a, test.price_away + fee_a, 0))
    win = np.where(bet_h, yt == 1, np.where(bet_a, yt == 0, False))
    pl = np.where(bet_h | bet_a, win * 1.0 - cost, 0)
    n = (bet_h | bet_a).sum()
    by_season = pd.Series(pl).groupby(test.season.values).sum()
    return n, pl.sum() / max(cost.sum(), 1e-9), (by_season > 0).sum(), by_season.size

print("\nBetting backtest ($1 payout contracts, vig + Kalshi taker fee included):")
for col, name in [("p_lr", "Logistic"), ("p_xgb", "XGBoost")]:
    for edge in [0.02, 0.05, 0.08]:
        n, roi, pos, tot = backtest(col, edge)
        print(f"  {name:<9} edge > {edge:.0%}: {n:4d} bets, return {roi:+6.1%}, "
              f"profitable seasons {pos}/{tot}")

g.to_csv("games_step2.csv", index=False)
