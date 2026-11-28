# NFL Win Probability vs. the Betting Market

Sportsbook closing lines are widely treated as near-efficient forecasts of game
outcomes. This project asks a specific question: starting from a simple Elo
rating system and adding team/QB efficiency features, how close can a model
get to the market's own win probability — and is there ever a real edge, once
vig and fees are included?

## Method

**`step1_baseline.py`** — Elo model + market baseline

- Loads every NFL game since 1999 (`nflreadpy` schedules).
- Builds an Elo rating, updated game by game with home-field advantage, a
  margin-of-victory multiplier, and season-to-season regression to the mean.
  Every prediction is made *before* the game it's rating.
- Converts closing moneylines into a no-vig market probability (normalizes
  both sides' implied probabilities so they sum to 100%).
- Writes `games_with_probs.csv` for step 2.

**`step2_features.py`** — features + walk-forward evaluation

- Adds play-by-play EPA (`nflreadpy`), aggregated into team offense/defense
  ratings that are exponentially weighted over each team's *prior* games.
- Adds the starting QB's own EPA per dropback (carried over from his prior
  games, with a below-average prior for unknown/rookie QBs), a QB-change
  flag, rest days, divisional/neutral-site flags, dome, wind, and temperature.
- Evaluates walk-forward: to predict season *S*, trains only on seasons
  before *S* (2014–2026 test window), with both logistic regression and
  XGBoost.
- Backtests betting: stakes only when the model's edge over the market's
  *real* (vig-included) price clears a threshold, net of a Kalshi-style
  taker fee of `0.07 × P × (1−P)`.

## Results

All numbers below are the walk-forward test window (2014–2026, n = 3,450
games), so every model is scored on the same games.

| Model | Accuracy | Brier score | Log loss |
|---|---|---|---|
| Always pick home | 55.6% | 0.2469 | 0.6870 |
| Elo only (step 1) | 64.7% | 0.2209 | 0.6322 |
| Logistic + features | 64.5% | 0.2186 | 0.6266 |
| XGBoost + features | 63.9% | 0.2216 | 0.6332 |
| **Market (no-vig)** | **66.3%** | **0.2119** | **0.6114** |

![Model vs. market Brier score](assets/model_vs_market.png)

Adding EPA and QB features moves the logistic model noticeably closer to the
market than bare Elo (Brier 0.2209 → 0.2186), but XGBoost doesn't improve on
the simpler logistic model, and neither closes the remaining gap to the
market. The strongest logistic weights (standardized) are the Elo rating
itself, QB EPA differential, and offensive EPA differential — QB-change and
defensive EPA pull in the expected direction.

### Calibration

![Calibration: model vs. market](assets/calibration_chart.png)

Both the model and the market are reasonably well calibrated across most of
the probability range — when either says "70%," the favorite wins close to
70% of the time. The market tracks the diagonal slightly more tightly in the
tails (below 30% and above 85%), which is exactly where mispricing would be
most valuable to find.

### Betting backtest

Betting only when the model's edge over the market's real, vig-included
price exceeds a threshold, net of the Kalshi taker fee:

| Model | Edge threshold | Bets | Return | Profitable seasons |
|---|---|---|---|---|
| Logistic | > 2% | 1,803 | −6.2% | 4 / 13 |
| Logistic | > 5% | 1,085 | −7.7% | 3 / 13 |
| Logistic | > 8% | 632 | −8.3% | 4 / 13 |
| XGBoost | > 2% | 1,999 | −7.5% | 4 / 13 |
| XGBoost | > 5% | 1,315 | −9.1% | 3 / 13 |
| XGBoost | > 8% | 827 | −7.8% | 3 / 13 |

Every threshold loses money, and losses get worse as the required "edge"
gets more demanding — a sign the model's apparent disagreements with the
market are mostly noise, not signal the market missed.

One pattern worth separating out: buying heavy favorites (market-implied
probability ≥ 85%) at the market's own **no-vig** price returned +5.0% per
$1 staked over 2010–2026 (195 bets, 92.3% win rate). That's measured against
a hypothetical fair price with no vig and no fees, so it isn't a tradeable
edge on its own — real prices and the Kalshi fee would eat most or all of
it — but it is a real, directional observation: the no-vig market slightly
*underprices* heavy favorites rather than overpricing them, opposite the
classic favorite-longshot bias seen in other betting markets.

## Takeaway

The betting market's closing price is a hard benchmark to beat. Real
signal — EPA, QB quality — narrows the gap versus a bare rating system, but
not enough to profitably disagree with the market once vig and fees are
priced in. That's the expected result for a reasonably efficient market, and
the useful output here is the measurement itself, not a trading strategy.

## Running it

```
python -m venv venv
venv\Scripts\activate        # Windows; use `source venv/bin/activate` on macOS/Linux
pip install -r requirements.txt

python step1_baseline.py     # writes games_with_probs.csv
python step2_features.py     # writes games_step2.csv
python make_charts.py        # writes assets/*.png from the two CSVs above
```

Requires Python 3.10+ (a dependency of `nflreadpy`).

## Repo structure

```
step1_baseline.py   Elo model + no-vig market probabilities
step2_features.py   EPA/QB features, walk-forward eval, betting backtest
make_charts.py       Calibration + Brier-score charts from the CSVs above
requirements.txt
assets/              Generated charts (committed so the README renders)
```

`games_with_probs.csv` and `games_step2.csv` are regenerated by running the
scripts above and are not committed (see `.gitignore`).
