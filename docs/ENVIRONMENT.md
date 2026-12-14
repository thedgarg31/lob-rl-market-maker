# The RL environment (`src/lobrl/env.py`)

A standard [Gymnasium](https://gymnasium.farama.org/) environment, so any RL
library can train on it.

## Episode

One episode = one trading session = 400 agent steps (8,000 background events).
Each episode uses a fresh session seed:

| Seeds | Used for |
|---|---|
| `0 … 499,999` | RL training (drawn at random) |
| `500,000 …` | Tuning the baselines' parameters |
| `1,000,000 …` | **Held-out test sessions**, used only for the final evaluation |
| `2,000,000 …` | Supervised-learning days |

## Observation (10 numbers, roughly in [-1, 1])

| # | Feature | Scale |
|---|---|---|
| 0 | inventory / max_inventory | 40 |
| 1 | fraction of the session left | – |
| 2 | spread | /10 |
| 3 | top-of-book imbalance | – |
| 4 | top-5-levels imbalance | – |
| 5 | signed market-order flow, last step | /20 |
| 6 | signed flow, last 5 steps | /50 |
| 7 | mid change, last step | /5 |
| 8 | mid change, last 5 steps | /10 |
| 9 | mid change, last 20 steps | /20 |

All features look only at the past (see `features.py`). The scales are fixed
constants, not fitted on data, so they cannot leak information.

## Action (2 numbers in [-1, 1])

```
half_spread = 0.5 + (a0 + 1)/2 × 7.5      → 0.5 … 8 ticks
skew        = a1 × 6                       → −6 … +6 ticks
bid_offset  = half_spread + skew
ask_offset  = half_spread − skew
```

Positive skew moves both quotes down: the agent sells more readily and buys
less readily. That is what you want when you are long.

## Reward

```
reward = (ΔPnL − 0.02 × inventory²) × 0.1
```

* **ΔPnL**: change in mark-to-market PnL this step.
* **Inventory penalty**: tells the agent that a large position is risky even if
  it happens to make money this time. Without it, RL agents often learn to
  "bet" on direction.
* **× 0.1**: keeps rewards around 1 so the neural nets train stably.
* At the end of the session the cost of flattening the position (half the
  spread per lot) is subtracted.

## Risk limit

If inventory reaches ±40 lots the agent stops quoting the side that would make
it bigger.
