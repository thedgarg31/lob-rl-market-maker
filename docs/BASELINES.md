# Baselines (`src/lobrl/baselines.py`)

An RL result means nothing without strong baselines. Three hand-written
strategies are tuned and evaluated on exactly the same sessions as the agent.

## 1. Fixed spread

Quote `h` ticks either side of the mid, never adjust for inventory. The
simplest possible market maker.

## 2. Linear inventory skew

```
bid_offset = h + c × inventory
ask_offset = h − c × inventory
```

When long, both quotes move down, so the strategy sells more and buys less
until the position shrinks.

## 3. Avellaneda–Stoikov (2008)

The classic closed-form result from *High-frequency trading in a limit order
book* (Avellaneda & Stoikov, Quantitative Finance, 2008). A market maker with
exponential (CARA) utility, a Brownian mid price and fill intensity
`A·exp(−k·δ)` at distance δ should quote around a **reservation price**:

```
r = mid − q · γ · σ² · τ                     (q inventory, τ time left)
total spread = γ · σ² · τ + (2/γ) · ln(1 + γ/k)
bid = r − spread/2,  ask = r + spread/2
```

* γ (gamma): risk aversion. Higher γ means more skew and wider quotes.
* σ²: variance of the mid per step, **measured** from idle tuning sessions.
* k: how fast the fill probability drops as you quote further away.

Our market is not the model's world (prices are discrete, fills depend on
queue position, flow is partly informed), so γ and k are treated as
parameters and tuned.

## Tuning

Each baseline is grid-searched on 20 tuning sessions (`seed 500,000+`),
maximising `mean PnL − 0.5 × std PnL`. The test sessions are never used for
tuning. The chosen parameters are written to `results/metrics.json`.
