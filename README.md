# lob-rl-market-maker

[![CI](https://github.com/thedgarg31/lob-rl-market-maker/actions/workflows/ci.yml/badge.svg)](https://github.com/thedgarg31/lob-rl-market-maker/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**A reinforcement-learning market maker trained against my own C++20 matching engine, compared on held-out sessions with three tuned baselines, including the Avellaneda–Stoikov model. Also includes a supervised model that predicts short-term price moves from order flow.**

The matching engine is [orderbook-engine](https://github.com/thedgarg31/orderbook-engine) (16M ops/s, O(1) cancel). This project builds a small synthetic market around it, with noise traders and informed traders, exposes it to Python with pybind11, and asks two questions:

1. **Is there a short-term signal in the order flow?** (supervised learning)
2. **Can an RL agent learn to quote better than the textbook strategies?** (Soft Actor-Critic vs baselines)

## Results

All numbers are from one GitHub Actions run of the [Experiments workflow](https://github.com/thedgarg31/lob-rl-market-maker/actions/runs/49318498346) (`results/` holds its full output). PnL is in ticks per 400-step session, after the cost of flattening the final position. All policies were evaluated on the **same 50 held-out sessions**, which were never used for training or tuning.

| Policy | Mean PnL | Std | Sharpe (per session) | 5th pct PnL | Win rate | Mean \|inventory\| | Max \|inventory\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed spread | 437 | 388 | 1.13 | −49 | 92% | 9.2 | 41 |
| Linear inventory skew | 579 | 203 | 2.85 | 273 | 100% | 3.1 | 19 |
| Avellaneda–Stoikov | 520 | **126** | **4.13** | 331 | 100% | 1.8 | 14 |
| **SAC (RL)** | **617** | 175 | 3.52 | **383** | 100% | **1.6** | **12** |

**What this shows**
- **SAC earned the most** (+19% mean PnL over Avellaneda–Stoikov), had the **best bad-session PnL** (5th percentile) and held the **smallest inventory**.
- **Avellaneda–Stoikov is still the best on a risk-adjusted basis**: lowest PnL variance and highest Sharpe (4.13 vs 3.52). The RL agent did not beat it on every metric.
- **Inventory control is what matters.** Every strategy that skews against its position beats the fixed spread by a wide margin, and the fixed spread is the only one with losing sessions.

![PnL distribution](results/pnl_distribution.png)

![One held-out session](results/example_session.png)

![SAC training curve](results/training_curve.png)

### Supervised: is the next move predictable?

Predict whether the mid is down / flat / up 10 steps ahead. 58,800 training rows, 14,700 test rows, **split by simulated day** to avoid leakage.

| Model | Test accuracy | Macro-F1 |
|---|---:|---:|
| Majority class | 0.366 | 0.179 |
| Logistic regression | 0.441 | 0.340 |
| MLP (PyTorch, early stopping) | 0.443 | 0.342 |

- There **is** a signal: +7.4 points of accuracy over the majority class.
- The logistic weights explain it. **Recent order flow and book imbalance point in the direction of the next move** (the informed traders), while the **last step's return points the other way** (bid–ask bounce mean-reverts).
- **The MLP adds nothing over logistic regression**: the signal here is essentially linear, so the simpler model is the right choice.

![Confusion matrices](results/supervised_confusion.png)

## Architecture

```mermaid
flowchart LR
    subgraph CPP["C++20"]
        OB["orderbook-engine<br/>(pinned commit)"]
        SIM["MarketSim<br/>fair value · noise & informed traders<br/>agent quotes · cash/inventory"]
        PB["pybind11 module<br/>lobrl._core"]
        OB --> SIM --> PB
    end
    subgraph PY["Python"]
        ENV["Gymnasium env<br/>obs · action · reward"]
        SUP["predict.py<br/>majority · logistic · MLP"]
        POL["SAC (SB3)<br/>Avellaneda–Stoikov<br/>skew · fixed"]
        EV["evaluate on 50<br/>held-out sessions"]
        ENV --> POL --> EV
    end
    PB --> ENV
    PB --> SUP
```

| Part | File | Docs |
|---|---|---|
| Market simulator (C++) | [`cpp/market_sim.cpp`](cpp/market_sim.cpp) | [docs/SIMULATOR.md](docs/SIMULATOR.md) |
| Python bindings | [`cpp/bindings.cpp`](cpp/bindings.cpp) | [LEARNING.md §2](LEARNING.md) |
| RL environment | [`src/lobrl/env.py`](src/lobrl/env.py) | [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) |
| Baselines incl. Avellaneda–Stoikov | [`src/lobrl/baselines.py`](src/lobrl/baselines.py) | [docs/BASELINES.md](docs/BASELINES.md) |
| Supervised prediction | [`src/lobrl/predict.py`](src/lobrl/predict.py) | [docs/SUPERVISED.md](docs/SUPERVISED.md) |
| SAC agent | [`src/lobrl/train_rl.py`](src/lobrl/train_rl.py) | [docs/RL_AGENT.md](docs/RL_AGENT.md) |
| Experiment runner + report | [`src/lobrl/experiments.py`](src/lobrl/experiments.py), [`report.py`](src/lobrl/report.py) | [results/summary.md](results/summary.md) |
| Every concept explained, with interview questions | | [LEARNING.md](LEARNING.md) |

## The market in one paragraph

A hidden fair value follows a random walk with jumps. Background traders send limit orders, cancels and market orders, and 60% of market orders are *informed*: they buy when the fair value is above the mid and sell when it is below. This creates **adverse selection**: a market maker's quotes get hit exactly before the price moves against them. The agent posts one post-only bid and ask per step, keeps its queue position when its price does not change, and is filled through the engine's trade callbacks. Measured: mean spread 3.4 ticks, mid volatility 2.1 ticks per step, about 5M engine events per second through Python.

## Run it

Needs CMake ≥ 3.20, a C++20 compiler and Python ≥ 3.10. `pip` builds the C++ extension.

```bash
pip install ".[ml,test]"           # compiles the simulator + installs PyTorch, SB3, scikit-learn
pytest -q                          # Python tests
python -m lobrl.experiments        # full run (~17 min on a GitHub Actions runner); writes results/
python -m lobrl.experiments --quick
```

C++ tests on their own, with sanitizers:

```bash
cmake -S . -B build -DLOBRL_BUILD_PYTHON=OFF -DLOBRL_BUILD_TESTS=ON \
      -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined"
cmake --build build -j && ctest --test-dir build --output-on-failure
```

Use the trained agent:

```python
from lobrl.env import MarketMakingEnv, TEST_SEED_START
from lobrl.train_rl import load_policy
from lobrl.baselines import run_policy

policy = load_policy("results/sac_market_maker.zip")
print(run_policy(MarketMakingEnv(), policy, TEST_SEED_START))
```

## Testing

- **C++** ([`cpp/test_market_sim.cpp`](cpp/test_market_sim.cpp), ASan + UBSan in CI): determinism per seed, cash and inventory accounting, post-only quotes never cross, the engine's own `validate()` after 100k events, an equilibrium book size, and the mid tracking the fair value.
- **Python** ([`tests/`](tests)): spaces and action mapping, episode accounting, the inventory limit, baselines run, skew reduces inventory, dataset shapes, and **features use only the past** (no look-ahead).

## Limitations

- **Synthetic market.** The agent may exploit regularities of this simulator that real markets do not have. Real order flow (e.g. a replayed ITCH feed) is the obvious next test.
- **One RL training seed.** A strong claim needs 5+ seeds and confidence intervals. The SAC vs Avellaneda–Stoikov gap could shrink or flip.
- **No fees, rebates or latency.** The agent's quotes are placed instantly.
- **50 test sessions.** Enough to separate the fixed spread from the rest, less so for close calls.

## What I'd do next

1. Train 5 seeds and report confidence intervals.
2. Feed the supervised model's prediction into the agent's observation (alpha-aware quoting), and measure the gain.
3. Add exchange fees/rebates and an order-entry latency.
4. Replay real L2/ITCH data through the engine.

## License

MIT. See [LICENSE](LICENSE).
