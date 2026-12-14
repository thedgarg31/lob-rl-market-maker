# LEARNING.md: what this project teaches, and what interviewers will ask

This file explains every idea used in the project, in the order you should
learn them. Each section ends with **interview questions**. You should be able
to answer all of them out loud, without notes, before you talk about this
project in an interview.

---

## 1. Market microstructure basics

**Limit order book (LOB).** All resting buy orders (bids) and sell orders
(asks) for one instrument. The highest bid and the lowest ask form the *touch*.
`spread = best ask − best bid`, and `mid = (best bid + best ask) / 2`.

**Price-time priority.** At one price, the oldest order fills first. That is why
our agent does not cancel and replace a quote whose price is unchanged: it would
lose its place in the queue.

**Market maker.** Posts both a bid and an ask and earns the spread when both
sides fill. Two risks:
1. **Inventory risk**: after buying, the price may fall before you sell.
2. **Adverse selection**: the traders who hit your quotes may know more than
   you. In our simulator, 60% of market orders come from *informed* traders who
   know the hidden fair value. When your bid fills, it is often *because* the
   price is about to drop.

**Mark-to-market PnL** = cash + inventory × mid. This is what the position is
worth right now, if you could exit at the mid.

**Post-only order.** An order that is rejected (or, in our case, repriced) if it
would trade immediately. Market makers use it to make sure they never pay the
spread.

**Interview questions**
- Why can't a market maker just quote very tight and make money on volume?
- What is adverse selection? How does our simulator create it?
- Why does cancel-and-replace hurt a passive order?
- What does the spread tell you about a market?

---

## 2. How Python calls C++ (pybind11)

`cpp/bindings.cpp` uses pybind11 to wrap `MarketSim` as a Python class.
CMake builds it into a shared library (`_core.so` / `.pyd`) that Python imports
like any module. `scikit-build-core` (in `pyproject.toml`) makes `pip install .`
run CMake automatically.

* `PYBIND11_MODULE(_core, m)` defines the module.
* `py::class_<MarketSim>` exposes the class. `.def` exposes methods,
  `.def_property_readonly` exposes getters as attributes.
* **Why bother?** One `step()` call runs 20 order-book events in C++. The
  experiments run millions of events per second through Python (measured in
  `results/summary.md`); a pure-Python order book would be far slower.

**Position-independent code.** A shared library can be loaded at any address,
so all the code inside it (including the static `orderbook` library it links)
must be compiled with `-fPIC`. That is what
`CMAKE_POSITION_INDEPENDENT_CODE ON` does.

**FetchContent.** CMake downloads the engine at an exact commit SHA, so a build
today and a build in a year use the same code (reproducibility).

**Interview questions**
- What is the GIL? Does our C++ code need to release it? (Not here, because we
  are single-threaded; you would release it to run C++ in parallel threads.)
- Why pin a dependency to a commit SHA instead of a branch?
- What is the cost of crossing the Python/C++ boundary, and how do we amortise it?

---

## 3. C++ ideas used in the simulator

* **RAII and `std::unique_ptr`.** `MarketSim` owns its `OrderBook` and listener
  through `unique_ptr`. There is no `delete` anywhere, because memory is freed
  when the owner is destroyed. `reset()` simply assigns a new `unique_ptr`, and
  the old book is freed automatically.
* **Pimpl-style forward declaration.** `class Listener;` is declared in the
  header and defined in the `.cpp`, so users of the header do not see it.
  This is also why the destructor is defined in the `.cpp` (`= default` there):
  `unique_ptr<Listener>` needs the complete type where it is destroyed.
* **Deleted copy constructor.** Copying a simulator that holds pointers into
  itself would be a bug, so `MarketSim(const MarketSim&) = delete`.
* **Observer pattern.** The engine calls `EventListener::onTrade`. We subclass
  it to update cash and inventory.
* **`<random>`.** `std::mt19937_64` is the generator; distributions
  (`normal_distribution`, `geometric_distribution`) turn its bits into numbers.
  The same seed always gives the same session, which is what makes the tests and
  experiments reproducible.
* **`std::erase_if`** (C++20) removes all matching elements in one pass.
* **Sanitizers.** CI builds the tests with AddressSanitizer (memory errors:
  use-after-free, out-of-bounds) and UndefinedBehaviorSanitizer (signed
  overflow, bad shifts and so on).

**Interview questions**
- What is RAII? Give an example from this project.
- Why must the destructor be defined in the `.cpp` when a member is a
  `unique_ptr` to an incomplete type?
- What would go wrong if `MarketSim` were copyable?
- What does ASan catch that a normal test run would not?

---

## 4. Machine-learning fundamentals (supervised part)

**Train / validation / test.** Train fits the parameters. Validation picks
hyper-parameters and decides when to stop. Test is touched once, at the end.

**Leakage.** Any path by which information from the test set or the future gets
into training. We avoid it in three ways:
1. Split by **session**, not by row (rows next to each other are near-copies).
2. Features only use the **past** (`test_features_use_only_the_past`).
3. The scaler is fitted on **training** data only.

**Baseline first.** The majority-class model is the floor. A fancy model that
cannot beat it has learned nothing.

**Logistic regression.** A linear model followed by softmax. Its weights can be
read directly: a positive weight on `flow_5` for "up minus down" means that
recent buying predicts a rise.

**MLP and backpropagation.** Layers `Linear → ReLU → Linear → ReLU → Linear`.
The loss is cross-entropy. `loss.backward()` applies the chain rule from the
loss back through every layer to get each weight's gradient. `opt.step()`
moves the weights against the gradient (Adam adapts the step size per weight).

**Overfitting and regularisation.**
- *Overfitting*: training loss keeps falling while validation loss rises.
- *Weight decay* (L2) penalises large weights.
- *Early stopping* keeps the weights from the epoch with the best validation
  loss.

**Bias–variance.** A model that is too simple underfits (high bias). One that is
too flexible memorises noise (high variance). Validation performance tells you
where you are.

**Metrics.** Accuracy hides class imbalance. Macro-F1 averages per-class F1
(the harmonic mean of precision and recall). The confusion matrix shows exactly
which classes are confused.

**Interview questions**
- Why would a random row split give a better (but wrong) test score here?
- Explain backpropagation for a 2-layer network.
- Your MLP's training loss goes down but validation loss goes up. What is
  happening, and what can you do?
- When is accuracy a bad metric?
- Why standardise features, and why fit the scaler only on training data?

---

## 5. Reinforcement learning

**MDP.** State, action, reward, next state. The agent learns a policy that
maximises the discounted sum of rewards, `Σ γᵗ rₜ`.

**Value functions.** `Q(s, a)` is the expected return after taking action `a` in
state `s` and then following the policy. Critics learn Q by minimising the
**Bellman error**: `Q(s,a) ≈ r + γ · Q(s', a')`.

**Actor-critic.** The actor (policy) proposes actions. The critic (Q) says how
good they are. The actor is updated to choose actions the critic rates higher.

**SAC specifics.**
- Twin critics, taking the minimum, to fight over-estimation.
- Target networks that are updated slowly (τ = 0.005) for stability.
- An entropy bonus that encourages exploration, with temperature α tuned
  automatically.
- A replay buffer: off-policy learning reuses old transitions.

**Reward shaping.** `ΔPnL − φ·inventory²`. Without the penalty, an agent can
"win" by taking directional bets that are not market making.

**Evaluation discipline.** The same held-out sessions for every policy, a
deterministic policy at test time, and risk-adjusted metrics (std, Sharpe,
5th-percentile PnL), not just the mean.

**Interview questions**
- On-policy vs off-policy: which is SAC, and why does it matter?
- Why two critics?
- What does the entropy term do? What happens if α is too high?
- Why penalise inventory² instead of |inventory|?
- How do you know the RL agent is not just overfitting to the training sessions?

---

## 6. The Avellaneda–Stoikov model

Avellaneda & Stoikov (2008) solve for the optimal quotes of a market maker
with exponential utility:

```
reservation price r = mid − q · γ · σ² · τ
total spread        = γ · σ² · τ + (2/γ) · ln(1 + γ/k)
```

Intuition:
- **Long (q > 0)**: your "fair price" for the asset is lower than the mid,
  because you would like to get rid of some. So you quote lower.
- **More time left (τ)**: more chance for the price to move against your
  inventory, so you skew more.
- **Higher risk aversion (γ)**: more skew and a wider spread.
- **k** (fill intensity decay): if fills disappear quickly as you widen, you
  must quote tighter.

**Interview questions**
- Derive the sign of the skew: why does a long market maker lower its quotes?
- What happens to the AS quotes as τ → 0?
- Which AS assumptions does our simulator break?

---

## 7. Statistics for reporting results

- **Mean ± std** over 50 sessions, not a single lucky run.
- **Sharpe** here = mean session PnL / std of session PnL. It is a
  risk-adjusted return.
- **5th-percentile PnL**: what a bad day looks like.
- **Held-out data**: the 50 test sessions were never used for training or tuning.

**Interview question.** Strategy A has mean 600 and std 300; strategy B has
mean 500 and std 80. Which would a trading firm prefer, and why?

---

## 8. Five-minute walkthrough script (for interviews)

1. "I wrote a C++20 matching engine (16M ops/s). I wanted to see whether an RL
   agent could learn to make markets on it, so I built a simulator around it
   with informed and noise traders."
2. "I exposed it to Python with pybind11. One Python call runs 20 engine events,
   so the RL loop is not bottlenecked by Python."
3. "First I checked that there is signal: a supervised model predicting the mid
   10 steps ahead, split by session to avoid leakage. Logistic regression reached
   44.1% accuracy against 36.6% for always guessing the majority class. Order
   flow and imbalance point toward the next move, the last return mean-reverts,
   and an MLP added nothing, so the signal is essentially linear."
4. "Then I compared SAC against three tuned baselines, including
   Avellaneda–Stoikov, on 50 held-out sessions. SAC had the highest mean PnL
   (617 vs 520 ticks), the best 5th-percentile session and the smallest
   inventory. But Avellaneda–Stoikov had the lower variance and the better
   Sharpe (4.13 vs 3.52), so RL did not win on every metric."
5. "Limitations: one RL seed, a synthetic market, no fees or latency. Next I
   would add multiple seeds and feed the supervised signal into the agent."
