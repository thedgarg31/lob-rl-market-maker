# Supervised mid-price prediction (`src/lobrl/predict.py`)

Before asking an RL agent to trade, it is worth asking a simpler question:
**is there anything predictable in the order flow at all?**

## Task

At each step, predict whether the mid will be **down**, **flat** or **up** 10
steps later (flat = moved at most 1 tick). Features are the 8 market features
from `features.py`: spread, two imbalance measures, two order-flow sums and
three past returns.

## Data and splits

* Background-only sessions (no agent), 1,500 steps each.
* 40 sessions train, 10 validation, 10 test.
* **Split by session, not by row.** Neighbouring rows are almost identical, so
  a random row split would put near-copies of test rows in the training set
  and inflate the score.
* The `StandardScaler` is fitted on the training sessions only.

## Models

| Model | Why it is here |
|---|---|
| Majority class | The floor. Any real model must beat it. |
| Logistic regression | Linear, fast, and its weights can be read directly. |
| MLP (PyTorch, 64-64, ReLU) | Can capture interactions. Adam, weight decay (L2), mini-batches, **early stopping** on validation loss. |

## Metrics

* **Accuracy**, which can be misleading when classes are unbalanced.
* **Macro-F1**: the average F1 over the three classes, so a model that ignores
  a class is punished.
* **Confusion matrix**: shows *which* mistakes a model makes.

Results and the logistic-regression weights are in `results/summary.md`. The
weights show what drives the prediction. With informed traders in the market,
recent signed order flow should point in the direction of the next move.
