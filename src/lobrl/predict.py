"""Supervised learning: predict the direction of the mid price H steps ahead.

Label (3 classes): down / flat / up, depending on whether the mid moves by
more than `deadband` ticks over the next `horizon` steps.

Splits are by *simulated day* (session seed), not by random rows:
  train days, validation days, test days are different sessions.
Rows from the same day are strongly correlated; shuffling them into train and
test would leak information and inflate the scores.

Models, from simplest to most complex:
  1. Majority class   - always predicts the most common training label.
  2. Logistic regression (scikit-learn) on standardised features.
  3. A small MLP in PyTorch, trained with early stopping on validation loss.
A model is only worth its complexity if it beats the simpler ones on the test days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._core import MarketSim, SimConfig
from .features import MARKET_FEATURES, FeatureTracker

CLASSES = ["down", "flat", "up"]


@dataclass
class DataConfig:
    horizon: int = 10        # steps ahead
    deadband: float = 1.0    # ticks; |move| <= deadband counts as flat
    steps_per_day: int = 1500
    train_days: range = range(0, 40)
    val_days: range = range(40, 50)
    test_days: range = range(50, 60)
    seed_offset: int = 2_000_000   # keeps these sessions apart from the RL ones


def generate_day(seed: int, cfg: DataConfig, sim_config: SimConfig | None = None):
    sim = MarketSim(sim_config or SimConfig())
    sim.reset(seed)
    tracker = FeatureTracker()
    tracker.reset(sim)
    feats, mids = [], []
    for _ in range(cfg.steps_per_day):
        r = sim.idle()
        tracker.update(sim, r)
        feats.append(tracker.market_features(sim))
        mids.append(sim.mid)
    feats = np.array(feats)
    mids = np.array(mids)
    move = mids[cfg.horizon:] - mids[:-cfg.horizon]
    y = np.where(move > cfg.deadband, 2, np.where(move < -cfg.deadband, 0, 1))
    # Drop the first 20 rows (features need history) and the last `horizon` (no label).
    return feats[20:-cfg.horizon], y[20:]


def build_dataset(cfg: DataConfig = DataConfig()):
    def days(rng):
        parts = [generate_day(cfg.seed_offset + d, cfg) for d in rng]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    return days(cfg.train_days), days(cfg.val_days), days(cfg.test_days)


def metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def train_mlp(Xtr, ytr, Xva, yva, seed: int = 0, max_epochs: int = 200, patience: int = 10):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(),
                          nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)   # L2 regularisation
    loss_fn = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
    Xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva)

    best_state, best_val, bad, history = None, float("inf"), 0, []
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), 256):                 # mini-batches
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()                              # backpropagation
            opt.step()
        model.eval()
        with torch.no_grad():
            train_loss = float(loss_fn(model(Xt), yt))
            val_loss = float(loss_fn(model(Xv), yv))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val - 1e-4:                   # early stopping on validation loss
            best_val, bad = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(X):
        with torch.no_grad():
            return model(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()
    return predict, history


def run(cfg: DataConfig = DataConfig()) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    (Xtr, ytr), (Xva, yva), (Xte, yte) = build_dataset(cfg)
    scaler = StandardScaler().fit(Xtr)                   # fitted on training days only
    Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)

    results = {
        "config": {"horizon": cfg.horizon, "deadband": cfg.deadband,
                   "train_rows": len(ytr), "val_rows": len(yva), "test_rows": len(yte),
                   "features": MARKET_FEATURES},
        "class_balance_test": [float((yte == c).mean()) for c in range(3)],
    }

    majority = int(np.bincount(ytr).argmax())
    results["majority"] = metrics(yte, np.full_like(yte, majority))

    logreg = LogisticRegression(max_iter=2000).fit(Xtr_s, ytr)
    results["logistic_regression"] = metrics(yte, logreg.predict(Xte_s))
    results["logistic_regression"]["coefficients_up_minus_down"] = dict(
        zip(MARKET_FEATURES, (logreg.coef_[2] - logreg.coef_[0]).round(3).tolist()))

    mlp_predict, history = train_mlp(Xtr_s, ytr, Xva_s, yva)
    results["mlp"] = metrics(yte, mlp_predict(Xte_s))
    results["mlp"]["epochs_trained"] = len(history)
    results["mlp_history"] = history
    return results
