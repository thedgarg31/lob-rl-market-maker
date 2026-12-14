"""Market features computed from the simulator, using past data only.

The same tracker feeds both the supervised model (predict.py) and the RL
environment (env.py), so both see the market the same way.

Every feature only looks backwards in time. Using anything from the future
(even by accident, e.g. normalising with statistics of the whole day) would be
"look-ahead leakage" and would make results look better than they are.
"""

from __future__ import annotations

from collections import deque

import numpy as np

MARKET_FEATURES = [
    "spread",        # best ask - best bid, ticks
    "imbalance_1",   # top-of-book volume imbalance, in [-1, 1]
    "imbalance_5",   # imbalance over the top 5 levels
    "flow_1",        # signed market-order volume in the last step (buys - sells)
    "flow_5",        # same, summed over the last 5 steps
    "ret_1",         # mid change over the last step, ticks
    "ret_5",         # mid change over the last 5 steps
    "ret_20",        # mid change over the last 20 steps
]


class FeatureTracker:
    """Keeps a short history of mids and order flow and turns it into features."""

    def __init__(self, history: int = 21):
        self.mids: deque[float] = deque(maxlen=history)
        self.flows: deque[float] = deque(maxlen=history)

    def reset(self, sim) -> None:
        self.mids.clear()
        self.flows.clear()
        self.mids.append(sim.mid)
        self.flows.append(0.0)

    def update(self, sim, step_result) -> None:
        self.mids.append(sim.mid)
        self.flows.append(float(step_result.signed_flow))

    def _ret(self, k: int) -> float:
        if len(self.mids) <= k:
            return self.mids[-1] - self.mids[0]
        return self.mids[-1] - self.mids[-1 - k]

    def market_features(self, sim) -> np.ndarray:
        flows = list(self.flows)
        return np.array(
            [
                sim.spread,
                sim.imbalance(1),
                sim.imbalance(5),
                flows[-1],
                sum(flows[-5:]),
                self._ret(1),
                self._ret(5),
                self._ret(20),
            ],
            dtype=np.float64,
        )


# Rough scales that bring each raw feature to about [-1, 1] for the RL agent.
# They are fixed constants (not fitted on data), so they cannot leak anything.
FEATURE_SCALES = np.array([10.0, 1.0, 1.0, 20.0, 50.0, 5.0, 10.0, 20.0])
