# The market simulator (`cpp/market_sim.*`)

The simulator is a small synthetic market built on top of
[orderbook-engine](https://github.com/thedgarg31/orderbook-engine). Every order,
match and cancel goes through the real matching engine; the simulator only
decides *who* sends *what*.

## Ingredients

| Piece | What it does | Why it matters |
|---|---|---|
| Hidden fair value | Gaussian random walk (0.2 ticks per event) plus rare jumps (prob. 0.001, size ~N(0, 6) ticks) | Gives the price a "true" direction that some traders know about. |
| Noise limit orders | Buy or sell with equal-ish odds. 30% land inside the spread (if there is room), the rest join the best price or sit a geometric distance behind it | Supplies liquidity and creates the order book shape. |
| Market orders | 1–6 lots. 60% come from *informed* traders who buy when fair value > mid + 1 tick and sell when it is below | Informed flow creates **adverse selection**: a market maker gets filled exactly when the price is about to move against it. |
| Cancels | Each resting background order cancels at a constant rate, so the cancel weight is `0.005 × resting orders` | A constant per-order cancel rate gives the book an equilibrium size (about 90 resting orders) instead of growing forever. |
| Refills | If one side of the book is ever empty, it is refilled with 10 levels around the fair value | Keeps the mid defined at all times. |

Each **event** is one of limit / market / cancel, chosen with weights
`1.0 : 0.5 : 0.005·N`. One agent **step** is 20 events.

## The agent's quotes

* One bid and one ask, `quote_size` lots each, at `floor(mid − bid_offset)` and
  `ceil(mid + ask_offset)`.
* **Post-only**: a quote that would cross the book is moved one tick behind the
  opposite best price, so the agent never pays the spread.
* **Queue position is kept**: a quote whose price did not change since the last
  step is left alone. Cancel-and-replace would send it to the back of the
  queue, which is exactly what price-time priority punishes.
* Agent order ids have bit 62 set, so the trade callback can tell agent fills
  from everyone else's.

## Accounting

The engine calls `onTrade(Trade)` for every execution. If the resting order is
the agent's: a sell aggressor means the agent bought (inventory up, cash down)
and vice versa. Mark-to-market PnL = cash + inventory × mid.

## Calibration (measured, see `results/summary.md`)

The parameters were chosen so that market making is a real trade-off:
quoting too tight loses to informed traders, quoting too wide gets no fills,
and unmanaged inventory adds large variance. With the defaults, a fixed
2–3 tick half-spread is profitable on average but with a wide PnL spread across
sessions, which leaves room for inventory control to help.

## Tests (`cpp/test_market_sim.cpp`, run under ASan + UBSan in CI)

* Same seed → identical session; different seed → different session.
* Inventory = bought − sold; cash = sum of per-step cash changes.
* The agent's quotes never cross the book.
* `OrderBook::validate()` passes after 100k events; the book never crosses.
* The book size settles in an equilibrium.
* The mid tracks the hidden fair value.
