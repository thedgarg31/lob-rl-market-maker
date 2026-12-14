#pragma once

// MarketSim: a small synthetic market built on top of the orderbook-engine
// matching engine (https://github.com/thedgarg31/orderbook-engine).
//
// The market has three ingredients:
//   1. A hidden "fair value" that moves as a random walk with rare jumps.
//   2. Background traders that send limit orders, market orders and cancels.
//      Some market orders come from *informed* traders who know the fair value
//      and trade toward it. That is what makes market making risky: the agent
//      gets filled more often exactly when the price is about to move against it
//      ("adverse selection").
//   3. One agent (the market maker being trained or tested) that posts one bid
//      and one ask, re-quoted at every step.
//
// Time is measured in "events" (one background order or cancel) and "steps"
// (one agent decision = eventsPerStep events).

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "ob/order_book.hpp"

namespace lobrl {

struct SimConfig {
    ob::Price initialPrice = 10'000;   // starting mid / fair value, in ticks
    ob::Price minPrice = 1;
    ob::Price maxPrice = 20'000;
    std::size_t maxOrders = 1 << 16;

    int eventsPerStep = 20;            // background events between two agent decisions

    // Fair value: Gaussian random walk per event plus rare jumps.
    double fairVolPerEvent = 0.2;      // std-dev per event, ticks
    double jumpProb = 0.001;          // chance of a jump per event
    double jumpStd = 6.0;              // jump size std-dev, ticks

    // Event weights. A cancel's weight grows with the number of resting
    // background orders, so the book settles at an equilibrium size of roughly
    // (limitWeight - fills) / cancelRatePerOrder orders.
    double limitWeight = 1.0;
    double marketWeight = 0.5;  
    double cancelRatePerOrder = 0.005;

    double informedShare = 0.6;        // share of market orders sent by informed traders
    double informedThreshold = 1.0;    // informed traders act when |fair - mid| > this (ticks)

    double improveProb = 0.3;          // chance a new limit order improves the touch (if spread > 1)
    double limitDepthMean = 4.0;       // mean distance (ticks) behind the touch for other limit orders
    int maxLimitQty = 5;
    int maxMarketQty = 6;

    int seedLevels = 10;               // levels per side used to (re)fill an empty side
    int seedQty = 5;
};

// What happened during one agent step.
struct StepResult {
    std::int64_t boughtQty = 0;     // agent bid fills this step
    std::int64_t soldQty = 0;       // agent ask fills this step
    double cashChange = 0.0;        // ticks
    std::int64_t signedFlow = 0;    // background market volume: buys minus sells
    std::int64_t tradeCount = 0;    // all trades this step
    bool bidPlaced = false;
    bool askPlaced = false;
    ob::Price bidPrice = 0;
    ob::Price askPrice = 0;
};

class MarketSim {
public:
    explicit MarketSim(const SimConfig& config = SimConfig{});
    ~MarketSim();

    MarketSim(const MarketSim&) = delete;
    MarketSim& operator=(const MarketSim&) = delete;

    // Start a fresh trading session (empty book, reseeded, agent flat).
    void reset(std::uint64_t seed);

    // One agent decision followed by eventsPerStep background events.
    // Offsets are distances from the current mid, in ticks (>= 0.5).
    // Quotes are post-only: a quote that would cross is pulled back one tick
    // behind the opposite best price, so the agent never pays the spread.
    // A quote whose price did not change stays in the book and keeps its
    // queue position; the size of a kept quote is not topped up after a
    // partial fill.
    StepResult step(double bidOffset, double askOffset, int quantity,
                    bool quoteBid = true, bool quoteAsk = true);

    // Run background events only (agent pulls its quotes). Used for data
    // generation and warm-up.
    StepResult idle();

    [[nodiscard]] double mid() const;
    [[nodiscard]] ob::Price bestBid() const;
    [[nodiscard]] ob::Price bestAsk() const;
    [[nodiscard]] double spread() const { return static_cast<double>(bestAsk() - bestBid()); }
    [[nodiscard]] double fairValue() const { return fair_; }
    [[nodiscard]] std::int64_t inventory() const { return inventory_; }
    [[nodiscard]] double cash() const { return cash_; }
    [[nodiscard]] double markToMarket() const { return cash_ + static_cast<double>(inventory_) * mid(); }

    // (bidVolume - askVolume) / (bidVolume + askVolume) over the top `levels`
    // levels; in [-1, 1]. Positive means more resting buy interest.
    [[nodiscard]] double imbalance(std::size_t levels) const;

    [[nodiscard]] std::size_t restingOrders() const { return book_->orderCount(); }
    [[nodiscard]] std::uint64_t eventCount() const { return events_; }
    [[nodiscard]] std::string validate() const { return book_->validate(); }

    static constexpr ob::OrderId kAgentBit = 1ULL << 62;
    [[nodiscard]] static bool isAgentOrder(ob::OrderId id) { return (id & kAgentBit) != 0; }

private:
    class Listener;

    void backgroundEvent(StepResult& out);
    void addBackgroundLimit();
    void addBackgroundMarket(StepResult& out);
    void cancelBackground();
    void ensureTwoSided();
    void pullAgentQuotes();
    void placeAgentQuotes(double bidOffset, double askOffset, int quantity,
                          bool quoteBid, bool quoteAsk, StepResult& out);

    SimConfig cfg_;
    std::unique_ptr<Listener> listener_;
    std::unique_ptr<ob::OrderBook> book_;
    std::mt19937_64 rng_;

    double fair_ = 0.0;
    std::int64_t inventory_ = 0;
    double cash_ = 0.0;
    std::uint64_t events_ = 0;

    ob::OrderId nextBgId_ = 1;
    ob::OrderId nextAgentId_ = kAgentBit | 1;
    ob::OrderId agentBidId_ = 0;
    ob::OrderId agentAskId_ = 0;
    ob::Price agentBidPx_ = 0;
    ob::Price agentAskPx_ = 0;
    std::vector<ob::OrderId> bgLive_;   // background ids that may still rest
    StepResult* current_ = nullptr;     // where listener callbacks write during a step
};

}  // namespace lobrl
