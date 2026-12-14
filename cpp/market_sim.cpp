#include "market_sim.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lobrl {

// The engine reports every execution through an EventListener. We only care
// about trades: who traded, how much, and whether the agent was involved.
class MarketSim::Listener final : public ob::EventListener {
public:
    explicit Listener(MarketSim& sim) : sim_(sim) {}

    void onTrade(const ob::Trade& t) override {
        StepResult* out = sim_.current_;
        const auto qty = static_cast<std::int64_t>(t.quantity);
        const double notional = static_cast<double>(t.price) * static_cast<double>(t.quantity);

        if (out != nullptr) {
            ++out->tradeCount;
            out->signedFlow += t.aggressorSide == ob::Side::Buy ? qty : -qty;
        }
        // The agent only ever rests (post-only), so it can only be the resting side.
        if (MarketSim::isAgentOrder(t.restingId)) {
            if (t.aggressorSide == ob::Side::Sell) {   // someone sold into our bid
                sim_.inventory_ += qty;
                sim_.cash_ -= notional;
                if (out != nullptr) {
                    out->boughtQty += qty;
                    out->cashChange -= notional;
                }
            } else {                                  // someone bought from our ask
                sim_.inventory_ -= qty;
                sim_.cash_ += notional;
                if (out != nullptr) {
                    out->soldQty += qty;
                    out->cashChange += notional;
                }
            }
        }
    }

private:
    MarketSim& sim_;
};

MarketSim::MarketSim(const SimConfig& config) : cfg_(config) {
    if (cfg_.eventsPerStep <= 0 || cfg_.maxLimitQty <= 0 || cfg_.maxMarketQty <= 0) {
        throw std::invalid_argument("SimConfig: eventsPerStep and max quantities must be > 0");
    }
    if (cfg_.initialPrice - 2 * cfg_.seedLevels <= cfg_.minPrice ||
        cfg_.initialPrice + 2 * cfg_.seedLevels >= cfg_.maxPrice) {
        throw std::invalid_argument("SimConfig: initialPrice too close to the price range edges");
    }
    listener_ = std::make_unique<Listener>(*this);
    reset(0);
}

MarketSim::~MarketSim() = default;

void MarketSim::reset(std::uint64_t seed) {
    ob::BookConfig bc;
    bc.minPrice = cfg_.minPrice;
    bc.maxPrice = cfg_.maxPrice;
    bc.maxOrders = cfg_.maxOrders;
    book_ = std::make_unique<ob::OrderBook>(bc, *listener_);
    rng_.seed(seed);

    fair_ = static_cast<double>(cfg_.initialPrice);
    inventory_ = 0;
    cash_ = 0.0;
    events_ = 0;
    nextBgId_ = 1;
    nextAgentId_ = kAgentBit | 1;
    agentBidId_ = 0;
    agentAskId_ = 0;
    bgLive_.clear();
    current_ = nullptr;

    ensureTwoSided();
    // Warm up so the book reaches its steady state before anyone trades.
    StepResult scratch;
    current_ = &scratch;
    for (int i = 0; i < 2000; ++i) {
        backgroundEvent(scratch);
    }
    current_ = nullptr;
}

double MarketSim::mid() const {
    return 0.5 * static_cast<double>(bestBid() + bestAsk());
}

ob::Price MarketSim::bestBid() const {
    auto b = book_->bestBid();
    return b ? *b : cfg_.minPrice;
}

ob::Price MarketSim::bestAsk() const {
    auto a = book_->bestAsk();
    return a ? *a : cfg_.maxPrice;
}

double MarketSim::imbalance(std::size_t levels) const {
    double bidVol = 0.0;
    double askVol = 0.0;
    for (const auto& l : book_->depth(ob::Side::Buy, levels)) bidVol += static_cast<double>(l.quantity);
    for (const auto& l : book_->depth(ob::Side::Sell, levels)) askVol += static_cast<double>(l.quantity);
    const double total = bidVol + askVol;
    return total > 0.0 ? (bidVol - askVol) / total : 0.0;
}

// ---------------------------------------------------------------------------
// Agent
// ---------------------------------------------------------------------------

StepResult MarketSim::step(double bidOffset, double askOffset, int quantity, bool quoteBid,
                           bool quoteAsk) {
    StepResult out;
    current_ = &out;
    placeAgentQuotes(bidOffset, askOffset, quantity, quoteBid, quoteAsk, out);
    for (int i = 0; i < cfg_.eventsPerStep; ++i) {
        backgroundEvent(out);
    }
    current_ = nullptr;
    return out;
}

StepResult MarketSim::idle() {
    return step(0.0, 0.0, 0, false, false);
}

void MarketSim::pullAgentQuotes() {
    // cancel() returns false if the order already filled completely; that is fine.
    if (agentBidId_ != 0) book_->cancel(agentBidId_);
    if (agentAskId_ != 0) book_->cancel(agentAskId_);
    agentBidId_ = 0;
    agentAskId_ = 0;
}

// Reference price for the agent's quotes: the mid of the book *without* the
// agent's own orders would be ideal, but the agent's quotes are rarely alone at
// the top, so the plain mid is used. If the agent is the only order on a side,
// that side is refilled first so the mid stays meaningful.
void MarketSim::placeAgentQuotes(double bidOffset, double askOffset, int quantity, bool quoteBid,
                                 bool quoteAsk, StepResult& out) {
    const bool bidAlive = agentBidId_ != 0 && book_->contains(agentBidId_);
    const bool askAlive = agentAskId_ != 0 && book_->contains(agentAskId_);
    if (!bidAlive) agentBidId_ = 0;
    if (!askAlive) agentAskId_ = 0;

    if (quantity <= 0) {
        pullAgentQuotes();
        ensureTwoSided();
        return;
    }
    const double m = mid();
    const ob::Price bb = bestBid();
    const ob::Price ba = bestAsk();
    const auto qty = static_cast<ob::Quantity>(quantity);

    // Desired prices, post-only: never cross the opposite best price.
    auto bidPx = static_cast<ob::Price>(std::floor(m - std::max(0.5, bidOffset)));
    bidPx = std::clamp<ob::Price>(bidPx, cfg_.minPrice, ba - 1);
    auto askPx = static_cast<ob::Price>(std::ceil(m + std::max(0.5, askOffset)));
    askPx = std::clamp<ob::Price>(askPx, bb + 1, cfg_.maxPrice);

    // Re-quoting only when the price changes keeps our place in the queue:
    // price-time priority rewards orders that stay put.
    auto refresh = [&](ob::OrderId& live, ob::Price& livePx, bool wanted, ob::Side side,
                       ob::Price px, bool& placed, ob::Price& placedPx) {
        if (live != 0 && (!wanted || livePx != px)) {
            book_->cancel(live);
            live = 0;
        }
        if (wanted && live == 0) {
            const ob::OrderId id = nextAgentId_++;
            if (book_->addLimit(id, side, px, qty)) {
                live = id;
                livePx = px;
            }
        }
        placed = live != 0;
        placedPx = live != 0 ? livePx : 0;
    };
    refresh(agentBidId_, agentBidPx_, quoteBid, ob::Side::Buy, bidPx, out.bidPlaced, out.bidPrice);
    refresh(agentAskId_, agentAskPx_, quoteAsk, ob::Side::Sell, askPx, out.askPlaced, out.askPrice);
    ensureTwoSided();
}

// ---------------------------------------------------------------------------
// Background market
// ---------------------------------------------------------------------------

void MarketSim::backgroundEvent(StepResult& out) {
    ++events_;

    // 1. Move the hidden fair value.
    std::normal_distribution<double> step(0.0, cfg_.fairVolPerEvent);
    fair_ += step(rng_);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (u01(rng_) < cfg_.jumpProb) {
        std::normal_distribution<double> jump(0.0, cfg_.jumpStd);
        fair_ += jump(rng_);
    }
    const double lo = static_cast<double>(cfg_.minPrice + 4 * cfg_.seedLevels);
    const double hi = static_cast<double>(cfg_.maxPrice - 4 * cfg_.seedLevels);
    fair_ = std::clamp(fair_, lo, hi);

    // 2. Pick one event type, weighted.
    const double bgResting = static_cast<double>(book_->orderCount());
    const double wLimit = cfg_.limitWeight;
    const double wMarket = cfg_.marketWeight;
    const double wCancel = cfg_.cancelRatePerOrder * bgResting;
    const double r = u01(rng_) * (wLimit + wMarket + wCancel);

    if (r < wLimit) {
        addBackgroundLimit();
    } else if (r < wLimit + wMarket) {
        addBackgroundMarket(out);
    } else {
        cancelBackground();
    }
    ensureTwoSided();
}

void MarketSim::addBackgroundLimit() {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const ob::Price bb = bestBid();
    const ob::Price ba = bestAsk();

    // Liquidity providers lean slightly toward the fair value: a side is more
    // likely to be refilled when the fair value sits on that side of the mid.
    const double tilt = std::clamp((fair_ - mid()) * 0.15, -0.3, 0.3);
    const bool buy = u01(rng_) < 0.5 + tilt;

    std::uniform_int_distribution<int> q(1, cfg_.maxLimitQty);
    const auto qty = static_cast<ob::Quantity>(q(rng_));

    ob::Price px;
    if (ba - bb > 1 && u01(rng_) < cfg_.improveProb) {
        // Improve the touch: a random price strictly inside the spread.
        std::uniform_int_distribution<ob::Price> inside(bb + 1, ba - 1);
        px = inside(rng_);
    } else {
        // Join the best price or sit behind it: geometric distance, so most
        // orders land near the top of the book.
        std::geometric_distribution<int> depth(1.0 / cfg_.limitDepthMean);
        const int d = depth(rng_);
        px = buy ? bb - d : ba + d;
    }
    px = std::clamp(px, cfg_.minPrice, cfg_.maxPrice);

    const ob::OrderId id = nextBgId_++;
    if (book_->addLimit(id, buy ? ob::Side::Buy : ob::Side::Sell, px, qty)) {
        bgLive_.push_back(id);
    }
    // Ids of orders that were filled stay in bgLive_ until picked; compact now
    // and then so the vector stays proportional to the real book.
    if (bgLive_.size() > 4 * book_->orderCount() + 256) {
        std::erase_if(bgLive_, [this](ob::OrderId x) { return !book_->contains(x); });
    }
}

void MarketSim::addBackgroundMarket(StepResult& /*out*/) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> q(1, cfg_.maxMarketQty);
    const auto qty = static_cast<ob::Quantity>(q(rng_));

    bool buy = u01(rng_) < 0.5;
    if (u01(rng_) < cfg_.informedShare) {
        const double gap = fair_ - mid();
        if (gap > cfg_.informedThreshold) buy = true;
        else if (gap < -cfg_.informedThreshold) buy = false;
        // Inside the threshold the informed trader has no edge and trades like noise.
    }
    book_->addMarket(nextBgId_++, buy ? ob::Side::Buy : ob::Side::Sell, qty);
}

void MarketSim::cancelBackground() {
    // Filled orders linger in bgLive_ until we try to cancel them; drop those.
    for (int attempt = 0; attempt < 8 && !bgLive_.empty(); ++attempt) {
        std::uniform_int_distribution<std::size_t> pick(0, bgLive_.size() - 1);
        const std::size_t i = pick(rng_);
        const ob::OrderId id = bgLive_[i];
        bgLive_[i] = bgLive_.back();
        bgLive_.pop_back();
        if (book_->contains(id)) {
            book_->cancel(id);
            return;
        }
    }
}

void MarketSim::ensureTwoSided() {
    // A market with one side wiped out has no mid. Real markets get refilled by
    // liquidity providers; we do the same, around the fair value.
    const auto anchor = static_cast<ob::Price>(std::llround(fair_));
    if (!book_->bestBid()) {
        const ob::Price top = book_->bestAsk() ? std::min(anchor, *book_->bestAsk() - 1) : anchor - 1;
        for (int i = 0; i < cfg_.seedLevels; ++i) {
            const ob::OrderId id = nextBgId_++;
            if (book_->addLimit(id, ob::Side::Buy, top - i, static_cast<ob::Quantity>(cfg_.seedQty))) {
                bgLive_.push_back(id);
            }
        }
    }
    if (!book_->bestAsk()) {
        const ob::Price bottom = book_->bestBid() ? std::max(anchor + 1, *book_->bestBid() + 1) : anchor + 1;
        for (int i = 0; i < cfg_.seedLevels; ++i) {
            const ob::OrderId id = nextBgId_++;
            if (book_->addLimit(id, ob::Side::Sell, bottom + i, static_cast<ob::Quantity>(cfg_.seedQty))) {
                bgLive_.push_back(id);
            }
        }
    }
}

}  // namespace lobrl
