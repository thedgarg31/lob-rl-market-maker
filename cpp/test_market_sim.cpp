// Plain C++ tests for MarketSim (no framework needed): each check prints and
// counts failures; the process exits non-zero if anything failed.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "market_sim.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

void testDeterminism() {
    lobrl::MarketSim a;
    lobrl::MarketSim b;
    a.reset(42);
    b.reset(42);
    bool same = true;
    for (int i = 0; i < 500; ++i) {
        auto ra = a.step(2.0, 2.0, 2);
        auto rb = b.step(2.0, 2.0, 2);
        same = same && ra.boughtQty == rb.boughtQty && ra.soldQty == rb.soldQty &&
               ra.signedFlow == rb.signedFlow && a.mid() == b.mid();
    }
    check(same && a.cash() == b.cash() && a.inventory() == b.inventory(),
          "same seed gives an identical session");

    lobrl::MarketSim c;
    c.reset(43);
    for (int i = 0; i < 500; ++i) c.step(2.0, 2.0, 2);
    check(c.mid() != a.mid() || c.cash() != a.cash(), "different seeds give different sessions");
}

void testAccounting() {
    lobrl::MarketSim sim;
    sim.reset(7);
    std::int64_t bought = 0;
    std::int64_t sold = 0;
    double cash = 0.0;
    bool postOnly = true;
    for (int i = 0; i < 2000; ++i) {
        const auto bb = sim.bestBid();
        const auto ba = sim.bestAsk();
        auto r = sim.step(1.0, 1.0, 3);
        bought += r.boughtQty;
        sold += r.soldQty;
        cash += r.cashChange;
        if (r.bidPlaced && r.bidPrice >= ba) postOnly = false;
        if (r.askPlaced && r.askPrice <= bb) postOnly = false;
    }
    check(bought > 0 && sold > 0, "agent gets filled on both sides");
    check(bought - sold == sim.inventory(), "inventory equals bought minus sold");
    check(std::fabs(cash - sim.cash()) < 1e-6, "cash equals the sum of per-step cash changes");
    check(postOnly, "agent quotes never cross the book (post-only)");
}

void testBookHealth() {
    lobrl::MarketSim sim;
    sim.reset(3);
    bool twoSided = true;
    std::size_t maxResting = 0;
    for (int i = 0; i < 5000; ++i) {
        sim.step(3.0, 3.0, 1);
        twoSided = twoSided && sim.bestBid() < sim.bestAsk();
        maxResting = std::max(maxResting, sim.restingOrders());
    }
    const std::string problems = sim.validate();
    if (!problems.empty()) std::printf("  validate(): %s\n", problems.c_str());
    check(problems.empty(), "engine invariants hold after 100k events");
    check(twoSided, "book is never crossed or one-sided");
    std::printf("  max resting orders: %zu\n", maxResting);
    check(maxResting > 20 && maxResting < 5000, "book size stays in a sane equilibrium");
}

void testPriceTracksFairValue() {
    // Informed flow should keep the traded mid close to the hidden fair value.
    lobrl::MarketSim sim;
    double sumAbsGap = 0.0;
    int n = 0;
    for (std::uint64_t seed = 0; seed < 5; ++seed) {
        sim.reset(seed);
        for (int i = 0; i < 1000; ++i) {
            sim.idle();
            sumAbsGap += std::fabs(sim.mid() - sim.fairValue());
            ++n;
        }
    }
    const double meanGap = sumAbsGap / n;
    std::printf("  mean |mid - fair| = %.2f ticks\n", meanGap);
    check(meanGap < 6.0, "mid tracks the hidden fair value");
}

void testIdleHasNoAgentActivity() {
    lobrl::MarketSim sim;
    sim.reset(11);
    for (int i = 0; i < 300; ++i) sim.idle();
    check(sim.inventory() == 0 && sim.cash() == 0.0, "idle steps never trade for the agent");
}

}  // namespace

int main() {
    testDeterminism();
    testAccounting();
    testBookHealth();
    testPriceTracksFairValue();
    testIdleHasNoAgentActivity();
    std::printf("%s (%d failure%s)\n", failures == 0 ? "ALL PASSED" : "FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
