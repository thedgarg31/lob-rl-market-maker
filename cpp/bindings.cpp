// Python bindings for MarketSim. Python only sees a thin object: every order,
// match and cancel still runs inside the C++ engine.

#include <pybind11/pybind11.h>

#include "market_sim.hpp"

namespace py = pybind11;
using lobrl::MarketSim;
using lobrl::SimConfig;
using lobrl::StepResult;

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ market simulator on top of orderbook-engine";

    py::class_<SimConfig>(m, "SimConfig")
        .def(py::init<>())
        .def_readwrite("initial_price", &SimConfig::initialPrice)
        .def_readwrite("min_price", &SimConfig::minPrice)
        .def_readwrite("max_price", &SimConfig::maxPrice)
        .def_readwrite("max_orders", &SimConfig::maxOrders)
        .def_readwrite("events_per_step", &SimConfig::eventsPerStep)
        .def_readwrite("fair_vol_per_event", &SimConfig::fairVolPerEvent)
        .def_readwrite("jump_prob", &SimConfig::jumpProb)
        .def_readwrite("jump_std", &SimConfig::jumpStd)
        .def_readwrite("limit_weight", &SimConfig::limitWeight)
        .def_readwrite("market_weight", &SimConfig::marketWeight)
        .def_readwrite("cancel_rate_per_order", &SimConfig::cancelRatePerOrder)
        .def_readwrite("informed_share", &SimConfig::informedShare)
        .def_readwrite("informed_threshold", &SimConfig::informedThreshold)
        .def_readwrite("improve_prob", &SimConfig::improveProb)
        .def_readwrite("limit_depth_mean", &SimConfig::limitDepthMean)
        .def_readwrite("max_limit_qty", &SimConfig::maxLimitQty)
        .def_readwrite("max_market_qty", &SimConfig::maxMarketQty)
        .def_readwrite("seed_levels", &SimConfig::seedLevels)
        .def_readwrite("seed_qty", &SimConfig::seedQty);

    py::class_<StepResult>(m, "StepResult")
        .def_readonly("bought_qty", &StepResult::boughtQty)
        .def_readonly("sold_qty", &StepResult::soldQty)
        .def_readonly("cash_change", &StepResult::cashChange)
        .def_readonly("signed_flow", &StepResult::signedFlow)
        .def_readonly("trade_count", &StepResult::tradeCount)
        .def_readonly("bid_placed", &StepResult::bidPlaced)
        .def_readonly("ask_placed", &StepResult::askPlaced)
        .def_readonly("bid_price", &StepResult::bidPrice)
        .def_readonly("ask_price", &StepResult::askPrice);

    py::class_<MarketSim>(m, "MarketSim")
        .def(py::init<const SimConfig&>(), py::arg("config") = SimConfig{})
        .def("reset", &MarketSim::reset, py::arg("seed"))
        .def("step", &MarketSim::step, py::arg("bid_offset"), py::arg("ask_offset"),
             py::arg("quantity"), py::arg("quote_bid") = true, py::arg("quote_ask") = true)
        .def("idle", &MarketSim::idle)
        .def_property_readonly("mid", &MarketSim::mid)
        .def_property_readonly("best_bid", &MarketSim::bestBid)
        .def_property_readonly("best_ask", &MarketSim::bestAsk)
        .def_property_readonly("spread", &MarketSim::spread)
        .def_property_readonly("fair_value", &MarketSim::fairValue)
        .def_property_readonly("inventory", &MarketSim::inventory)
        .def_property_readonly("cash", &MarketSim::cash)
        .def_property_readonly("mark_to_market", &MarketSim::markToMarket)
        .def_property_readonly("resting_orders", &MarketSim::restingOrders)
        .def_property_readonly("event_count", &MarketSim::eventCount)
        .def("imbalance", &MarketSim::imbalance, py::arg("levels") = 5)
        .def("validate", &MarketSim::validate);
}
