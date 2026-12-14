"""Run every experiment and write results/ (metrics.json, summary.md, figures).

    python -m lobrl.experiments                 # full run (what CI runs)
    python -m lobrl.experiments --quick         # small smoke run

Steps:
  1. Market statistics (spread, volatility, how well the mid tracks fair value).
  2. Supervised mid-direction prediction (majority vs logistic vs MLP).
  3. Tune the baselines on tuning sessions.
  4. Train the SAC agent.
  5. Evaluate every policy on the same held-out test sessions.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from . import predict
from .baselines import run_policy, tuned_baselines
from .env import TEST_SEED_START, MarketMakingEnv
from .train_rl import load_policy, train


def market_stats(sessions: int = 5, steps: int = 2000) -> dict:
    env = MarketMakingEnv()
    spreads, gaps, diffs = [], [], []
    for i in range(sessions):
        env.reset(options={"session_seed": 3_000_000 + i})
        prev = env.sim.mid
        for _ in range(steps):
            env.sim.idle()
            spreads.append(env.sim.spread)
            gaps.append(abs(env.sim.mid - env.sim.fair_value))
            diffs.append(env.sim.mid - prev)
            prev = env.sim.mid
    return {
        "mean_spread_ticks": float(np.mean(spreads)),
        "median_spread_ticks": float(np.median(spreads)),
        "mid_std_per_step_ticks": float(np.std(diffs)),
        "mean_abs_mid_minus_fair_ticks": float(np.mean(gaps)),
    }


def simulator_speed(steps: int = 20_000) -> dict:
    env = MarketMakingEnv()
    env.reset(options={"session_seed": 4_000_000})
    t0 = time.perf_counter()
    for _ in range(steps):
        env.sim.idle()
    dt = time.perf_counter() - t0
    events = steps * 20
    return {"events_per_second": events / dt, "steps_per_second": steps / dt}


def summarise(results: list[dict]) -> dict:
    pnl = np.array([r["pnl"] for r in results])
    return {
        "sessions": len(results),
        "mean_pnl": float(pnl.mean()),
        "std_pnl": float(pnl.std()),
        "sharpe_per_session": float(pnl.mean() / pnl.std()) if pnl.std() > 0 else float("nan"),
        "p5_pnl": float(np.percentile(pnl, 5)),
        "win_rate": float((pnl > 0).mean()),
        "mean_fills": float(np.mean([r["fills"] for r in results])),
        "mean_abs_inventory": float(np.mean([r["mean_abs_inventory"] for r in results])),
        "max_abs_inventory": int(np.max([r["max_abs_inventory"] for r in results])),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="tiny run for smoke tests")
    ap.add_argument("--timesteps", type=int, default=150_000)
    ap.add_argument("--test-sessions", type=int, default=50)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    timesteps = 3_000 if args.quick else args.timesteps
    n_test = 3 if args.quick else args.test_sessions
    tune_sessions = 2 if args.quick else 20

    report: dict = {"platform": {"python": platform.python_version(),
                                 "machine": platform.machine(), "system": platform.system()}}
    t0 = time.time()

    print("1/5 market statistics", flush=True)
    report["market"] = market_stats(sessions=1 if args.quick else 5)
    report["simulator_speed"] = simulator_speed(2_000 if args.quick else 20_000)

    print("2/5 supervised prediction", flush=True)
    dcfg = predict.DataConfig()
    if args.quick:
        dcfg = predict.DataConfig(steps_per_day=300, train_days=range(0, 3),
                                  val_days=range(3, 4), test_days=range(4, 5))
    report["supervised"] = predict.run(dcfg)

    print("3/5 tuning baselines", flush=True)
    env = MarketMakingEnv()
    baselines = tuned_baselines(env, sessions=tune_sessions)
    report["baseline_params"] = {k: vars(v) for k, v in baselines.items()}

    print(f"4/5 training SAC for {timesteps} steps", flush=True)
    t_train = time.time()
    train(timesteps=timesteps, out_dir=out)
    report["sac_training_seconds"] = time.time() - t_train
    report["sac_timesteps"] = timesteps
    sac = load_policy(out / "sac_market_maker.zip")

    print("5/5 evaluating on held-out sessions", flush=True)
    policies = {
        "Fixed spread": baselines["fixed"],
        "Linear inventory skew": baselines["skew"],
        "Avellaneda-Stoikov": baselines["as"],
        "SAC (RL)": sac,
    }
    test_seeds = [TEST_SEED_START + i for i in range(n_test)]
    evaluation, examples = {}, {}
    for name, policy in policies.items():
        runs = [run_policy(env, policy, s) for s in test_seeds]
        evaluation[name] = summarise(runs)
        evaluation[name]["per_session_pnl"] = [r["pnl"] for r in runs]
        examples[name] = run_policy(env, policy, test_seeds[0], record=True)
    report["evaluation"] = evaluation
    report["total_seconds"] = time.time() - t0

    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "example_session.json").write_text(json.dumps(
        {k: {"pnl_path": v["pnl_path"], "inventory_path": v["inventory_path"]}
         for k, v in examples.items()}))

    from .report import write_report
    write_report(out)
    print(f"done in {report['total_seconds']:.0f}s -> {out}/summary.md", flush=True)


if __name__ == "__main__":
    main()
