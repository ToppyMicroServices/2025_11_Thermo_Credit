"""Run the synthetic mAI experiment or replay a held-out path with every posting."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.mai_benchmark import (CORRIDORS, OBJECTIVE, PERIODS, SCENARIOS, TEST_SEEDS,
                               TRAIN_SEEDS, VERSION, WIDTH)
from lib.mai_guidance import BLOCK, PENALTY, POLICIES, evaluate, train

MEANS = ("output", "price", "property_price", "bank_credit", "cash", "bank_draw", "fund_draw",
         "missed_share", "capital_ratio", "reserve_ratio", "household_share", "score")
TOTALS = ("missed", "missed_settlement", "missed_deposit", "contracts_due", "defaults",
          "failed_payments", "capital_breaches", "buffer_breaches", "insolvent_banks")
END = tuple("equity_change_" + sector for sector in ("households", "firms", "banks", "fund"))
REPS = 2000


def write_csv(target, data):
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


def write_json(target, data):
    target.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")


def summarize(rows):
    result = {k: fmean(r[k] for r in rows) for k in MEANS}
    result.update({k: sum(r[k] for r in rows) for k in TOTALS})
    result.update({k: rows[-1][k] for k in END})
    result.update({"use_" + k: sum(r["uses"][k] for r in rows) for k in rows[0]["uses"]})
    result.update({"months_" + k: sum(r["proposal"] == k for r in rows) for k in ("none", *CORRIDORS)})
    result["max_residual"] = max(r["max_residual"] for r in rows)
    return result


def contrast(a, b):
    """Resample matched shock paths, keeping all months of each path together."""
    delta = [x["score"]-y["score"] for x, y in zip(a, b, strict=True)]
    rng = Random(334)
    means = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(REPS))
    return dict(delta_score=fmean(delta), ci_low=means[REPS//40], ci_high=means[-REPS//40-1],
                wins=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta), n=len(delta))


def benchmark(out, fits, full):
    summaries, pairs, trajectories, cases = [], [], [], []
    write_json(out/"protocol.json", {
        "version": VERSION, "months": PERIODS, "currency": "SCU", "weights": OBJECTIVE,
        "corridor_centers_bp": CORRIDORS, "half_width_bp": WIDTH, "decision_months": BLOCK,
        "ridge_penalty": PENALTY, "train": TRAIN_SEEDS, "held_out": TEST_SEEDS,
        "training_behavior": "reference", "bootstrap_paths": REPS,
        "scenarios": {name: asdict(x) for name, x in SCENARIOS.items()},
        "models": {name: dict(sample_counts=fit.sample_counts, weights={
            action: [round(v, 10) for v in coefs] for action, coefs in fit.weights.items()})
            for name, fit in fits.items()},
    })
    for scenario in SCENARIOS:
        by_policy = {}
        for name in POLICIES:
            data = []
            for seed in TEST_SEEDS:
                rows = evaluate(name, seed, scenario, fits)["outcomes"]
                metrics = summarize(rows)
                if metrics["max_residual"] != 0:
                    raise ArithmeticError("Nonzero ledger residual")
                data.append(metrics)
                keys = dict(scenario=scenario, policy=name, seed=seed)
                cases.append(dict(**keys, **metrics))
                if full or seed == TEST_SEEDS[0]:
                    for r in rows:
                        trajectories.append(dict(**keys, month=r["month"], action=r["proposal"],
                                                 applied=r["effective"], as_of=r["observed"]["as_of"],
                                                 **{k: r[k] for k in (*MEANS, *TOTALS, *END, "max_residual")},
                                                 **{"use_" + k: v for k, v in r["uses"].items()}))
            by_policy[name] = data
            summaries.append(dict(scenario=scenario, policy=name,
                                  **{k: fmean(d[k] for d in data) for k in data[0]}))
        for name in POLICIES:
            for baseline in ("none", "fixed", "adaptive", "ridge_ratios"):
                if name != baseline:
                    pairs.append(dict(scenario=scenario, policy=name, baseline=baseline,
                                      **contrast(by_policy[name], by_policy[baseline])))
    write_csv(out/"summary.csv", summaries)
    write_csv(out/"paired.csv", pairs)
    write_csv(out/"paths.csv", cases)
    write_csv(out/"trajectories.csv", trajectories)
    print(f"{len(cases)} synthetic runs, {len(cases)*PERIODS} months, all ledgers balanced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="dedicated results directory")
    parser.add_argument("--full", action="store_true", help="save trajectories for all held-out seeds")
    parser.add_argument("--replay", choices=POLICIES, help="write one event-level run instead of the matrix")
    parser.add_argument("--seed", type=int, choices=TEST_SEEDS, default=TEST_SEEDS[0])
    parser.add_argument("--scenario", choices=SCENARIOS, default="reference")
    args = parser.parse_args()
    if args.replay and args.full:
        parser.error("Choose --replay or --full")
    if not args.replay and (args.seed != TEST_SEEDS[0] or args.scenario != "reference"):
        parser.error("--seed and --scenario apply to --replay")
    args.output.mkdir(parents=True, exist_ok=True)
    fits = train()
    if args.replay:
        run = evaluate(args.replay, args.seed, args.scenario, fits, record=True)
        write_json(args.output/f"{args.scenario}-{args.replay}-{args.seed}.json", run)
    else:
        benchmark(args.output, fits, args.full)


if __name__ == "__main__":
    main()
