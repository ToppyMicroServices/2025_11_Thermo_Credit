"""Quarterly rules and a fitted contextual bandit for the synthetic economy."""
from dataclasses import dataclass
from math import log
from random import Random
from statistics import fmean

import numpy as np

from lib.mai_benchmark import (CORRIDORS, PERIODS, SCENARIOS, TEST_SEEDS, TRAIN_SEEDS,
                               Observation, shock_path, simulate)

BLOCK = 3
PENALTY = 2.0
REPRESENTATIONS = ("ratios", "dispersion", "rich")
POLICIES = ("none", "fixed", "adaptive", *("ridge_" + r for r in REPRESENTATIONS))


def transparent(obs):
    if obs.capital < 0.16 or obs.reserve_ratio < 0.15 or obs.missed > 0.16 or obs.price > 1.05:
        return "cool"
    if obs.output < 2400 and obs.price < 1.02:
        return "expand"
    return "tilt" if obs.household_share > 0.57 else "neutral"


def features(obs, representation):
    """All variants use the same release calendar, price, output and service data."""
    common = (1.0, obs.output / 2600 - 1, obs.price - 1, obs.missed, obs.bank_credit / 28000 - 1)
    ratios = (obs.capital, obs.reserve_ratio)
    p = obs.household_share
    # Two-sector synthetic analogue of a normalized Shannon coordinate.
    h = -sum(x * log(x) for x in (p, 1-p) if x > 0) / log(2)
    if representation == "ratios":
        return common + ratios
    if representation == "dispersion":
        return common + (h, obs.bank_credit / 28000 * h)
    if representation == "rich":
        return common + ratios + (p, obs.property_price - 1, h)
    raise ValueError("Unknown observation representation")


@dataclass(frozen=True)
class Fit:
    representation: str
    weights: dict
    sample_counts: dict

    def choose(self, obs):
        x = features(obs, self.representation)
        return max(CORRIDORS, key=lambda action: sum(a*b for a, b in zip(x, self.weights[action])))


def quarterly(rule):
    remaining = 0
    action = None

    def propose(obs):
        nonlocal remaining, action
        if not remaining:
            action = rule(obs)
            remaining = BLOCK
        remaining -= 1
        return action
    return propose


def make_policy(name, fits):
    if name == "none":
        return lambda _: "none"
    if name == "fixed":
        return lambda _: "tilt"
    if name == "adaptive":
        return quarterly(transparent)
    if name not in POLICIES:
        raise ValueError("Unknown policy")
    return quarterly(fits[name.removeprefix("ridge_")].choose)


def training_examples(seeds=TRAIN_SEEDS):
    """Randomized quarterly actions in the reference economy only."""
    if not set(seeds) <= set(TRAIN_SEEDS) or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Use unique training seeds only")
    examples = []
    for seed in seeds:
        rng = Random(20000 + seed)
        random_rule = quarterly(lambda _: rng.choice(list(CORRIDORS)))
        rows = simulate(random_rule, shock_path(seed), SCENARIOS["reference"])["outcomes"]
        for begin in range(0, PERIODS, BLOCK):
            group = rows[begin:begin+BLOCK]
            examples.append((Observation(**group[0]["observed"]), group[0]["proposal"],
                             fmean(r["score"] for r in group)))
    return examples


def train():
    if set(TRAIN_SEEDS).intersection(TEST_SEEDS):
        raise ValueError("Training and evaluation overlap")
    examples = training_examples()
    fits = {}
    for representation in REPRESENTATIONS:
        weights = {}
        counts = {}
        for action in CORRIDORS:
            pairs = [(features(x, representation), y) for x, a, y in examples if a == action]
            design = np.asarray([pair[0] for pair in pairs])
            response = np.asarray([pair[1] for pair in pairs])
            penalty = np.eye(design.shape[1]) * PENALTY
            penalty[0, 0] = 0
            beta = np.linalg.solve(design.T @ design + penalty, design.T @ response)
            weights[action] = tuple(float(w) for w in beta)
            counts[action] = len(pairs)
        fits[representation] = Fit(representation, weights, counts)
    return fits


def evaluate(name, seed, scenario, fits, *, record=False):
    if seed not in TEST_SEEDS:
        raise ValueError("Use a reserved evaluation seed")
    report = simulate(make_policy(name, fits), shock_path(seed), SCENARIOS[scenario], record=record)
    report.update(policy=name, seed=seed, scenario=scenario)
    return report
