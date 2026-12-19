"""A synthetic two-bank economy. No input is a personal loan or real forecast."""
from dataclasses import asdict, dataclass
import math
from random import Random

from lib.mai_ledger import BANKS, CLIENTS, FUND, Ledger

VERSION = "mai-scu-1"
PERIODS = 24
TRAIN_SEEDS = tuple(range(72))
TEST_SEEDS = tuple(range(1001, 1017))
# (household, firm), target monthly change in bank principal, basis points.
CORRIDORS = {"neutral": (0, 0), "tilt": (-160, 140), "cool": (-300, -120),
             "expand": (90, 240)}
WIDTH = 50
OBJECTIVE = {"real_output": 1.0, "price_gap": -0.65, "missed_share": -1.1,
             "blocked_payments": -0.4, "capital_breaches": -0.6}
USES = ("consumption", "investment", "existing_asset", "refinancing", "unknown")
# Assumed policy limits, not estimates of regulatory thresholds.
MIN_CAPITAL_BP = 1400
RESERVE_BUFFER_BP = 1000


@dataclass(frozen=True)
class Behavior:
    compliance: float = 0.75
    adjustment_delay: int = 0
    publication_lag: int = 2
    substitution: float = 0
    collateral_response: float = 0.3
    demand_response: float = 0.15
    cash_drain: float = 0.0

    def __post_init__(self):
        if (not 0 <= self.compliance <= 1 or not 0 <= self.substitution <= 1 or
                type(self.adjustment_delay) is not int or self.adjustment_delay < 0 or
                type(self.publication_lag) is not int or self.publication_lag < 1 or
                not 0 <= self.cash_drain <= 1 or
                not all(math.isfinite(x) for x in (self.collateral_response, self.demand_response))):
            raise ValueError("Invalid behavioral assumption or lag")


SCENARIOS = {
    "reference": Behavior(),
    "delayed": Behavior(adjustment_delay=3),
    "weak": Behavior(compliance=0.10),
    "substitution": Behavior(substitution=0.85),
    "collateral": Behavior(collateral_response=2.5),
    "misspecified": Behavior(demand_response=-0.8, collateral_response=-0.5),
    "settlement_stress": Behavior(cash_drain=0.85),
    "joint": Behavior(adjustment_delay=3, compliance=0.15, substitution=0.85,
                      collateral_response=2.5, demand_response=-0.8, cash_drain=0.85),
}


@dataclass(frozen=True)
class Shock:
    business: float
    property_market: float
    supply: float
    wage_share: float
    demand: tuple
    report_noise: tuple


def shock_path(seed, periods=PERIODS):
    """Separate draw stream. Scenario, actions and execution paths never consume it."""
    rng = Random(seed)
    business = 0.0
    path = []
    for _ in range(periods):
        business = max(-0.6, min(0.6, 0.65 * business + rng.uniform(-0.35, 0.35)))
        path.append(Shock(business, rng.uniform(-0.15, 0.15), rng.uniform(-0.02, 0.02),
                          rng.uniform(-0.25, 0.25), tuple(rng.uniform(-0.2, 0.2) for _ in CLIENTS),
                          tuple(rng.uniform(-1, 1) for _ in range(4))))
    return tuple(path)


@dataclass(frozen=True)
class Observation:
    """Only past noisy public data. No contracts, current shock or future events."""
    as_of: int = 0
    output: float = 2600.0
    price: float = 1.0
    missed: float = 0.0
    capital: float = 6000 / 28000
    reserve_ratio: float = 11500 / 20500
    bank_credit: float = 28000.0
    household_share: float = 16000 / 28000
    property_price: float = 1.0


def between(x, lo, hi):
    return min(hi, max(lo, x))


def utility(row):
    terms = {"real_output": row["output"] / 2600, "price_gap": abs(row["price"] - 1),
             "missed_share": row["missed_share"], "blocked_payments": row["failed_payments"] / 8,
             "capital_breaches": row["capital_breaches"] / len(BANKS)}
    return sum(OBJECTIVE[name] * value for name, value in terms.items())


def corridor(action):
    if action == "none":
        return None
    return {sector: [mid - WIDTH, mid + WIDTH] for sector, mid in
            zip(("household", "firm"), CORRIDORS[action])}


def plan_draw(book, borrower, scenario, action, shock, property_price, opening, matured):
    bank = book.account[borrower]
    b = book.book[bank]
    sector = borrower.split("_")[0]
    household = sector == "household"
    bounds = corridor(action)
    # A borrower may moderate new requests or seek more credit in anticipation
    # of rationing. Supply is a separate decision made by the bank.
    signal = sum(bounds[sector]) / 2000 if bounds else 0
    collateral = scenario.collateral_response * (property_price - 1)
    debt = book.book[borrower].debt
    base = 550 if household else 480
    appetite = (1 + shock.business + shock.demand[CLIENTS.index(borrower)]
                + collateral * (1 if household else 0.35)
                - 0.45 * (debt / (8000 if household else 6000) - 1)
                + scenario.demand_response * signal)
    request = max(0, round(base * min(2.2, appetite)))
    # Expected margin over funding and losses. Under this assumption banks
    # reduce offers at a negative margin, even if the corridor signals expansion.
    bad_history = book.facilities[bank, borrower].missed > 0
    margin = 60 - 25 - (25 if bad_history else 10) + 75 * shock.business
    profit_limit = round(request * between(0.8 + margin / 120, 0, 1)) if margin > 0 else 0
    intended = profit_limit
    if bounds:
        low, high = (max(0, matured + round(opening * rate / 10000)) for rate in bounds[sector])
        target = between(profit_limit, low, high)
        intended = round(profit_limit + scenario.compliance * (target - profit_limit))
    capital_room = max(0, b.equity * 10000 // MIN_CAPITAL_BP - b.loans)
    # Conservatively reserve one unit for every unit of possible outgoing payment.
    available = max(0, b.reserves - math.ceil(b.customer_deposits * RESERVE_BUFFER_BP / 10000))
    liquidity_room = available * 10000 // (10000 + RESERVE_BUFFER_BP)
    amount = min(request, intended, capital_room, liquidity_room)
    if margin <= 0 or book.book[borrower].equity <= 0:
        amount = 0
    return dict(borrower=borrower, lender=bank, request=request, margin_bp=margin,
                intended=intended, capital_room=capital_room, liquidity_room=liquidity_room,
                bank_draw=amount, fund_draw=0)


def collect_due(book):
    counts = dict(interest=0, principal=0, defaults=0, contracts_due=0,
                  missed=0, missed_deposit=0, missed_settlement=0)
    matured = dict.fromkeys(CLIENTS, 0)
    for c in book.facilities.values():
        if not c.principal:
            continue
        counts["contracts_due"] += 1
        paid = True
        for kind, number in zip(("interest", "principal"), c.due()):
            if not book.service(c.borrower, c.lender, number, kind):
                paid = False
                if book.book[c.borrower].deposits < number:
                    counts["missed_deposit"] += 1
                else:
                    counts["missed_settlement"] += 1
                break
            if kind == "principal" and c.lender in BANKS:
                matured[c.borrower] += number
            counts[kind] += number
        c.missed = 0 if paid else c.missed + 1
        if not paid:
            counts["missed"] += 1
        # Unpaid interest lapses, unpaid principal stays outstanding. No arrears
        # are capitalized. Two consecutive misses trigger a 20% joint discharge.
        if c.missed >= 2:
            amount = (c.principal + 4) // 5
            book.discharge(c.lender, c.borrower, amount)
            counts["defaults"] += amount
            c.missed = 0
    return counts, matured


def spend_draw(book, borrower, amount, opening_debt, shock):
    """Synthetic attribution, limited to payments that actually settle."""
    firm = borrower.startswith("firm")
    peer = "a" if borrower.endswith("b") else "b"
    allocations = dict.fromkeys(USES, 0)
    failures = 0
    plans = [
        ("investment" if firm else "consumption", "firm_" + peer,
         0.55 if firm else 0.30),
        ("existing_asset", "household_" + peer,
         between((0.12 if firm else 0.40) + shock.property_market, 0, 0.55)),
    ]
    for kind, target, fraction in plans:
        size = min(int(amount * fraction), amount - sum(allocations.values()))
        if size and book.pay(borrower, target, size, kind):
            allocations[kind] = size
        elif size:
            failures += 1
    old = min(opening_debt, int(amount * 0.10), amount - sum(allocations.values()))
    if old and book.service(borrower, book.account[borrower], old, "principal"):
        allocations["refinancing"] = old
    allocations["unknown"] = amount - sum(allocations.values())
    return allocations, failures


def step(book, action, scenario, shock, price, property_price):
    opening = {k: book.facilities[book.account[k], k].principal for k in CLIENTS}
    servicing, matured = collect_due(book)
    uses = dict.fromkeys(USES, 0)
    failures = 0
    demand = []
    evidence = []
    # Alternate priority so the same borrower does not always get first claim on
    # scarce headroom. The secondary lender can only transfer available deposits.
    for name in (CLIENTS if book.period % 2 else reversed(CLIENTS)):
        bank = book.account[name]
        remaining = book.facilities[bank, name].principal
        offer = plan_draw(book, name, scenario, action, shock, property_price, opening[name], matured[name])
        if offer["bank_draw"]:
            book.draw(bank, name, offer["bank_draw"])
        unmet = offer["request"] - offer["bank_draw"]
        alternative = min(round(unmet * scenario.substitution), book.book[FUND].deposits)
        if alternative:
            if book.draw(FUND, name, alternative):
                offer["fund_draw"] = alternative
            else:
                failures += 1
        demand.append(offer)
        amount = offer["bank_draw"] + offer["fund_draw"]
        if amount:
            allocation, blocked = spend_draw(book, name, amount, remaining, shock)
            if min(allocation.values()) < 0 or sum(allocation.values()) != amount:
                raise ArithmeticError("Unreconciled use record")
            evidence.append(dict(borrower=name, source="synthetic_settled_flow", month=book.period,
                                 covered=amount - allocation["unknown"], total=amount, by_use=allocation,
                                 unclassified_share=allocation["unknown"] / amount))
            for kind, nominal in allocation.items():
                uses[kind] += nominal
            failures += blocked

    # Baseline factor-income and consumption flows are separate from uses of
    # current loans. A stress shock redirects local spending across banks.
    wages = consumption = 0
    for suffix in ("a", "b"):
        h, f = "household_" + suffix, "firm_" + suffix
        wage = round(990 * (1 + 0.4 * shock.business + shock.wage_share))
        if book.pay(f, h, wage, "wages"):
            wages += wage
        else:
            failures += 1
        ordinary = round(990 * (1 + 0.3 * shock.business))
        cross = round(ordinary * scenario.cash_drain) if suffix == "a" else 0
        for seller, value in ((f, ordinary - cross), ("firm_b", cross)):
            if value and book.pay(h, seller, value, "consumption"):
                consumption += value
            elif value:
                failures += 1

    final_sales = consumption + uses["consumption"] + uses["investment"]
    price = between(0.90 * price + 0.10 + 0.04 * (final_sales / 2600 - 1) + shock.supply, 0.6, 1.6)
    property_price = between(0.85 * property_price + 0.15 + 0.06 * (uses["existing_asset"] / 540 - 1)
                             + shock.property_market * 0.25, 0.5, 2)
    banks = [book.book[b] for b in BANKS]
    stock = sum(b.loans for b in banks)
    household_stock = sum(c.principal for c in book.facilities.values()
                          if c.lender in BANKS and c.borrower.startswith("household"))
    total_cash = sum(b.customer_deposits for b in banks)
    capital = sum(b.equity for b in banks) / max(stock, 1)
    reserves = sum(b.reserves for b in banks) / max(total_cash, 1)
    outcome = dict(month=book.period, bank_draw=sum(x["bank_draw"] for x in demand),
                   fund_draw=sum(x["fund_draw"] for x in demand), wages=wages, uses=uses,
                   cash=total_cash, final_sales=final_sales, price=price, output=final_sales/price,
                   property_price=property_price, ordinary_consumption=consumption, **servicing,
                   missed_share=servicing["missed"]/max(servicing["contracts_due"], 1),
                   capital_breaches=sum(b.equity * 10000 < MIN_CAPITAL_BP * b.loans for b in banks),
                   buffer_breaches=sum(b.reserves * 10000 < RESERVE_BUFFER_BP * b.customer_deposits
                                       for b in banks),
                   insolvent_banks=sum(b.equity < 0 for b in banks), failed_payments=failures,
                   max_residual=book.check(), bank_credit=stock, capital_ratio=capital,
                   reserve_ratio=reserves, household_share=household_stock/max(stock, 1))
    outcome["score"] = utility(outcome)
    noise = shock.report_noise
    report = Observation(book.period, outcome["output"]*(1+noise[0]*0.025),
                         price + noise[1]*0.01, between(outcome["missed_share"] + noise[2]*0.02, 0, 1),
                         capital, reserves, stock * (1+noise[3]*0.01), outcome["household_share"], property_price)
    return outcome, report, demand, evidence


def simulate(policy, path, scenario=Behavior(), *, record=False):
    book = Ledger(record=record)
    start = book.snapshot()
    reports = [Observation()]
    proposals = []
    rows = []
    price = property_price = 1.0
    for month, shock in enumerate(path, 1):
        book.period = month
        published = reports[max(0, month - scenario.publication_lag)]
        proposed = policy(published)
        if proposed != "none" and proposed not in CORRIDORS:
            raise ValueError("Out-of-bounds guidance")
        proposals.append(proposed)
        effective = (proposals[month - 1 - scenario.adjustment_delay]
                     if month > scenario.adjustment_delay else "none")
        outcome, report, demand, evidence = step(book, effective, scenario, shock, price, property_price)
        price, property_price = outcome["price"], outcome["property_price"]
        reports.append(report)
        groups = {"households": CLIENTS[::2], "firms": CLIENTS[1::2], "banks": BANKS, "fund": [FUND]}
        gains = {"equity_change_"+sector: sum(book.book[k].equity - start["balances"][k]["equity"]
                                              for k in parties) for sector, parties in groups.items()}
        row = dict(proposal=proposed, effective=effective, observed=asdict(published), **outcome, **gains)
        if record:
            row.update(offers=demand, use_evidence=evidence, closing=book.snapshot(),
                       guidance=dict(instrument="sectoral_growth_bp", proposed=corridor(proposed),
                                     effective=corridor(effective), version=VERSION,
                                     decision="admitted_to_simulation", weights=OBJECTIVE.copy(),
                                     minimum_capital_bp=MIN_CAPITAL_BP, reserve_buffer_bp=RESERVE_BUFFER_BP))
        rows.append(row)
    return dict(model=VERSION, data="synthetic-v1", currency="SCU", period="month", initial=start,
                behavior=asdict(scenario), shocks=[asdict(s) for s in path], outcomes=rows, events=book.events)
