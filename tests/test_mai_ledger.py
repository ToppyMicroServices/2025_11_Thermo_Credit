"""Event-level accounting claims, including failed and cross-bank transactions."""
from copy import deepcopy
from random import Random

import pytest

from lib.mai_ledger import AUTHORITY, BANKS, CLIENTS, FUND, Ledger

A, B = BANKS
H, F, K, G = CLIENTS


def deposits(ledger):
    return sum(ledger.book[b].customer_deposits for b in BANKS)


def test_initial_accounts_are_independently_reconciled():
    ledger = Ledger()
    assert ledger.check() == 0
    assert deposits(ledger) == 20500
    assert sum(a.real_assets for a in ledger.book.values()) == sum(a.equity for a in ledger.book.values())
    assert sum(ledger.book[b].reserves for b in BANKS) == ledger.book[AUTHORITY].reserve_liabilities
    for name in ("deposits", "debt"):
        broken = deepcopy(ledger)
        setattr(broken.book[H], name, getattr(broken.book[H], name) + 1)
        broken.book[H].equity += broken.book[H].residual()
        with pytest.raises(ArithmeticError):
            broken.check()
    ledger.reserves_due[A] -= 1
    with pytest.raises(ArithmeticError):
        ledger.check()


def test_draw_and_payments_distinguish_creation_settlement_and_book_value_transfer():
    ledger = Ledger()
    a, b = ledger.book[A], ledger.book[B]
    assert ledger.draw(A, H, 1100)
    assert deposits(ledger) == 21600
    assert ledger.book[H].debt == ledger.facilities[A, H].principal == 9100
    assert a.loans == 15100 and a.customer_deposits == 13100
    assert ledger.pay(H, F, 200, "consumption")
    assert (a.reserves, b.reserves) == (6000, 5500)
    worth = ledger.book[H].equity
    assert ledger.pay(H, K, 400, "existing_asset")
    assert (a.reserves, b.reserves) == (5600, 5900)
    assert ledger.book[H].equity == worth
    assert deposits(ledger) == 21600
    assert ledger.pay(F, G, 300, "investment")
    assert ledger.book[F].real_assets == 13800
    assert deposits(ledger) == 21600


def test_principal_interest_and_joint_discharge_settle_separately():
    ledger = Ledger()
    a, b = ledger.book[A], ledger.book[B]
    assert ledger.draw(A, K, 600)
    assert (a.reserves, b.reserves) == (5400, 6100)
    assert ledger.facilities[A, K].due() == (4, 30)
    assert ledger.service(K, A, 4, "interest")
    assert (a.equity, a.loans, ledger.book[K].debt) == (3004, 14600, 8600)
    assert ledger.service(K, A, 30, "principal")
    assert (a.equity, a.loans, ledger.book[K].debt) == (3004, 14570, 8570)
    assert (a.reserves, b.reserves) == (5434, 6066)
    cash = deposits(ledger)
    assert ledger.discharge(A, K, 570)
    assert deposits(ledger) == cash
    assert (a.equity, a.loans, ledger.book[K].debt) == (2434, 14000, 8000)
    assert ledger.check() == 0


def test_nonbank_draw_and_repayment_use_existing_deposits():
    ledger = Ledger()
    assert ledger.draw(FUND, K, 200)
    assert deposits(ledger) == 20500
    assert ledger.book[A].reserves == 5800 and ledger.book[B].reserves == 5700
    assert ledger.service(K, FUND, 2, "interest")
    assert ledger.service(K, FUND, 200, "principal")
    assert ledger.book[FUND].equity == ledger.book[FUND].deposits == 3502
    assert deposits(ledger) == 20500


def test_failures_are_atomic_and_distinguish_illiquidity_from_insolvency():
    ledger = Ledger(record=True)
    assert ledger.pay(H, K, 3750, "wages")
    before = ledger.snapshot()
    assert not ledger.pay(F, G, 3000, "investment")
    assert ledger.events[-1]["status"] == "settlement_shortfall"
    assert not ledger.draw(A, K, 3000)
    assert ledger.events[-1]["status"] == "settlement_shortfall"
    assert not ledger.service(H, A, 400, "principal")
    assert ledger.events[-1]["status"] == "insufficient_deposit"
    assert ledger.snapshot() == before and ledger.book[A].equity > 0
    assert ledger.discharge(A, H, 3500)
    assert ledger.book[A].equity < 0 and ledger.book[A].reserves > 0


@pytest.mark.parametrize("amount", [0, -1, True, 0.5, "1"])
def test_invalid_amounts_rejected_without_mutation(amount):
    ledger = Ledger()
    before = ledger.snapshot()
    with pytest.raises(ValueError):
        ledger.draw(A, H, amount)
    with pytest.raises(ValueError):
        ledger.service(H, A, 8001, "principal")
    with pytest.raises(ValueError):
        ledger.discharge(A, H, 8001)
    assert before == ledger.snapshot()


def test_random_event_sequences_remain_balanced():
    rng = Random(101)
    ledger = Ledger(record=True)
    for _ in range(1000):
        lender = rng.choice((*BANKS, FUND))
        borrower, other = rng.sample(CLIENTS, 2)
        amount = rng.randint(1, 500)
        kind = rng.choice(("draw", "wages", "consumption", "investment", "existing_asset",
                           "interest", "principal", "discharge"))
        if kind == "draw" or (lender, borrower) not in ledger.facilities:
            ledger.draw(lender, borrower, amount)
        elif kind in ("interest", "principal", "discharge"):
            amount = min(amount, ledger.facilities[lender, borrower].principal)
            if not amount:
                continue
            if kind == "discharge":
                ledger.discharge(lender, borrower, amount)
            else:
                ledger.service(borrower, lender, amount, kind)
        else:
            ledger.pay(borrower, other, amount, kind)
        assert sum(a.real_assets for a in ledger.book.values()) == sum(a.equity for a in ledger.book.values())
    assert all(e["max_residual"] == 0 for e in ledger.events)
