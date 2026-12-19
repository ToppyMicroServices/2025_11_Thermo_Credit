"""Integer stock-flow ledger for the synthetic mAI experiment.

One period is a month. All balance-sheet fields are in synthetic currency
units (SCU). A facility is a revolving contract, keyed by lender and borrower.
There are no provisions. A write-off here includes explicit debt forgiveness.
"""
from dataclasses import asdict, dataclass

BANKS = ("bank_a", "bank_b")
CLIENTS = ("household_a", "firm_a", "household_b", "firm_b")
FUND = "fund"
AUTHORITY = "settlement"


@dataclass
class Balance:
    deposits: int = 0
    reserves: int = 0
    loans: int = 0
    real_assets: int = 0
    customer_deposits: int = 0
    debt: int = 0
    reserve_liabilities: int = 0
    equity: int = 0

    def residual(self):
        return (self.deposits + self.reserves + self.loans + self.real_assets
                - self.customer_deposits - self.debt - self.reserve_liabilities - self.equity)


@dataclass
class Facility:
    lender: str
    borrower: str
    principal: int = 0
    monthly_interest_bp: int = 60
    monthly_amortization_bp: int = 500
    currency: str = "SCU"
    collateral: str | None = None
    missed: int = 0

    def due(self):
        def amount(rate):
            return (self.principal * rate + 9999) // 10000
        return amount(self.monthly_interest_bp), amount(self.monthly_amortization_bp)


def money(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Expected a positive integer number of SCU")


class Ledger:
    def __init__(self, *, record=False):
        self.period = 0
        self.events = [] if record else None
        self.account = {name: ("bank_b" if name.endswith("_b") else "bank_a")
                        for name in (*CLIENTS, FUND)}
        self.book = {
            "bank_a": Balance(reserves=6000, loans=14000, customer_deposits=12000,
                              debt=5000, equity=3000),
            "bank_b": Balance(reserves=5500, loans=14000, customer_deposits=8500,
                              debt=8000, equity=3000),
            AUTHORITY: Balance(loans=13000, reserve_liabilities=11500, equity=1500),
            FUND: Balance(deposits=3500, equity=3500),
        }
        self.facilities = {}
        # Settlement claims and advances are recorded by counterparty as well.
        self.reserves_due = {"bank_a": 6000, "bank_b": 5500}
        self.advances = {"bank_a": 5000, "bank_b": 8000}
        for name in CLIENTS:
            home = self.account[name]
            is_firm = name.startswith("firm")
            cash, debt, assets = (4700, 6000, 13500) if is_firm else (3800, 8000, 15500)
            self.book[name] = Balance(deposits=cash, debt=debt, real_assets=assets,
                                      equity=cash + assets - debt)
            self.facilities[home, name] = Facility(home, name, debt)
            self.facilities[FUND, name] = Facility(FUND, name, monthly_interest_bp=100)
        self.check()

    def snapshot(self):
        return {
            "period": self.period,
            "balances": {k: asdict(v) for k, v in self.book.items()},
            "contracts": [asdict(c) for c in self.facilities.values()],
            "accounts": self.account.copy(),
            "reserve_liabilities": self.reserves_due.copy(),
            "advances": self.advances.copy(),
        }

    def check(self):
        """Check independent bank, customer, contract and settlement records."""
        for name, b in self.book.items():
            if b.residual() or min(b.deposits, b.reserves, b.loans, b.real_assets,
                                   b.customer_deposits, b.debt, b.reserve_liabilities) < 0:
                raise ArithmeticError(f"Invalid balance sheet for {name}")
        loan_totals = dict.fromkeys((*BANKS, FUND), 0)
        debts = dict.fromkeys(CLIENTS, 0)
        for key, c in self.facilities.items():
            if (c.principal < 0 or key != (c.lender, c.borrower)
                    or c.currency != "SCU"):
                raise ArithmeticError("Inconsistent contract")
            loan_totals[c.lender] += c.principal
            debts[c.borrower] += c.principal
        if any(self.book[k].loans != amount for k, amount in loan_totals.items()):
            raise ArithmeticError("Unmatched loan asset")
        if any(self.book[k].debt != amount for k, amount in debts.items()):
            raise ArithmeticError("Unmatched borrower debt")
        for bank in BANKS:
            b = self.book[bank]
            deposits = sum(self.book[person].deposits for person, at in self.account.items() if at == bank)
            if (b.customer_deposits != deposits or b.reserves != self.reserves_due[bank]
                    or b.debt != self.advances[bank]):
                raise ArithmeticError(f"Unmatched funding or reserves at {bank}")
        cb = self.book[AUTHORITY]
        if cb.reserve_liabilities != sum(self.reserves_due.values()) or cb.loans != sum(self.advances.values()):
            raise ArithmeticError("Unmatched settlement authority balance")
        return max(abs(b.residual()) for b in self.book.values())

    def _event(self, kind, source, target, amount, status="posted"):
        residual = self.check()
        if self.events is not None:
            self.events.append(dict(period=self.period, event=kind, source=source, target=target,
                                    amount=amount, status=status, max_residual=residual))
        return status == "posted"

    def _route(self, payer, target_bank, amount):
        source = self.account[payer]
        if self.book[payer].deposits < amount:
            return "insufficient_deposit"
        if source != target_bank and self.book[source].reserves < amount:
            return "settlement_shortfall"
        return "posted"

    def _debit(self, payer, target_bank, amount):
        source = self.account[payer]
        self.book[payer].deposits -= amount
        self.book[source].customer_deposits -= amount
        if source != target_bank:
            self.book[source].reserves -= amount
            self.book[target_bank].reserves += amount
            self.reserves_due[source] -= amount
            self.reserves_due[target_bank] += amount

    def _credit(self, recipient, amount):
        self.book[recipient].deposits += amount
        self.book[self.account[recipient]].customer_deposits += amount

    def pay(self, payer, seller, amount, kind):
        """Consumption, wages, new capital goods or existing assets at book value."""
        money(amount)
        if payer == seller or kind not in {"consumption", "wages", "investment", "existing_asset"}:
            raise ValueError("Invalid payment")
        buyer, supplier = self.book[payer], self.book[seller]
        target = self.account[seller]
        status = self._route(payer, target, amount)
        if kind == "existing_asset" and supplier.real_assets < amount:
            status = "asset_unavailable"
        if status != "posted":
            return self._event(kind, payer, seller, amount, status)
        self._debit(payer, target, amount)
        self._credit(seller, amount)
        if kind in {"existing_asset", "investment"}:
            buyer.real_assets += amount
        else:
            buyer.equity -= amount
        if kind == "existing_asset":
            supplier.real_assets -= amount
        else:
            supplier.equity += amount
        return self._event(kind, payer, seller, amount)

    def draw(self, lender, borrower, amount):
        """A bank creates a matching deposit. The fund transfers existing money."""
        money(amount)
        a, b = self.book[lender], self.book[borrower]
        target = self.account[borrower]
        if lender not in (*BANKS, FUND) or borrower not in CLIENTS:
            raise ValueError("Invalid revolving facility")
        if lender == FUND:
            status = self._route(lender, target, amount)
            if status != "posted":
                return self._event("draw", lender, borrower, amount, status)
            self._debit(FUND, target, amount)
        elif lender != target:
            if a.reserves < amount:
                return self._event("draw", lender, borrower, amount, "settlement_shortfall")
            a.reserves -= amount
            self.reserves_due[lender] -= amount
            self.book[target].reserves += amount
            self.reserves_due[target] += amount
        c = self.facilities.setdefault((lender, borrower), Facility(lender, borrower))
        self._credit(borrower, amount)
        a.loans += amount
        b.debt += amount
        c.principal += amount
        return self._event("draw", lender, borrower, amount)

    def service(self, borrower, lender, amount, kind):
        money(amount)
        c = self.facilities[lender, borrower]
        if kind not in {"interest", "principal"} or (kind == "principal" and amount > c.principal):
            raise ValueError("Invalid payment type or excessive principal")
        target = self.account[FUND] if lender == FUND else lender
        status = self._route(borrower, target, amount)
        if status != "posted":
            return self._event(kind, borrower, lender, amount, status)
        self._debit(borrower, target, amount)
        if lender == FUND:
            self._credit(FUND, amount)
        if kind == "principal":
            c.principal -= amount
            self.book[lender].loans -= amount
            self.book[borrower].debt -= amount
        else:
            self.book[lender].equity += amount
            self.book[borrower].equity -= amount
        return self._event(kind, borrower, lender, amount)

    def discharge(self, lender, borrower, amount):
        money(amount)
        c = self.facilities[lender, borrower]
        if amount > c.principal:
            raise ValueError("Loss exceeds outstanding principal")
        c.principal -= amount
        self.book[lender].loans -= amount
        self.book[lender].equity -= amount
        self.book[borrower].debt -= amount
        self.book[borrower].equity += amount
        return self._event("discharge", lender, borrower, amount)
