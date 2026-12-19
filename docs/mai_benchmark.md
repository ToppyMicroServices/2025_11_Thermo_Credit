# Synthetic credit creation and guidance

This reproducible experiment asks whether lending corridors can improve a
chosen set of outcomes in a small two-bank economy. The reference run gave
the highest mean score to unrestricted lending. The richer learned rule scored
above the fixed rule in that setting but below it under combined stress.
These results depend on the response equations and weights. They provide
no evidence for an actual lending policy.

## Reproduce

Use the repository's Python environment and pinned dependencies. From the
repository root, run the following commands.

```sh
python -m pytest -q tests/test_mai_ledger.py tests/test_mai_benchmark.py
python scripts/mai_experiment.py --output build/mai
python scripts/mai_experiment.py --output build/mai-all --full
python scripts/mai_experiment.py --output build/replay --replay ridge_rich --scenario joint --seed 1001
```

[The example files](../examples/mai) include the protocol, fitted weights,
all 768 path summaries, 48 condition means, paired contrasts and the first
held-out trajectory for every condition. The full command saves all 18,432
monthly rows. Replay adds every attempted posting, opening and closing books,
facilities, assumed use evidence, available observations and shock realizations.
It regenerates the weights from training data, never from the evaluation set.
All inputs are synthetic. No third-party API or personal data is required.

## Accounting and behavior

The [ledger](../lib/mai_ledger.py) uses integer synthetic currency units (SCU).
Bank A and bank B each start with 14,000 SCU of loans to one household sector
and one producing sector. Deposits total 20,500, including a fund's 3,500.
The settlement authority has 13,000 in advances, 11,500 in reserve liabilities
and 1,500 in equity. Equity is book net worth. Every customer deposit,
loan, reserve and advance is reconciled to its counterparty after each event.

Bank loans create deposits. Fund loans transfer existing deposits. Interbank
payments use reserves. A shortfall rejects the entire payment. No automatic
overdraft is available. Revolving loans carry monthly interest of 60 basis
points at banks and 100 at the fund. Each month, interest and then 5% of
outstanding principal fall due, rounded up separately. Missed interest
lapses. Principal stays outstanding until paid or discharged. Two consecutive
misses trigger 20% forgiveness, rounded up, charged against lender equity.
There are no prior provisions. Negative equity, settlement failure and missed
service are recorded separately.

The [transition](../lib/mai_benchmark.py) collects debt service, evaluates
credit requests, settles spending and pays wages and ordinary consumption.
The first borrower rotates between the forward and reverse order. Demand
responds to indebtedness, business conditions, a property price proxy and
anticipated rationing. Banks consider expected margin and prior missed service.
A corridor moves the planned offer partway toward a sectoral interval for
monthly bank principal growth. Bounds allow for scheduled principal actually
paid. Each draw is capped by demand, a 14% capital floor and liquidity for
a possible outgoing payment plus a 10% deposit buffer. Realized growth can lie
outside the corridor. Buffer and capital breaches can still follow losses
and outflows.

Use records distinguish consumption, new capacity, existing assets transferred
at book value, refinancing and unclassified amounts. A payment that cannot
settle contributes no realized use. Unclassified amounts are not evidence of
investment. Final sales include ordinary and loan-financed consumption and
new capital only. Real output divides these sales by a simulated output
price index. The separate property index influences demand without marking
assets to market. Neither series is an observed GDP or asset-price measure.

## Information boundary and fitting

Every policy sees the same initial reports and monthly stochastic path for
a given seed. The controller receives only a frozen observation dated two
months earlier, using the opening values until publication. Real output,
prices, missed-service shares and bank credit contain measurement noise.
Decisions are held for three months. The alternate delayed behavior adds
three more months before a proposal takes effect.

The [controllers](../lib/mai_guidance.py) include no guidance, a fixed tilt
and a transparent threshold rule. The latter cools credit for weak capital,
low reserves, high misses or high prices. Otherwise it expands when output
is low and chooses a sectoral tilt or neutral corridor in other periods.
The four possible household and firm growth centers in monthly basis points
are neutral (0, 0), tilt (−160, 140), cool (−300, −120) and expand (90, 240).
Half-width is 50 basis points. The permitted instrument never changes rates
or assigns loan amounts.

The learned comparator is a linear contextual bandit. A separate ridge
regression for each action predicts the mean score over its three-month
block. Training uses 576 randomized blocks on 72 reference paths, seeds
0–71. The action stream uses seed 20000 plus the path seed. The ridge penalty
is 2 with an unpenalized intercept. There is one fit per action and observation
set, with no hyperparameter search. The policy selects the highest predicted
score and cannot choose unrestricted lending. This limitation matters when
comparing it with the no-guidance benchmark.

All fitted variants share noisy output, price, missed-service share and bank
credit. The ratios model adds capital and reserve ratios. Dispersion uses
normalized two-sector Shannon entropy and its product with relative credit
stock. This synthetic analogue loses the direction of borrower concentration.
The richer model adds the ratios, household share, property index and entropy.
The representations use the same samples and fitting budget. Their feature
counts differ. No model uses the empirical Japanese series or its future values.

## Results on reserved shocks

The 16 test seeds 1001–1016 are paired across policies within each scenario.
The table gives monthly averages for output, price and share of facilities
missing a payment. Equity columns give mean cumulative changes at month 24
in SCU. Fund equity is unchanged in this reference scenario.

| Policy | Output | Price | Missed | Households | Firms | Banks | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 2716.6 | 1.018 | 2.15% | −9309 | 16889 | 3905 | 0.997 |
| Fixed | 2582.0 | 1.000 | 4.95% | −4504 | 12560 | 2400 | 0.918 |
| Adaptive | 2576.3 | 1.000 | 4.95% | −5094 | 12501 | 1693 | 0.914 |
| Ridge, ratios | 2683.5 | 1.014 | 3.5% | −7155 | 15807 | 2674 | 0.971 |
| Ridge, dispersion | 2681.9 | 1.013 | 3.8% | −6965 | 15762 | 2515 | 0.967 |
| Ridge, rich | 2684.1 | 1.014 | 3.5% | −7169 | 15827 | 2671 | 0.971 |

The score rewards output divided by 2600, subtracts 0.65 times the absolute
price gap from one, 1.1 times the missed share, 0.4 times failed non-service
transfers divided by eight and 0.6 times the fraction of banks below the
capital floor. The scale factor eight is fixed. The score omits distributional
weights. In particular, the highest reference score coincides with the
largest reduction in household equity. It is not a welfare ranking.

| Assumption | None | Fixed | Adaptive | Ratios | Dispersion | Rich |
|---|---:|---:|---:|---:|---:|---:|
| Reference | .997 | .918 | .914 | .971 | .967 | .971 |
| Delayed response | .997 | .931 | .937 | .978 | .979 | .979 |
| Weak compliance | .997 | .992 | .992 | 1.002 | 1.000 | 1.000 |
| Funding substitution | 1.023 | .970 | .982 | 1.020 | 1.016 | 1.018 |
| Stronger collateral response | .975 | .885 | .885 | .939 | .936 | .938 |
| Misspecified responses | 1.000 | .925 | .928 | .948 | .945 | .948 |
| Settlement stress | .535 | .303 | .323 | .472 | .474 | .474 |
| Joint stress | .701 | .699 | .669 | .633 | .630 | .634 |

The rich rule proposed expansion for 23.25 of 24 months on average in the
reference case. Its mean paired difference against no guidance was −0.026
with a descriptive 95% bootstrap interval of [−0.042, −0.013]. Under weak
compliance the difference was about +0.003. The [paired results](../examples/mai/paired.csv)
resample complete matched paths 2,000 times with seed 334. Intervals capture
variation across simulated shocks, with no multiple-comparison adjustment,
parameter uncertainty or external validation. All recorded ledger residuals
were zero. Misses and capital breaches still occurred.

The results do not justify adopting the learned controller or a compressed
state for policy. Retain the simple comparisons. Next steps include calibrating
behavior on separate data, examining alternative objectives and adding an
outside option to the learned policy in a new evaluation. The dashboard,
MCP scenario interface and empirical measurement pipeline are unchanged.
