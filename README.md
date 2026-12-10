# Knapsack Blitz — Core Reduction + Packed DP

[![make.fun](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![entry](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/GeMseN-Test/knapsack-blitz-rebuild2-20261210.svg)](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/GeMseN-Test/knapsack-blitz-rebuild2-20261210/rank.svg)](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/GeMseN-Test/knapsack-blitz-rebuild2-20261210/reward.svg)](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack batch solver for the make.fun bounty
[0/1 Knapsack Blitz: Fastest Solver Wins](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313).

`main.py` (Python 3.13, standard library only) reads the batch from
`/input/<id>.in` and writes one answer per case to `/output/<id>.out`.

Method, chosen per case:

- All usable items fit: answer is their total value, summed in C.
- Core reduction: items ordered by value density are fixed in or out
  by exact fractional-bound tests against a greedy incumbent; the
  remaining core is usually a handful of items.
- The core (or a small case directly) is solved by branch and bound
  with a fractional bound, meet in the middle, a DP over values, or
  a DP over capacities packed into one big integer (SWAR fields with
  a guard bit per field, elementwise maximum in a few whole-integer
  operations), whichever fits the case bounds.
- Very large item counts with a tiny capacity are pruned per weight
  before solving.

Every path is exact; branch and bound runs under a node budget with
a guaranteed-cost method behind it.
