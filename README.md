# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/anisakansa/nonogram-solver-01-r3-angle/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/anisakansa/nonogram-solver-01-r3-angle/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver for the [make.fun bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202): one program answers 10 puzzles per set.

## Approach

Iterated loopy belief propagation (BP) with exact HMM line factors, batched
decimation, and snapshot repair — a different angle from exact-search solvers
(DP line solving + probing + DFS), which stall at 600k on the 60–70 puzzles
because line propagation alone leaves ~99.9% of cells unknown.

- Each row/column clue is an HMM factor; weighted forward–backward gives exact
  per-cell marginals under the incoming messages.
- Messages are updated Gauss–Seidel style with damping; beliefs combine row and
  column evidence globally and reach ~97% accuracy, ~99% on the most confident
  cells.
- The most confident cells are fixed in batches, line propagation cascades, and
  on contradiction the solver rewinds to the failing line's least-confident
  decimated cell and flips it (snapshot repair).
- Three attempts per hard puzzle (cheap / small-batch / well-converged BP) share
  one deterministic work budget (BP iterations × cells), so the run always
  finishes inside the wall with every instance answered in valid format.
- Fully deterministic: no wall-clock, no randomness; all budgets are work counters.
