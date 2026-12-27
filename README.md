# Proven shortest by four folded pattern readings

Exact solver for the 4x4 sliding 15-puzzle: for each board in the input
file it writes the fewest single-tile slides to the solved board.

Two disjoint additive pattern-database partitions of the 15 tiles into
three groups of five, each also read through the board transpose, give
four admissible heuristic readings. A reading's bound is the Manhattan
distance plus twice the sum of per-group residuals, where a group's
residual is (pattern-database value - Manhattan distance of that
group's tiles) / 2, capped at 3. The pattern database of a group is the
exact abstract distance in which moving a pattern tile costs 1 and
moving the blank through a non-pattern tile costs 0, so the uncapped
sum is the standard additive disjoint pattern-database bound and the
cap only lowers it. The maximum of the four readings is admissible and
consistent.

Iterative-deepening A* with a transposition table proves each optimum:
the bound starts at the heuristic value and rises to the smallest
exceeded f-value until a solution is reached, so no shorter solution
can exist.

`tables.txt` holds the six residual tables as base64 text (lzma
compressed, values packed two bits each), indexed by the packed
positions of a group's five tiles and the blank's rank among the
remaining cells.

[![make.fun · u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/junod1908/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/junod1908/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
