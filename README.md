# nonogram-solver-20261202

[![make.fun](https://img.shields.io/badge/make.fun-bounty-7c3aed)](https://make.fun)
[![competition](https://img.shields.io/badge/competition-nonogram--solver--01--run--20261202-2563eb)](https://make.fun)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A nonogram solver for the make.fun bounty
`nonogram-solver-01-run-20261202` ($150 total, 1st $30).

`main.ts` (Node 22, TypeScript erasable syntax only) answers a whole set of
10 instances in one run: it reads `/input/<id>/puzzle.txt` for `i001`..`i010`
and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per
row). One run, 60 s wall for all 10 puzzles, 1 CPU, 512 MB, no network, and
fully deterministic — two runs are byte-identical, because the search budget
is counted in work (nodes and placements), never by the wall clock.

## How it solves

- **Exact per-line solving** via dynamic programming over block placements
  (forward/backward tables), propagating forced cells across rows and
  columns to a fixpoint.
- **Belief propagation**: a damped (0.5) message-passing pass over the
  row/column factors estimates each cell's fill probability, used to score
  candidate placements.
- **Backtracking search**: branch on the most-constrained line (fewest
  placements), try its placements in belief-score order (exact enumeration
  when a line has at most 48 placements, otherwise a beam search), recurse
  with propagation. A cell-level fallback runs only on small puzzles.
- **Deterministic budgets** (per puzzle: 100 line nodes, 2,000 placements;
  global: 400 line nodes, 15,000 placements) keep the whole set inside the
  60 s wall. Puzzles the search cannot finish get a best-effort fill from
  the belief-propagation estimates, so every instance is still answered in
  the stated format.

## Run it

```sh
node main.ts
```

with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` set (they default to
`/input` and `/output`). No dependencies, no install step.

## Verified results

Graded locally with the kit (`grade-local`, process driver, two executions):

| Set | Score | Solved | Wall (slowest) |
| --- | --- | --- | --- |
| Practice (drand round 34439915) | 500,000 | 5/10 — i001, i002, i003, i004, i006 | 14.7 s |
| Extra set 1 (drand quicknet round 6693305) | 500,000 | 5/10 | 15.8 s |
| Extra set 2 (drand quicknet round 6693304) | 500,000 | 5/10 | 17.9 s |

The 60–70-cell instances (and some 40–50 ones) resist this search within
budget; the small and mid-size instances solve exactly. Reproduced the
grader locally as uid 65534 in a scratch dir: exit 0, outputs correct,
two runs byte-identical, output files mode 0644, directories 0755.

## License

MIT — see [LICENSE](LICENSE).
