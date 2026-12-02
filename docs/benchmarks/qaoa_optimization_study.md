# Moonlab QAOA optimization study

Requires NumPy, SciPy, and a source-matched Moonlab shared library. Build
Moonlab using the repository's build instructions, then run from its root
with the library directory explicitly selected (adjust `build` if needed):

```sh
MOONLAB_LIB_DIR="$PWD/build" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python3 benchmarks/qaoa_optimization_study.py --backend moonlab \
  --out benchmarks/results/qaoa_optimization_2026-09-09.json
```

The harness (`benchmarks/qaoa_optimization_study.py`, results archived in
qaoa_optimization_2026-09-09.json under benchmarks/results) evaluates weighted MaxCut
on three fixed weighted instances (8, 10, and 12 vertices), using Moonlab's
native CPU statevector backend at p=1 and p=2. The 10-vertex graph is a
bipartite control, not a hard-instance claim. Native gate decomposition is
checked against the independent NumPy reference, including full small-state
probability vectors. In `benchmarks/qaoa_optimization_study.py`, the selected
library path and hash, script hash, software versions, and requested thread
environment are recorded; a changed or incorrectly selected library fails
closed, while `--backend numpy` explicitly selects a reference-only study
instead (`benchmarks/qaoa_optimization_study.py`). Each
configuration uses three seeded Nelder–Mead starts and bounded objective
evaluations; the reported parameters are the best point actually observed.
Final held-out samples use a separate recorded deterministic RNG stream. Exact
enumeration is the oracle for these small graphs, with oracle preparation
timed separately. Uniform random and seeded greedy one-flip multistart
baselines evaluate graph edges directly; optimization, final-state evolution,
and shot sampling are timed independently. Optimization timing includes its
cost-vector preparation and simulation/binding overhead. Timings are measured
inside a warm process, not full application startup or deployment latency.

## Results: one fixed-seed local run

| Graph | Exact optimum | p=1 expected cut | p=2 expected cut |
| --- | ---: | ---: | ---: |
| Weighted cycle, 8 vertices | 12.30 | 10.29170 | 7.88683 |
| Weighted chord, 10 vertices | 18.57 | 10.05198 | 14.95691 |
| Weighted mesh, 12 vertices | 24.26 | 17.86527 | 17.86633 |

Both QAOA depths sampled an optimal cut on each instance in 5,000 shots.
Uniform random sampling also found an optimum in 5,000 draws, and 32-start
greedy local search found an optimum on every instance. Thus sampled-best
quality is saturated on this small suite: the QAOA results do not establish
an advantage. Greedy took milliseconds, while the native QAOA optimization
stages took roughly 0.08–0.77 seconds on this machine; exact timings are in the JSON.

Each depth uses up to 360 objective evaluations (three starts, at most 120
each). Greedy start counts, candidate-cut evaluations, shot counts, and stage
times are reported separately. These are explicit budgets, not equal-compute
budgets. The exact oracle is used for grading, not as an optimizer target or
as a precomputed lookup shortcut for the classical baselines.

The p=2 run uses independent cold starts; it is not warm-started from p=1.
The worse p=2 result on the 8-vertex instance is retained. A larger ansatz
does not guarantee that this bounded optimizer finds better parameters.
In `benchmarks/qaoa_optimization_study.py`, angles are recorded as
`[gamma_0, ..., gamma_(p-1), beta_0, ..., beta_(p-1)]`; vertex zero is the
least-significant bit of a reported bitstring. Unlike the earlier distributed
demonstration CLI, this study permits independent angles for each layer. Its
arbitrary graph instances and optimizer are currently executed locally, not
through a distributed optimization service.

The JSON (qaoa_optimization_2026-09-09.json, produced by
`benchmarks/qaoa_optimization_study.py`) records edges,
integer RNG stream seeds, expected and sampled cuts, sampling-mean standard
errors, exact-state optimum probabilities, approximation ratios, evaluation
and shot counts, bitstrings, and wall times. The optimum probabilities are
grading metrics; they are not used to select parameters. `communication` is
explicitly "notmeasured" (`benchmarks/qaoa_optimization_study.py`);
no circuit count is converted into bytes. This study did not reopen the earlier
paid GPU window or measure cross-host traffic. The earlier 28-qubit distributed
QAOA demonstration is documented separately in
`examples/distributed/DISTRIBUTED_QAOA.md`; its timings are not mixed into this
CPU study. No quantum-advantage, dominance, or distributed-timing claim is made.
