# Moonlab QAOA optimization study

This Quantum Approximate Optimization Algorithm (QAOA) study requires NumPy, SciPy, and a source-matched Moonlab shared library. Build Moonlab using the repository build instructions, then run from the repository root with the library directory selected explicitly (adjusting `build` if needed):

```sh
MOONLAB_LIB_DIR="$PWD/build" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python3 benchmarks/qaoa_optimization_study.py --backend moonlab \
  --out benchmarks/results/qaoa_optimization_2026-09-09.json
```

The harness (`benchmarks/qaoa_optimization_study.py`, with results archived in `benchmarks/results/qaoa_optimization_2026-09-09.json`) evaluates weighted MaxCut on three fixed weighted instances (8, 10, and 12 vertices) using Moonlab's native CPU statevector backend at `p = 1` and `p = 2`. The 10-vertex graph serves as a bipartite control instance. Native gate decomposition is verified against an independent NumPy reference, including full small-state probability vectors. The harness records the selected library path and hash, script hash, software versions, and requested thread environment; a modified or mismatched library fails closed, while `--backend numpy` explicitly selects a reference-only run. Each configuration runs three seeded Nelder–Mead starts with bounded objective evaluations, reporting the best observed parameters. Final held-out samples draw from a separate recorded deterministic RNG stream. Exact enumeration serves as the oracle for these small graphs, with oracle preparation timed separately. Uniform random and seeded greedy one-flip multistart baselines evaluate graph edges directly, while optimization, final-state evolution, and shot sampling are timed independently. Optimization timing includes cost-vector preparation and simulation or binding overhead. All timings are measured inside a warm process and exclude full application startup and deployment latency.

## Fixed-seed local results

| Graph | Exact optimum | p=1 expected cut | p=2 expected cut |
| --- | ---: | ---: | ---: |
| Weighted cycle, 8 vertices | 12.30 | 10.29170 | 7.88683 |
| Weighted chord, 10 vertices | 18.57 | 10.05198 | 14.95691 |
| Weighted mesh, 12 vertices | 24.26 | 17.86527 | 17.86633 |

Both QAOA depths sampled an optimal cut on each instance in 5,000 shots. Uniform random sampling also found an optimum in 5,000 draws, and 32-start greedy local search found an optimum on every instance. Because sampled-best quality is saturated on this small suite, the QAOA results do not establish a quantum advantage. Greedy search completed in milliseconds, whereas the native QAOA optimization stages required roughly 0.08–0.77 seconds on the test machine; exact timings are recorded in the JSON archive.

Each depth uses up to 360 objective evaluations (three starts of at most 120 evaluations each). Greedy start counts, candidate-cut evaluations, shot counts, and stage times are reported separately as explicit evaluation budgets rather than equal-compute budgets. The exact oracle is used solely for grading and is excluded from optimizer targets and classical baseline lookups.

The `p = 2` run uses independent cold starts without warm-starting from `p = 1`. The lower `p = 2` expected cut on the 8-vertex instance is retained because a deeper ansatz does not guarantee that a bounded optimizer finds better parameters. In `benchmarks/qaoa_optimization_study.py`, angles are recorded as `[gamma_0, ..., gamma_(p-1), beta_0, ..., beta_(p-1)]`, and vertex zero corresponds to the least-significant bit of a reported bitstring. Unlike the earlier distributed demonstration CLI, this study allows independent angles per layer and executes arbitrary graph instances and optimization locally without a distributed optimization service.

The JSON archive (`benchmarks/results/qaoa_optimization_2026-09-09.json`, produced by `benchmarks/qaoa_optimization_study.py`) records graph edges, integer RNG stream seeds, expected and sampled cuts, sampling-mean standard errors, exact-state optimum probabilities, approximation ratios, evaluation and shot counts, bitstrings, and wall times. Optimum probabilities serve solely as grading metrics and are excluded from parameter selection. The `communication` field is explicitly set to `"notmeasured"` (`benchmarks/qaoa_optimization_study.py`), and circuit counts are not converted into byte volumes. This study did not reopen the earlier paid GPU window or measure cross-host traffic. The earlier 28-qubit distributed QAOA demonstration is documented separately in `examples/distributed/DISTRIBUTED_QAOA.md`, and its timings are kept separate from this CPU study. No quantum-advantage, dominance, or distributed-timing claim is made.
