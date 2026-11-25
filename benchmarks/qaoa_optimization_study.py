#!/usr/bin/env python3
"""Reproducible, CPU-only dense-state QAOA MaxCut study (n <= 16).

This is deliberately a study harness, not a distributed benchmark: communication
is reported as ``notmeasured`` and no circuit-count proxy is used for bytes.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time

# Set limits before importing NumPy/BLAS so they are effective for this process.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize

GRAPHS = {
    "weighted_cycle8": (
        8,
        [
            (0, 1, 1.0),
            (1, 2, 1.7),
            (2, 3, 0.8),
            (3, 4, 2.2),
            (4, 5, 1.3),
            (5, 6, 2.0),
            (6, 7, 0.9),
            (7, 0, 1.6),
            (0, 4, 1.1),
            (2, 6, 1.4),
        ],
    ),
    "weighted_chord10": (
        10,
        [(i, (i + 1) % 10, 0.7 + 0.17 * (i % 6)) for i in range(10)]
        + [(0, 5, 1.9), (1, 6, 1.1), (2, 7, 1.6), (3, 8, 1.3), (4, 9, 2.1)],
    ),
    "weighted_mesh12": (
        12,
        [(i, i + 1, 0.8 + 0.11 * (i % 5)) for i in range(11)]
        + [(i, i + 4, 1.2 + 0.13 * (i % 4)) for i in range(8)]
        + [(0, 11, 1.8), (2, 9, 1.5), (1, 10, 0.95)],
    ),
}


def costs(n, edges):
    validate_instance(n, edges)
    b = np.arange(1 << n, dtype=np.uint64)
    c = np.zeros(1 << n)
    for u, v, w in edges:
        c += w * (((b >> u) ^ (b >> v)) & 1)
    return c


def cut_value(x, edges):
    return float(sum(w for u, v, w in edges if ((x >> u) ^ (x >> v)) & 1))


def validate_instance(n, edges):
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 16:
        raise ValueError("n must be integer in 1..16")
    if not edges:
        raise ValueError("graph must contain edges")
    seen = set()
    for u, v, w in edges:
        if not (
            not isinstance(u, bool)
            and not isinstance(v, bool)
            and isinstance(u, int)
            and isinstance(v, int)
            and 0 <= u < n
            and 0 <= v < n
            and u != v
        ):
            raise ValueError("invalid edge")
        key = tuple(sorted((u, v)))
        if key in seen:
            raise ValueError("duplicate edge")
        if not math.isfinite(w) or w <= 0:
            raise ValueError("weights must be positive finite")
        seen.add(key)
    if not math.isfinite(sum(w for _, _, w in edges)):
        raise ValueError("total graph weight overflows")


def load_moonlab():
    """Require an explicitly selected library; never silently use a system copy."""
    selected = os.environ.get("MOONLAB_LIB_PATH")
    directory = os.environ.get("MOONLAB_LIB_DIR")
    if not selected and not directory:
        raise ValueError("Moonlab backend requires MOONLAB_LIB_DIR or MOONLAB_LIB_PATH")
    bindings = Path(__file__).resolve().parents[1] / "bindings/python"
    if str(bindings) not in sys.path:
        sys.path.insert(0, str(bindings))
    from moonlab import core

    actual = Path(core._lib._name).resolve()
    if selected and actual != Path(selected).resolve():
        raise ValueError("loaded Moonlab library differs from MOONLAB_LIB_PATH")
    if directory and actual.parent != Path(directory).resolve():
        raise ValueError("loaded Moonlab library differs from MOONLAB_LIB_DIR")
    return core, actual


def evolve(n, edges, angles, backend="numpy"):
    validate_instance(n, edges)
    p = len(angles) // 2
    if p not in (1, 2) or len(angles) != 2 * p or not np.all(np.isfinite(angles)):
        raise ValueError("invalid QAOA angles")
    if backend == "moonlab":
        core, _ = load_moonlab()
        state = core.QuantumState(n)
        try:
            for q in range(n):
                state.h(q)
            for layer in range(p):
                for u, v, weight in edges:
                    state.cnot(u, v).rz(v, -float(angles[layer]) * weight).cnot(u, v)
                for q in range(n):
                    state.rx(q, 2 * float(angles[p + layer]))
            return state.get_statevector()
        finally:
            del state
    if backend != "numpy":
        raise ValueError("unknown execution backend")
    cst = costs(n, edges)
    a = np.ones(1 << n, dtype=np.complex128) / math.sqrt(1 << n)
    for layer in range(p):
        a *= np.exp(-1j * angles[layer] * cst)
        beta = angles[p + layer]
        co, si = math.cos(beta), -1j * math.sin(beta)
        for q in range(n):
            stride = 1 << q
            for base in range(0, len(a), 2 * stride):
                x, y = (
                    a[base : base + stride].copy(),
                    a[base + stride : base + 2 * stride].copy(),
                )
                a[base : base + stride], a[base + stride : base + 2 * stride] = (
                    co * x + si * y,
                    si * x + co * y,
                )
    return a


def exact_oracle(cst):
    cst = np.asarray(cst, dtype=float)
    if cst.ndim != 1 or not 0 < cst.size <= (1 << 16) or not np.isfinite(cst).all():
        raise ValueError("invalid oracle cost vector")
    m = float(cst.max())
    return m, np.flatnonzero(np.isclose(cst, m, rtol=0.0, atol=1e-12)).astype(
        int
    ).tolist()


def is_bipartite(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, _ in edges:
        adj[u].append(v)
        adj[v].append(u)
    color = {}
    for s in range(n):
        if s in color:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v in color and color[v] == color[u]:
                    return False
                if v not in color:
                    color[v] = 1 - color[u]
                    stack.append(v)
    return True


def greedy(n, edges, starts, rng):
    validate_instance(n, edges)
    if (
        isinstance(starts, bool)
        or not isinstance(starts, int)
        or not 1 <= starts <= 100_000
    ):
        raise ValueError("invalid greedy starts")
    best = -1.0
    bestx = 0
    flips = 0
    for _ in range(starts):
        x = int(rng.integers(1 << n))
        cur = cut_value(x, edges)
        changed = True
        while changed:
            changed = False
            for q in rng.permutation(n):
                y = x ^ (1 << int(q))
                flips += 1
                yv = cut_value(y, edges)
                if yv > cur + 1e-12:
                    x, cur, changed = y, yv, True
        if cur > best:
            best, bestx = float(cur), x
    return best, bestx, flips


def sample(a, n, edges, shots, rng):
    validate_instance(n, edges)
    if np.asarray(a).shape != (1 << n,):
        raise ValueError("statevector shape mismatch")
    if (
        isinstance(shots, bool)
        or not isinstance(shots, int)
        or shots <= 0
        or shots > 10_000_000
    ):
        raise ValueError("invalid shots")
    prob = np.abs(a) ** 2
    if not np.isfinite(prob).all() or abs(float(prob.sum()) - 1) > 1e-10:
        raise ValueError("invalid probability vector")
    draws = rng.choice(len(prob), size=shots, p=prob)
    vals = np.asarray([cut_value(int(x), edges) for x in draws])
    bi = int(draws[int(np.argmax(vals))])
    return {
        "shots": int(shots),
        "mean": float(vals.mean()),
        "mean_standard_error": float(vals.std(ddof=1) / math.sqrt(shots))
        if shots > 1
        else None,
        "best": float(vals.max()),
        "best_bitstring": format(bi, f"0{n}b"),
    }


class BudgetExhausted(RuntimeError):
    pass


def optimize(n, edges, p, starts, maxeval, seed, backend="numpy"):
    if (
        isinstance(p, bool)
        or not isinstance(p, int)
        or p not in (1, 2)
        or isinstance(starts, bool)
        or not isinstance(starts, int)
        or not 1 <= starts <= 16
        or isinstance(maxeval, bool)
        or not isinstance(maxeval, int)
        or not 1 <= maxeval <= 1000
        or isinstance(seed, bool)
        or not isinstance(seed, (int, np.integer))
        or not 0 <= seed < (1 << 64)
    ):
        raise ValueError("invalid optimizer configuration")
    t0 = time.perf_counter()
    cst = costs(n, edges)
    streams = np.random.SeedSequence(seed).spawn(starts)
    best = (-float("inf"), None)
    evaluations = 0
    for ss in streams:
        rng = np.random.default_rng(ss)
        x0 = rng.uniform(0, 2 * math.pi, 2 * p)
        history = []
        local_evaluations = 0

        def objective(x):
            nonlocal evaluations, best, local_evaluations
            if local_evaluations >= maxeval:
                raise BudgetExhausted("optimizer evaluation budget exhausted")
            prob = np.abs(evolve(n, edges, x, backend)) ** 2
            if not np.isfinite(prob).all() or abs(float(prob.sum()) - 1) > 1e-10:
                raise ValueError("invalid optimizer state")
            val = float(np.dot(prob, cst))
            if not math.isfinite(val):
                raise ValueError("invalid objective")
            evaluations += 1
            local_evaluations += 1
            history.append(val)
            if val > best[0]:
                best = (val, np.array(x, dtype=float).copy())
            return -val

        try:
            minimize(
                objective,
                x0,
                method="Nelder-Mead",
                options={
                    "maxfev": maxeval,
                    "maxiter": maxeval,
                    "xatol": 1e-7,
                    "fatol": 1e-9,
                },
            )
        except BudgetExhausted:
            pass
    return best[0], best[1], evaluations, time.perf_counter() - t0


def validate_reference(backend="numpy"):
    """Cross-check one matching instance against the checked-in NumPy reference."""
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "examples" / "distributed"))
    from distributed_qaoa_reference import graph, run as reference_run

    edges = graph(8)
    errors, probability_errors = [], []
    for layers in (1, 2):
        angles = np.array([0.7] * layers + [0.35] * layers)
        probabilities = np.abs(evolve(8, edges, angles, backend)) ** 2
        reference = reference_run(8, 0.7, 0.35, layers)
        errors.append(
            abs(float(np.dot(probabilities, costs(8, edges))) - reference["objective"])
        )
        probability_errors.append(
            float(np.max(np.abs(probabilities - reference["probabilities"])))
        )
    if max(errors) > 1e-10 or max(probability_errors) > 1e-11:
        raise AssertionError("QAOA/reference mismatch")
    return {
        "matching_graph": "examples/distributed/distributed_qaoa_reference.py:graph(8)",
        "max_abs_objective_error": max(errors),
        "max_abs_probability_error": max(probability_errors),
        "status": "pass",
    }


def run(args):
    backend = getattr(args, "backend", "moonlab")
    if backend not in ("moonlab", "numpy"):
        raise ValueError("unknown execution backend")
    engine = {"backend": backend, "execution": "local CPU", "distributed": False}
    if backend == "moonlab":
        _, library = load_moonlab()
        engine.update(
            library_path=str(library),
            library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        )
    for name, lower, upper in (
        ("seed", 0, (1 << 64) - 1),
        ("starts", 1, 16),
        ("maxeval", 1, 1000),
        ("shots", 1, 10_000_000),
        ("classical_shots", 1, 10_000_000),
        ("greedy_starts", 1, 100_000),
    ):
        value = getattr(args, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not lower <= value <= upper
        ):
            raise ValueError(f"invalid {name}")
    master = np.random.SeedSequence(args.seed)
    graph_ss = master.spawn(len(GRAPHS))
    result = {
        "study": "dense_state_qaoa_maxcut",
        "seed": args.seed,
        "requested_thread_environment": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        "max_n": 16,
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "source_script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        },
        "engine": engine,
        "communication": "notmeasured",
        "reference_check": validate_reference(backend),
        "graphs": [],
        "method": {
            "p": [1, 2],
            "starts": args.starts,
            "max_optimizer_evaluations_per_start": args.maxeval,
        },
    }
    for (name, (n, edges)), gss in zip(GRAPHS.items(), graph_ss):
        validate_instance(n, edges)
        oracle_t = time.perf_counter()
        cst = costs(n, edges)
        opt, sols = exact_oracle(cst)
        oracle_t = time.perf_counter() - oracle_t
        ss = gss.spawn(7)
        if not isinstance(args.classical_shots, int) or args.classical_shots <= 0:
            raise ValueError("invalid classical shots")
        t0 = time.perf_counter()
        uniform_rng = np.random.default_rng(int(ss[0].generate_state(1)[0]))
        ubits = uniform_rng.integers(1 << n, size=args.classical_shots)
        uvals = np.asarray([cut_value(int(x), edges) for x in ubits])
        ui = int(ubits[int(np.argmax(uvals))])
        uniform = float(uvals.mean())
        ct = time.perf_counter() - t0
        t0 = time.perf_counter()
        gr, gx, flips = greedy(
            n,
            edges,
            args.greedy_starts,
            np.random.default_rng(int(ss[1].generate_state(1)[0])),
        )
        gt = time.perf_counter() - t0
        row = {
            "name": name,
            "n": n,
            "edges": [list(e) for e in edges],
            "graph_properties": {
                "bipartite": is_bipartite(n, edges),
                "control_note": "weighted_chord10 is a bipartite control instance; no hardness claim"
                if name == "weighted_chord10"
                else "descriptive metadata only",
            },
            "exact_opt": opt,
            "exact_solutions": sols,
            "rng_stream_seeds": {
                "uniform": int(ss[0].generate_state(1)[0]),
                "greedy": int(ss[1].generate_state(1)[0]),
                "sampling_p1": int(ss[2].generate_state(1)[0]),
                "sampling_p2": int(ss[3].generate_state(1)[0]),
                "optimizer_p1": int(ss[4].generate_state(1)[0]),
                "optimizer_p2": int(ss[5].generate_state(1)[0]),
            },
            "oracle_walltime_s": oracle_t,
            "classical": {
                "uniform_random_mean": uniform,
                "uniform_mean_standard_error": float(
                    uvals.std(ddof=1) / math.sqrt(args.classical_shots)
                )
                if args.classical_shots > 1
                else None,
                "uniform_optimum_probability": len(sols) / (1 << n),
                "uniform_random_best": float(uvals.max()),
                "uniform_best_bitstring": format(ui, f"0{n}b"),
                "uniform_shots": args.classical_shots,
                "uniform_mean_approximation_ratio": uniform / opt,
                "uniform_best_approximation_ratio": float(uvals.max() / opt),
                "greedy_multistart": gr,
                "greedy_starts": args.greedy_starts,
                "greedy_flip_attempts": flips,
                "greedy_candidate_cut_evaluations": flips + args.greedy_starts,
                "greedy_approximation_ratio": gr / opt,
                "greedy_bitstring": format(gx, f"0{n}b"),
                "walltime_s": ct + gt,
                "uniform_walltime_s": ct,
                "greedy_walltime_s": gt,
            },
        }
        row["qaoa"] = {}
        for p in (1, 2):
            val, ang, ne, ot = optimize(
                n,
                edges,
                p,
                args.starts,
                args.maxeval,
                int(ss[3 + p].generate_state(1)[0]),
                backend,
            )
            ev_t = time.perf_counter()
            final_state = evolve(n, edges, ang, backend)
            ev_t = time.perf_counter() - ev_t
            st = time.perf_counter()
            samp = sample(
                final_state,
                n,
                edges,
                args.shots,
                np.random.default_rng(int(ss[1 + p].generate_state(1)[0])),
            )
            st = time.perf_counter() - st
            samp["mean_approximation_ratio"] = samp["mean"] / opt
            samp["best_approximation_ratio"] = samp["best"] / opt
            row["qaoa"][f"p{p}"] = {
                "angles": ang.tolist(),
                "expected_cut": val,
                "optimum_probability": float((np.abs(final_state) ** 2)[sols].sum()),
                "approximation_ratio": val / opt,
                "optimizer_objective_evaluations": ne,
                "optimizer_walltime_s": ot,
                "selection": "best_seen",
                "final_state_evolution_walltime_s": ev_t,
                "sampling": samp,
                "sampling_walltime_s": st,
            }
        result["graphs"].append(row)
    if (
        backend == "moonlab"
        and hashlib.sha256(library.read_bytes()).hexdigest() != engine["library_sha256"]
    ):
        raise RuntimeError("Moonlab library changed during the study")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=("moonlab", "numpy"), default="moonlab")
    ap.add_argument("--seed", type=int, default=20260909)
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--maxeval", type=int, default=120)
    ap.add_argument("--shots", type=int, default=5000)
    ap.add_argument("--classical-shots", type=int, default=5000)
    ap.add_argument("--greedy-starts", type=int, default=32)
    a = ap.parse_args()
    if not (
        1 <= a.starts <= 16
        and 1 <= a.maxeval <= 1000
        and 1 <= a.shots <= 10_000_000
        and 1 <= a.classical_shots <= 10_000_000
        and 1 <= a.greedy_starts <= 100_000
    ):
        ap.error("bounded starts/evaluations/shots required")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(run(a), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
