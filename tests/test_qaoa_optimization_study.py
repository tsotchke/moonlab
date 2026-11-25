import pathlib
import sys
import unittest
import argparse
import os
import numpy as np
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "benchmarks"))
from qaoa_optimization_study import (
    costs,
    cut_value,
    exact_oracle,
    evolve,
    sample,
    validate_reference,
    greedy,
    optimize,
    run,
)


class TestQaoaOptimizationStudy(unittest.TestCase):
    def test_native_backend_requires_explicit_library(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "MOONLAB_LIB"):
                evolve(2, [(0, 1, 1)], [0.4, 0.2], backend="moonlab")
        with self.assertRaises(ValueError):
            evolve(2, [(0, 1, 1)], [0.4, 0.2], backend="unknown")

    def test_reference_and_state_invariants(self):
        self.assertEqual(validate_reference()["status"], "pass")
        edges = [(0, 1, 2.0), (1, 2, 1.5), (2, 0, 0.75)]
        c = costs(3, edges)
        a = evolve(3, edges, [0.4, 0.2])
        self.assertAlmostEqual(float(np.vdot(a, a).real), 1.0, places=12)
        self.assertGreaterEqual(float(np.dot(abs(a) ** 2, c)), 0)
        self.assertLessEqual(float(np.dot(abs(a) ** 2, c)), float(c.max()) + 1e-12)

    def test_exact_oracle_known_triangle(self):
        value, solutions = exact_oracle(costs(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)]))
        self.assertEqual(value, 2.0)
        self.assertEqual(len(solutions), 6)
        value, _, flips = greedy(
            3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)], 8, np.random.default_rng(3)
        )
        self.assertEqual(value, 2.0)
        self.assertGreater(flips, 0)

    def test_sampler_api_and_shot_count(self):
        a = np.ones(4, dtype=complex) / 2
        result = sample(a, 2, [(0, 1, 3)], 101, np.random.default_rng(7))
        self.assertEqual(result["shots"], 101)
        self.assertLessEqual(result["mean"], 3.0)
        self.assertEqual(len(result["best_bitstring"]), 2)

    def test_invalid_instance_rejected(self):
        with self.assertRaises(ValueError):
            costs(17, [])
        with self.assertRaises(ValueError):
            evolve(2, [(0, 1, 0)], [0.1, 0.2])
        with self.assertRaises(ValueError):
            sample(np.ones(2), 1, [(0, 0, 1)], 2, np.random.default_rng(1))

    def test_budget_returns_evaluated_best_and_replay_streams(self):
        value, angles, evaluations, _ = optimize(
            3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)], 1, 2, 1, 9
        )
        self.assertIsNotNone(angles)
        self.assertEqual(evaluations, 2)
        self.assertGreaterEqual(value, 0)
        self.assertAlmostEqual(
            value,
            float(
                np.dot(
                    abs(evolve(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)], angles)) ** 2,
                    costs(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)]),
                )
            ),
            places=12,
        )
        args = argparse.Namespace(
            backend="numpy",
            seed=19,
            starts=1,
            maxeval=2,
            shots=8,
            classical_shots=8,
            greedy_starts=2,
        )
        a, b = run(args), run(args)
        for ga, gb in zip(a["graphs"], b["graphs"]):
            self.assertEqual(ga["rng_stream_seeds"], gb["rng_stream_seeds"])
            for k in ga["classical"]:
                if "walltime" not in k:
                    self.assertEqual(ga["classical"][k], gb["classical"][k])
            for p in ("p1", "p2"):
                self.assertEqual(ga["qaoa"][p]["sampling"], gb["qaoa"][p]["sampling"])
                state = evolve(ga["n"], ga["edges"], ga["qaoa"][p]["angles"])
                replay = sample(
                    state,
                    ga["n"],
                    ga["edges"],
                    args.shots,
                    np.random.default_rng(ga["rng_stream_seeds"]["sampling_" + p]),
                )
                for key, result in replay.items():
                    self.assertEqual(result, ga["qaoa"][p]["sampling"][key])
                self.assertAlmostEqual(
                    cut_value(int(replay["best_bitstring"], 2), ga["edges"]),
                    replay["best"],
                )
            draws = np.random.default_rng(ga["rng_stream_seeds"]["uniform"]).integers(
                1 << ga["n"], size=args.classical_shots
            )
            vals = np.array([cut_value(int(x), ga["edges"]) for x in draws])
            self.assertEqual(float(vals.mean()), ga["classical"]["uniform_random_mean"])
            self.assertEqual(float(vals.max()), ga["classical"]["uniform_random_best"])
            replay_greedy = greedy(
                ga["n"],
                ga["edges"],
                args.greedy_starts,
                np.random.default_rng(ga["rng_stream_seeds"]["greedy"]),
            )
            self.assertEqual(replay_greedy[0], ga["classical"]["greedy_multistart"])
            self.assertEqual(replay_greedy[2], ga["classical"]["greedy_flip_attempts"])

    def test_unexpected_optimizer_errors_propagate(self):
        with mock.patch(
            "qaoa_optimization_study.minimize",
            side_effect=RuntimeError("unexpected backend failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "unexpected backend"):
                optimize(2, [(0, 1, 1)], 1, 1, 3, 9)

    def test_api_validation_and_no_classical_oracle_shortcut(self):
        edges = [(0, 1, 1)]
        with self.assertRaises(ValueError):
            sample(np.ones(4) / 2, 2, edges, True, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            sample(np.ones(2) / np.sqrt(2), 2, edges, 2, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            optimize(2, edges, True, 1, 3, 9)
        with self.assertRaises(ValueError):
            greedy(2, edges, 0, np.random.default_rng(1))
        with mock.patch(
            "qaoa_optimization_study.costs",
            side_effect=AssertionError("oracle lookup forbidden"),
        ):
            self.assertEqual(greedy(2, edges, 4, np.random.default_rng(1))[0], 1)


if __name__ == "__main__":
    unittest.main()
