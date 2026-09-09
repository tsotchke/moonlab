import pathlib, sys
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "examples" / "distributed"))
from distributed_qaoa_reference import analytic_p1_expectation, graph, is_triangle_free, run

class TestDistributedQaoaReference(unittest.TestCase):
  def test_uniform_zero_angles_and_normalization(self):
    for gamma, beta in ((0.0, 0.0), (0.0, 0.35), (0.7, 0.0)):
      r = run(8, gamma, beta, 1)
      self.assertAlmostEqual(r["norm"], 1.0, places=12)
      self.assertAlmostEqual(r["objective"], r["uniform_half_weight"], places=12)

  def test_objective_bounds_and_layer_regression(self):
    one = run(8, 0.7, 0.35, 1)
    two = run(8, 0.7, 0.35, 2)
    total = sum(w for _, _, w in graph(8))
    for r in (one, two):
        self.assertAlmostEqual(r["norm"], 1.0, places=12)
        self.assertGreaterEqual(r["objective"], 0.0)
        self.assertLessEqual(r["objective"], total + 1e-12)
    self.assertGreater(abs(one["objective"] - two["objective"]), 1e-6)

  def test_altered_cost_sign_is_a_real_control(self):
    positive = run(8, 0.7, 0.35, 1)
    negative = run(8, -0.7, 0.35, 1)
    self.assertGreater(abs(positive["objective"] - negative["objective"]), 1e-6)

  def test_analytic_p1_matches_dense_reference(self):
    for n in (8, 10, 12):
      self.assertTrue(is_triangle_free(n))
      for gamma, beta in ((0.0, 0.0), (0.7, 0.35), (0.4, np.pi/8)):
        self.assertAlmostEqual(analytic_p1_expectation(n, gamma, beta),
                               run(n, gamma, beta, 1)["objective"], places=10)

  def test_n28_graph_is_triangle_free_and_nonbipartite(self):
    self.assertTrue(is_triangle_free(28))
    adj = [set() for _ in range(28)]
    for u, v, _ in graph(28): adj[u].add(v); adj[v].add(u)
    colors = [-1] * 28
    conflict = False
    for start in range(28):
      if colors[start] >= 0: continue
      colors[start] = 0; stack = [start]
      while stack:
        u = stack.pop()
        for v in adj[u]:
          if colors[v] < 0: colors[v] = 1 - colors[u]; stack.append(v)
          elif colors[v] == colors[u]: conflict = True
    self.assertTrue(conflict, "n=28 graph unexpectedly bipartite")

if __name__ == "__main__":
    unittest.main()
