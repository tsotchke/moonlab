import json, hashlib, re, unittest
from pathlib import Path

ROOT=Path(__file__).parents[2]
PRODUCERS={
    "fuzz":"scripts/run_fuzz.sh",
    "annealing":"scripts/run_quantum_annealing_gate.sh",
    "seeded_local":"scripts/run_seeded_shots_local_gate.sh",
    "seeded_mesh":"scripts/run_seeded_shots_mesh_gate.sh",
    "eshkol":"scripts/run_eshkol_v140_compat_gate.sh",
}
class RuntimeArtifactProducerTests(unittest.TestCase):
    def test_each_producer_emits_bindable_artifact_fields(self):
        for name,rel in PRODUCERS.items():
            text=(ROOT/rel).read_text(encoding="utf-8")
            self.assertTrue("artifact_path" in text or '"artifacts"' in text,name)
            self.assertIn("sha256",text,name)
    def test_fuzz_bundle_algorithm_is_present(self):
        text=(ROOT/"scripts/run_fuzz.sh").read_text(encoding="utf-8")
        self.assertIn("build-fuzz/corpus.bundle",text)
        self.assertIn("to_bytes(8,\"big\")",text)
    def test_annealing_dependency_and_artifact_selection_are_fail_closed(self):
        text=(ROOT/"scripts/run_quantum_annealing_gate.sh").read_text(encoding="utf-8")
        self.assertIn("import pytest, numpy",text)
        self.assertIn("bindings/python[dev]",text)
        self.assertIn("expected exactly one regular versioned Moonlab shared library",text)
        self.assertIn("bindings/javascript/packages/core/dist/moonlab.wasm",text)
        self.assertIn("canonical published WASM binding artifact is missing",text)
    def test_no_tempfile_in_producer_changes(self):
        for rel in PRODUCERS.values():
            self.assertNotRegex((ROOT/rel).read_text(encoding="utf-8"),r"tempfile|mktemp")
if __name__=="__main__": unittest.main()
