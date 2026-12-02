# End-to-end research workflow across bindings

This single-thread workflow applies one physics problem across every
Moonlab language binding. Each stage uses the binding suited to its task,
while the shared C library underneath produces consistent numerical
results.

The target problem is to characterize the antiferromagnetic Heisenberg
chain ground state on N qubits and then run a noisy device-emulator
verification of the prepared state.

## Stages

1. **DMRG ground-state energy (Python):** compute the ground-state
   energy at increasing N.
2. **Two-site TDVP imaginary-time (Rust):** prepare and retain the MPS
   ground state handle.
3. **CA-MPS variational-D (JS in a browser or Node):** run the
   Clifford-assisted alternative when the state has substantial
   Clifford structure.
4. **Topology Chern-marker validation (Python):** evaluate a
   topological invariant on a related Qi-Wu-Zhang (QWZ) model as a
   verification check.
5. **Vendor-noise pre-flight (Python via the scheduler binding):**
   execute a small portion of the circuit through the IBM Falcon
   stochastic-noise emulator to estimate behavior on hardware.
6. **Control-plane submission (Python):** route the same circuit
   through the cloud control plane for remote execution.

All six stages share the same underlying C library and stable ABI;
nothing in any stage requires a different library build.

---

## Stage 1: DMRG ground-state energy (Python)

```python
from moonlab.dmrg import heisenberg_ground_energy

# Antiferromagnetic Heisenberg: J = 1, Delta = 1, h = 0.
for N in (8, 12, 16, 20):
    E = heisenberg_ground_energy(num_sites=N, J=1.0, Delta=1.0,
                                  h=0.0, max_bond_dim=64, num_sweeps=20)
    print(f"N={N}: E_0 = {E:.6f}, E_0/N = {E/N:.6f}")
```

Expected output (chi=64, 20 sweeps):

```
N=8:  E_0 = -13.499730, E_0/N = -1.687466
N=12: E_0 = -20.568363, E_0/N = -1.714030
N=16: E_0 = -27.646949, E_0/N = -1.727934
N=20: E_0 = -34.729893, E_0/N = -1.736495
```

For comparison, the Bethe-ansatz value $E/N \to 1 - 4\ln(2) \approx -1.7726$
in the antiferromagnetic XXX limit (Pauli normalization in
`bindings/python/moonlab/dmrg.py` via `moonlab_dmrg_heisenberg_energy`)
is around -1.773 for the open chain.
The N = 20 number is ~2% above that; tightening max_bond_dim to 128 and
running 40 sweeps closes most of the gap.

## Stage 2: Two-site TDVP imaginary-time MPS preparation (Rust)

This stage constructs and retains the full MPS ground-state handle for
downstream measurement and evolution.

```rust
use moonlab::tdvp::{TdvpConfig, TdvpEngine, EvolutionType, Mpo, Mps};

fn main() -> moonlab::Result<()> {
    let mpo = Mpo::heisenberg(16, 1.0, 1.0, 0.0)?;
    let mps = Mps::random(16, 8, 32, 1e-12)?;

    let mut cfg = TdvpConfig::adaptive(1e-3);
    cfg.evolution_type = EvolutionType::ImaginaryTime;
    cfg.dt = 0.05;

    let mut engine = TdvpEngine::new(mps, mpo, cfg)?;
    for step in 0..30 {
        let r = engine.step()?;
        println!("step {step}: E = {:+.6}", r.energy);
    }
    Ok(())
}
```

The MPS handle persists on the engine and can be cloned or measured
between steps.  Energy converges to within 1e-4 of the DMRG result
in ~25 imaginary-time steps at dt=0.05.

## Stage 3: CA-MPS variational-D (JS, browser or Node)

For circuits with substantial Clifford structure, CA-MPS can run
with a bond dimension that is a fraction of what standard MPS requires.

```ts
import { CaMps, varDRun, Warmstart } from '@tsotchkecorp/moonlab';

const N = 12;
const s = await CaMps.create(N, 16);

// Build the Heisenberg Pauli sum row-major: (N-1) XX + (N-1) YY + (N-1) ZZ
const numTerms = 3 * (N - 1);
const paulis = new Uint8Array(numTerms * N);
const coeffs = new Float64Array(numTerms);
let row = 0;
for (const p of [1, 2, 3]) {
  for (let i = 0; i < N - 1; i++) {
    paulis[row * N + i]     = p;
    paulis[row * N + i + 1] = p;
    coeffs[row] = 1.0;
    row++;
  }
}

const result = await varDRun(s, paulis, coeffs, numTerms, {
  maxOuterIters: 20,
  imagTimeDtau: 0.05,
  imagTimeStepsPerOuter: 4,
  cliffordPassesPerOuter: 6,
  warmstart: Warmstart.HAll,
});
console.log(`final E = ${result.finalEnergy.toFixed(6)}, ` +
            `iters = ${result.outerIterations}`);
s.dispose();
```

The same call works in Deno, Node, or directly in a browser via
the WASM build.  Use the `CaMps.sampleZ` Born-rule sampler to
draw shots for downstream verification.

## Stage 4: Topology Chern-marker sanity check (Python)

A related model, the QWZ Chern insulator, has a known topological
invariant that survives small perturbations and serves as a verification
check before running the primary research problem.

```python
from moonlab.topology import ChernKPM

# QWZ with m = -1.0 (Chern = +1 phase; m = +1.0 gives Chern = -1).
ck = ChernKPM(L=24, m=-1.0, n_cheby=100)
c_center = ck.local_marker(x=12, y=12)
print(f"Local Chern marker at bulk site: {c_center:.4f}")
assert abs(c_center - 1.0) < 0.1, "QWZ Chern marker should be +1"
```

For a true mosaic of the 2D Chern landscape under quasi-crystalline
modulation, use the C-side `bench_chern_mosaic_hq` harness; the
Python binding (`bindings/python/moonlab/topology.py`) exposes the public
`ChernKPM` class (with methods `local_marker`, `bulk_sum`, `bulk_map`, and
`set_cn_modulation`), wrapping the C `chern_kpm_create`, `chern_kpm_local_marker`,
and `chern_kpm_bulk_map` surface declared in
`src/algorithms/topology_realspace/chern_kpm.h` and capping out at
~L = 300 on the sparse-stencil backend.

## Stage 5: Vendor-noise pre-flight (Python)

Before committing time on a physical QPU, run the circuit through the
preconfigured vendor-noise emulators. Each profile uses public typical
calibration data.

```python
from moonlab.scheduler import (
    Job, register_vendor_noise_backends, list_backends,
)
from moonlab.qgtl import GateType

register_vendor_noise_backends()
print("Registered backends:", list_backends())

# Prepare a small section of the workflow as a verifiable circuit:
# a 4-qubit GHZ state, measured in the Z basis.
j = Job(num_qubits=4)
j.add_gate(GateType.H, target=0)
j.add_gate(GateType.CNOT, target=1, control=0)
j.add_gate(GateType.CNOT, target=2, control=1)
j.add_gate(GateType.CNOT, target=3, control=2)
j.set_num_shots(8192).set_num_workers(1).set_rng_seed(0xdeadbeef)

for backend in ("ibm-falcon", "rigetti-aspen", "ionq-forte"):
    j.set_backend(backend)
    r = j.execute()
    pure_ghz = sum(1 for o in r.outcomes if o in (0, 15))
    fidelity_proxy = pure_ghz / r.total_shots
    print(f"{backend}: pure-GHZ fraction = {fidelity_proxy:.4f}")
```

Sample output on a recent calibration:

```
Registered backends: ['simulator', 'ibm-falcon', 'rigetti-aspen', 'ionq-forte']
ibm-falcon:     pure-GHZ fraction = 0.9016
rigetti-aspen:  pure-GHZ fraction = 0.8765
ionq-forte:     pure-GHZ fraction = 0.9718
```

IonQ achieves the highest fidelity because its two-qubit gate error rate
is lower (p_2q ~ 0.4% compared with ~1% on IBM Falcon). When a workflow
requires >95% fidelity at this circuit depth, this pre-flight check
identifies IonQ as the appropriate target prior to hardware queue
submission.

## Stage 6: Control-plane submission (Python)

When ready to share the workflow with collaborators or run it at scale,
submit the circuit through the moonlab control plane.

Server (in one terminal):

```bash
docker compose -f deploy/docker/docker-compose.yml up moonlab-control
```

Client (in another):

```python
from moonlab.control_plane import submit_circuit
from moonlab.qgtl import QgtlCircuit, GateType

c = QgtlCircuit(4)
c.add_gate(GateType.H, target=0)
c.add_gate(GateType.CNOT, target=1, control=0)
c.add_gate(GateType.CNOT, target=2, control=1)
c.add_gate(GateType.CNOT, target=3, control=2)

# deploy/docker/docker-compose.yml exposes moonlab-control on port 7070.
# For TLS-enabled servers, use submit_circuit_tls in bindings/python/moonlab/control_plane.py.
probs = submit_circuit(
    host="127.0.0.1", port=7070,
    circuit_text=c.serialize(),
)
print(probs[0], probs[15])     # |0000> and |1111> for the GHZ_4
```

Stage 5's vendor-noise emulator backends are also available on the
server side; the control plane's job spec lets you pin a backend
per submission so cloud clients can sweep IBM / Rigetti / IonQ
pre-flights without re-uploading their code.

## Workflow outputs

- Quantitative ground-state energy across N (stage 1).
- A persistent MPS handle for the prepared state (stage 2).
- A Clifford-assisted alternative when applicable (stage 3).
- A topological-invariant sanity check on a related model (stage 4).
- Realistic device-specific fidelity estimates for three major
  gate-model vendor families (stage 5).
- A reproducible cloud submission path for collaborators (stage 6).

Every stage produces JSON-archivable artifacts that can be attached to
a paper draft or committed to the repository per `benchmarks/results/MANIFEST.md`.

## Related documentation

- `docs/research/ca_mps.md`: the CA-MPS method paper outline.
- `docs/benchmarks/decoder_shootout.md`: QEC decoder comparison
  numbers for greedy, MWPM, and pymatching at d = 5, 7, and 9.
- `docs/benchmarks/mpi_scaling.md`: the MPI scaling validation table
  for simulations beyond N = 28.
- `docs/INTEGRATION_libirrep_SbNN.md`: the libirrep + SbNN
  bridge contract for QEC code factories and learned-decoder
  routing.
- `examples/qgtl_hardware_demo/qgtl_bridge_demo.py` (see
  `examples/qgtl_hardware_demo/README.md`): the QGTL hardware-bridge
  template that QGTL sibling-library users adapt for vendor
  SDKs (IBM Qiskit, Rigetti pyquil, etc.).
