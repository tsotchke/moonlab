# Distributed weighted Max-Cut QAOA

This example evolves one state across CUDA-backed MPI shards. It uses a
weighted ring plus an opposite-vertex matching, cost gates
`CX(u,v) RZ(v,-gamma*w) CX(u,v)` and an `RX(2*beta)` mixer. Partition-target
gates exchange amplitudes between ranks; all ranks contribute to the expected
weighted cut through a reduction. This is not a batch of independent circuits.

For a non-bipartite optimization instance, choose `n=28`, which has 28 vertices,
42 weighted edges, and odd cycles. The state contains 268,435,456 complex-double
amplitudes (4 GiB total). With four ranks, each shard is 1 GiB, plus host staging
and communication buffers. The default `n=26` is smaller, but its graph is
bipartite; use explicit `28` for the non-bipartite demonstration below.

## Build and run

Configure a CUDA+MPI build with examples enabled, then build the example:

```sh
cmake -S . -B build-qaoa -DCMAKE_BUILD_TYPE=Release \
  -DQSIM_ENABLE_CUDA=ON -DQSIM_ENABLE_MPI=ON -DQSIM_BUILD_EXAMPLES=ON
cmake --build build-qaoa --target distributed_qaoa --parallel 4

# Install identical executable/library bytes at the same path on both hosts.
# Use an existing authenticated MPI cluster; host names here are placeholders.
OMP_NUM_THREADS=1 mpirun -n 4 --host gpu-a:2,gpu-b:2 \
  ./build-qaoa/distributed_qaoa 8 0.7 0.35 1
OMP_NUM_THREADS=1 mpirun -n 4 --host gpu-a:2,gpu-b:2 \
  ./build-qaoa/distributed_qaoa 28 0.7 0.35 1
OMP_NUM_THREADS=1 mpirun -n 4 --host gpu-a:2,gpu-b:2 \
  ./build-qaoa/distributed_qaoa 28 0.4 0.39269908169872414 1
```

The command accepts four positional arguments (`n gamma beta layers`), requiring
an even `n` in 8..28, finite angles with magnitude at most 1e6, and one or two
layers. Small runs (`n<=14`) also emit the
complete probability vector. Failures are propagated collectively; successful
output requires finite, normalized probabilities and a bounded objective.
`partition_target_gate_calls` counts circuit calls, not measured network packets.
The reported elapsed time covers evolution and observable evaluation, excluding
state allocation and MPI launch. No optimum or quantum advantage is claimed.

## Measured two-host run, 2026-09-09

Four ranks ran on two RTX PRO 6000 GPUs, two ranks per host. The Moonlab library
was built from frozen commit `a15dabcf79a93b195ed062c6ed338cb4bc2c733b`; the new
example was compiled separately, without modifying that release candidate.

| Circuit | Expected weighted cut | Reference error | Elapsed |
| --- | ---: | ---: | ---: |
| 28 qubits, gamma=.7, beta=.35, p=1 | 38.769850645123 | 2.10e-12 | 181.09 s |
| 28 qubits, gamma=.4, beta=pi/8, p=1 | 46.353497786373 | 1.53e-12 | 173.58 s |

The uniform-distribution baseline is 33.291666666667. The second parameter
setting increases the expected cut by 39.23% over that baseline. These are two
parameter evaluations, not an optimizer convergence claim or a measured best
bitstring. The parameters were informed by the analytic reference.

Eight-qubit one- and two-layer runs were also compared against every probability
from an independent NumPy state-vector implementation. Maximum probability
errors were 5.20e-17 and 3.82e-17. The 28-qubit objectives were checked against
the exact weighted triangle-free p=1 expectation formula, which is itself
tested against the dense reference on smaller graphs. The larger runs' norms
were within 5.3e-14 of one. Timings are observations from this cross-region
test setup, not a speed comparison against another simulator.

Reference and regression checks:

```sh
python3 examples/distributed/distributed_qaoa_reference.py 8 .7 .35 1
python3 -m unittest -v tests/test_distributed_qaoa_reference.py
```

The reference tests include zero-cost/zero-mixer controls, an altered cost sign,
normalization, objective bounds, dense/analytic agreement, and the 28-vertex
graph's non-bipartite structure. Source SHA-256 of the measured C example:
`b775e2790c315cc1f083c4abd7aa797e1ce4b369a3d9fb19616d648c013cda96`.
