"""Moonlab algorithm bindings: VQE, QAOA, Grover, Bell tests."""

import ctypes
import numpy as np
from typing import Optional, List, Tuple, Dict, Any
from .core import _lib, QuantumState, QuantumError, CQuantumState
from .core import _get_default_entropy_ctx

# ============================================================================
# C STRUCTURE DEFINITIONS
# ============================================================================

class CPauliHamiltonian(ctypes.Structure):
    """Opaque handle for a pauli_hamiltonian_t (VQE sum-of-Pauli-strings
    form, built from vqe_create_h2_hamiltonian / _lih_ / _h2o_). Fields
    are declared as c_void_p so ctypes treats this as an opaque pointer;
    the real struct layout lives in src/algorithms/vqe.h."""
    _fields_ = [
        ("opaque", ctypes.c_void_p),
    ]

class CVQEAnsatz(ctypes.Structure):
    """Layout-mirrored from ``vqe_ansatz_t`` in ``src/algorithms/vqe.h``.

    Field order and widths must match the C struct exactly. The previous
    ``(num_qubits, num_layers, num_params, ansatz_type)`` layout omitted
    the leading ``type`` enum, so every field was shifted by one slot and
    ``num_params`` aliased the C ``num_layers``."""
    _fields_ = [
        ("type",            ctypes.c_int),
        ("num_qubits",      ctypes.c_size_t),
        ("num_layers",      ctypes.c_size_t),
        ("num_parameters",  ctypes.c_size_t),
        ("parameters",      ctypes.POINTER(ctypes.c_double)),
        ("circuit_data",    ctypes.c_void_p),
    ]

class CVQEOptimizer(ctypes.Structure):
    """Layout-mirrored from ``vqe_optimizer_t`` in ``src/algorithms/vqe.h``.

    Field order and widths must match the C struct exactly. The previous
    ``(type, learning_rate, max_iter)`` layout did not, so ``learning_rate``
    aliased the C ``max_iterations`` slot and every field past it read
    garbage. The trailing ``beta1..qng_regularization`` fields are the
    ABI-additive hyperparameters appended to the C struct this release."""
    _fields_ = [
        ("type",               ctypes.c_int),
        ("max_iterations",     ctypes.c_size_t),
        ("tolerance",          ctypes.c_double),
        ("learning_rate",      ctypes.c_double),
        ("verbose",            ctypes.c_int),
        ("beta1",              ctypes.c_double),
        ("beta2",              ctypes.c_double),
        ("epsilon",            ctypes.c_double),
        ("qng_regularization", ctypes.c_double),
    ]

class CVQESolver(ctypes.Structure):
    """Opaque ctypes handle for ``vqe_solver_t`` from ``src/algorithms/vqe.h``."""

class CVQEResult(ctypes.Structure):
    """Layout-mirrored from vqe_result_t in src/algorithms/vqe.h.
    Field order and widths must match the C layout exactly.

    `iterations` and `convergence_tolerance` are on the C side; the
    previous Python layout had `num_iterations (c_int)` and
    `final_gradient_norm (c_double)` at the same offsets, which worked
    by accident only for specific struct alignment choices.  Now
    matched byte-for-byte."""
    _fields_ = [
        ("ground_state_energy",   ctypes.c_double),
        ("optimal_parameters",    ctypes.POINTER(ctypes.c_double)),
        ("num_parameters",        ctypes.c_size_t),
        ("iterations",            ctypes.c_size_t),
        ("convergence_tolerance", ctypes.c_double),
        ("converged",             ctypes.c_int),
        ("fci_energy",            ctypes.c_double),
        ("hf_energy",             ctypes.c_double),
        ("chemical_accuracy",     ctypes.c_double),
    ]

class CIsingModel(ctypes.Structure):
    """Opaque structure for Ising model"""
    _fields_ = [
        ("num_qubits", ctypes.c_size_t),
        ("J", ctypes.POINTER(ctypes.c_double)),  # Coupling matrix
        ("h", ctypes.POINTER(ctypes.c_double)),  # Field vector
    ]

class CGraph(ctypes.Structure):
    """Graph structure for QAOA"""
    _fields_ = [
        ("num_vertices", ctypes.c_size_t),
        ("num_edges", ctypes.c_size_t),
        ("edges", ctypes.c_void_p),
    ]

class CQAOASolver(ctypes.Structure):
    """Opaque ctypes handle for ``qaoa_solver_t`` from ``src/algorithms/qaoa.h``."""

class CQAOAResult(ctypes.Structure):
    """Layout-mirrored from qaoa_result_t in src/algorithms/qaoa.h.
    Field order must match exactly or ctypes reads garbage offsets
    and dereferencing the pointer fields segfaults."""
    _fields_ = [
        ("best_bitstring",       ctypes.c_uint64),
        ("best_energy",          ctypes.c_double),
        ("energy_history",       ctypes.POINTER(ctypes.c_double)),
        ("num_iterations",       ctypes.c_size_t),
        ("converged",            ctypes.c_int),
        ("approximation_ratio",  ctypes.c_double),
        ("optimal_gamma",        ctypes.POINTER(ctypes.c_double)),
        ("optimal_beta",         ctypes.POINTER(ctypes.c_double)),
        ("num_layers",           ctypes.c_size_t),
        ("total_measurements",   ctypes.c_size_t),
        ("optimization_time",    ctypes.c_double),
    ]

class CGroverConfig(ctypes.Structure):
    """Layout-mirrored from grover_config_t in src/algorithms/grover.h.
    C order is num_qubits, marked_state, num_iterations,
    use_optimal_iterations."""
    _fields_ = [
        ("num_qubits",             ctypes.c_size_t),
        ("marked_state",           ctypes.c_uint64),
        ("num_iterations",         ctypes.c_size_t),
        ("use_optimal_iterations", ctypes.c_int),
    ]

class CGroverResult(ctypes.Structure):
    """Layout-mirrored from grover_result_t in src/algorithms/grover.h."""
    _fields_ = [
        ("found_state",          ctypes.c_uint64),
        ("success_probability",  ctypes.c_double),
        ("oracle_calls",         ctypes.c_size_t),
        ("iterations_performed", ctypes.c_size_t),
        ("fidelity",             ctypes.c_double),
        ("found_marked_state",   ctypes.c_int),
    ]

class CBellMeasurementSettings(ctypes.Structure):
    """Settings for Bell measurement"""
    _fields_ = [
        ("a", ctypes.c_double),
        ("a_prime", ctypes.c_double),
        ("b", ctypes.c_double),
        ("b_prime", ctypes.c_double),
    ]

class CBellTestResult(ctypes.Structure):
    """Layout-mirrored from bell_test_result_t in src/algorithms/bell_tests.h."""
    _fields_ = [
        ("chsh_value",                  ctypes.c_double),
        ("correlation_ab",              ctypes.c_double),
        ("correlation_ab_prime",        ctypes.c_double),
        ("correlation_a_prime_b",       ctypes.c_double),
        ("correlation_a_prime_b_prime", ctypes.c_double),
        ("classical_bound",             ctypes.c_double),
        ("quantum_bound",               ctypes.c_double),
        ("p_value",                     ctypes.c_double),
        ("standard_error",              ctypes.c_double),
        ("measurements",                ctypes.c_size_t),
        ("violates_classical",          ctypes.c_int),
        ("confirms_quantum",            ctypes.c_int),
        ("statistically_significant",   ctypes.c_int),
        ("counts_00",                   ctypes.c_uint64),
        ("counts_01",                   ctypes.c_uint64),
        ("counts_10",                   ctypes.c_uint64),
        ("counts_11",                   ctypes.c_uint64),
    ]

# ============================================================================
# C FUNCTION SIGNATURES
# ============================================================================

# VQE functions. The factory helpers return a pauli_hamiltonian_t*
# (see src/algorithms/vqe.h); molecular_hamiltonian_t is a different
# type in chemistry.h and is not exposed to Python at this point.
_lib.pauli_hamiltonian_free.argtypes = [ctypes.POINTER(CPauliHamiltonian)]
_lib.pauli_hamiltonian_free.restype = None

_lib.vqe_create_h2_hamiltonian.argtypes = [ctypes.c_double]  # bond_distance
_lib.vqe_create_h2_hamiltonian.restype = ctypes.POINTER(CPauliHamiltonian)

_lib.vqe_create_lih_hamiltonian.argtypes = [ctypes.c_double]  # bond_distance
_lib.vqe_create_lih_hamiltonian.restype = ctypes.POINTER(CPauliHamiltonian)

_lib.vqe_create_h2o_hamiltonian.argtypes = []
_lib.vqe_create_h2o_hamiltonian.restype = ctypes.POINTER(CPauliHamiltonian)

_lib.vqe_create_hardware_efficient_ansatz.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
_lib.vqe_create_hardware_efficient_ansatz.restype = ctypes.POINTER(CVQEAnsatz)

# UCCSD ansatz: (num_qubits, num_electrons) -> vqe_ansatz_t*
_lib.vqe_create_uccsd_ansatz.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
_lib.vqe_create_uccsd_ansatz.restype = ctypes.POINTER(CVQEAnsatz)

_lib.vqe_ansatz_free.argtypes = [ctypes.POINTER(CVQEAnsatz)]
_lib.vqe_ansatz_free.restype = None

_lib.vqe_optimizer_create.argtypes = [ctypes.c_int]  # type
_lib.vqe_optimizer_create.restype = ctypes.POINTER(CVQEOptimizer)

# Override optimizer hyperparameters; NAN in any slot leaves that field
# at its default (learning_rate, beta1, beta2, epsilon, qng_regularization).
_lib.vqe_optimizer_set_hyperparams.argtypes = [
    ctypes.POINTER(CVQEOptimizer),
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double,
]
_lib.vqe_optimizer_set_hyperparams.restype = None

_lib.vqe_optimizer_free.argtypes = [ctypes.POINTER(CVQEOptimizer)]
_lib.vqe_optimizer_free.restype = None

_lib.vqe_solver_create.argtypes = [
    ctypes.POINTER(CPauliHamiltonian),
    ctypes.POINTER(CVQEAnsatz),
    ctypes.POINTER(CVQEOptimizer),
    ctypes.c_void_p,  # entropy context
]
_lib.vqe_solver_create.restype = ctypes.POINTER(CVQESolver)

_lib.vqe_solver_free.argtypes = [ctypes.POINTER(CVQESolver)]
_lib.vqe_solver_free.restype = None

_lib.vqe_solve.argtypes = [ctypes.POINTER(CVQESolver)]
_lib.vqe_solve.restype = CVQEResult

_lib.vqe_result_free.argtypes = [ctypes.POINTER(CVQEResult)]
_lib.vqe_result_free.restype = None

_lib.vqe_compute_energy.argtypes = [
    ctypes.POINTER(CVQESolver),
    ctypes.POINTER(ctypes.c_double),  # params
    ctypes.c_size_t,  # num_params
]
_lib.vqe_compute_energy.restype = ctypes.c_double

_lib.vqe_hartree_to_kcalmol.argtypes = [ctypes.c_double]
_lib.vqe_hartree_to_kcalmol.restype = ctypes.c_double

# VQE parameter-space geometry (stable ABI 0.7.0). The moonlab_vqe_*
# entries take num_parameters explicitly and validate it against the
# solver's ansatz, which the internal vqe_compute_qgt /
# vqe_compute_berry_curvature / vqe_natural_gradient_direction cannot do
# -- they trust the caller to size the buffers. Bind the checked ones.
# Return codes: 0 ok, -1 NULL argument, -2 parameter-count mismatch,
# -3 internal failure.
_lib.moonlab_vqe_qgt.argtypes = [
    ctypes.POINTER(CVQESolver),
    ctypes.POINTER(ctypes.c_double),  # parameters
    ctypes.POINTER(ctypes.c_double),  # qgt_out, row-major n x n
    ctypes.c_size_t,                  # num_parameters
]
_lib.moonlab_vqe_qgt.restype = ctypes.c_int

_lib.moonlab_vqe_berry_curvature.argtypes = [
    ctypes.POINTER(CVQESolver),
    ctypes.POINTER(ctypes.c_double),  # parameters
    ctypes.POINTER(ctypes.c_double),  # berry_out, row-major n x n
    ctypes.c_size_t,                  # num_parameters
]
_lib.moonlab_vqe_berry_curvature.restype = ctypes.c_int

_lib.moonlab_vqe_natural_gradient.argtypes = [
    ctypes.POINTER(CVQESolver),
    ctypes.POINTER(ctypes.c_double),  # parameters
    ctypes.POINTER(ctypes.c_double),  # gradient
    ctypes.c_double,                  # regularization
    ctypes.POINTER(ctypes.c_double),  # direction_out
    ctypes.c_size_t,                  # num_parameters
]
_lib.moonlab_vqe_natural_gradient.restype = ctypes.c_int

# QAOA functions
_lib.ising_model_create.argtypes = [ctypes.c_size_t]
_lib.ising_model_create.restype = ctypes.POINTER(CIsingModel)

_lib.ising_model_free.argtypes = [ctypes.POINTER(CIsingModel)]
_lib.ising_model_free.restype = None

_lib.ising_model_set_coupling.argtypes = [
    ctypes.POINTER(CIsingModel),
    ctypes.c_size_t, ctypes.c_size_t,  # i, j
    ctypes.c_double,  # value
]
_lib.ising_model_set_coupling.restype = ctypes.c_int

_lib.ising_model_set_field.argtypes = [
    ctypes.POINTER(CIsingModel),
    ctypes.c_size_t,  # i
    ctypes.c_double,  # value
]
_lib.ising_model_set_field.restype = ctypes.c_int

_lib.ising_model_evaluate.argtypes = [ctypes.POINTER(CIsingModel), ctypes.c_uint64]
_lib.ising_model_evaluate.restype = ctypes.c_double

_lib.graph_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
_lib.graph_create.restype = ctypes.POINTER(CGraph)

_lib.graph_free.argtypes = [ctypes.POINTER(CGraph)]
_lib.graph_free.restype = None

_lib.graph_add_edge.argtypes = [
    ctypes.POINTER(CGraph),
    ctypes.c_size_t,  # edge_idx
    ctypes.c_int, ctypes.c_int,  # u, v
    ctypes.c_double,  # weight
]
_lib.graph_add_edge.restype = ctypes.c_int

_lib.ising_encode_maxcut.argtypes = [ctypes.POINTER(CGraph)]
_lib.ising_encode_maxcut.restype = ctypes.POINTER(CIsingModel)

_lib.qaoa_solver_create.argtypes = [
    ctypes.POINTER(CIsingModel),
    ctypes.c_size_t,  # num_layers
    ctypes.c_void_p,  # entropy context
]
_lib.qaoa_solver_create.restype = ctypes.POINTER(CQAOASolver)

_lib.qaoa_solver_free.argtypes = [ctypes.POINTER(CQAOASolver)]
_lib.qaoa_solver_free.restype = None

_lib.qaoa_solve.argtypes = [ctypes.POINTER(CQAOASolver)]
_lib.qaoa_solve.restype = CQAOAResult

_lib.qaoa_result_free.argtypes = [ctypes.POINTER(CQAOAResult)]
_lib.qaoa_result_free.restype = None

_lib.qaoa_compute_expectation.argtypes = [
    ctypes.POINTER(CQAOASolver),
    ctypes.POINTER(ctypes.c_double),  # gamma
    ctypes.POINTER(ctypes.c_double),  # beta
    ctypes.c_size_t,  # num_layers
]
_lib.qaoa_compute_expectation.restype = ctypes.c_double

# Grover functions
_lib.grover_search.argtypes = [
    ctypes.POINTER(CQuantumState),
    ctypes.POINTER(CGroverConfig),
    ctypes.c_void_p,  # entropy context
]
_lib.grover_search.restype = CGroverResult

_lib.grover_optimal_iterations.argtypes = [ctypes.c_size_t]
_lib.grover_optimal_iterations.restype = ctypes.c_size_t

_lib.grover_oracle.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_uint64]
_lib.grover_oracle.restype = ctypes.c_int

_lib.grover_diffusion.argtypes = [ctypes.POINTER(CQuantumState)]
_lib.grover_diffusion.restype = ctypes.c_int

_lib.grover_iteration.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_uint64]
_lib.grover_iteration.restype = ctypes.c_int

# Bell test functions
_lib.create_bell_state.argtypes = [
    ctypes.POINTER(CQuantumState),
    ctypes.c_int, ctypes.c_int,  # qubit1, qubit2
    ctypes.c_int,  # type
]
_lib.create_bell_state.restype = ctypes.c_int

_lib.bell_test_chsh.argtypes = [
    ctypes.POINTER(CQuantumState),
    ctypes.c_int, ctypes.c_int,  # qubit_a, qubit_b
    ctypes.c_size_t,  # num_measurements  (C order puts this before settings)
    ctypes.POINTER(CBellMeasurementSettings),
    ctypes.c_void_p,  # entropy context
]
_lib.bell_test_chsh.restype = CBellTestResult

_lib.bell_get_optimal_settings.argtypes = [ctypes.POINTER(CBellMeasurementSettings)]
_lib.bell_get_optimal_settings.restype = None

_lib.calculate_chsh_parameter.argtypes = [ctypes.c_double * 4]
_lib.calculate_chsh_parameter.restype = ctypes.c_double

# v0.4.2: Mermin-GHZ + Mermin-Klyshko Bell variants.
_lib.bell_test_mermin_ghz.argtypes = [
    ctypes.POINTER(CQuantumState),
    ctypes.c_int, ctypes.c_int, ctypes.c_int,  # qubit_a, qubit_b, qubit_c
    ctypes.c_size_t,                            # num_measurements
    ctypes.c_void_p,                            # entropy context
]
_lib.bell_test_mermin_ghz.restype = CBellTestResult

_lib.bell_test_mermin_klyshko.argtypes = [
    ctypes.POINTER(CQuantumState),
    ctypes.c_size_t,    # num_qubits
    ctypes.c_size_t,    # num_measurements
    ctypes.c_void_p,    # entropy context
]
_lib.bell_test_mermin_klyshko.restype = ctypes.c_double


# ============================================================================
# VQE CLASS
# ============================================================================

class VQE:
    """
    Variational Quantum Eigensolver for molecular ground state computation

    Supports H2, LiH, and H2O molecules, with hardware-efficient ansatz.
    Uses gradient-based optimization (Adam, L-BFGS, COBYLA).

    Example:
        vqe = VQE(num_qubits=4, num_layers=2)
        result = vqe.solve_h2(bond_distance=0.74)
        print(f"Ground state energy: {result['energy']} Hartree")
    """

    # Optimizer types. These MUST match the C ``vqe_optimizer_type_t`` enum in
    # src/algorithms/vqe.h (COBYLA=0, LBFGS=1, ADAM=2, GRADIENT_DESCENT=3,
    # QNG=4). The historical values here were wrong, so e.g. selecting "ADAM"
    # actually ran COBYLA in the C optimizer.
    OPTIMIZER_COBYLA = 0
    OPTIMIZER_LBFGS = 1
    OPTIMIZER_ADAM = 2
    OPTIMIZER_GRADIENT_DESCENT = 3
    OPTIMIZER_QNG = 4
    OPTIMIZER_NATURAL_GRADIENT = 4  # alias for QNG

    # String -> C enum. Accepts the names used in the documentation.
    _OPTIMIZER_NAMES = {
        'cobyla': OPTIMIZER_COBYLA,
        'lbfgs': OPTIMIZER_LBFGS,
        'l-bfgs': OPTIMIZER_LBFGS,
        'l_bfgs': OPTIMIZER_LBFGS,
        'adam': OPTIMIZER_ADAM,
        'gradient_descent': OPTIMIZER_GRADIENT_DESCENT,
        'gradient-descent': OPTIMIZER_GRADIENT_DESCENT,
        'gd': OPTIMIZER_GRADIENT_DESCENT,
        'qng': OPTIMIZER_QNG,
        'natural_gradient': OPTIMIZER_NATURAL_GRADIENT,
        'natural-gradient': OPTIMIZER_NATURAL_GRADIENT,
    }

    @classmethod
    def _resolve_optimizer(cls, optimizer) -> int:
        """Map an optimizer spec (str or int) to the C enum value."""
        if isinstance(optimizer, str):
            key = optimizer.strip().lower()
            if key not in cls._OPTIMIZER_NAMES:
                raise ValueError(
                    f"Unknown optimizer '{optimizer}'. Valid: "
                    f"{sorted(set(cls._OPTIMIZER_NAMES))}"
                )
            return cls._OPTIMIZER_NAMES[key]
        return int(optimizer)

    def __init__(self, num_qubits: int, num_layers: int = 2,
                 optimizer_type=None, optimizer=None,
                 ansatz: str = 'hardware_efficient',
                 num_electrons: Optional[int] = None,
                 learning_rate: Optional[float] = None,
                 beta1: Optional[float] = None,
                 beta2: Optional[float] = None,
                 epsilon: Optional[float] = None,
                 regularization: Optional[float] = None):
        """
        Initialize VQE solver

        Args:
            num_qubits: Number of qubits (determines molecule complexity)
            num_layers: Ansatz circuit depth (hardware-efficient ansatz)
            optimizer: Optimizer as a string ('cobyla', 'lbfgs', 'adam',
                'gradient_descent', 'natural_gradient'/'qng') or the integer
                C enum value. Takes precedence over ``optimizer_type``.
            optimizer_type: Legacy integer optimizer selector (kept for
                backward compatibility). Defaults to ADAM.
            ansatz: 'hardware_efficient' (default) or 'uccsd'.
            num_electrons: Electron count for the UCCSD ansatz. Defaults to
                num_qubits // 2 (a half-filled reference, correct for H2/LiH
                in the built-in Hamiltonians).
            learning_rate: Gradient step size (Adam / gradient_descent / QNG).
            beta1, beta2, epsilon: Adam hyperparameters.
            regularization: QNG metric Tikhonov shift (natural_gradient only).
        """
        self.num_qubits = num_qubits
        self.num_layers = num_layers

        # Resolve the optimizer selector. ``optimizer`` (string or int) wins;
        # otherwise fall back to the legacy ``optimizer_type`` int, then ADAM.
        if optimizer is not None:
            resolved_opt = self._resolve_optimizer(optimizer)
        elif optimizer_type is not None:
            resolved_opt = self._resolve_optimizer(optimizer_type)
        else:
            resolved_opt = self.OPTIMIZER_ADAM
        self.optimizer_type = resolved_opt

        ansatz_key = ansatz.strip().lower() if isinstance(ansatz, str) else ansatz
        self.ansatz_name = ansatz_key

        # Create ansatz
        if ansatz_key == 'uccsd':
            n_elec = num_electrons if num_electrons is not None else max(1, num_qubits // 2)
            self.num_electrons = n_elec
            self._ansatz = _lib.vqe_create_uccsd_ansatz(
                ctypes.c_size_t(num_qubits),
                ctypes.c_size_t(n_elec)
            )
        elif ansatz_key in ('hardware_efficient', 'hardware-efficient', 'hea'):
            self.num_electrons = num_electrons
            self._ansatz = _lib.vqe_create_hardware_efficient_ansatz(
                ctypes.c_size_t(num_qubits),
                ctypes.c_size_t(num_layers)
            )
        else:
            raise ValueError(
                f"Unknown ansatz '{ansatz}'. Valid: 'hardware_efficient', 'uccsd'"
            )
        if not self._ansatz:
            raise QuantumError("Failed to create VQE ansatz")

        # Create optimizer
        self._optimizer = _lib.vqe_optimizer_create(ctypes.c_int(resolved_opt))
        if not self._optimizer:
            _lib.vqe_ansatz_free(self._ansatz)
            raise QuantumError("Failed to create VQE optimizer")

        # Apply any overridden hyperparameters through the C setter. NAN leaves
        # a field at its type-specific default, so we only override what the
        # caller actually supplied.
        def _slot(x):
            return float('nan') if x is None else float(x)

        if any(v is not None for v in
               (learning_rate, beta1, beta2, epsilon, regularization)):
            _lib.vqe_optimizer_set_hyperparams(
                self._optimizer,
                ctypes.c_double(_slot(learning_rate)),
                ctypes.c_double(_slot(beta1)),
                ctypes.c_double(_slot(beta2)),
                ctypes.c_double(_slot(epsilon)),
                ctypes.c_double(_slot(regularization)),
            )

        self._hamiltonian = None
        self._solver = None

    def __del__(self):
        """Clean up C resources"""
        if hasattr(self, '_solver') and self._solver:
            _lib.vqe_solver_free(self._solver)
        if hasattr(self, '_optimizer') and self._optimizer:
            _lib.vqe_optimizer_free(self._optimizer)
        if hasattr(self, '_ansatz') and self._ansatz:
            _lib.vqe_ansatz_free(self._ansatz)
        if hasattr(self, '_hamiltonian') and self._hamiltonian:
            _lib.pauli_hamiltonian_free(self._hamiltonian)

    def solve_h2(self, bond_distance: float = 0.74) -> Dict[str, Any]:
        """
        Find ground state of H2 molecule

        Args:
            bond_distance: H-H bond distance in Angstroms (default: 0.74)

        Returns:
            Dict with 'energy' (Hartree), 'optimal_params', 'converged'
        """
        if self._hamiltonian:
            _lib.pauli_hamiltonian_free(self._hamiltonian)

        self._hamiltonian = _lib.vqe_create_h2_hamiltonian(
            ctypes.c_double(bond_distance)
        )
        if not self._hamiltonian:
            raise QuantumError("Failed to create H2 Hamiltonian")

        return self._solve()

    def solve_lih(self, bond_distance: float = 1.6) -> Dict[str, Any]:
        """
        Find ground state of LiH molecule

        Args:
            bond_distance: Li-H bond distance in Angstroms (default: 1.6)

        Returns:
            Dict with 'energy' (Hartree), 'optimal_params', 'converged'
        """
        if self._hamiltonian:
            _lib.pauli_hamiltonian_free(self._hamiltonian)

        self._hamiltonian = _lib.vqe_create_lih_hamiltonian(
            ctypes.c_double(bond_distance)
        )
        if not self._hamiltonian:
            raise QuantumError("Failed to create LiH Hamiltonian")

        return self._solve()

    def solve_h2o(self) -> Dict[str, Any]:
        """
        Find ground state of H2O molecule

        Returns:
            Dict with 'energy' (Hartree), 'optimal_params', 'converged'
        """
        if self._hamiltonian:
            _lib.pauli_hamiltonian_free(self._hamiltonian)

        self._hamiltonian = _lib.vqe_create_h2o_hamiltonian()
        if not self._hamiltonian:
            raise QuantumError("Failed to create H2O Hamiltonian")

        return self._solve()

    def _solve(self) -> Dict[str, Any]:
        """Internal solve method"""
        if self._solver:
            _lib.vqe_solver_free(self._solver)

        self._solver = _lib.vqe_solver_create(
            self._hamiltonian,
            self._ansatz,
            self._optimizer,
            _get_default_entropy_ctx(),
        )
        if not self._solver:
            raise QuantumError("Failed to create VQE solver")

        result = _lib.vqe_solve(self._solver)
        try:
            # Extract optimal parameters
            params = []
            if result.optimal_parameters and result.num_parameters > 0:
                for i in range(result.num_parameters):
                    params.append(result.optimal_parameters[i])

            return {
                'energy': result.ground_state_energy,
                'energy_kcal_mol': _lib.vqe_hartree_to_kcalmol(result.ground_state_energy),
                'optimal_params': np.array(params),
                'converged': bool(result.converged),
                'num_iterations': result.iterations,
                'gradient_norm': result.convergence_tolerance,
            }
        finally:
            _lib.vqe_result_free(ctypes.byref(result))

    def compute_energy(self, params: np.ndarray) -> float:
        """
        Compute energy for given parameters

        Args:
            params: Parameter array

        Returns:
            Energy in Hartree
        """
        if not self._solver:
            raise QuantumError("Must call solve() first to set up the problem")

        c_params = (ctypes.c_double * len(params))(*params)
        return _lib.vqe_compute_energy(
            self._solver,
            c_params,
            ctypes.c_size_t(len(params))
        )

    @property
    def num_parameters(self) -> int:
        """Number of variational parameters in the ansatz.

        The hardware-efficient ansatz carries ``2 * num_qubits *
        num_layers`` parameters; UCCSD carries one per single and double
        excitation. Every geometry method below is sized by this count.
        """
        return int(self._ansatz.contents.num_parameters)

    def _geometry_params(self, params: np.ndarray) -> Tuple[Any, int]:
        """Validate a solver + parameter vector and marshal it to C."""
        if not self._solver:
            raise QuantumError("Must call solve() first to set up the problem")
        n = len(params)
        if n != self.num_parameters:
            raise ValueError(
                f"Expected {self.num_parameters} parameters, got {n}"
            )
        return (ctypes.c_double * n)(*params), n

    def quantum_geometric_tensor(self, params: np.ndarray) -> np.ndarray:
        """Fubini-Study metric of the trial state at ``params``.

        ``g_ij = Re[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>]``,
        the real symmetric positive-semidefinite half of the quantum
        geometric tensor and the metric the quantum natural gradient
        descends against. Exact analytic derivatives (generator
        insertion) for the built-in ansaetze.

        Args:
            params: Parameter vector, ``num_parameters`` entries.

        Returns:
            ``(n, n)`` float64 NumPy array, ``n = num_parameters``.
        """
        c_params, n = self._geometry_params(params)
        out = (ctypes.c_double * (n * n))()
        rc = _lib.moonlab_vqe_qgt(
            self._solver, c_params, out, ctypes.c_size_t(n)
        )
        if rc != 0:
            raise QuantumError(f"moonlab_vqe_qgt failed (rc={rc})")
        return np.ctypeslib.as_array(out).reshape(n, n).copy()

    def berry_curvature(self, params: np.ndarray) -> np.ndarray:
        """Berry curvature of the trial state at ``params``.

        ``F_ij = -2 Im[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>]``,
        the imaginary half of the quantum geometric tensor. Real and
        antisymmetric with a zero diagonal; a purely real ansatz gives
        ``F = 0`` identically, so a nonzero curvature requires
        phase-bearing gates such as the RZ layer of the
        hardware-efficient ansatz.

        Args:
            params: Parameter vector, ``num_parameters`` entries.

        Returns:
            ``(n, n)`` float64 NumPy array, ``n = num_parameters``.
        """
        c_params, n = self._geometry_params(params)
        out = (ctypes.c_double * (n * n))()
        rc = _lib.moonlab_vqe_berry_curvature(
            self._solver, c_params, out, ctypes.c_size_t(n)
        )
        if rc != 0:
            raise QuantumError(f"moonlab_vqe_berry_curvature failed (rc={rc})")
        return np.ctypeslib.as_array(out).reshape(n, n).copy()

    def natural_gradient_direction(self, params: np.ndarray,
                                   gradient: np.ndarray,
                                   regularization: float = 1e-3) -> np.ndarray:
        """Natural-gradient direction ``(g + eps I)^-1 grad``.

        Preconditions ``gradient`` by the Tikhonov-regularised quantum
        geometric tensor. ``regularization`` keeps the metric invertible
        where the ansatz is locally degenerate.

        Args:
            params: Parameter vector, ``num_parameters`` entries.
            gradient: Energy gradient, same length as ``params``.
            regularization: Shift added to the metric diagonal.

        Returns:
            ``(n,)`` float64 NumPy array.
        """
        c_params, n = self._geometry_params(params)
        if len(gradient) != n:
            raise ValueError(
                f"gradient has {len(gradient)} entries, params {n}"
            )
        c_grad = (ctypes.c_double * n)(*gradient)
        out = (ctypes.c_double * n)()
        rc = _lib.moonlab_vqe_natural_gradient(
            self._solver, c_params, c_grad,
            ctypes.c_double(regularization), out, ctypes.c_size_t(n)
        )
        if rc != 0:
            raise QuantumError(
                f"moonlab_vqe_natural_gradient failed (rc={rc})"
            )
        return np.ctypeslib.as_array(out).copy()


# ============================================================================
# QAOA CLASS
# ============================================================================

class QAOA:
    """
    Quantum Approximate Optimization Algorithm

    Solves combinatorial optimization problems encoded as Ising models.
    Supports MaxCut, graph partitioning, and custom Ising problems.

    Example:
        qaoa = QAOA(num_qubits=5, num_layers=3)
        result = qaoa.solve_maxcut(edges=[(0,1), (1,2), (2,3), (3,4), (4,0)])
        print(f"Best cut: {result['best_bitstring']}, cost: {result['best_cost']}")
    """

    def __init__(self, num_qubits: int, num_layers: int = 3):
        """
        Initialize QAOA solver

        Args:
            num_qubits: Number of qubits/vertices
            num_layers: QAOA circuit depth (p parameter)
        """
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self._model = None
        self._solver = None
        self._graph = None

    def __del__(self):
        """Clean up C resources"""
        if hasattr(self, '_solver') and self._solver:
            _lib.qaoa_solver_free(self._solver)
        if hasattr(self, '_model') and self._model:
            _lib.ising_model_free(self._model)
        if hasattr(self, '_graph') and self._graph:
            _lib.graph_free(self._graph)

    def solve_maxcut(self, edges: List[Tuple[int, int]],
                     weights: Optional[List[float]] = None) -> Dict[str, Any]:
        """
        Solve MaxCut problem on a graph

        Args:
            edges: List of (u, v) edge tuples
            weights: Optional edge weights (default: all 1.0)

        Returns:
            Dict with 'best_bitstring', 'best_cost', 'expectation', 'converged'
        """
        if weights is None:
            weights = [1.0] * len(edges)

        # Create graph
        if self._graph:
            _lib.graph_free(self._graph)

        self._graph = _lib.graph_create(
            ctypes.c_size_t(self.num_qubits),
            ctypes.c_size_t(len(edges))
        )
        if not self._graph:
            raise QuantumError("Failed to create graph")

        for i, ((u, v), w) in enumerate(zip(edges, weights)):
            _lib.graph_add_edge(
                self._graph,
                ctypes.c_size_t(i),
                ctypes.c_int(u), ctypes.c_int(v),
                ctypes.c_double(w)
            )

        # Encode as Ising model
        if self._model:
            _lib.ising_model_free(self._model)

        self._model = _lib.ising_encode_maxcut(self._graph)
        if not self._model:
            raise QuantumError("Failed to encode MaxCut as Ising model")

        result = self._solve()
        # For MaxCut the C Ising encoding minimizes H = sum_{(i,j)} w_ij s_i s_j,
        # whose ground-state energy is (sum_cut_weights - sum_uncut_weights) * -1
        # = -(2 * cut_weight - total_weight).  Invert to recover the cut value
        # that the test harness and QAOA literature expect.
        total_weight = sum(weights)
        best_energy = result.get('best_energy', result['best_cost'])
        result['best_cost'] = (total_weight - best_energy) / 2.0
        result['max_possible_cost'] = total_weight
        return result

    def solve_ising(self, J: np.ndarray, h: np.ndarray) -> Dict[str, Any]:
        """
        Solve general Ising model: H = Σ J_ij σ_i σ_j + Σ h_i σ_i

        Args:
            J: Coupling matrix (n x n)
            h: Field vector (n,)

        Returns:
            Dict with 'best_bitstring', 'best_cost', 'expectation', 'converged'
        """
        if self._model:
            _lib.ising_model_free(self._model)

        self._model = _lib.ising_model_create(ctypes.c_size_t(self.num_qubits))
        if not self._model:
            raise QuantumError("Failed to create Ising model")

        # Set couplings
        for i in range(self.num_qubits):
            for j in range(i + 1, self.num_qubits):
                if J[i, j] != 0:
                    _lib.ising_model_set_coupling(
                        self._model,
                        ctypes.c_size_t(i), ctypes.c_size_t(j),
                        ctypes.c_double(J[i, j])
                    )

        # Set fields
        for i in range(self.num_qubits):
            if h[i] != 0:
                _lib.ising_model_set_field(
                    self._model,
                    ctypes.c_size_t(i),
                    ctypes.c_double(h[i])
                )

        return self._solve()

    def _solve(self) -> Dict[str, Any]:
        """Internal solve method"""
        if self._solver:
            _lib.qaoa_solver_free(self._solver)

        self._solver = _lib.qaoa_solver_create(
            self._model,
            ctypes.c_size_t(self.num_layers),
            _get_default_entropy_ctx(),
        )
        if not self._solver:
            raise QuantumError("Failed to create QAOA solver")

        result = _lib.qaoa_solve(self._solver)
        try:
            # Extract parameters
            gamma = []
            beta = []
            if result.optimal_gamma and result.optimal_beta:
                for i in range(result.num_layers):
                    gamma.append(result.optimal_gamma[i])
                    beta.append(result.optimal_beta[i])

            return {
                'expectation': result.best_energy,
                'optimal_gamma': np.array(gamma),
                'optimal_beta': np.array(beta),
                'best_bitstring': result.best_bitstring,
                'best_cost': result.best_energy,
                'best_energy': result.best_energy,
                'approximation_ratio': result.approximation_ratio,
                'num_iterations': result.num_iterations,
                'total_measurements': result.total_measurements,
                'optimization_time': result.optimization_time,
                'converged': bool(result.converged),
            }
        finally:
            _lib.qaoa_result_free(ctypes.byref(result))

    def compute_expectation(self, gamma: np.ndarray, beta: np.ndarray) -> float:
        """
        Compute cost expectation for given QAOA parameters

        Args:
            gamma: Phase separation angles
            beta: Mixer angles

        Returns:
            Expected cost value
        """
        if not self._solver:
            raise QuantumError("Must call solve_*() first")

        c_gamma = (ctypes.c_double * len(gamma))(*gamma)
        c_beta = (ctypes.c_double * len(beta))(*beta)

        return _lib.qaoa_compute_expectation(
            self._solver,
            c_gamma,
            c_beta,
            ctypes.c_size_t(len(gamma))
        )

    def evaluate_bitstring(self, bitstring: int) -> float:
        """
        Evaluate the cost of a specific bitstring

        Args:
            bitstring: Integer encoding of the solution

        Returns:
            Cost value
        """
        if not self._model:
            raise QuantumError("No Ising model defined")

        return _lib.ising_model_evaluate(self._model, ctypes.c_uint64(bitstring))


# ============================================================================
# GROVER CLASS
# ============================================================================

class Grover:
    """
    Grover's quantum search algorithm

    Finds marked items in unstructured search with quadratic speedup.

    Example:
        grover = Grover(num_qubits=10)
        result = grover.search(marked_state=42)
        print(f"Found: {result['found_state']}, success: {result['success']}")
    """

    def __init__(self, num_qubits: int):
        """
        Initialize Grover search

        Args:
            num_qubits: Search space size = 2^num_qubits
        """
        self.num_qubits = num_qubits
        self._state = QuantumState(num_qubits)

    @property
    def optimal_iterations(self) -> int:
        """Get optimal number of Grover iterations"""
        return int(_lib.grover_optimal_iterations(ctypes.c_size_t(self.num_qubits)))

    def search(self, marked_state: int,
               num_iterations: Optional[int] = None) -> Dict[str, Any]:
        """
        Search for marked state

        Args:
            marked_state: The state to find (0 to 2^n - 1)
            num_iterations: Number of iterations (default: optimal)

        Returns:
            Dict with 'found_state', 'success', 'probability', 'iterations'
        """
        if marked_state < 0 or marked_state >= (1 << self.num_qubits):
            raise ValueError(f"Marked state must be in [0, {(1 << self.num_qubits) - 1}]")

        # Initialize to uniform superposition
        self._state.reset()
        for i in range(self.num_qubits):
            self._state.h(i)

        # Set up config
        config = CGroverConfig()
        config.marked_state = ctypes.c_uint64(marked_state)
        config.num_qubits = ctypes.c_size_t(self.num_qubits)
        config.use_optimal_iterations = 1 if num_iterations is None else 0
        config.num_iterations = ctypes.c_size_t(
            num_iterations if num_iterations else self.optimal_iterations
        )

        # Run search
        result = _lib.grover_search(
            ctypes.byref(self._state._state),
            ctypes.byref(config),
            _get_default_entropy_ctx(),
        )

        return {
            'found_state': result.found_state,
            'success': bool(result.found_marked_state),
            'probability': result.success_probability,
            'iterations_used': result.iterations_performed,
            'oracle_calls': result.oracle_calls,
            'fidelity': result.fidelity,
        }

    def step(self, marked_state: int) -> None:
        """
        Perform a single Grover iteration

        Args:
            marked_state: The marked state
        """
        _lib.grover_iteration(
            ctypes.byref(self._state._state),
            ctypes.c_uint64(marked_state)
        )

    def oracle(self, marked_state: int) -> None:
        """
        Apply Grover oracle (phase flip on marked state)

        Args:
            marked_state: State to mark with -1 phase
        """
        _lib.grover_oracle(
            ctypes.byref(self._state._state),
            ctypes.c_uint64(marked_state)
        )

    def diffusion(self) -> None:
        """Apply Grover diffusion operator (inversion about mean)"""
        _lib.grover_diffusion(ctypes.byref(self._state._state))

    @property
    def state(self) -> QuantumState:
        """Access the underlying quantum state"""
        return self._state

    def probabilities(self) -> np.ndarray:
        """Get measurement probabilities for all states"""
        return self._state.probabilities()


# ============================================================================
# BELL TEST CLASS
# ============================================================================

class BellTest:
    """
    Bell inequality testing for quantum correlations

    Tests CHSH inequality to verify quantum entanglement.
    Classical bound: S ≤ 2, Quantum bound: S ≤ 2√2 ≈ 2.828

    Example:
        result = BellTest.chsh_test(state, qubit_a=0, qubit_b=1)
        print(f"CHSH S = {result['chsh']}, violates classical: {result['violates']}")
    """

    # Bell state types
    PHI_PLUS = 0   # |Φ+⟩ = (|00⟩ + |11⟩)/√2
    PHI_MINUS = 1  # |Φ-⟩ = (|00⟩ - |11⟩)/√2
    PSI_PLUS = 2   # |Ψ+⟩ = (|01⟩ + |10⟩)/√2
    PSI_MINUS = 3  # |Ψ-⟩ = (|01⟩ - |10⟩)/√2

    @staticmethod
    def create_bell_state(state: QuantumState, qubit_a: int, qubit_b: int,
                          bell_type: int = 0) -> None:
        """
        Create a Bell state on two qubits

        Args:
            state: Quantum state to modify
            qubit_a: First qubit
            qubit_b: Second qubit
            bell_type: PHI_PLUS, PHI_MINUS, PSI_PLUS, or PSI_MINUS
        """
        ret = _lib.create_bell_state(
            ctypes.byref(state._state),
            ctypes.c_int(qubit_a),
            ctypes.c_int(qubit_b),
            ctypes.c_int(bell_type)
        )
        if ret != 0:
            raise QuantumError("Failed to create Bell state")

    @staticmethod
    def chsh_test(state: QuantumState, qubit_a: int, qubit_b: int,
                  num_measurements: int = 10000) -> Dict[str, Any]:
        """
        Perform CHSH Bell test

        Uses optimal measurement angles: a=0, a'=π/2, b=π/4, b'=3π/4

        Args:
            state: Entangled quantum state
            qubit_a: Alice's qubit
            qubit_b: Bob's qubit
            num_measurements: Statistics per correlation (default: 10000)

        Returns:
            Dict with 'chsh', 'correlations', 'violates_classical', 'variance'
        """
        # Get optimal settings
        settings = CBellMeasurementSettings()
        _lib.bell_get_optimal_settings(ctypes.byref(settings))

        # Run test (C call order: state, a, b, num_meas, settings, entropy)
        result = _lib.bell_test_chsh(
            ctypes.byref(state._state),
            ctypes.c_int(qubit_a),
            ctypes.c_int(qubit_b),
            ctypes.c_size_t(num_measurements),
            ctypes.byref(settings),
            _get_default_entropy_ctx(),
        )

        return {
            'chsh': result.chsh_value,
            'correlations': {
                'E(a,b)': result.correlation_ab,
                'E(a,b\')': result.correlation_ab_prime,
                'E(a\',b)': result.correlation_a_prime_b,
                'E(a\',b\')': result.correlation_a_prime_b_prime,
            },
            'violates_classical': bool(result.violates_classical),
            'confirms_quantum': bool(result.confirms_quantum),
            'statistically_significant': bool(result.statistically_significant),
            'num_measurements': result.measurements,
            'standard_error': result.standard_error,
            'p_value': result.p_value,
        }

    @staticmethod
    def quick_test(num_qubits: int = 2, num_measurements: int = 1000) -> Dict[str, Any]:
        """
        Quick Bell test with automatic state preparation

        Creates a Bell state and tests CHSH inequality.

        Args:
            num_qubits: Number of qubits (default: 2)
            num_measurements: Measurements per correlation

        Returns:
            CHSH test results
        """
        state = QuantumState(num_qubits)
        BellTest.create_bell_state(state, 0, 1, BellTest.PHI_PLUS)
        return BellTest.chsh_test(state, 0, 1, num_measurements)

    @staticmethod
    def mermin_ghz_test(state: QuantumState,
                        qubit_a: int, qubit_b: int, qubit_c: int,
                        num_measurements: int = 10000) -> Dict[str, Any]:
        """Mermin inequality on a 3-qubit GHZ state.

        Polynomial M = <XYY> + <YXY> + <YYX> - <XXX>; classical bound
        |M| <= 2, Tsirelson-style quantum bound |M| = 4.  Wraps
        ``bell_test_mermin_ghz`` (``src/algorithms/bell_tests.h:359``).
        The result struct reuses ``chsh_value`` for |M| and the four
        correlation fields for the {XYY, YXY, YYX, XXX} correlators
        in that order.

        Args:
            state: GHZ-prepared state on at least 3 qubits.
            qubit_a/b/c: Indices of the three measured qubits.
            num_measurements: Total measurement budget (split four
                              ways).

        Returns:
            Dict with ``mermin``, ``correlations``, classical /
            quantum bounds, and statistics flags.
        """
        result = _lib.bell_test_mermin_ghz(
            ctypes.byref(state._state),
            ctypes.c_int(qubit_a),
            ctypes.c_int(qubit_b),
            ctypes.c_int(qubit_c),
            ctypes.c_size_t(num_measurements),
            _get_default_entropy_ctx(),
        )
        return {
            'mermin': result.chsh_value,
            'correlations': {
                'XYY': result.correlation_ab,
                'YXY': result.correlation_ab_prime,
                'YYX': result.correlation_a_prime_b,
                'XXX': result.correlation_a_prime_b_prime,
            },
            'classical_bound': result.classical_bound,
            'quantum_bound': result.quantum_bound,
            'violates_classical': bool(result.violates_classical),
            'confirms_quantum': bool(result.confirms_quantum),
            'statistically_significant': bool(result.statistically_significant),
            'num_measurements': result.measurements,
            'standard_error': result.standard_error,
            'p_value': result.p_value,
        }

    @staticmethod
    def mermin_klyshko_test(state: QuantumState,
                             num_qubits: int,
                             num_measurements: int = 10000) -> float:
        """N-qubit Mermin-Klyshko Bell inequality, normalised so the
        classical (LHV) bound is 1 and the ideal GHZ quantum value is
        ``2 ** ((N-1) / 2)``.

        For N = 2 the returned value coincides with CHSH /
        (2 sqrt(2)); for N = 3 with Mermin / 4.  Wraps
        ``bell_test_mermin_klyshko``
        (``src/algorithms/bell_tests.h:380``).

        Args:
            state: N-qubit GHZ-prepared state.
            num_qubits: Number of qubits to test; uses qubit indices
                        ``0..num_qubits-1``.
            num_measurements: Total measurement budget for the
                              polynomial.

        Returns:
            The normalised |M_N| value; 0.0 on argument error.
        """
        return float(_lib.bell_test_mermin_klyshko(
            ctypes.byref(state._state),
            ctypes.c_size_t(num_qubits),
            ctypes.c_size_t(num_measurements),
            _get_default_entropy_ctx(),
        ))


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def run_vqe_h2(bond_distance: float = 0.74, num_layers: int = 2) -> Dict[str, Any]:
    """
    Quick VQE run for H2 molecule

    Args:
        bond_distance: H-H distance in Angstroms
        num_layers: Ansatz depth

    Returns:
        VQE result dictionary
    """
    vqe = VQE(num_qubits=2, num_layers=num_layers)
    return vqe.solve_h2(bond_distance)


def run_qaoa_maxcut(edges: List[Tuple[int, int]],
                    num_layers: int = 3) -> Dict[str, Any]:
    """
    Quick QAOA run for MaxCut

    Args:
        edges: Graph edges as (u, v) tuples
        num_layers: QAOA depth

    Returns:
        QAOA result dictionary
    """
    num_vertices = max(max(u, v) for u, v in edges) + 1
    qaoa = QAOA(num_qubits=num_vertices, num_layers=num_layers)
    return qaoa.solve_maxcut(edges)


def run_grover(num_qubits: int, marked_state: int) -> Dict[str, Any]:
    """
    Quick Grover search

    Args:
        num_qubits: Search space = 2^num_qubits
        marked_state: Target to find

    Returns:
        Grover result dictionary
    """
    grover = Grover(num_qubits)
    return grover.search(marked_state)


def run_bell_test(num_measurements: int = 10000) -> Dict[str, Any]:
    """
    Quick Bell test with optimal state

    Args:
        num_measurements: Statistics per correlation

    Returns:
        Bell test result dictionary
    """
    return BellTest.quick_test(num_measurements=num_measurements)
