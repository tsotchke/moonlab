"""
Moonlab Core - Full Python bindings for quantum simulator

Provides complete Pythonic interface to C quantum computing library
with measurement, entropy, and NumPy integration.
"""

import ctypes
import os
import numpy as np
import platform
import sys
from pathlib import Path
from typing import Optional, List, Tuple, Union

# Locate shared library. Name differs per platform:
#   macOS -> libquantumsim.dylib
#   Linux -> libquantumsim.so
#   Windows -> quantumsim.dll
if sys.platform == "darwin":
    _lib_names = ["libquantumsim.dylib", "libquantumsim.so"]
elif sys.platform == "win32":
    _lib_names = ["quantumsim.dll", "libquantumsim.dll"]
else:
    _lib_names = ["libquantumsim.so", "libquantumsim.dylib"]

# Search paths (checked in order).  Two env vars override: MOONLAB_LIB_PATH
# is a full path to libquantumsim.{dylib,so,dll}; MOONLAB_LIB_DIR is the
# directory containing it (parity with the Rust binding's MOONLAB_LIB_DIR
# convention).  The top-level repo root is four parents up from this file
# (bindings/python/moonlab/core.py -> repo root).  ../build is the
# canonical CMake out-of-tree build location.
_repo_root = Path(__file__).parent.parent.parent.parent
_search_paths = []
_env_path = os.environ.get("MOONLAB_LIB_PATH") or os.environ.get("MOONLAB_QUANTUMSIM_LIBRARY")
if _env_path:
    _search_paths.append(Path(_env_path).parent)
_env_dir = os.environ.get("MOONLAB_LIB_DIR")
if _env_dir:
    _search_paths.append(Path(_env_dir))
_search_paths += [
    # Platform wheels install the native library beside the package. Keep
    # this first so a wheel never accidentally binds an incompatible system
    # installation with the same SONAME.
    Path(__file__).parent / ".libs",
    _repo_root / "build_release",
    _repo_root / "build",
    _repo_root,
    Path(__file__).parent.parent.parent / "build",
    Path(__file__).parent.parent.parent,
    # System install locations: a pip-installed moonlab paired with a
    # Homebrew / .deb / make-install libquantumsim has no repo tree, so
    # the packaged library must be discoverable where those installers
    # put it.
    Path("/opt/homebrew/lib"),
    Path("/usr/local/lib"),
    Path("/usr/lib"),
]

_lib_path = None
for _dir in _search_paths:
    for _name in _lib_names:
        _candidate = _dir / _name
        if _candidate.exists():
            _lib_path = _candidate
            break
    if _lib_path is not None:
        break

_lib = None
_dll_directory = None
if _lib_path is not None:
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        _dll_directory = os.add_dll_directory(str(_lib_path.parent))
    _lib = ctypes.CDLL(str(_lib_path))
else:
    # Last resort: let the platform loader search its own path
    # (LD_LIBRARY_PATH / DYLD_FALLBACK_LIBRARY_PATH / ldconfig cache).
    for _name in _lib_names:
        try:
            _lib = ctypes.CDLL(_name)
            break
        except OSError:
            continue

if _lib is None:
    _tried = ", ".join(f"{d}/<{'|'.join(_lib_names)}>" for d in _search_paths)
    raise ImportError(
        f"Cannot find Moonlab shared library on {sys.platform}. "
        f"Install it (Homebrew: 'brew install tsotchke/moonlab/moonlab'; "
        f"Debian: the moonlab .deb) or build from source "
        f"('cmake -B build && cmake --build build'), "
        f"or set MOONLAB_LIB_DIR. Tried: {_tried}"
    )

# Complex number type matching C
class Complex(ctypes.Structure):
    _fields_ = [("real", ctypes.c_double), ("imag", ctypes.c_double)]
    
    def to_python(self):
        """Convert to Python complex"""
        return complex(self.real, self.imag)

# Quantum state structure (opaque in Python, managed in C)
class CQuantumState(ctypes.Structure):
    # Layout MUST match src/quantum/state.h exactly.  The previous
    # binding included four bogus fields (global_phase / entropy /
    # purity / fidelity) that don't exist in the C struct; they were
    # never read but caused a layout mismatch on writes (the C struct
    # is the source of truth; the Python view was simply wrong about
    # where measurement_outcomes etc. live in memory).
    #
    # With v1.1's gpu_state / gpu_backend fields appended in C, the
    # bogus fields became a hard problem: ctypes.byref(self._state)
    # passes Python's struct to C, but C writes past the Python end
    # when touching gpu_state.  Fixing the layout here was overdue.
    _fields_ = [
        ("num_qubits",            ctypes.c_size_t),
        ("state_dim",             ctypes.c_size_t),
        ("amplitudes",            ctypes.POINTER(Complex)),
        ("measurement_outcomes",  ctypes.POINTER(ctypes.c_uint64)),
        ("num_measurements",      ctypes.c_size_t),
        ("max_measurements",      ctypes.c_size_t),
        ("owns_memory",           ctypes.c_int),
        # v1.1 GPU arc -- opaque CUDA backing.
        ("gpu_state",             ctypes.c_void_p),
        ("gpu_backend",           ctypes.c_int),
    ]

# Measurement result
class CMeasurementResult(ctypes.Structure):
    _fields_ = [
        ("outcome", ctypes.c_int),
        ("probability", ctypes.c_double),
        ("entropy", ctypes.c_double),
    ]

# ============================================================================
# C FUNCTION SIGNATURES - Complete API
# ============================================================================

# State management
_lib.quantum_state_init.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_size_t]
_lib.quantum_state_init.restype = ctypes.c_int

_lib.quantum_state_free.argtypes = [ctypes.POINTER(CQuantumState)]
_lib.quantum_state_free.restype = None

# Heap-allocated-state deallocator.  quantum_state_free() only releases
# the buffers *inside* a quantum_state_t (amplitudes, measurement_outcomes,
# GPU backing); it does not free the struct itself.  States that Python
# stack-allocates (CQuantumState()) are torn down with quantum_state_free()
# alone.  States the C side heap-allocates for us (quantum_state_create_gpu)
# must be torn down with quantum_state_destroy(), which frees the buffers
# *and* the struct pointer -- calling quantum_state_free() on those would
# leak the outer allocation, and calling both would double-free the buffers.
_lib.quantum_state_destroy.argtypes = [ctypes.POINTER(CQuantumState)]
_lib.quantum_state_destroy.restype = None

# v1.1 GPU surface.  These are present in libquantumsim regardless of
# whether CUDA was compiled in -- the weak stub in state.c returns
# QS_ERROR_NOT_SUPPORTED (-7) when CUDA isn't available, the strong
# definition in state_gpu.cu allocates a real CUDA-backed state.
try:
    _lib.quantum_state_create_gpu.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(CQuantumState)),
    ]
    _lib.quantum_state_create_gpu.restype = ctypes.c_int

    _lib.quantum_state_sync_to_host.argtypes = [ctypes.POINTER(CQuantumState)]
    _lib.quantum_state_sync_to_host.restype = ctypes.c_int

    _lib.quantum_state_sync_from_host.argtypes = [ctypes.POINTER(CQuantumState)]
    _lib.quantum_state_sync_from_host.restype = ctypes.c_int
    _HAS_GPU_SYMBOLS = True
except AttributeError:
    # libquantumsim built from a pre-v1.1 source tree.
    _HAS_GPU_SYMBOLS = False

_lib.quantum_state_clone.argtypes = [ctypes.POINTER(CQuantumState), ctypes.POINTER(CQuantumState)]
_lib.quantum_state_clone.restype = ctypes.c_int

_lib.quantum_state_reset.argtypes = [ctypes.POINTER(CQuantumState)]
_lib.quantum_state_reset.restype = None

_lib.quantum_state_normalize.argtypes = [ctypes.POINTER(CQuantumState)]
_lib.quantum_state_normalize.restype = ctypes.c_int

# State from amplitudes
_lib.quantum_state_from_amplitudes.argtypes = [
    ctypes.POINTER(CQuantumState),
    ctypes.POINTER(Complex),
    ctypes.c_size_t
]
_lib.quantum_state_from_amplitudes.restype = ctypes.c_int

# Single-qubit gates
_lib.gate_hadamard.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.gate_hadamard.restype = ctypes.c_int

_lib.gate_pauli_x.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.gate_pauli_x.restype = ctypes.c_int

_lib.gate_pauli_y.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.gate_pauli_y.restype = ctypes.c_int

_lib.gate_pauli_z.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.gate_pauli_z.restype = ctypes.c_int

_lib.gate_s.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.gate_s.restype = ctypes.c_int

_lib.gate_s_dagger.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.gate_s_dagger.restype = ctypes.c_int

_lib.gate_t.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.gate_t.restype = ctypes.c_int

_lib.gate_t_dagger.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.gate_t_dagger.restype = ctypes.c_int

# Rotation gates
_lib.gate_rx.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_double]
_lib.gate_rx.restype = ctypes.c_int

_lib.gate_ry.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_double]
_lib.gate_ry.restype = ctypes.c_int

_lib.gate_rz.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_double]
_lib.gate_rz.restype = ctypes.c_int

_lib.gate_phase.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_double]
_lib.gate_phase.restype = ctypes.c_int

# Two-qubit gates
_lib.gate_cnot.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_int]
_lib.gate_cnot.restype = ctypes.c_int

_lib.gate_cz.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_int]
_lib.gate_cz.restype = ctypes.c_int

_lib.gate_swap.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_int]
_lib.gate_swap.restype = ctypes.c_int

_lib.gate_cphase.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_int, ctypes.c_double]
_lib.gate_cphase.restype = ctypes.c_int

_lib.gate_crx.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_int, ctypes.c_double]
_lib.gate_crx.restype = ctypes.c_int

_lib.gate_cry.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_int, ctypes.c_double]
_lib.gate_cry.restype = ctypes.c_int

_lib.gate_crz.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_int, ctypes.c_double]
_lib.gate_crz.restype = ctypes.c_int

# Three-qubit gates
_lib.gate_toffoli.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.gate_toffoli.restype = ctypes.c_int

# Measurement (requires entropy context - constructed below via
# quantum_entropy_ctx_create_hw, kept as a module-global).
_lib.quantum_measure_all_fast.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_void_p]
_lib.quantum_measure_all_fast.restype = ctypes.c_uint64

# Hardware-backed quantum entropy context (non-inline helpers added in
# 0.2.0).  Passing NULL for the ctx makes the C side return 0 for every
# measurement regardless of state, so we allocate a process-wide ctx and
# reuse it for every measure_all_fast call.
_lib.quantum_entropy_ctx_create_hw.argtypes = []
_lib.quantum_entropy_ctx_create_hw.restype = ctypes.c_void_p

_lib.quantum_entropy_ctx_destroy.argtypes = [ctypes.c_void_p]
_lib.quantum_entropy_ctx_destroy.restype = None

import atexit as _atexit

_DEFAULT_ENTROPY_CTX = None


def _get_default_entropy_ctx():
    """Lazily build (and cache) the hardware-backed quantum_entropy_ctx_t
    shared by every measure_all_fast() call on this process.

    This is deliberately deferred to first use rather than built at
    import time: quantum_entropy_ctx_create_hw() returns NULL on hosts
    with neither /dev/urandom nor RDSEED, which is rare but real (e.g.
    some minimal containers). Building it eagerly at module import would
    make ``import moonlab`` itself abort on exactly those hosts, even
    for callers who never touch measurement. Deferring means the module
    still imports there; only an actual measure_all_fast() call raises.
    """
    global _DEFAULT_ENTROPY_CTX
    if _DEFAULT_ENTROPY_CTX is None:
        ptr = _lib.quantum_entropy_ctx_create_hw()
        if not ptr:
            raise RuntimeError(
                "quantum_entropy_ctx_create_hw() returned NULL; no "
                "hardware entropy source available (no /dev/urandom, "
                "no RDSEED). measure_all_fast() cannot run on this host."
            )
        _DEFAULT_ENTROPY_CTX = ctypes.c_void_p(ptr)
        # Ensure the C-side ctx is released at interpreter shutdown.
        # atexit fires before ctypes tears down the library, which is
        # the safe order.
        _atexit.register(
            lambda: _lib.quantum_entropy_ctx_destroy(_DEFAULT_ENTROPY_CTX)
        )
    return _DEFAULT_ENTROPY_CTX

# State properties & bulk measurement helpers
_lib.quantum_state_get_probability.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_uint64]
_lib.quantum_state_get_probability.restype = ctypes.c_double

_lib.measurement_probability_distribution.argtypes = [
    ctypes.POINTER(CQuantumState),
    ctypes.POINTER(ctypes.c_double),
]
_lib.measurement_probability_distribution.restype = None

_lib.measurement_single_qubit.argtypes = [
    ctypes.POINTER(CQuantumState),
    ctypes.c_int,
    ctypes.c_double,
]
_lib.measurement_single_qubit.restype = ctypes.c_int

_lib.measurement_expectation_z.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.measurement_expectation_z.restype = ctypes.c_double

_lib.measurement_expectation_x.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.measurement_expectation_x.restype = ctypes.c_double

_lib.measurement_expectation_y.argtypes = [ctypes.POINTER(CQuantumState), ctypes.c_int]
_lib.measurement_expectation_y.restype = ctypes.c_double

# Entanglement metrics
_lib.entanglement_entropy_bipartition.argtypes = [
    ctypes.POINTER(CQuantumState),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
]
_lib.entanglement_entropy_bipartition.restype = ctypes.c_double

_lib.entanglement_concurrence_2qubit.argtypes = [ctypes.POINTER(CQuantumState)]
_lib.entanglement_concurrence_2qubit.restype = ctypes.c_double

_lib.entanglement_negativity_2qubit.argtypes = [ctypes.POINTER(CQuantumState)]
_lib.entanglement_negativity_2qubit.restype = ctypes.c_double

# ============================================================================
# PYTHON EXCEPTION
# ============================================================================

class QuantumError(Exception):
    """Exception raised for quantum computing errors."""

# ============================================================================
# QUANTUM STATE - Full Implementation
# ============================================================================

class QuantumState:
    """
    Quantum state vector simulation with full API
    
    Represents a pure quantum state |ψ⟩ = Σ αᵢ|i⟩ with up to 32 qubits.
    
    Features:
    - Complete universal gate set
    - Measurement with wavefunction collapse
    - State cloning and reset
    - NumPy integration for state vectors
    - Entropy tracking
    
    Args:
        num_qubits: Number of qubits (1-32)
        
    Example:
        >>> state = QuantumState(2)
        >>> state.h(0).cnot(0, 1)  # Bell state
        >>> probs = state.probabilities()
        >>> print(probs)
        [0.5, 0.0, 0.0, 0.5]  # |00⟩ and |11⟩ with 50% each
    """
    
    def __init__(self, num_qubits: int):
        if not 1 <= num_qubits <= 32:
            raise ValueError(f"num_qubits must be in [1, 32], got {num_qubits}")
            
        self.num_qubits = num_qubits
        self.state_dim = 1 << num_qubits
        self._state = CQuantumState()
        
        result = _lib.quantum_state_init(ctypes.byref(self._state), num_qubits)
        if result != 0:
            raise QuantumError(f"Failed to initialize quantum state: error code {result}")
    
    def __del__(self):
        """Free C quantum state resources"""
        if not hasattr(self, '_state'):
            return
        heap_ptr = getattr(self, '_heap_ptr', None)
        if heap_ptr is not None:
            # Adopted from quantum_state_create_gpu(): the C side
            # heap-allocated the quantum_state_t struct, so it must be
            # torn down with quantum_state_destroy() (frees the GPU/host
            # buffers *and* the struct). quantum_state_free() alone would
            # leak the heap allocation.
            _lib.quantum_state_destroy(heap_ptr)
        else:
            _lib.quantum_state_free(ctypes.byref(self._state))
    
    def __repr__(self):
        return f"QuantumState(num_qubits={self.num_qubits}, dim={self.state_dim})"
    
    # ========================================================================
    # State Operations
    # ========================================================================
    
    # ========================================================================
    # GPU-backed construction (v1.1) -- the existing gate methods
    # below transparently dispatch to CUDA when self._state.gpu_state
    # is non-NULL, so post-construction the API is identical to a CPU
    # state.  Call sync_to_host() before reading the amplitudes array.
    # ========================================================================

    @classmethod
    def create_gpu(cls, num_qubits: int) -> 'QuantumState':
        """Create a quantum state with amplitudes living on a CUDA GPU.

        After this returns, every gate call (e.g. state.h(0), state.cnot(0,1))
        transparently dispatches to the appropriate CUDA kernel rather than
        touching the host amplitudes buffer.  Call sync_to_host() to refresh
        the host view before reading state.amplitudes.

        Raises QuantumError if libquantumsim was built without
        QSIM_ENABLE_CUDA, or if no compatible NVIDIA device is visible.

        Args:
            num_qubits: 1..31

        Example:
            >>> s = QuantumState.create_gpu(10)
            >>> s.h(0).cnot(0, 1)
            >>> s.sync_to_host()
            >>> probs = s.probabilities()
        """
        if not 1 <= num_qubits <= 31:
            raise ValueError(f"num_qubits must be in [1, 31] for GPU state, got {num_qubits}")
        if not _HAS_GPU_SYMBOLS:
            raise QuantumError(
                "GPU surface unavailable: libquantumsim was built without "
                "the v1.1 GPU symbols (quantum_state_create_gpu).  Rebuild "
                "with -DQSIM_ENABLE_CUDA=ON."
            )

        out_ptr = ctypes.POINTER(CQuantumState)()
        rc = _lib.quantum_state_create_gpu(num_qubits, ctypes.byref(out_ptr))
        if rc != 0:
            raise QuantumError(
                f"quantum_state_create_gpu failed: error code {rc} "
                f"(-7 = QS_ERROR_NOT_SUPPORTED, typically means no CUDA "
                f"device or library built without QSIM_ENABLE_CUDA)"
            )

        # Adopt the C-allocated state into a Python instance.  The C side
        # malloc'd the struct; we own it on the Python side now.  Mirror
        # the layout into a stack-allocated CQuantumState so the gate
        # methods can call ctypes.byref(self._state) consistently with
        # the CPU code path.
        inst = cls.__new__(cls)
        inst.num_qubits = num_qubits
        inst.state_dim  = 1 << num_qubits
        inst._state     = out_ptr.contents
        # The C struct was heap-allocated by quantum_state_create_gpu.
        # Keep a reference to the original pointer so we can free it
        # correctly in __del__ via quantum_state_destroy (which frees
        # both gpu and host buffers).
        inst._heap_ptr  = out_ptr
        return inst

    def sync_to_host(self) -> 'QuantumState':
        """Copy GPU amplitudes back into the host buffer.  No-op for CPU states.

        Call this before reading state.amplitudes, probabilities(), etc.
        on a GPU-backed state -- otherwise the host buffer is stale.
        Returns self for chaining.
        """
        if _HAS_GPU_SYMBOLS:
            rc = _lib.quantum_state_sync_to_host(ctypes.byref(self._state))
            if rc != 0:
                raise QuantumError(f"sync_to_host failed: error code {rc}")
        return self

    def sync_from_host(self) -> 'QuantumState':
        """Push host amplitudes back into GPU memory.  No-op for CPU states.

        Use after directly mutating state.amplitudes from Python (e.g. to
        seed the GPU state from a precomputed wavefunction).  Returns
        self for chaining.
        """
        if _HAS_GPU_SYMBOLS:
            rc = _lib.quantum_state_sync_from_host(ctypes.byref(self._state))
            if rc != 0:
                raise QuantumError(f"sync_from_host failed: error code {rc}")
        return self

    @property
    def is_gpu(self) -> bool:
        """True iff this state's amplitudes live on a CUDA GPU."""
        return bool(self._state.gpu_state)

    def clone(self) -> 'QuantumState':
        """Create deep copy of quantum state"""
        new_state = QuantumState.__new__(QuantumState)
        new_state.num_qubits = self.num_qubits
        new_state.state_dim = self.state_dim
        new_state._state = CQuantumState()
        
        err = _lib.quantum_state_clone(ctypes.byref(new_state._state), ctypes.byref(self._state))
        if err != 0:
            raise QuantumError(f"Failed to clone quantum state: error code {err}")
        
        return new_state
    
    def reset(self) -> 'QuantumState':
        """Reset to |0...0⟩ state"""
        _lib.quantum_state_reset(ctypes.byref(self._state))
        return self
    
    def normalize(self) -> 'QuantumState':
        """Normalize state vector"""
        _lib.quantum_state_normalize(ctypes.byref(self._state))
        return self
    
    # ========================================================================
    # Single-Qubit Gates
    # ========================================================================
    
    def h(self, qubit: int) -> 'QuantumState':
        """Hadamard gate: creates superposition"""
        result = _lib.gate_hadamard(ctypes.byref(self._state), qubit)
        if result != 0:
            raise QuantumError(f"Hadamard gate failed on qubit {qubit}")
        return self
    
    def x(self, qubit: int) -> 'QuantumState':
        """Pauli-X gate: bit flip"""
        result = _lib.gate_pauli_x(ctypes.byref(self._state), qubit)
        if result != 0:
            raise QuantumError(f"Pauli-X gate failed on qubit {qubit}")
        return self
    
    def y(self, qubit: int) -> 'QuantumState':
        """Pauli-Y gate"""
        result = _lib.gate_pauli_y(ctypes.byref(self._state), qubit)
        if result != 0:
            raise QuantumError(f"Pauli-Y gate failed on qubit {qubit}")
        return self
    
    def z(self, qubit: int) -> 'QuantumState':
        """Pauli-Z gate: phase flip"""
        result = _lib.gate_pauli_z(ctypes.byref(self._state), qubit)
        if result != 0:
            raise QuantumError(f"Pauli-Z gate failed on qubit {qubit}")
        return self
    
    def s(self, qubit: int) -> 'QuantumState':
        """S gate (√Z)"""
        result = _lib.gate_s(ctypes.byref(self._state), qubit)
        if result != 0:
            raise QuantumError(f"S gate failed on qubit {qubit}")
        return self
    
    def sdg(self, qubit: int) -> 'QuantumState':
        """S† gate (inverse S)"""
        result = _lib.gate_s_dagger(ctypes.byref(self._state), qubit)
        if result != 0:
            raise QuantumError(f"S† gate failed on qubit {qubit}")
        return self
    
    def t(self, qubit: int) -> 'QuantumState':
        """T gate (π/8 gate)"""
        result = _lib.gate_t(ctypes.byref(self._state), qubit)
        if result != 0:
            raise QuantumError(f"T gate failed on qubit {qubit}")
        return self
    
    def tdg(self, qubit: int) -> 'QuantumState':
        """T† gate (inverse T)"""
        result = _lib.gate_t_dagger(ctypes.byref(self._state), qubit)
        if result != 0:
            raise QuantumError(f"T† gate failed on qubit {qubit}")
        return self
    
    # ========================================================================
    # Rotation Gates
    # ========================================================================
    
    def rx(self, qubit: int, angle: float) -> 'QuantumState':
        """Rotation around X axis"""
        result = _lib.gate_rx(ctypes.byref(self._state), qubit, float(angle))
        if result != 0:
            raise QuantumError(f"RX gate failed on qubit {qubit}")
        return self
    
    def ry(self, qubit: int, angle: float) -> 'QuantumState':
        """Rotation around Y axis"""
        result = _lib.gate_ry(ctypes.byref(self._state), qubit, float(angle))
        if result != 0:
            raise QuantumError(f"RY gate failed on qubit {qubit}")
        return self
    
    def rz(self, qubit: int, angle: float) -> 'QuantumState':
        """Rotation around Z axis"""
        result = _lib.gate_rz(ctypes.byref(self._state), qubit, float(angle))
        if result != 0:
            raise QuantumError(f"RZ gate failed on qubit {qubit}")
        return self
    
    def phase(self, qubit: int, angle: float) -> 'QuantumState':
        """Phase gate: |0⟩→|0⟩, |1⟩→exp(iθ)|1⟩"""
        result = _lib.gate_phase(ctypes.byref(self._state), qubit, float(angle))
        if result != 0:
            raise QuantumError(f"Phase gate failed on qubit {qubit}")
        return self
    
    # ========================================================================
    # Two-Qubit Gates
    # ========================================================================
    
    def cnot(self, control: int, target: int) -> 'QuantumState':
        """CNOT gate: controlled-NOT"""
        result = _lib.gate_cnot(ctypes.byref(self._state), control, target)
        if result != 0:
            raise QuantumError(f"CNOT gate failed on qubits ({control}, {target})")
        return self
    
    def cx(self, control: int, target: int) -> 'QuantumState':
        """CX gate (alias for CNOT)"""
        return self.cnot(control, target)
    
    def cz(self, control: int, target: int) -> 'QuantumState':
        """CZ gate: controlled-Z"""
        result = _lib.gate_cz(ctypes.byref(self._state), control, target)
        if result != 0:
            raise QuantumError(f"CZ gate failed on qubits ({control}, {target})")
        return self
    
    def swap(self, qubit1: int, qubit2: int) -> 'QuantumState':
        """SWAP gate: swaps two qubits"""
        result = _lib.gate_swap(ctypes.byref(self._state), qubit1, qubit2)
        if result != 0:
            raise QuantumError(f"SWAP gate failed on qubits ({qubit1}, {qubit2})")
        return self
    
    def cphase(self, control: int, target: int, angle: float) -> 'QuantumState':
        """Controlled phase gate"""
        result = _lib.gate_cphase(ctypes.byref(self._state), control, target, float(angle))
        if result != 0:
            raise QuantumError(f"CPhase gate failed on qubits ({control}, {target})")
        return self

    def crx(self, control: int, target: int, angle: float) -> 'QuantumState':
        """Controlled-RX rotation gate"""
        result = _lib.gate_crx(ctypes.byref(self._state), control, target, float(angle))
        if result != 0:
            raise QuantumError(f"CRX gate failed on qubits ({control}, {target})")
        return self

    def cry(self, control: int, target: int, angle: float) -> 'QuantumState':
        """Controlled-RY rotation gate"""
        result = _lib.gate_cry(ctypes.byref(self._state), control, target, float(angle))
        if result != 0:
            raise QuantumError(f"CRY gate failed on qubits ({control}, {target})")
        return self

    def crz(self, control: int, target: int, angle: float) -> 'QuantumState':
        """Controlled-RZ rotation gate"""
        result = _lib.gate_crz(ctypes.byref(self._state), control, target, float(angle))
        if result != 0:
            raise QuantumError(f"CRZ gate failed on qubits ({control}, {target})")
        return self
    
    # ========================================================================
    # Three-Qubit Gates
    # ========================================================================
    
    def toffoli(self, control1: int, control2: int, target: int) -> 'QuantumState':
        """Toffoli gate (CCNOT)"""
        result = _lib.gate_toffoli(ctypes.byref(self._state), control1, control2, target)
        if result != 0:
            raise QuantumError(f"Toffoli gate failed")
        return self
    
    def ccx(self, control1: int, control2: int, target: int) -> 'QuantumState':
        """CCX gate (alias for Toffoli)"""
        return self.toffoli(control1, control2, target)
    
    # ========================================================================
    # State Queries
    # ========================================================================
    
    def probability(self, basis_state: int) -> float:
        """Get probability of measuring basis state"""
        if basis_state < 0 or basis_state >= self.state_dim:
            raise ValueError(f"basis_state must be in [0, {self.state_dim})")

        # quantum_state_get_probability() reads state->amplitudes
        # directly; on a GPU-backed state that host buffer is stale
        # until synced.
        if self.is_gpu:
            self.sync_to_host()

        return _lib.quantum_state_get_probability(
            ctypes.byref(self._state), ctypes.c_uint64(basis_state)
        )

    def _amplitudes_view(self) -> np.ndarray:
        """Zero-copy NumPy complex128 view directly over C state->amplitudes."""
        if not self._state.amplitudes or self.state_dim == 0:
            return np.empty(0, dtype=np.complex128)
        buf_type = ctypes.c_double * (2 * self.state_dim)
        raw_ptr = ctypes.cast(self._state.amplitudes, ctypes.POINTER(buf_type))
        return np.ctypeslib.as_array(raw_ptr.contents).view(np.complex128)

    def amplitudes_view(self) -> np.ndarray:
        """Return a zero-copy NumPy complex128 view of the host amplitude buffer.

        Note: The returned view aliases this state's C memory and must not be
        used after this ``QuantumState`` is destroyed.
        """
        if self.is_gpu:
            self.sync_to_host()
        return self._amplitudes_view()

    def probabilities(self) -> np.ndarray:
        """Get probability distribution as NumPy array via bulk C kernel."""
        if self.is_gpu:
            self.sync_to_host()
        probs = np.empty(self.state_dim, dtype=np.float64)
        _lib.measurement_probability_distribution(
            ctypes.byref(self._state),
            probs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return probs

    def get_statevector(self) -> np.ndarray:
        """
        Get state vector as NumPy array of complex amplitudes

        Returns:
            Complex NumPy array of shape (2^num_qubits,)
        """
        # Host amplitudes are stale for a GPU-backed state until synced.
        if self.is_gpu:
            self.sync_to_host()

        return self._amplitudes_view().copy()

    def expectation_z(self, qubit: int) -> float:
        """Exact Pauli-Z expectation <psi|Z_q|psi> in [-1, 1] via C kernel."""
        if not 0 <= qubit < self.num_qubits:
            raise ValueError(f"qubit must be in [0, {self.num_qubits}), got {qubit}")
        return float(_lib.measurement_expectation_z(ctypes.byref(self._state), int(qubit)))

    def expectation_x(self, qubit: int) -> float:
        """Exact Pauli-X expectation <psi|X_q|psi> in [-1, 1] via C kernel."""
        if not 0 <= qubit < self.num_qubits:
            raise ValueError(f"qubit must be in [0, {self.num_qubits}), got {qubit}")
        return float(_lib.measurement_expectation_x(ctypes.byref(self._state), int(qubit)))

    def expectation_y(self, qubit: int) -> float:
        """Exact Pauli-Y expectation <psi|Y_q|psi> in [-1, 1] via C kernel."""
        if not 0 <= qubit < self.num_qubits:
            raise ValueError(f"qubit must be in [0, {self.num_qubits}), got {qubit}")
        return float(_lib.measurement_expectation_y(ctypes.byref(self._state), int(qubit)))
    
    # ========================================================================
    # Utility Methods
    # ========================================================================
    
    def measure_all_fast(self) -> int:
        """
        Fast measurement of all qubits simultaneously.

        Returns:
            Measured basis state index (0 to 2^n - 1)

        Note: This collapses the wavefunction to the measured state.

        The process-wide hardware-entropy context (lazily created on
        first use; see ``_get_default_entropy_ctx()``) is threaded
        through so the C side samples from the actual amplitudes rather
        than returning 0 as it did for a NULL ctx.
        """
        outcome = _lib.quantum_measure_all_fast(
            ctypes.byref(self._state),
            _get_default_entropy_ctx(),
        )

        # C side already collapsed the amplitudes to the outcome basis
        # state via memset + unit amplitude, so we only need to return.
        return int(outcome)

    def entanglement_entropy(self, subsystem_qubits) -> float:
        """Von Neumann entropy of the reduced density matrix on the given
        subsystem. subsystem_qubits is an iterable of qubit indices."""
        qubits = list(subsystem_qubits)
        arr = (ctypes.c_int * len(qubits))(*qubits)
        return float(_lib.entanglement_entropy_bipartition(
            ctypes.byref(self._state), arr, len(qubits)))

    def concurrence(self) -> float:
        """2-qubit pure-state concurrence in [0, 1]. Raises for n != 2."""
        if self.num_qubits != 2:
            raise QuantumError("concurrence requires a 2-qubit state")
        return float(_lib.entanglement_concurrence_2qubit(
            ctypes.byref(self._state)))

    def negativity(self) -> float:
        """2-qubit pure-state negativity N = C/2 in [0, 1/2]."""
        if self.num_qubits != 2:
            raise QuantumError("negativity requires a 2-qubit state")
        return float(_lib.entanglement_negativity_2qubit(
            ctypes.byref(self._state)))


# ============================================================================
# STATIC GATE INTERFACE
# ============================================================================

class Gates:
    """
    Quantum gate operations - static interface
    
    Provides capital-letter gate names for Qiskit-like syntax.
    """
    
    @staticmethod
    def H(state: QuantumState, qubit: int) -> QuantumState:
        """Hadamard gate"""
        return state.h(qubit)
    
    @staticmethod
    def X(state: QuantumState, qubit: int) -> QuantumState:
        """Pauli-X gate"""
        return state.x(qubit)
    
    @staticmethod
    def Y(state: QuantumState, qubit: int) -> QuantumState:
        """Pauli-Y gate"""
        return state.y(qubit)
    
    @staticmethod
    def Z(state: QuantumState, qubit: int) -> QuantumState:
        """Pauli-Z gate"""
        return state.z(qubit)
    
    @staticmethod
    def S(state: QuantumState, qubit: int) -> QuantumState:
        """S gate"""
        return state.s(qubit)
    
    @staticmethod
    def T(state: QuantumState, qubit: int) -> QuantumState:
        """T gate"""
        return state.t(qubit)
    
    @staticmethod
    def CNOT(state: QuantumState, control: int, target: int) -> QuantumState:
        """CNOT gate"""
        return state.cnot(control, target)
    
    @staticmethod
    def CX(state: QuantumState, control: int, target: int) -> QuantumState:
        """CX gate (alias)"""
        return state.cnot(control, target)
    
    @staticmethod
    def CZ(state: QuantumState, control: int, target: int) -> QuantumState:
        """CZ gate"""
        return state.cz(control, target)
    
    @staticmethod
    def SWAP(state: QuantumState, qubit1: int, qubit2: int) -> QuantumState:
        """SWAP gate"""
        return state.swap(qubit1, qubit2)
    
    @staticmethod
    def Toffoli(state: QuantumState, c1: int, c2: int, target: int) -> QuantumState:
        """Toffoli gate"""
        return state.toffoli(c1, c2, target)
    
    @staticmethod
    def RX(state: QuantumState, qubit: int, angle: float) -> QuantumState:
        """RX rotation"""
        return state.rx(qubit, angle)
    
    @staticmethod
    def RY(state: QuantumState, qubit: int, angle: float) -> QuantumState:
        """RY rotation"""
        return state.ry(qubit, angle)
    
    @staticmethod
    def RZ(state: QuantumState, qubit: int, angle: float) -> QuantumState:
        """RZ rotation"""
        return state.rz(qubit, angle)


# ============================================================================
# MEASUREMENT
# ============================================================================

class Measurement:
    """Quantum measurement operations with proper entropy handling"""

    @staticmethod
    def measure(state: QuantumState, qubit: int) -> int:
        """
        Measure single qubit in computational basis

        Returns:
            Measurement outcome (0 or 1)

        Note: Collapses wavefunction to the post-measurement state
        """
        if not 0 <= qubit < state.num_qubits:
            raise ValueError(f"qubit must be in [0, {state.num_qubits}), got {qubit}")

        # Draw high-resolution uniform random value in [0, 1)
        try:
            import secrets
            random_val = secrets.randbits(53) / float(1 << 53)
        except ImportError:
            random_val = float(np.random.random())

        # Delegate projection, collapse, renormalization, and GPU sync to C bulk helper.
        outcome = int(
            _lib.measurement_single_qubit(
                ctypes.byref(state._state), int(qubit), float(random_val)
            )
        )
        if outcome < 0:
            raise QuantumError(f"Single-qubit measurement failed on qubit {qubit} (rc={outcome})")

        return outcome

    @staticmethod
    def measure_all(state: QuantumState) -> int:
        """
        Measure all qubits simultaneously

        Returns:
            Basis state index (0 to 2^n - 1)
        """
        return state.measure_all_fast()

    @staticmethod
    def measure_z(state: QuantumState, qubit: int) -> int:
        """Measure qubit in Z basis (computational basis)"""
        return Measurement.measure(state, qubit)

    @staticmethod
    def measure_x(state: QuantumState, qubit: int) -> int:
        """
        Measure qubit in X basis

        Applies H, measures in Z, applies H again.
        """
        state.h(qubit)
        outcome = Measurement.measure(state, qubit)
        state.h(qubit)
        return outcome

    @staticmethod
    def measure_y(state: QuantumState, qubit: int) -> int:
        """
        Measure qubit in Y basis

        Applies S†H, measures in Z, applies HS.
        """
        state.sdg(qubit)
        state.h(qubit)
        outcome = Measurement.measure(state, qubit)
        state.h(qubit)
        state.s(qubit)
        return outcome


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_bell_state(qubit_a: int = 0, qubit_b: int = 1) -> QuantumState:
    """
    Create Bell state (maximally entangled pair)
    
    |Φ+⟩ = (|00⟩ + |11⟩)/√2
    """
    state = QuantumState(max(qubit_a, qubit_b) + 1)
    state.h(qubit_a).cnot(qubit_a, qubit_b)
    return state


def create_ghz_state(num_qubits: int) -> QuantumState:
    """
    Create GHZ state (multi-qubit entanglement)
    
    |GHZ⟩ = (|00...0⟩ + |11...1⟩)/√2
    """
    state = QuantumState(num_qubits)
    state.h(0)
    for i in range(num_qubits - 1):
        state.cnot(i, i + 1)
    return state


def statevector_to_numpy(state: QuantumState) -> np.ndarray:
    """Convert quantum state to NumPy array"""
    return state.get_statevector()


def numpy_to_statevector(amplitudes: np.ndarray, normalize: bool = True) -> QuantumState:
    """
    Create quantum state from NumPy array

    Args:
        amplitudes: Complex array of amplitudes
        normalize: Whether to normalize the state

    Returns:
        QuantumState initialized with given amplitudes
    """
    amps = np.ascontiguousarray(amplitudes, dtype=np.complex128).ravel()
    dim = amps.size
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Array size {dim} is not a power of 2 (>= 2)")
    num_qubits = int(dim.bit_length() - 1)

    # Normalize if requested
    if normalize:
        norm = float(np.linalg.norm(amps))
        if norm > 1e-10:
            amps = np.ascontiguousarray(amps / norm, dtype=np.complex128)

    # Create state object and copy directly from contiguous complex128 buffer
    state = QuantumState(num_qubits)
    ret = _lib.quantum_state_from_amplitudes(
        ctypes.byref(state._state),
        amps.ctypes.data_as(ctypes.POINTER(Complex)),
        ctypes.c_size_t(dim)
    )

    if ret != 0:
        raise QuantumError(f"Failed to set state amplitudes (error code: {ret})")

    return state
