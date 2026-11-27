"""
Moonlab PyTorch Integration - Quantum Layers with Autograd

Provides differentiable quantum layers for PyTorch neural networks.
Uses parameter shift rule for exact quantum gradients.

Features:
- QuantumLayer: Parameterized quantum circuit as PyTorch layer
- Automatic differentiation via parameter shift rule
- Seamless integration with torch.nn.Module
- GPU-compatible (quantum computation on CPU, gradients cached)

Example:
    >>> import torch
    >>> from moonlab.torch_layer import QuantumLayer
    >>>
    >>> model = torch.nn.Sequential(
    ...     torch.nn.Linear(4, 8),
    ...     QuantumLayer(num_qubits=8, depth=2),
    ...     torch.nn.Linear(8, 2)
    ... )
    >>>
    >>> output = model(torch.randn(32, 4))  # Batch of 32
    >>> loss = criterion(output, target)
    >>> loss.backward()  # Quantum gradients computed automatically!

References:
- Mitarai et al., Phys. Rev. A 98, 032309 (2018) - Parameter shift rule
- Schuld et al., Phys. Rev. A 99, 032331 (2019) - Quantum gradients
- Farhi & Neven, arXiv:1802.06002 (2018) - Quantum neural networks
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Callable, List, Tuple
from .core import QuantumState
from .diff import DiffCircuit, PauliTerm, OBS_Z
from .ml_substrate import BatchedAdjointQNN

logger = logging.getLogger(__name__)


# ============================================================================
# UNIFORMLY CONTROLLED ROTATIONS & EXACT MOTTONEN AMPLITUDE ENCODING
# ============================================================================

def _gray_code_transform(angles: np.ndarray) -> np.ndarray:
    """Compute Möttönen et al. (2005) Gray-code Walsh-Hadamard transform."""
    m = len(angles)
    if m == 1:
        return angles.astype(np.float64, copy=True)
    idx = np.arange(m, dtype=np.int64)
    gray = idx ^ (idx >> 1)
    # Parity matrix M[i, j] = (-1)^popcount(gray[i] & j) / m
    bits = gray[:, None] & idx[None, :]
    # Fast vectorized popcount via bit shifts (m <= 2^20)
    parity = np.zeros_like(bits)
    tmp = bits.copy()
    while np.any(tmp):
        parity ^= (tmp & 1)
        tmp >>= 1
    signs = 1.0 - 2.0 * parity
    return (signs @ angles.astype(np.float64)) / float(m)


def _apply_uniformly_controlled_rotation(
    target_obj,
    axis: str,
    controls: List[int],
    target: int,
    angles: np.ndarray,
) -> None:
    """Apply a uniformly controlled RY or RZ rotation using exact Gray-code CNOT decomposition.

    Works on either ``QuantumState`` or ``DiffCircuit`` (both expose ``ry``, ``rz``, ``cnot``).
    ``controls`` is ordered from MSB to LSB corresponding to the bits of the angle index.
    """
    k = len(controls)
    rot = target_obj.ry if axis == "y" else target_obj.rz
    if k == 0:
        theta = float(angles[0])
        if abs(theta) > 1e-15:
            rot(target, theta)
        return

    thetas = _gray_code_transform(angles)
    m = 1 << k
    for i in range(m):
        theta = float(thetas[i])
        if abs(theta) > 1e-15:
            rot(target, theta)
        g_curr = i ^ (i >> 1)
        g_next = ((i + 1) % m) ^ (((i + 1) % m) >> 1)
        diff = g_curr ^ g_next
        bit_pos = int(diff.bit_length() - 1)  # 0 = LSB control, k-1 = MSB control
        ctrl_qubit = controls[k - 1 - bit_pos]
        target_obj.cnot(ctrl_qubit, target)


def _amplitude_encoding_circuit(state, amplitudes: np.ndarray):
    """
    Encode arbitrary normalized real or complex amplitudes into a quantum state
    using the exact Möttönen et al. (2005) uniformly controlled rotation cascade.

    Reference: Möttönen et al., "Transformation of quantum states using
    uniformly controlled rotations", Quant. Inf. Comp. 5, 467 (2005).

    Supports both ``QuantumState`` and ``DiffCircuit`` targets, preserves all
    controlled rotations at every level (zero dropped controls), and encodes
    both magnitudes (via uniformly controlled RY) and relative phases/signs
    (via uniformly controlled RZ).
    """
    n = state.num_qubits
    N = 1 << n

    amps = np.asarray(amplitudes, dtype=np.complex128).ravel()
    if amps.size < N:
        amps = np.pad(amps, (0, N - amps.size))
    elif amps.size > N:
        amps = amps[:N]

    norm = float(np.linalg.norm(amps))
    if norm <= 1e-12:
        return
    amps = amps / norm

    mags = np.abs(amps)
    phases = np.angle(amps)

    # 1. Magnitude tree: uniformly controlled RY from MSB (n - 1) down to LSB (0)
    #    Bit q of basis index i is (i >> q) & 1, so MSB is qubit (n - 1).
    for level in range(n):
        target_qubit = n - 1 - level
        controls = [n - 1 - c for c in range(level)]
        num_blocks = 1 << level
        block_size = N >> level
        half = block_size >> 1
        reshaped = mags.reshape(num_blocks, 2, half)
        left_norms = np.linalg.norm(reshaped[:, 0, :], axis=1)
        right_norms = np.linalg.norm(reshaped[:, 1, :], axis=1)
        betas = 2.0 * np.arctan2(right_norms, left_norms)
        _apply_uniformly_controlled_rotation(state, "y", controls, target_qubit, betas)

    # 2. Phase cascade: uniformly controlled RZ from LSB (0) up to MSB (n - 1)
    #    encodes signs and complex phases exactly up to global phase.
    if np.any(np.abs(phases) > 1e-12):
        cur_phases = phases.copy()
        for rev_level in range(n - 1, -1, -1):
            target_qubit = n - 1 - rev_level
            controls = [n - 1 - c for c in range(rev_level)]
            pairs = cur_phases.reshape(-1, 2)
            alphas = pairs[:, 1] - pairs[:, 0]
            _apply_uniformly_controlled_rotation(state, "z", controls, target_qubit, alphas)
            cur_phases = 0.5 * (pairs[:, 0] + pairs[:, 1])


# ============================================================================
# QUANTUM GRADIENT COMPUTATION (C Reverse-Mode Adjoint & Parameter-Shift)
# ============================================================================

class _AdjointQuantumLayerFn(torch.autograd.Function):
    """Autograd bridge delegating QuantumLayer forward + exact backward to Moonlab C adjoint."""

    @staticmethod
    def forward(ctx, inputs, params, num_qubits, depth, encoding, measurement):
        ctx.num_qubits = int(num_qubits)
        ctx.depth = int(depth)
        ctx.encoding = encoding
        ctx.measurement = measurement
        ctx.save_for_backward(inputs, params)

        x_np = inputs.detach().cpu().to(torch.float64).numpy()
        p_np = params.detach().cpu().to(torch.float64).numpy()
        squeeze_batch = (x_np.ndim == 1)
        if squeeze_batch:
            x_np = x_np[None, :]

        batch_size = x_np.shape[0]
        out_np = np.empty((batch_size, ctx.num_qubits), dtype=np.float64)

        for b in range(batch_size):
            circ = _build_diff_circuit(ctx.num_qubits, ctx.depth, ctx.encoding, x_np[b], p_np)
            st = QuantumState(ctx.num_qubits)
            circ.forward(st)
            if ctx.measurement == "expectation":
                for q in range(ctx.num_qubits):
                    out_np[b, q] = st.expectation_z(q)
            elif ctx.measurement == "samples":
                qubit_avgs = _sample_quantum_state(st, num_samples=100)
                out_np[b] = 2.0 * qubit_avgs - 1.0
            else:
                raise ValueError(f"Unknown measurement: {ctx.measurement}")

        res = torch.from_numpy(out_np[0] if squeeze_batch else out_np).to(
            device=inputs.device, dtype=inputs.dtype
        )
        return res

    @staticmethod
    def backward(ctx, grad_output):
        inputs, params = ctx.saved_tensors
        x_np = inputs.detach().cpu().to(torch.float64).numpy()
        p_np = params.detach().cpu().to(torch.float64).numpy()
        g_np = grad_output.detach().cpu().to(torch.float64).numpy()

        squeeze_batch = (x_np.ndim == 1)
        if squeeze_batch:
            x_np = x_np[None, :]
            g_np = g_np[None, :]

        batch_size = x_np.shape[0]
        need_x = ctx.needs_input_grad[0]
        need_p = ctx.needs_input_grad[1]
        grad_x_np = np.zeros_like(x_np) if need_x else None
        grad_p_np = np.zeros_like(p_np) if need_p else None

        n_var_params = ctx.num_qubits * ctx.depth * 3

        for b in range(batch_size):
            circ = _build_diff_circuit(ctx.num_qubits, ctx.depth, ctx.encoding, x_np[b], p_np)
            st = QuantumState(ctx.num_qubits)
            circ.forward(st)
            terms = [
                PauliTerm(float(g_np[b, q]), [q], [OBS_Z])
                for q in range(ctx.num_qubits)
            ]
            # Exact O(1)-pass C reverse-mode adjoint gradient over every parametric gate!
            tape_grad = circ.backward_pauli_sum(st, terms)

            if need_p:
                # Variational parameters occupy the final n_var_params slots on the tape.
                grad_p_np += tape_grad[-n_var_params:]

            if need_x:
                if ctx.encoding == "angle":
                    n_in = min(ctx.num_qubits, x_np.shape[1])
                    grad_x_np[b, :n_in] = tape_grad[:n_in]
                elif ctx.encoding == "iqp":
                    n_in = min(ctx.num_qubits, x_np.shape[1])
                    # Single-qubit RZ(x_i) slots are [0 .. n_in - 1]
                    grad_x_np[b, :n_in] += tape_grad[:n_in]
                    # Two-qubit ZZ(x_i * x_j) slots follow in (i < j) order
                    slot = n_in
                    for i in range(min(ctx.num_qubits - 1, x_np.shape[1])):
                        for j in range(i + 1, n_in):
                            d_angle = tape_grad[slot]
                            grad_x_np[b, i] += d_angle * x_np[b, j]
                            grad_x_np[b, j] += d_angle * x_np[b, i]
                            slot += 1
                else:
                    # Amplitude encoding maps x -> Möttönen angles nonlinearly; use central difference for grad_inputs.
                    eps = 1e-4
                    n_feat = min(1 << ctx.num_qubits, x_np.shape[1])
                    for i in range(n_feat):
                        x_plus = x_np[b].copy()
                        x_plus[i] += eps
                        c_p = _build_diff_circuit(ctx.num_qubits, ctx.depth, ctx.encoding, x_plus, p_np)
                        s_p = QuantumState(ctx.num_qubits)
                        c_p.forward(s_p)
                        e_p = sum(float(g_np[b, q]) * s_p.expectation_z(q) for q in range(ctx.num_qubits))

                        x_minus = x_np[b].copy()
                        x_minus[i] -= eps
                        c_m = _build_diff_circuit(ctx.num_qubits, ctx.depth, ctx.encoding, x_minus, p_np)
                        s_m = QuantumState(ctx.num_qubits)
                        c_m.forward(s_m)
                        e_m = sum(float(g_np[b, q]) * s_m.expectation_z(q) for q in range(ctx.num_qubits))

                        grad_x_np[b, i] = (e_p - e_m) / (2.0 * eps)

        grad_inputs = None
        if need_x:
            gx = grad_x_np[0] if squeeze_batch else grad_x_np
            grad_inputs = torch.from_numpy(gx).to(device=inputs.device, dtype=inputs.dtype)

        grad_params = None
        if need_p:
            grad_params = torch.from_numpy(grad_p_np).to(device=params.device, dtype=params.dtype)

        return grad_inputs, grad_params, None, None, None, None


def _build_diff_circuit(
    num_qubits: int,
    depth: int,
    encoding: str,
    x_vec: np.ndarray,
    params_vec: np.ndarray,
) -> DiffCircuit:
    """Build a native C ``DiffCircuit`` tape matching QuantumLayer's encoding + variational ansatz."""
    circ = DiffCircuit(num_qubits)

    if encoding == "angle":
        n_in = min(num_qubits, len(x_vec))
        for i in range(n_in):
            circ.ry(i, float(x_vec[i]))
    elif encoding == "amplitude":
        _amplitude_encoding_circuit(circ, x_vec)
    elif encoding == "iqp":
        for i in range(num_qubits):
            circ.h(i)
        n_in = min(num_qubits, len(x_vec))
        for i in range(n_in):
            circ.rz(i, float(x_vec[i]))
        for i in range(min(num_qubits - 1, len(x_vec))):
            for j in range(i + 1, n_in):
                angle = float(x_vec[i]) * float(x_vec[j])
                circ.cnot(i, j)
                circ.rz(j, angle)
                circ.cnot(i, j)
    else:
        raise ValueError(f"Unknown encoding: {encoding}")

    param_idx = 0
    for _ in range(depth):
        for q in range(num_qubits):
            circ.rx(q, float(params_vec[param_idx]))
            circ.ry(q, float(params_vec[param_idx + 1]))
            circ.rz(q, float(params_vec[param_idx + 2]))
            param_idx += 3
        for q in range(num_qubits - 1):
            circ.cnot(q, q + 1)

    return circ


class _BatchedAdjointQNNFn(torch.autograd.Function):
    """Single-launch C batched vmap + exact reverse-mode adjoint vjp PyTorch autograd bridge."""

    @staticmethod
    def forward(ctx, inputs, params, qnn):
        ctx.qnn = qnn
        ctx.save_for_backward(inputs, params)
        x_np = inputs.detach().cpu().to(torch.float64).numpy()
        p_np = params.detach().cpu().to(torch.float64).numpy()
        squeeze = (x_np.ndim == 1)
        y_np = qnn.forward(x_np, params=p_np)
        out = y_np[0] if squeeze else y_np
        return torch.from_numpy(out).to(device=inputs.device, dtype=inputs.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        inputs, params = ctx.saved_tensors
        x_np = inputs.detach().cpu().to(torch.float64).numpy()
        p_np = params.detach().cpu().to(torch.float64).numpy()
        g_np = grad_output.detach().cpu().to(torch.float64).numpy()
        squeeze = (x_np.ndim == 1)
        _, gx_np, gp_np = ctx.qnn.forward_backward(x_np, g_np, params=p_np)
        grad_in = (
            torch.from_numpy(gx_np[0] if squeeze else gx_np).to(device=inputs.device, dtype=inputs.dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_p = (
            torch.from_numpy(gp_np).to(device=params.device, dtype=params.dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_in, grad_p, None


class BatchedAdjointQuantumLayer(nn.Module):
    """Single-launch C-backed batched QNN layer using D11 ``moonlab_ml_qnn_forward_backward_batch``."""

    def __init__(self, num_qubits: int, depth: int = 2, seed: int = 42):
        super().__init__()
        self.num_qubits = int(num_qubits)
        self.depth = int(depth)
        self._qnn = BatchedAdjointQNN(num_qubits=self.num_qubits, depth=self.depth, seed=seed)
        self.params = nn.Parameter(torch.from_numpy(self._qnn.params.copy()).to(torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _BatchedAdjointQNNFn.apply(x, self.params, self._qnn)


class ParameterShiftGradient(torch.autograd.Function):
    """
    Fallback autograd function for arbitrary custom (non-DiffCircuit) quantum circuits.

    Implements parameter shift rule for exact Pauli-generated gradients:
    ∂⟨H⟩/∂θᵢ = [⟨H⟩(θᵢ + π/2) - ⟨H⟩(θᵢ - π/2)] / 2

    Standard ``QuantumLayer`` uses Moonlab's C reverse-mode adjoint path
    (``_AdjointQuantumLayerFn`` / ``BatchedAdjointQuantumLayer``); use this
    fallback only for non-parametric custom Python circuit callables.
    """

    @staticmethod
    def forward(ctx, inputs, params, circuit_fn, measurement_fn, num_qubits):
        ctx.save_for_backward(inputs, params)
        ctx.circuit_fn = circuit_fn
        ctx.measurement_fn = measurement_fn
        ctx.num_qubits = num_qubits

        outputs = circuit_fn(inputs, params)
        measurements = measurement_fn(outputs)
        return measurements

    @staticmethod
    def backward(ctx, grad_output):
        inputs, params = ctx.saved_tensors
        circuit_fn = ctx.circuit_fn
        measurement_fn = ctx.measurement_fn
        num_qubits = ctx.num_qubits

        grad_params = torch.zeros_like(params)
        for i in range(len(params)):
            params_plus = params.clone()
            params_plus[i] += np.pi / 2.0
            measure_plus = measurement_fn(circuit_fn(inputs, params_plus))

            params_minus = params.clone()
            params_minus[i] -= np.pi / 2.0
            measure_minus = measurement_fn(circuit_fn(inputs, params_minus))

            grad_params[i] = ((measure_plus - measure_minus) * grad_output).sum() / 2.0

        eps = 1e-4
        grad_inputs = torch.zeros_like(inputs)
        for i in range(min(len(inputs), num_qubits)):
            inputs_plus = inputs.clone()
            inputs_plus[i] += eps
            measure_plus = measurement_fn(circuit_fn(inputs_plus, params))

            inputs_minus = inputs.clone()
            inputs_minus[i] -= eps
            measure_minus = measurement_fn(circuit_fn(inputs_minus, params))

            grad_inputs[i] = ((measure_plus - measure_minus) * grad_output).sum() / (2.0 * eps)

        return grad_inputs, grad_params, None, None, None


def _sample_quantum_state(state: QuantumState, num_samples: int = 100) -> np.ndarray:
    """
    Sample from quantum state distribution using vectorized NumPy bit extraction.
    """
    probs = state.probabilities()
    n = state.num_qubits
    outcomes = np.random.choice(len(probs), size=num_samples, p=probs)
    shifts = np.arange(n, dtype=np.int64)
    bits = (outcomes[:, None] >> shifts[None, :]) & 1
    return bits.mean(axis=0, dtype=np.float64)


# ============================================================================
# QUANTUM LAYER - Production Implementation
# ============================================================================

class QuantumLayer(nn.Module):
    """
    Parameterized quantum circuit as PyTorch layer

    Implements a variational quantum circuit that can be trained
    end-to-end with classical neural networks.

    Architecture:
    1. Data encoding: Map classical inputs to quantum state
    2. Parameterized circuit: Trainable rotation gates
    3. Measurement: Extract classical outputs

    Args:
        num_qubits: Number of qubits in circuit
        depth: Circuit depth (number of layers)
        encoding: Data encoding strategy ('angle', 'amplitude', 'iqp')
        measurement: Measurement strategy ('expectation', 'samples')

    Example:
        >>> layer = QuantumLayer(num_qubits=4, depth=3)
        >>> x = torch.randn(32, 4)  # Batch of 32, 4 features
        >>> y = layer(x)  # Shape: (32, 4) - quantum transformation
    """

    def __init__(
        self,
        num_qubits: int,
        depth: int = 2,
        encoding: str = 'angle',
        measurement: str = 'expectation'
    ):
        super().__init__()

        if num_qubits < 1 or num_qubits > 32:
            raise ValueError(f"num_qubits must be in [1, 32], got {num_qubits}")

        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")

        self.num_qubits = num_qubits
        self.depth = depth
        self.encoding = encoding
        self.measurement = measurement

        # Trainable parameters: 3 rotations per qubit per layer
        # RX, RY, RZ for maximum expressivity
        num_params = num_qubits * depth * 3
        self.params = nn.Parameter(torch.randn(num_params) * 0.1)

        # Cache for gradient computation
        self._grad_cache = {}

    def encode_data(self, x: torch.Tensor, state: QuantumState):
        """
        Encode classical data into quantum state

        Strategies:
        - 'angle': Rotation angles (simple, works well)
        - 'amplitude': Amplitude encoding (exponential capacity)
        - 'iqp': IQP encoding (quantum kernel method)
        """
        if self.encoding == 'angle':
            # Angle encoding: Use input features as rotation angles
            # RY(xᵢ) for each qubit
            for i in range(min(self.num_qubits, x.shape[0])):
                angle = x[i].item() if i < len(x) else 0.0
                state.ry(i, angle)

        elif self.encoding == 'amplitude':
            # Exact Möttönen et al. (2005) uniformly controlled RY/RZ amplitude encoding
            x_np = x.detach().cpu().numpy()
            _amplitude_encoding_circuit(state, x_np)

        elif self.encoding == 'iqp':
            # IQP encoding: exp(i Σᵢⱼ xᵢxⱼ ZᵢZⱼ)
            # Creates quantum kernel feature map
            for i in range(self.num_qubits):
                state.h(i)

            # Single-qubit rotations
            for i in range(min(self.num_qubits, x.shape[0])):
                angle = x[i].item() if i < len(x) else 0.0
                state.rz(i, angle)

            # Two-qubit interactions (ZZ gates via CNOT-RZ-CNOT)
            for i in range(min(self.num_qubits - 1, x.shape[0])):
                for j in range(i + 1, min(self.num_qubits, x.shape[0])):
                    xi = x[i].item() if i < len(x) else 0.0
                    xj = x[j].item() if j < len(x) else 0.0
                    angle = xi * xj

                    # ZZ(θ) = CNOT · RZ(θ) · CNOT
                    state.cnot(i, j)
                    state.rz(j, angle)
                    state.cnot(i, j)
        else:
            raise ValueError(f"Unknown encoding: {self.encoding}")

    def apply_variational_circuit(self, state: QuantumState, params: torch.Tensor):
        """
        Apply parameterized quantum circuit

        Structure (hardware-efficient ansatz):
        - Layer = Single-qubit rotations + Entangling gates
        - Repeated for 'depth' layers
        """
        param_idx = 0

        for layer in range(self.depth):
            # Single-qubit rotations
            for q in range(self.num_qubits):
                theta_x = params[param_idx].item()
                theta_y = params[param_idx + 1].item()
                theta_z = params[param_idx + 2].item()
                param_idx += 3

                state.rx(q, theta_x)
                state.ry(q, theta_y)
                state.rz(q, theta_z)

            # Entangling layer (linear connectivity)
            for q in range(self.num_qubits - 1):
                state.cnot(q, q + 1)

    def measure_observables(self, state: QuantumState) -> torch.Tensor:
        """
        Measure quantum state to extract classical outputs

        Strategies:
        - 'expectation': Measure Pauli-Z expectation values
        - 'samples': Sample and compute qubit statistics
        """
        if self.measurement == 'expectation':
            # Measure Pauli-Z expectation for each qubit directly via C kernel
            expectations = [state.expectation_z(q) for q in range(self.num_qubits)]
            return torch.tensor(expectations, dtype=torch.float32)

        elif self.measurement == 'samples':
            # Sample-based measurement using C library
            # Returns average qubit values from repeated measurement
            num_samples = 100  # Reasonable default
            qubit_avgs = _sample_quantum_state(state, num_samples)

            # Convert to expectation-like values: 2*p(1) - 1
            expectations = 2.0 * qubit_avgs - 1.0
            return torch.tensor(expectations, dtype=torch.float32)

        else:
            raise ValueError(f"Unknown measurement: {self.measurement}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through quantum layer with exact C reverse-mode adjoint autograd.

        Args:
            x: Input tensor of shape (batch_size, num_features) or (num_features,)

        Returns:
            Output tensor of shape (batch_size, num_qubits) or (num_qubits,)
        """
        return _AdjointQuantumLayerFn.apply(
            x,
            self.params,
            self.num_qubits,
            self.depth,
            self.encoding,
            self.measurement,
        )

    def extra_repr(self) -> str:
        """String representation for print(model)"""
        return (f'num_qubits={self.num_qubits}, depth={self.depth}, '
                f'params={len(self.params)}, encoding={self.encoding}')


# ============================================================================
# QUANTUM NEURAL NETWORK COMPONENTS
# ============================================================================

class QuantumConv1D(nn.Module):
    """
    1D Quantum Convolutional Layer

    Applies quantum circuit to sliding windows of input.
    Quantum analogue of classical Conv1D.

    The quantum kernel processes local patches of the input,
    similar to how classical convolutions use filter banks.

    Args:
        in_features: Input feature dimension
        num_qubits: Qubits for quantum kernel (also output channels per position)
        kernel_size: Size of the sliding window
        stride: Step size for sliding window
        depth: Quantum circuit depth
    """

    def __init__(
        self,
        in_features: int,
        num_qubits: int,
        kernel_size: int,
        stride: int = 1,
        depth: int = 2
    ):
        super().__init__()

        if kernel_size > in_features:
            raise ValueError(f"kernel_size {kernel_size} > in_features {in_features}")

        self.in_features = in_features
        self.num_qubits = num_qubits
        self.kernel_size = kernel_size
        self.stride = stride
        self.depth = depth

        # Classical projection to match kernel size to qubits
        self.input_proj = nn.Linear(kernel_size, num_qubits)

        # Quantum kernel (shared across positions)
        self.quantum_kernel = QuantumLayer(
            num_qubits=num_qubits,
            depth=depth,
            encoding='angle',
            measurement='expectation'
        )

        # Compute output size
        self.out_features = (in_features - kernel_size) // stride + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply quantum convolution

        Args:
            x: Input tensor of shape (batch_size, in_features)

        Returns:
            Output tensor of shape (batch_size, out_features, num_qubits)
        """
        batch_size = x.shape[0]
        outputs = []

        for batch_idx in range(batch_size):
            sample = x[batch_idx]
            sample_outputs = []

            # Slide window across input
            for pos in range(0, self.in_features - self.kernel_size + 1, self.stride):
                # Extract patch
                patch = sample[pos:pos + self.kernel_size]

                # Project to qubit dimension
                projected = self.input_proj(patch.unsqueeze(0))
                projected = torch.tanh(projected)  # Normalize for quantum encoding

                # Apply quantum kernel
                quantum_out = self.quantum_kernel(projected)
                sample_outputs.append(quantum_out.squeeze(0))

            outputs.append(torch.stack(sample_outputs))

        return torch.stack(outputs)

    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'kernel_size={self.kernel_size}, num_qubits={self.num_qubits}')


class QuantumPooling(nn.Module):
    """
    Quantum Pooling Layer

    Reduces spatial dimension via quantum measurement-based pooling.

    Strategies:
    - 'measure': Pool via partial measurement (projects to classical)
    - 'parametric': Learnable pooling via parameterized quantum circuit
    - 'trace': Pool via partial trace (maintains coherence)

    Args:
        pool_size: Pooling window size
        method: Pooling strategy
        num_qubits: Qubits for parametric pooling (ignored for other methods)
    """

    def __init__(
        self,
        pool_size: int = 2,
        method: str = 'measure',
        num_qubits: Optional[int] = None
    ):
        super().__init__()
        self.pool_size = pool_size
        self.method = method

        if method == 'parametric' and num_qubits:
            self.quantum_pool = QuantumLayer(
                num_qubits=num_qubits,
                depth=1,
                encoding='angle',
                measurement='expectation'
            )
        else:
            self.quantum_pool = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply quantum pooling

        Args:
            x: Input tensor of shape (batch_size, seq_len, features) or (batch_size, features)

        Returns:
            Pooled tensor with reduced spatial dimension
        """
        if self.method == 'measure':
            # Measurement-based pooling: average over pool windows
            # Similar to average pooling but motivated by quantum measurement
            if len(x.shape) == 3:
                # (batch, seq, features) -> (batch, seq//pool_size, features)
                batch_size, seq_len, features = x.shape
                new_seq_len = seq_len // self.pool_size

                # Reshape and average
                x = x[:, :new_seq_len * self.pool_size, :]
                x = x.view(batch_size, new_seq_len, self.pool_size, features)
                x = x.mean(dim=2)
            else:
                # (batch, features) -> (batch, features//pool_size)
                batch_size, features = x.shape
                new_features = features // self.pool_size

                x = x[:, :new_features * self.pool_size]
                x = x.view(batch_size, new_features, self.pool_size)
                x = x.mean(dim=2)

            return x

        elif self.method == 'parametric':
            # Parametric pooling via quantum circuit
            if self.quantum_pool is None:
                raise ValueError("Parametric pooling requires num_qubits")

            if len(x.shape) == 3:
                batch_size, seq_len, features = x.shape
                new_seq_len = seq_len // self.pool_size

                outputs = []
                for batch_idx in range(batch_size):
                    sample = x[batch_idx]
                    sample_outputs = []

                    for pos in range(0, seq_len - self.pool_size + 1, self.pool_size):
                        # Extract pool window
                        window = sample[pos:pos + self.pool_size, :]
                        window_flat = window.flatten().unsqueeze(0)

                        # Truncate/pad to match qubits
                        n_qubits = self.quantum_pool.num_qubits
                        if window_flat.shape[1] > n_qubits:
                            window_flat = window_flat[:, :n_qubits]
                        elif window_flat.shape[1] < n_qubits:
                            window_flat = F.pad(window_flat, (0, n_qubits - window_flat.shape[1]))

                        # Apply quantum pooling
                        pooled = self.quantum_pool(window_flat)
                        sample_outputs.append(pooled.squeeze(0)[:features])

                    outputs.append(torch.stack(sample_outputs))

                return torch.stack(outputs)
            else:
                # Direct feature pooling
                return self.quantum_pool(x)

        elif self.method == 'trace':
            # Partial trace pooling: keep every pool_size-th element
            # This is a simplified version; true partial trace would require
            # density matrix operations
            if len(x.shape) == 3:
                return x[:, ::self.pool_size, :]
            else:
                return x[:, ::self.pool_size]

        else:
            raise ValueError(f"Unknown pooling method: {self.method}")

    def extra_repr(self) -> str:
        return f'pool_size={self.pool_size}, method={self.method}'


# ============================================================================
# PRE-BUILT QUANTUM NETWORKS
# ============================================================================

class QuantumClassifier(nn.Module):
    """
    Complete quantum classifier for binary/multi-class classification

    Architecture:
    1. Classical feature extraction
    2. Quantum feature map
    3. Variational quantum circuit
    4. Classical readout

    Args:
        num_features: Input feature dimension
        num_qubits: Number of qubits
        num_classes: Number of output classes
        depth: Quantum circuit depth
    """

    def __init__(
        self,
        num_features: int,
        num_qubits: int,
        num_classes: int,
        depth: int = 3
    ):
        super().__init__()

        # Classical pre-processing
        self.classical_input = nn.Linear(num_features, num_qubits)

        # Quantum layer
        self.quantum = QuantumLayer(
            num_qubits=num_qubits,
            depth=depth,
            encoding='angle',
            measurement='expectation'
        )

        # Classical readout
        self.classical_output = nn.Linear(num_qubits, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        x = self.classical_input(x)
        x = torch.tanh(x)  # Normalize to reasonable range
        x = self.quantum(x)
        x = self.classical_output(x)
        return x


class HybridQNN(nn.Module):
    """
    Hybrid Quantum-Classical Neural Network

    Interleaves classical and quantum layers for maximum expressivity.

    Architecture:
    - Classical → Quantum → Classical → Quantum → Output

    Proven effective for:
    - Few-shot learning (exponential feature space)
    - Small datasets (quantum regularization)
    - Physics-informed learning (quantum inductive bias)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_qubits: int,
        output_dim: int,
        quantum_depth: int = 2
    ):
        super().__init__()

        self.classical1 = nn.Linear(input_dim, hidden_dim)
        self.quantum1 = QuantumLayer(num_qubits, quantum_depth)
        self.classical2 = nn.Linear(num_qubits, hidden_dim)
        self.quantum2 = QuantumLayer(num_qubits, quantum_depth)
        self.output = nn.Linear(num_qubits, output_dim)

        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through hybrid network"""
        x = self.activation(self.classical1(x))
        x = x[:, :self.quantum1.num_qubits]  # Take first n features
        x = self.quantum1(x)
        x = self.activation(self.classical2(x))
        x = x[:, :self.quantum2.num_qubits]
        x = self.quantum2(x)
        x = self.output(x)
        return x


class QuantumEncoder(nn.Module):
    """
    Quantum Autoencoder for dimensionality reduction

    Uses quantum compression to find low-dimensional representation
    of high-dimensional data.

    Architecture:
    - Classical → Quantum (n qubits) → Measure subset → Decode

    Args:
        input_dim: Input dimension
        latent_qubits: Number of qubits in latent space
        total_qubits: Total qubits for encoding
        depth: Quantum circuit depth
    """

    def __init__(
        self,
        input_dim: int,
        latent_qubits: int,
        total_qubits: int,
        depth: int = 3
    ):
        super().__init__()

        if latent_qubits >= total_qubits:
            raise ValueError("latent_qubits must be < total_qubits")

        self.input_dim = input_dim
        self.latent_qubits = latent_qubits
        self.total_qubits = total_qubits

        # Encoder: Classical → Quantum
        self.encoder_classical = nn.Linear(input_dim, total_qubits)
        self.encoder_quantum = QuantumLayer(total_qubits, depth, encoding='angle')

        # Decoder: Quantum → Classical
        self.decoder_quantum = QuantumLayer(latent_qubits, depth, encoding='angle')
        self.decoder_classical = nn.Linear(latent_qubits, input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode to latent space"""
        x = self.encoder_classical(x)
        x = torch.tanh(x)
        x = self.encoder_quantum(x)
        # Take first latent_qubits as compressed representation
        return x[:, :self.latent_qubits]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode from latent space"""
        z = self.decoder_quantum(z)
        z = self.decoder_classical(z)
        return z

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returns (reconstruction, latent)"""
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction, latent


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def count_quantum_parameters(model: nn.Module) -> int:
    """Count trainable quantum parameters in model"""
    total = 0
    for module in model.modules():
        if isinstance(module, QuantumLayer):
            total += len(module.params)
    return total


def quantum_layer_summary(model: nn.Module) -> dict:
    """Get summary of quantum layers in model"""
    summary = {
        'num_quantum_layers': 0,
        'total_qubits': 0,
        'total_quantum_params': 0,
        'layers': []
    }

    for name, module in model.named_modules():
        if isinstance(module, QuantumLayer):
            summary['num_quantum_layers'] += 1
            summary['total_qubits'] += module.num_qubits
            summary['total_quantum_params'] += len(module.params)
            summary['layers'].append({
                'name': name,
                'qubits': module.num_qubits,
                'depth': module.depth,
                'params': len(module.params),
                'encoding': module.encoding
            })

    return summary


def initialize_quantum_layer(layer: QuantumLayer, method: str = 'small_random'):
    """
    Initialize quantum layer parameters

    Methods:
    - 'small_random': Small random values (default, stable)
    - 'identity': Near-identity circuit
    - 'hadamard': Near-Hadamard initialization
    """
    if method == 'small_random':
        nn.init.normal_(layer.params, mean=0.0, std=0.1)

    elif method == 'identity':
        nn.init.zeros_(layer.params)

    elif method == 'hadamard':
        # Initialize near Hadamard: RY(π/2 + ε)
        with torch.no_grad():
            for i in range(1, len(layer.params), 3):
                layer.params[i] = np.pi / 2.0 + torch.randn(1).item() * 0.01

    else:
        raise ValueError(f"Unknown initialization method: {method}")


# ============================================================================
# EXAMPLE MODELS
# ============================================================================

def create_mnist_model(num_qubits: int = 8) -> nn.Module:
    """
    Create quantum model for MNIST classification

    Architecture optimized for 28×28 grayscale images → 10 classes
    """
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 64),
        nn.ReLU(),
        nn.Linear(64, num_qubits),
        nn.Tanh(),  # Normalize for quantum encoding
        QuantumLayer(num_qubits=num_qubits, depth=3, encoding='angle'),
        nn.Linear(num_qubits, 10)
    )


def create_binary_classifier(num_features: int, num_qubits: int = 4) -> nn.Module:
    """
    Create quantum binary classifier

    Suitable for:
    - Two-class classification
    - Few-shot learning scenarios
    - Small datasets
    """
    return nn.Sequential(
        nn.Linear(num_features, num_qubits),
        nn.Tanh(),
        QuantumLayer(num_qubits=num_qubits, depth=2, encoding='angle'),
        nn.Linear(num_qubits, 1),
        nn.Sigmoid()
    )


def create_quantum_cnn(
    input_size: int,
    num_classes: int,
    num_qubits: int = 4
) -> nn.Module:
    """
    Create quantum convolutional neural network

    Combines classical convolutions with quantum layers.
    """
    return nn.Sequential(
        # Classical feature extraction
        nn.Linear(input_size, 32),
        nn.ReLU(),

        # First quantum conv block
        QuantumConv1D(32, num_qubits, kernel_size=4, stride=2),
        nn.Flatten(start_dim=1),

        # Readout
        nn.LazyLinear(num_classes)
    )


# ============================================================================
# TRAINING UTILITIES
# ============================================================================

def train_quantum_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    num_epochs: int = 10,
    lr: float = 0.01,
    device: str = 'cpu'
) -> List[float]:
    """
    Train quantum neural network

    Args:
        model: PyTorch model with QuantumLayer
        train_loader: DataLoader for training data
        num_epochs: Number of training epochs
        lr: Learning rate
        device: Device ('cpu' or 'cuda')

    Returns:
        List of losses per epoch
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    losses = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            # Forward pass
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches
        losses.append(avg_loss)

        logger.info(
            "Epoch %d / %d, loss: %.4f",
            epoch + 1, num_epochs, avg_loss,
        )

    return losses


def evaluate_quantum_model(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: str = 'cpu'
) -> dict:
    """
    Evaluate quantum model on test data

    Returns:
        Dict with 'accuracy', 'loss', 'predictions'
    """
    model.eval()
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
            all_preds.extend(predicted.cpu().numpy())

    return {
        'accuracy': correct / total,
        'loss': total_loss / len(test_loader),
        'predictions': all_preds
    }
