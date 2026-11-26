"""
ICC Verification Suite for Moonlab v1.4.0 D11 Quantum AI & General ML Native Substrate.
Tests zero-copy DLPack pointer identity, strict device-context checking, C-backed
batched vmap + reverse-mode adjoint vjp, TT-LoRA/MPOLinear, MPS Born Machine,
Pre-Flight Trainability Linter, PQK, Equivariant QNN, QRC, and QBM.
"""

import numpy as np
import pytest

from moonlab.ml_substrate import (
    DL_DEVICE_CPU,
    DL_DEVICE_METAL,
    BatchedAdjointQNN,
    MPSBornMachine,
    MoonlabTensor,
    TTLoRALinear,
    diagnose_trainability,
    equivariant_qnn_forward,
    projected_quantum_kernel,
    qbm_free_energy,
    quantum_reservoir_features,
)


def test_dlpack_zero_copy_and_device_validation():
    arr = np.linspace(-1.0, 1.0, 16, dtype=np.float64).reshape(4, 4)
    mt = MoonlabTensor(arr, device_type=DL_DEVICE_CPU)
    assert mt.__dlpack_device__() == (DL_DEVICE_CPU, 0)

    # Zero-copy round-trip through NumPy's __dlpack__ / from_dlpack!
    via_np = np.from_dlpack(mt)
    assert via_np.ctypes.data == mt.data_ptr
    assert np.array_equal(via_np, arr)

    mt2 = MoonlabTensor.from_dlpack(via_np)
    assert mt2.data_ptr == mt.data_ptr

    # Strict device context mismatch guard (Tsotchke-chan invariant)
    with pytest.raises(ValueError, match="Device context mismatch"):
        MoonlabTensor(arr, device_type=DL_DEVICE_METAL)


def test_batched_adjoint_qnn_exact_gradients():
    qnn = BatchedAdjointQNN(num_qubits=4, depth=2, seed=7)
    X = np.array(
        [[0.2, -0.3, 0.5, 0.1], [-0.4, 0.7, -0.1, 0.6], [0.9, 0.2, -0.8, 0.3]],
        dtype=np.float64,
    )
    grad_out = np.ones_like(X)
    Y, gx, gp = qnn.forward_backward(X, grad_out)
    assert Y.shape == X.shape
    assert gx.shape == X.shape
    assert gp.shape == qnn.params.shape

    # Verify exact dL/dtheta and dL/dx against central finite differences (< 1e-8)!
    eps = 1e-6
    for idx in np.ndindex(qnn.params.shape):
        p_plus = qnn.params.copy()
        p_minus = qnn.params.copy()
        p_plus[idx] += eps
        p_minus[idx] -= eps
        fd = (qnn.forward(X, p_plus).sum() - qnn.forward(X, p_minus).sum()) / (2.0 * eps)
        assert abs(gp[idx] - fd) < 1e-8

    for idx in np.ndindex(X.shape):
        x_plus = X.copy()
        x_minus = X.copy()
        x_plus[idx] += eps
        x_minus[idx] -= eps
        fd = (qnn.forward(x_plus).sum() - qnn.forward(x_minus).sum()) / (2.0 * eps)
        assert abs(gx[idx] - fd) < 1e-8

    v = np.ones_like(qnn.params) * 0.25
    hv = qnn.hvp(X[0], v)
    assert hv.shape == qnn.params.shape
    assert np.linalg.norm(hv) > 1e-4


def test_tt_lora_svd_and_backward():
    rng = np.random.default_rng(123)
    W = rng.normal(0.0, 1.0, size=(8, 8))
    layer, rel_err = TTLoRALinear.from_dense(W, rank=8)
    assert rel_err < 1e-11

    x = rng.normal(0.0, 1.0, size=(4, 8))
    gy = rng.normal(0.0, 1.0, size=(4, 8))
    y, gx, gA, gB = layer.forward_backward(x, gy)
    assert np.allclose(y, x @ W.T, atol=1e-11)
    assert np.allclose(gx, gy @ W, atol=1e-11)
    assert gA.shape == layer.A.shape and gB.shape == layer.B.shape


def test_born_machine_linter_pqk_eqnn_qrc_qbm():
    bm = MPSBornMachine(num_bits=5, bond_dim=3, seed=2026)
    total_p = sum(bm.prob(b) for b in range(32))
    assert abs(total_p - 1.0) < 1e-11
    shots = bm.sample(500, seed=55)
    assert shots.shape == (500,) and shots.max() < 32

    rep = diagnose_trainability(num_qubits=4, depth=2, num_samples=16, seed=42)
    assert rep["status"] == "TRAINABLE_OK"
    assert rep["grad_variance_theta0"] > 1e-4

    X = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], dtype=np.float64)
    params = np.full((1, 4, 2), 0.3, dtype=np.float64)
    K = projected_quantum_kernel(X, params, gamma=1.0)
    assert np.allclose(np.diag(K), 1.0, atol=1e-12)
    assert np.allclose(K, K.T, atol=1e-12)

    # Exact S_4 permutation equivariance
    x0 = np.array([0.2, 0.7, -0.5, 1.1])
    xp = np.array([1.1, 0.2, 0.7, -0.5])
    sw = np.array([[0.3, 0.45], [-0.2, 0.6]])
    y0 = equivariant_qnn_forward(x0, sw)
    yp = equivariant_qnn_forward(xp, sw)
    assert np.allclose(yp, np.roll(y0, 1), atol=1e-12)

    feats = quantum_reservoir_features(np.array([0.1, 0.4, 0.8, 0.2]), num_qubits=4)
    assert feats.shape == (4, 4) and np.all(np.abs(feats) <= 1.0 + 1e-12)

    F, ez = qbm_free_energy(1.5, np.array([0.8]))
    assert abs(F - (-(1.0 / 1.5) * np.log(2.0 * np.cosh(1.5 * 0.8)))) < 1e-12
    assert abs(ez[0] - (-np.tanh(1.5 * 0.8))) < 1e-12
