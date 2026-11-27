//! # Moonlab - Rust Quantum Simulator
//!
//! Safe, idiomatic Rust bindings for the Moonlab quantum computing simulator.
//!
//! ## Quick Start
//!
//! ```no_run
//! use moonlab::QuantumState;
//!
//! // Create a 3-qubit quantum state
//! let mut state = QuantumState::new(3).unwrap();
//!
//! // Create GHZ state with method chaining
//! state.h(0)           // Hadamard on qubit 0
//!      .cnot(0, 1)     // CNOT: control=0, target=1
//!      .cnot(0, 2);    // CNOT: control=0, target=2
//!
//! // Get measurement probabilities
//! let probs = state.probabilities();
//! println!("|000⟩: {:.3}", probs[0]); // ≈ 0.5
//! println!("|111⟩: {:.3}", probs[7]); // ≈ 0.5
//!
//! // Compute entanglement
//! let entropy = state.entanglement_entropy(&[0]).unwrap();
//! println!("Entanglement entropy: {:.3} bits", entropy);
//! ```
//!
//! ## Features
//!
//! - **Full gate set**: Pauli, Hadamard, rotation gates, CNOT, Toffoli, QFT, and more
//! - **Safe API**: RAII memory management, Rust error handling
//! - **High performance**: Powered by optimized C backend with Metal GPU acceleration
//! - **Method chaining**: Fluent API for building quantum circuits
//!
//! ## Architecture
//!
//! This crate provides safe wrappers around the `moonlab-sys` FFI bindings.
//! All memory is automatically managed through Rust's ownership system.

pub mod admission_hook;
pub mod annealing;
pub mod bell;
pub mod ca_mps;
pub mod ca_peps;
pub mod clifford;
pub mod control_plane;
pub mod decoder;
pub mod dmrg;
pub mod error;
pub mod feynman;
pub mod fusion;
pub mod grover;
pub mod libirrep_qec;
pub mod mpdo;
pub mod qgtl;
pub mod noise;
pub mod qaoa;
pub mod scheduler;
pub mod state;
pub mod surface_code;
pub mod tdvp;
pub mod token_bucket;
pub mod topology;
pub mod vqe;
pub mod z2_lgt;

// Re-export main types
pub use annealing::{
    anneal_ising, anneal_ising_v2, anneal_qubo, anneal_qubo_v2, qubo_to_ising,
    AnnealConfig, AnnealResult, AnnealSchedule, AnnealSummaryV1, SchedulePoint,
};
pub use ca_mps::{
    gauge_warmstart, status_string, var_d_run, z2_lgt_1d_build,
    z2_lgt_1d_gauss_law, CaMps, StatusModule, VarDConfig, Warmstart,
};
pub use error::{QuantumError, Result};
pub use feynman::{FeynmanDiagram, ParticleType};
pub use mpdo::{Mpdo, PauliCode};
pub use state::{NoiseContext, QuantumState, StateView, MAX_QUBITS};
pub use topology::{
    bhz_z2, chern_qwz_parallel_transport, chern_qwz_proj, hofstadter_chern,
    kane_mele_z2, kitaev_chain_z2, qwz_chern, ssh_winding, ChernKpm,
};

/// Runtime precision and compiled capability descriptor from ABI 0.9.0+ (`moonlab_get_runtime_capabilities`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeCapabilities {
    pub abi_major: i32,
    pub abi_minor: i32,
    pub abi_patch: i32,
    pub state_dtype: u32,
    pub max_qubits: u32,
    pub feature_flags: u64,
}

/// Query Moonlab's compiled runtime precision and capability bitmask.
///
/// # Errors
///
/// Returns [`QuantumError::Ffi`] if the native ABI call returns a non-zero status.
pub fn runtime_capabilities() -> Result<RuntimeCapabilities> {
    let mut raw = std::mem::MaybeUninit::<moonlab_sys::moonlab_runtime_capabilities_v1>::zeroed();
    let rc = unsafe { moonlab_sys::moonlab_get_runtime_capabilities(raw.as_mut_ptr()) };
    if rc != 0 {
        return Err(QuantumError::Ffi(format!(
            "moonlab_get_runtime_capabilities failed (rc={rc})"
        )));
    }
    let cap = unsafe { raw.assume_init() };
    Ok(RuntimeCapabilities {
        abi_major: cap.abi_major,
        abi_minor: cap.abi_minor,
        abi_patch: cap.abi_patch,
        state_dtype: cap.state_dtype,
        max_qubits: cap.max_qubits,
        feature_flags: cap.feature_flags,
    })
}

/// Prelude module for convenient imports.
///
/// ```
/// use moonlab::prelude::*;
/// ```
pub mod prelude {
    pub use crate::ca_mps::{CaMps, VarDConfig, Warmstart};
    pub use crate::error::{QuantumError, Result};
    pub use crate::feynman::{FeynmanDiagram, ParticleType};
    pub use crate::mpdo::{Mpdo, PauliCode};
    pub use crate::state::{NoiseContext, QuantumState, StateView, MAX_QUBITS};
    pub use crate::topology::{
        bhz_z2, chern_qwz_parallel_transport, chern_qwz_proj,
        dsigma_metric_curvature, haldane_curvature_at, hofstadter_chern,
        kane_mele_z2, kitaev_chain_z2, qwz_chern, qwz_curvature_at,
        ssh_winding, BandGeometry, ChernKpm,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bell_inequality() {
        // Create Bell state and verify entanglement
        let mut state = QuantumState::new(2).unwrap();
        state.h(0).cnot(0, 1);

        // Bell state should have perfect ZZ correlation
        let zz = state.correlation_zz(0, 1).unwrap();
        assert!((zz - 1.0).abs() < 1e-10, "ZZ correlation should be 1.0");

        // Individual Z expectations should be 0
        let z0 = state.expectation_z(0).unwrap();
        let z1 = state.expectation_z(1).unwrap();
        assert!(z0.abs() < 1e-10, "⟨Z₀⟩ should be 0");
        assert!(z1.abs() < 1e-10, "⟨Z₁⟩ should be 0");
    }

    #[test]
    fn test_qft() {
        let mut state = QuantumState::new(3).unwrap();

        // Apply QFT to all 3 qubits starting from |000⟩
        state.qft(&[0, 1, 2]);

        // QFT of |0⟩^n creates uniform superposition
        let probs = state.probabilities();
        let expected = 1.0 / 8.0; // 1/2^n

        for p in probs.iter() {
            assert!((p - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn test_amplitudes_slice_zero_copy() {
        let mut state = QuantumState::new(2).unwrap();
        state.h(0).cnot(0, 1);

        let slice = state.amplitudes_slice();
        assert_eq!(slice.len(), 4);
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        assert!((slice[0].re - inv_sqrt2).abs() < 1e-12);
        assert!(slice[1].norm() < 1e-12);
        assert!(slice[2].norm() < 1e-12);
        assert!((slice[3].re - inv_sqrt2).abs() < 1e-12);
        assert_eq!(slice, state.amplitudes().as_slice());
    }

    #[test]
    fn test_runtime_capabilities_abi() {
        let caps = runtime_capabilities().unwrap();
        assert!(caps.abi_major >= 1);
        assert_eq!(caps.state_dtype, moonlab_sys::MOONLAB_DTYPE_COMPLEX128);
        assert!(caps.max_qubits >= 28);
        assert_ne!(caps.feature_flags & u64::from(moonlab_sys::MOONLAB_CAP_FP64_COMPLEX128), 0);
    }
}
