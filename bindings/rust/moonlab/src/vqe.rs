//! Variational Quantum Eigensolver (since v0.2.0; safe Rust wrapper
//! since v0.4.9).
//!
//! Wraps `src/algorithms/vqe.{c,h}` with idiomatic Rust around the
//! Pauli-Hamiltonian builder, the hardware-efficient ansatz, the five
//! classical optimizers (Adam, L-BFGS, COBYLA, gradient descent,
//! quantum natural gradient), the `vqe_solve` driver, and the
//! parameter-space geometry (Fubini-Study metric, Berry curvature,
//! natural-gradient direction).  Mirrors the Python
//! `moonlab.algorithms.VQE` surface.
//!
//! The C entry points need a `quantum_entropy_ctx_t` for shot-noise
//! sampling, so [`VqeSolver`] leases a hardware-entropy context for
//! its lifetime via the same RAII pattern as [`crate::bell`] and
//! [`crate::grover`].
//!
//! ## Quick start
//!
//! ```no_run
//! use moonlab::vqe::{PauliHamiltonian, VqeSolver, OptimizerType};
//!
//! let hamiltonian = PauliHamiltonian::h2(0.74).unwrap();
//! let mut solver = VqeSolver::new(
//!     hamiltonian, 2, OptimizerType::Adam,
//! ).unwrap();
//! let result = solver.solve().unwrap();
//! println!("E_0 = {:.6} Ha", result.ground_state_energy);
//! ```

use crate::error::{QuantumError, Result};
use crate::state::{NoiseContext, StateView, MAX_QUBITS};
use moonlab_sys::{
    moonlab_vqe_berry_curvature, moonlab_vqe_gradient,
    moonlab_vqe_natural_gradient, moonlab_vqe_qgt,
    moonlab_vqe_set_allow_approximate_gradient,
    moonlab_vqe_set_allow_stochastic_gradient, noise_model_t,
    pauli_hamiltonian_add_term,
    pauli_hamiltonian_create, pauli_hamiltonian_free, pauli_hamiltonian_t,
    qs_error_t, qs_error_t_QS_ERROR_INVALID_PARAM,
    qs_error_t_QS_ERROR_INVALID_STATE, qs_error_t_QS_SUCCESS,
    quantum_entropy_ctx_create_hw, quantum_entropy_ctx_destroy,
    quantum_entropy_ctx_t, quantum_state_t, vqe_ansatz_free, vqe_ansatz_t,
    vqe_compute_energy, vqe_create_custom_ansatz, vqe_create_h2_hamiltonian,
    vqe_create_hardware_efficient_ansatz, vqe_create_lih_hamiltonian,
    vqe_exact_ground_state_energy, vqe_hartree_to_kcalmol,
    vqe_optimizer_create, vqe_optimizer_free, vqe_optimizer_t,
    vqe_optimizer_type_t, vqe_result_t, vqe_solve, vqe_solver_create,
    vqe_solver_free, vqe_solver_t,
};
use std::ffi::CString;
use std::os::raw::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

/// Lease a hardware-entropy context for the lifetime of `Self`.
/// The C-side VQE solver creator demands a non-NULL entropy ctx; we
/// take one in [`VqeSolver::new`] and release it on drop.
struct EntropyGuard {
    ctx: *mut quantum_entropy_ctx_t,
}

impl EntropyGuard {
    fn new() -> Result<Self> {
        let ctx = unsafe { quantum_entropy_ctx_create_hw() };
        if ctx.is_null() {
            return Err(QuantumError::Ffi(
                "quantum_entropy_ctx_create_hw returned NULL".to_string(),
            ));
        }
        Ok(Self { ctx })
    }
}

impl Drop for EntropyGuard {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { quantum_entropy_ctx_destroy(self.ctx) };
            self.ctx = ptr::null_mut();
        }
    }
}

/// Classical optimizer for [`VqeSolver`].  Maps to
/// `vqe_optimizer_type_t` in the C header.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[repr(u32)]
pub enum OptimizerType {
    /// Constrained gradient-free optimizer.
    Cobyla = 0,
    /// Limited-memory BFGS (quasi-Newton).
    Lbfgs = 1,
    /// Adam adaptive-moment optimizer (default).
    Adam = 2,
    /// Plain gradient descent.
    GradientDescent = 3,
    /// Quantum natural gradient: gradient descent preconditioned by the
    /// Fubini-Study metric ([`VqeSolver::quantum_geometric_tensor`]).
    Qng = 4,
}

/// Owned Pauli-string Hamiltonian over `num_qubits` qubits.
///
/// `H = sum_i c_i P_i` where each `P_i` is a Pauli string of length
/// `num_qubits` over `{I, X, Y, Z}`.  Construct via the prebuilt
/// molecule helpers ([`h2`](Self::h2), [`lih`](Self::lih)) or via
/// [`builder`](Self::builder) for a custom Hamiltonian.
pub struct PauliHamiltonian {
    ptr: *mut pauli_hamiltonian_t,
}

impl PauliHamiltonian {
    /// H2 molecule Hamiltonian in the STO-3G basis under
    /// Jordan-Wigner.  `bond_distance` is the H-H bond in Angstroms.
    pub fn h2(bond_distance: f64) -> Result<Self> {
        let ptr = unsafe { vqe_create_h2_hamiltonian(bond_distance) };
        if ptr.is_null() {
            return Err(QuantumError::Ffi(
                "vqe_create_h2_hamiltonian returned NULL".to_string(),
            ));
        }
        Ok(Self { ptr })
    }

    /// LiH molecule Hamiltonian (4 qubits) at the given Li-H bond
    /// distance in Angstroms.
    pub fn lih(bond_distance: f64) -> Result<Self> {
        let ptr = unsafe { vqe_create_lih_hamiltonian(bond_distance) };
        if ptr.is_null() {
            return Err(QuantumError::Ffi(
                "vqe_create_lih_hamiltonian returned NULL".to_string(),
            ));
        }
        Ok(Self { ptr })
    }

    /// Start a custom Hamiltonian over `num_qubits` qubits with
    /// space for `num_terms` Pauli strings.
    pub fn builder(num_qubits: usize, num_terms: usize) -> Result<PauliHamiltonianBuilder> {
        let ptr = unsafe { pauli_hamiltonian_create(num_qubits, num_terms) };
        if ptr.is_null() {
            return Err(QuantumError::Ffi(
                "pauli_hamiltonian_create returned NULL".to_string(),
            ));
        }
        Ok(PauliHamiltonianBuilder { ptr, num_terms, next: 0 })
    }

    /// Number of qubits the Hamiltonian acts on.
    pub fn num_qubits(&self) -> usize {
        unsafe { (*self.ptr).num_qubits }
    }

    /// Number of Pauli-string terms in the sum.
    pub fn num_terms(&self) -> usize {
        unsafe { (*self.ptr).num_terms }
    }

    /// Exact ground-state energy by direct diagonalisation.  Returns
    /// `NaN` on failure.  Intended for small Hamiltonians (n <= 10)
    /// to validate VQE convergence.
    pub fn exact_ground_state_energy(&self) -> f64 {
        unsafe { vqe_exact_ground_state_energy(self.ptr) }
    }
}

impl Drop for PauliHamiltonian {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { pauli_hamiltonian_free(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Fluent builder for a custom [`PauliHamiltonian`].
///
/// Append exactly `num_terms` terms then call [`build`](Self::build).
pub struct PauliHamiltonianBuilder {
    ptr: *mut pauli_hamiltonian_t,
    num_terms: usize,
    next: usize,
}

impl PauliHamiltonianBuilder {
    /// Append one Pauli-string term `c * P` where `pauli` is a
    /// string over `{I, X, Y, Z}` of length `num_qubits`.
    pub fn add_term(mut self, coefficient: f64, pauli: &str) -> Result<Self> {
        if self.next >= self.num_terms {
            return Err(QuantumError::Ffi(format!(
                "Hamiltonian capacity {} exceeded",
                self.num_terms
            )));
        }
        let c_pauli = CString::new(pauli).map_err(|e| {
            QuantumError::Ffi(format!("Pauli string contains NUL: {e}"))
        })?;
        let rc = unsafe {
            pauli_hamiltonian_add_term(
                self.ptr,
                coefficient,
                c_pauli.as_ptr(),
                self.next,
            )
        };
        if rc != 0 {
            return Err(QuantumError::Ffi(format!(
                "pauli_hamiltonian_add_term rc={rc} on '{pauli}'"
            )));
        }
        self.next += 1;
        Ok(self)
    }

    /// Consume the builder and return the finished Hamiltonian.
    pub fn build(self) -> PauliHamiltonian {
        let ptr = self.ptr;
        std::mem::forget(self);
        PauliHamiltonian { ptr }
    }
}

impl Drop for PauliHamiltonianBuilder {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { pauli_hamiltonian_free(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

// ============================================================================
// CUSTOM ANSATZ
// ============================================================================

/// The circuit body of a [`CustomAnsatz`].
///
/// Called once per trial-state preparation with
/// `(state, parameters, noise)`:
///
/// * `state` is a [`StateView`] over the `quantum_state_t` the C library
///   owns, already prepared in the Hartree-Fock reference of the active
///   Hamiltonian.  It is valid only for the duration of the call and the
///   borrow checker will not let it escape -- see [`StateView`].
/// * `parameters` is the current parameter vector, exactly
///   `num_parameters` long.
/// * `noise` is the [`NoiseContext`].  Its apply verbs are no-ops on the
///   ideal path, so one body serves both the ideal and the noisy path.
///
/// Returning `Err` fails the evaluation: the trampoline converts it into
/// a non-success `qs_error_t` for the C caller.
pub type CustomAnsatzFn =
    dyn FnMut(&mut StateView<'_>, &[f64], &NoiseContext<'_>) -> Result<()> + 'static;

/// A variational ansatz whose circuit is a Rust closure.
///
/// Wraps `vqe_create_custom_ansatz`.  The closure is boxed once and the
/// stable pointer becomes the C side's `user_data`; `vqe_ansatz_free`
/// does not own `user_data`, so `CustomAnsatz` frees the box itself,
/// after the ansatz, in [`Drop`].
///
/// A custom ansatz is a first-class ansatz: hand it to
/// [`VqeSolver::with_ansatz`] and [`solve`](VqeSolver::solve),
/// [`compute_energy`](VqeSolver::compute_energy),
/// [`quantum_geometric_tensor`](VqeSolver::quantum_geometric_tensor) and
/// [`berry_curvature`](VqeSolver::berry_curvature) all drive it.  The
/// geometry verbs differentiate an opaque circuit by central differences
/// where the built-in ansaetze use exact analytic generator insertion,
/// which is the only observable difference between the two paths.
///
/// # Example
///
/// ```no_run
/// use moonlab::vqe::{Ansatz, CustomAnsatz, OptimizerType, PauliHamiltonian, VqeSolver};
///
/// // The 2-qubit, 1-layer hardware-efficient circuit, written in Rust.
/// let ansatz = CustomAnsatz::new(2, 4, |view, params, noise| {
///     for q in 0..2 {
///         view.ry(q, params[2 * q]);
///         noise.apply_single_qubit(view, q);
///         view.rz(q, params[2 * q + 1]);
///         noise.apply_single_qubit(view, q);
///     }
///     view.cnot(0, 1);
///     noise.apply_two_qubit(view, 0, 1);
///     Ok(())
/// })
/// .unwrap();
///
/// let h = PauliHamiltonian::h2(0.74).unwrap();
/// let solver = VqeSolver::with_ansatz(
///     h, Ansatz::Custom(ansatz), OptimizerType::Qng,
/// ).unwrap();
/// let energy = solver.compute_energy(&[0.31, -0.87, 1.24, 0.55]);
/// ```
pub struct CustomAnsatz {
    /// The C ansatz.  Owned; freed first on drop.
    ansatz: *mut vqe_ansatz_t,
    /// The boxed closure C holds as `user_data`.  Owned by us because
    /// `vqe_ansatz_free` explicitly does not free it.
    closure: *mut Box<CustomAnsatzFn>,
    num_qubits: usize,
    num_parameters: usize,
}

impl CustomAnsatz {
    /// Register `f` as the circuit of a `num_qubits`-qubit ansatz with
    /// `num_parameters` variational parameters.
    ///
    /// # Errors
    ///
    /// Returns an error when `num_qubits` is zero or above
    /// [`MAX_QUBITS`](crate::MAX_QUBITS), when `num_parameters` is zero,
    /// or when the C constructor rejects the request.
    pub fn new<F>(num_qubits: usize, num_parameters: usize, f: F) -> Result<Self>
    where
        F: FnMut(&mut StateView<'_>, &[f64], &NoiseContext<'_>) -> Result<()>
            + 'static,
    {
        if num_qubits == 0 || num_qubits > MAX_QUBITS {
            return Err(QuantumError::InvalidQubit {
                index: num_qubits,
                max: MAX_QUBITS,
            });
        }
        if num_parameters == 0 {
            return Err(QuantumError::Ffi(
                "CustomAnsatz needs at least one parameter".to_string(),
            ));
        }

        // Double box: the outer box is the thin, stable `user_data`
        // pointer; the inner one carries the closure's vtable.
        let boxed: Box<Box<CustomAnsatzFn>> = Box::new(Box::new(f));
        let user_data = Box::into_raw(boxed);

        let ansatz = unsafe {
            vqe_create_custom_ansatz(
                num_qubits,
                num_parameters,
                Some(custom_ansatz_trampoline),
                user_data.cast::<c_void>(),
            )
        };
        if ansatz.is_null() {
            // C never took the pointer, so the box is still ours.
            drop(unsafe { Box::from_raw(user_data) });
            return Err(QuantumError::Ffi(
                "vqe_create_custom_ansatz returned NULL".to_string(),
            ));
        }

        Ok(Self { ansatz, closure: user_data, num_qubits, num_parameters })
    }

    /// Number of qubits the circuit acts on.
    pub const fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Number of variational parameters the circuit takes.
    pub const fn num_parameters(&self) -> usize {
        self.num_parameters
    }

    /// Overwrite the ansatz's stored parameter vector.
    ///
    /// The compute verbs take a parameter vector explicitly; this sets
    /// the starting point [`VqeSolver::solve`] departs from and the
    /// values the noisy trajectory path uses.
    ///
    /// # Errors
    ///
    /// Returns an error when `parameters` is not exactly
    /// [`num_parameters`](Self::num_parameters) long.
    pub fn set_parameters(&mut self, parameters: &[f64]) -> Result<()> {
        if parameters.len() != self.num_parameters {
            return Err(QuantumError::Ffi(format!(
                "CustomAnsatz::set_parameters: got {} values, ansatz has {}",
                parameters.len(),
                self.num_parameters
            )));
        }
        unsafe {
            let dst = (*self.ansatz).parameters;
            if dst.is_null() {
                return Err(QuantumError::NullPointer);
            }
            ptr::copy_nonoverlapping(parameters.as_ptr(), dst, parameters.len());
        }
        Ok(())
    }

    /// Read back the ansatz's stored parameter vector.
    pub fn parameters(&self) -> Vec<f64> {
        unsafe {
            let src = (*self.ansatz).parameters;
            if src.is_null() {
                return Vec::new();
            }
            std::slice::from_raw_parts(src, self.num_parameters).to_vec()
        }
    }

    /// The C ansatz pointer.  Crate-only: handing it out publicly would
    /// let a caller free it behind the closure that C still points at.
    #[inline]
    pub(crate) const fn as_ptr(&self) -> *mut vqe_ansatz_t {
        self.ansatz
    }
}

impl Drop for CustomAnsatz {
    fn drop(&mut self) {
        unsafe {
            if !self.ansatz.is_null() {
                vqe_ansatz_free(self.ansatz);
                self.ansatz = ptr::null_mut();
            }
            // Only now can C no longer reach the closure.  vqe_ansatz_free
            // does not own user_data, so releasing it is on us.
            if !self.closure.is_null() {
                drop(Box::from_raw(self.closure));
                self.closure = ptr::null_mut();
            }
        }
    }
}

/// The `extern "C"` entry point C calls, one per registered closure.
///
/// Rebuilds the safe callback surface -- a [`StateView`] over the
/// borrowed state, a slice over the borrowed parameters, a
/// [`NoiseContext`] over the borrowed noise handles -- and calls the
/// closure inside `catch_unwind`, because an unwind across the FFI
/// boundary is undefined behaviour.  A panic and an `Err` both become a
/// non-success `qs_error_t`.
unsafe extern "C" fn custom_ansatz_trampoline(
    state: *mut quantum_state_t,
    parameters: *const f64,
    num_parameters: usize,
    noise: *const noise_model_t,
    entropy: *mut quantum_entropy_ctx_t,
    user_data: *mut c_void,
) -> qs_error_t {
    if state.is_null() || user_data.is_null() {
        return qs_error_t_QS_ERROR_INVALID_STATE;
    }
    if parameters.is_null() && num_parameters != 0 {
        return qs_error_t_QS_ERROR_INVALID_PARAM;
    }

    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        let closure = &mut *(user_data.cast::<Box<CustomAnsatzFn>>());
        let mut view = StateView::from_raw(state, (*state).num_qubits);
        let params: &[f64] = if num_parameters == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(parameters, num_parameters)
        };
        let ctx = NoiseContext::from_raw(noise, entropy);
        closure(&mut view, params, &ctx)
    }));

    match outcome {
        Ok(Ok(())) => qs_error_t_QS_SUCCESS,
        Ok(Err(_)) => qs_error_t_QS_ERROR_INVALID_PARAM,
        Err(_) => qs_error_t_QS_ERROR_INVALID_STATE,
    }
}

/// Which variational circuit a [`VqeSolver`] drives.
///
/// The extension point for [`VqeSolver::with_ansatz`]: the solver takes
/// one of these rather than a fixed built-in, so a Rust circuit and a
/// library circuit reach the same `solve` / energy / geometry surface.
pub enum Ansatz {
    /// The built-in hardware-efficient ansatz of the given depth: per
    /// layer, `RY(theta) RZ(theta)` on every qubit followed by a linear
    /// CNOT chain.  `2 * num_qubits * num_layers` parameters.
    HardwareEfficient {
        /// Circuit depth.
        num_layers: usize,
    },
    /// A circuit supplied as a Rust closure.
    Custom(CustomAnsatz),
}

/// An ansatz the solver owns, kept alive for as long as the C solver
/// holds a pointer to it.  Built-ins are a bare pointer to free; a custom
/// ansatz owns its closure box too and frees itself.
enum OwnedAnsatz {
    Builtin(*mut vqe_ansatz_t),
    Custom(CustomAnsatz),
}

impl OwnedAnsatz {
    #[inline]
    fn as_ptr(&self) -> *mut vqe_ansatz_t {
        match self {
            Self::Builtin(p) => *p,
            Self::Custom(c) => c.as_ptr(),
        }
    }
}

impl Drop for OwnedAnsatz {
    fn drop(&mut self) {
        if let Self::Builtin(p) = self {
            if !p.is_null() {
                unsafe { vqe_ansatz_free(*p) };
                *p = ptr::null_mut();
            }
        }
        // The Custom arm frees itself, closure box included.
    }
}

impl Ansatz {
    /// Realise the spec against a Hamiltonian of `num_qubits` qubits.
    fn into_owned(self, num_qubits: usize) -> Result<OwnedAnsatz> {
        match self {
            Self::HardwareEfficient { num_layers } => {
                let ptr = unsafe {
                    vqe_create_hardware_efficient_ansatz(num_qubits, num_layers)
                };
                if ptr.is_null() {
                    return Err(QuantumError::Ffi(
                        "vqe_create_hardware_efficient_ansatz returned NULL"
                            .to_string(),
                    ));
                }
                Ok(OwnedAnsatz::Builtin(ptr))
            }
            Self::Custom(custom) => {
                if custom.num_qubits() != num_qubits {
                    return Err(QuantumError::Ffi(format!(
                        "custom ansatz acts on {} qubits, Hamiltonian on {num_qubits}",
                        custom.num_qubits()
                    )));
                }
                Ok(OwnedAnsatz::Custom(custom))
            }
        }
    }
}

/// VQE optimisation result.  Mirrors `vqe_result_t` minus the
/// `optimal_parameters` raw pointer; the parameters are copied into
/// an owned `Vec<f64>`.
#[derive(Debug, Clone)]
pub struct VqeResult {
    /// Final ground-state energy in Hartree (includes nuclear-repulsion).
    pub ground_state_energy: f64,
    /// Same energy converted to kcal/mol.
    pub ground_state_energy_kcal_mol: f64,
    /// Optimal variational parameters at convergence.
    pub optimal_parameters: Vec<f64>,
    /// Number of optimizer iterations consumed.
    pub iterations: usize,
    /// Final gradient norm at exit.
    pub convergence_tolerance: f64,
    /// `true` if the optimizer met the tolerance criterion.
    pub converged: bool,
}

/// Variational quantum eigensolver bundling
/// `(hamiltonian, ansatz, optimizer, entropy)`.
///
/// Construction takes ownership of the Hamiltonian; cleanup of every
/// C-side allocation happens on drop, including the entropy ctx.
pub struct VqeSolver {
    solver: *mut vqe_solver_t,
    // Freed by its own Drop, which runs after the Drop body below has
    // released the C solver that points at it.  A custom ansatz carries
    // its closure box along, so the closure outlives every C call.
    ansatz: OwnedAnsatz,
    optimizer: *mut vqe_optimizer_t,
    // Hamiltonian must outlive `solver` (the C solver borrows the
    // pointer) -- we keep it owned by `Self` and only release it on
    // drop *after* solver+ansatz+optimizer are freed.
    hamiltonian: PauliHamiltonian,
    _entropy: EntropyGuard,
}

impl VqeSolver {
    /// Construct a VQE solver over `hamiltonian` using a hardware-
    /// efficient ansatz of depth `num_layers` and the given
    /// classical optimizer.
    pub fn new(
        hamiltonian: PauliHamiltonian,
        num_layers: usize,
        optimizer_type: OptimizerType,
    ) -> Result<Self> {
        Self::with_ansatz(
            hamiltonian,
            Ansatz::HardwareEfficient { num_layers },
            optimizer_type,
        )
    }

    /// Construct a VQE solver over `hamiltonian` driving an explicit
    /// [`Ansatz`] -- a built-in circuit or a [`CustomAnsatz`] written in
    /// Rust -- with the given classical optimizer.
    ///
    /// [`new`](Self::new) is this with
    /// [`Ansatz::HardwareEfficient`].  Everything downstream
    /// ([`solve`](Self::solve), [`compute_energy`](Self::compute_energy),
    /// [`quantum_geometric_tensor`](Self::quantum_geometric_tensor),
    /// [`berry_curvature`](Self::berry_curvature)) is agnostic to which
    /// arm was used.
    ///
    /// # Errors
    ///
    /// Returns an error when a custom ansatz's qubit count disagrees with
    /// the Hamiltonian's, or when any C constructor fails.
    pub fn with_ansatz(
        hamiltonian: PauliHamiltonian,
        ansatz: Ansatz,
        optimizer_type: OptimizerType,
    ) -> Result<Self> {
        let entropy = EntropyGuard::new()?;
        let num_qubits = hamiltonian.num_qubits();

        // From here on the ansatz is owned: every early return below
        // drops it, freeing the C ansatz and any closure box with it.
        let ansatz = ansatz.into_owned(num_qubits)?;

        let optimizer = unsafe {
            vqe_optimizer_create(optimizer_type as vqe_optimizer_type_t)
        };
        if optimizer.is_null() {
            return Err(QuantumError::Ffi(
                "vqe_optimizer_create returned NULL".to_string(),
            ));
        }

        let solver = unsafe {
            vqe_solver_create(
                hamiltonian.ptr,
                ansatz.as_ptr(),
                optimizer,
                entropy.ctx,
            )
        };
        if solver.is_null() {
            unsafe { vqe_optimizer_free(optimizer) };
            return Err(QuantumError::Ffi(
                "vqe_solver_create returned NULL".to_string(),
            ));
        }

        Ok(Self {
            solver,
            ansatz,
            optimizer,
            hamiltonian,
            _entropy: entropy,
        })
    }

    /// Number of qubits the Hamiltonian (and ansatz) act on.
    pub fn num_qubits(&self) -> usize {
        self.hamiltonian.num_qubits()
    }

    /// Run the classical-quantum optimisation loop to convergence.
    pub fn solve(&mut self) -> Result<VqeResult> {
        let r: vqe_result_t = unsafe { vqe_solve(self.solver) };

        let optimal_parameters = if r.optimal_parameters.is_null()
            || r.num_parameters == 0
        {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    r.optimal_parameters,
                    r.num_parameters,
                )
                .to_vec()
            }
        };

        let energy_kcal = unsafe { vqe_hartree_to_kcalmol(r.ground_state_energy) };

        Ok(VqeResult {
            ground_state_energy: r.ground_state_energy,
            ground_state_energy_kcal_mol: energy_kcal,
            optimal_parameters,
            iterations: r.iterations,
            convergence_tolerance: r.convergence_tolerance,
            converged: r.converged != 0,
        })
    }

    /// Compute `E(theta) = <psi(theta)|H|psi(theta)>` for an
    /// arbitrary parameter vector.  Useful for plotting the energy
    /// landscape independent of the optimizer.
    pub fn compute_energy(&self, parameters: &[f64]) -> f64 {
        unsafe { vqe_compute_energy(self.solver, parameters.as_ptr()) }
    }

    /// Number of variational parameters the ansatz carries.  Every
    /// geometry entry point below takes and returns arrays sized by it.
    pub fn num_parameters(&self) -> usize {
        unsafe { (*self.ansatz.as_ptr()).num_parameters }
    }

    /// Quantum geometric (Fubini-Study) metric of the trial state:
    /// `g_ij = Re[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>]`.
    ///
    /// Returns the row-major `n x n` metric (element `(i, j)` at index
    /// `i * n + j`), where `n = parameters.len()`.  The matrix is real,
    /// symmetric and positive semidefinite: it is the Riemannian metric
    /// the quantum natural gradient descends against.
    ///
    /// Exact analytic derivatives (generator insertion) for the built-in
    /// ansaetze; central differences for a custom circuit.
    pub fn quantum_geometric_tensor(&self, parameters: &[f64]) -> Result<Vec<f64>> {
        let n = parameters.len();
        let mut out = vec![0.0_f64; n * n];
        let rc = unsafe {
            moonlab_vqe_qgt(self.solver, parameters.as_ptr(), out.as_mut_ptr(), n)
        };
        geometry_rc("moonlab_vqe_qgt", rc, n, self.num_parameters())?;
        Ok(out)
    }

    /// Berry curvature of the trial state, the imaginary half of the
    /// quantum geometric tensor:
    /// `F_ij = -2 Im[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>]`.
    ///
    /// Returns the row-major `n x n` curvature.  Real and antisymmetric
    /// (`F_ii = 0`, `F_ji = -F_ij`); a purely real ansatz gives `F = 0`
    /// identically, so a nonzero curvature requires phase-bearing gates
    /// such as the RZ layer of the hardware-efficient ansatz.
    pub fn berry_curvature(&self, parameters: &[f64]) -> Result<Vec<f64>> {
        let n = parameters.len();
        let mut out = vec![0.0_f64; n * n];
        let rc = unsafe {
            moonlab_vqe_berry_curvature(
                self.solver,
                parameters.as_ptr(),
                out.as_mut_ptr(),
                n,
            )
        };
        geometry_rc("moonlab_vqe_berry_curvature", rc, n, self.num_parameters())?;
        Ok(out)
    }

    /// Compute the exact gradient `dE/dtheta` via `moonlab_vqe_gradient` (ABI 0.4.0+).
    ///
    /// # Errors
    ///
    /// Returns an error if `parameters.len()` does not match the ansatz parameter
    /// count or if the native gradient evaluation fails.
    pub fn gradient(&self, parameters: &[f64]) -> Result<Vec<f64>> {
        let n = parameters.len();
        let mut out = vec![0.0_f64; n];
        let rc = unsafe {
            moonlab_vqe_gradient(self.solver, parameters.as_ptr(), out.as_mut_ptr(), n)
        };
        geometry_rc("moonlab_vqe_gradient", rc, n, self.num_parameters())?;
        Ok(out)
    }

    /// Opt into (or out of) stochastic gradients when a noise model is active (ABI 0.9.0+).
    ///
    /// # Errors
    ///
    /// Returns [`QuantumError::Ffi`] if the native ABI setter rejects the handle.
    pub fn set_allow_stochastic_gradient(&mut self, allow: bool) -> Result<()> {
        let rc = unsafe { moonlab_vqe_set_allow_stochastic_gradient(self.solver, i32::from(allow)) };
        if rc != 0 {
            return Err(QuantumError::Ffi(format!(
                "moonlab_vqe_set_allow_stochastic_gradient failed (rc={rc})"
            )));
        }
        Ok(())
    }

    /// Opt into (or out of) central-difference gradients for custom ansaetze (ABI 0.9.0+).
    ///
    /// # Errors
    ///
    /// Returns [`QuantumError::Ffi`] if the native ABI setter rejects the handle.
    pub fn set_allow_approximate_gradient(&mut self, allow: bool) -> Result<()> {
        let rc =
            unsafe { moonlab_vqe_set_allow_approximate_gradient(self.solver, i32::from(allow)) };
        if rc != 0 {
            return Err(QuantumError::Ffi(format!(
                "moonlab_vqe_set_allow_approximate_gradient failed (rc={rc})"
            )));
        }
        Ok(())
    }

    /// Natural-gradient direction `(g + regularization * I)^-1 * gradient`,
    /// the energy gradient preconditioned by the Tikhonov-regularised
    /// quantum geometric tensor.
    ///
    /// `parameters` and `gradient` must have the same length.  A typical
    /// `regularization` is `1e-3`; it keeps the metric invertible where
    /// the ansatz is locally degenerate.
    pub fn natural_gradient_direction(
        &self,
        parameters: &[f64],
        gradient: &[f64],
        regularization: f64,
    ) -> Result<Vec<f64>> {
        let n = parameters.len();
        if gradient.len() != n {
            return Err(QuantumError::Ffi(format!(
                "natural_gradient_direction: gradient has {} entries, \
                 parameters {n}",
                gradient.len()
            )));
        }
        let mut out = vec![0.0_f64; n];
        let rc = unsafe {
            moonlab_vqe_natural_gradient(
                self.solver,
                parameters.as_ptr(),
                gradient.as_ptr(),
                regularization,
                out.as_mut_ptr(),
                n,
            )
        };
        geometry_rc("moonlab_vqe_natural_gradient", rc, n, self.num_parameters())?;
        Ok(out)
    }
}

/// Translate the shared `0 / -1 / -2 / -3` return contract of the ABI
/// geometry entry points into a [`QuantumError`].
fn geometry_rc(what: &str, rc: i32, requested: usize, ansatz: usize) -> Result<()> {
    match rc {
        0 => Ok(()),
        -1 => Err(QuantumError::NullPointer),
        -2 => Err(QuantumError::Ffi(format!(
            "{what}: {requested} parameters requested, ansatz has {ansatz}"
        ))),
        _ => Err(QuantumError::Ffi(format!("{what} failed (rc={rc})"))),
    }
}

impl Drop for VqeSolver {
    fn drop(&mut self) {
        unsafe {
            if !self.solver.is_null() {
                vqe_solver_free(self.solver);
                self.solver = ptr::null_mut();
            }
            if !self.optimizer.is_null() {
                vqe_optimizer_free(self.optimizer);
                self.optimizer = ptr::null_mut();
            }
        }
        // `ansatz`, `hamiltonian` and `_entropy` drop in field order,
        // which puts the ansatz (and any closure box it carries) after
        // the C solver that pointed at it.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h2_hamiltonian_has_expected_layout() {
        let h = PauliHamiltonian::h2(0.74).unwrap();
        assert_eq!(h.num_qubits(), 2);
        assert!(h.num_terms() >= 4);
        let exact = h.exact_ground_state_energy();
        // H2 STO-3G at R=0.74A is approximately -1.137 Ha; we don't
        // pin the exact value -- just that it's a sane, negative number.
        assert!(
            exact < 0.0 && exact > -2.0,
            "exact ground state E = {} Ha is out of range",
            exact
        );
    }

    #[test]
    fn custom_hamiltonian_builder_round_trip() {
        // Build the toy 1-qubit Hamiltonian H = 0.5 Z and exact-diag
        // it -- the ground state energy is -0.5.
        let h = PauliHamiltonian::builder(1, 1)
            .unwrap()
            .add_term(0.5, "Z")
            .unwrap()
            .build();
        assert_eq!(h.num_qubits(), 1);
        assert_eq!(h.num_terms(), 1);
        let e0 = h.exact_ground_state_energy();
        assert!((e0 + 0.5).abs() < 1e-10, "E_0 = {} != -0.5", e0);
    }

    #[test]
    fn solver_runs_h2_under_adam_optimizer() {
        let h = PauliHamiltonian::h2(0.74).unwrap();
        let exact = h.exact_ground_state_energy();
        let mut solver = VqeSolver::new(h, 2, OptimizerType::Adam).unwrap();
        let result = solver.solve().unwrap();
        // VQE on Adam in default-iteration mode won't always reach
        // chemical accuracy; we only assert the result is bounded
        // around the exact value and the parameter vector is filled.
        assert!(
            result.ground_state_energy >= exact - 0.5,
            "E_VQE = {} below E_exact - 0.5 = {}; suggests a wiring bug",
            result.ground_state_energy,
            exact - 0.5
        );
        assert!(
            result.ground_state_energy <= exact + 5.0,
            "E_VQE = {} too far above exact = {}",
            result.ground_state_energy,
            exact
        );
        assert!(!result.optimal_parameters.is_empty());
    }

    /// 2-qubit H2 under a 1-layer hardware-efficient ansatz: 4
    /// parameters, the fixture every geometry test below shares.
    fn h2_qng_solver() -> VqeSolver {
        let h = PauliHamiltonian::h2(0.74).unwrap();
        VqeSolver::new(h, 1, OptimizerType::Qng).unwrap()
    }

    const THETA: [f64; 4] = [0.31, -0.87, 1.24, 0.55];

    #[test]
    fn hardware_efficient_ansatz_has_four_parameters() {
        let solver = h2_qng_solver();
        assert_eq!(solver.num_parameters(), 4);
    }

    #[test]
    fn quantum_geometric_tensor_is_symmetric_psd() {
        let solver = h2_qng_solver();
        let n = THETA.len();
        let g = solver.quantum_geometric_tensor(&THETA).unwrap();
        assert_eq!(g.len(), n * n);
        assert!(g.iter().all(|x| x.is_finite()), "QGT has non-finite entries");

        // Symmetric to round-off.
        for i in 0..n {
            for j in 0..n {
                let d = (g[i * n + j] - g[j * n + i]).abs();
                assert!(d < 1e-9, "g[{i}][{j}] != g[{j}][{i}]: asym {d:.3e}");
            }
        }

        // Positive semidefinite: v^T g v >= 0 for a spanning set of
        // directions -- the axes, and every signed pair combination,
        // which together certify the diagonal and the 2x2 minors.
        for i in 0..n {
            assert!(
                g[i * n + i] >= -1e-12,
                "negative diagonal g[{i}][{i}] = {}",
                g[i * n + i]
            );
            for j in (i + 1)..n {
                for &s in &[1.0_f64, -1.0] {
                    let q = g[i * n + i] + g[j * n + j] + 2.0 * s * g[i * n + j];
                    assert!(
                        q >= -1e-12,
                        "PSD violated on ({i},{j}) sign {s}: v^T g v = {q:.3e}"
                    );
                }
            }
        }

        // And on random directions, which catch indefiniteness the
        // pairwise minors miss.  Deterministic LCG, no rand dependency.
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        for _ in 0..64 {
            let mut v = vec![0.0_f64; n];
            for slot in v.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *slot = ((seed >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0;
            }
            let mut q = 0.0;
            for i in 0..n {
                for j in 0..n {
                    q += v[i] * g[i * n + j] * v[j];
                }
            }
            assert!(q >= -1e-12, "PSD violated: v^T g v = {q:.3e}");
        }
    }

    #[test]
    fn berry_curvature_is_antisymmetric_with_zero_diagonal() {
        let solver = h2_qng_solver();
        let n = THETA.len();
        let f = solver.berry_curvature(&THETA).unwrap();
        assert_eq!(f.len(), n * n);
        assert!(f.iter().all(|x| x.is_finite()), "F has non-finite entries");

        for i in 0..n {
            assert!(
                f[i * n + i].abs() < 1e-12,
                "F[{i}][{i}] = {} is not zero",
                f[i * n + i]
            );
            for j in 0..n {
                let s = (f[i * n + j] + f[j * n + i]).abs();
                assert!(s < 1e-9, "F[{i}][{j}] + F[{j}][{i}] = {s:.3e}");
            }
        }
    }

    #[test]
    fn natural_gradient_solves_the_regularized_metric_system() {
        let solver = h2_qng_solver();
        let n = THETA.len();
        let g = solver.quantum_geometric_tensor(&THETA).unwrap();

        let gradient: Vec<f64> = (0..n).map(|k| 0.1 * (k + 1) as f64).collect();
        let eps = 1e-2;
        let dir = solver
            .natural_gradient_direction(&THETA, &gradient, eps)
            .unwrap();
        assert_eq!(dir.len(), n);

        // (g + eps I) dir must reproduce the gradient.
        for i in 0..n {
            let mut lhs = eps * dir[i];
            for j in 0..n {
                lhs += g[i * n + j] * dir[j];
            }
            let resid = (lhs - gradient[i]).abs();
            assert!(
                resid < 1e-8,
                "row {i}: (g + eps I) x = {lhs}, grad = {}, residual {resid:.3e}",
                gradient[i]
            );
        }
    }

    #[test]
    fn geometry_rejects_a_parameter_count_mismatch() {
        let solver = h2_qng_solver();
        let wrong = [0.1, 0.2, 0.3, 0.4, 0.5];
        assert!(solver.quantum_geometric_tensor(&wrong).is_err());
        assert!(solver.berry_curvature(&wrong).is_err());
        assert!(solver
            .natural_gradient_direction(&wrong, &wrong, 1e-3)
            .is_err());
        // Mismatched gradient length is caught before the FFI call.
        assert!(solver
            .natural_gradient_direction(&THETA, &[0.1, 0.2], 1e-3)
            .is_err());
    }

    // ========================================================================
    // CUSTOM ANSATZ
    // ========================================================================

    use crate::state::QuantumState;
    use moonlab_sys::{
        noise_model_destroy, vqe_apply_ansatz, vqe_apply_ansatz_noisy,
        vqe_create_depolarizing_noise,
    };

    /// The 2-qubit, 1-layer hardware-efficient circuit written in Rust:
    /// gate for gate what `vqe_create_hardware_efficient_ansatz(2, 1)`
    /// applies -- `RY(theta) RZ(theta)` per qubit, then a linear CNOT
    /// chain -- with the noise channels interleaved exactly where
    /// `vqe_apply_hardware_efficient_ansatz_noisy` puts them.
    ///
    /// The apply verbs are no-ops on the ideal path, so this one body is
    /// both the ideal and the noisy circuit; the ideal and noisy tests
    /// below share it verbatim.
    fn hea_2q_1layer(
        view: &mut StateView<'_>,
        params: &[f64],
        noise: &NoiseContext<'_>,
    ) -> Result<()> {
        if params.len() != 4 {
            return Err(QuantumError::Ffi(format!(
                "hea_2q_1layer expects 4 parameters, got {}",
                params.len()
            )));
        }
        for q in 0..2 {
            view.ry(q, params[2 * q]);
            noise.apply_single_qubit(view, q);
            view.rz(q, params[2 * q + 1]);
            noise.apply_single_qubit(view, q);
        }
        view.cnot(0, 1);
        noise.apply_two_qubit(view, 0, 1);
        Ok(())
    }

    #[test]
    fn custom_ansatz_rejects_degenerate_shapes() {
        assert!(CustomAnsatz::new(0, 4, hea_2q_1layer).is_err());
        assert!(CustomAnsatz::new(2, 0, hea_2q_1layer).is_err());
        assert!(CustomAnsatz::new(MAX_QUBITS + 1, 4, hea_2q_1layer).is_err());

        let mut a = CustomAnsatz::new(2, 4, hea_2q_1layer).unwrap();
        assert_eq!(a.num_qubits(), 2);
        assert_eq!(a.num_parameters(), 4);
        assert!(a.set_parameters(&[0.1, 0.2]).is_err());
        a.set_parameters(&THETA).unwrap();
        assert_eq!(a.parameters(), THETA.to_vec());
    }

    /// A custom ansatz whose qubit count disagrees with the Hamiltonian
    /// is refused at construction rather than mis-driven later.
    #[test]
    fn solver_rejects_a_custom_ansatz_of_the_wrong_width() {
        let a = CustomAnsatz::new(3, 4, hea_2q_1layer).unwrap();
        let h = PauliHamiltonian::h2(0.74).unwrap();
        assert!(
            VqeSolver::with_ansatz(h, Ansatz::Custom(a), OptimizerType::Qng)
                .is_err()
        );
    }

    /// A closure that panics must not unwind into C: the trampoline
    /// catches it and reports failure, and the process survives.
    #[test]
    fn a_panicking_circuit_is_contained_at_the_boundary() {
        let ansatz = CustomAnsatz::new(1, 1, |_view, _params, _noise| {
            panic!("circuit body panicked");
        })
        .unwrap();

        let state = QuantumState::new(1).unwrap();
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let rc = unsafe { vqe_apply_ansatz(state.as_ptr(), ansatz.as_ptr()) };
        std::panic::set_hook(prev);

        assert_ne!(rc, 0, "a panicking circuit must not report success");
        // The state is untouched and still ours to drop.
        assert!((state.probabilities()[0] - 1.0).abs() < 1e-12);
    }

    /// An `Err` from the circuit becomes a non-success `qs_error_t`.
    #[test]
    fn a_failing_circuit_reports_a_c_error_code() {
        // Declares 4 parameters but rejects anything but 5, so every
        // invocation returns Err.
        let ansatz = CustomAnsatz::new(2, 4, |_view, _params, _noise| {
            Err(QuantumError::Ffi("circuit refused".to_string()))
        })
        .unwrap();
        let state = QuantumState::new(2).unwrap();
        let rc = unsafe { vqe_apply_ansatz(state.as_ptr(), ansatz.as_ptr()) };
        assert_ne!(rc, 0, "an Err circuit must not report success");
    }

    /// End-to-end, ideal path: the Rust circuit and the identical
    /// built-in HEA agree on the energy exactly, and on the quantum
    /// geometric tensor and Berry curvature to the accuracy of the
    /// custom path's central differences against the built-in's exact
    /// analytic generator insertion.
    #[test]
    fn custom_ansatz_matches_the_builtin_hea_on_the_ideal_path() {
        let custom = CustomAnsatz::new(2, 4, hea_2q_1layer).unwrap();
        let s_cus = VqeSolver::with_ansatz(
            PauliHamiltonian::h2(0.74).unwrap(),
            Ansatz::Custom(custom),
            OptimizerType::Qng,
        )
        .unwrap();
        let s_hea = VqeSolver::new(
            PauliHamiltonian::h2(0.74).unwrap(),
            1,
            OptimizerType::Qng,
        )
        .unwrap();

        assert_eq!(s_cus.num_parameters(), 4);
        assert_eq!(s_hea.num_parameters(), 4);

        let e_cus = s_cus.compute_energy(&THETA);
        let e_hea = s_hea.compute_energy(&THETA);
        assert!(e_cus.is_finite(), "custom energy is not finite");
        let de = (e_cus - e_hea).abs();
        println!(
            "    ideal E: custom {e_cus:.15}  built-in {e_hea:.15}  \
             |diff| = {de:.3e}"
        );
        assert!(de < 1e-12, "energies disagree by {de:.3e}");

        let g_cus = s_cus.quantum_geometric_tensor(&THETA).unwrap();
        let g_hea = s_hea.quantum_geometric_tensor(&THETA).unwrap();
        let f_cus = s_cus.berry_curvature(&THETA).unwrap();
        let f_hea = s_hea.berry_curvature(&THETA).unwrap();

        let dg = max_abs_diff(&g_cus, &g_hea);
        let df = max_abs_diff(&f_cus, &f_hea);
        println!(
            "    max|g_custom - g_exact| = {dg:.3e}   \
             max|F_custom - F_exact| = {df:.3e}"
        );
        assert!(dg < 1e-7, "metric disagrees by {dg:.3e}");
        assert!(df < 1e-7, "curvature disagrees by {df:.3e}");
    }

    /// The optimizer loop reaches the custom circuit too, not just the
    /// single-shot evaluators: `solve` runs it to convergence and lands
    /// in the same window the built-in HEA lands in.
    #[test]
    fn solver_optimizes_a_custom_ansatz() {
        let custom = CustomAnsatz::new(2, 4, hea_2q_1layer).unwrap();
        let h = PauliHamiltonian::h2(0.74).unwrap();
        let exact = h.exact_ground_state_energy();
        let mut solver =
            VqeSolver::with_ansatz(h, Ansatz::Custom(custom), OptimizerType::Qng)
                .unwrap();

        let result = solver.solve().unwrap();
        assert_eq!(result.optimal_parameters.len(), 4);
        assert!(
            result.ground_state_energy >= exact - 0.5,
            "E_VQE = {} below E_exact - 0.5 = {}; suggests a wiring bug",
            result.ground_state_energy,
            exact - 0.5
        );
        assert!(
            result.ground_state_energy <= exact + 5.0,
            "E_VQE = {} too far above exact = {exact}",
            result.ground_state_energy
        );
    }

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    /// End-to-end, noisy path: the same Rust circuit body, now with the
    /// noise model attached, is the same stochastic process as the
    /// built-in noisy HEA.  Both ensembles are averaged over the same
    /// number of trajectories and compared on `<Z_0>`; each is also
    /// required to have moved off its own ideal value, so the test
    /// cannot pass by both paths ignoring the noise model.
    #[test]
    fn custom_ansatz_matches_the_builtin_hea_on_the_noisy_path() {
        const TRIALS: usize = 2000;

        let entropy = EntropyGuard::new().unwrap();
        let noise = unsafe { vqe_create_depolarizing_noise(0.02, 0.04, 0.0) };
        assert!(!noise.is_null(), "vqe_create_depolarizing_noise returned NULL");

        let mut custom = CustomAnsatz::new(2, 4, hea_2q_1layer).unwrap();
        custom.set_parameters(&THETA).unwrap();

        let builtin = unsafe { vqe_create_hardware_efficient_ansatz(2, 1) };
        assert!(!builtin.is_null());
        unsafe {
            ptr::copy_nonoverlapping(
                THETA.as_ptr(),
                (*builtin).parameters,
                THETA.len(),
            );
        }

        // Ideal reference for the same parameters, off the built-in.
        let ideal = QuantumState::new(2).unwrap();
        let rc = unsafe { vqe_apply_ansatz(ideal.as_ptr(), builtin) };
        assert_eq!(rc, 0);
        let z_ideal = ideal.expectation_z(0).unwrap();

        let mut z_cus = 0.0_f64;
        let mut z_hea = 0.0_f64;
        for _ in 0..TRIALS {
            let sc = QuantumState::new(2).unwrap();
            let rc = unsafe {
                vqe_apply_ansatz_noisy(
                    sc.as_ptr(),
                    custom.as_ptr(),
                    noise,
                    entropy.ctx,
                )
            };
            assert_eq!(rc, 0, "noisy custom trajectory failed");
            z_cus += sc.expectation_z(0).unwrap();

            let sh = QuantumState::new(2).unwrap();
            let rc = unsafe {
                vqe_apply_ansatz_noisy(sh.as_ptr(), builtin, noise, entropy.ctx)
            };
            assert_eq!(rc, 0, "noisy built-in trajectory failed");
            z_hea += sh.expectation_z(0).unwrap();
        }
        z_cus /= TRIALS as f64;
        z_hea /= TRIALS as f64;

        unsafe {
            vqe_ansatz_free(builtin);
            noise_model_destroy(noise);
        }

        let agreement = (z_cus - z_hea).abs();
        let shift_cus = (z_cus - z_ideal).abs();
        let shift_hea = (z_hea - z_ideal).abs();
        println!(
            "    noisy <Z0> over {TRIALS} trajectories: custom {z_cus:.5}  \
             built-in {z_hea:.5}  ideal {z_ideal:.5}"
        );
        println!(
            "    |custom - built-in| = {agreement:.5}   \
             shifts: custom {shift_cus:.5}  built-in {shift_hea:.5}"
        );

        assert!(
            agreement < 5e-2,
            "custom and built-in noisy <Z0> disagree by {agreement:.5}"
        );
        assert!(
            shift_cus > 1e-3 && shift_hea > 1e-3,
            "a path ignored the noise model (custom shift {shift_cus:.5}, \
             built-in shift {shift_hea:.5})"
        );
    }
}
